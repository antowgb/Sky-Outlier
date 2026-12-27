"""Phase 3: training-free human-in-the-loop memory bank for artifact suppression."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sky_outlier.engine import (
    EmbeddingBundle,
    PatchAnomalyResult,
    aggregate_top_fraction,
    l2_normalize,
)

FeedbackLabel = Literal["artifact", "interesting", "normal"]
ArtifactType = Literal["masked_edge", "diffraction_spike", "cosmic_ray", "other"]


class FeedbackEntry(BaseModel):
    """Single human annotation used to populate the vector memory bank."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_id: str = Field(min_length=1, max_length=128)
    label: FeedbackLabel
    note: str = ""
    patch_indices: tuple[int, ...] | None = None
    artifact_type: ArtifactType | None = None


class MemoryBankConfig(BaseModel):
    """Parameters controlling cosine similarity penalty against labeled artifacts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_penalty_weight: float = Field(default=0.75, gt=0.0, le=1.0)
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    prototypes_per_artifact: int = Field(default=3, ge=1, le=256)
    top_patch_fraction: float = Field(default=0.01, gt=0.0, le=1.0)
    artifact_type_thresholds: dict[ArtifactType, float] = Field(default_factory=dict)
    match_dilation: int = Field(default=0, ge=0, le=4)

    @model_validator(mode="after")
    def _validate_type_thresholds(self) -> MemoryBankConfig:
        for kind, value in self.artifact_type_thresholds.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"artifact_type_thresholds[{kind!r}]={value} must be in [0, 1].")
        return self

    def threshold_for(self, artifact_type: str | None) -> float:
        """Similarity threshold for an artifact type, falling back to the global threshold."""
        if artifact_type is not None and artifact_type in self.artifact_type_thresholds:
            return self.artifact_type_thresholds[artifact_type]
        return self.similarity_threshold


@dataclass(frozen=True, slots=True)
class AdjustedScore:
    """Anomaly score before and after applying the human-in-the-loop memory bank."""

    object_id: str
    raw_score: float
    adjusted_score: float
    suppressed_by_artifact: bool
    max_artifact_similarity: float = 0.0
    adjusted_patch_scores: tuple[float, ...] = ()
    artifact_match: bool = False
    matched_artifact_type: str | None = None


@dataclass(frozen=True, slots=True)
class ArtifactMemoryBank:
    """Persistent vector memory bank storing patch-level artifact prototypes."""

    artifact_prototypes: NDArray[np.float32]
    source_object_ids: tuple[str, ...]
    artifact_ids: tuple[str, ...]
    interesting_ids: tuple[str, ...]
    normal_ids: tuple[str, ...]
    backbone_name: str
    prototype_types: tuple[str, ...] = ()


def _atomic_write_text(path: Path, text: str) -> Path:
    """Write UTF-8 text atomically using a temporary sibling file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return path


def save_feedback_entries(entries: Sequence[FeedbackEntry], output_path: Path) -> Path:
    """Persist validated human feedback entries atomically as pretty JSON."""
    payload = [entry.model_dump(mode="json") for entry in entries]
    return _atomic_write_text(output_path, json.dumps(payload, indent=2) + "\n")


def load_feedback_entries(path: Path) -> list[FeedbackEntry]:
    """Load and strictly validate human feedback entries from a JSON file."""
    raw_items: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return [FeedbackEntry.model_validate(item) for item in raw_items]


def export_feedback_template(
    results: Sequence[PatchAnomalyResult],
    output_path: Path,
    *,
    top_k: int = 20,
) -> Path:
    """Export top-K ranked anomalies as an editable JSON feedback template."""
    template = [
        FeedbackEntry(
            object_id=item.object_id,
            label="normal",
            note=f"raw_score={item.image_score:.4f} (set label to artifact|interesting|normal)",
        )
        for item in results[:top_k]
    ]
    return save_feedback_entries(template, output_path)


def save_artifact_bank(bank: ArtifactMemoryBank, output_path: Path) -> Path:
    """Persist an ArtifactMemoryBank atomically to an uncompressed .npz archive."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as handle:
            np.savez(
                handle,
                artifact_prototypes=np.ascontiguousarray(
                    bank.artifact_prototypes, dtype=np.float32
                ),
                source_object_ids=np.asarray(bank.source_object_ids, dtype=str),
                artifact_ids=np.asarray(bank.artifact_ids, dtype=str),
                interesting_ids=np.asarray(bank.interesting_ids, dtype=str),
                normal_ids=np.asarray(bank.normal_ids, dtype=str),
                backbone_name=np.asarray(bank.backbone_name, dtype=str),
                prototype_types=np.asarray(bank.prototype_types, dtype=str),
            )
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return output_path


def load_artifact_bank(bank_path: Path) -> ArtifactMemoryBank:
    """Load and validate an ArtifactMemoryBank from a saved .npz archive."""
    with np.load(bank_path, allow_pickle=False) as archive:
        prototypes = np.ascontiguousarray(archive["artifact_prototypes"], dtype=np.float32)
        source_object_ids = tuple(str(item) for item in archive["source_object_ids"].tolist())
        artifact_ids = tuple(str(item) for item in archive["artifact_ids"].tolist())
        interesting_ids = tuple(str(item) for item in archive["interesting_ids"].tolist())
        normal_ids = tuple(str(item) for item in archive["normal_ids"].tolist())
        backbone_name = str(archive["backbone_name"].item())
        prototype_types = (
            tuple(str(item) for item in archive["prototype_types"].tolist())
            if "prototype_types" in archive.files
            else ()
        )

    if prototypes.ndim != 2:
        raise ValueError(f"Expected 2D artifact_prototypes, got shape {prototypes.shape}.")
    if prototypes.shape[0] != len(source_object_ids):
        raise ValueError("source_object_ids length must match artifact_prototypes rows.")
    if prototype_types and len(prototype_types) != prototypes.shape[0]:
        raise ValueError("prototype_types length must match artifact_prototypes rows.")
    if prototypes.shape[0] > 0:
        prototypes = l2_normalize(prototypes)

    return ArtifactMemoryBank(
        artifact_prototypes=prototypes,
        source_object_ids=source_object_ids,
        artifact_ids=artifact_ids,
        interesting_ids=interesting_ids,
        normal_ids=normal_ids,
        backbone_name=backbone_name,
        prototype_types=prototype_types,
    )


def build_artifact_bank(
    entries: Sequence[FeedbackEntry],
    config: MemoryBankConfig,
    *,
    bundle: EmbeddingBundle,
    results: Sequence[PatchAnomalyResult],
    output_path: Path,
) -> Path:
    """Persist a lightweight patch-level vector memory bank from human feedback labels."""
    seen_ids: set[str] = set()
    for entry in entries:
        if entry.object_id in seen_ids:
            raise ValueError(f"Duplicate feedback entry for object_id={entry.object_id}.")
        seen_ids.add(entry.object_id)

    index_by_id = {obj_id: idx for idx, obj_id in enumerate(bundle.object_ids)}
    results_by_id = {item.object_id: item for item in results}
    n_patches = bundle.patch_embeddings.shape[1]
    dim = bundle.patch_embeddings.shape[2]

    prototype_rows: list[NDArray[np.float32]] = []
    source_ids: list[str] = []
    proto_types: list[str] = []
    artifact_ids: list[str] = []
    interesting_ids: list[str] = []
    normal_ids: list[str] = []

    for entry in entries:
        if entry.object_id not in index_by_id:
            raise ValueError(f"Feedback object_id '{entry.object_id}' not found in embeddings.")
        if entry.label == "interesting":
            interesting_ids.append(entry.object_id)
            continue
        if entry.label == "normal":
            normal_ids.append(entry.object_id)
            continue

        artifact_ids.append(entry.object_id)
        img_idx = index_by_id[entry.object_id]
        if entry.patch_indices is not None:
            chosen = [idx for idx in entry.patch_indices if 0 <= idx < n_patches]
            if not chosen:
                raise ValueError(f"No valid patch_indices provided for '{entry.object_id}'.")
        else:
            if entry.object_id not in results_by_id:
                raise ValueError(
                    f"Artifact '{entry.object_id}' missing from results to select top patches."
                )
            patch_arr = np.asarray(results_by_id[entry.object_id].patch_scores, dtype=np.float32)
            k = min(config.prototypes_per_artifact, n_patches)
            chosen = np.argsort(-patch_arr, kind="mergesort")[:k].tolist()

        for patch_idx in chosen:
            prototype_rows.append(bundle.patch_embeddings[img_idx, patch_idx])
            source_ids.append(entry.object_id)
            proto_types.append(entry.artifact_type or "")

    if prototype_rows:
        prototypes = l2_normalize(np.stack(prototype_rows, axis=0))
    else:
        prototypes = np.zeros((0, dim), dtype=np.float32)

    bank = ArtifactMemoryBank(
        artifact_prototypes=prototypes,
        source_object_ids=tuple(source_ids),
        artifact_ids=tuple(artifact_ids),
        interesting_ids=tuple(interesting_ids),
        normal_ids=tuple(normal_ids),
        backbone_name=bundle.backbone_name,
        prototype_types=tuple(proto_types),
    )
    return save_artifact_bank(bank, output_path)


def match_artifact_prototypes(
    patch_embeddings: NDArray[np.float32],
    artifact_prototypes: NDArray[np.float32],
    *,
    similarity_threshold: float = 0.85,
    prototype_thresholds: NDArray[np.float32] | None = None,
) -> tuple[NDArray[np.bool_], NDArray[np.int64], float]:
    """Per-patch artifact match mask, best-prototype index, and global max cosine similarity.

    A patch matches when its similarity to prototype ``j`` reaches that prototype's own
    threshold (``prototype_thresholds[j]``) or, when absent, the single global threshold.
    """
    n_patches = patch_embeddings.shape[0]
    if artifact_prototypes.shape[0] == 0:
        return np.zeros(n_patches, dtype=np.bool_), np.full(n_patches, -1, dtype=np.int64), 0.0
    sims = l2_normalize(patch_embeddings) @ artifact_prototypes.T
    thresholds = (
        np.full(artifact_prototypes.shape[0], similarity_threshold, dtype=np.float32)
        if prototype_thresholds is None
        else prototype_thresholds
    )
    hits = sims >= thresholds[None, :]
    matched = np.any(hits, axis=1)
    # Best *matching* prototype (highest margin over its threshold) for attribution.
    margin = np.where(hits, sims - thresholds[None, :], -np.inf)
    best = np.where(matched, np.argmax(margin, axis=1), -1).astype(np.int64)
    return matched, best, float(np.max(sims))


def dilate_patch_mask(
    mask: NDArray[np.bool_], grid_size: tuple[int, int], radius: int
) -> NDArray[np.bool_]:
    """Grow a per-patch boolean mask by ``radius`` patches (Chebyshev) on the patch grid.

    Halos, bleeds and diffraction spikes are spatially contiguous: patches next to a matched
    artifact patch belong to the same artifact even when their own embedding is not close enough
    to any prototype.
    """
    if radius <= 0 or not bool(np.any(mask)):
        return mask.copy()
    grid_h, grid_w = grid_size
    if grid_h * grid_w != mask.shape[0]:
        raise ValueError(f"grid_size {grid_size} does not match {mask.shape[0]} patches.")
    grid = mask.reshape(grid_h, grid_w)
    padded = np.pad(grid, radius, mode="constant", constant_values=False)
    out = np.zeros_like(grid)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out |= padded[dy : dy + grid_h, dx : dx + grid_w]
    return out.reshape(-1)


def calibrate_type_thresholds(
    bank: ArtifactMemoryBank,
    normal_patch_embeddings: NDArray[np.float32],
    *,
    margin: float = 0.02,
    floor: float = 0.5,
    ceiling: float = 0.98,
) -> dict[ArtifactType, float]:
    """Per-type thresholds just above the highest similarity any labeled-normal patch reaches.

    For each artifact type with prototypes, ``threshold = clip(max_sim_to_normals + margin,
    floor, ceiling)``: no *known-normal* patch is penalized (unless it exceeds ``ceiling``),
    while the bar can drop well below the global 0.85 when normals are far from the type's
    prototypes. Use only normals from the ``feedback_pool`` (never the evaluation holdout).
    """
    if not 0.0 <= floor <= ceiling <= 1.0:
        raise ValueError("Require 0 <= floor <= ceiling <= 1.")
    if bank.artifact_prototypes.shape[0] == 0 or not bank.prototype_types:
        return {}
    normals = l2_normalize(normal_patch_embeddings.reshape(-1, normal_patch_embeddings.shape[-1]))
    sims = normals @ bank.artifact_prototypes.T
    thresholds: dict[ArtifactType, float] = {}
    for kind in sorted({t for t in bank.prototype_types if t}):
        cols = [i for i, t in enumerate(bank.prototype_types) if t == kind]
        peak = float(np.max(sims[:, cols])) if sims.shape[0] else 0.0
        thresholds[kind] = float(np.clip(peak + margin, floor, ceiling))  # type: ignore[index]
    return thresholds


def apply_artifact_penalty(
    patch_embeddings: NDArray[np.float32],
    patch_scores: NDArray[np.float32],
    artifact_prototypes: NDArray[np.float32],
    *,
    similarity_threshold: float = 0.85,
    penalty_weight: float = 0.75,
    prototype_thresholds: NDArray[np.float32] | None = None,
) -> tuple[NDArray[np.float32], float]:
    """Penalize individual patches matching known artifact prototypes via cosine similarity."""
    if artifact_prototypes.shape[0] == 0:
        return patch_scores.astype(np.float32, copy=True), 0.0

    matched, _, max_sim = match_artifact_prototypes(
        patch_embeddings,
        artifact_prototypes,
        similarity_threshold=similarity_threshold,
        prototype_thresholds=prototype_thresholds,
    )
    adjusted = np.where(matched, patch_scores * np.float32(1.0 - penalty_weight), patch_scores)
    return adjusted.astype(np.float32), max_sim


def rescore_with_feedback(
    results: Sequence[PatchAnomalyResult],
    bank_path: Path,
    config: MemoryBankConfig,
    *,
    bundle: EmbeddingBundle,
) -> list[AdjustedScore]:
    """Re-rank anomalies by penalizing patches close to known artifact prototypes."""
    bank = load_artifact_bank(bank_path)
    n_protos = bank.artifact_prototypes.shape[0]
    types = bank.prototype_types if bank.prototype_types else ("",) * n_protos
    proto_thresholds = np.asarray(
        [config.threshold_for(kind or None) for kind in types], dtype=np.float32
    )
    index_by_id = {obj_id: idx for idx, obj_id in enumerate(bundle.object_ids)}
    adjusted_list: list[AdjustedScore] = []

    for item in results:
        if item.object_id not in index_by_id:
            raise ValueError(f"Result object_id '{item.object_id}' not found in embeddings.")
        img_idx = index_by_id[item.object_id]
        raw_patches = np.asarray(item.patch_scores, dtype=np.float32)
        matched, best, max_sim = match_artifact_prototypes(
            bundle.patch_embeddings[img_idx],
            bank.artifact_prototypes,
            similarity_threshold=config.similarity_threshold,
            prototype_thresholds=proto_thresholds if n_protos else None,
        )
        penalized = dilate_patch_mask(matched, bundle.grid_size, config.match_dilation)
        adjusted_patches = np.where(
            penalized,
            raw_patches * np.float32(1.0 - config.artifact_penalty_weight),
            raw_patches,
        ).astype(np.float32)
        matched_type: str | None = None
        if bool(np.any(matched)):
            # Attribute the image to the type of the most-penalized (highest raw score) patch.
            top_patch = int(np.argmax(np.where(matched, raw_patches, -np.inf)))
            matched_type = types[int(best[top_patch])] or None
        adjusted_score = aggregate_top_fraction(
            adjusted_patches,
            fraction=config.top_patch_fraction,
        )
        suppressed = adjusted_score < (item.image_score - 1e-9)
        adjusted_list.append(
            AdjustedScore(
                object_id=item.object_id,
                raw_score=item.image_score,
                adjusted_score=adjusted_score,
                suppressed_by_artifact=suppressed,
                max_artifact_similarity=max_sim,
                adjusted_patch_scores=tuple(float(val) for val in adjusted_patches),
                artifact_match=bool(np.any(matched)),
                matched_artifact_type=matched_type,
            )
        )

    adjusted_list.sort(key=lambda score: (-score.adjusted_score, score.object_id))
    return adjusted_list
