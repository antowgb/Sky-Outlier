"""Phase 2: frozen DINOv2 patch embedding extraction, FAISS k-NN scoring, and heatmaps."""

from __future__ import annotations

import importlib
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sky_outlier.cache import EmbeddingCache
from sky_outlier.ingest import CutoutRecord

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
IndexBackend = Literal["auto", "faiss", "numpy"]


class EngineConfig(BaseModel):
    """Configuration for CPU-first DINOv2 patch extraction and k-NN scoring."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backbone_name: str = Field(default="dinov2_vits14", min_length=1)
    patch_size_px: int = Field(default=14, gt=0)
    image_size_px: int = Field(default=224, gt=0)
    knn_k: int = Field(default=5, ge=1)
    top_patch_fraction: float = Field(default=0.01, gt=0.0, le=1.0)
    batch_size: int = Field(default=16, ge=1, le=256)
    device: str = Field(default="cpu", min_length=1)
    index_backend: IndexBackend = "auto"
    center_crop_fraction: float = Field(default=1.0, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_patch_grid(self) -> EngineConfig:
        if self.image_size_px % self.patch_size_px != 0:
            raise ValueError(
                f"image_size_px ({self.image_size_px}) must be divisible by "
                f"patch_size_px ({self.patch_size_px})."
            )
        return self


@dataclass(frozen=True, slots=True)
class PatchAnomalyResult:
    """Patch-level anomaly score and optional heatmap artifact path for a cutout."""

    object_id: str
    image_score: float
    patch_scores: tuple[float, ...]
    heatmap_path: Path | None = None


@dataclass(frozen=True, slots=True)
class EmbeddingBundle:
    """L2-normalized patch and CLS embeddings extracted from a cutout batch."""

    object_ids: tuple[str, ...]
    image_paths: tuple[Path, ...]
    patch_embeddings: NDArray[np.float32]
    cls_embeddings: NDArray[np.float32]
    grid_size: tuple[int, int]
    backbone_name: str
    sha256s: tuple[str, ...] = ()


class PatchExtractor(Protocol):
    """Protocol for patch + CLS feature extractors (DINOv2 or offline test doubles)."""

    def extract(
        self,
        image_paths: Sequence[Path],
        object_ids: Sequence[str],
        config: EngineConfig,
    ) -> EmbeddingBundle:
        """Extract L2-normalized patch and CLS embeddings for each input image."""
        ...


def l2_normalize(vectors: NDArray[np.floating[Any]], eps: float = 1e-12) -> NDArray[np.float32]:
    """L2-normalize the last axis of a float32 embedding array."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return cast(
        NDArray[np.float32],
        (arr / np.maximum(norms, np.float32(eps))).astype(np.float32),
    )


def preprocess_image_for_vit(
    image_path: Path, image_size_px: int = 224, center_crop_fraction: float = 1.0
) -> NDArray[np.float32]:
    """Load an RGB cutout PNG and apply standard ImageNet normalization in (C, H, W) order.

    ``center_crop_fraction < 1`` keeps only the central square (a zoom: each ViT patch then
    covers a smaller sky area), which is resized back to ``image_size_px``.
    """
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if center_crop_fraction < 1.0:
            side = max(1, round(min(rgb.size) * center_crop_fraction))
            left = (rgb.size[0] - side) // 2
            top = (rgb.size[1] - side) // 2
            rgb = rgb.crop((left, top, left + side, top + side))
        if rgb.size != (image_size_px, image_size_px):
            rgb = rgb.resize((image_size_px, image_size_px), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)

    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    normalized = (arr - mean) / std
    transposed = np.transpose(normalized, (2, 0, 1))
    return np.ascontiguousarray(transposed, dtype=np.float32)


class _DINOv2Model(Protocol):
    """Minimal protocol for a loaded DINOv2 model exposing forward_features."""

    def eval(self) -> object: ...
    def to(self, device: str) -> object: ...
    def forward_features(self, x: object) -> dict[str, Any]: ...


class DINOv2PatchExtractor:
    """Lazy-loaded frozen DINOv2 extractor for CPU-first patch and CLS tokens."""

    def __init__(self, model: _DINOv2Model | None = None) -> None:
        self._model = model
        self._loaded_backbone: str | None = None

    def _get_model(self, config: EngineConfig) -> _DINOv2Model:
        if self._model is not None and self._loaded_backbone in (None, config.backbone_name):
            return self._model

        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for DINOv2 feature extraction. "
                "Install ML extras with: uv sync --python 3.12 --extra ml --extra dev"
            ) from exc

        model = torch.hub.load("facebookresearch/dinov2", config.backbone_name)
        model.eval()
        model.to(config.device)
        typed_model = cast(_DINOv2Model, model)
        self._model = typed_model
        self._loaded_backbone = config.backbone_name
        return typed_model

    def extract(
        self,
        image_paths: Sequence[Path],
        object_ids: Sequence[str],
        config: EngineConfig,
    ) -> EmbeddingBundle:
        """Run inference-only DINOv2 forward passes and return L2-normalized embeddings."""
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for DINOv2 feature extraction. "
                "Install ML extras with: uv sync --python 3.12 --extra ml --extra dev"
            ) from exc

        model = self._get_model(config)
        grid_side = config.image_size_px // config.patch_size_px
        patch_batches: list[NDArray[np.float32]] = []
        cls_batches: list[NDArray[np.float32]] = []

        for start in range(0, len(image_paths), config.batch_size):
            batch_paths = image_paths[start : start + config.batch_size]
            batch_np = np.stack(
                [
                    preprocess_image_for_vit(
                        path, config.image_size_px, config.center_crop_fraction
                    )
                    for path in batch_paths
                ],
                axis=0,
            )
            batch_tensor = torch.from_numpy(batch_np).to(config.device)
            with torch.inference_mode():
                features = model.forward_features(batch_tensor)
            cls_np = features["x_norm_clstoken"].detach().cpu().numpy()
            patch_np = features["x_norm_patchtokens"].detach().cpu().numpy()
            cls_batches.append(l2_normalize(cls_np))
            patch_batches.append(l2_normalize(patch_np))

        return EmbeddingBundle(
            object_ids=tuple(object_ids),
            image_paths=tuple(image_paths),
            patch_embeddings=np.ascontiguousarray(np.concatenate(patch_batches, axis=0)),
            cls_embeddings=np.ascontiguousarray(np.concatenate(cls_batches, axis=0)),
            grid_size=(grid_side, grid_side),
            backbone_name=config.backbone_name,
        )


def save_embeddings(bundle: EmbeddingBundle, output_path: Path) -> Path:
    """Persist an EmbeddingBundle atomically to an uncompressed .npz archive."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as handle:
            np.savez(
                handle,
                object_ids=np.asarray(bundle.object_ids, dtype=str),
                image_paths=np.asarray([str(path) for path in bundle.image_paths], dtype=str),
                patch_embeddings=np.ascontiguousarray(bundle.patch_embeddings, dtype=np.float32),
                cls_embeddings=np.ascontiguousarray(bundle.cls_embeddings, dtype=np.float32),
                grid_size=np.asarray(bundle.grid_size, dtype=np.int32),
                backbone_name=np.asarray(bundle.backbone_name, dtype=str),
                sha256s=np.asarray(bundle.sha256s, dtype=str),
            )
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return output_path


def load_embeddings(embeddings_path: Path) -> EmbeddingBundle:
    """Load and validate an EmbeddingBundle from a saved .npz archive."""
    with np.load(embeddings_path, allow_pickle=False) as archive:
        object_ids = tuple(str(item) for item in archive["object_ids"].tolist())
        image_paths = tuple(Path(str(item)) for item in archive["image_paths"].tolist())
        patch_embeddings = np.ascontiguousarray(archive["patch_embeddings"], dtype=np.float32)
        cls_embeddings = np.ascontiguousarray(archive["cls_embeddings"], dtype=np.float32)
        grid_arr = archive["grid_size"].tolist()
        grid_size = (int(grid_arr[0]), int(grid_arr[1]))
        backbone_name = str(archive["backbone_name"].item())
        sha256s = (
            tuple(str(item) for item in archive["sha256s"].tolist())
            if "sha256s" in archive.files
            else ()
        )

    if patch_embeddings.ndim != 3:
        raise ValueError(f"Expected 3D patch_embeddings, got shape {patch_embeddings.shape}.")
    if cls_embeddings.ndim != 2:
        raise ValueError(f"Expected 2D cls_embeddings, got shape {cls_embeddings.shape}.")
    n_images, n_patches, dim = patch_embeddings.shape
    if len(object_ids) != n_images or len(image_paths) != n_images:
        raise ValueError("Metadata length mismatch in embeddings archive.")
    if sha256s and len(sha256s) != n_images:
        raise ValueError("sha256s length mismatch in embeddings archive.")
    if cls_embeddings.shape != (n_images, dim):
        raise ValueError("CLS and patch embedding dimensions do not match.")
    if grid_size[0] * grid_size[1] != n_patches:
        raise ValueError(f"grid_size {grid_size} does not match patch count {n_patches}.")

    return EmbeddingBundle(
        object_ids=object_ids,
        image_paths=image_paths,
        patch_embeddings=l2_normalize(patch_embeddings),
        cls_embeddings=l2_normalize(cls_embeddings),
        grid_size=grid_size,
        backbone_name=backbone_name,
        sha256s=sha256s,
    )


def extract_patch_embeddings(
    image_paths: Sequence[Path],
    config: EngineConfig,
    *,
    object_ids: Sequence[str] | None = None,
    output_path: Path | None = None,
    extractor: PatchExtractor | None = None,
) -> EmbeddingBundle:
    """Extract frozen DINOv2 patch and CLS embeddings for a cutout batch."""
    if not image_paths:
        raise ValueError("image_paths must not be empty.")

    resolved_ids = (
        tuple(path.stem for path in image_paths) if object_ids is None else tuple(object_ids)
    )
    if len(resolved_ids) != len(image_paths):
        raise ValueError("object_ids length must match image_paths length.")
    if len(set(resolved_ids)) != len(resolved_ids):
        raise ValueError("object_ids must be unique within an extraction batch.")

    active_extractor = DINOv2PatchExtractor() if extractor is None else extractor
    bundle = active_extractor.extract(image_paths, resolved_ids, config)
    if output_path is not None:
        save_embeddings(bundle, output_path)
    return bundle


@dataclass(frozen=True, slots=True)
class RejectedCutout:
    """Cutout rejected before DINOv2 inference (too many masked pixels)."""

    object_id: str
    sha256: str
    masked_fraction: float


@dataclass(frozen=True, slots=True)
class ExtractionReport:
    """Outcome of a cached, pre-filtered extraction run."""

    bundle: EmbeddingBundle | None
    rejected: tuple[RejectedCutout, ...]
    cache_hits: int
    cache_misses: int


def extract_records_with_cache(
    records: Sequence[CutoutRecord],
    config: EngineConfig,
    *,
    cache: EmbeddingCache | None = None,
    extractor: PatchExtractor | None = None,
    max_masked_fraction: float | None = 0.15,
    output_path: Path | None = None,
) -> ExtractionReport:
    """Extract embeddings for ingested records, skipping masked cutouts and cached sha256s.

    - Cutouts with ``masked_fraction > max_masked_fraction`` are rejected *before* any DINOv2
      inference (they are still abstained downstream as ``masked_pixels``). Pass ``None`` to
      disable the early rejection.
    - Cutouts whose ``sha256`` is already in ``cache`` are not re-embedded; only misses go
      through the extractor, in a single batch, and are written back to the cache.
    """
    if not records:
        raise ValueError("records must not be empty.")
    ids = [record.object_id for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("object_ids must be unique within an extraction batch.")

    accepted: list[CutoutRecord] = []
    rejected: list[RejectedCutout] = []
    for record in records:
        if max_masked_fraction is not None and record.masked_fraction > max_masked_fraction:
            rejected.append(RejectedCutout(record.object_id, record.sha256, record.masked_fraction))
        else:
            accepted.append(record)

    hits = 0
    patches_by_sha: dict[str, NDArray[np.float32]] = {}
    cls_by_sha: dict[str, NDArray[np.float32]] = {}
    misses: list[CutoutRecord] = []
    for record in accepted:
        cached = cache.get(record.sha256) if cache is not None else None
        if cached is None:
            if record.sha256 not in {m.sha256 for m in misses}:
                misses.append(record)
        else:
            hits += 1
            patches_by_sha[record.sha256], cls_by_sha[record.sha256] = cached

    if misses:
        active = DINOv2PatchExtractor() if extractor is None else extractor
        fresh = active.extract(
            [Path(m.cache_path) for m in misses], [m.object_id for m in misses], config
        )
        for pos, record in enumerate(misses):
            patches_by_sha[record.sha256] = fresh.patch_embeddings[pos]
            cls_by_sha[record.sha256] = fresh.cls_embeddings[pos]
            if cache is not None:
                cache.put(record.sha256, fresh.patch_embeddings[pos], fresh.cls_embeddings[pos])
        grid_size = fresh.grid_size
        backbone = fresh.backbone_name
    else:
        side = config.image_size_px // config.patch_size_px
        grid_size = (side, side)
        backbone = config.backbone_name

    if not accepted:
        return ExtractionReport(None, tuple(rejected), hits, len(misses))

    bundle = EmbeddingBundle(
        object_ids=tuple(r.object_id for r in accepted),
        image_paths=tuple(Path(r.cache_path) for r in accepted),
        patch_embeddings=np.ascontiguousarray(
            np.stack([patches_by_sha[r.sha256] for r in accepted], axis=0), dtype=np.float32
        ),
        cls_embeddings=np.ascontiguousarray(
            np.stack([cls_by_sha[r.sha256] for r in accepted], axis=0), dtype=np.float32
        ),
        grid_size=grid_size,
        backbone_name=backbone,
        sha256s=tuple(r.sha256 for r in accepted),
    )
    if output_path is not None:
        save_embeddings(bundle, output_path)
    return ExtractionReport(bundle, tuple(rejected), hits, len(misses))


def aggregate_top_fraction(patch_scores: NDArray[np.float32], fraction: float = 0.01) -> float:
    """Average the top fraction of patch anomaly scores for a single cutout."""
    n_patches = int(patch_scores.shape[0])
    if n_patches == 0:
        raise ValueError("patch_scores must not be empty.")
    top_m = max(1, math.ceil(n_patches * fraction))
    top_values = np.partition(patch_scores, -top_m)[-top_m:]
    return float(np.mean(top_values, dtype=np.float64))


def _resolve_backend(backend: IndexBackend) -> Literal["faiss", "numpy"]:
    """Select FAISS CPU when available (or explicitly requested), else exact numpy search."""
    if backend == "numpy":
        return "numpy"
    try:
        importlib.import_module("faiss")
    except ImportError as exc:
        if backend == "faiss":
            raise ImportError(
                "faiss-cpu is required when index_backend='faiss'. "
                "Install ML extras with: uv sync --python 3.12 --extra ml --extra dev"
            ) from exc
        return "numpy"
    return "faiss"


def _search_top_ip_faiss(
    ref_vectors: NDArray[np.float32],
    query_vectors: NDArray[np.float32],
    k_fetch: int,
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Run exact inner-product k-NN search using faiss.IndexFlatIP."""
    faiss = importlib.import_module("faiss")
    index = faiss.IndexFlatIP(ref_vectors.shape[1])
    index.add(ref_vectors)
    sims, idxs = index.search(query_vectors, k_fetch)
    return np.asarray(sims, dtype=np.float32), np.asarray(idxs, dtype=np.int64)


def _search_top_ip_numpy(
    ref_vectors: NDArray[np.float32],
    query_vectors: NDArray[np.float32],
    k_fetch: int,
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Run exact inner-product k-NN search in numpy, matching faiss.IndexFlatIP."""
    chunk_size = 1024
    sim_chunks: list[NDArray[np.float32]] = []
    idx_chunks: list[NDArray[np.int64]] = []
    n_ref = ref_vectors.shape[0]

    for start in range(0, query_vectors.shape[0], chunk_size):
        q_chunk = query_vectors[start : start + chunk_size]
        dots = q_chunk @ ref_vectors.T
        if k_fetch >= n_ref:
            top_idx = np.argsort(-dots, axis=1)
        else:
            part_idx = np.argpartition(-dots, kth=k_fetch - 1, axis=1)[:, :k_fetch]
            part_vals = np.take_along_axis(dots, part_idx, axis=1)
            local_order = np.argsort(-part_vals, axis=1)
            top_idx = np.take_along_axis(part_idx, local_order, axis=1)
        top_sims = np.take_along_axis(dots, top_idx, axis=1).astype(np.float32)
        sim_chunks.append(top_sims)
        idx_chunks.append(top_idx.astype(np.int64))

    return np.concatenate(sim_chunks, axis=0), np.concatenate(idx_chunks, axis=0)


def score_patch_embeddings(
    bundle: EmbeddingBundle,
    config: EngineConfig,
) -> list[PatchAnomalyResult]:
    """Score cutouts via leave-one-image-out k-NN patch distance and top-1% aggregation."""
    n_images, n_patches, dim = bundle.patch_embeddings.shape
    if n_images < 2:
        raise ValueError("At least 2 cutouts are required for leave-one-image-out k-NN scoring.")

    max_external = (n_images - 1) * n_patches
    if config.knn_k > max_external:
        raise ValueError(
            f"knn_k={config.knn_k} exceeds available external patches ({max_external})."
        )

    flat_patches = np.ascontiguousarray(
        l2_normalize(bundle.patch_embeddings).reshape(n_images * n_patches, dim),
        dtype=np.float32,
    )
    patch_image_ids = np.repeat(np.arange(n_images, dtype=np.int64), n_patches)

    # Over-fetch by n_patches so at least knn_k neighbors from *other* images are guaranteed.
    k_fetch = min(flat_patches.shape[0], config.knn_k + n_patches)
    backend = _resolve_backend(config.index_backend)
    if backend == "faiss":
        sims, idxs = _search_top_ip_faiss(flat_patches, flat_patches, k_fetch)
    else:
        sims, idxs = _search_top_ip_numpy(flat_patches, flat_patches, k_fetch)

    valid_neighbor = patch_image_ids[idxs] != patch_image_ids[:, None]
    neighbor_rank = np.cumsum(valid_neighbor, axis=1)
    selected = valid_neighbor & (neighbor_rank <= config.knn_k)
    mean_sim = np.sum(np.where(selected, sims, 0.0), axis=1) / float(config.knn_k)
    patch_distances = np.clip(1.0 - mean_sim, 0.0, 2.0).astype(np.float32)
    per_image_patches = patch_distances.reshape(n_images, n_patches)

    results: list[PatchAnomalyResult] = []
    for image_idx, object_id in enumerate(bundle.object_ids):
        scores_arr = per_image_patches[image_idx]
        image_score = aggregate_top_fraction(scores_arr, fraction=config.top_patch_fraction)
        results.append(
            PatchAnomalyResult(
                object_id=object_id,
                image_score=image_score,
                patch_scores=tuple(float(val) for val in scores_arr),
            )
        )

    results.sort(key=lambda item: (-item.image_score, item.object_id))
    return results


def _thermal_colormap(norm_map: NDArray[np.float32]) -> NDArray[np.uint8]:
    """Map normalized [0, 1] scores to a restrained amber-vermilion thermal ramp."""
    stops = np.array([0.0, 0.45, 0.80, 1.0], dtype=np.float32)
    r_vals = np.array([12.0, 217.0, 239.0, 254.0], dtype=np.float32)
    g_vals = np.array([14.0, 119.0, 68.0, 243.0], dtype=np.float32)
    b_vals = np.array([18.0, 6.0, 68.0, 199.0], dtype=np.float32)

    flat = np.clip(norm_map.ravel(), 0.0, 1.0)
    rgb = np.stack(
        (
            np.interp(flat, stops, r_vals),
            np.interp(flat, stops, g_vals),
            np.interp(flat, stops, b_vals),
        ),
        axis=-1,
    )
    return rgb.reshape(*norm_map.shape, 3).astype(np.uint8)


def render_heatmap(
    image_path: Path,
    patch_scores: Sequence[float],
    output_path: Path,
    *,
    grid_size: tuple[int, int] | None = None,
    score_range: tuple[float, float] | None = None,
    alpha: float = 0.60,
) -> Path:
    """Render an explainable spatial anomaly heatmap aligned to the input cutout."""
    n_patches = len(patch_scores)
    if n_patches == 0:
        raise ValueError("patch_scores must not be empty.")

    if grid_size is None:
        side = math.isqrt(n_patches)
        if side * side != n_patches:
            raise ValueError(
                f"Cannot infer square grid from {n_patches} patches; pass grid_size explicitly."
            )
        grid_h, grid_w = side, side
    else:
        grid_h, grid_w = grid_size
        if grid_h * grid_w != n_patches:
            raise ValueError(f"grid_size {grid_size} does not match {n_patches} patch scores.")

    scores_arr = np.asarray(patch_scores, dtype=np.float32).reshape(grid_h, grid_w)
    if score_range is None:
        v_min = float(np.min(scores_arr))
        v_max = float(np.max(scores_arr))
    else:
        v_min, v_max = score_range

    span = max(v_max - v_min, 1e-6)
    norm_grid = np.clip((scores_arr - v_min) / span, 0.0, 1.0).astype(np.float32)

    with Image.open(image_path) as base_img:
        base_rgb = base_img.convert("RGB")
        width, height = base_rgb.size
        base_arr = np.asarray(base_rgb, dtype=np.float32)

    # Upsample normalized score grid smoothly to cutout resolution.
    norm_u8 = (norm_grid * 255.0).astype(np.uint8)
    upsampled_u8 = Image.fromarray(norm_u8, mode="L").resize(
        (width, height),
        resample=Image.Resampling.BILINEAR,
    )
    upsampled_norm = np.asarray(upsampled_u8, dtype=np.float32) / np.float32(255.0)
    thermal_rgb = _thermal_colormap(upsampled_norm).astype(np.float32)

    blend_weight = (alpha * upsampled_norm)[:, :, np.newaxis]
    blended = np.clip((1.0 - blend_weight) * base_arr + blend_weight * thermal_rgb, 0.0, 255.0)
    out_image = Image.fromarray(blended.astype(np.uint8), mode="RGB")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}.png")
    try:
        out_image.save(tmp_path, format="PNG")
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return output_path


def score_anomalies(
    embeddings_path: Path,
    config: EngineConfig,
    *,
    heatmaps_dir: Path | None = None,
    top_heatmaps: int = 10,
) -> list[PatchAnomalyResult]:
    """Load embeddings, score cutouts via top-1% patch k-NN, and optionally render heatmaps."""
    bundle = load_embeddings(embeddings_path)
    ranked = score_patch_embeddings(bundle, config)

    if heatmaps_dir is None or top_heatmaps <= 0:
        return ranked

    image_paths_by_id = dict(zip(bundle.object_ids, bundle.image_paths, strict=True))
    all_patch_values = np.asarray([item.patch_scores for item in ranked], dtype=np.float32)
    global_range = (
        float(np.percentile(all_patch_values, 5.0)),
        float(np.percentile(all_patch_values, 99.5)),
    )

    updated: list[PatchAnomalyResult] = []
    for idx, item in enumerate(ranked):
        if idx < top_heatmaps:
            heatmap_path = heatmaps_dir / f"{item.object_id}_heatmap.png"
            render_heatmap(
                image_paths_by_id[item.object_id],
                item.patch_scores,
                heatmap_path,
                grid_size=bundle.grid_size,
                score_range=global_range,
            )
            updated.append(
                PatchAnomalyResult(
                    object_id=item.object_id,
                    image_score=item.image_score,
                    patch_scores=item.patch_scores,
                    heatmap_path=heatmap_path,
                )
            )
        else:
            updated.append(item)
    return updated


def render_anomaly_grid(
    results: Sequence[PatchAnomalyResult],
    image_paths_by_id: dict[str, Path],
    output_path: Path,
    *,
    max_items: int = 8,
) -> Path:
    """Render a compact technical contact sheet of top anomalies and their patch heatmaps."""
    selected = [item for item in results[:max_items] if item.heatmap_path is not None]
    if not selected:
        raise ValueError("No scored results with heatmap_path available to render grid.")

    thumb_px = 168
    pad = 12
    header_h = 44
    meta_w = 240
    row_h = thumb_px + pad
    pair_w = thumb_px * 2 + pad
    canvas_w = pad + meta_w + pair_w + pad
    canvas_h = header_h + len(selected) * row_h + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(17, 19, 21))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text(
        (pad, 14),
        "SKY-OUTLIER PHASE 2 | TOP PATCH ANOMALIES & EXPLAINABLE HEATMAPS",
        fill=(226, 232, 240),
        font=font,
    )
    draw.text((pad + meta_w, 28), "ASINH INPUT", fill=(148, 163, 184), font=font)
    draw.text(
        (pad + meta_w + thumb_px + pad, 28),
        "PATCH HEATMAP",
        fill=(148, 163, 184),
        font=font,
    )

    for rank_idx, item in enumerate(selected):
        y_top = header_h + rank_idx * row_h
        input_img = (
            Image.open(image_paths_by_id[item.object_id])
            .convert("RGB")
            .resize((thumb_px, thumb_px), resample=Image.Resampling.BILINEAR)
        )
        assert item.heatmap_path is not None
        heatmap_img = (
            Image.open(item.heatmap_path)
            .convert("RGB")
            .resize((thumb_px, thumb_px), resample=Image.Resampling.BILINEAR)
        )

        x_in = pad + meta_w
        x_hm = x_in + thumb_px + pad
        canvas.paste(input_img, (x_in, y_top))
        canvas.paste(heatmap_img, (x_hm, y_top))
        draw.rectangle(
            [x_in, y_top, x_in + thumb_px - 1, y_top + thumb_px - 1],
            outline=(42, 46, 53),
        )
        draw.rectangle(
            [x_hm, y_top, x_hm + thumb_px - 1, y_top + thumb_px - 1],
            outline=(42, 46, 53),
        )

        patch_arr = np.asarray(item.patch_scores, dtype=np.float32)
        grid_side = math.isqrt(len(item.patch_scores))
        max_idx = int(np.argmax(patch_arr))
        top_row, top_col = divmod(max_idx, max(grid_side, 1))
        meta_lines = [
            f"RANK: #{rank_idx + 1}",
            f"ID:   {item.object_id}",
            f"TOP1%: {item.image_score:.4f}",
            f"MAX:   {float(np.max(patch_arr)):.4f}",
            f"CELL:  (r={top_row}, c={top_col})",
        ]
        for line_idx, line in enumerate(meta_lines):
            draw.text(
                (pad, y_top + 16 + line_idx * 22),
                line,
                fill=(203, 213, 225),
                font=font,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}.png")
    try:
        canvas.save(tmp_path, format="PNG")
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return output_path
