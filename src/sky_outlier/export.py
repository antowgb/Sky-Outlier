"""Phase 5: frozen static JSON/Parquet and WebP thumbnail bundle export."""

from __future__ import annotations

import gzip
import importlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from sky_outlier.engine import EmbeddingBundle, PatchAnomalyResult
from sky_outlier.feedback import AdjustedScore, FeedbackLabel
from sky_outlier.ingest import CutoutRecord
from sky_outlier.peak import PeakPosition
from sky_outlier.verify import (
    AbstentionReason,
    CatalogSource,
    VerificationResult,
    VerificationStatus,
)


class ExportConfig(BaseModel):
    """Output paths and compression budget for the static 3D showcase bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    output_dir: Path
    schema_version: str = Field(default="1.3.0", min_length=1)
    webp_quality: int = Field(default=82, ge=1, le=100)
    write_parquet: bool = False
    backbone_name: str = Field(default="dinov2_vits14", min_length=1)
    survey: str = Field(default="ls-dr10", min_length=1)
    max_masked_fraction: float = Field(default=0.15, ge=0.0, le=1.0)


class ExportTopMatch(BaseModel):
    """Closest external catalog counterpart serialized for the 3D showcase."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    catalog: str
    identifier: str
    object_type: str
    separation_arcsec: float


class ExportItem(BaseModel):
    """Single cutout record serialized inside catalog.json."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_id: str
    ra_deg: float
    dec_deg: float
    raw_score: float
    adjusted_score: float
    status: VerificationStatus
    abstention_reason: AbstentionReason | None = None
    verified: bool | None = None
    top_match: ExportTopMatch | None = None
    coords_3d: tuple[float, float, float]
    embedding_3d: tuple[float, float, float] | None = None
    thumbnail_webp: str
    heatmap_webp: str | None = None
    ra_center: float | None = None
    dec_center: float | None = None
    ra_peak: float | None = None
    dec_peak: float | None = None
    peak_xy: tuple[float, float] | None = None
    peak_snr: float | None = None
    feedback_label: FeedbackLabel | None = None
    verified_sources: tuple[CatalogSource, ...] = ()


class ExportCatalog(BaseModel):
    """Top-level versioned JSON schema consumed by the static 3D web showcase."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str
    generated_at: str
    survey: str
    backbone: str
    items: tuple[ExportItem, ...]


@dataclass(frozen=True, slots=True)
class ExportManifest:
    """Summary of exported static assets for the frontend 3D sky viewer."""

    schema_version: str
    catalog_json_path: Path
    thumbnails_dir: Path
    item_count: int
    heatmaps_dir: Path | None = None
    parquet_path: Path | None = None
    catalog_gzip_bytes: int = 0
    max_thumbnail_bytes: int = 0


def sky_to_unit_xyz(ra_deg: float, dec_deg: float) -> tuple[float, float, float]:
    """Project ICRS (RA, Dec) degrees onto the 3D unit celestial sphere."""
    ra_rad = math.radians(ra_deg)
    dec_rad = math.radians(dec_deg)
    cos_dec = math.cos(dec_rad)
    return (
        round(cos_dec * math.cos(ra_rad), 6),
        round(cos_dec * math.sin(ra_rad), 6),
        round(math.sin(dec_rad), 6),
    )


def project_embeddings_pca_3d(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    """Project (N, D) embeddings deterministically into [-1, 1]^3 via SVD PCA."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {arr.shape}.")
    n_items, n_dims = arr.shape
    if n_items == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if n_items == 1 or n_dims == 0:
        return np.zeros((n_items, 3), dtype=np.float32)

    centered = arr - np.mean(arr, axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    n_components = min(3, vh.shape[0])
    basis = vh[:n_components].copy()

    # Enforce deterministic sign convention per component so projections stay stable.
    for row_idx in range(n_components):
        max_col = int(np.argmax(np.abs(basis[row_idx])))
        if basis[row_idx, max_col] < 0.0:
            basis[row_idx] *= -1.0

    projected = centered @ basis.T
    if n_components < 3:
        pad = np.zeros((n_items, 3 - n_components), dtype=np.float64)
        projected = np.concatenate((projected, pad), axis=1)

    max_abs = float(np.max(np.abs(projected)))
    if max_abs > 1e-12:
        projected = projected / max_abs
    return np.ascontiguousarray(np.round(projected, 6), dtype=np.float32)


def encode_webp(source_path: Path, output_path: Path, *, quality: int = 82) -> Path:
    """Convert an RGB PNG image into a compressed WebP asset atomically."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}.webp")
    try:
        with Image.open(source_path) as img:
            rgb = img.convert("RGB")
            rgb.save(tmp_path, format="WEBP", quality=quality, method=6)
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return output_path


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


def _parquet_rows(items: Sequence[ExportItem]) -> list[dict[str, Any]]:
    """Flatten ExportItem records into typed Parquet-ready row dictionaries."""
    rows: list[dict[str, Any]] = []
    for item in items:
        rows.append(
            {
                "object_id": item.object_id,
                "ra_deg": item.ra_deg,
                "dec_deg": item.dec_deg,
                "raw_score": item.raw_score,
                "adjusted_score": item.adjusted_score,
                "status": item.status,
                "abstention_reason": item.abstention_reason,
                "verified": item.verified,
                "top_match_catalog": item.top_match.catalog if item.top_match else None,
                "top_match_identifier": item.top_match.identifier if item.top_match else None,
                "top_match_object_type": item.top_match.object_type if item.top_match else None,
                "top_match_separation_arcsec": (
                    item.top_match.separation_arcsec if item.top_match else None
                ),
                "coord_x": item.coords_3d[0],
                "coord_y": item.coords_3d[1],
                "coord_z": item.coords_3d[2],
                "emb_x": item.embedding_3d[0] if item.embedding_3d else None,
                "emb_y": item.embedding_3d[1] if item.embedding_3d else None,
                "emb_z": item.embedding_3d[2] if item.embedding_3d else None,
                "thumbnail_webp": item.thumbnail_webp,
                "heatmap_webp": item.heatmap_webp,
                "ra_center": item.ra_center,
                "dec_center": item.dec_center,
                "ra_peak": item.ra_peak,
                "dec_peak": item.dec_peak,
                "peak_x": item.peak_xy[0] if item.peak_xy else None,
                "peak_y": item.peak_xy[1] if item.peak_xy else None,
                "peak_snr": item.peak_snr,
                "feedback_label": item.feedback_label,
                "verified_sources": list(item.verified_sources),
            }
        )
    return rows


def _write_parquet(items: Sequence[ExportItem], output_path: Path) -> Path:
    """Write exported items as a typed Parquet table using pyarrow (lazy import)."""
    try:
        pa = importlib.import_module("pyarrow")
        pq = importlib.import_module("pyarrow.parquet")
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required when write_parquet=True. "
            "Install export extras with: uv sync --python 3.12 --extra export --extra dev"
        ) from exc

    table = pa.Table.from_pylist(_parquet_rows(items))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}.parquet")
    try:
        pq.write_table(table, tmp_path)
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return output_path


def export_static_bundle(
    records: Sequence[CutoutRecord],
    verifications: Sequence[VerificationResult],
    config: ExportConfig,
    *,
    patch_results: Sequence[PatchAnomalyResult] | None = None,
    adjusted_scores: Sequence[AdjustedScore] | None = None,
    embeddings: EmbeddingBundle | None = None,
    heatmaps_dir: Path | None = None,
    peaks: Mapping[str, PeakPosition] | None = None,
    feedback_labels: Mapping[str, FeedbackLabel] | None = None,
) -> ExportManifest:
    """Generate a frozen static JSON/WebP bundle for the local showcase."""
    if not records:
        raise ValueError("records must not be empty when exporting a static bundle.")

    verif_by_id = {item.object_id: item for item in verifications}
    patch_by_id = {item.object_id: item for item in patch_results} if patch_results else {}
    adj_by_id = {item.object_id: item for item in adjusted_scores} if adjusted_scores else {}

    emb_3d_by_id: dict[str, tuple[float, float, float]] = {}
    backbone_name = config.backbone_name
    if embeddings is not None:
        backbone_name = embeddings.backbone_name
        projected = project_embeddings_pca_3d(embeddings.cls_embeddings)
        for idx, obj_id in enumerate(embeddings.object_ids):
            vec = projected[idx]
            emb_3d_by_id[obj_id] = (float(vec[0]), float(vec[1]), float(vec[2]))

    thumbnails_dir = config.output_dir / "thumbnails"
    out_heatmaps_dir = config.output_dir / "heatmaps"
    thumbnails_dir.mkdir(parents=True, exist_ok=True)

    exported_items: list[ExportItem] = []
    max_thumb_bytes = 0
    wrote_heatmaps = False

    for record in records:
        adj = adj_by_id.get(record.object_id)
        patch_res = patch_by_id.get(record.object_id)

        raw_score = (
            adj.raw_score
            if adj is not None
            else (patch_res.image_score if patch_res is not None else 0.0)
        )
        adjusted_score = adj.adjusted_score if adj is not None else raw_score
        if not (math.isfinite(raw_score) and math.isfinite(adjusted_score)):
            raise ValueError(f"Non-finite anomaly score for object_id={record.object_id}.")

        verif = verif_by_id.get(record.object_id)
        # verified == a SIMBAD/NED query actually succeeded for this cutout.
        verified = verif is not None and verif.status in ("catalogued", "uncatalogued")
        if verif is not None:
            status: VerificationStatus = verif.status
            abstention_reason = verif.abstention_reason
            top_match = (
                ExportTopMatch(
                    catalog=verif.matches[0].catalog,
                    identifier=verif.matches[0].identifier,
                    object_type=verif.matches[0].object_type,
                    separation_arcsec=round(verif.matches[0].separation_arcsec, 4),
                )
                if verif.matches
                else None
            )
        else:
            status = "abstained"
            abstention_reason = (
                "masked_pixels"
                if record.masked_fraction > config.max_masked_fraction
                else "not_verified"
            )
            top_match = None

        thumb_name = f"{record.object_id}.webp"
        thumb_path = thumbnails_dir / thumb_name
        encode_webp(record.cache_path, thumb_path, quality=config.webp_quality)
        max_thumb_bytes = max(max_thumb_bytes, thumb_path.stat().st_size)

        hm_source: Path | None = None
        if patch_res is not None and patch_res.heatmap_path is not None:
            hm_source = patch_res.heatmap_path
        elif heatmaps_dir is not None:
            candidate_hm = heatmaps_dir / f"{record.object_id}_heatmap.png"
            if candidate_hm.exists():
                hm_source = candidate_hm

        hm_rel: str | None = None
        if hm_source is not None and hm_source.exists():
            hm_out = out_heatmaps_dir / f"{record.object_id}.webp"
            encode_webp(hm_source, hm_out, quality=config.webp_quality)
            hm_rel = f"heatmaps/{record.object_id}.webp"
            wrote_heatmaps = True

        peak = peaks.get(record.object_id) if peaks else None
        exported_items.append(
            ExportItem(
                object_id=record.object_id,
                ra_deg=record.ra_deg,
                dec_deg=record.dec_deg,
                raw_score=round(raw_score, 6),
                adjusted_score=round(adjusted_score, 6),
                status=status,
                abstention_reason=abstention_reason,
                verified=verified,
                top_match=top_match,
                coords_3d=sky_to_unit_xyz(record.ra_deg, record.dec_deg),
                embedding_3d=emb_3d_by_id.get(record.object_id),
                thumbnail_webp=f"thumbnails/{thumb_name}",
                heatmap_webp=hm_rel,
                ra_center=record.ra_deg,
                dec_center=record.dec_deg,
                ra_peak=round(peak.ra_deg, 7) if peak else None,
                dec_peak=round(peak.dec_deg, 7) if peak else None,
                peak_xy=(peak.x_frac, peak.y_frac) if peak else None,
                peak_snr=round(peak.snr, 2) if peak else None,
                feedback_label=(feedback_labels or {}).get(record.object_id),
                verified_sources=verif.verified_sources if verif is not None else (),
            )
        )

    exported_items.sort(key=lambda item: (-item.adjusted_score, item.object_id))

    catalog = ExportCatalog(
        schema_version=config.schema_version,
        generated_at=datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        survey=config.survey,
        backbone=backbone_name,
        items=tuple(exported_items),
    )
    catalog_json_text = (
        json.dumps(catalog.model_dump(mode="json"), indent=2, allow_nan=False) + "\n"
    )
    catalog_json_path = config.output_dir / "catalog.json"
    _atomic_write_text(catalog_json_path, catalog_json_text)
    catalog_gzip_bytes = len(gzip.compress(catalog_json_text.encode("utf-8")))

    parquet_path: Path | None = None
    if config.write_parquet:
        parquet_path = _write_parquet(exported_items, config.output_dir / "catalog.parquet")

    return ExportManifest(
        schema_version=config.schema_version,
        catalog_json_path=catalog_json_path,
        thumbnails_dir=thumbnails_dir,
        item_count=len(exported_items),
        heatmaps_dir=out_heatmaps_dir if wrote_heatmaps else None,
        parquet_path=parquet_path,
        catalog_gzip_bytes=catalog_gzip_bytes,
        max_thumbnail_bytes=max_thumb_bytes,
    )
