"""Phase 1: idempotent local cutout ingestion, SHA-256 verification, and asinh preprocessing."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)

MAX_BATCH_SIZE = 500
LEGACY_SURVEY_FITS_URL = "https://www.legacysurvey.org/viewer/fits-cutout"
_OBJECT_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FITS_BLOCK_BYTES = 2880
_FITS_CARD_BYTES = 80
_FITS_BITPIX_DTYPE: dict[int, str] = {
    8: ">u1",
    16: ">i2",
    32: ">i4",
    -32: ">f4",
    -64: ">f8",
}


class CutoutSpec(BaseModel):
    """Target sky coordinates and survey parameters for a single cutout request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_id: str = Field(min_length=1, max_length=128)
    ra_deg: float = Field(ge=0.0, lt=360.0)
    dec_deg: float = Field(ge=-90.0, le=90.0)
    survey: str = Field(default="ls-dr10", min_length=1)
    pixscale_arcsec: float = Field(default=0.262, gt=0.0, le=10.0)
    size_px: int = Field(default=224, gt=0)

    @field_validator("object_id")
    @classmethod
    def _validate_object_id(cls, value: str) -> str:
        if not _OBJECT_ID_RE.match(value):
            raise ValueError(
                "object_id must match ^[A-Za-z0-9._-]+$ to guarantee safe cache filenames."
            )
        return value

    @field_validator("size_px")
    @classmethod
    def _validate_patch_grid(cls, value: int) -> int:
        if value % 14 != 0:
            raise ValueError("size_px must be a multiple of 14 for DINOv2 patch alignment.")
        return value


class CutoutRecord(BaseModel):
    """Metadata record for an ingested and preprocessed cutout stored on disk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_id: str = Field(min_length=1, max_length=128)
    ra_deg: float = Field(ge=0.0, lt=360.0)
    dec_deg: float = Field(ge=-90.0, le=90.0)
    survey: str = Field(min_length=1)
    pixscale_arcsec: float = Field(gt=0.0, le=10.0)
    size_px: int = Field(gt=0)
    raw_sha256: str
    sha256: str
    raw_path: Path
    cache_path: Path
    masked_fraction: float = Field(ge=0.0, le=1.0)
    preprocess_version: str = Field(default="v1", min_length=1)

    @field_validator("raw_sha256", "sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        if not _SHA256_RE.match(value):
            raise ValueError("Digest must be a 64-character lowercase hexadecimal SHA-256 string.")
        return value

    @field_validator("size_px")
    @classmethod
    def _validate_patch_grid(cls, value: int) -> int:
        if value % 14 != 0:
            raise ValueError("size_px must be a multiple of 14 for DINOv2 patch alignment.")
        return value


class IngestConfig(BaseModel):
    """Configuration for bounded local batch ingestion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cache_dir: Path
    max_batch_size: int = Field(default=256, ge=1, le=MAX_BATCH_SIZE)
    timeout_seconds: float = Field(default=15.0, gt=0.0)
    rate_limit_seconds: float = Field(default=0.1, ge=0.0)
    preprocess_version: str = Field(default="v1", min_length=1)
    asinh_softening: float = Field(default=10.0, gt=0.0)
    clip_percentile: float = Field(default=99.8, gt=50.0, le=100.0)
    bands: str = Field(default="grz", min_length=1)


class CatalogManifest(BaseModel):
    """Persistent SHA-256-verified catalog manifest for idempotent local ingestion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0.0"
    preprocess_version: str = "v1"
    records: tuple[CutoutRecord, ...]
    manifest_sha256: str

    @field_validator("manifest_sha256")
    @classmethod
    def _validate_manifest_sha256(cls, value: str) -> str:
        if not _SHA256_RE.match(value):
            raise ValueError("manifest_sha256 must be a 64-character lowercase hex digest.")
        return value


@dataclass(frozen=True, slots=True)
class PreprocessResult:
    """Output summary from preprocessing a single raw FITS cutout."""

    output_path: Path
    masked_fraction: float
    raw_shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class IngestSummary:
    """Summary of an idempotent ingestion run, distinguishing hits vs network fetches."""

    records: list[CutoutRecord]
    manifest_path: Path
    manifest_sha256: str
    downloaded_count: int
    reprocessed_count: int
    cache_hit_count: int
    failures: tuple[tuple[str, str], ...] = ()


def compute_sha256(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a local file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_manifest_sha256(records: Sequence[CutoutRecord]) -> str:
    """Compute a deterministic SHA-256 digest over canonicalized catalog records."""
    ordered = sorted(records, key=lambda record: record.object_id)
    payload = [record.model_dump(mode="json") for record in ordered]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes) -> Path:
    """Write bytes atomically using a temporary sibling file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return path


def _parse_fits_header_cards(raw_bytes: bytes) -> tuple[dict[str, str], int]:
    """Parse FITS primary header cards and return (header_values, data_offset_bytes)."""
    headers: dict[str, str] = {}
    offset = 0
    total_len = len(raw_bytes)

    while offset + _FITS_BLOCK_BYTES <= total_len:
        block = raw_bytes[offset : offset + _FITS_BLOCK_BYTES]
        offset += _FITS_BLOCK_BYTES
        for card_idx in range(0, _FITS_BLOCK_BYTES, _FITS_CARD_BYTES):
            card = block[card_idx : card_idx + _FITS_CARD_BYTES].decode("ascii", errors="replace")
            keyword = card[:8].strip()
            if keyword == "END":
                return headers, offset
            if card[8:10] == "= ":
                value_part = card[10:].split("/", 1)[0].strip()
                headers[keyword] = value_part

    raise ValueError("Invalid FITS file: missing END keyword in primary header.")


def read_fits_primary_hdu(path: Path) -> NDArray[np.float32]:
    """Read a 2D or 3D FITS Primary HDU into a float32 numpy array."""
    raw_bytes = path.read_bytes()
    headers, data_offset = _parse_fits_header_cards(raw_bytes)

    if headers.get("SIMPLE") != "T":
        raise ValueError(f"Invalid FITS file {path}: SIMPLE keyword must be T.")

    bitpix = int(headers["BITPIX"])
    if bitpix not in _FITS_BITPIX_DTYPE:
        raise ValueError(f"Unsupported FITS BITPIX={bitpix} in {path}.")

    naxis = int(headers["NAXIS"])
    if naxis not in (2, 3):
        raise ValueError(f"Unsupported FITS NAXIS={naxis} in {path}; expected 2 or 3.")

    # FITS stores axes in Fortran order (NAXIS1 = width, NAXIS2 = height, NAXIS3 = channels).
    axis_sizes = [int(headers[f"NAXIS{idx}"]) for idx in range(1, naxis + 1)]
    numpy_shape = tuple(reversed(axis_sizes))

    dtype = np.dtype(_FITS_BITPIX_DTYPE[bitpix])
    element_count = int(np.prod(numpy_shape))
    expected_bytes = element_count * dtype.itemsize
    data_bytes = raw_bytes[data_offset : data_offset + expected_bytes]
    if len(data_bytes) < expected_bytes:
        raise ValueError(
            f"Truncated FITS payload in {path}: expected {expected_bytes} bytes, "
            f"got {len(data_bytes)}."
        )

    array = np.frombuffer(data_bytes, dtype=dtype).reshape(numpy_shape).astype(np.float32)
    bscale = float(headers.get("BSCALE", "1.0"))
    bzero = float(headers.get("BZERO", "0.0"))
    if bscale != 1.0 or bzero != 0.0:
        array = (array * np.float32(bscale)) + np.float32(bzero)
    return array


def write_fits_primary_hdu(path: Path, data: NDArray[np.floating[Any]]) -> Path:
    """Write a 2D or 3D float32 numpy array as a valid FITS Primary HDU atomically."""
    if data.ndim not in (2, 3):
        raise ValueError(f"FITS Primary HDU requires 2D or 3D array, got shape {data.shape}.")

    float_data = np.asarray(data, dtype=">f4")
    # Reverse numpy shape (C, H, W) -> FITS (NAXIS1=W, NAXIS2=H, NAXIS3=C).
    fits_axes = list(reversed(float_data.shape))

    cards = [
        f"{'SIMPLE':<8}= {'T':>20}".ljust(_FITS_CARD_BYTES),
        f"{'BITPIX':<8}= {-32:>20}".ljust(_FITS_CARD_BYTES),
        f"{'NAXIS':<8}= {len(fits_axes):>20}".ljust(_FITS_CARD_BYTES),
    ]
    for idx, axis_len in enumerate(fits_axes, start=1):
        cards.append(f"{f'NAXIS{idx}':<8}= {axis_len:>20}".ljust(_FITS_CARD_BYTES))
    cards.append("END".ljust(_FITS_CARD_BYTES))

    header_bytes = "".join(cards).encode("ascii")
    header_pad = (-len(header_bytes)) % _FITS_BLOCK_BYTES
    header_bytes += b" " * header_pad

    payload_bytes = float_data.tobytes(order="C")
    payload_pad = (-len(payload_bytes)) % _FITS_BLOCK_BYTES
    payload_bytes += b"\x00" * payload_pad

    return _atomic_write_bytes(path, header_bytes + payload_bytes)


def _to_rgb_flux(raw: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert a 2D (H, W) or 3-band (3, H, W) FITS array into (H, W, 3) RGB flux."""
    if raw.ndim == 2:
        return np.repeat(raw[:, :, np.newaxis], 3, axis=2)
    if raw.ndim == 3 and raw.shape[0] == 3:
        # Legacy Surveys FITS cutouts store bands in [g, r, z] order -> map to RGB = [z, r, g].
        return np.stack((raw[2], raw[1], raw[0]), axis=-1)
    if raw.ndim == 3 and raw.shape[2] == 3:
        return raw
    raise ValueError(f"Unsupported cutout array shape {raw.shape}; expected (H, W) or (3, H, W).")


def compute_masked_fraction(rgb_flux: NDArray[np.float32]) -> tuple[NDArray[np.bool_], float]:
    """Identify non-finite or completely zero-masked spatial pixels and return their fraction."""
    finite_mask = np.all(np.isfinite(rgb_flux), axis=-1)
    nonzero_mask = np.any(rgb_flux != 0.0, axis=-1)
    valid_mask = finite_mask & nonzero_mask
    masked_fraction = float(1.0 - np.mean(valid_mask, dtype=np.float64))
    return valid_mask, masked_fraction


def linear_preview(rgb_flux: NDArray[np.float32]) -> NDArray[np.uint8]:
    """Render a naive linear min-max uint8 preview to illustrate raw dynamic range collapse."""
    valid_mask, _ = compute_masked_fraction(rgb_flux)
    clean = np.where(np.isfinite(rgb_flux), rgb_flux, 0.0)
    if not np.any(valid_mask):
        return np.zeros(clean.shape, dtype=np.uint8)

    valid_values = clean[valid_mask]
    low = float(np.min(valid_values))
    high = float(np.max(valid_values))
    if high <= low:
        return np.zeros(clean.shape, dtype=np.uint8)

    scaled = np.clip((clean - low) / (high - low), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def asinh_stretch(
    rgb_flux: NDArray[np.float32],
    *,
    softening: float = 10.0,
    clip_percentile: float = 99.8,
) -> NDArray[np.uint8]:
    """Apply a color-preserving Lupton-style asinh stretch to astronomical RGB flux."""
    if softening <= 0.0:
        raise ValueError("softening must be strictly positive.")

    valid_mask, _ = compute_masked_fraction(rgb_flux)
    clean = np.where(np.isfinite(rgb_flux), rgb_flux, 0.0).astype(np.float32)
    if not np.any(valid_mask):
        return np.zeros(clean.shape, dtype=np.uint8)

    # Subtract sky background per channel using robust median over valid pixels.
    bg_subtracted = np.empty_like(clean)
    channel_scales: list[float] = []
    for channel_idx in range(3):
        channel_valid = clean[:, :, channel_idx][valid_mask]
        median_bg = float(np.median(channel_valid))
        mad = float(np.median(np.abs(channel_valid - median_bg)))
        sigma = max(1.4826 * mad, 1e-6)
        channel_scales.append(sigma)
        bg_subtracted[:, :, channel_idx] = np.where(
            valid_mask,
            np.maximum(clean[:, :, channel_idx] - median_bg, 0.0),
            0.0,
        )

    noise_scale = max(float(np.median(channel_scales)), 1e-6)
    intensity = np.mean(bg_subtracted, axis=-1)
    valid_intensity = intensity[valid_mask]
    max_intensity = max(float(np.percentile(valid_intensity, clip_percentile)), noise_scale * 5.0)

    denom = float(np.arcsinh(softening * max_intensity / noise_scale))
    if denom <= 0.0:
        return np.zeros(clean.shape, dtype=np.uint8)

    stretched_intensity = np.arcsinh(softening * intensity / noise_scale) / denom
    gain = np.where(intensity > 1e-12, stretched_intensity / np.maximum(intensity, 1e-12), 0.0)
    rgb_stretched = np.clip(bg_subtracted * gain[:, :, np.newaxis], 0.0, 1.0)
    return (rgb_stretched * 255.0).astype(np.uint8)


def preprocess_cutout_with_stats(
    raw_path: Path,
    output_path: Path,
    target_size_px: int = 224,
    *,
    softening: float = 10.0,
    clip_percentile: float = 99.8,
) -> PreprocessResult:
    """Preprocess a raw FITS cutout into a DINOv2-ready RGB PNG and return mask statistics."""
    if target_size_px <= 0 or target_size_px % 14 != 0:
        raise ValueError("target_size_px must be a positive multiple of 14.")

    raw_array = read_fits_primary_hdu(raw_path)
    rgb_flux = _to_rgb_flux(raw_array)
    _, masked_fraction = compute_masked_fraction(rgb_flux)
    rgb_u8 = asinh_stretch(rgb_flux, softening=softening, clip_percentile=clip_percentile)

    image = Image.fromarray(rgb_u8, mode="RGB")
    if image.size != (target_size_px, target_size_px):
        image = image.resize((target_size_px, target_size_px), resample=Image.Resampling.BICUBIC)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}.png")
    try:
        image.save(tmp_path, format="PNG")
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return PreprocessResult(
        output_path=output_path,
        masked_fraction=masked_fraction,
        raw_shape=tuple(raw_array.shape),
    )


def preprocess_cutout(
    raw_path: Path,
    output_path: Path,
    target_size_px: int = 224,
    *,
    softening: float = 10.0,
    clip_percentile: float = 99.8,
) -> Path:
    """Apply deterministic asinh stretching and resizing to a DINOv2-compatible grid."""
    result = preprocess_cutout_with_stats(
        raw_path,
        output_path,
        target_size_px=target_size_px,
        softening=softening,
        clip_percentile=clip_percentile,
    )
    return result.output_path


def build_legacy_survey_url(spec: CutoutSpec, bands: str = "grz") -> str:
    """Build the public DESI Legacy Imaging Surveys DR10 FITS cutout URL."""
    return (
        f"{LEGACY_SURVEY_FITS_URL}"
        f"?ra={spec.ra_deg:.7f}"
        f"&dec={spec.dec_deg:.7f}"
        f"&layer={spec.survey}"
        f"&pixscale={spec.pixscale_arcsec:.4f}"
        f"&size={spec.size_px}"
        f"&bands={bands}"
    )


def load_specs_from_json(path: Path) -> list[CutoutSpec]:
    """Load and validate CutoutSpec entries from a JSON catalog fixture."""
    raw_items: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    allowed_fields = set(CutoutSpec.model_fields)
    specs: list[CutoutSpec] = []
    for item in raw_items:
        filtered = {key: value for key, value in item.items() if key in allowed_fields}
        specs.append(CutoutSpec.model_validate(filtered))
    return specs


def load_manifest(manifest_path: Path) -> CatalogManifest | None:
    """Load an existing CatalogManifest from disk, returning None if absent."""
    if not manifest_path.exists():
        return None
    manifest = CatalogManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    expected_digest = compute_manifest_sha256(manifest.records)
    if manifest.manifest_sha256 != expected_digest:
        raise ValueError(
            f"Manifest integrity check failed for {manifest_path}: "
            f"expected {expected_digest}, got {manifest.manifest_sha256}."
        )
    return manifest


def save_manifest(manifest: CatalogManifest, manifest_path: Path) -> Path:
    """Persist a CatalogManifest atomically with pretty-printed JSON."""
    payload = (manifest.model_dump_json(indent=2) + "\n").encode("utf-8")
    return _atomic_write_bytes(manifest_path, payload)


def _same_sky_request(spec: CutoutSpec, existing: CutoutRecord) -> bool:
    """Check whether a record's raw FITS was downloaded for the same pixels as ``spec``."""
    return (
        existing.ra_deg == spec.ra_deg
        and existing.dec_deg == spec.dec_deg
        and existing.survey == spec.survey
        and existing.pixscale_arcsec == spec.pixscale_arcsec
        and existing.size_px == spec.size_px
    )


def _matches_existing_record(
    spec: CutoutSpec,
    existing: CutoutRecord | None,
    preprocess_version: str,
) -> bool:
    """Check whether an existing manifest record matches the requested spec and version."""
    if existing is None:
        return False
    return _same_sky_request(spec, existing) and existing.preprocess_version == preprocess_version


def _download_cutout(
    client: httpx.Client,
    spec: CutoutSpec,
    raw_path: Path,
    bands: str,
) -> None:
    """Download a FITS cutout atomically over HTTP and validate its Primary HDU."""
    url = build_legacy_survey_url(spec, bands=bands)
    response = client.get(url)
    response.raise_for_status()
    # Validate in a temporary file so a corrupted response never replaces a cached FITS.
    tmp_path = raw_path.with_name(f".{raw_path.name}.download.{os.getpid()}")
    try:
        tmp_path.write_bytes(response.content)
        read_fits_primary_hdu(tmp_path)
        os.replace(tmp_path, raw_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def ingest_catalog(
    specs: Sequence[CutoutSpec],
    config: IngestConfig,
    *,
    client: httpx.Client | None = None,
) -> IngestSummary:
    """Download or reuse cached cutouts idempotently for a bounded coordinate batch.

    A cutout that cannot be downloaded or decoded is listed in ``IngestSummary.failures`` and
    the rest of the batch goes on; the first error is raised only when no cutout succeeds.
    The manifest keeps earlier records that are not part of this batch.
    """
    if len(specs) > config.max_batch_size:
        raise ValueError(
            f"Batch size {len(specs)} exceeds configured max_batch_size={config.max_batch_size}."
        )

    seen_ids: set[str] = set()
    for spec in specs:
        if spec.object_id in seen_ids:
            raise ValueError(f"Duplicate object_id in batch: {spec.object_id}")
        seen_ids.add(spec.object_id)

    raw_dir = config.cache_dir / "raw"
    processed_dir = config.cache_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = config.cache_dir / "manifest.json"
    existing_manifest = load_manifest(manifest_path)
    existing_by_id: dict[str, CutoutRecord] = (
        {record.object_id: record for record in existing_manifest.records}
        if existing_manifest is not None
        else {}
    )

    records: list[CutoutRecord] = []
    failures: list[tuple[str, str]] = []
    first_error: Exception | None = None
    downloaded_count = 0
    reprocessed_count = 0
    cache_hit_count = 0
    network_calls = 0
    manifest_by_id = dict(existing_by_id)

    def persist_manifest() -> str:
        kept = tuple(manifest_by_id.values())
        digest = compute_manifest_sha256(kept)
        manifest = CatalogManifest(
            preprocess_version=config.preprocess_version,
            records=kept,
            manifest_sha256=digest,
        )
        save_manifest(manifest, manifest_path)
        return digest

    owns_client = client is None
    active_client = (
        httpx.Client(timeout=config.timeout_seconds, follow_redirects=True)
        if client is None
        else client
    )

    try:
        for spec in specs:
            raw_path = raw_dir / f"{spec.object_id}.fits"
            proc_path = processed_dir / f"{spec.object_id}.png"
            existing = existing_by_id.get(spec.object_id)

            if (
                _matches_existing_record(spec, existing, config.preprocess_version)
                and existing is not None
                and raw_path.exists()
                and proc_path.exists()
                and compute_sha256(raw_path) == existing.raw_sha256
                and compute_sha256(proc_path) == existing.sha256
            ):
                records.append(existing)
                cache_hit_count += 1
                continue

            # The entry is about to be rebuilt: drop it until the new one is complete.
            manifest_by_id.pop(spec.object_id, None)
            raw_is_reusable = False
            if raw_path.exists():
                if existing is not None:
                    raw_is_reusable = (
                        _same_sky_request(spec, existing)
                        and compute_sha256(raw_path) == existing.raw_sha256
                    )
                else:
                    # Allow pre-seeded local FITS files (e.g. offline synthetic runs) without HTTP.
                    try:
                        read_fits_primary_hdu(raw_path)
                        raw_is_reusable = True
                    except ValueError:
                        raw_is_reusable = False

            try:
                if not raw_is_reusable:
                    # If the download fails, a stale file must not be taken for these pixels later.
                    raw_path.unlink(missing_ok=True)
                    if network_calls > 0 and config.rate_limit_seconds > 0.0:
                        time.sleep(config.rate_limit_seconds)
                    network_calls += 1
                    _download_cutout(active_client, spec, raw_path, bands=config.bands)
                    downloaded_count += 1
                else:
                    reprocessed_count += 1

                prep = preprocess_cutout_with_stats(
                    raw_path,
                    proc_path,
                    target_size_px=spec.size_px,
                    softening=config.asinh_softening,
                    clip_percentile=config.clip_percentile,
                )
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("Ingestion failed for %s: %s", spec.object_id, exc)
                if not raw_is_reusable:
                    raw_path.unlink(missing_ok=True)
                failures.append((spec.object_id, str(exc)))
                first_error = first_error or exc
                continue

            record = CutoutRecord(
                object_id=spec.object_id,
                ra_deg=spec.ra_deg,
                dec_deg=spec.dec_deg,
                survey=spec.survey,
                pixscale_arcsec=spec.pixscale_arcsec,
                size_px=spec.size_px,
                raw_sha256=compute_sha256(raw_path),
                sha256=compute_sha256(proc_path),
                raw_path=raw_path,
                cache_path=proc_path,
                masked_fraction=prep.masked_fraction,
                preprocess_version=config.preprocess_version,
            )
            records.append(record)
            manifest_by_id[spec.object_id] = record
    finally:
        if owns_client:
            active_client.close()
        # Persist even when interrupted, so finished downloads are never forgotten.
        manifest_digest = persist_manifest()

    if first_error is not None and not records:
        raise first_error

    return IngestSummary(
        records=records,
        manifest_path=manifest_path,
        manifest_sha256=manifest_digest,
        downloaded_count=downloaded_count,
        reprocessed_count=reprocessed_count,
        cache_hit_count=cache_hit_count,
        failures=tuple(failures),
    )


def fetch_cutout_batch(
    specs: Sequence[CutoutSpec],
    config: IngestConfig,
    *,
    client: httpx.Client | None = None,
) -> list[CutoutRecord]:
    """Download or reuse cached cutouts idempotently for a bounded coordinate batch."""
    return ingest_catalog(specs, config, client=client).records


def render_contact_sheet(
    records: Sequence[CutoutRecord],
    output_path: Path,
    *,
    max_items: int = 10,
) -> Path:
    """Render a side-by-side contact sheet comparing linear raw previews vs asinh stretches."""
    selected = list(records[:max_items])
    if not selected:
        raise ValueError("Cannot render contact sheet from an empty record sequence.")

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
        "SKY-OUTLIER PHASE 1 | LINEAR RAW VS ASINH STRETCH (DINOV2 INPUT)",
        fill=(226, 232, 240),
        font=font,
    )
    draw.text((pad + meta_w, 28), "LINEAR RAW", fill=(148, 163, 184), font=font)
    draw.text(
        (pad + meta_w + thumb_px + pad, 28),
        "ASINH STRETCH",
        fill=(148, 163, 184),
        font=font,
    )

    for idx, record in enumerate(selected):
        y_top = header_h + idx * row_h
        raw_array = read_fits_primary_hdu(record.raw_path)
        raw_rgb = linear_preview(_to_rgb_flux(raw_array))
        raw_img = Image.fromarray(raw_rgb, mode="RGB").resize(
            (thumb_px, thumb_px),
            resample=Image.Resampling.BILINEAR,
        )
        proc_img = (
            Image.open(record.cache_path)
            .convert("RGB")
            .resize(
                (thumb_px, thumb_px),
                resample=Image.Resampling.BILINEAR,
            )
        )

        x_raw = pad + meta_w
        x_proc = x_raw + thumb_px + pad
        canvas.paste(raw_img, (x_raw, y_top))
        canvas.paste(proc_img, (x_proc, y_top))
        draw.rectangle(
            [x_raw, y_top, x_raw + thumb_px - 1, y_top + thumb_px - 1],
            outline=(42, 46, 53),
        )
        draw.rectangle(
            [x_proc, y_top, x_proc + thumb_px - 1, y_top + thumb_px - 1],
            outline=(42, 46, 53),
        )

        meta_lines = [
            f"ID:   {record.object_id}",
            f"RA:   {record.ra_deg:.4f} deg",
            f"DEC:  {record.dec_deg:+.4f} deg",
            f"MASK: {record.masked_fraction * 100:.1f}%",
            f"SHA:  {record.sha256[:12]}...",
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
