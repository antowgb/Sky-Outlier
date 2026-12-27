"""Offline unit tests for Phase 1 ingestion, FITS I/O, asinh stretch, and SHA-256 caching."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from sky_outlier.ingest import (
    MAX_BATCH_SIZE,
    CutoutSpec,
    IngestConfig,
    asinh_stretch,
    compute_manifest_sha256,
    compute_masked_fraction,
    compute_sha256,
    ingest_catalog,
    linear_preview,
    load_manifest,
    load_specs_from_json,
    preprocess_cutout,
    preprocess_cutout_with_stats,
    read_fits_primary_hdu,
    render_contact_sheet,
    write_fits_primary_hdu,
)

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "sample_catalog.json"


def _make_fits_bytes(tmp_path: Path, data: np.ndarray, name: str = "sample.fits") -> bytes:
    """Create a valid FITS Primary HDU payload in memory via temporary file."""
    target = tmp_path / name
    write_fits_primary_hdu(target, data)
    return target.read_bytes()


def test_cutout_spec_and_config_validation() -> None:
    """Reject out-of-range coordinates, unsafe IDs, non-patch grids, and oversized batches."""
    with pytest.raises(ValidationError):
        CutoutSpec(object_id="../escape", ra_deg=10.0, dec_deg=0.0)

    with pytest.raises(ValidationError):
        CutoutSpec(object_id="bad-ra", ra_deg=360.0, dec_deg=0.0)

    with pytest.raises(ValidationError):
        CutoutSpec(object_id="bad-dec", ra_deg=10.0, dec_deg=-91.0)

    with pytest.raises(ValidationError):
        CutoutSpec(object_id="bad-grid", ra_deg=10.0, dec_deg=0.0, size_px=200)

    with pytest.raises(ValidationError):
        IngestConfig(cache_dir=Path("data/tmp"), max_batch_size=MAX_BATCH_SIZE + 1)


def test_fits_roundtrip_and_nan_preservation(tmp_path: Path) -> None:
    """Verify 2D and 3D FITS round-trips preserve shape, values, and NaNs."""
    cube = np.arange(3 * 16 * 16, dtype=np.float32).reshape(3, 16, 16)
    cube[0, 0, 0] = np.nan
    fits_path = tmp_path / "cube.fits"
    write_fits_primary_hdu(fits_path, cube)

    loaded = read_fits_primary_hdu(fits_path)
    assert loaded.shape == (3, 16, 16)
    assert np.isnan(loaded[0, 0, 0])
    assert np.allclose(loaded[1:], cube[1:])


def test_asinh_stretch_handles_nan_masks_and_reveals_faint_structure(tmp_path: Path) -> None:
    """Ensure NaN/masked pixels do not corrupt output and faint features beat linear scaling."""
    size = 112
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    radius = np.sqrt((xx - 56.0) ** 2 + (yy - 56.0) ** 2 + 1.0)

    # Extreme core (200.0) + faint outer ring (0.6) on a subtle sky background.
    signal = 200.0 * np.exp(-radius / 2.5) + 0.6 * np.exp(-((radius - 32.0) ** 2) / 16.0)
    cube = np.stack((signal, signal, signal), axis=0).astype(np.float32)
    cube[:, :14, :] = np.nan  # 12.5% masked border

    rgb_flux = np.stack((cube[2], cube[1], cube[0]), axis=-1)
    _, masked_fraction = compute_masked_fraction(rgb_flux)
    assert masked_fraction == pytest.approx(14.0 / size, abs=1e-4)

    lin_u8 = linear_preview(rgb_flux)
    asinh_u8 = asinh_stretch(rgb_flux, softening=12.0)

    # Ring pixels at r~32 should be much brighter after asinh stretch than naive linear scaling.
    ring_mask = (radius > 30.0) & (radius < 34.0) & (yy >= 14)
    assert float(np.mean(asinh_u8[:, :, 0][ring_mask])) > float(
        np.mean(lin_u8[:, :, 0][ring_mask]) * 5.0
    )
    assert np.all(asinh_u8[:14, :, :] == 0)

    raw_fits = tmp_path / "galaxy.fits"
    out_png = tmp_path / "galaxy.png"
    write_fits_primary_hdu(raw_fits, cube)
    prep = preprocess_cutout_with_stats(raw_fits, out_png, target_size_px=224)

    assert prep.masked_fraction == pytest.approx(14.0 / size, abs=1e-4)
    with Image.open(out_png) as img:
        assert img.size == (224, 224)
        assert img.mode == "RGB"

    # Deterministic preprocessing: identical input yields identical SHA-256.
    out_png_2 = tmp_path / "galaxy_copy.png"
    preprocess_cutout(raw_fits, out_png_2, target_size_px=224)
    assert compute_sha256(out_png) == compute_sha256(out_png_2)


def test_ingest_catalog_idempotency_and_corruption_recovery(tmp_path: Path) -> None:
    """Verify HTTP is called once, cached on repeat runs, and corrupted PNGs reprocess locally."""
    fits_payload = _make_fits_bytes(
        tmp_path,
        np.ones((3, 56, 56), dtype=np.float32) * 2.5,
        name="template.fits",
    )
    http_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls.append(str(request.url))
        return httpx.Response(status_code=200, content=fits_payload)

    specs = load_specs_from_json(FIXTURE_PATH)
    config = IngestConfig(cache_dir=tmp_path / "cache", rate_limit_seconds=0.0)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        run1 = ingest_catalog(specs, config, client=client)
        assert run1.downloaded_count == len(specs)
        assert run1.cache_hit_count == 0
        assert len(http_calls) == len(specs)
        assert run1.manifest_path.exists()
        assert run1.manifest_sha256 == compute_manifest_sha256(run1.records)

        # Second run: 100% cache hits, zero HTTP requests.
        run2 = ingest_catalog(specs, config, client=client)
        assert run2.downloaded_count == 0
        assert run2.reprocessed_count == 0
        assert run2.cache_hit_count == len(specs)
        assert len(http_calls) == len(specs)
        assert run2.manifest_sha256 == run1.manifest_sha256

        # Corrupt one processed PNG: must reprocess locally without any HTTP call.
        corrupted_png = run2.records[0].cache_path
        corrupted_png.write_bytes(b"corrupted-png-bytes")
        run3 = ingest_catalog(specs, config, client=client)
        assert run3.downloaded_count == 0
        assert run3.reprocessed_count == 1
        assert run3.cache_hit_count == len(specs) - 1
        assert len(http_calls) == len(specs)


def test_ingest_rejects_duplicate_ids_and_oversized_batches(tmp_path: Path) -> None:
    """Reject duplicate object_ids and batches larger than max_batch_size."""
    dup = CutoutSpec(object_id="dup-1", ra_deg=10.0, dec_deg=10.0)
    config = IngestConfig(cache_dir=tmp_path / "cache", max_batch_size=2)

    with pytest.raises(ValueError, match="Duplicate object_id"):
        ingest_catalog([dup, dup], config)

    three = [
        CutoutSpec(object_id=f"obj-{idx}", ra_deg=10.0 + idx, dec_deg=10.0) for idx in range(3)
    ]
    with pytest.raises(ValueError, match="exceeds configured max_batch_size"):
        ingest_catalog(three, config)


def test_render_contact_sheet(tmp_path: Path) -> None:
    """Render a non-empty PNG contact sheet from ingested records."""
    fits_payload = _make_fits_bytes(
        tmp_path,
        np.random.default_rng(7).uniform(0.5, 5.0, size=(3, 56, 56)).astype(np.float32),
        name="sheet_template.fits",
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=200, content=fits_payload)

    specs = load_specs_from_json(FIXTURE_PATH)
    config = IngestConfig(cache_dir=tmp_path / "cache", rate_limit_seconds=0.0)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        summary = ingest_catalog(specs, config, client=client)

    sheet_path = tmp_path / "contact_sheet.png"
    render_contact_sheet(summary.records, sheet_path, max_items=3)
    assert sheet_path.exists()
    with Image.open(sheet_path) as img:
        assert img.width > 500
        assert img.height > 400


def _fits_server(tmp_path: Path, calls: list[float]) -> httpx.MockTransport:
    """Serve a distinct FITS per RA; RA above 300 deg answers HTTP 500."""

    def handler(request: httpx.Request) -> httpx.Response:
        ra_deg = float(request.url.params["ra"])
        calls.append(ra_deg)
        if ra_deg > 300.0:
            return httpx.Response(status_code=500)
        rng = np.random.default_rng(int(ra_deg))
        cube = rng.uniform(0.5, 5.0, size=(3, 56, 56)).astype(np.float32)
        return httpx.Response(status_code=200, content=_make_fits_bytes(tmp_path, cube))

    return httpx.MockTransport(handler)


def _spec(object_id: str, ra_deg: float) -> CutoutSpec:
    return CutoutSpec(object_id=object_id, ra_deg=ra_deg, dec_deg=0.0)


def test_changed_coordinates_download_a_new_image(tmp_path: Path) -> None:
    """A reused object_id never keeps the old pixels under new coordinates."""
    calls: list[float] = []
    config = IngestConfig(cache_dir=tmp_path / "cache", rate_limit_seconds=0.0)
    with httpx.Client(transport=_fits_server(tmp_path, calls)) as client:
        first = ingest_catalog([_spec("a", 10.0)], config, client=client)
        second = ingest_catalog([_spec("a", 200.0)], config, client=client)
        assert calls == [10.0, 200.0]
        assert second.records[0].sha256 != first.records[0].sha256

        # A failed re-download must not leave the old file to be reused on the next run.
        with pytest.raises(httpx.HTTPStatusError):
            ingest_catalog([_spec("a", 350.0)], config, client=client)
        with pytest.raises(httpx.HTTPStatusError):
            ingest_catalog([_spec("a", 350.0)], config, client=client)
        assert calls == [10.0, 200.0, 350.0, 350.0]


def test_one_failed_cutout_does_not_abort_the_batch(tmp_path: Path) -> None:
    """Successful cutouts are kept and persisted; the failure is reported."""
    config = IngestConfig(cache_dir=tmp_path / "cache", rate_limit_seconds=0.0)
    specs = [_spec("a", 10.0), _spec("bad", 350.0), _spec("b", 20.0)]
    with httpx.Client(transport=_fits_server(tmp_path, [])) as client:
        summary = ingest_catalog(specs, config, client=client)
    assert [r.object_id for r in summary.records] == ["a", "b"]
    assert [object_id for object_id, _ in summary.failures] == ["bad"]
    manifest = load_manifest(summary.manifest_path)
    assert manifest is not None
    assert {r.object_id for r in manifest.records} == {"a", "b"}


def test_subset_ingest_keeps_other_manifest_records(tmp_path: Path) -> None:
    """Ingesting part of a catalogue does not drop the rest of the manifest."""
    config = IngestConfig(cache_dir=tmp_path / "cache", rate_limit_seconds=0.0)
    with httpx.Client(transport=_fits_server(tmp_path, [])) as client:
        ingest_catalog([_spec("a", 10.0), _spec("b", 20.0)], config, client=client)
        summary = ingest_catalog([_spec("a", 10.0)], config, client=client)
    assert [r.object_id for r in summary.records] == ["a"]
    manifest = load_manifest(summary.manifest_path)
    assert manifest is not None
    assert {r.object_id for r in manifest.records} == {"a", "b"}
    assert manifest.manifest_sha256 == summary.manifest_sha256
