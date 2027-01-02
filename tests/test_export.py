"""Offline unit tests for Phase 5 static JSON/WebP/Parquet export and 3D PCA projection."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sky_outlier.engine import EmbeddingBundle, PatchAnomalyResult, l2_normalize
from sky_outlier.export import (
    ExportConfig,
    ExportItem,
    ExportTopMatch,
    _parquet_rows,
    export_static_bundle,
    project_embeddings_pca_3d,
    sky_to_unit_xyz,
)
from sky_outlier.feedback import AdjustedScore
from sky_outlier.ingest import CutoutRecord
from sky_outlier.verify import CatalogMatch, VerificationResult

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
_DUMMY_SHA = "0" * 64


def _write_png(path: Path, color: tuple[int, int, int]) -> Path:
    arr = np.full((224, 224, 3), color, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


def _make_record(object_id: str, ra_deg: float, dec_deg: float, png_path: Path) -> CutoutRecord:
    return CutoutRecord(
        object_id=object_id,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        survey="ls-dr10",
        pixscale_arcsec=0.262,
        size_px=224,
        raw_sha256=_DUMMY_SHA,
        sha256=_DUMMY_SHA,
        raw_path=png_path.with_suffix(".fits"),
        cache_path=png_path,
        masked_fraction=0.0,
    )


def test_sky_to_unit_xyz_cardinal_directions() -> None:
    """Verify 3D celestial sphere projection has unit norm and exact cardinal axes."""
    assert sky_to_unit_xyz(0.0, 0.0) == pytest.approx((1.0, 0.0, 0.0), abs=1e-6)
    assert sky_to_unit_xyz(90.0, 0.0) == pytest.approx((0.0, 1.0, 0.0), abs=1e-6)
    assert sky_to_unit_xyz(0.0, 90.0) == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)

    x, y, z = sky_to_unit_xyz(150.1191667, 2.2058333)
    assert math.sqrt(x * x + y * y + z * z) == pytest.approx(1.0, abs=1e-5)


def test_project_embeddings_pca_3d_bounds_and_edge_cases() -> None:
    """Verify 3D PCA projection is deterministic, bounded in [-1, 1]^3, and handles small N."""
    assert project_embeddings_pca_3d(np.zeros((0, 8), dtype=np.float32)).shape == (0, 3)
    assert project_embeddings_pca_3d(np.ones((1, 8), dtype=np.float32)).tolist() == [
        [0.0, 0.0, 0.0]
    ]

    rng = np.random.default_rng(11)
    vecs = l2_normalize(rng.normal(size=(6, 16)).astype(np.float32))
    proj1 = project_embeddings_pca_3d(vecs)
    proj2 = project_embeddings_pca_3d(vecs)
    assert proj1.shape == (6, 3)
    assert float(np.max(np.abs(proj1))) <= 1.0 + 1e-6
    assert np.allclose(proj1, proj2, atol=1e-6)


def test_export_static_bundle_json_webp_and_budgets(tmp_path: Path) -> None:
    """Export catalog.json + WebP thumbnails/heatmaps and verify schema and size budgets."""
    png1 = _write_png(tmp_path / "src/obj-1.png", (180, 90, 40))
    png2 = _write_png(tmp_path / "src/obj-2.png", (40, 120, 200))
    hm1 = _write_png(tmp_path / "hm/obj-1_heatmap.png", (240, 140, 20))

    records = [
        _make_record("obj-1", 150.1, 2.2, png1),
        _make_record("obj-2", 214.9, 52.8, png2),
    ]
    verifications = [
        VerificationResult(
            object_id="obj-1",
            status="catalogued",
            verified_sources=("ned",),
            matches=(
                CatalogMatch(
                    catalog="NED",
                    identifier="COSMOS-1",
                    object_type="G",
                    separation_arcsec=0.75,
                ),
            ),
        ),
        VerificationResult(
            object_id="obj-2", status="uncatalogued", verified_sources=("simbad", "ned")
        ),
    ]
    patch_results = [
        PatchAnomalyResult(
            object_id="obj-1",
            image_score=0.82,
            patch_scores=(0.82, 0.1),
            heatmap_path=hm1,
        ),
        PatchAnomalyResult(object_id="obj-2", image_score=0.45, patch_scores=(0.45, 0.1)),
    ]
    adjusted = [
        AdjustedScore(
            object_id="obj-1",
            raw_score=0.82,
            adjusted_score=0.82,
            suppressed_by_artifact=False,
        ),
        AdjustedScore(
            object_id="obj-2",
            raw_score=0.45,
            adjusted_score=0.45,
            suppressed_by_artifact=False,
        ),
    ]
    rng = np.random.default_rng(5)
    bundle = EmbeddingBundle(
        object_ids=("obj-1", "obj-2"),
        image_paths=(png1, png2),
        patch_embeddings=l2_normalize(rng.normal(size=(2, 4, 12)).astype(np.float32)),
        cls_embeddings=l2_normalize(rng.normal(size=(2, 12)).astype(np.float32)),
        grid_size=(2, 2),
        backbone_name="dinov2_vits14",
    )

    out_dir = tmp_path / "web_bundle"
    manifest = export_static_bundle(
        records,
        verifications,
        ExportConfig(output_dir=out_dir),
        patch_results=patch_results,
        adjusted_scores=adjusted,
        embeddings=bundle,
    )

    assert manifest.item_count == 2
    assert manifest.catalog_json_path.exists()
    assert manifest.catalog_gzip_bytes < 500_000
    assert manifest.max_thumbnail_bytes < 15_000

    payload = json.loads(manifest.catalog_json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.3.0"
    assert [item["object_id"] for item in payload["items"]] == ["obj-1", "obj-2"]

    first, second = payload["items"]
    assert first["thumbnail_webp"] == "thumbnails/obj-1.webp"
    assert first["heatmap_webp"] == "heatmaps/obj-1.webp"
    assert first["top_match"]["identifier"] == "COSMOS-1"
    assert len(first["coords_3d"]) == 3
    assert len(first["embedding_3d"]) == 3
    assert second["heatmap_webp"] is None
    assert first["verified"] is True and second["verified"] is True

    from sky_outlier.schema_check import validate_catalog

    assert validate_catalog(manifest.catalog_json_path) == []

    with Image.open(out_dir / first["thumbnail_webp"]) as thumb:
        assert thumb.format == "WEBP"
        assert thumb.size == (224, 224)


def test_export_rejects_nan_scores(tmp_path: Path) -> None:
    """Refuse to serialize non-finite NaN scores into catalog.json."""
    png = _write_png(tmp_path / "obj.png", (10, 10, 10))
    record = _make_record("obj-nan", 10.0, 10.0, png)
    bad_patch = PatchAnomalyResult(object_id="obj-nan", image_score=float("nan"), patch_scores=())
    with pytest.raises(ValueError, match="Non-finite"):
        export_static_bundle(
            [record],
            [],
            ExportConfig(output_dir=tmp_path / "out"),
            patch_results=[bad_patch],
        )


def test_export_marks_unverified_records_as_abstained(tmp_path: Path) -> None:
    """Do not report records without a catalog query as uncatalogued."""
    png = _write_png(tmp_path / "unverified.png", (30, 40, 50))
    record = _make_record("unverified", 10.0, 10.0, png)

    manifest = export_static_bundle(
        [record],
        [],
        ExportConfig(output_dir=tmp_path / "out"),
    )

    item = json.loads(manifest.catalog_json_path.read_text(encoding="utf-8"))["items"][0]
    assert item["status"] == "abstained"
    assert item["abstention_reason"] == "not_verified"


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed in this environment")
def test_export_writes_parquet_when_enabled(tmp_path: Path) -> None:
    """Verify optional Parquet export works when pyarrow is installed."""
    png = _write_png(tmp_path / "obj.png", (50, 60, 70))
    record = _make_record("obj-pq", 12.0, -5.0, png)
    manifest = export_static_bundle(
        [record],
        [
            VerificationResult(
                object_id="obj-pq", status="uncatalogued", verified_sources=("simbad", "ned")
            )
        ],
        ExportConfig(output_dir=tmp_path / "out", write_parquet=True),
    )
    assert manifest.parquet_path is not None
    assert manifest.parquet_path.exists()


def test_parquet_rows_include_schema_1_3_fields() -> None:
    """Include schema 1.2.0 and 1.3.0 fields in flattened Parquet rows."""
    full_item = ExportItem(
        object_id="obj-full",
        ra_deg=150.1,
        dec_deg=2.2,
        raw_score=0.82,
        adjusted_score=0.41,
        status="catalogued",
        verified=True,
        top_match=ExportTopMatch(
            catalog="NED",
            identifier="COSMOS-1",
            object_type="G",
            separation_arcsec=0.75,
        ),
        coords_3d=sky_to_unit_xyz(150.1, 2.2),
        embedding_3d=(0.1, -0.2, 0.3),
        thumbnail_webp="thumbnails/obj-full.webp",
        heatmap_webp="heatmaps/obj-full.webp",
        ra_center=150.1,
        dec_center=2.2,
        ra_peak=150.105,
        dec_peak=2.203,
        peak_xy=(0.25, 0.75),
        peak_snr=8.5,
        feedback_label="artifact",
        verified_sources=("simbad", "ned"),
    )
    minimal_item = ExportItem(
        object_id="obj-min",
        ra_deg=10.0,
        dec_deg=-5.0,
        raw_score=0.1,
        adjusted_score=0.1,
        status="abstained",
        abstention_reason="not_verified",
        verified=False,
        coords_3d=sky_to_unit_xyz(10.0, -5.0),
        thumbnail_webp="thumbnails/obj-min.webp",
    )

    full_row, minimal_row = _parquet_rows([full_item, minimal_item])
    assert full_row["top_match_object_type"] == "G"
    assert full_row["ra_center"] == 150.1
    assert full_row["dec_center"] == 2.2
    assert full_row["ra_peak"] == 150.105
    assert full_row["dec_peak"] == 2.203
    assert full_row["peak_x"] == 0.25
    assert full_row["peak_y"] == 0.75
    assert full_row["peak_snr"] == 8.5
    assert full_row["feedback_label"] == "artifact"
    assert full_row["verified_sources"] == ["simbad", "ned"]

    assert minimal_row["top_match_object_type"] is None
    assert minimal_row["ra_peak"] is None
    assert minimal_row["dec_peak"] is None
    assert minimal_row["peak_x"] is None
    assert minimal_row["peak_y"] is None
    assert minimal_row["peak_snr"] is None
    assert minimal_row["feedback_label"] is None
    assert minimal_row["verified_sources"] == []


def test_export_respects_configured_max_masked_fraction(tmp_path: Path) -> None:
    """Use ExportConfig.max_masked_fraction when classifying unverified masked cutouts."""
    png = _write_png(tmp_path / "masked.png", (30, 40, 50))
    record = _make_record("masked-custom", 10.0, 10.0, png).model_copy(
        update={"masked_fraction": 0.12}
    )

    manifest = export_static_bundle(
        [record],
        [],
        ExportConfig(output_dir=tmp_path / "out", max_masked_fraction=0.10),
    )

    item = json.loads(manifest.catalog_json_path.read_text(encoding="utf-8"))["items"][0]
    assert item["status"] == "abstained"
    assert item["abstention_reason"] == "masked_pixels"
