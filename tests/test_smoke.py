"""Smoke tests: package metadata, module exports, and offline fixture validation."""

from __future__ import annotations

import json
import re
from pathlib import Path

import sky_outlier
from sky_outlier import engine, export, feedback, index, ingest, schema_check, verify

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "sample_catalog.json"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def test_package_metadata_and_all_pipeline_modules() -> None:
    """Verify package version and presence of all five implemented pipeline modules."""
    assert sky_outlier.__version__ == "1.1.0"
    assert callable(index.update_index_and_score)
    assert callable(schema_check.validate_catalog)
    assert callable(ingest.ingest_catalog)
    assert callable(engine.extract_patch_embeddings)
    assert callable(feedback.build_artifact_bank)
    assert callable(verify.crossmatch_top_anomalies)
    assert callable(export.export_static_bundle)


def test_offline_sample_catalog_fixture() -> None:
    """Validate sky coordinates, SHA-256 format, and DINOv2 patch grid compatibility."""
    assert FIXTURE_PATH.exists(), f"Missing offline fixture: {FIXTURE_PATH}"
    records: list[dict[str, object]] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert len(records) >= 3

    for item in records:
        ra_deg = item["ra_deg"]
        dec_deg = item["dec_deg"]
        size_px = item["size_px"]
        sha256 = item["sha256"]

        assert isinstance(ra_deg, float)
        assert 0.0 <= ra_deg < 360.0
        assert isinstance(dec_deg, float)
        assert -90.0 <= dec_deg <= 90.0
        assert isinstance(size_px, int)
        assert size_px > 0
        assert size_px % 14 == 0
        assert isinstance(sha256, str)
        assert SHA256_RE.match(sha256) is not None
