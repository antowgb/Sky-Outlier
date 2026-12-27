"""Offline tests for the strict catalog.json validator used in CI."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from sky_outlier.schema_check import main, validate_catalog

_BASE: dict[str, Any] = {
    "schema_version": "1.1.0",
    "generated_at": "2026-12-27T00:00:00Z",
    "survey": "ls-dr10",
    "backbone": "dinov2_vits14",
    "items": [
        {
            "object_id": "a",
            "ra_deg": 10.0,
            "dec_deg": 5.0,
            "raw_score": 0.5,
            "adjusted_score": 0.5,
            "status": "catalogued",
            "abstention_reason": None,
            "verified": True,
            "top_match": {
                "catalog": "NED",
                "identifier": "X",
                "object_type": "G",
                "separation_arcsec": 1.0,
            },
            "coords_3d": [0.0, 0.0, 1.0],
            "embedding_3d": None,
            "thumbnail_webp": "thumbnails/a.webp",
            "heatmap_webp": None,
        },
        {
            "object_id": "b",
            "ra_deg": 11.0,
            "dec_deg": 5.0,
            "raw_score": 0.4,
            "adjusted_score": 0.4,
            "status": "uncatalogued",
            "abstention_reason": None,
            "verified": True,
            "top_match": None,
            "coords_3d": [1.0, 0.0, 0.0],
            "embedding_3d": [0.1, -0.2, 0.3],
            "thumbnail_webp": "thumbnails/b.webp",
            "heatmap_webp": None,
        },
        {
            "object_id": "c",
            "ra_deg": 12.0,
            "dec_deg": 5.0,
            "raw_score": 0.3,
            "adjusted_score": 0.3,
            "status": "abstained",
            "abstention_reason": "not_verified",
            "verified": False,
            "top_match": None,
            "coords_3d": [0.0, 1.0, 0.0],
            "embedding_3d": None,
            "thumbnail_webp": "thumbnails/c.webp",
            "heatmap_webp": None,
        },
    ],
}


def _write(tmp_path: Path, payload: dict[str, Any] | str) -> Path:
    path = tmp_path / "catalog.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    return path


def test_valid_catalog_passes(tmp_path: Path) -> None:
    assert validate_catalog(_write(tmp_path, _BASE), check_files=False) == []
    assert main([str(_write(tmp_path, _BASE))]) == 1  # thumbnails do not exist on disk


def test_rejects_nan_and_infinity_literals(tmp_path: Path) -> None:
    text = json.dumps(_BASE).replace('"raw_score": 0.5', '"raw_score": NaN')
    errors = validate_catalog(_write(tmp_path, text), check_files=False)
    assert errors and "Non-finite" in errors[0]
    inf_text = json.dumps(_BASE).replace('"raw_score": 0.4', '"raw_score": Infinity')
    assert validate_catalog(_write(tmp_path, inf_text), check_files=False)


def test_rejects_false_uncatalogued_on_unverified_entry(tmp_path: Path) -> None:
    bad = copy.deepcopy(_BASE)
    bad["items"][1]["verified"] = False
    errors = validate_catalog(_write(tmp_path, bad), check_files=False)
    assert any("FALSE uncatalogued" in e for e in errors)

    missing_flag = copy.deepcopy(_BASE)
    del missing_flag["items"][1]["verified"]
    missing_errors = validate_catalog(_write(tmp_path, missing_flag), check_files=False)
    assert any("verified" in e for e in missing_errors)


def test_rejects_inconsistent_status_fields(tmp_path: Path) -> None:
    bad = copy.deepcopy(_BASE)
    bad["items"][0]["top_match"] = None  # catalogued without a counterpart
    bad["items"][2]["abstention_reason"] = None  # abstained without a reason
    bad["items"][1]["object_id"] = "a"  # duplicate id
    bad["items"][1]["coords_3d"] = [2.0, 0.0, 0.0]  # not a unit vector
    errors = " | ".join(validate_catalog(_write(tmp_path, bad), check_files=False))
    for needle in ("without top_match", "without abstention_reason", "duplicate", "unit vector"):
        assert needle in errors


def test_reports_missing_assets_and_legacy_schema(tmp_path: Path) -> None:
    errors = validate_catalog(_write(tmp_path, _BASE), check_files=True)
    assert sum("missing asset" in e for e in errors) == 3

    legacy = copy.deepcopy(_BASE)
    legacy["schema_version"] = "1.0.0"
    for item in legacy["items"]:
        del item["verified"]
    assert validate_catalog(_write(tmp_path, legacy), check_files=False) == []


def test_committed_fixture_bundle_is_valid() -> None:
    """The CI fixture bundle under web/fixtures must always satisfy the strict schema."""
    fixture = Path(__file__).resolve().parents[1] / "web" / "fixtures" / "bundle" / "catalog.json"
    assert validate_catalog(fixture) == []


def test_uncatalogued_needs_both_catalogues_since_1_3(tmp_path: Path) -> None:
    """A 1.3.0 catalogue cannot claim an absence that only one catalogue checked."""
    catalog = copy.deepcopy(_BASE)
    catalog["schema_version"] = "1.3.0"
    for item in catalog["items"]:
        if item["status"] == "uncatalogued":
            item["verified_sources"] = ["ned"]
    errors = validate_catalog(_write(tmp_path, catalog), check_files=False)
    assert any("needs both SIMBAD and NED" in error for error in errors)
