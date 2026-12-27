"""Offline tests of the one-command pipeline and of the heatmap-peak position."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from sky_outlier.cli import RunOptions, load_targets_csv, run_pipeline
from sky_outlier.engine import EmbeddingBundle, EngineConfig, l2_normalize
from sky_outlier.ingest import CutoutRecord, write_fits_primary_hdu
from sky_outlier.peak import locate_peak
from sky_outlier.schema_check import validate_catalog
from sky_outlier.verify import ALL_SOURCES, ConeSearch

GRID = (16, 16)
ARCSEC = 1.0 / 3600.0


def _record(tmp_path: Path, cube: np.ndarray) -> CutoutRecord:
    raw = write_fits_primary_hdu(tmp_path / "c.fits", cube)
    return CutoutRecord(
        object_id="c",
        ra_deg=150.0,
        dec_deg=0.0,
        survey="ls-dr10",
        pixscale_arcsec=0.262,
        size_px=224,
        raw_sha256="0" * 64,
        sha256="1" * 64,
        raw_path=raw,
        cache_path=tmp_path / "c.png",
        masked_fraction=0.0,
    )


def _scores(row: int, col: int) -> list[float]:
    grid = np.zeros(GRID)
    grid[row, col] = 1.0
    return grid.ravel().tolist()


def _sky(source_at: tuple[int, int] | None, flux: float = 1.0) -> np.ndarray:
    """Noisy sky, with an optional compact source at pixel (row, col)."""
    cube = np.random.default_rng(3).normal(0.0, 0.01, (3, 224, 224)).astype(np.float32)
    if source_at is not None:
        yy, xx = np.mgrid[0:224, 0:224]
        r2 = (yy - source_at[0]) ** 2 + (xx - source_at[1]) ** 2
        cube += (flux * np.exp(-r2 / (2 * 2.5**2))).astype(np.float32)
    return cube


def test_peak_on_bare_sky_is_not_queried(tmp_path: Path) -> None:
    """Noise alone must never reach the catalogues, where it would read as `uncatalogued`."""
    for row, col in ((3, 3), (8, 8), (11, 12)):
        peak = locate_peak(_record(tmp_path, _sky(None)), _scores(row, col), GRID)
        assert peak.skip_reason == "low_snr_peak"
        assert peak.snr < 5.0

    faint = locate_peak(_record(tmp_path, _sky((161, 175), 0.05)), _scores(11, 12), GRID)
    assert faint.skip_reason is None
    assert faint.snr > 5.0


def test_peak_position_follows_fits_orientation(tmp_path: Path) -> None:
    """Rows grow northwards and columns grow westwards (towards smaller RA)."""
    record = _record(tmp_path, _sky((161, 175)))
    peak = locate_peak(record, _scores(11, 12), GRID)

    # Patch centre is (col + 0.5) * 14 pixels; the cutout centre is at pixel 112.
    assert (peak.dec_deg - 0.0) / ARCSEC == pytest.approx((161 - 112) * 0.262, abs=0.01)
    assert (peak.ra_deg - 150.0) / ARCSEC == pytest.approx(-(175 - 112) * 0.262, abs=0.01)
    assert (peak.x_frac, peak.y_frac) == (12.5 / 16, 11.5 / 16)
    assert peak.skip_reason is None


def test_peak_near_edge_or_on_masked_pixels_is_not_queried(tmp_path: Path) -> None:
    cube = _sky((161, 161))
    cube[:, 70:126, 70:126] = 0.0
    record = _record(tmp_path, cube)

    assert locate_peak(record, _scores(0, 8), GRID).skip_reason == "peak_near_edge"
    assert locate_peak(record, _scores(8, 15), GRID).skip_reason == "peak_near_edge"
    assert locate_peak(record, _scores(6, 6), GRID).skip_reason == "peak_masked"
    assert locate_peak(record, _scores(11, 11), GRID).skip_reason is None


class _TileExtractor:
    """Deterministic RGB-statistics patches, so the pipeline runs without PyTorch."""

    def extract(
        self, image_paths: Sequence[Path], object_ids: Sequence[str], config: EngineConfig
    ) -> EmbeddingBundle:
        patches = []
        for path in image_paths:
            arr = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0
            tiles = arr.reshape(16, 14, 16, 14, 3).transpose(0, 2, 1, 3, 4).reshape(256, 196, 3)
            feats = np.concatenate((tiles.mean(1), tiles.std(1), np.ones((256, 1))), axis=1)
            patches.append(l2_normalize(feats))
        stacked = np.stack(patches).astype(np.float32)
        return EmbeddingBundle(
            object_ids=tuple(object_ids),
            image_paths=tuple(image_paths),
            patch_embeddings=stacked,
            cls_embeddings=l2_normalize(stacked.mean(axis=1)),
            grid_size=GRID,
            backbone_name="test-tiles",
        )


class _Catalog:
    def __init__(self) -> None:
        self.queried: list[tuple[float, float]] = []

    def query_cone(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> ConeSearch:
        self.queried.append((ra_deg, dec_deg))
        return ConeSearch(verified_sources=ALL_SOURCES)


def _transport(tmp_path: Path) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        ra = float(request.url.params["ra"])
        rng = np.random.default_rng(int(ra))
        cube = rng.normal(0.1, 0.02, size=(3, 224, 224)).astype(np.float32)
        row, col = (105, 105) if ra < 30 else (0, 0)  # bright blob: inside, or in a corner
        cube[:, row : row + 14, col : col + 14] += 50.0
        path = write_fits_primary_hdu(tmp_path / "served.fits", cube)
        return httpx.Response(200, content=path.read_bytes())

    return httpx.MockTransport(handler)


def test_run_pipeline_verifies_at_the_peak_and_applies_feedback(tmp_path: Path) -> None:
    csv_path = tmp_path / "targets.csv"
    csv_path.write_text("# comment\nobject_id,ra_deg,dec_deg,note\na,10,0,x\nb,20,0,y\nc,40,0,z\n")
    specs = load_targets_csv(csv_path)
    options = RunOptions(cache_dir=tmp_path / "cache", output_dir=tmp_path / "bundle")
    catalog = _Catalog()

    with httpx.Client(transport=_transport(tmp_path)) as client:
        first = run_pipeline(
            specs, options, http_client=client, extractor=_TileExtractor(), catalog_client=catalog
        )
        items = _items(options.output_dir)
        assert first.export.item_count == 3
        assert validate_catalog(options.output_dir / "catalog.json") == []
        assert items["c"]["abstention_reason"] == "peak_near_edge"
        peaks = [[items[i]["ra_peak"], items[i]["dec_peak"]] for i in ("a", "b")]
        assert np.asarray(sorted(catalog.queried)) == pytest.approx(
            np.asarray(sorted(peaks)), abs=1e-6
        )
        assert items["a"]["ra_center"] == 10.0
        assert items["a"]["ra_peak"] != items["a"]["ra_center"]

        feedback = tmp_path / "feedback.json"
        feedback.write_text(
            json.dumps(
                [{"object_id": "a", "label": "artifact"}, {"object_id": "gone", "label": "normal"}]
            )
        )
        second = run_pipeline(
            specs,
            RunOptions(
                cache_dir=options.cache_dir,
                output_dir=options.output_dir,
                feedback_path=feedback,
            ),
            http_client=client,
            extractor=_TileExtractor(),
            catalog_client=catalog,
        )

    labelled = _items(options.output_dir)["a"]
    assert second.ignored_labels == ("gone",)
    assert labelled["feedback_label"] == "artifact"
    assert labelled["abstention_reason"] == "artifact_bank_match"
    assert labelled["adjusted_score"] < labelled["raw_score"]


def _items(bundle_dir: Path) -> dict[str, dict[str, Any]]:
    data = json.loads((bundle_dir / "catalog.json").read_text())
    return {item["object_id"]: item for item in data["items"]}


def test_targets_csv_requires_coordinate_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("object_id,ra\nx,1\n")
    with pytest.raises(ValueError, match="dec_deg, ra_deg"):
        load_targets_csv(path)
