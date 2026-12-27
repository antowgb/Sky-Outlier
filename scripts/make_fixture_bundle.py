"""Generate the small, committed web fixture bundle used by CI (schema + browser checks).

Synthetic gradient cutouts only; statuses exercise every export branch (catalogued, verified
uncatalogued, not_verified abstention, masked abstention).
Run: python scripts/make_fixture_bundle.py
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from sky_outlier.export import ExportConfig, export_static_bundle
from sky_outlier.ingest import CutoutRecord
from sky_outlier.verify import CatalogMatch, VerificationResult

OUT_DIR = Path("web/fixtures/bundle")
_SHA = "0" * 64


def main() -> None:
    """Write web/fixtures/bundle/{catalog.json,thumbnails/*.webp}."""
    work = Path(tempfile.mkdtemp(prefix="sky_outlier_fixture_"))
    try:
        records: list[CutoutRecord] = []
        yy, xx = np.mgrid[0:224, 0:224].astype(np.float32) / 224.0
        for idx, (name, ra, masked) in enumerate(
            [("fixture-001", 150.12, 0.0), ("fixture-002", 215.0, 0.0),
             ("fixture-003", 33.3, 0.0), ("fixture-004", 300.5, 0.4)]
        ):  # fmt: skip
            rgb = np.stack([xx * (idx + 1) / 4, yy, (xx + yy) / 2], axis=-1)
            png = work / f"{name}.png"
            Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(png)
            records.append(
                CutoutRecord(
                    object_id=name, ra_deg=ra, dec_deg=2.2 + idx, survey="ls-dr10",
                    pixscale_arcsec=0.262, size_px=224, raw_sha256=_SHA, sha256=_SHA,
                    raw_path=work / f"{name}.fits", cache_path=png, masked_fraction=masked,
                )
            )  # fmt: skip
        verifications = [
            VerificationResult(
                object_id="fixture-001",
                status="catalogued",
                verified_sources=("ned",),
                matches=(
                    CatalogMatch(
                        catalog="NED",
                        identifier="FIXTURE G 1",
                        object_type="G",
                        separation_arcsec=0.9,
                    ),
                ),
            ),
            VerificationResult(
                object_id="fixture-002", status="uncatalogued", verified_sources=("simbad", "ned")
            ),
        ]
        if OUT_DIR.exists():
            shutil.rmtree(OUT_DIR)
        manifest = export_static_bundle(records, verifications, ExportConfig(output_dir=OUT_DIR))
        print(f"Wrote {manifest.catalog_json_path} ({manifest.item_count} items)")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
