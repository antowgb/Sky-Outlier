"""Phase 1 demo CLI: verify idempotent caching and render raw-vs-asinh contact sheet."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from sky_outlier.ingest import (
    MAX_BATCH_SIZE,
    CutoutSpec,
    IngestConfig,
    ingest_catalog,
    render_contact_sheet,
    write_fits_primary_hdu,
)


def _make_synthetic_galaxy_cube(seed: int, size_px: int = 224) -> NDArray[np.float32]:
    """Generate a realistic 3-band (g, r, z) astronomical cutout with high dynamic range."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size_px, 0:size_px].astype(np.float32)
    cx = size_px / 2.0 + float(rng.uniform(-6.0, 6.0))
    cy = size_px / 2.0 + float(rng.uniform(-6.0, 6.0))
    dx = xx - cx
    dy = yy - cy

    angle = float(rng.uniform(0.0, np.pi))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    xr = dx * cos_a + dy * sin_a
    yr = -dx * sin_a + dy * cos_a
    ellip = float(rng.uniform(0.45, 0.95))
    radius = np.sqrt(xr**2 + (yr / ellip) ** 2 + 1.0)

    # Bright compact core (saturates naive linear scaling) + faint outer structures.
    core = 120.0 * np.exp(-radius / 4.0)
    disk = 1.4 * np.exp(-radius / 32.0)

    # Add faint spiral arms or an outer ring so asinh stretch reveals morphology.
    theta = np.arctan2(yr, xr)
    if seed % 3 == 0:
        ring_r = float(rng.uniform(42.0, 64.0))
        faint_feature = 0.75 * np.exp(-((radius - ring_r) ** 2) / 28.0)
    else:
        faint_feature = (
            0.55 * np.exp(-radius / 38.0) * (1.0 + np.cos(2.0 * theta - 0.14 * radius)) * 0.5
        )

    # Background sky noise + subtle color gradient across (g, r, z).
    shape = (size_px, size_px)
    g_band = core * 0.7 + disk * 0.9 + faint_feature * 1.1 + rng.normal(0.02, 0.03, shape)
    r_band = core * 1.0 + disk * 1.0 + faint_feature * 0.8 + rng.normal(0.02, 0.03, shape)
    z_band = core * 1.3 + disk * 1.1 + faint_feature * 0.5 + rng.normal(0.02, 0.03, shape)
    cube = np.stack((g_band, r_band, z_band), axis=0).astype(np.float32)

    # Inject realistic edge masks / NaN strips or a sharp cosmic ray on selected samples.
    if seed % 4 == 1:
        cube[:, :18, :] = np.nan
    elif seed % 4 == 2:
        cube[:, -16:, :] = 0.0
    elif seed % 4 == 3:
        cube[:, 40:44, 160:162] += 180.0

    return cube


def _build_synthetic_specs(cache_dir: Path, count: int = 10) -> list[CutoutSpec]:
    """Seed local synthetic FITS cutouts and return matching CutoutSpec entries."""
    raw_dir = cache_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    specs: list[CutoutSpec] = []
    for idx in range(count):
        object_id = f"synth-{idx + 1:03d}"
        raw_path = raw_dir / f"{object_id}.fits"
        if not raw_path.exists():
            write_fits_primary_hdu(raw_path, _make_synthetic_galaxy_cube(seed=100 + idx))
        specs.append(
            CutoutSpec(
                object_id=object_id,
                ra_deg=150.0 + idx * 0.05,
                dec_deg=2.2 + idx * 0.02,
            )
        )
    return specs


def _build_live_specs(count: int) -> list[CutoutSpec]:
    """Generate a deterministic grid of public coordinates in Legacy Surveys DR10 fields."""
    if not 1 <= count <= MAX_BATCH_SIZE:
        raise ValueError(f"--count must be between 1 and {MAX_BATCH_SIZE}, got {count}.")

    # Anchor fields: COSMOS (150.1, +2.2), EGS (214.9, +52.8), GOODS-S (53.1, -27.8).
    anchors = [
        (150.119, 2.206),
        (214.991, 52.874),
        (53.162, -27.791),
    ]
    specs: list[CutoutSpec] = []
    step_deg = 0.025  # ~90 arcsec spacing to avoid duplicate cutouts.
    for idx in range(count):
        base_ra, base_dec = anchors[idx % len(anchors)]
        local_idx = idx // len(anchors)
        row = local_idx // 10
        col = local_idx % 10
        ra_deg = (base_ra + (col - 4.5) * step_deg) % 360.0
        dec_deg = max(-89.5, min(89.5, base_dec + (row - 3.0) * step_deg))
        specs.append(
            CutoutSpec(
                object_id=f"ls-dr10-{idx + 1:04d}",
                ra_deg=round(ra_deg, 7),
                dec_deg=round(dec_deg, 7),
            )
        )
    return specs


def main() -> None:
    """Run Phase 1 ingestion twice to verify cache hits and render a contact sheet."""
    parser = argparse.ArgumentParser(description="Sky Outlier Phase 1 ingestion demo.")
    parser.add_argument(
        "--mode",
        choices=("synthetic", "live"),
        default="synthetic",
        help="Use offline synthetic FITS cutouts or fetch public Legacy Surveys DR10 cutouts.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=200,
        help="Number of cutouts to fetch in live mode (1..500).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/phase1_contact_sheet.png"),
        help="Output path for the raw-vs-asinh contact sheet.",
    )
    args = parser.parse_args()

    if args.mode == "synthetic":
        cache_dir = Path("data/demo_synthetic")
        specs = _build_synthetic_specs(cache_dir, count=10)
    else:
        cache_dir = Path("data/ls_dr10")
        specs = _build_live_specs(args.count)

    config = IngestConfig(cache_dir=cache_dir, max_batch_size=MAX_BATCH_SIZE)

    first = ingest_catalog(specs, config)
    print(
        f"[Run 1] total={len(first.records)} downloaded={first.downloaded_count} "
        f"reprocessed={first.reprocessed_count} cache_hits={first.cache_hit_count} "
        f"manifest_sha256={first.manifest_sha256[:16]}..."
    )

    for object_id, error in first.failures:
        print(f"[Run 1] failed {object_id}: {error}")

    second = ingest_catalog(specs, config)
    print(
        f"[Run 2] total={len(second.records)} downloaded={second.downloaded_count} "
        f"reprocessed={second.reprocessed_count} cache_hits={second.cache_hit_count} "
        f"manifest_sha256={second.manifest_sha256[:16]}..."
    )

    sheet_path = render_contact_sheet(second.records, args.output, max_items=10)
    print(f"Contact sheet written to {sheet_path}")


if __name__ == "__main__":
    main()
