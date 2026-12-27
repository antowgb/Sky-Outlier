"""Download the same targets at the native 0.262 arcsec/px scale (for the multi-scale test)."""

from __future__ import annotations

import httpx

from eval.real_dr10.run import DATA_DIR
from eval.real_dr10.targets import load_targets
from sky_outlier.ingest import CutoutSpec, IngestConfig, ingest_catalog

FINE_PIXSCALE = 0.262
FINE_DIR = DATA_DIR.with_name("real_dr10_fine")


def main() -> None:
    """Ingest every target at native resolution (idempotent, tolerant of failures)."""
    cfg = IngestConfig(cache_dir=FINE_DIR / "cache", rate_limit_seconds=0.2, max_batch_size=500)
    ts = load_targets()
    good: list[CutoutSpec] = []
    for t in ts.targets:
        spec = CutoutSpec(
            object_id=t.object_id, ra_deg=t.ra_deg, dec_deg=t.dec_deg, pixscale_arcsec=FINE_PIXSCALE
        )
        try:
            ingest_catalog([spec], cfg)
            good.append(spec)
        except (httpx.HTTPError, ValueError) as exc:
            print(f"skip {t.object_id}: {str(exc)[:60]}")
    summary = ingest_catalog(good, cfg)
    print(f"ingested {len(summary.records)} / {len(ts.targets)}")


if __name__ == "__main__":
    main()
