"""Add real footprint-edge artifacts by locating the DR10 coverage boundary.

For each RA, scan declinations for a covered/uncovered transition (HTTP 200 vs 500), bisect it,
then request cutouts straddling the boundary and keep those whose MEASURED masked_fraction is in
(0.15, 0.90). They are appended to targets.json as `masked_edge` artifacts. All cutouts at one RA
share a role (source-level split); ~40% of RAs (seeded) go to the feedback_pool.
Existing targets are untouched. Cosmic rays: DR10 coadds are cosmic-ray cleaned, so there are no
real examples to add from them.
"""

from __future__ import annotations

import httpx
import numpy as np

from eval.real_dr10.run import DATA_DIR
from eval.real_dr10.targets import Target, TargetSet, load_targets, save_targets
from sky_outlier.ingest import CutoutSpec, IngestConfig, build_legacy_survey_url, ingest_catalog

RAS = [float(r) for r in range(102, 262, 10)]
PIX = 0.5


def covered(client: httpx.Client, ra: float, dec: float) -> bool:
    """True when the Legacy Surveys cutout service returns data for this position."""
    spec = CutoutSpec(object_id="probe", ra_deg=ra, dec_deg=dec, pixscale_arcsec=PIX, size_px=28)
    try:
        resp = client.get(build_legacy_survey_url(spec))
    except httpx.HTTPError:
        return False
    return resp.status_code == 200


def boundaries(client: httpx.Client, ra: float) -> list[tuple[float, float]]:
    """Return (covered_dec, uncovered_dec) bisected to ~0.5 arcsec for each transition."""
    scan = [float(d) for d in range(-27, 35, 4)]
    flags = [covered(client, ra, d) for d in scan]
    out: list[tuple[float, float]] = []
    for i in range(len(scan) - 1):
        if flags[i] == flags[i + 1]:
            continue
        cov, unc = (scan[i], scan[i + 1]) if flags[i] else (scan[i + 1], scan[i])
        for _ in range(12):
            mid = (cov + unc) / 2.0
            if covered(client, ra, mid):
                cov = mid
            else:
                unc = mid
        out.append((cov, unc))
    return out


def main() -> None:
    """Find boundaries, ingest straddling cutouts, append qualifying edges to targets.json."""
    rng = np.random.default_rng(2027)
    ts = load_targets()
    existing = {t.object_id for t in ts.targets}
    # Probe in a scratch cache: ingest_catalog rewrites manifest.json for the specs it is given,
    # so the real cache is only touched once, at the end, with every spec.
    cfg = IngestConfig(
        cache_dir=DATA_DIR / "edge_probe", rate_limit_seconds=0.2, max_batch_size=500
    )
    new: list[Target] = []
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for ra in RAS:
            for t_idx, (cov, unc) in enumerate(boundaries(client, ra)):
                sign = 1.0 if unc > cov else -1.0
                for off in (-0.004, -0.002, 0.0, 0.002, 0.004):  # +-14" around the boundary
                    dec = cov + sign * off
                    tag = f"{off:+.3f}".replace("+", "p").replace("-", "m")
                    oid = f"edge2-{int(ra):03d}{t_idx}-{tag}"
                    if oid in existing or not -90.0 < dec < 90.0:
                        continue
                    spec = CutoutSpec(object_id=oid, ra_deg=ra, dec_deg=dec, pixscale_arcsec=PIX)
                    try:
                        rec = ingest_catalog([spec], cfg).records[0]
                    except (httpx.HTTPError, ValueError, IndexError):
                        continue
                    if 0.15 < rec.masked_fraction < 0.90:
                        new.append(
                            Target(
                                object_id=oid,
                                group="masked_edge",
                                ra_deg=ra,
                                dec_deg=dec,
                                role="eval_holdout",
                                artifact_type="masked_edge",
                                source=(
                                    "DR10 coverage-boundary bisection, measured "
                                    f"masked_fraction={rec.masked_fraction:.2f}"
                                ),
                            )
                        )
                        print(oid, round(dec, 4), round(rec.masked_fraction, 2), flush=True)
    sources = sorted({t.object_id.split("-")[1] for t in new})
    pool = set(rng.permutation(sources)[: max(1, round(0.4 * len(sources)))]) if sources else set()
    new = [
        t.model_copy(
            update={
                "role": "feedback_pool" if t.object_id.split("-")[1] in pool else "eval_holdout"
            }
        )
        for t in new
    ]
    merged = TargetSet.model_validate(
        {**ts.model_dump(mode="json"), "targets": [*ts.targets, *new]}
    )
    save_targets(merged)
    main_cfg = IngestConfig(
        cache_dir=DATA_DIR / "cache", rate_limit_seconds=0.2, max_batch_size=500
    )
    specs = [
        CutoutSpec(object_id=t.object_id, ra_deg=t.ra_deg, dec_deg=t.dec_deg, pixscale_arcsec=PIX)
        for t in merged.targets
    ]
    summary = ingest_catalog(specs, main_cfg)  # existing ones are cache hits; manifest rebuilt
    print(f"manifest now holds {len(summary.records)} records")
    print(f"added {len(new)} edge cutouts ({sum(t.role == 'feedback_pool' for t in new)} pool)")


if __name__ == "__main__":
    main()
