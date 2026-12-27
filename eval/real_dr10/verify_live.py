"""Live SIMBAD/NED cross-match of the top-K DR10 control cutouts, old vs weighted crowded rule.

NED-only when SIMBAD mirrors are down: the strict rule still applies (a query with zero NED
matches while SIMBAD failed raises CatalogQueryError and is abstained as network_unavailable).
Writes eval/real_dr10/verify_live.json. Run: python -m eval.real_dr10.verify_live
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from eval.real_dr10.targets import load_targets
from sky_outlier.ingest import load_manifest
from sky_outlier.verify import (
    VerificationConfig,
    _classify_matches,
    crossmatch_top_anomalies,
    load_verification_cache,
)

DATA = Path("data/real_dr10")
OUT = Path(__file__).with_name("verify_live.json")


def main(top_k: int = 40) -> None:
    """Cross-match the top-K cutouts by raw patch score and compare crowded rules."""
    from eval.real_dr10.run import run_scores

    scores = run_scores()  # {object_id: raw patch score}
    manifest = load_manifest(DATA / "cache" / "manifest.json")
    assert manifest is not None
    by_id = {r.object_id: r for r in manifest.records}
    ts = load_targets()
    ranked = sorted(
        (t for t in ts.targets if t.object_id in scores), key=lambda t: -scores[t.object_id]
    )
    cands = [by_id[t.object_id] for t in ranked[:top_k] if not t.is_artifact]
    cfg = VerificationConfig(
        top_k=top_k, cache_path=DATA / "verify_cache.json", rate_limit_seconds=0.5
    )
    results = crossmatch_top_anomalies(cands, cfg)

    cache = load_verification_cache(cfg.cache_path)
    old_rule: Counter[str] = Counter()
    for r in results:
        rec = by_id[r.object_id]
        key = f"{rec.ra_deg:.6f}_{rec.dec_deg:.6f}_{cfg.search_radius_arcsec:.2f}"
        if key in cache:
            old = _classify_matches(
                r.object_id,
                cache[key],
                max_crowded_matches=3,
                from_cache=True,
                crowded_weight_threshold=0.0,
            )  # threshold 0 reproduces a count-only rule
            old_rule[old.abstention_reason or old.status] += 1
    new_rule = Counter(r.abstention_reason or r.status for r in results)
    payload = {
        "n_queried": len(cands),
        "weighted_rule": dict(new_rule),
        "count_only_rule_same_matches": dict(old_rule),
        "per_object": {
            r.object_id: {
                "group": next(t.group for t in ts.targets if t.object_id == r.object_id),
                "status": r.status,
                "reason": r.abstention_reason,
                "crowding_score": r.crowding_score,
                "n_matches": len(r.matches),
            }
            for r in results
        },
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "per_object"}, indent=1))


if __name__ == "__main__":
    main()
