"""Run the real Legacy Surveys DR10 control benchmark (CPU-only, frozen DINOv2).

    python -m eval.benchmark --mode real-dr10            # downloads cutouts on first run
    python -m eval.real_dr10.run --refresh-embeddings    # force re-embedding

Results are REAL-DATA results on a small curated control set; they are never mixed with the
synthetic benchmark. See eval/real_dr10/README.md for provenance, label policy and limits.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eval.benchmark import (
    compute_auroc,
    compute_pr_auc,
    compute_precision_at_k,
    score_cls_baseline,
)
from eval.real_dr10.targets import Target, TargetSet, load_targets
from sky_outlier.cache import EmbeddingCache, EmbeddingCacheKey
from sky_outlier.engine import EngineConfig, extract_records_with_cache
from sky_outlier.feedback import (
    FeedbackEntry,
    MemoryBankConfig,
    build_artifact_bank,
    calibrate_type_thresholds,
    load_artifact_bank,
    rescore_with_feedback,
)
from sky_outlier.index import PatchIndexConfig, update_index_and_score
from sky_outlier.ingest import CutoutSpec, IngestConfig, ingest_catalog

DATA_DIR = Path("data/real_dr10")
RESULTS_PATH = Path(__file__).with_name("results.json")
MAX_MASKED_FRACTION = 0.15
BOOTSTRAP_RESAMPLES = 1000


@dataclass(frozen=True, slots=True)
class MetricCI:
    """Point estimate with a seeded percentile-bootstrap 95% interval."""

    value: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True, slots=True)
class ViewMetrics:
    """Detection metrics for one method on one evaluation view of the holdout."""

    method: str
    n_items: int
    n_positives: int
    auroc: MetricCI
    pr_auc: MetricCI
    precision_at_20: MetricCI


def _bootstrap(
    y: NDArray[np.int_],
    s: NDArray[np.float64],
    fn: Callable[[NDArray[np.int_], NDArray[np.float64]], float],
    seed: int,
) -> MetricCI:
    rng = np.random.default_rng(seed)
    point = float(fn(y, s))
    draws: list[float] = []
    n = y.size
    for _ in range(BOOTSTRAP_RESAMPLES):
        pick = rng.integers(0, n, size=n)
        if y[pick].sum() == 0 or y[pick].sum() == n:
            continue
        draws.append(float(fn(y[pick], s[pick])))
    lo, hi = np.percentile(draws, [2.5, 97.5]) if draws else (float("nan"), float("nan"))
    return MetricCI(point, float(lo), float(hi))


def view_metrics(
    method: str, ids: list[str], labels: dict[str, int], scores: dict[str, float], seed: int
) -> ViewMetrics:
    """Compute AUROC / PR-AUC / Precision@20 with bootstrap CIs for the given ids."""
    y = np.asarray([labels[i] for i in ids], dtype=np.int_)
    s = np.asarray([scores[i] for i in ids], dtype=np.float64)
    return ViewMetrics(
        method=method,
        n_items=len(ids),
        n_positives=int(y.sum()),
        auroc=_bootstrap(y, s, compute_auroc, seed),
        pr_auc=_bootstrap(y, s, compute_pr_auc, seed + 1),
        precision_at_20=_bootstrap(y, s, lambda a, b: compute_precision_at_k(a, b, k=20), seed + 2),
    )


def _specs(ts: TargetSet) -> list[CutoutSpec]:
    return [
        CutoutSpec(
            object_id=t.object_id,
            ra_deg=t.ra_deg,
            dec_deg=t.dec_deg,
            survey=ts.survey,
            pixscale_arcsec=ts.pixscale_arcsec,
            size_px=ts.size_px,
        )
        for t in ts.targets
    ]


def _feedback(pool: list[Target]) -> list[FeedbackEntry]:
    """Artifacts become typed prototypes; labelled normals only calibrate thresholds."""
    return [
        FeedbackEntry(
            object_id=t.object_id,
            label="artifact" if t.is_artifact else "normal",
            artifact_type=t.artifact_type,
            note=f"{t.group} (feedback_pool)",
        )
        for t in pool
    ]


def run(refresh_embeddings: bool = False) -> dict[str, Any]:
    """Execute the full real-data benchmark and return the JSON-serializable report."""
    ts = load_targets()
    by_id = {t.object_id: t for t in ts.targets}
    pool = [t for t in ts.targets if t.role == "feedback_pool"]
    holdout = [t for t in ts.targets if t.role == "eval_holdout"]
    assert not ({t.object_id for t in pool} & {t.object_id for t in holdout})

    summary = ingest_catalog(
        _specs(ts), IngestConfig(cache_dir=DATA_DIR / "cache", rate_limit_seconds=0.2)
    )
    if summary.failures:
        raise RuntimeError(f"Benchmark needs every target; ingestion failed: {summary.failures}")
    records = [r for r in summary.records if r.object_id in by_id]
    cfg = EngineConfig()
    cache = EmbeddingCache(
        DATA_DIR / "embeddings",
        EmbeddingCacheKey(
            backbone_name=cfg.backbone_name,
            image_size_px=cfg.image_size_px,
            patch_size_px=cfg.patch_size_px,
        ),
    )
    if refresh_embeddings:
        for path in (DATA_DIR / "embeddings").rglob("*.npz"):
            path.unlink()

    t0 = time.perf_counter()
    report = extract_records_with_cache(records, cfg, cache=cache, max_masked_fraction=None)
    extract_sec = time.perf_counter() - t0
    bundle = report.bundle
    assert bundle is not None

    # Per-cutout DINOv2 latency, measured on a fresh batch-of-1 pass over a sample (CPU).
    from sky_outlier.engine import DINOv2PatchExtractor

    extractor = DINOv2PatchExtractor()
    sample = records[: min(24, len(records))]
    extractor.extract(
        [Path(r.cache_path) for r in sample[:2]], [r.object_id for r in sample[:2]], cfg
    )
    lat_ms: list[float] = []
    for rec in sample:
        t1 = time.perf_counter()
        extractor.extract([Path(rec.cache_path)], [rec.object_id], cfg)
        lat_ms.append((time.perf_counter() - t1) * 1000.0)

    index_dir = DATA_DIR / "index"
    if index_dir.exists():
        for child in index_dir.iterdir():
            child.unlink()
    t2 = time.perf_counter()
    patch_results, _added = update_index_and_score(
        index_dir, bundle, cfg, index_config=PatchIndexConfig(), save=True
    )
    score_sec = time.perf_counter() - t2
    patch_scores = {r.object_id: r.image_score for r in patch_results}
    cls_scores = score_cls_baseline(bundle, cfg)

    entries = _feedback(pool)
    bank_dir = DATA_DIR / "banks"
    bank_dir.mkdir(parents=True, exist_ok=True)
    row_of = {oid: i for i, oid in enumerate(bundle.object_ids)}
    pool_normal_rows = [row_of[t.object_id] for t in pool if not t.is_artifact]
    hitl: dict[str, dict[str, float]] = {}
    calibrated: dict[str, float] = {}
    flagged: dict[str, dict[str, bool]] = {}
    sel_path = Path(__file__).with_name("hitl_selection.json")
    selected = json.loads(sel_path.read_text())["selected"] if sel_path.exists() else None
    names = ["patch_top1_hitl", "patch_top1_hitl_calibrated"]
    if selected is not None:
        names.append("patch_top1_hitl_calibrated_dilated")
    for name in names:
        extra = (
            {
                "prototypes_per_artifact": selected["prototypes_per_artifact"],
                "match_dilation": selected["match_dilation"],
            }
            if name.endswith("dilated") and selected is not None
            else {}
        )
        bank_cfg = MemoryBankConfig(artifact_type_thresholds=calibrated, **extra)  # type: ignore[arg-type]
        bank_path = bank_dir / f"{name}.npz"
        build_artifact_bank(
            entries, bank_cfg, bundle=bundle, results=patch_results, output_path=bank_path
        )
        if name == "patch_top1_hitl" and not calibrated:
            # Thresholds come ONLY from labelled-normal feedback_pool patches (no holdout use).
            calibrated = {
                str(kind): value
                for kind, value in calibrate_type_thresholds(
                    load_artifact_bank(bank_path), bundle.patch_embeddings[pool_normal_rows]
                ).items()
            }
        rescored = rescore_with_feedback(patch_results, bank_path, bank_cfg, bundle=bundle)
        hitl[name] = {s.object_id: s.adjusted_score for s in rescored}
        flagged[name] = {s.object_id: s.artifact_match for s in rescored}

    methods: dict[str, dict[str, float]] = {
        "global_cls_knn": cls_scores,
        "patch_top1_raw": patch_scores,
        **hitl,
    }
    labels = {t.object_id: int(t.is_anomaly) for t in ts.targets}
    masked = {r.object_id: r.masked_fraction for r in records}
    hold_ids = [t.object_id for t in holdout]
    no_art = [i for i in hold_ids if not by_id[i].is_artifact]
    pipeline_ids = [i for i in hold_ids if masked[i] <= MAX_MASKED_FRACTION]

    views: dict[str, list[ViewMetrics]] = {}
    for view, ids in (
        ("anomalies_vs_normals_no_artifacts", no_art),
        ("anomalies_vs_all_artifacts_as_negatives", hold_ids),
        ("pipeline_with_masked_prefilter", pipeline_ids),
    ):
        views[view] = [view_metrics(m, ids, labels, sc, seed=2026) for m, sc in methods.items()]
    by_group: dict[str, dict[str, MetricCI]] = {}
    for group in ("lens", "merger"):
        ids = [i for i in no_art if by_id[i].group in (group, "normal_galaxy", "random_field")]
        by_group[group] = {
            m: view_metrics(m, ids, {i: int(by_id[i].group == group) for i in ids}, sc, 2026).auroc
            for m, sc in methods.items()
        }

    def _rate(name: str, ids: list[str]) -> float:
        return float(np.mean([flagged[name][i] for i in ids])) if ids else float("nan")

    hold_art = [i for i in hold_ids if by_id[i].is_artifact]
    hold_non_art = [i for i in hold_ids if not by_id[i].is_artifact]
    hitl_flag_rates = {
        name: {
            "holdout_artifacts_flagged": _rate(name, hold_art),
            "holdout_non_artifacts_flagged": _rate(name, hold_non_art),
        }
        for name in flagged
    }

    peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    counts: dict[str, int] = {}
    for t in ts.targets:
        counts[t.group] = counts.get(t.group, 0) + 1
    return {
        "kind": "REAL_DATA",
        "dataset_name": ts.dataset_name,
        "survey": ts.survey,
        "pixscale_arcsec": ts.pixscale_arcsec,
        "target_set_generated_at": ts.generated_at,
        "n_total": len(ts.targets),
        "n_feedback_pool": len(pool),
        "n_eval_holdout": len(holdout),
        "group_counts": counts,
        "holdout_group_counts": {
            g: sum(1 for t in holdout if t.group == g) for g in sorted(counts)
        },
        "masked_over_threshold_in_holdout": len(hold_ids) - len(pipeline_ids),
        "views": {k: [asdict(v) for v in vs] for k, vs in views.items()},
        "auroc_by_anomaly_group": {
            g: {m: asdict(ci) for m, ci in d.items()} for g, d in by_group.items()
        },
        "calibrated_type_thresholds_from_pool_normals": calibrated,
        "n_feedback_pool_normals": len(pool_normal_rows),
        "hitl_flag_rates": hitl_flag_rates,
        "hitl_pool_only_selection": selected,
        "performance": {
            "dinov2_batch_extract_seconds_total": extract_sec,
            "dinov2_cache_hits": report.cache_hits,
            "dinov2_cache_misses": report.cache_misses,
            "dinov2_single_cutout_ms_p50": float(np.percentile(lat_ms, 50)),
            "dinov2_single_cutout_ms_p95": float(np.percentile(lat_ms, 95)),
            "dinov2_latency_samples": len(lat_ms),
            "index_add_and_score_seconds": score_sec,
            "index_scoring_ms_per_cutout_amortized": score_sec / len(records) * 1000.0,
            "patches_indexed": int(
                bundle.patch_embeddings.shape[0] * bundle.patch_embeddings.shape[1]
            ),
            "peak_rss_gib": peak_gib,
            "peak_rss_note": "ru_maxrss of this process (includes PyTorch + DINOv2).",
        },
        "label_policy": (
            "positives = NED-catalogued gravitational lenses and interacting/merging systems; "
            "negatives = NED-catalogued regular galaxies, random sky fields, and real artifacts "
            "(bright-star halos/spikes, footprint edges). Labels are catalogue-level, not "
            "visually re-verified."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Real DR10 control benchmark.")
    parser.add_argument("--refresh-embeddings", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    args, _ = parser.parse_known_args(argv)
    result = run(refresh_embeddings=args.refresh_embeddings)
    tmp = args.output.with_name(f".{args.output.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, args.output)
    print(f"[REAL DR10] total={result['n_total']} holdout={result['n_eval_holdout']}")
    for view, rows in result["views"].items():
        print(f"\n{view}")
        print("| Method | n | pos | AUROC [95% CI] | PR-AUC | P@20 |")
        print("| :--- | ---: | ---: | :--- | ---: | ---: |")
        for r in rows:
            a, p, k = r["auroc"], r["pr_auc"], r["precision_at_20"]
            print(
                f"| {r['method']} | {r['n_items']} | {r['n_positives']} | "
                f"{a['value']:.3f} [{a['ci_low']:.2f}, {a['ci_high']:.2f}] | "
                f"{p['value']:.3f} | {k['value']:.2f} |"
            )
    print(f"\nWritten {args.output}")


if __name__ == "__main__":
    main()


def run_scores() -> dict[str, float]:
    """Raw patch top-1% scores of every target (uses the cached embeddings, no network)."""
    from sky_outlier.engine import score_patch_embeddings
    from sky_outlier.ingest import load_manifest

    manifest = load_manifest(DATA_DIR / "cache" / "manifest.json")
    assert manifest is not None
    cfg = EngineConfig()
    cache = EmbeddingCache(
        DATA_DIR / "embeddings",
        EmbeddingCacheKey(
            backbone_name=cfg.backbone_name,
            image_size_px=cfg.image_size_px,
            patch_size_px=cfg.patch_size_px,
        ),
    )
    ids = {t.object_id for t in load_targets().targets}
    records = [r for r in manifest.records if r.object_id in ids]
    bundle = extract_records_with_cache(records, cfg, cache=cache, max_masked_fraction=None).bundle
    assert bundle is not None
    return {r.object_id: r.image_score for r in score_patch_embeddings(bundle, cfg)}
