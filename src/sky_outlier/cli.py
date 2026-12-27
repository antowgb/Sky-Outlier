"""``sky-outlier run targets.csv``: from a list of positions to the local viewer bundle."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import httpx
import numpy as np

from sky_outlier.cache import EmbeddingCache, EmbeddingCacheKey
from sky_outlier.engine import (
    EmbeddingBundle,
    EngineConfig,
    PatchAnomalyResult,
    PatchExtractor,
    extract_records_with_cache,
    render_heatmap,
    score_patch_embeddings,
)
from sky_outlier.export import ExportConfig, ExportManifest, export_static_bundle
from sky_outlier.feedback import (
    AdjustedScore,
    FeedbackEntry,
    MemoryBankConfig,
    build_artifact_bank,
    calibrate_type_thresholds,
    load_artifact_bank,
    load_feedback_entries,
    rescore_with_feedback,
)
from sky_outlier.ingest import (
    MAX_BATCH_SIZE,
    CutoutSpec,
    IngestConfig,
    ingest_catalog,
)
from sky_outlier.peak import PeakPosition, locate_peak
from sky_outlier.verify import (
    CatalogClient,
    VerificationConfig,
    VerificationResult,
    crossmatch_top_anomalies,
)

logger = logging.getLogger(__name__)

# Chosen on the real DR10 feedback pool (eval/real_dr10/hitl_selection.py); only meaningful
# with thresholds calibrated on labelled normals.
_CALIBRATED_DILATION = 4


@dataclass(frozen=True, slots=True)
class RunOptions:
    """Paths and switches of one end-to-end run."""

    cache_dir: Path = Path("data/cli")
    output_dir: Path = Path("artifacts/web_bundle")
    feedback_path: Path | None = None
    verify: bool = True
    top_k: int = 50


@dataclass(frozen=True, slots=True)
class RunReport:
    """What happened to each requested position."""

    export: ExportManifest
    failures: tuple[tuple[str, str], ...]
    masked: tuple[str, ...]
    verifications: tuple[VerificationResult, ...]
    ignored_labels: tuple[str, ...]


def load_targets_csv(path: Path) -> list[CutoutSpec]:
    """Read ``object_id,ra_deg,dec_deg`` rows; other columns and ``#`` lines are ignored."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(line for line in handle if not line.startswith("#"))
        required = {"object_id", "ra_deg", "dec_deg"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(sorted(missing))}")
        specs = [
            CutoutSpec(
                object_id=row["object_id"].strip(),
                ra_deg=float(row["ra_deg"]),
                dec_deg=float(row["dec_deg"]),
            )
            for row in reader
        ]
    if not specs:
        raise ValueError(f"{path}: no target rows")
    return specs


def _apply_feedback(
    entries: Sequence[FeedbackEntry],
    results: Sequence[PatchAnomalyResult],
    bundle: EmbeddingBundle,
    bank_path: Path,
) -> list[AdjustedScore]:
    """Build the artifact bank from labels, calibrate it on labelled normals, and re-rank."""
    typed = [
        e.model_copy(update={"artifact_type": "other"})
        if e.label == "artifact" and e.artifact_type is None
        else e
        for e in entries
    ]
    base = MemoryBankConfig()
    build_artifact_bank(typed, base, bundle=bundle, results=results, output_path=bank_path)

    index = {object_id: i for i, object_id in enumerate(bundle.object_ids)}
    normals = [index[e.object_id] for e in typed if e.label == "normal"]
    config = base
    if normals:
        thresholds = calibrate_type_thresholds(
            load_artifact_bank(bank_path), bundle.patch_embeddings[normals]
        )
        if thresholds:
            config = MemoryBankConfig(
                artifact_type_thresholds=thresholds, match_dilation=_CALIBRATED_DILATION
            )
    return rescore_with_feedback(results, bank_path, config, bundle=bundle)


def run_pipeline(
    specs: Sequence[CutoutSpec],
    options: RunOptions,
    *,
    http_client: httpx.Client | None = None,
    extractor: PatchExtractor | None = None,
    catalog_client: CatalogClient | None = None,
) -> RunReport:
    """Ingest, embed, score, apply labels, verify at the heatmap peak and export."""
    summary = ingest_catalog(
        specs,
        IngestConfig(cache_dir=options.cache_dir, max_batch_size=MAX_BATCH_SIZE),
        client=http_client,
    )
    records = summary.records
    engine = EngineConfig()
    cache = EmbeddingCache(
        options.cache_dir / "embeddings",
        EmbeddingCacheKey(
            backbone_name=engine.backbone_name,
            image_size_px=engine.image_size_px,
            patch_size_px=engine.patch_size_px,
        ),
    )
    extraction = extract_records_with_cache(records, engine, cache=cache, extractor=extractor)
    bundle = extraction.bundle
    if bundle is None or len(bundle.object_ids) < 2:
        raise ValueError("At least 2 usable cutouts are needed to compare them with each other.")
    results = score_patch_embeddings(bundle, engine)

    entries = load_feedback_entries(options.feedback_path) if options.feedback_path else []
    scored = set(bundle.object_ids)
    ignored = tuple(e.object_id for e in entries if e.object_id not in scored)
    entries = [e for e in entries if e.object_id in scored]
    if entries:
        adjusted = _apply_feedback(
            entries, results, bundle, options.cache_dir / "artifact_bank.npz"
        )
    else:
        adjusted = [
            AdjustedScore(
                object_id=r.object_id,
                raw_score=r.image_score,
                adjusted_score=r.image_score,
                suppressed_by_artifact=False,
                adjusted_patch_scores=r.patch_scores,
            )
            for r in results
        ]

    records_by_id = {r.object_id: r for r in records}
    check = VerificationConfig(top_k=options.top_k, cache_path=options.cache_dir / "verify.json")
    all_patches = np.asarray([a.adjusted_patch_scores for a in adjusted], dtype=np.float32)
    score_range = (
        float(np.percentile(all_patches, 5.0)),
        float(np.percentile(all_patches, 99.5)),
    )
    peaks: dict[str, PeakPosition] = {}
    patch_results: list[PatchAnomalyResult] = []
    by_id = {r.object_id: r for r in results}
    for score in adjusted:
        record = records_by_id[score.object_id]
        peaks[score.object_id] = locate_peak(
            record,
            score.adjusted_patch_scores,
            bundle.grid_size,
            search_radius_arcsec=check.search_radius_arcsec,
            max_masked_fraction=check.max_masked_fraction,
        )
        heatmap = render_heatmap(
            record.cache_path,
            score.adjusted_patch_scores,
            options.cache_dir / "heatmaps" / f"{score.object_id}_heatmap.png",
            grid_size=bundle.grid_size,
            score_range=score_range,
        )
        patch_results.append(replace(by_id[score.object_id], heatmap_path=heatmap))

    verifications: list[VerificationResult] = []
    if options.verify:
        verifications = crossmatch_top_anomalies(
            records,
            check,
            adjusted_scores=adjusted,
            client=catalog_client,
            positions={i: (p.ra_deg, p.dec_deg) for i, p in peaks.items()},
            skip={i: p.skip_reason for i, p in peaks.items() if p.skip_reason is not None},
        )

    exported = export_static_bundle(
        records,
        verifications,
        ExportConfig(output_dir=options.output_dir),
        patch_results=patch_results,
        adjusted_scores=adjusted,
        embeddings=bundle,
        peaks=peaks,
        feedback_labels={e.object_id: e.label for e in entries},
    )
    return RunReport(
        export=exported,
        failures=summary.failures,
        masked=tuple(r.object_id for r in extraction.rejected),
        verifications=tuple(verifications),
        ignored_labels=ignored,
    )


def _viewer_hint(output_dir: Path) -> str:
    """Tell how to open the bundle; ``make serve-web`` only serves the project folder."""
    url = "http://127.0.0.1:8000/web/"
    if output_dir == Path("artifacts/web_bundle"):
        return f"View it: make serve-web, then {url}"
    if output_dir.is_absolute() or ".." in output_dir.parts:
        return (
            "To view it, write the bundle inside the project (the default is artifacts/web_bundle)."
        )
    return f"View it: make serve-web, then {url}?bundle=../{output_dir.as_posix()}/catalog.json"


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="sky-outlier", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Analyse a CSV of positions and build the viewer bundle.")
    run.add_argument("targets", type=Path, help="CSV with object_id, ra_deg, dec_deg columns.")
    run.add_argument("--feedback", type=Path, help="feedback.json downloaded from the viewer.")
    run.add_argument("--cache-dir", type=Path, default=Path("data/cli"))
    run.add_argument("--output-dir", type=Path, default=Path("artifacts/web_bundle"))
    run.add_argument("--top-k", type=int, default=50, help="Candidates sent to SIMBAD/NED.")
    run.add_argument("--no-verify", action="store_true", help="Skip the catalogue queries.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    options = RunOptions(
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        feedback_path=args.feedback,
        verify=not args.no_verify,
        top_k=args.top_k,
    )
    try:
        report = run_pipeline(load_targets_csv(args.targets), options)
    except (OSError, ValueError, ImportError, httpx.HTTPError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    counts: dict[str, int] = {}
    for item in report.verifications:
        key = item.abstention_reason or item.status
        counts[key] = counts.get(key, 0) + 1
    print(f"Exported {report.export.item_count} cutouts to {options.output_dir}")
    for object_id, error in report.failures:
        print(f"  not downloaded: {object_id} ({error.splitlines()[0]})")
    if report.masked:
        print(f"  too masked to score: {', '.join(report.masked)}")
    if report.ignored_labels:
        print(f"  labels ignored (not scored in this run): {', '.join(report.ignored_labels)}")
    if counts:
        print("  catalogue check: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(_viewer_hint(options.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
