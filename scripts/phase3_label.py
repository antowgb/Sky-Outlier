"""Phase 3 CLI helper: initialize an editable feedback template or apply HITL rescoring."""

from __future__ import annotations

import argparse
from pathlib import Path

from sky_outlier.engine import EngineConfig, load_embeddings, score_patch_embeddings
from sky_outlier.feedback import (
    MemoryBankConfig,
    build_artifact_bank,
    export_feedback_template,
    load_feedback_entries,
    rescore_with_feedback,
)


def main() -> None:
    """Generate a top-K feedback template JSON or apply human feedback to re-rank anomalies."""
    parser = argparse.ArgumentParser(description="Sky Outlier Phase 3 HITL feedback helper.")
    parser.add_argument(
        "--embeddings",
        type=Path,
        required=True,
        help="Path to Phase 2 embeddings .npz bundle.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--init-template",
        action="store_true",
        help="Write an editable JSON feedback template from top-K Phase 2 anomalies.",
    )
    group.add_argument(
        "--apply",
        action="store_true",
        help="Build artifact memory bank from feedback JSON and print re-ranked anomalies.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/phase3_feedback.json"),
        help="Output JSON path for --init-template.",
    )
    parser.add_argument(
        "--feedback",
        type=Path,
        default=Path("artifacts/phase3_feedback.json"),
        help="Input feedback JSON path for --apply.",
    )
    parser.add_argument(
        "--bank-out",
        type=Path,
        default=Path("artifacts/phase3_artifact_bank.npz"),
        help="Output .npz memory bank path for --apply.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Number of top anomalies to export or display.",
    )
    args = parser.parse_args()

    bundle = load_embeddings(args.embeddings)
    results = score_patch_embeddings(bundle, EngineConfig())

    if args.init_template:
        out_path = export_feedback_template(results, args.output, top_k=args.top_k)
        print(f"Feedback template ({min(args.top_k, len(results))} entries) written to {out_path}")
        return

    entries = load_feedback_entries(args.feedback)
    bank_config = MemoryBankConfig()
    bank_path = build_artifact_bank(
        entries,
        bank_config,
        bundle=bundle,
        results=results,
        output_path=args.bank_out,
    )
    adjusted = rescore_with_feedback(results, bank_path, bank_config, bundle=bundle)
    raw_ranks = {item.object_id: idx + 1 for idx, item in enumerate(results)}

    print(f"Artifact bank saved to {bank_path} ({len(entries)} feedback entries).")
    print("| Rank | Raw Rank | Object ID | Raw Score | Adjusted Score | Status |")
    print("| ---: | ---: | :--- | ---: | ---: | :--- |")
    for new_rank, score in enumerate(adjusted[: args.top_k], start=1):
        status = "SUPPRESSED" if score.suppressed_by_artifact else "KEPT"
        print(
            f"| #{new_rank:02d} | #{raw_ranks[score.object_id]:02d} | {score.object_id} | "
            f"{score.raw_score:.4f} | {score.adjusted_score:.4f} | {status} |"
        )


if __name__ == "__main__":
    main()
