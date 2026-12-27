"""Phase 5 CLI: export a frozen static JSON/WebP/Parquet bundle for the 3D showcase."""

from __future__ import annotations

import argparse
from pathlib import Path

from sky_outlier.engine import EngineConfig, load_embeddings, score_patch_embeddings
from sky_outlier.export import ExportConfig, export_static_bundle
from sky_outlier.ingest import load_manifest
from sky_outlier.verify import load_verification_results


def main() -> None:
    """Assemble Phase 1-4 outputs into a frozen static 3D showcase bundle."""
    parser = argparse.ArgumentParser(description="Sky Outlier Phase 5 static bundle exporter.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/ls_dr10"),
        help="Phase 1 cache directory containing manifest.json.",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=Path("artifacts/phase2_live_embeddings.npz"),
        help="Optional Phase 2 embeddings .npz for scores and 3D PCA projection.",
    )
    parser.add_argument(
        "--verifications",
        type=Path,
        default=Path("artifacts/phase4_live_verifications.json"),
        help="Optional Phase 4 verification results JSON.",
    )
    parser.add_argument(
        "--heatmaps-dir",
        type=Path,
        default=Path("artifacts/phase2_live_heatmaps"),
        help="Optional directory of Phase 2 heatmap PNGs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/web_bundle"),
        help="Target directory for catalog.json and WebP assets.",
    )
    parser.add_argument(
        "--parquet",
        action="store_true",
        help="Also write catalog.parquet (requires optional [export] extra).",
    )
    args = parser.parse_args()

    manifest = load_manifest(args.data_dir / "manifest.json")
    if manifest is None or not manifest.records:
        raise FileNotFoundError(f"Missing Phase 1 manifest in {args.data_dir}.")

    embeddings = load_embeddings(args.embeddings) if args.embeddings.exists() else None
    patch_results = (
        score_patch_embeddings(embeddings, EngineConfig()) if embeddings is not None else None
    )
    verifications = (
        load_verification_results(args.verifications) if args.verifications.exists() else []
    )

    config = ExportConfig(
        output_dir=args.output_dir,
        write_parquet=args.parquet,
        survey=manifest.records[0].survey,
    )
    export_manifest = export_static_bundle(
        manifest.records,
        verifications,
        config,
        patch_results=patch_results,
        embeddings=embeddings,
        heatmaps_dir=args.heatmaps_dir if args.heatmaps_dir.exists() else None,
    )
    print(
        f"[Phase 5 Export] items={export_manifest.item_count} "
        f"catalog_json_gz={export_manifest.catalog_gzip_bytes / 1024:.2f}KB "
        f"max_webp={export_manifest.max_thumbnail_bytes / 1024:.2f}KB "
        f"out={export_manifest.catalog_json_path}"
    )


if __name__ == "__main__":
    main()
