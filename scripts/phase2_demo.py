"""Phase 2 demo CLI: run patch anomaly scoring and render explainable heatmaps."""

from __future__ import annotations

import argparse
import resource
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from sky_outlier.engine import (
    EmbeddingBundle,
    EngineConfig,
    extract_patch_embeddings,
    l2_normalize,
    render_anomaly_grid,
    score_anomalies,
)
from sky_outlier.ingest import load_manifest


class LocalPatchStatsExtractor:
    """Offline deterministic patch extractor for synthetic Phase 2 demos without PyTorch."""

    def extract(
        self,
        image_paths: Sequence[Path],
        object_ids: Sequence[str],
        config: EngineConfig,
    ) -> EmbeddingBundle:
        """Compute per-patch visual descriptors (RGB mean, std, gradient energy) per 14x14 tile."""
        patch_px = config.patch_size_px
        img_px = config.image_size_px
        grid_side = img_px // patch_px

        all_patches: list[NDArray[np.float32]] = []
        all_cls: list[NDArray[np.float32]] = []

        for path in image_paths:
            with Image.open(path) as img:
                rgb = img.convert("RGB").resize((img_px, img_px), resample=Image.Resampling.BICUBIC)
                arr = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)

            tiles = arr.reshape(grid_side, patch_px, grid_side, patch_px, 3)
            tiles = tiles.transpose(0, 2, 1, 3, 4).reshape(
                grid_side * grid_side, patch_px, patch_px, 3
            )

            mean_rgb = tiles.mean(axis=(1, 2))
            std_rgb = tiles.std(axis=(1, 2))
            max_rgb = tiles.max(axis=(1, 2))
            dx = np.abs(np.diff(tiles, axis=2)).mean(axis=(1, 2))
            dy = np.abs(np.diff(tiles, axis=1)).mean(axis=(1, 2))
            feats = np.concatenate((mean_rgb, std_rgb * 2.0, max_rgb, dx * 3.0, dy * 3.0), axis=-1)

            normed = l2_normalize(feats)
            all_patches.append(normed)
            all_cls.append(l2_normalize(normed.mean(axis=0)))

        return EmbeddingBundle(
            object_ids=tuple(object_ids),
            image_paths=tuple(image_paths),
            patch_embeddings=np.ascontiguousarray(np.stack(all_patches, axis=0), dtype=np.float32),
            cls_embeddings=np.ascontiguousarray(np.stack(all_cls, axis=0), dtype=np.float32),
            grid_size=(grid_side, grid_side),
            backbone_name="local-patch-stats-demo",
        )


def _collect_synthetic_inputs(data_dir: Path) -> tuple[list[Path], list[str]]:
    """Load preprocessed PNG paths from Phase 1 synthetic demo cache."""
    manifest = load_manifest(data_dir / "manifest.json")
    if manifest is None or not manifest.records:
        raise FileNotFoundError(
            f"Missing Phase 1 manifest in {data_dir}. "
            "Run `PYTHONPATH=src python3 scripts/phase1_demo.py --mode synthetic` first."
        )
    paths = [record.cache_path for record in manifest.records]
    object_ids = [record.object_id for record in manifest.records]
    return paths, object_ids


def _collect_live_inputs(data_dir: Path) -> tuple[list[Path], list[str]]:
    """Load preprocessed PNG paths from a live Phase 1 manifest."""
    manifest = load_manifest(data_dir / "manifest.json")
    if manifest is None or not manifest.records:
        raise FileNotFoundError(
            f"Missing manifest in {data_dir}. "
            "Run `PYTHONPATH=src python3 scripts/phase1_demo.py --mode live --count 200` first."
        )
    paths = [record.cache_path for record in manifest.records]
    object_ids = [record.object_id for record in manifest.records]
    return paths, object_ids


def main() -> None:
    """Run Phase 2 embedding extraction, FAISS/numpy k-NN scoring, and heatmap rendering."""
    parser = argparse.ArgumentParser(description="Sky Outlier Phase 2 patch engine demo.")
    parser.add_argument(
        "--mode",
        choices=("synthetic", "live"),
        default="synthetic",
        help="Run offline synthetic patch-stats demo or live DINOv2 + FAISS CPU pipeline.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Phase 1 cache directory containing manifest.json.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of top anomalies to render into heatmaps and contact grid.",
    )
    args = parser.parse_args()

    if args.mode == "synthetic":
        data_dir = args.data_dir or Path("data/demo_synthetic")
        image_paths, object_ids = _collect_synthetic_inputs(data_dir)
        embeddings_path = Path("artifacts/phase2_synthetic_embeddings.npz")
        heatmaps_dir = Path("artifacts/phase2_heatmaps")
        grid_path = Path("artifacts/phase2_heatmap_grid.png")
        extractor = LocalPatchStatsExtractor()
    else:
        data_dir = args.data_dir or Path("data/ls_dr10")
        image_paths, object_ids = _collect_live_inputs(data_dir)
        embeddings_path = Path("artifacts/phase2_live_embeddings.npz")
        heatmaps_dir = Path("artifacts/phase2_live_heatmaps")
        grid_path = Path("artifacts/phase2_live_heatmap_grid.png")
        extractor = None

    config = EngineConfig()

    t0 = time.perf_counter()
    bundle = extract_patch_embeddings(
        image_paths,
        config,
        object_ids=object_ids,
        output_path=embeddings_path,
        extractor=extractor,
    )
    t_extract = time.perf_counter() - t0

    t1 = time.perf_counter()
    results = score_anomalies(
        embeddings_path,
        config,
        heatmaps_dir=heatmaps_dir,
        top_heatmaps=args.top_k,
    )
    t_score = time.perf_counter() - t1

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    per_cutout_ms = ((t_extract + t_score) / len(image_paths)) * 1000.0
    print(
        f"[Phase 2 | mode={args.mode}] cutouts={len(image_paths)} "
        f"backbone={bundle.backbone_name} extract={t_extract:.2f}s score={t_score:.2f}s "
        f"avg={per_cutout_ms:.1f}ms/cutout peak_rss={peak_rss_mb:.1f}MB"
    )
    for rank_idx, item in enumerate(results[: args.top_k], start=1):
        print(f"  #{rank_idx:02d} {item.object_id}: top1%={item.image_score:.4f}")

    paths_by_id = dict(zip(object_ids, image_paths, strict=True))
    render_anomaly_grid(results, paths_by_id, grid_path, max_items=args.top_k)
    print(f"Heatmap grid written to {grid_path}")


if __name__ == "__main__":
    main()
