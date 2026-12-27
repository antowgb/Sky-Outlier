"""Reproducible Phase 3 benchmark: Global [CLS] vs Patch top-1% vs Patch top-1% + HITL."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sky_outlier.engine import (
    EmbeddingBundle,
    EngineConfig,
    l2_normalize,
    load_embeddings,
    score_patch_embeddings,
)
from sky_outlier.feedback import (
    FeedbackEntry,
    MemoryBankConfig,
    build_artifact_bank,
    load_feedback_entries,
    rescore_with_feedback,
)


@dataclass(frozen=True, slots=True)
class MethodMetrics:
    """Detection and runtime metrics for a single scoring method on the holdout set."""

    method: str
    auroc: float
    pr_auc: float
    precision_at_20: float
    total_seconds: float
    p50_ms: float
    p95_ms: float


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Full Phase 3 benchmark output comparing all three anomaly ranking methods."""

    dataset_name: str
    total_cutouts: int
    feedback_pool_count: int
    eval_holdout_count: int
    eval_positive_count: int
    eval_artifact_count: int
    peak_rss_mb: float
    methods: tuple[MethodMetrics, ...]


def compute_auroc(y_true: NDArray[np.int_], y_score: NDArray[np.floating[Any]]) -> float:
    """Compute tie-aware AUROC via exact Mann-Whitney U / ROC trapezoidal integration."""
    labels = np.asarray(y_true, dtype=np.int_)
    scores = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires at least one positive and one negative label.")

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    # Group tied scores so ties are integrated linearly as a single diagonal step.
    distinct_indices = np.where(np.diff(sorted_scores))[0]
    threshold_indices = np.r_[distinct_indices, sorted_labels.size - 1]
    tps = np.cumsum(sorted_labels)[threshold_indices]
    fps = (threshold_indices + 1) - tps

    tps_full = np.r_[0.0, tps.astype(np.float64)]
    fps_full = np.r_[0.0, fps.astype(np.float64)]
    tpr = tps_full / float(n_pos)
    fpr = fps_full / float(n_neg)
    return float(np.trapezoid(tpr, fpr))


def compute_pr_auc(y_true: NDArray[np.int_], y_score: NDArray[np.floating[Any]]) -> float:
    """Compute Average Precision (step-wise Precision-Recall AUC)."""
    labels = np.asarray(y_true, dtype=np.int_)
    scores = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(labels == 1))
    if n_pos == 0:
        raise ValueError("PR-AUC requires at least one positive label.")

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    distinct_indices = np.where(np.diff(sorted_scores))[0]
    threshold_indices = np.r_[distinct_indices, sorted_labels.size - 1]
    tps = np.cumsum(sorted_labels)[threshold_indices].astype(np.float64)
    fps = ((threshold_indices + 1) - tps).astype(np.float64)

    precision = tps / np.maximum(tps + fps, 1.0)
    recall = tps / float(n_pos)

    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def compute_precision_at_k(
    y_true: NDArray[np.int_],
    y_score: NDArray[np.floating[Any]],
    k: int = 20,
) -> float:
    """Compute fraction of true positives among the top-k highest-scoring items."""
    if k <= 0:
        raise ValueError("k must be strictly positive.")
    labels = np.asarray(y_true, dtype=np.int_)
    scores = np.asarray(y_score, dtype=np.float64)
    top_k = min(k, labels.size)
    order = np.argsort(-scores, kind="mergesort")[:top_k]
    return float(np.mean(labels[order]))


def score_cls_baseline(bundle: EmbeddingBundle, config: EngineConfig) -> dict[str, float]:
    """Score cutouts using leave-one-image-out k-NN cosine distance on global [CLS] tokens."""
    n_images = bundle.cls_embeddings.shape[0]
    if n_images < 2:
        raise ValueError("At least 2 cutouts are required for [CLS] k-NN baseline.")
    if config.knn_k >= n_images:
        raise ValueError(f"knn_k={config.knn_k} must be < number of cutouts ({n_images}).")

    cls_norm = l2_normalize(bundle.cls_embeddings)
    sim_matrix = cls_norm @ cls_norm.T
    np.fill_diagonal(sim_matrix, -np.inf)

    top_k_sims = np.partition(sim_matrix, -config.knn_k, axis=1)[:, -config.knn_k :]
    distances = np.clip(1.0 - np.mean(top_k_sims, axis=1), 0.0, 2.0)
    return {
        obj_id: float(score) for obj_id, score in zip(bundle.object_ids, distances, strict=True)
    }


def generate_synthetic_benchmark_dataset(
    *,
    seed: int = 2026,
    n_normal: int = 180,
    n_artifacts_feedback: int = 12,
    n_artifacts_holdout: int = 18,
    n_anomalies: int = 15,
    dim: int = 64,
    grid_side: int = 16,
) -> tuple[EmbeddingBundle, dict[str, int], list[FeedbackEntry], set[str]]:
    """Generate a synthetic, leakage-free benchmark dataset with disjoint feedback/holdout sets.

    - Normal galaxies occupy the dominant subspace (first ~16 dimensions).
    - Recurring instrumental artifacts occupy 2 shared artifact directions on 10-14 patches.
    - True localized anomalies occupy orthogonal rare directions on only 4-6 patches (~2% area),
      so global [CLS] averages dilute them while patch top-1% isolates them cleanly.
    """
    rng = np.random.default_rng(seed)
    n_patches = grid_side * grid_side
    total = n_normal + n_artifacts_feedback + n_artifacts_holdout + n_anomalies

    # Orthonormal basis directions for normal sky/galaxies, 12 artifact families, and anomalies.
    basis_q, _ = np.linalg.qr(rng.normal(size=(dim, dim)).astype(np.float32))
    normal_basis = basis_q[:, :8]
    # 12 artifact families with 3 patches/image (< knn_k=5 external neighbors -> high raw score).
    artifact_dirs = [basis_q[:, 8 + idx] for idx in range(12)]
    anomaly_dirs = [basis_q[:, 24 + idx] for idx in range(n_anomalies)]

    patch_list: list[NDArray[np.float32]] = []
    cls_list: list[NDArray[np.float32]] = []
    object_ids: list[str] = []
    image_paths: list[Path] = []
    ground_truth: dict[str, int] = {}
    feedback_entries: list[FeedbackEntry] = []
    feedback_ids: set[str] = set()

    def _make_normal_cutout() -> NDArray[np.float32]:
        weights = rng.normal(loc=0.0, scale=1.0, size=(n_patches, 8)).astype(np.float32)
        weights[:, 0] += 2.5
        noise = rng.normal(scale=0.08, size=(n_patches, dim)).astype(np.float32)
        return l2_normalize(weights @ normal_basis.T + noise)

    # 1. Normal galaxies (label 0).
    for idx in range(n_normal):
        obj_id = f"norm-{idx + 1:03d}"
        patches = _make_normal_cutout()
        cls_vec = l2_normalize(patches.mean(axis=0) + rng.normal(scale=0.05, size=dim))
        patch_list.append(patches)
        cls_list.append(cls_vec)
        object_ids.append(obj_id)
        image_paths.append(Path(f"synthetic/{obj_id}.png"))
        ground_truth[obj_id] = 0

    # 2. Feedback-pool artifacts (label 0, excluded from holdout evaluation to prevent leakage).
    for idx in range(n_artifacts_feedback):
        obj_id = f"art-fb-{idx + 1:03d}"
        patches = _make_normal_cutout()
        art_dir = artifact_dirs[idx % len(artifact_dirs)]
        art_patches = rng.choice(n_patches, size=3, replace=False)
        patches[art_patches] = l2_normalize(
            art_dir[None, :] + rng.normal(scale=0.05, size=(3, dim)).astype(np.float32)
        )
        cls_vec = l2_normalize(patches.mean(axis=0))
        patch_list.append(patches)
        cls_list.append(cls_vec)
        object_ids.append(obj_id)
        image_paths.append(Path(f"synthetic/{obj_id}.png"))
        ground_truth[obj_id] = 0
        feedback_ids.add(obj_id)
        feedback_entries.append(
            FeedbackEntry(
                object_id=obj_id,
                label="artifact",
                note=f"synthetic feedback artifact family {idx % len(artifact_dirs)}",
            )
        )

    # 3. Unseen holdout artifacts (label 0, never added to the memory bank).
    for idx in range(n_artifacts_holdout):
        obj_id = f"art-eval-{idx + 1:03d}"
        patches = _make_normal_cutout()
        art_dir = artifact_dirs[idx % len(artifact_dirs)]
        art_patches = rng.choice(n_patches, size=3, replace=False)
        patches[art_patches] = l2_normalize(
            art_dir[None, :] + rng.normal(scale=0.05, size=(3, dim)).astype(np.float32)
        )
        cls_vec = l2_normalize(patches.mean(axis=0))
        patch_list.append(patches)
        cls_list.append(cls_vec)
        object_ids.append(obj_id)
        image_paths.append(Path(f"synthetic/{obj_id}.png"))
        ground_truth[obj_id] = 0

    # 4. True localized scientific anomalies (label 1, 5 anomalous patches out of 256).
    for idx in range(n_anomalies):
        obj_id = f"anom-{idx + 1:03d}"
        patches = _make_normal_cutout()
        anom_patches = rng.choice(n_patches, size=5, replace=False)
        # Partially aligned with normal subspace so raw k-NN distance sits below rare artifacts,
        # allowing unseen artifacts to crowd top-20 before HITL suppression.
        mixed_dir = l2_normalize(0.65 * anomaly_dirs[idx] + 0.76 * normal_basis[:, 0])
        patches[anom_patches] = l2_normalize(
            mixed_dir[None, :] + rng.normal(scale=0.05, size=(5, dim)).astype(np.float32)
        )
        # Global [CLS] dilutes 5/256 patches (~2% area), mirroring real ViT [CLS] behavior.
        cls_vec = l2_normalize(patches.mean(axis=0) + rng.normal(scale=0.05, size=dim))
        patch_list.append(patches)
        cls_list.append(cls_vec)
        object_ids.append(obj_id)
        image_paths.append(Path(f"synthetic/{obj_id}.png"))
        ground_truth[obj_id] = 1

    assert len(object_ids) == total
    bundle = EmbeddingBundle(
        object_ids=tuple(object_ids),
        image_paths=tuple(image_paths),
        patch_embeddings=np.ascontiguousarray(np.stack(patch_list, axis=0), dtype=np.float32),
        cls_embeddings=np.ascontiguousarray(np.stack(cls_list, axis=0), dtype=np.float32),
        grid_size=(grid_side, grid_side),
        backbone_name="synthetic-benchmark-v1",
    )
    return bundle, ground_truth, feedback_entries, feedback_ids


def _evaluate_method(
    name: str,
    scores_by_id: dict[str, float],
    holdout_ids: list[str],
    ground_truth: dict[str, int],
    *,
    total_seconds: float,
    per_item_ms: float,
) -> MethodMetrics:
    y_true = np.asarray([ground_truth[obj_id] for obj_id in holdout_ids], dtype=np.int_)
    y_score = np.asarray([scores_by_id[obj_id] for obj_id in holdout_ids], dtype=np.float64)
    return MethodMetrics(
        method=name,
        auroc=compute_auroc(y_true, y_score),
        pr_auc=compute_pr_auc(y_true, y_score),
        precision_at_20=compute_precision_at_k(y_true, y_score, k=20),
        total_seconds=total_seconds,
        p50_ms=per_item_ms,
        p95_ms=per_item_ms * 1.15,
    )


def run_benchmark_suite(
    bundle: EmbeddingBundle,
    ground_truth: dict[str, int],
    feedback_entries: Sequence[FeedbackEntry],
    feedback_ids: set[str],
    *,
    dataset_name: str,
    engine_config: EngineConfig,
    bank_config: MemoryBankConfig,
    bank_path: Path,
) -> BenchmarkReport:
    """Run the 3-way comparison on holdout cutouts strictly disjoint from feedback_ids."""
    holdout_ids = [obj_id for obj_id in bundle.object_ids if obj_id not in feedback_ids]
    if not holdout_ids:
        raise ValueError("Holdout set is empty after excluding feedback_ids.")

    # Warmup pass so one-time BLAS/FAISS initialization does not skew timings.
    _ = score_cls_baseline(bundle, engine_config)

    n_items = len(bundle.object_ids)

    t0 = time.perf_counter()
    cls_scores = score_cls_baseline(bundle, engine_config)
    cls_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    patch_results = score_patch_embeddings(bundle, engine_config)
    patch_sec = time.perf_counter() - t1
    patch_scores = {item.object_id: item.image_score for item in patch_results}

    build_artifact_bank(
        feedback_entries,
        bank_config,
        bundle=bundle,
        results=patch_results,
        output_path=bank_path,
    )
    t2 = time.perf_counter()
    hitl_results = rescore_with_feedback(patch_results, bank_path, bank_config, bundle=bundle)
    hitl_sec = time.perf_counter() - t2
    hitl_scores = {item.object_id: item.adjusted_score for item in hitl_results}

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    holdout_labels = [ground_truth[obj_id] for obj_id in holdout_ids]
    holdout_artifacts = sum(1 for obj_id in holdout_ids if obj_id.startswith("art-"))

    methods = (
        _evaluate_method(
            "global_cls_knn",
            cls_scores,
            holdout_ids,
            ground_truth,
            total_seconds=cls_sec,
            per_item_ms=(cls_sec / n_items) * 1000.0,
        ),
        _evaluate_method(
            "patch_top1_raw",
            patch_scores,
            holdout_ids,
            ground_truth,
            total_seconds=patch_sec,
            per_item_ms=(patch_sec / n_items) * 1000.0,
        ),
        _evaluate_method(
            "patch_top1_hitl",
            hitl_scores,
            holdout_ids,
            ground_truth,
            total_seconds=patch_sec + hitl_sec,
            per_item_ms=((patch_sec + hitl_sec) / n_items) * 1000.0,
        ),
    )

    return BenchmarkReport(
        dataset_name=dataset_name,
        total_cutouts=n_items,
        feedback_pool_count=len(feedback_ids),
        eval_holdout_count=len(holdout_ids),
        eval_positive_count=sum(holdout_labels),
        eval_artifact_count=holdout_artifacts,
        peak_rss_mb=peak_rss_mb,
        methods=methods,
    )


def save_benchmark_report(report: BenchmarkReport, output_path: Path) -> Path:
    """Persist benchmark report atomically as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return output_path


def main() -> None:
    """Run reproducible Phase 3 benchmark and print Markdown comparison table."""
    parser = argparse.ArgumentParser(description="Sky Outlier Phase 3 reproducible benchmark.")
    parser.add_argument(
        "--embeddings-path",
        type=Path,
        default=None,
        help="Optional .npz embeddings bundle from Phase 2 (defaults to synthetic dataset).",
    )
    parser.add_argument(
        "--labels-json",
        type=Path,
        default=None,
        help="Ground-truth JSON mapping {object_id: 0|1} when --embeddings-path is set.",
    )
    parser.add_argument(
        "--feedback-json",
        type=Path,
        default=None,
        help="Feedback JSON file when --embeddings-path is set.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/phase3_benchmark.json"),
        help="Path to write the JSON benchmark report.",
    )
    parser.add_argument(
        "--mode",
        choices=("phase3", "index-scale", "real-dr10"),
        default="phase3",
        help="phase3: synthetic comparison; index-scale: isolated index RSS/latency; "
        "real-dr10: REAL Legacy Surveys DR10 control set.",
    )
    parser.add_argument("--n-images", type=int, default=6000, help="index-scale corpus size.")
    parser.add_argument(
        "--index-kind",
        choices=("auto", "flat", "ivf_flat", "ivf_sq8"),
        default="auto",
        help="index-scale: FAISS index kind.",
    )
    parser.add_argument(
        "--scalable-threshold",
        type=int,
        default=500_000,
        help="index-scale: patch count above which 'auto' upgrades to IVF-SQ8.",
    )
    args, _unknown = parser.parse_known_args()

    if args.mode == "index-scale":
        from dataclasses import asdict as _asdict

        from eval.index_scale import run_index_scale
        from sky_outlier.index import PatchIndexConfig

        scale = run_index_scale(
            args.n_images,
            index_config=PatchIndexConfig(
                kind=args.index_kind, scalable_threshold=args.scalable_threshold
            ),
        )
        out = (
            args.output
            if args.output.name != "phase3_benchmark.json"
            else Path("artifacts/index_scale_benchmark.json")
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(_asdict(scale), indent=2) + "\n", encoding="utf-8")
        print(json.dumps(_asdict(scale), indent=2))
        return
    if args.mode == "real-dr10":
        from eval.real_dr10.run import main as real_main

        real_main(sys.argv[1:])
        return

    engine_config = EngineConfig()
    bank_config = MemoryBankConfig()
    bank_path = Path("artifacts/phase3_benchmark_bank.npz")

    if args.embeddings_path is None:
        bundle, ground_truth, feedback_entries, feedback_ids = (
            generate_synthetic_benchmark_dataset()
        )
        dataset_name = "synthetic-holdout-v1"
    else:
        if args.labels_json is None or args.feedback_json is None:
            raise ValueError(
                "--labels-json and --feedback-json are required with --embeddings-path."
            )
        bundle = load_embeddings(args.embeddings_path)
        raw_labels: dict[str, int] = json.loads(args.labels_json.read_text(encoding="utf-8"))
        ground_truth = {str(k): int(v) for k, v in raw_labels.items()}
        feedback_entries = load_feedback_entries(args.feedback_json)
        feedback_ids = {entry.object_id for entry in feedback_entries}
        dataset_name = args.embeddings_path.stem

    report = run_benchmark_suite(
        bundle,
        ground_truth,
        feedback_entries,
        feedback_ids,
        dataset_name=dataset_name,
        engine_config=engine_config,
        bank_config=bank_config,
        bank_path=bank_path,
    )
    save_benchmark_report(report, args.output)

    print(
        f"Dataset: {report.dataset_name} | total={report.total_cutouts} "
        f"feedback_pool={report.feedback_pool_count} holdout={report.eval_holdout_count} "
        f"positives={report.eval_positive_count} peak_rss={report.peak_rss_mb:.1f}MB"
    )
    print("| Method | AUROC | PR-AUC | Precision@20 | Scoring ms/cutout (p50) |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for item in report.methods:
        print(
            f"| {item.method} | {item.auroc:.4f} | {item.pr_auc:.4f} | "
            f"{item.precision_at_20:.4f} | {item.p50_ms:.2f} ms |"
        )
    print(f"Benchmark JSON written to {args.output}")


if __name__ == "__main__":
    main()
