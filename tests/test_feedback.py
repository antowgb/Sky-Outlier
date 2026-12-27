"""Offline unit tests for Phase 3 HITL memory bank and Phase 3 benchmark metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from eval.benchmark import (
    compute_auroc,
    compute_pr_auc,
    compute_precision_at_k,
    generate_synthetic_benchmark_dataset,
    run_benchmark_suite,
)
from pydantic import ValidationError

from sky_outlier.engine import (
    EmbeddingBundle,
    EngineConfig,
    PatchAnomalyResult,
    l2_normalize,
)
from sky_outlier.feedback import (
    FeedbackEntry,
    MemoryBankConfig,
    build_artifact_bank,
    export_feedback_template,
    load_artifact_bank,
    load_feedback_entries,
    rescore_with_feedback,
)


def test_feedback_schema_and_json_roundtrip(tmp_path: Path) -> None:
    """Validate strict Pydantic schemas and template export/import round-trip."""
    with pytest.raises(ValidationError):
        FeedbackEntry(object_id="obj-1", label="unknown")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        MemoryBankConfig(similarity_threshold=1.5)

    results = [
        PatchAnomalyResult(object_id="obj-1", image_score=0.9, patch_scores=(0.9, 0.1)),
        PatchAnomalyResult(object_id="obj-2", image_score=0.4, patch_scores=(0.4, 0.1)),
    ]
    template_path = tmp_path / "feedback.json"
    export_feedback_template(results, template_path, top_k=2)
    loaded = load_feedback_entries(template_path)
    assert [item.object_id for item in loaded] == ["obj-1", "obj-2"]
    assert all(item.label == "normal" for item in loaded)


def test_patch_level_penalty_suppresses_pure_artifact_but_preserves_coexisting_anomaly(
    tmp_path: Path,
) -> None:
    """Ensure patch-level HITL suppresses pure artifacts while keeping real coexisting anomalies."""
    dim = 16
    n_patches = 16
    rng = np.random.default_rng(7)
    basis, _ = np.linalg.qr(rng.normal(size=(dim, dim)).astype(np.float32))
    art_vec = basis[:, 4]
    anom_vec = basis[:, 8]
    normal_vec = basis[:, 0]

    # Cutout 0: labeled artifact (3 artifact patches).
    # Cutout 1: unseen pure artifact (3 patches matching art_vec).
    # Cutout 2: unseen artifact (2 patches) + true localized anomaly (2 patches matching anom_vec).
    patches = np.repeat(normal_vec[None, :], 3 * n_patches, axis=0).reshape(3, n_patches, dim)
    patches[0, :3, :] = art_vec
    patches[1, :3, :] = art_vec
    patches[2, :2, :] = art_vec
    patches[2, 2:4, :] = anom_vec
    patches = l2_normalize(patches)

    bundle = EmbeddingBundle(
        object_ids=("fb-art", "eval-art", "eval-mixed"),
        image_paths=tuple(tmp_path / f"{name}.png" for name in ("fb", "ea", "em")),
        patch_embeddings=patches,
        cls_embeddings=l2_normalize(patches.mean(axis=1)),
        grid_size=(4, 4),
        backbone_name="unit-test",
    )

    raw_scores_art = (0.9, 0.9, 0.9) + (0.05,) * 13
    raw_scores_mixed = (0.9, 0.9, 0.95, 0.95) + (0.05,) * 12
    results = [
        PatchAnomalyResult(object_id="fb-art", image_score=0.9, patch_scores=raw_scores_art),
        PatchAnomalyResult(object_id="eval-art", image_score=0.9, patch_scores=raw_scores_art),
        PatchAnomalyResult(object_id="eval-mixed", image_score=0.95, patch_scores=raw_scores_mixed),
    ]

    bank_config = MemoryBankConfig(
        artifact_penalty_weight=0.75,
        similarity_threshold=0.85,
        prototypes_per_artifact=3,
        top_patch_fraction=0.10,  # ceil(16 * 0.10) = 2 top patches
    )
    bank_path = tmp_path / "bank.npz"
    build_artifact_bank(
        [FeedbackEntry(object_id="fb-art", label="artifact")],
        bank_config,
        bundle=bundle,
        results=results,
        output_path=bank_path,
    )
    loaded_bank = load_artifact_bank(bank_path)
    assert loaded_bank.artifact_prototypes.shape == (3, dim)

    rescored = rescore_with_feedback(results, bank_path, bank_config, bundle=bundle)
    by_id = {item.object_id: item for item in rescored}

    # Pure artifact drops sharply; mixed cutout retains its 2 anomalous patches at score 0.95.
    assert by_id["eval-art"].suppressed_by_artifact is True
    assert by_id["eval-art"].adjusted_score == pytest.approx(0.9 * 0.25, abs=1e-5)
    assert by_id["eval-mixed"].adjusted_score == pytest.approx(0.95, abs=1e-5)
    assert rescored[0].object_id == "eval-mixed"


def test_empty_artifact_bank_leaves_scores_unchanged(tmp_path: Path) -> None:
    """Handle feedback batches containing zero artifact labels gracefully."""
    bundle = EmbeddingBundle(
        object_ids=("obj-1", "obj-2"),
        image_paths=(tmp_path / "1.png", tmp_path / "2.png"),
        patch_embeddings=l2_normalize(np.ones((2, 4, 8), dtype=np.float32)),
        cls_embeddings=l2_normalize(np.ones((2, 8), dtype=np.float32)),
        grid_size=(2, 2),
        backbone_name="unit-test",
    )
    results = [
        PatchAnomalyResult(object_id="obj-1", image_score=0.5, patch_scores=(0.5, 0.2, 0.1, 0.1)),
        PatchAnomalyResult(object_id="obj-2", image_score=0.3, patch_scores=(0.3, 0.1, 0.1, 0.1)),
    ]
    cfg = MemoryBankConfig(top_patch_fraction=0.25)
    bank_path = tmp_path / "empty_bank.npz"
    build_artifact_bank(
        [FeedbackEntry(object_id="obj-1", label="interesting")],
        cfg,
        bundle=bundle,
        results=results,
        output_path=bank_path,
    )
    rescored = rescore_with_feedback(results, bank_path, cfg, bundle=bundle)
    assert [item.adjusted_score for item in rescored] == pytest.approx([0.5, 0.3], abs=1e-6)
    assert all(not item.suppressed_by_artifact for item in rescored)


def test_ranking_metrics_exact_values() -> None:
    """Verify AUROC, PR-AUC, and Precision@K on perfect and inverted rankings."""
    y_true = np.array([1, 1, 0, 0, 0])
    perfect_scores = np.array([0.9, 0.8, 0.3, 0.2, 0.1])
    inverted_scores = np.array([0.1, 0.2, 0.7, 0.8, 0.9])

    assert compute_auroc(y_true, perfect_scores) == pytest.approx(1.0)
    assert compute_pr_auc(y_true, perfect_scores) == pytest.approx(1.0)
    assert compute_precision_at_k(y_true, perfect_scores, k=2) == pytest.approx(1.0)

    assert compute_auroc(y_true, inverted_scores) == pytest.approx(0.0)
    assert compute_precision_at_k(y_true, inverted_scores, k=2) == pytest.approx(0.0)


def test_phase3_benchmark_is_leakage_free_and_shows_hitl_gain(tmp_path: Path) -> None:
    """Ensure disjoint feedback/holdout evaluation proves Patch+HITL > Patch > [CLS]."""
    bundle, ground_truth, feedback_entries, feedback_ids = generate_synthetic_benchmark_dataset()
    holdout_ids = {obj_id for obj_id in bundle.object_ids if obj_id not in feedback_ids}
    assert feedback_ids.isdisjoint(holdout_ids)

    report = run_benchmark_suite(
        bundle,
        ground_truth,
        feedback_entries,
        feedback_ids,
        dataset_name="unit-test-holdout",
        engine_config=EngineConfig(index_backend="auto"),
        bank_config=MemoryBankConfig(),
        bank_path=tmp_path / "bench_bank.npz",
    )
    by_method = {m.method: m for m in report.methods}

    assert by_method["patch_top1_raw"].pr_auc > by_method["global_cls_knn"].pr_auc
    assert by_method["patch_top1_hitl"].pr_auc > by_method["patch_top1_raw"].pr_auc
    assert (
        by_method["patch_top1_hitl"].precision_at_20 > by_method["patch_top1_raw"].precision_at_20
    )


def test_per_artifact_type_thresholds_replace_single_global_threshold(tmp_path: Path) -> None:
    """A strict spike threshold must not suppress what a lenient edge threshold does."""
    dim = 8
    e0, e1, e2 = np.eye(dim, dtype=np.float32)[:3]

    def _near(base: np.ndarray, cos_sim: float) -> np.ndarray:
        return np.asarray(cos_sim * base + np.sqrt(1.0 - cos_sim**2) * e2, dtype=np.float32)

    # 3 cutouts x 4 patches. fb-spike/fb-edge hold the labeled prototypes (patch 0).
    patches = np.tile(e2[None, None, :], (4, 4, 1)).astype(np.float32)
    patches[0, 0] = e0  # spike prototype
    patches[1, 0] = e1  # edge prototype
    patches[2, 0] = _near(e0, 0.90)  # looks like a spike at cos=0.90
    patches[3, 0] = _near(e1, 0.75)  # looks like an edge at cos=0.75
    patches = l2_normalize(patches)
    bundle = EmbeddingBundle(
        object_ids=("fb-spike", "fb-edge", "eval-spike-like", "eval-edge-like"),
        image_paths=tuple(tmp_path / f"{i}.png" for i in range(4)),
        patch_embeddings=patches,
        cls_embeddings=l2_normalize(patches.mean(axis=1)),
        grid_size=(2, 2),
        backbone_name="unit-test",
    )
    scores = (0.9, 0.1, 0.1, 0.1)
    results = [
        PatchAnomalyResult(object_id=obj, image_score=0.9, patch_scores=scores)
        for obj in bundle.object_ids
    ]
    entries = [
        FeedbackEntry(
            object_id="fb-spike",
            label="artifact",
            patch_indices=(0,),
            artifact_type="diffraction_spike",
        ),
        FeedbackEntry(
            object_id="fb-edge", label="artifact", patch_indices=(0,), artifact_type="masked_edge"
        ),
    ]
    base = MemoryBankConfig(top_patch_fraction=0.25, similarity_threshold=0.85)
    typed = MemoryBankConfig(
        top_patch_fraction=0.25,
        similarity_threshold=0.85,
        artifact_type_thresholds={"diffraction_spike": 0.95, "masked_edge": 0.70},
    )
    bank_path = tmp_path / "typed_bank.npz"
    build_artifact_bank(entries, base, bundle=bundle, results=results, output_path=bank_path)
    assert load_artifact_bank(bank_path).prototype_types == ("diffraction_spike", "masked_edge")

    single = {
        r.object_id: r for r in rescore_with_feedback(results, bank_path, base, bundle=bundle)
    }
    assert single["eval-spike-like"].artifact_match is True  # 0.90 >= 0.85
    assert single["eval-edge-like"].artifact_match is False  # 0.75 < 0.85

    per_type = {
        r.object_id: r for r in rescore_with_feedback(results, bank_path, typed, bundle=bundle)
    }
    assert per_type["eval-spike-like"].artifact_match is False  # 0.90 < 0.95
    assert per_type["eval-edge-like"].artifact_match is True  # 0.75 >= 0.70
    assert per_type["eval-edge-like"].matched_artifact_type == "masked_edge"
    assert per_type["eval-edge-like"].suppressed_by_artifact is True

    with pytest.raises(ValueError, match="must be in"):
        MemoryBankConfig(artifact_type_thresholds={"cosmic_ray": 1.5})


def test_legacy_bank_without_prototype_types_loads(tmp_path: Path) -> None:
    from sky_outlier.feedback import ArtifactMemoryBank, save_artifact_bank

    path = tmp_path / "legacy.npz"
    protos = l2_normalize(np.eye(4, dtype=np.float32)[:2])
    save_artifact_bank(ArtifactMemoryBank(protos, ("a", "a"), ("a",), (), (), "unit-test"), path)
    with np.load(path) as archive:
        payload = {k: archive[k] for k in archive.files if k != "prototype_types"}
    np.savez(path, **payload)
    loaded = load_artifact_bank(path)
    assert loaded.prototype_types == ()


def test_calibrated_type_thresholds_sit_just_above_known_normal_similarity() -> None:
    from sky_outlier.feedback import ArtifactMemoryBank, calibrate_type_thresholds

    dim = 6
    eye = np.eye(dim, dtype=np.float32)
    protos = eye[:2]
    bank = ArtifactMemoryBank(
        artifact_prototypes=protos,
        source_object_ids=("s", "e"),
        artifact_ids=("s", "e"),
        interesting_ids=(),
        normal_ids=(),
        backbone_name="unit-test",
        prototype_types=("diffraction_spike", "masked_edge"),
    )
    # Normals: one patch with cos=0.6 to the spike prototype, nothing close to the edge one.
    normal = l2_normalize(np.stack([0.6 * eye[0] + 0.8 * eye[3], eye[4], eye[5]]))
    thresholds = calibrate_type_thresholds(bank, normal, margin=0.02, floor=0.5, ceiling=0.98)
    assert thresholds["diffraction_spike"] == pytest.approx(0.62, abs=1e-5)
    assert thresholds["masked_edge"] == pytest.approx(0.5, abs=1e-5)  # clipped to the floor

    legacy = ArtifactMemoryBank(protos, ("s", "e"), (), (), (), "unit-test")
    assert calibrate_type_thresholds(legacy, normal) == {}
    with pytest.raises(ValueError, match="floor"):
        calibrate_type_thresholds(bank, normal, floor=0.9, ceiling=0.8)


def test_dilate_patch_mask_grows_contiguously_and_validates_grid() -> None:
    from sky_outlier.feedback import dilate_patch_mask

    mask = np.zeros(16, dtype=np.bool_)
    mask[5] = True  # (row 1, col 1) of a 4x4 grid
    grown = dilate_patch_mask(mask, (4, 4), 1).reshape(4, 4)
    assert grown[:3, :3].all() and grown.sum() == 9
    assert dilate_patch_mask(mask, (4, 4), 0).sum() == 1
    corner = np.zeros(16, dtype=np.bool_)
    corner[0] = True
    assert dilate_patch_mask(corner, (4, 4), 1).sum() == 4  # clipped at the border
    with pytest.raises(ValueError, match="grid_size"):
        dilate_patch_mask(mask, (3, 4), 1)
