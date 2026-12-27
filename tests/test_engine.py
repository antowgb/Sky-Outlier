"""Offline unit tests for Phase 2 patch embeddings, k-NN scoring, and heatmaps."""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from sky_outlier.engine import (
    EmbeddingBundle,
    EngineConfig,
    aggregate_top_fraction,
    extract_patch_embeddings,
    l2_normalize,
    load_embeddings,
    render_anomaly_grid,
    render_heatmap,
    save_embeddings,
    score_anomalies,
    score_patch_embeddings,
)

HAS_FAISS = importlib.util.find_spec("faiss") is not None


class _DummyExtractor:
    """Deterministic offline extractor returning controlled patch and CLS embeddings."""

    def __init__(self, patch_embeddings: np.ndarray, cls_embeddings: np.ndarray) -> None:
        self._patches = l2_normalize(patch_embeddings)
        self._cls = l2_normalize(cls_embeddings)

    def extract(
        self,
        image_paths: Sequence[Path],
        object_ids: Sequence[str],
        config: EngineConfig,
    ) -> EmbeddingBundle:
        grid_side = config.image_size_px // config.patch_size_px
        return EmbeddingBundle(
            object_ids=tuple(object_ids),
            image_paths=tuple(image_paths),
            patch_embeddings=self._patches,
            cls_embeddings=self._cls,
            grid_size=(grid_side, grid_side),
            backbone_name="dummy-offline",
        )


def _create_dummy_png(path: Path, size: int = 56) -> Path:
    """Write a small RGB PNG image for heatmap and pipeline tests."""
    arr = np.full((size, size, 3), 40, dtype=np.uint8)
    arr[14:28, 14:28, 0] = 220
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


def test_engine_config_and_aggregation_validation() -> None:
    """Reject incompatible patch grids and verify top-1% patch aggregation math."""
    with pytest.raises(ValidationError):
        EngineConfig(image_size_px=200, patch_size_px=14)

    with pytest.raises(ValidationError):
        EngineConfig(knn_k=0)

    # 256 patches with 1% fraction -> ceil(2.56) = 3 top patches averaged.
    scores = np.zeros(256, dtype=np.float32)
    scores[:3] = [0.9, 0.6, 0.3]
    assert aggregate_top_fraction(scores, fraction=0.01) == pytest.approx(0.6, abs=1e-6)


def test_save_and_load_embeddings_roundtrip(tmp_path: Path) -> None:
    """Persist and reload patch + CLS embeddings atomically without shape or metadata loss."""
    rng = np.random.default_rng(42)
    bundle = EmbeddingBundle(
        object_ids=("obj-1", "obj-2"),
        image_paths=(tmp_path / "obj-1.png", tmp_path / "obj-2.png"),
        patch_embeddings=l2_normalize(rng.normal(size=(2, 16, 12)).astype(np.float32)),
        cls_embeddings=l2_normalize(rng.normal(size=(2, 12)).astype(np.float32)),
        grid_size=(4, 4),
        backbone_name="test-backbone",
    )

    npz_path = tmp_path / "embeddings.npz"
    save_embeddings(bundle, npz_path)
    loaded = load_embeddings(npz_path)

    assert loaded.object_ids == bundle.object_ids
    assert loaded.image_paths == bundle.image_paths
    assert loaded.grid_size == (4, 4)
    assert loaded.backbone_name == "test-backbone"
    assert np.allclose(loaded.patch_embeddings, bundle.patch_embeddings, atol=1e-6)
    assert np.allclose(loaded.cls_embeddings, bundle.cls_embeddings, atol=1e-6)


def test_leave_one_image_out_prevents_self_match_collapse(tmp_path: Path) -> None:
    """Ensure multi-patch anomalies inside one image cannot match themselves to score 0."""
    n_images, n_patches, dim = 6, 16, 16
    patches = np.zeros((n_images, n_patches, dim), dtype=np.float32)

    # Normal background patches across all images point along axis 0.
    patches[:, :, 0] = 1.0
    # Image 5 has an 8-patch coherent anomaly along axis 1 (more than knn_k=5!).
    patches[5, :8, 0] = 0.0
    patches[5, :8, 1] = 1.0

    bundle = EmbeddingBundle(
        object_ids=tuple(f"img-{idx}" for idx in range(n_images)),
        image_paths=tuple(tmp_path / f"img-{idx}.png" for idx in range(n_images)),
        patch_embeddings=l2_normalize(patches),
        cls_embeddings=l2_normalize(np.ones((n_images, dim), dtype=np.float32)),
        grid_size=(4, 4),
        backbone_name="synthetic-test",
    )

    config = EngineConfig(
        image_size_px=56,
        patch_size_px=14,
        knn_k=5,
        top_patch_fraction=0.25,
        index_backend="numpy",
    )
    results = score_patch_embeddings(bundle, config)

    assert results[0].object_id == "img-5"
    assert results[0].image_score == pytest.approx(1.0, abs=1e-5)
    # Normal images should have zero distance to each other.
    assert results[-1].image_score == pytest.approx(0.0, abs=1e-5)
    # Inside img-5, the 8 anomalous patches score ~1.0 while the 8 normal patches score ~0.0.
    assert np.mean(results[0].patch_scores[:8]) == pytest.approx(1.0, abs=1e-5)
    assert np.mean(results[0].patch_scores[8:]) == pytest.approx(0.0, abs=1e-5)


def test_score_patch_embeddings_rejects_insufficient_images(tmp_path: Path) -> None:
    """Require at least 2 images so external neighbors exist."""
    bundle = EmbeddingBundle(
        object_ids=("solo",),
        image_paths=(tmp_path / "solo.png",),
        patch_embeddings=l2_normalize(np.ones((1, 16, 8), dtype=np.float32)),
        cls_embeddings=l2_normalize(np.ones((1, 8), dtype=np.float32)),
        grid_size=(4, 4),
        backbone_name="solo-test",
    )
    with pytest.raises(ValueError, match="At least 2 cutouts"):
        score_patch_embeddings(bundle, EngineConfig(image_size_px=56, index_backend="numpy"))


def test_end_to_end_extract_score_and_heatmaps(tmp_path: Path) -> None:
    """Exercise extract_patch_embeddings, score_anomalies, render_heatmap, and grid output."""
    paths = [_create_dummy_png(tmp_path / f"obj-{idx}.png", size=56) for idx in range(4)]
    rng = np.random.default_rng(123)
    patch_emb = rng.normal(scale=0.05, size=(4, 16, 12)).astype(np.float32)
    patch_emb[:, :, 0] += 1.0
    # Inject strong localized anomaly in obj-2 at patch index 5.
    patch_emb[2, 5, :] = 0.0
    patch_emb[2, 5, 3] = 1.0
    cls_emb = np.ones((4, 12), dtype=np.float32)

    config = EngineConfig(
        image_size_px=56,
        patch_size_px=14,
        knn_k=3,
        top_patch_fraction=0.10,
        index_backend="numpy",
    )
    embeddings_path = tmp_path / "bundle.npz"
    extract_patch_embeddings(
        paths,
        config,
        output_path=embeddings_path,
        extractor=_DummyExtractor(patch_emb, cls_emb),
    )

    heatmaps_dir = tmp_path / "heatmaps"
    results = score_anomalies(
        embeddings_path,
        config,
        heatmaps_dir=heatmaps_dir,
        top_heatmaps=2,
    )

    assert results[0].object_id == "obj-2"
    assert results[0].heatmap_path is not None and results[0].heatmap_path.exists()
    assert results[1].heatmap_path is not None and results[1].heatmap_path.exists()
    assert results[2].heatmap_path is None

    standalone_hm = tmp_path / "standalone_hm.png"
    render_heatmap(paths[2], results[0].patch_scores, standalone_hm, grid_size=(4, 4))
    with Image.open(standalone_hm) as hm_img:
        assert hm_img.size == (56, 56)

    grid_path = tmp_path / "grid.png"
    paths_by_id = {f"obj-{idx}": paths[idx] for idx in range(4)}
    render_anomaly_grid(results, paths_by_id, grid_path, max_items=2)
    assert grid_path.exists()


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu is not installed in this environment")
def test_faiss_and_numpy_backends_match(tmp_path: Path) -> None:
    """Verify faiss.IndexFlatIP and exact numpy search produce identical scores."""
    rng = np.random.default_rng(99)
    bundle = EmbeddingBundle(
        object_ids=tuple(f"img-{idx}" for idx in range(5)),
        image_paths=tuple(tmp_path / f"img-{idx}.png" for idx in range(5)),
        patch_embeddings=l2_normalize(rng.normal(size=(5, 16, 24)).astype(np.float32)),
        cls_embeddings=l2_normalize(rng.normal(size=(5, 24)).astype(np.float32)),
        grid_size=(4, 4),
        backbone_name="parity-test",
    )

    res_faiss = score_patch_embeddings(
        bundle, EngineConfig(image_size_px=56, knn_k=4, index_backend="faiss")
    )
    res_numpy = score_patch_embeddings(
        bundle, EngineConfig(image_size_px=56, knn_k=4, index_backend="numpy")
    )
    assert [item.object_id for item in res_faiss] == [item.object_id for item in res_numpy]
    for a, b in zip(res_faiss, res_numpy, strict=True):
        assert a.image_score == pytest.approx(b.image_score, abs=1e-5)


def test_center_crop_zooms_into_the_cutout_center(tmp_path: Path) -> None:
    from sky_outlier.engine import preprocess_image_for_vit

    arr = np.zeros((112, 112, 3), dtype=np.uint8)
    arr[48:64, 48:64] = 255  # bright 16 px square in the center
    path = tmp_path / "c.png"
    Image.fromarray(arr, mode="RGB").save(path)
    full = preprocess_image_for_vit(path, 56)
    zoom = preprocess_image_for_vit(path, 56, center_crop_fraction=0.25)
    assert zoom.shape == full.shape == (3, 56, 56)
    assert zoom.mean() > full.mean() * 3  # the bright square fills the zoomed view
    with pytest.raises(ValidationError):
        EngineConfig(center_crop_fraction=0.0)
