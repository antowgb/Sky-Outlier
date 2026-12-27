"""Offline tests for the persistent incremental patch index and the typed embedding cache."""

from __future__ import annotations

import hashlib
import importlib.util
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from sky_outlier.cache import EmbeddingCache, EmbeddingCacheKey
from sky_outlier.engine import (
    EmbeddingBundle,
    EngineConfig,
    extract_records_with_cache,
    l2_normalize,
    load_embeddings,
    save_embeddings,
    score_patch_embeddings,
)
from sky_outlier.index import (
    PatchIndex,
    PatchIndexConfig,
    score_against_index,
    update_index_and_score,
)
from sky_outlier.ingest import CutoutRecord

HAS_FAISS = importlib.util.find_spec("faiss") is not None


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _bundle(n_images: int, *, seed: int = 0, offset: int = 0, dim: int = 16) -> EmbeddingBundle:
    rng = np.random.default_rng(seed)
    patches = l2_normalize(rng.normal(size=(n_images, 12, dim)).astype(np.float32))
    ids = tuple(f"obj-{offset + i:03d}" for i in range(n_images))
    return EmbeddingBundle(
        object_ids=ids,
        image_paths=tuple(Path(f"{i}.png") for i in ids),
        patch_embeddings=patches,
        cls_embeddings=l2_normalize(patches.mean(axis=1)),
        grid_size=(3, 4),
        backbone_name="test-backbone",
        sha256s=tuple(_sha(i) for i in ids),
    )


def _concat(a: EmbeddingBundle, b: EmbeddingBundle) -> EmbeddingBundle:
    return EmbeddingBundle(
        object_ids=a.object_ids + b.object_ids,
        image_paths=a.image_paths + b.image_paths,
        patch_embeddings=np.concatenate([a.patch_embeddings, b.patch_embeddings]),
        cls_embeddings=np.concatenate([a.cls_embeddings, b.cls_embeddings]),
        grid_size=a.grid_size,
        backbone_name=a.backbone_name,
        sha256s=a.sha256s + b.sha256s,
    )


@pytest.mark.parametrize("backend", ["numpy", "faiss"])
def test_index_matches_in_memory_scoring_and_roundtrips(tmp_path: Path, backend: str) -> None:
    if backend == "faiss" and not HAS_FAISS:
        pytest.skip("faiss not installed")
    bundle = _bundle(10)
    config = EngineConfig(index_backend="numpy", knn_k=3)
    expected = {r.object_id: r.image_score for r in score_patch_embeddings(bundle, config)}

    index = PatchIndex(
        dim=16,
        n_patches=12,
        backbone_name="test-backbone",
        config=PatchIndexConfig(backend=backend),  # type: ignore[arg-type]
    )
    assert index.add_bundle(bundle) == 10
    index.save(tmp_path / "idx")
    reloaded = PatchIndex.load(tmp_path / "idx")
    assert reloaded.n_images == 10
    got = {r.object_id: r.image_score for r in score_against_index(reloaded, bundle, config)}
    for obj_id, score in expected.items():
        assert got[obj_id] == pytest.approx(score, abs=1e-5)


def test_incremental_add_skips_known_sha256_and_does_not_reindex(tmp_path: Path) -> None:
    base = _bundle(8, seed=1)
    config = EngineConfig(index_backend="numpy", knn_k=3)
    cfg = PatchIndexConfig(backend="numpy")
    _, added = update_index_and_score(tmp_path / "ref", base, config, index_config=cfg)
    assert added == 8

    fresh = _bundle(4, seed=2, offset=100)
    _, added_again = update_index_and_score(
        tmp_path / "ref", _concat(base, fresh), config, index_config=cfg
    )
    assert added_again == 4  # only the 4 new sha256 were indexed
    assert PatchIndex.load(tmp_path / "ref").n_images == 12

    _, added_none = update_index_and_score(tmp_path / "ref", fresh, config, index_config=cfg)
    assert added_none == 0


def test_index_rejects_mismatched_backbone_and_shape() -> None:
    index = PatchIndex(
        dim=16, n_patches=12, backbone_name="other", config=PatchIndexConfig(backend="numpy")
    )
    with pytest.raises(ValueError, match="Backbone mismatch"):
        index.add_bundle(_bundle(3))
    wrong = PatchIndex(
        dim=8, n_patches=12, backbone_name="test-backbone", config=PatchIndexConfig(backend="numpy")
    )
    with pytest.raises(ValueError, match="does not match"):
        wrong.add_bundle(_bundle(3))


@pytest.mark.skipif(not HAS_FAISS, reason="faiss not installed")
@pytest.mark.parametrize("kind", ["ivf_sq8", "ivf_flat"])
def test_scalable_index_upgrade_keeps_ranking_close(tmp_path: Path, kind: str) -> None:
    bundle = _bundle(60, seed=3)  # 720 patches
    config = EngineConfig(index_backend="numpy", knn_k=3)
    exact = {r.object_id: r.image_score for r in score_patch_embeddings(bundle, config)}

    index = PatchIndex(
        dim=16,
        n_patches=12,
        backbone_name="test-backbone",
        config=PatchIndexConfig(
            kind=kind,  # type: ignore[arg-type]
            backend="faiss",
            scalable_threshold=100,
            nlist=8,
            nprobe=8,
        ),
    )
    index.add_bundle(bundle)
    assert index.kind == kind
    index.save(tmp_path / "scalable")
    reloaded = PatchIndex.load(tmp_path / "scalable")
    assert reloaded.kind == kind
    approx = {r.object_id: r.image_score for r in score_against_index(reloaded, bundle, config)}
    ids = sorted(exact)
    corr = np.corrcoef([exact[i] for i in ids], [approx[i] for i in ids])[0, 1]
    assert corr > 0.9


@pytest.mark.skipif(not HAS_FAISS, reason="faiss not installed")
def test_auto_kind_stays_flat_below_threshold() -> None:
    index = PatchIndex(
        dim=16,
        n_patches=12,
        backbone_name="test-backbone",
        config=PatchIndexConfig(kind="auto", backend="faiss", scalable_threshold=10_000),
    )
    index.add_bundle(_bundle(20))
    assert index.kind == "flat"


def test_embedding_cache_roundtrip_and_invalidation(tmp_path: Path) -> None:
    key = EmbeddingCacheKey(backbone_name="bb", image_size_px=224, patch_size_px=14)
    cache = EmbeddingCache(tmp_path, key)
    sha = _sha("a")
    patches = l2_normalize(np.random.default_rng(0).normal(size=(256, 8)).astype(np.float32))
    cls_vec = l2_normalize(patches.mean(axis=0))
    assert cache.get(sha) is None
    cache.put(sha, patches, cls_vec)
    got = cache.get(sha)
    assert got is not None
    np.testing.assert_allclose(got[0], patches)

    other = EmbeddingCache(
        tmp_path,
        EmbeddingCacheKey(
            backbone_name="bb", image_size_px=224, patch_size_px=14, preprocess_version="v2"
        ),
    )
    assert other.get(sha) is None  # stale preprocess_version -> miss
    cache._path(sha).write_bytes(b"corrupt")
    assert cache.get(sha) is None
    with pytest.raises(ValueError, match="sha256"):
        cache.get("not-a-digest")


class _CountingExtractor:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def extract(
        self, image_paths: Sequence[Path], object_ids: Sequence[str], config: EngineConfig
    ) -> EmbeddingBundle:
        self.calls.append(list(object_ids))
        n = len(object_ids)
        rng = np.random.default_rng(len(self.calls))
        patches = l2_normalize(rng.normal(size=(n, 256, 8)).astype(np.float32))
        return EmbeddingBundle(
            object_ids=tuple(object_ids),
            image_paths=tuple(image_paths),
            patch_embeddings=patches,
            cls_embeddings=l2_normalize(patches.mean(axis=1)),
            grid_size=(16, 16),
            backbone_name=config.backbone_name,
        )


def _record(name: str, masked: float) -> CutoutRecord:
    return CutoutRecord(
        object_id=name,
        ra_deg=10.0,
        dec_deg=1.0,
        survey="ls-dr10",
        pixscale_arcsec=0.262,
        size_px=224,
        raw_path=Path(f"raw/{name}.fits"),
        cache_path=Path(f"processed/{name}.png"),
        raw_sha256=_sha("raw" + name),
        sha256=_sha(name),
        masked_fraction=masked,
    )


def test_masked_prefilter_and_sha256_cache_skip_inference(tmp_path: Path) -> None:
    config = EngineConfig()
    cache = EmbeddingCache(
        tmp_path / "emb",
        EmbeddingCacheKey(
            backbone_name=config.backbone_name,
            image_size_px=config.image_size_px,
            patch_size_px=config.patch_size_px,
        ),
    )
    extractor = _CountingExtractor()
    records = [_record("a", 0.0), _record("b", 0.02), _record("bad", 0.6)]

    first = extract_records_with_cache(records, config, cache=cache, extractor=extractor)
    assert [r.object_id for r in first.rejected] == ["bad"]
    assert extractor.calls == [["a", "b"]]  # masked cutout never reaches the backbone
    assert first.cache_misses == 2 and first.cache_hits == 0
    assert first.bundle is not None and first.bundle.sha256s == (_sha("a"), _sha("b"))

    second = extract_records_with_cache(
        [*records, _record("c", 0.0)], config, cache=cache, extractor=extractor
    )
    assert extractor.calls == [["a", "b"], ["c"]]  # only the unseen sha256 was embedded
    assert second.cache_hits == 2 and second.cache_misses == 1
    assert second.bundle is not None
    np.testing.assert_allclose(
        second.bundle.patch_embeddings[:2], first.bundle.patch_embeddings, atol=1e-6
    )

    everything_masked = extract_records_with_cache(
        [_record("x", 0.9)], config, cache=cache, extractor=extractor
    )
    assert everything_masked.bundle is None and len(everything_masked.rejected) == 1


def test_bundle_sha256s_survive_npz_roundtrip_and_legacy_archives(tmp_path: Path) -> None:
    bundle = _bundle(3)
    path = save_embeddings(bundle, tmp_path / "e.npz")
    assert load_embeddings(path).sha256s == bundle.sha256s
    with np.load(path) as archive:
        legacy_payload = {k: archive[k] for k in archive.files if k != "sha256s"}
    legacy_path = tmp_path / "legacy.npz"
    np.savez(legacy_path, **legacy_payload)
    assert load_embeddings(legacy_path).sha256s == ()


@pytest.mark.parametrize("size", [0, 100])
def test_embedding_cache_treats_truncated_entry_as_miss(tmp_path: Path, size: int) -> None:
    key = EmbeddingCacheKey(backbone_name="bb", image_size_px=224, patch_size_px=14)
    cache = EmbeddingCache(tmp_path, key)
    digest = "a" * 64
    path = cache.put(digest, np.ones((4, 3), np.float32), np.ones(3, np.float32))
    path.write_bytes(path.read_bytes()[:size])
    assert cache.get(digest) is None
    assert cache.misses == 1
