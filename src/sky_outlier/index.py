"""Persistent, incremental patch index (reference corpus) decoupled from the current batch.

The reference index stores L2-normalized patch embeddings keyed by cutout ``sha256`` (or
``object_id`` when no digest is available). New cutouts are appended without recomputing or
re-indexing the existing corpus, and the index is saved/loaded from disk.

Index kinds (FAISS backend):
- ``flat``: exact ``IndexFlatIP`` (default for small corpora and unit tests).
- ``ivf_flat``: ``IndexIVFFlat`` (approximate, full precision).
- ``ivf_sq8``: ``IndexIVFScalarQuantizer`` with 8-bit codes (~4x smaller, approximate).
- ``auto``: ``flat`` until ``scalable_threshold`` patches are stored, then upgraded in place to
  ``ivf_sq8``. Without FAISS the exact numpy backend is used and never upgraded.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from sky_outlier.engine import (
    EmbeddingBundle,
    EngineConfig,
    IndexBackend,
    PatchAnomalyResult,
    _resolve_backend,
    _search_top_ip_numpy,
    aggregate_top_fraction,
    l2_normalize,
)

logger = logging.getLogger(__name__)

IndexKind = Literal["auto", "flat", "ivf_flat", "ivf_sq8"]
_META_NAME = "meta.json"
_FAISS_NAME = "index.faiss"
_NUMPY_NAME = "vectors.npy"
_INDEX_SCHEMA = "1.0.0"
_ADD_CHUNK_ROWS = 65_536


class PatchIndexConfig(BaseModel):
    """Scalability settings for the persistent reference patch index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: IndexKind = "auto"
    backend: IndexBackend = "auto"
    scalable_threshold: int = Field(default=500_000, ge=1)
    nlist: int | None = Field(default=None, ge=1)
    nprobe: int = Field(default=16, ge=1)
    train_sample: int = Field(default=100_000, ge=1)


def _default_nlist(n_vectors: int) -> int:
    """FAISS rule of thumb: nlist ~ 4*sqrt(N), clipped to a CPU-friendly range."""
    return int(min(4096, max(16, 4 * math.isqrt(max(n_vectors, 1)))))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class PatchIndex:
    """On-disk patch reference index with sha256-keyed incremental additions."""

    def __init__(
        self,
        *,
        dim: int,
        n_patches: int,
        backbone_name: str,
        config: PatchIndexConfig | None = None,
    ) -> None:
        self.config = PatchIndexConfig() if config is None else config
        self.dim = dim
        self.n_patches = n_patches
        self.backbone_name = backbone_name
        self.keys: list[str] = []
        self.object_ids: list[str] = []
        self._key_set: set[str] = set()
        self.backend: Literal["faiss", "numpy"] = _resolve_backend(self.config.backend)
        self.kind: Literal["flat", "ivf_flat", "ivf_sq8"] = "flat"
        self._faiss_index: Any | None = None
        self._vectors: NDArray[np.float32] = np.zeros((0, dim), dtype=np.float32)
        if self.backend == "faiss":
            faiss = importlib.import_module("faiss")
            self._faiss_index = faiss.IndexFlatIP(dim)

    # ------------------------------------------------------------------ properties
    @property
    def n_images(self) -> int:
        """Number of indexed cutouts."""
        return len(self.keys)

    @property
    def n_vectors(self) -> int:
        """Number of indexed patch vectors."""
        if self.backend == "faiss":
            assert self._faiss_index is not None
            return int(self._faiss_index.ntotal)
        return int(self._vectors.shape[0])

    def contains(self, key: str) -> bool:
        """Return True when a cutout key (sha256 or object_id) is already indexed."""
        return key in self._key_set

    # ------------------------------------------------------------------ mutation
    def add_bundle(self, bundle: EmbeddingBundle) -> int:
        """Append only the cutouts whose key is not indexed yet; return how many were added."""
        _, n_patches, dim = bundle.patch_embeddings.shape
        if dim != self.dim or n_patches != self.n_patches:
            raise ValueError(
                f"Bundle shape (patches={n_patches}, dim={dim}) does not match index "
                f"(patches={self.n_patches}, dim={self.dim})."
            )
        if bundle.backbone_name != self.backbone_name:
            raise ValueError(
                f"Backbone mismatch: index='{self.backbone_name}' bundle='{bundle.backbone_name}'."
            )
        bundle_keys = bundle_keys_of(bundle)
        new_rows: list[int] = []
        seen: set[str] = set()
        for row, key in enumerate(bundle_keys):
            if key in self._key_set or key in seen:
                continue
            seen.add(key)
            new_rows.append(row)
        if not new_rows:
            return 0

        # Pre-decide the target kind so one upgrade (not one per chunk) happens.
        incoming = len(new_rows) * self.n_patches
        for start in range(0, len(new_rows), max(1, _ADD_CHUNK_ROWS // self.n_patches)):
            rows = new_rows[start : start + max(1, _ADD_CHUNK_ROWS // self.n_patches)]
            chunk = np.ascontiguousarray(
                l2_normalize(bundle.patch_embeddings[rows]).reshape(-1, self.dim),
                dtype=np.float32,
            )
            self._add_vectors(chunk)
            for row in rows:
                self.keys.append(bundle_keys[row])
                self.object_ids.append(bundle.object_ids[row])
                self._key_set.add(bundle_keys[row])
        self._maybe_upgrade(incoming)
        return len(new_rows)

    def _add_vectors(self, vectors: NDArray[np.float32]) -> None:
        if self.backend == "faiss":
            assert self._faiss_index is not None
            self._faiss_index.add(vectors)
        else:
            self._vectors = np.concatenate((self._vectors, vectors), axis=0)

    def _target_kind(self) -> Literal["flat", "ivf_flat", "ivf_sq8"]:
        if self.backend != "faiss" or self.config.kind == "flat":
            return "flat"
        if self.config.kind in ("ivf_flat", "ivf_sq8"):
            return self.config.kind
        return "ivf_sq8" if self.n_vectors >= self.config.scalable_threshold else "flat"

    def _maybe_upgrade(self, _incoming: int) -> None:
        """Convert a flat FAISS index to the scalable kind once the threshold is reached."""
        target = self._target_kind()
        if target == "flat" or self.kind != "flat":
            return
        if self.n_vectors < 39:
            return  # FAISS needs >= 39 points per centroid; wait for more data.
        faiss = importlib.import_module("faiss")
        assert self._faiss_index is not None
        total = self.n_vectors
        nlist = self.config.nlist or _default_nlist(total)
        nlist = max(1, min(nlist, total // 39))
        quantizer = faiss.IndexFlatIP(self.dim)
        if target == "ivf_sq8":
            new_index = faiss.IndexIVFScalarQuantizer(
                quantizer,
                self.dim,
                nlist,
                faiss.ScalarQuantizer.QT_8bit,
                faiss.METRIC_INNER_PRODUCT,
            )
        else:
            new_index = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_INNER_PRODUCT)

        rng = np.random.default_rng(2026)
        sample_n = min(total, self.config.train_sample)
        sample_ids = np.sort(rng.choice(total, size=sample_n, replace=False))
        sample = np.stack([self._faiss_index.reconstruct(int(i)) for i in sample_ids]).astype(
            np.float32
        )
        new_index.train(sample)
        for start in range(0, total, _ADD_CHUNK_ROWS):
            count = min(_ADD_CHUNK_ROWS, total - start)
            new_index.add(self._faiss_index.reconstruct_n(start, count))
        new_index.nprobe = self.config.nprobe
        self._faiss_index = new_index
        self.kind = target
        logger.info("Upgraded patch index to %s (%d vectors, nlist=%d)", target, total, nlist)

    # ------------------------------------------------------------------ search
    def search(
        self, queries: NDArray[np.float32], k_fetch: int
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        """Return inner-product top-``k_fetch`` neighbors (ids are -1 when unavailable)."""
        k_eff = min(k_fetch, self.n_vectors)
        if self.n_vectors == 0:
            raise ValueError("Cannot search an empty index.")
        if self.backend == "faiss":
            assert self._faiss_index is not None
            if self.kind != "flat":
                self._faiss_index.nprobe = self.config.nprobe
            sims, idxs = self._faiss_index.search(queries, k_eff)
            return np.asarray(sims, dtype=np.float32), np.asarray(idxs, dtype=np.int64)
        return _search_top_ip_numpy(self._vectors, queries, k_eff)

    # ------------------------------------------------------------------ persistence
    def save(self, directory: Path) -> Path:
        """Persist the index atomically (vectors file first, then metadata)."""
        directory.mkdir(parents=True, exist_ok=True)
        if self.backend == "faiss":
            faiss = importlib.import_module("faiss")
            assert self._faiss_index is not None
            tmp = directory / f".{_FAISS_NAME}.tmp.{os.getpid()}"
            try:
                faiss.write_index(self._faiss_index, str(tmp))
                os.replace(tmp, directory / _FAISS_NAME)
            finally:
                if tmp.exists():
                    tmp.unlink()
        else:
            tmp = directory / f".{_NUMPY_NAME}.tmp.{os.getpid()}"
            try:
                with tmp.open("wb") as handle:
                    np.save(handle, self._vectors)
                os.replace(tmp, directory / _NUMPY_NAME)
            finally:
                if tmp.exists():
                    tmp.unlink()
        meta = {
            "schema_version": _INDEX_SCHEMA,
            "backend": self.backend,
            "kind": self.kind,
            "dim": self.dim,
            "n_patches": self.n_patches,
            "backbone_name": self.backbone_name,
            "n_vectors": self.n_vectors,
            "keys": self.keys,
            "object_ids": self.object_ids,
            "config": self.config.model_dump(mode="json"),
        }
        _atomic_write_text(directory / _META_NAME, json.dumps(meta) + "\n")
        return directory

    @classmethod
    def load(cls, directory: Path, *, config: PatchIndexConfig | None = None) -> PatchIndex:
        """Load a persisted index; the stored config is used unless ``config`` overrides it."""
        meta = json.loads((directory / _META_NAME).read_text(encoding="utf-8"))
        if meta.get("schema_version") != _INDEX_SCHEMA:
            raise ValueError(f"Unsupported patch index schema: {meta.get('schema_version')!r}.")
        stored_cfg = PatchIndexConfig.model_validate(meta["config"])
        effective = stored_cfg if config is None else config
        if meta["backend"] == "faiss":
            # Honor the stored backend, since the vectors are in FAISS format.
            effective = effective.model_copy(update={"backend": "faiss"})
        else:
            effective = effective.model_copy(update={"backend": "numpy"})
        index = cls(
            dim=int(meta["dim"]),
            n_patches=int(meta["n_patches"]),
            backbone_name=str(meta["backbone_name"]),
            config=effective,
        )
        if index.backend == "faiss":
            faiss = importlib.import_module("faiss")
            index._faiss_index = faiss.read_index(str(directory / _FAISS_NAME))
            if meta["kind"] != "flat":
                index._faiss_index.nprobe = effective.nprobe
        else:
            index._vectors = np.ascontiguousarray(
                np.load(directory / _NUMPY_NAME, allow_pickle=False), dtype=np.float32
            )
        index.kind = meta["kind"]
        index.keys = [str(k) for k in meta["keys"]]
        index.object_ids = [str(k) for k in meta["object_ids"]]
        index._key_set = set(index.keys)
        if index.n_vectors != len(index.keys) * index.n_patches:
            raise ValueError("Patch index is inconsistent: vector count != images * patches.")
        return index


def bundle_keys_of(bundle: EmbeddingBundle) -> tuple[str, ...]:
    """Return per-cutout index keys: sha256 digests when present, else object ids."""
    if bundle.sha256s:
        return bundle.sha256s
    return bundle.object_ids


def open_or_create_index(
    directory: Path,
    bundle: EmbeddingBundle,
    config: PatchIndexConfig | None = None,
) -> PatchIndex:
    """Load the reference index at ``directory`` or create an empty one shaped like ``bundle``."""
    if (directory / _META_NAME).exists():
        return PatchIndex.load(directory, config=config)
    _, n_patches, dim = bundle.patch_embeddings.shape
    return PatchIndex(
        dim=dim, n_patches=n_patches, backbone_name=bundle.backbone_name, config=config
    )


def score_against_index(
    index: PatchIndex,
    bundle: EmbeddingBundle,
    config: EngineConfig,
    *,
    query_chunk_images: int = 32,
) -> list[PatchAnomalyResult]:
    """Score a batch against the persistent reference index with leave-one-image-out.

    Neighbors belonging to the query cutout itself (same key) are excluded, so scoring a batch
    that was just added to the index is equivalent to the in-memory leave-one-image-out scoring.
    """
    n_images, n_patches, dim = bundle.patch_embeddings.shape
    if n_patches != index.n_patches or dim != index.dim:
        raise ValueError("Bundle shape does not match the reference index.")
    reference_images = index.n_images
    max_external = index.n_vectors - n_patches
    if config.knn_k > max_external:
        raise ValueError(
            f"knn_k={config.knn_k} exceeds available reference patches ({max_external})."
        )

    keys = bundle_keys_of(bundle)
    ref_keys = np.asarray(index.keys, dtype=object)
    k_fetch = min(index.n_vectors, config.knn_k + n_patches)
    results: list[PatchAnomalyResult] = []

    for start in range(0, n_images, query_chunk_images):
        stop = min(n_images, start + query_chunk_images)
        queries = np.ascontiguousarray(
            l2_normalize(bundle.patch_embeddings[start:stop]).reshape(-1, dim), dtype=np.float32
        )
        sims, idxs = index.search(queries, k_fetch)
        valid_idx = idxs >= 0
        ref_image_row = np.where(valid_idx, idxs // n_patches, 0)
        ref_image_row = np.minimum(ref_image_row, reference_images - 1)
        query_keys = np.repeat(np.asarray(keys[start:stop], dtype=object), n_patches)
        same_image = ref_keys[ref_image_row] == query_keys[:, None]
        valid_neighbor = valid_idx & ~same_image
        rank = np.cumsum(valid_neighbor, axis=1)
        selected = valid_neighbor & (rank <= config.knn_k)
        mean_sim = np.sum(np.where(selected, sims, 0.0), axis=1) / float(config.knn_k)
        distances = np.clip(1.0 - mean_sim, 0.0, 2.0).astype(np.float32)
        per_image = distances.reshape(stop - start, n_patches)
        for local, row in enumerate(range(start, stop)):
            scores = per_image[local]
            results.append(
                PatchAnomalyResult(
                    object_id=bundle.object_ids[row],
                    image_score=aggregate_top_fraction(scores, fraction=config.top_patch_fraction),
                    patch_scores=tuple(float(v) for v in scores),
                )
            )

    results.sort(key=lambda item: (-item.image_score, item.object_id))
    return results


def update_index_and_score(
    index_dir: Path,
    bundle: EmbeddingBundle,
    config: EngineConfig,
    *,
    index_config: PatchIndexConfig | None = None,
    save: bool = True,
) -> tuple[list[PatchAnomalyResult], int]:
    """Add only unseen cutouts to the persistent index, then score the batch against it.

    Returns ``(ranked_results, n_added)``. Previously indexed cutouts are never re-embedded
    nor re-added (idempotent by sha256).
    """
    index = open_or_create_index(index_dir, bundle, index_config)
    added = index.add_bundle(bundle)
    if save and added > 0:
        index.save(index_dir)
    return score_against_index(index, bundle, config), added
