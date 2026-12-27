"""Typed on-disk embedding cache keyed by cutout ``sha256`` (no recomputation across runs)."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError

CACHE_SCHEMA_VERSION = "1.0.0"
_HEX = frozenset("0123456789abcdef")


class EmbeddingCacheKey(BaseModel):
    """Everything that makes a cached embedding valid; any change invalidates the entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = CACHE_SCHEMA_VERSION
    backbone_name: str = Field(min_length=1)
    image_size_px: int = Field(gt=0)
    patch_size_px: int = Field(gt=0)
    preprocess_version: str = Field(default="v1", min_length=1)
    center_crop_fraction: float = Field(default=1.0, gt=0.0, le=1.0)


class EmbeddingCacheEntryMeta(EmbeddingCacheKey):
    """Typed header stored inside each cache entry."""

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    n_patches: int = Field(gt=0)
    dim: int = Field(gt=0)


class EmbeddingCache:
    """Directory-backed cache of ``(patch_embeddings, cls_embedding)`` per cutout sha256."""

    def __init__(self, root: Path, key: EmbeddingCacheKey) -> None:
        self.root = root
        self.key = key
        self.hits = 0
        self.misses = 0

    def _path(self, sha256: str) -> Path:
        if len(sha256) != 64 or not set(sha256) <= _HEX:
            raise ValueError("sha256 must be a 64-character lowercase hex digest.")
        return self.root / self.key.backbone_name / sha256[:2] / f"{sha256}.npz"

    def get(self, sha256: str) -> tuple[NDArray[np.float32], NDArray[np.float32]] | None:
        """Return cached ``(patches, cls)`` or None on a miss/invalid/stale/corrupt entry."""
        path = self._path(sha256)
        if not path.exists():
            self.misses += 1
            return None
        try:
            with np.load(path, allow_pickle=False) as archive:
                meta = EmbeddingCacheEntryMeta.model_validate(
                    json.loads(str(archive["meta_json"].item()))
                )
                patches = np.ascontiguousarray(archive["patch_embeddings"], dtype=np.float32)
                cls_vec = np.ascontiguousarray(archive["cls_embedding"], dtype=np.float32)
        except (OSError, EOFError, zipfile.BadZipFile, ValueError, KeyError, ValidationError):
            self.misses += 1
            return None
        stale = (
            meta.sha256 != sha256
            or EmbeddingCacheKey(**meta.model_dump(exclude={"sha256", "n_patches", "dim"}))
            != self.key
        )
        invalid = (
            patches.shape != (meta.n_patches, meta.dim)
            or cls_vec.shape != (meta.dim,)
            or not np.all(np.isfinite(patches))
            or not np.all(np.isfinite(cls_vec))
        )
        if stale or invalid:
            self.misses += 1
            return None
        self.hits += 1
        return patches, cls_vec

    def put(
        self,
        sha256: str,
        patches: NDArray[np.float32],
        cls_vec: NDArray[np.float32],
    ) -> Path:
        """Atomically store an entry."""
        if patches.ndim != 2 or cls_vec.shape != (patches.shape[1],):
            raise ValueError("Expected patches (n_patches, dim) and cls (dim,).")
        meta = EmbeddingCacheEntryMeta(
            **self.key.model_dump(),
            sha256=sha256,
            n_patches=int(patches.shape[0]),
            dim=int(patches.shape[1]),
        )
        path = self._path(sha256)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        try:
            with tmp.open("wb") as handle:
                np.savez(
                    handle,
                    meta_json=np.asarray(meta.model_dump_json(), dtype=str),
                    patch_embeddings=np.ascontiguousarray(patches, dtype=np.float32),
                    cls_embedding=np.ascontiguousarray(cls_vec, dtype=np.float32),
                )
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        return path
