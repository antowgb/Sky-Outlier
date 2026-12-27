"""Isolated scalability benchmark for the persistent incremental patch index.

Run in a fresh process so ``ru_maxrss`` reflects only this workload:

    python -m eval.benchmark --mode index-scale --n-images 6000

Data are synthetic L2-normalized patch vectors (256 patches x 384 dims, the DINOv2-S/14 shape).
They exercise memory and latency of the index only; they say nothing about detection quality.
"""

from __future__ import annotations

import resource
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sky_outlier.engine import EmbeddingBundle, EngineConfig, l2_normalize
from sky_outlier.index import PatchIndex, PatchIndexConfig, score_against_index

DIM = 384
N_PATCHES = 256
PEAK_RSS_BUDGET_GIB = 2.5
P95_BUDGET_MS = 150.0


@dataclass(frozen=True, slots=True)
class IndexScaleReport:
    """Measured memory/latency of the persistent index at a given corpus size."""

    n_images: int
    n_vectors: int
    index_kind: str
    backend: str
    build_seconds: float
    index_bytes_on_disk: int
    incremental_add_seconds: float
    incremental_added: int
    reload_seconds: float
    latency_samples: int
    latency_p50_ms: float
    latency_p95_ms: float
    peak_rss_gib: float
    rss_budget_ok: bool
    latency_budget_ok: bool


def _synthetic_bundle(n_images: int, start: int, rng: np.random.Generator) -> EmbeddingBundle:
    """Clustered synthetic patches so IVF has structure to exploit (as with real sky patches)."""
    centers = np.random.default_rng(7).normal(size=(64, DIM)).astype(np.float32)
    assign = rng.integers(0, 64, size=(n_images, N_PATCHES))
    patches = centers[assign] + 0.6 * rng.normal(size=(n_images, N_PATCHES, DIM)).astype(np.float32)
    patches = l2_normalize(patches)
    ids = tuple(f"syn-{start + i:07d}" for i in range(n_images))
    return EmbeddingBundle(
        object_ids=ids,
        image_paths=tuple(Path(f"{i}.png") for i in ids),
        patch_embeddings=patches,
        cls_embeddings=l2_normalize(patches.mean(axis=1)),
        grid_size=(16, 16),
        backbone_name="synthetic-scale-v1",
        sha256s=tuple(f"{start + i:064x}" for i in range(n_images)),
    )


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def run_index_scale(
    n_images: int,
    *,
    index_config: PatchIndexConfig,
    seed: int = 2026,
    latency_samples: int = 100,
    chunk_images: int = 64,
) -> IndexScaleReport:
    """Build, persist, reload and incrementally extend an index, measuring RSS and latency."""
    rng = np.random.default_rng(seed)
    workdir = Path(tempfile.mkdtemp(prefix="sky_outlier_index_scale_"))
    try:
        index = PatchIndex(
            dim=DIM,
            n_patches=N_PATCHES,
            backbone_name="synthetic-scale-v1",
            config=index_config,
        )
        t0 = time.perf_counter()
        for start in range(0, n_images, chunk_images):
            count = min(chunk_images, n_images - start)
            index.add_bundle(_synthetic_bundle(count, start, rng))
        index.save(workdir / "ref")
        build_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        index = PatchIndex.load(workdir / "ref")
        reload_seconds = time.perf_counter() - t1

        # Incremental: only these new sha256 are added; existing vectors are untouched.
        new_batch = _synthetic_bundle(chunk_images, n_images, rng)
        t2 = time.perf_counter()
        added = index.add_bundle(new_batch)
        index.save(workdir / "ref")
        incremental_seconds = time.perf_counter() - t2
        assert index.add_bundle(new_batch) == 0

        # True per-cutout latency: score one cutout at a time against the full reference index.
        config = EngineConfig(index_backend="auto")
        probe = _synthetic_bundle(latency_samples, n_images + chunk_images, rng)
        lat_ms: list[float] = []
        for row in range(latency_samples):
            single = EmbeddingBundle(
                object_ids=probe.object_ids[row : row + 1],
                image_paths=probe.image_paths[row : row + 1],
                patch_embeddings=probe.patch_embeddings[row : row + 1],
                cls_embeddings=probe.cls_embeddings[row : row + 1],
                grid_size=probe.grid_size,
                backbone_name=probe.backbone_name,
                sha256s=probe.sha256s[row : row + 1],
            )
            start_t = time.perf_counter()
            score_against_index(index, single, config, query_chunk_images=1)
            lat_ms.append((time.perf_counter() - start_t) * 1000.0)

        peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
        p95 = float(np.percentile(lat_ms, 95))
        return IndexScaleReport(
            n_images=n_images,
            n_vectors=index.n_vectors,
            index_kind=index.kind,
            backend=index.backend,
            build_seconds=build_seconds,
            index_bytes_on_disk=_dir_bytes(workdir / "ref"),
            incremental_add_seconds=incremental_seconds,
            incremental_added=added,
            reload_seconds=reload_seconds,
            latency_samples=latency_samples,
            latency_p50_ms=float(np.percentile(lat_ms, 50)),
            latency_p95_ms=p95,
            peak_rss_gib=peak_gib,
            rss_budget_ok=peak_gib < PEAK_RSS_BUDGET_GIB,
            latency_budget_ok=p95 < P95_BUDGET_MS,
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
