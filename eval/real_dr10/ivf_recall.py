"""Recall of IVF-SQ8 / IVF-Flat vs exact IndexFlatIP on REAL DINOv2 patch embeddings.

Corpus = the four views (wide, wide_zoom, native, zoom) of the DR10 control set, concatenated
(different keys per view), i.e. ~4x59k real patch vectors. Queries = all patches of 48 images
of the wide view. Metrics: neighbor recall@5 (external neighbors, leave-one-image-out) and the
effect on image scores (Spearman rank correlation and max |delta|).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from eval.real_dr10.fetch_fine import FINE_DIR
from eval.real_dr10.multiscale import SCALES, _bundle
from eval.real_dr10.targets import load_targets
from sky_outlier.engine import EmbeddingBundle, EngineConfig
from sky_outlier.index import PatchIndex, PatchIndexConfig, score_against_index
from sky_outlier.ingest import load_manifest

OUT = Path(__file__).with_name("ivf_recall.json")
K = 5


def _external_topk(
    index: PatchIndex, queries: np.ndarray, q_keys: np.ndarray, n_patches: int
) -> np.ndarray:
    _sims, idxs = index.search(queries, K + n_patches)
    ref_keys = np.asarray(index.keys, dtype=object)
    rows = np.where(idxs >= 0, idxs // n_patches, 0)
    external = (idxs >= 0) & (ref_keys[rows] != q_keys[:, None])
    rank = np.cumsum(external, axis=1)
    out = np.full((queries.shape[0], K), -1, dtype=np.int64)
    for j in range(K):
        pick = np.argmax(external & (rank == j + 1), axis=1)
        ok = (external & (rank == j + 1)).any(axis=1)
        out[:, j] = np.where(ok, idxs[np.arange(len(idxs)), pick], -1)
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    """Build exact and approximate indices over real patches and compare them."""
    fine = load_manifest(FINE_DIR / "cache" / "manifest.json")
    assert fine is not None
    ids = {r.object_id for r in fine.records} & {t.object_id for t in load_targets().targets}
    bundles: list[EmbeddingBundle] = []
    for view, (root, crop) in SCALES.items():
        b, _ = _bundle(root, crop, ids)
        # distinct keys per view so the same cutout at another scale is a different image
        keys = tuple(f"{view}:{k}" for k in (b.sha256s or b.object_ids))
        bundles.append(replace(b, sha256s=keys))
    n_patches = bundles[0].patch_embeddings.shape[1]
    dim = bundles[0].patch_embeddings.shape[2]

    def build(kind: str, nprobe: int = 16) -> PatchIndex:
        idx = PatchIndex(
            dim=dim, n_patches=n_patches, backbone_name=bundles[0].backbone_name,
            config=PatchIndexConfig(kind=kind, scalable_threshold=1, nprobe=nprobe),  # type: ignore[arg-type]
        )  # fmt: skip
        for b in bundles:
            idx.add_bundle(b)
        return idx

    exact = build("flat")
    wide = bundles[0]
    q_images = np.arange(
        0, wide.patch_embeddings.shape[0], max(1, wide.patch_embeddings.shape[0] // 48)
    )[:48]
    queries = np.ascontiguousarray(wide.patch_embeddings[q_images].reshape(-1, dim))
    q_keys = np.repeat(np.asarray([wide.sha256s[i] for i in q_images], dtype=object), n_patches)
    ref_exact = _external_topk(exact, queries, q_keys, n_patches)
    cfg = EngineConfig(knn_k=K)
    exact_scores = {r.object_id: r.image_score for r in score_against_index(exact, wide, cfg)}
    ids_sorted = sorted(exact_scores)

    rows = []
    for kind in ("ivf_flat", "ivf_sq8"):
        for nprobe in (8, 16, 32, 64):
            approx = build(kind, nprobe)
            got = _external_topk(approx, queries, q_keys, n_patches)
            hit = np.mean(
                [
                    len(set(a[a >= 0]) & set(e[e >= 0])) / K
                    for a, e in zip(got, ref_exact, strict=True)
                ]
            )
            sc = {r.object_id: r.image_score for r in score_against_index(approx, wide, cfg)}
            va = np.asarray([exact_scores[i] for i in ids_sorted])
            vb = np.asarray([sc[i] for i in ids_sorted])
            nlist = int(getattr(approx._faiss_index, "nlist", 0))
            rows.append({
                "kind": kind, "nprobe": nprobe, "nlist": nlist,
                "recall_at_5": float(hit), "spearman_scores": _spearman(va, vb),
                "max_abs_score_delta": float(np.max(np.abs(va - vb))),
            })  # fmt: skip
            print(rows[-1])
    payload = {"n_vectors": exact.n_vectors, "n_queries": int(queries.shape[0]), "rows": rows}
    OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
