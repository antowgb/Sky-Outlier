"""Multi-scale / zoom test for strong lenses on the real DR10 control set (holdout only).

Scales (all scored leave-one-image-out against their own corpus, patch top-1%, no HITL):
  wide      0.5 arcsec/px, 112" field        (the default setting; DINOv2 patch ~ 7")
  wide_zoom wide image, central 50% upscaled (control: zoom without extra resolution)
  native    0.262 arcsec/px, 59" field       (patch ~ 3.7")
  zoom      native image, central 50% (29")  (patch ~ 1.8")
Combined scores take the max of per-scale percentile ranks (no parameter fitted on labels).
Also measures true end-to-end per-cutout latency (preprocess + DINOv2 + index scoring).
"""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np

from eval.benchmark import compute_auroc, compute_pr_auc, compute_precision_at_k
from eval.real_dr10.fetch_fine import FINE_DIR
from eval.real_dr10.run import DATA_DIR
from eval.real_dr10.targets import load_targets
from sky_outlier.cache import EmbeddingCache, EmbeddingCacheKey
from sky_outlier.engine import (
    DINOv2PatchExtractor,
    EmbeddingBundle,
    EngineConfig,
    extract_records_with_cache,
)
from sky_outlier.index import PatchIndex, PatchIndexConfig, score_against_index
from sky_outlier.ingest import load_manifest

OUT = Path(__file__).with_name("multiscale_results.json")
SCALES: dict[str, tuple[Path, float]] = {
    "wide": (DATA_DIR, 1.0),
    "wide_zoom": (DATA_DIR, 0.5),
    "native": (FINE_DIR, 1.0),
    "zoom": (FINE_DIR, 0.5),
}


def _bundle(root: Path, crop: float, ids: set[str]) -> tuple[EmbeddingBundle, EngineConfig]:
    cfg = EngineConfig(center_crop_fraction=crop)
    cache = EmbeddingCache(
        root / "embeddings",
        EmbeddingCacheKey(
            backbone_name=cfg.backbone_name,
            image_size_px=cfg.image_size_px,
            patch_size_px=cfg.patch_size_px,
            center_crop_fraction=crop,
        ),
    )
    manifest = load_manifest(root / "cache" / "manifest.json")
    assert manifest is not None
    records = [r for r in manifest.records if r.object_id in ids]
    bundle = extract_records_with_cache(records, cfg, cache=cache, max_masked_fraction=None).bundle
    assert bundle is not None
    return bundle, cfg


def _auroc(ids: list[str], pos: set[str], scores: dict[str, float]) -> float:
    y = np.asarray([int(i in pos) for i in ids], dtype=np.int_)
    return float(compute_auroc(y, np.asarray([scores[i] for i in ids])))


def main() -> None:
    """Score every scale, report AUROC per anomaly class, and time the pipeline end to end."""
    ts = load_targets()
    by = {t.object_id: t for t in ts.targets}
    fine = load_manifest(FINE_DIR / "cache" / "manifest.json")
    assert fine is not None
    ids = {r.object_id for r in fine.records} & set(by)  # targets available at every scale
    hold = [t.object_id for t in ts.targets if t.role == "eval_holdout" and t.object_id in ids]
    no_art = [i for i in hold if not by[i].is_artifact]
    lens = {i for i in no_art if by[i].group == "lens"}
    merger = {i for i in no_art if by[i].group == "merger"}
    pos = lens | merger

    per_scale: dict[str, dict[str, float]] = {}
    latency: dict[str, dict[str, float]] = {}
    for name, (root, crop) in SCALES.items():
        bundle, cfg = _bundle(root, crop, ids)
        index = PatchIndex(
            dim=bundle.patch_embeddings.shape[2],
            n_patches=bundle.patch_embeddings.shape[1],
            backbone_name=bundle.backbone_name,
            config=PatchIndexConfig(backend="auto"),
        )
        index.add_bundle(bundle)
        scored = score_against_index(index, bundle, cfg)
        per_scale[name] = {r.object_id: r.image_score for r in scored}

        # End-to-end single-cutout latency: preprocess + DINOv2 + index scoring, 30 samples.
        ext = DINOv2PatchExtractor()
        sample = [i for i in no_art][:30]
        row = {oid: k for k, oid in enumerate(bundle.object_ids)}
        paths = dict(zip(bundle.object_ids, bundle.image_paths, strict=True))
        ext.extract([paths[sample[0]]], [sample[0]], cfg)  # warm-up
        times: list[float] = []
        for oid in sample:
            t0 = time.perf_counter()
            one = ext.extract([paths[oid]], [oid], cfg)
            single = EmbeddingBundle(
                object_ids=one.object_ids, image_paths=one.image_paths,
                patch_embeddings=one.patch_embeddings, cls_embeddings=one.cls_embeddings,
                grid_size=one.grid_size, backbone_name=one.backbone_name,
                sha256s=(bundle.sha256s[row[oid]],),
            )  # fmt: skip
            score_against_index(index, single, cfg, query_chunk_images=1)
            times.append((time.perf_counter() - t0) * 1000.0)
        latency[name] = {
            "e2e_ms_p50": float(np.percentile(times, 50)),
            "e2e_ms_p95": float(np.percentile(times, 95)),
        }

    def rank(sc: dict[str, float]) -> dict[str, float]:
        order = sorted(sc, key=lambda k: sc[k])
        return {k: (i + 1) / len(order) for i, k in enumerate(order)}

    ranks = {n: rank(sc) for n, sc in per_scale.items()}
    combos = {
        "wide+zoom": ("wide", "zoom"),
        "wide+native+zoom": ("wide", "native", "zoom"),
    }
    for cname, members in combos.items():
        per_scale[cname] = {i: max(ranks[m][i] for m in members) for i in ids}
    # end-to-end cost of a combination = sum of its members' single-scale costs.
    for cname, members in combos.items():
        latency[cname] = {
            k: sum(latency[m][k] for m in members) for k in ("e2e_ms_p50", "e2e_ms_p95")
        }

    out: dict[str, object] = {"n_holdout_no_artifacts": len(no_art), "n_lens": len(lens),
                              "n_merger": len(merger), "scales": {}}  # fmt: skip
    for name, sc in per_scale.items():
        neg = [i for i in no_art if i not in pos]
        y = np.asarray([int(i in pos) for i in no_art], dtype=np.int_)
        s = np.asarray([sc[i] for i in no_art])
        out["scales"][name] = {  # type: ignore[index]
            "auroc_lens_vs_normals": _auroc(sorted(lens | set(neg)), lens, sc),
            "auroc_merger_vs_normals": _auroc(sorted(merger | set(neg)), merger, sc),
            "auroc_all_anomalies": float(compute_auroc(y, s)),
            "pr_auc_all": float(compute_pr_auc(y, s)),
            "precision_at_20_all": float(compute_precision_at_k(y, s, 20)),
            **latency.get(name, {}),
        }
    out["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for name, row in out["scales"].items():  # type: ignore[attr-defined]
        print(name, {k: round(v, 3) for k, v in row.items()})
    print("peak_rss_gib", round(float(out["peak_rss_gib"]), 2))  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
