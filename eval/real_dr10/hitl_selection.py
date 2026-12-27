"""Choose HITL prototype count / match dilation using the feedback_pool ONLY (no holdout).

Protocol (declared before looking at any result): leave-one-source-out over pool artifact
sources; thresholds are re-calibrated per fold from pool normals; the config maximizing the mean
relative score reduction on the left-out artifacts, subject to a mean relative reduction <= 2% on
pool normals, wins (ties -> fewer prototypes, smaller dilation). Writes hitl_selection.json.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from eval.real_dr10.run import DATA_DIRS, RUN_PIXSCALE
from eval.real_dr10.targets import load_targets
from sky_outlier.cache import EmbeddingCache, EmbeddingCacheKey
from sky_outlier.engine import (
    EmbeddingBundle,
    EngineConfig,
    PatchAnomalyResult,
    extract_records_with_cache,
    score_patch_embeddings,
)
from sky_outlier.feedback import (
    FeedbackEntry,
    MemoryBankConfig,
    build_artifact_bank,
    calibrate_type_thresholds,
    load_artifact_bank,
    rescore_with_feedback,
)
from sky_outlier.ingest import load_manifest

OUT = Path(__file__).with_name("hitl_selection.json")
DATA_DIR = DATA_DIRS[RUN_PIXSCALE]  # the scale of `sky-outlier run`
GRID = [(k, d) for k in (3, 16) for d in (0, 1, 2, 3, 4)]
MAX_NORMAL_REDUCTION = 0.02


@dataclass(frozen=True, slots=True)
class Row:
    """Pool-only (leave-one-source-out) result for one configuration."""

    prototypes_per_artifact: int
    match_dilation: int
    artifact_reduction: float
    artifact_flagged: float
    normal_reduction: float


def _load() -> tuple[EmbeddingBundle, list[PatchAnomalyResult]]:
    cfg = EngineConfig()
    cache = EmbeddingCache(
        DATA_DIR / "embeddings",
        EmbeddingCacheKey(backbone_name=cfg.backbone_name, image_size_px=224, patch_size_px=14),
    )
    manifest = load_manifest(DATA_DIR / "cache" / "manifest.json")
    assert manifest is not None
    ids = {t.object_id for t in load_targets().targets}
    records = [r for r in manifest.records if r.object_id in ids]
    bundle = extract_records_with_cache(records, cfg, cache=cache).bundle
    assert bundle is not None
    return bundle, score_patch_embeddings(bundle, cfg)


def evaluate(
    k: int, dilation: int, bundle: EmbeddingBundle, results: list[PatchAnomalyResult]
) -> Row:
    """Leave-one-source-out on pool artifacts for a single (k, dilation) configuration."""
    ts = load_targets()
    pool = [t for t in ts.targets if t.role == "feedback_pool"]
    row_of = {o: i for i, o in enumerate(bundle.object_ids)}
    arts = [t for t in pool if t.is_artifact and t.object_id in row_of]
    normals = [t for t in pool if not t.is_artifact and t.object_id in row_of]
    raw = {r.object_id: r.image_score for r in results}
    sources = sorted({t.object_id.removesuffix("-off") for t in arts})
    normal_rows = [row_of[t.object_id] for t in normals]
    art_red: list[float] = []
    art_flag: list[bool] = []
    norm_red: list[float] = []
    with tempfile.TemporaryDirectory() as tmp:
        for src in sources:
            held = [t for t in arts if t.object_id.removesuffix("-off") == src]
            kept = [t for t in arts if t not in held]
            entries = [
                FeedbackEntry(
                    object_id=t.object_id, label="artifact", artifact_type=t.artifact_type
                )
                for t in kept
            ]
            bank_path = Path(tmp) / "b.npz"
            base = MemoryBankConfig(prototypes_per_artifact=k, match_dilation=dilation)
            build_artifact_bank(
                entries, base, bundle=bundle, results=results, output_path=bank_path
            )
            th = calibrate_type_thresholds(
                load_artifact_bank(bank_path), bundle.patch_embeddings[normal_rows]
            )
            cfg = MemoryBankConfig(
                prototypes_per_artifact=k, match_dilation=dilation, artifact_type_thresholds=th
            )
            scored = rescore_with_feedback(
                [r for r in results if r.object_id in {t.object_id for t in held + normals}],
                bank_path, cfg, bundle=bundle,
            )  # fmt: skip
            for s in scored:
                red = 1.0 - s.adjusted_score / raw[s.object_id]
                if s.object_id in {t.object_id for t in held}:
                    art_red.append(red)
                    art_flag.append(s.artifact_match)
                else:
                    norm_red.append(red)
    return Row(
        k, dilation, float(np.mean(art_red)), float(np.mean(art_flag)), float(np.mean(norm_red))
    )


def main() -> None:
    """Run the pool-only grid and write the selected configuration."""
    bundle, results = _load()
    rows = [evaluate(k, d, bundle, results) for k, d in GRID]
    ok = [r for r in rows if r.normal_reduction <= MAX_NORMAL_REDUCTION]
    best = max(
        ok,
        key=lambda r: (
            round(r.artifact_reduction, 4),
            -r.prototypes_per_artifact,
            -r.match_dilation,
        ),
    )
    payload = {
        "protocol": __doc__,
        "grid": [asdict(r) for r in rows],
        "selected": {
            "prototypes_per_artifact": best.prototypes_per_artifact,
            "match_dilation": best.match_dilation,
        },
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        print(r)
    print("selected:", payload["selected"])


if __name__ == "__main__":
    main()
