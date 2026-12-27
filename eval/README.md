# Evaluation & Benchmark Protocol (`eval/`)

Three separate benchmarks (never merge their numbers):

| Mode | Data | Measures |
| :--- | :--- | :--- |
| `python -m eval.benchmark` (phase3) | **synthetic** | method separation on constructed vectors |
| `python -m eval.benchmark --mode index-scale` | **synthetic** vectors, isolated process | Peak RSS, persistence, measured per-cutout latency of the index |
| `python -m eval.benchmark --mode real-dr10` | **REAL** DR10 cutouts (`eval/real_dr10/`) | AUROC / PR-AUC / Precision@20 with bootstrap CIs; HITL flag rates |

Real results and their limits are in `real_dr10/README.md` and `real_dr10/results.json` (at the 0.262 arcsec/px scale of `run`: patch top-1% AUROC 0.568 vs 0.525 for `[CLS]` on 58 lens/merger positives; mergers 0.884, lenses 0.344).

---

`eval/benchmark.py` provides a reproducible, leakage-free benchmark comparing:

1. **Global `[CLS]` baseline (`global_cls_knn`)**: DINOv2 global `[CLS]` embedding + leave-one-image-out k-NN score.
2. **Patch top-1% engine (`patch_top1_raw`)**: DINOv2 patch-level embeddings + top-1% patch aggregation (`top_patch_fraction = 0.01`).
3. **Patch top-1% + HITL (`patch_top1_hitl`)**: training-free re-ranking via the patch-level vector artifact memory bank (`12` labeled artifacts in `feedback_pool`, evaluated strictly on a disjoint `eval_holdout` set).

The default dataset contains **225 synthetic cutouts**, with 12 feedback examples and a disjoint 213-item holdout containing 15 injected anomalies. The current recorded results are:

| Method | AUROC | PR-AUC | Precision@20 |
| :--- | ---: | ---: | ---: |
| `global_cls_knn` | 0.6020 | 0.1512 | 0.1000 |
| `patch_top1_raw` | 0.9697 | 0.5219 | 0.7000 |
| `patch_top1_hitl` | 1.0000 | 1.0000 | 0.7500 |

These numbers measure separation in the constructed synthetic dataset only; they are not evidence of real-survey discovery performance. On the current 50-cutout live DR10 cache, only the top 20 were cross-matched: 8 were catalogued and 12 abstained (10 `crowded_field`, 2 `network_unavailable`). The other 30 have not been queried.

## Commands

```bash
# Run the reproducible offline benchmark (writes artifacts/phase3_benchmark.json)
PYTHONPATH=src:. python3 eval/benchmark.py

# Run the same benchmark on real DINOv2 embeddings + user labels
PYTHONPATH=src:. python3 eval/benchmark.py \
  --embeddings-path artifacts/phase2_live_embeddings.npz \
  --labels-json path/to/labels.json \
  --feedback-json path/to/feedback.json
```

## Tracked Metrics
- **Detection quality**: `AUROC`, `PR-AUC` (Average Precision), `Precision@20` on the disjoint holdout set.
- **CPU performance**: elapsed scoring time divided by the number of cutouts and OS Peak RSS RAM (`ru_maxrss`). The current `p50_ms` field is this amortized mean, not a per-cutout latency distribution; `p95_ms` is estimated as `1.15 × p50_ms`, not measured from individual samples.

The live cross-match outcomes are catalogue-verification results, not benchmark labels. `uncatalogued` means a successful search returned no counterpart within the configured radius; it does not establish that an object is a new astronomical discovery.

## Diagnostics (real DR10)

| Script | Purpose | Output |
| :--- | :--- | :--- |
| `eval/real_dr10/hitl_selection.py` | Choose HITL prototypes/dilation by leave-one-source-out on `feedback_pool` only | `hitl_selection.json` |
| `eval/real_dr10/multiscale.py` (+ `fetch_fine.py`) | Zoom / native-resolution test for lenses, end-to-end p50/p95 | `multiscale_results.json` |
| `eval/real_dr10/ivf_recall.py` | IVF-Flat / IVF-SQ8 recall vs `IndexFlatIP` on real patches | `ivf_recall.json` |
| `eval/real_dr10/verify_live.py` | Live NED/SIMBAD cross-match of top-ranked cutouts | `verify_live.json` |
| `eval/real_dr10/add_edges.py` | Add measured DR10 coverage-boundary edge cutouts | `targets.json` |

Findings: at 0.5 arcsec/px, dilated HITL penalties lift AUROC with artifacts as negatives from 0.521 to 0.600, but at the 0.262 scale of `run` they change nothing (0.493); morphological AUROC is unaffected at both; zoom/multi-scale does not rescue lenses (AUROC 0.34-0.42 at every scale); IVF-SQ8 recall@5 is 0.968 at `nprobe=16`; single-view end-to-end latency is p50 92 ms / p95 112 ms.
