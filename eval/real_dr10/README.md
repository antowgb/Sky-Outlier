# eval/real_dr10: real Legacy Surveys DR10 control set

These are real-data results. They are kept apart from the synthetic benchmark
(`eval/benchmark.py --mode phase3`), which only measures separation on constructed vectors.

```bash
PYTHONPATH=src:. python -m eval.real_dr10.build_targets   # NED-resolve + download + split (network)
PYTHONPATH=src:. python -m eval.benchmark --mode real-dr10  # as `run`: 0.262 arcsec/px, writes results.json
PYTHONPATH=src:. python -m eval.real_dr10.run --pixscale 0.5  # wider fields, writes results_0p5.json
```

`targets.json` is checked in (positions, provenance, role); cutouts/embeddings live in the ignored
`data/real_dr10_fine/` (0.262) and `data/real_dr10/` (0.5). Everything is seeded (`seed = 2026`).

## Composition (240 cutouts, 224 px, DECam-only: dec in [-27, 30] deg)

| Group | Label | Source | feedback_pool | eval_holdout |
| :--- | :--- | :--- | ---: | ---: |
| `lens` | anomaly (1) | NED-catalogued strong lenses (SLACS, CASTLES, classics) | 0 | 34 |
| `merger` | anomaly (1) | NED-catalogued interacting/merging systems (Arp atlas, classics) | 0 | 24 |
| `normal_galaxy` | normal (0) | NED-catalogued regular galaxies of similar apparent size | 9 (normal) | 36 |
| `random_field` | normal (0) | seeded random positions, measured `masked_fraction < 2%` | 16 (normal) | 64 |
| `bright_star` | artifact (0) | V < 4.5 stars: saturation, bleeds, diffraction spikes (centred and 40" offset variants) | 18 (`diffraction_spike`) | 28 |
| `masked_edge` | artifact (0) | random positions and measured DR10 coverage boundaries, `masked_fraction > 15%` | 4 (`masked_edge`) | 7 |

* **Strict separation.** Anomalies never enter `feedback_pool` (enforced by the `Target` model and
  tested). Artifact sources are split per *source object* (a star and its off-centre variant always
  share a role). The pool also holds labelled normals, used **only** to calibrate per-type
  thresholds (`calibrate_type_thresholds`); the holdout is never used to tune anything.
* **Label policy.** Positives are catalogue-level (NED type/name), not re-verified visually.
  Random fields are "normal" by construction and may contain unrecognised oddities (label noise).
* **Footprint policy.** Northern (BASS/MzLS, dec > 30) objects are excluded to avoid an
  instrument-vs-label confound. NED positions that fell outside DR10 coverage were dropped.
* **No cosmic-ray artifacts.** DR10 coadds are cosmic-ray cleaned, so none were found; only
  `diffraction_spike` and `masked_edge` are exercised. There are 11 `masked_edge` cutouts (4 pool,
  7 holdout). 8 of them come from `add_edges.py`, which bisects the DR10 coverage boundary at two
  places, so that type is still thinly tested. Edge cutouts may sit up to dec +34.

## Reading the results (`results.json`)

`anomalies_vs_normals_no_artifacts` is the "morphological anomalies, artifacts excluded" view;
`anomalies_vs_all_artifacts_as_negatives` adds real artifacts as negatives. Cutouts with
`masked_fraction > 0.15` are left out of the ranking, as `run` does (`masked_cutouts_left_out`).
Intervals are seeded 1000-resample percentile bootstraps over cutouts (they do not capture
selection bias in the curated list). With 58 positives, differences below ~0.05-0.08 AUROC are
within noise.

## HITL settings

`run --feedback` uses 3 prototypes per artifact and `match_dilation` 4, chosen on the pool at
0.5 arcsec/px. `hitl_selection.py` now runs at 0.262 and would pick 16 prototypes, but even that
only lowers left-out pool artifacts by 3% (0.2% with 3), so the default was not changed.

## Known limits

* Strong-lens arcs are ~1-3 arcsec; one DINOv2 patch spans 14 px = 7 arcsec here, so **lens
  detection does not work in this setup** (AUROC below 0.5). The score mostly follows the
  extent of resolved structure, and lens galaxies are smaller than the `normal_galaxy` negatives. Zooming to the native
  0.262 arcsec/px and a 50% central crop did not help (0.34 to 0.42; `multiscale.py`).
* Merger-vs-normal separation is partly a size/brightness effect: mergers are large nearby
  systems filling the frame. Normal galaxies of similar size were included to limit, not remove, it.
* 240 cutouts is a control set, not a survey. Nothing here supports a discovery claim.

## Other scripts

| Script | What it does |
| :--- | :--- |
| `hitl_selection.py` | picks prototypes and `match_dilation` by leave-one-source-out on the pool only |
| `multiscale.py`, `fetch_fine.py` | zoom and native-resolution test for lenses, with end-to-end latency |
| `ivf_recall.py` | IVF-Flat and IVF-SQ8 recall against `IndexFlatIP` on real patches |
| `verify_live.py` | live NED/SIMBAD cross-match of the top-ranked cutouts |
| `add_edges.py` | adds measured coverage-boundary edge cutouts to `targets.json` |
