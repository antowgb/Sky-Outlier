# sky-outlier

sky-outlier ranks Legacy Surveys DR10 cutouts by how unusual they look, on a CPU, with a frozen DINOv2 model and no fine-tuning.
Each cutout is scored patch by patch, so a small oddity is not averaged away by the rest of the image.
The top candidates are cross-matched against SIMBAD and NED, and the tool abstains whenever the match is unreliable.

Current version: 1.1.0. Tests run offline. Downloading cutouts and querying SIMBAD or NED needs network access. Inference runs locally.

![Web viewer: 3D projection of the DINOv2 embeddings, ranked list, and the input and patch heatmap of the top cutout](docs/web-ui.webp)

*The local viewer on 50 DR10 cutouts: PCA of the DINOv2 embeddings, ranking by top-1% patch score, and the heatmap of the top candidate (here abstained because the field is crowded). Images: [Legacy Surveys](https://www.legacysurvey.org/) DR10.*

## What it does

Global image embeddings dilute anomalies that fill less than 5% of a cutout. The engine keeps the 256 patch tokens of each cutout (`dinov2_vits14`, 224 px), indexes them with `faiss-cpu`, and scores each image by the mean of its top 1% most isolated patches against patches from other images. A small human-in-the-loop (HITL) memory bank stores a few labelled artifacts (diffraction spikes, masked borders) which lowers the score of look-alikes and marks them for abstention. It needs labelled artifacts and a few normals (the figures below use 43 cutouts), and no training.

Related work, for context: Astronomaly uses handcrafted features with an isolation forest, AnomalyMatch trains a model at scale on Euclid data, and AnomalyDINO applies the same patch k-NN idea to industrial inspection. sky-outlier adapts the AnomalyDINO approach to astronomical cutouts (asinh stretch, masked pixels) and adds catalogue verification.

## Pipeline

```text
RA/Dec list
  -> ingest.py    cutout download, SHA-256 manifest, asinh stretch to 224x224
  -> engine.py    DINOv2 patch tokens, FAISS k-NN, top-1% score, heatmap
                  (index.py: persistent index, cache.py: embedding cache)
  -> feedback.py  HITL artifact memory bank
  -> verify.py    SIMBAD/NED cross-match with explicit abstention
  -> export.py    JSON/Parquet + WebP bundle for the static viewer in web/
```

`uncatalogued` means both SIMBAD and NED replied and neither has anything within the search radius. It does not mean a discovery. A counterpart found while one of the two is down is still reported, with the source that replied in `verified_sources`; finding nothing then is an abstention (`partial_catalog_coverage`). Anything unverified, crowded, masked or matched to a known artifact is exported as `abstained`, never as `uncatalogued`.

## Analyse your own positions

```bash
uv sync --python 3.12 --extra ml --extra astro --extra dev
uv run sky-outlier run examples/targets.csv
make serve-web   # then open http://127.0.0.1:8000/web/
```

The CSV needs `object_id`, `ra_deg` and `dec_deg` columns; other columns are ignored. The command downloads the cutouts, embeds them (cached in `data/cli/`, cutouts more than 15% masked are not scored), ranks them against each other, queries SIMBAD/NED at the heatmap peak of the top 50, and writes `artifacts/web_bundle/`.

In the viewer, label cutouts `Artifact` or `Normal`, press `Export` to download `feedback.json`, and run again:

```bash
uv run sky-outlier run examples/targets.csv --feedback ~/Downloads/feedback.json
```

Labelling a few normals too lets the artifact threshold be calibrated on your data; with artifacts alone, the strict default (0.85) flags little besides the labelled cutouts.

A catalogue answer now describes the heatmap peak, not the object at the centre. No query is made when the peak is masked (`peak_masked`), lies within 5 arcsec of the edge (`peak_near_edge`), or holds nothing 5 sigma above the local background (`low_snr_peak`). DR10 cutouts are displayed south up, east left.

Two limits of this step:

- **Only compact peaks are cross-matched.** Tidal tails, bridges and other diffuse emission often stay below 5 sigma against their own surroundings, including in mergers such as NGC 0520 or NGC 2623. Those cutouts are still ranked, but no catalogue is asked about them.
- **Diffraction spikes can pass.** A sharp, bright spike clears the 5 sigma test and can trigger a query, and even come out `uncatalogued`. Check the image and label it `Artifact` in the viewer first.

## Results on real DR10 data

The benchmark uses the same image scale as `sky-outlier run` (0.262 arcsec per pixel, 59 arcsec fields), leaves cutouts more than 15% masked out of the ranking as `run` does, and calls the same scoring and label functions.

The control set is in `eval/real_dr10/`: 240 DR10 cutouts (DECam only). The holdout has 193 cutouts: 34 catalogued strong lenses and 24 interacting or merging systems (the 58 positives), 100 normal galaxies and random fields, and 35 real artifacts (bright-star halos and spikes, plus 7 footprint-edge cutouts). The 7 edge cutouts and one off-centre star are too masked to score, which leaves 27 artifacts. Anomalies never enter the feedback pool. Labels come from NED names and types and were not checked by eye. Details are in [`eval/real_dr10/README.md`](./eval/real_dr10/README.md).

AUROC with a 95% bootstrap interval, positives (lenses and mergers) against the rest of the holdout:

| Method | No artifacts (n=158) | Artifacts as negatives (n=185) | PR-AUC, P@20 (no artifacts) |
| :--- | :--- | :--- | :--- |
| Global `[CLS]` baseline | 0.525 [0.44, 0.62] | 0.475 [0.38, 0.57] | 0.428, 0.50 |
| Patch top-1% (`run`) | 0.568 [0.48, 0.66] | 0.493 [0.40, 0.58] | 0.471, 0.50 |
| Patch top-1% + labels (`run --feedback`) | 0.568 [0.48, 0.66] | 0.493 [0.40, 0.58] | 0.471, 0.50 |

**At this scale, neither gain holds.** Patch scoring is not measurably better than the `[CLS]` baseline (0.568 against 0.525, intervals overlapping widely), and precision in the top 20 is 0.50 for both, for a chance level of 0.37. Labelling the pool (43 usable cutouts) flags 11% of holdout artifacts and no non-artifact, and does not change the ranking metrics. By class, without artifacts: mergers 0.884 (patch) against 0.845 (`[CLS]`), lenses 0.344 against 0.299. Part of the merger result is a size and brightness effect, since mergers are large nearby systems.

The same code at 0.5 arcsec per pixel (112 arcsec fields, `python -m eval.real_dr10.run --pixscale 0.5`) is more favourable, but it is not what `run` does:

| Measure | 0.262 arcsec/px (`run`) | 0.5 arcsec/px |
| :--- | ---: | ---: |
| Patch top-1%, AUROC and P@20 | 0.568, 0.50 | 0.592, 0.65 |
| Holdout artifacts flagged after labelling | 11% | 93% |
| AUROC with artifacts as negatives, before and after labels | 0.493, 0.493 | 0.521, 0.600 |

The differences from your own runs: `run` ranks your cutouts against each other, not against these 240, and your labels are not these labels.

CPU budget on a Ryzen 7, no GPU:

| Measure | Result | Budget |
| :--- | :--- | :--- |
| One cutout end to end (load, DINOv2 batch of 1, index scoring), 30 samples | p50 100 ms, p95 135 ms | p95 under 150 ms |
| Peak RSS, real corpus | 0.97 GiB | under 2.5 GiB |
| Synthetic index, 6,000 cutouts (1.55 M vectors, IVF-SQ8), scoring only | p50 60 ms, p95 66 ms, Peak RSS 1.50 GiB | under 2.5 GiB |

IVF-SQ8 against exact `IndexFlatIP`, on 236,544 real patch vectors: recall@5 is 0.968 at `nprobe=16` (0.976 at 64), and the image ranking is almost identical (Spearman 0.9998). The index only switches to IVF-SQ8 above 500,000 vectors.

### Catalogue verification

On the live DR10 cache of 50 cutouts, the top 20 were cross-matched with the current weighted `crowded_field` rule: 8 catalogued, 12 abstained (10 crowded fields, 2 network failures). SIMBAD was unavailable during this run, so it used NED only. The other 30 cutouts were not queried and are exported as `abstained` with reason `not_verified`. No cutout came out as `uncatalogued`.

## Known limits

- Strong lenses are not detected: AUROC is 0.34 to 0.42 at every scale I tried. The score mostly follows how much resolved structure a cutout holds. Lens galaxies are compact and score like random fields (lens AUROC 0.505 against random fields, 0.06 against normal galaxies at 0.262 arcsec per pixel), and the area above 5 sigma alone ranks lenses below normal galaxies too (0.12). No lens cutout has a masked pixel, and compact sources are about as wide in lens fields as in random ones (median 1.16 against 1.09 arcsec, measured on the pixels). Flipping the score would reward small objects, not arcs. This control set cannot tell whether frozen DINOv2 patches see the arcs at all; that needs lenses and non-lenses matched in size and brightness.
- Multi-scale scoring is not used. A single view costs 93 to 101 ms (p50), and combining two or three scales gives a p95 of 248 to 383 ms, over the 150 ms budget. `EngineConfig.center_crop_fraction` exists and defaults to 1.0.
- The DR10 coadds are cosmic-ray cleaned, so the control set has no real cosmic rays. Only 11 real footprint-edge cutouts exist, from a few coverage boundaries, so that artifact type is barely tested.
- SIMBAD was unreachable at the last live runs (the unistra mirror returned 404, the harvard mirror timed out). Verification used NED only, the SIMBAD half of the rule has not been checked live, and while it stays down no cutout can come out `uncatalogued`.
- The crowded-field weights are heuristics and have not been calibrated against labelled data.
- With 58 positives, AUROC differences below about 0.05 to 0.08 are within noise. Labels are catalogue-level.
- This is a control set, not a survey. Nothing here supports a discovery claim, and every candidate needs an expert look.

## Resource Ceilings & Scaling Roadmap

I built this to run on my own computer: CPU only, a frozen model, no training and no paid service. With more resources I would take it further, although I have not measured how much that would improve the results.

- **Today:** up to 500 targets per run, one view at 0.262 arcsec per pixel, and by default only the top 50 checked against SIMBAD and NED.
- **With a GPU:** try other or adapted backbones, larger batches and more scales.
- **With more data and storage:** check more candidates against more catalogues, index a whole survey and keep the labels from one run to the next.
- **As a real service:** recalibrate over time, raise an alert when results drift and plug it into an existing pipeline.

More detail, and what I still need to measure, in [`docs/scaling.md`](./docs/scaling.md).

## Install and run

Requires `uv` and Python 3.12 or 3.13. `pyproject.toml` points to the PyTorch CPU index, so no CUDA wheels are downloaded.

```bash
make install      # dev environment
make lint         # ruff check and format check
make typecheck    # mypy --strict
make test         # offline pytest suite
```

Benchmarks (the real-data one needs the DINOv2 weights and the cached DR10 cutouts, see `eval/real_dr10/README.md`):

A synthetic benchmark also exists, to test the code on constructed vectors. It says nothing about real images; its numbers are in [`eval/README.md`](./eval/README.md).

```bash
PYTHONPATH=src:. python -m eval.benchmark --mode phase3       # synthetic, offline
PYTHONPATH=src:. python -m eval.benchmark --mode index-scale  # isolated index benchmark, RSS and latency
PYTHONPATH=src:. python -m eval.benchmark --mode real-dr10    # real DR10 control set
```

Run the live pipeline (installs the `ml` extra):

```bash
uv sync --python 3.12 --extra ml --extra dev
uv run python scripts/phase1_demo.py --mode live --count 200
uv run python scripts/phase2_demo.py --mode live --data-dir data/ls_dr10
```

Offline demos and the export step:

```bash
PYTHONPATH=src python3 scripts/phase2_demo.py --mode synthetic
PYTHONPATH=src python3 scripts/phase4_verify.py --mode synthetic
PYTHONPATH=src python3 scripts/phase5_export.py \
  --data-dir data/ls_dr10 \
  --embeddings artifacts/phase2_live_embeddings.npz \
  --verifications artifacts/phase4_live_verifications.json \
  --heatmaps-dir artifacts/phase2_live_heatmaps \
  --output-dir artifacts/web_bundle
python -m sky_outlier.schema_check artifacts/web_bundle/catalog.json
```

Local viewer:

```bash
make serve-web
# http://127.0.0.1:8000/web/                                  (your exported artifacts/web_bundle)
# http://127.0.0.1:8000/web/index.html?bundle=http://127.0.0.1:8000/web/fixtures/bundle/catalog.json   (committed sample bundle)
```

`artifacts/` and downloaded datasets are ignored by Git. The browser test needs `uv sync --extra e2e` and `playwright install chromium`.

## Repository layout

```text
src/sky_outlier/   ingest, engine, index, cache, feedback, verify, export, schema_check
docs/              README screenshot, scaling roadmap
eval/              synthetic benchmark, index-scale benchmark, real_dr10/ control set
scripts/           demo and phase runners
tests/             offline tests, fixtures, Playwright smoke test
web/               static viewer (plus a small fixture bundle)
SPEC.md            data contracts, export schema, abstention rules
TROUBLESHOOTING.md bugs hit during development and their fixes
```

## Status

Version 1.1.0 covers the five phases, the persistent index, the embedding cache, weighted `crowded_field`, per-type HITL thresholds, CI validation of `catalog.json`, a browser test and the real DR10 benchmark. Still open: understanding why lenses fail, a live SIMBAD check, more independent edge and spike examples, and validation on expert-labelled data. License: MIT.
