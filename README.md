# sky-outlier

sky-outlier ranks Legacy Surveys DR10 cutouts by how unusual they look, on a CPU, with a frozen DINOv2 model and no fine-tuning.
Each cutout is scored patch by patch, so a small oddity is not averaged away by the rest of the image.
The top candidates are cross-matched against SIMBAD and NED, and the tool abstains whenever the match is unreliable.

Current version: 1.1.0. Tests run offline. Downloading cutouts and querying SIMBAD or NED needs network access. Inference runs locally.

![Web viewer: 3D projection of the DINOv2 embeddings, ranked list, and the input and patch heatmap of the top cutout](docs/web-ui.webp)

*The local viewer on 50 DR10 cutouts: PCA of the DINOv2 embeddings, ranking by top-1% patch score, and the heatmap of the top candidate (here abstained because the field is crowded). Images: [Legacy Surveys](https://www.legacysurvey.org/) DR10.*

## What it does

Global image embeddings dilute anomalies that fill less than 5% of a cutout. The engine keeps the 256 patch tokens of each cutout (`dinov2_vits14`, 224 px), indexes them with `faiss-cpu`, and scores each image by the mean of its top 1% most isolated patches against patches from other images. A small human-in-the-loop (HITL) memory bank stores a few labelled artifacts (diffraction spikes, masked borders) which lowers the score of look-alikes and marks them for abstention. It needs labelled artifacts and a few normals (the figures below use 47 cutouts), and no training.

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

**Read this first: the benchmark and `sky-outlier run` do not use the same image scale.** The benchmark cutouts are 0.5 arcsec per pixel (112 arcsec fields), while `run` downloads 0.262 arcsec per pixel (59 arcsec fields). On the same holdout without artifacts, patch top-1% scoring gives:

| Measure | 0.5 arcsec/px (benchmark) | 0.262 arcsec/px (scale of `run`) |
| :--- | ---: | ---: |
| AUROC, lenses and mergers | 0.592 | 0.568 |
| Precision@20 (chance: 0.37) | 0.65 | 0.50 |
| AUROC, mergers only | 0.875 | 0.884 |
| AUROC, lenses only | 0.391 | 0.344 |

The `[CLS]` baseline and the HITL step were not measured at 0.262, and `run` ranks your cutouts against each other, not against this holdout. Everything below is at 0.5 arcsec per pixel.

The control set is in `eval/real_dr10/`: 240 DR10 cutouts (112 arcsec fields, DECam only). The holdout has 193 cutouts: 34 catalogued strong lenses and 24 interacting or merging systems (the 58 positives), 100 normal galaxies and random fields, and 35 real artifacts (bright-star halos and spikes, plus 7 footprint-edge cutouts). Anomalies never enter the feedback pool. Labels come from NED names and types and were not checked by eye. Details are in [`eval/real_dr10/README.md`](./eval/real_dr10/README.md).

AUROC with a 95% bootstrap interval, positives (lenses and mergers) against the rest of the holdout:

| Method | No artifacts (n=158) | Artifacts as negatives (n=193) | PR-AUC, P@20 (no artifacts) |
| :--- | :--- | :--- | :--- |
| Global `[CLS]` baseline | 0.525 [0.43, 0.63] | 0.462 [0.38, 0.56] | 0.404, 0.40 |
| Patch top-1% | 0.592 [0.50, 0.69] | 0.528 [0.45, 0.62] | 0.516, 0.65 |
| Patch top-1% + HITL, calibrated, dilation 4 | 0.591 [0.50, 0.69] | 0.604 [0.52, 0.69] | 0.508, 0.65 |

The gain of patch scoring over `[CLS]` (0.592 against 0.525) is not established: the intervals overlap widely. By class, without artifacts: mergers 0.875 (patch) against 0.844 (`[CLS]`), so the global embedding already does almost as well there, and part of both results is a size and brightness effect, since mergers are large nearby systems. Lenses are at 0.391 against 0.300, both below chance.

What the HITL step does: with one similarity threshold of 0.85, 3% of holdout artifacts are flagged. With thresholds calibrated per artifact type on labelled normals from the pool, 91% are flagged and 1.9% of non-artifacts are. Matching only single patches barely changed the image score, because on stars only 14% of patches matched a prototype. Growing each match by 4 patches on the patch grid (`match_dilation`) fixes that. The radius and the number of prototypes were chosen by leave-one-source-out on the feedback pool only. The holdout has 35 artifacts, 28 of them star variants, so treat the 0.528 to 0.604 gain as indicative.

CPU budget on a Ryzen 7, no GPU:

| Measure | Result | Budget |
| :--- | :--- | :--- |
| One cutout end to end (load, DINOv2 batch of 1, index scoring), 30 samples | p50 92.5 ms, p95 112 ms | p95 under 150 ms |
| Peak RSS, real corpus | 0.96 GiB | under 2.5 GiB |
| Synthetic index, 6,000 cutouts (1.55 M vectors, IVF-SQ8), scoring only | p50 60 ms, p95 66 ms, Peak RSS 1.50 GiB | under 2.5 GiB |

IVF-SQ8 against exact `IndexFlatIP`, on 236,544 real patch vectors: recall@5 is 0.968 at `nprobe=16` (0.976 at 64), and the image ranking is almost identical (Spearman 0.9998). The index only switches to IVF-SQ8 above 500,000 vectors.

### Catalogue verification

On the live DR10 cache of 50 cutouts, the top 20 were cross-matched with the current weighted `crowded_field` rule: 8 catalogued, 12 abstained (10 crowded fields, 2 network failures). SIMBAD was unavailable during this run, so it used NED only. The other 30 cutouts were not queried and are exported as `abstained` with reason `not_verified`. No cutout came out as `uncatalogued`.

## Known limits

- Strong lenses are not detected. AUROC is 0.34 to 0.42 at every scale I tried, below chance, and I do not know why. Lens arcs are 1 to 3 arcsec and a DINOv2 patch covers about 7 arcsec at 0.5 arcsec per pixel, but zooming to the native 0.262 arcsec per pixel and a 50% central crop did not help.
- Multi-scale scoring is not used. A single view costs 93 to 101 ms (p50), and combining two or three scales gives a p95 of 248 to 383 ms, over the 150 ms budget. `EngineConfig.center_crop_fraction` exists and defaults to 1.0.
- The DR10 coadds are cosmic-ray cleaned, so the control set has no real cosmic rays. Only 11 real footprint-edge cutouts exist, from a few coverage boundaries, so that artifact type is barely tested.
- SIMBAD was unreachable at the last live runs (the unistra mirror returned 404, the harvard mirror timed out). Verification used NED only, the SIMBAD half of the rule has not been checked live, and while it stays down no cutout can come out `uncatalogued`.
- The crowded-field weights are heuristics and have not been calibrated against labelled data.
- With 58 positives, AUROC differences below about 0.05 to 0.08 are within noise. Labels are catalogue-level.
- This is a control set, not a survey. Nothing here supports a discovery claim, and every candidate needs an expert look.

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
docs/              README screenshot
eval/              synthetic benchmark, index-scale benchmark, real_dr10/ control set
scripts/           demo and phase runners
tests/             offline tests, fixtures, Playwright smoke test
web/               static viewer (plus a small fixture bundle)
SPEC.md            data contracts, export schema, abstention rules
TROUBLESHOOTING.md bugs hit during development and their fixes
```

## Status

Version 1.1.0 covers the five phases, the persistent index, the embedding cache, weighted `crowded_field`, per-type HITL thresholds, CI validation of `catalog.json`, a browser test and the real DR10 benchmark. Still open: understanding why lenses fail, a live SIMBAD check, more independent edge and spike examples, and validation on expert-labelled data. License: MIT.
