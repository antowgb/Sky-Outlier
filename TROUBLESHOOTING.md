# Troubleshooting

## Ingestion and verification edge cases (fixed in 1.0.1)

- Reusing an `object_id` with new coordinates kept the old image under the new position. The raw FITS is now reused only when the recorded request matches.
- One HTTP 500 aborted the whole batch and left finished downloads out of the manifest. Failures are now listed in `IngestSummary.failures` and the batch goes on.
- Ingesting a subset dropped every other record from the manifest. Records are now merged.
- A SIMBAD or NED table with unexpected columns counted as zero matches, which could yield a false `uncatalogued`. It now counts as a failed query.
- A truncated embedding cache entry raised `BadZipFile`. It is now a cache miss.
- The sky view drew declination as depth, and selecting a cutout did not centre it.

## Unverified exports were shown as `uncatalogued`

The exporter previously assigned `uncatalogued` when a record had no verification result. In the current DR10 bundle, only the top 20 of 50 cutouts were queried, so this mislabeled the 30 unqueried records as if their catalogue searches had succeeded with no matches.

Missing verification results are now exported as `abstained` with reason `not_verified` (or `masked_pixels` when that existing condition applies). A regression test ensures unverified records cannot be presented as `uncatalogued`.

## NED VOTable column names use mixed case (`Dec`, `Phys Type`)

When NED returned matches while SIMBAD was down, parsing failed with `KeyError: 'DEC'` because NED VOTables name the declination column `Dec` (not `DEC`) and the object type `Type` or `Phys Type`.

Added a case-insensitive `_pick_column` helper in `src/sky_outlier/verify.py` for both SIMBAD and NED tables.

## SIMBAD mirrors were unreachable (404 / 504 / connection error)

Live verification hit `404 Not Found` on `simbad.cds.unistra.fr`, `504 Gateway Time-out` on `simbad.harvard.edu`, and a connection failure on `simbad.idia.ac.za`, putting all 20 candidates into `abstained` (`network_unavailable`) and retrying all three mirrors on every object.

`AstroqueryCatalogClient` now tries the official SIMBAD mirrors once per run via `_init_simbad_with_failover` and trips a circuit breaker if all mirrors are down. It still queries NED independently so confirmed NED matches return `catalogued`, while zero-match cones during a SIMBAD outage still abstain as `network_unavailable` instead of claiming `uncatalogued`.

## astroquery 0.4.12 returned network_unavailable on all 20 live cutouts

Running `scripts/phase4_verify.py --mode live` on 50 Legacy Surveys cutouts produced `abstained` (`network_unavailable`) for all 20 top candidates, with nothing printed to the terminal.

Three bugs caused this together:
1. Since `astroquery 0.4.8`, `Simbad.query_region` returns `ra` and `dec` in decimal degrees rather than sexagesimal `hourangle` strings, and uses lowercase `simbad.timeout` instead of `simbad.TIMEOUT`. Passing `unit=(u.hourangle, u.deg)` raised an exception on every matched row.
2. Creating a fresh `Simbad()` inside every `query_cone` call triggered redundant TAP `/capabilities` requests.
3. NED raises `RemoteServiceError("...No object found...")` on empty cones, and `crossmatch_top_anomalies` swallowed `CatalogQueryError` without logging it.

I added `_parse_catalog_ra_dec` to accept Astropy quantities, decimal degrees, and sexagesimal strings, initialized `Simbad()` and `Ned()` once per client instance, treated NED's empty-cone message as zero matches via `_is_ned_empty_error`, and added a `logger.warning` call on query failures. Regression tests for both helpers now live in `tests/test_verify.py`.

## Synthetic benchmark gave patch_top1_raw a 1.0 PR-AUC

In the first draft of `eval/benchmark.py`, raw patch k-NN already reached `1.0` PR-AUC, hiding the effect of HITL artifact suppression. We had only created 2 artifact families with 12 patches per image (`5 * 12 = 60` patches), so every holdout artifact had 48 close neighbors (`knn_k = 5`) and looked normal to k-NN.

Switching to 12 artifact families with 3 patches per image keeps external neighbors below `knn_k = 5`, letting unseen artifacts crowd the top 20 before HITL (`PR-AUC = 0.5219`) and drop cleanly after (`PR-AUC = 1.0000`).

## mypy and pytest could not agree on eval/benchmark.py

`mypy src tests scripts eval` failed with `Source file found twice under different module names: "benchmark" and "eval.benchmark"`, while `pytest` raised `ModuleNotFoundError: No module named 'eval'`.

Adding `eval/__init__.py`, setting `explicit_package_bases = true` and `mypy_path = "src:."` in `pyproject.toml`, and setting `pythonpath = ["src", "."]` for pytest resolved both.

## mypy --strict and ruff broke on optional lazy imports

Optional packages (`torch`, `faiss`, `astroquery`, `astropy`, `pyarrow`) are left out of `uv sync --extra dev` so CI stays fast. `mypy --strict` flagged those missing imports, and `ruff` rejected `Any` annotations (`ANN401`) on injected model and parser arguments.

Adding `[[tool.mypy.overrides]]` with `ignore_missing_imports = true` in `pyproject.toml` and replacing `Any` with narrow protocols (`_DINOv2Model`, `PatchExtractor`, `CatalogClient`) and `Callable` fixed both without weakening type checks.

## Missing data/ls_dr10/manifest.json on the first live verification run

Running `phase4_verify.py --mode live --data-dir data/ls_dr10` failed with `FileNotFoundError` because `artifacts/phase2_live_embeddings.npz` had been generated from `data/demo_synthetic` before running Phase 1 in live mode.

Running the three live commands against the same `--data-dir` in order (`phase1_demo.py --mode live`, `phase2_demo.py --mode live --data-dir data/ls_dr10`, then `phase4_verify.py --mode live --data-dir data/ls_dr10`) keeps the manifest and embeddings aligned.

## Real DR10 benchmark was near chance, and HITL looked useless

The first real run (232 cutouts) gave patch top-1% AUROC `0.59` and **no change at all** after HITL. Two distinct causes:
1. Real bright-star artifacts are diverse; cosine similarity between different stars' DINOv2 patches is far below `0.85`, so the single global threshold flagged only 3% of holdout artifacts. Untuned guessed per-type presets (`0.90` / `0.80`) were worse, so they were dropped. Thresholds are now calibrated **only** from labelled-normal patches in the `feedback_pool` (`calibrate_type_thresholds`), never from the holdout: 91% of holdout artifacts flagged, 1.9% of non-artifacts.
2. Even when flagged, the *score* barely moves. This was diagnosed afterwards: see the entry below on `match_dilation`.

Strong lenses score **below** chance (AUROC `0.39`): arcs are 1-3 arcsec, a patch is 7 arcsec at 0.5 arcsec/px. Patch size was the suspected cause, but zooming in did not help (see README, Known limits), so the cause is still unknown.

## DR10 cutout requests returned HTTP 500 outside the footprint

`ingest_catalog` raises on the first failing request, so one NED position outside DR10 (e.g. NGC 2207 at RA 94 deg, many random candidates, the galactic plane) aborted a 300-cutout build and lost the manifest. `eval/real_dr10/build_targets.py` now ingests each spec individually, tolerating `httpx.HTTPError`/`ValueError`, then re-assembles the manifest from the raw FITS cache. `ingest_catalog` itself is unchanged.

## SIMBAD TAP was unreachable, so labels come from NED

`simbad.cds.unistra.fr/simbad/sim-tap` returned 404 and the Harvard mirror timed out on 2026-12-26/27, so a systematic SIMBAD query for lens/merger object types was impossible. Positives were resolved by name through NED (`Ned.query_object`, whose Dec column is named `Dec`) from a curated list; NED positions and types are stored per target. A few entries were rejected by hand (name resolved to a supernova record, northern dec > 30 deg, duplicates such as NGC 4676 / Arp 242).

## `uv add --optional e2e playwright` rewrites the lockfile

`uv add` also re-resolved `uv.lock`; the change is intended (new `e2e` extra) but CI must run `uv sync --extra dev --extra e2e` and `playwright install --with-deps chromium`. The browser test skips itself when neither Playwright nor Chromium/Chrome is available.

## Re-ingesting a subset overwrote the DR10 manifest

`ingest_catalog` rewrites `manifest.json` for exactly the specs it receives. `eval/real_dr10/add_edges.py` first probed positions in the main cache, and the manifest dropped from 232 records to 1, so the next benchmark run found no cutouts.

The manifest is derived state: re-ingest all specs (the raw cache makes them hits) to rebuild it. Probes now run in a scratch cache (`data/real_dr10/edge_probe`), and the real cache is ingested once at the end. The rebuilt manifest reproduced the previous AUROC of 0.592.

## The HITL score penalty did not change AUROC on real data

Only 14% of holdout-star patches matched a prototype (17% of the top 3), so the top-1% score barely moved (0.269 to 0.266). Halos and bleeds are contiguous, but each patch alone falls under the type threshold. `MemoryBankConfig.match_dilation` now grows matched patches on the patch grid before the penalty. Radius 4 and 3 prototypes per artifact were selected by leave-one-source-out on the feedback pool (`eval/real_dr10/hitl_selection.py`), not on the holdout.
