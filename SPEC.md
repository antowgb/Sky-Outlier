# `SPEC.md`, Data Contracts & Technical Specification

This document formalizes the input/output data contracts, evaluation targets, and abstention rules for `sky-outlier`. Any breaking schema change increments `schema_version`.

---

## 1. Input Contract (`Phase 1`, `ingest.py`)

### 1.1 Ingestion Request (`CutoutSpec`)
| Field | Type | Constraint | Description |
| :--- | :--- | :--- | :--- |
| `object_id` | `str` | Non-empty, `^[A-Za-z0-9._-]+$` | Stable object or tile identifier |
| `ra_deg` | `float` | `0.0 <= ra_deg < 360.0` | Right Ascension (ICRS, degrees) |
| `dec_deg` | `float` | `-90.0 <= dec_deg <= 90.0` | Declination (ICRS, degrees) |
| `survey` | `str` | Non-empty, default `"ls-dr10"` | Public archive source (e.g., Legacy Surveys DR10) |
| `pixscale_arcsec` | `float` | `0.0 < pixscale_arcsec <= 10.0` (default `0.262`) | Angular pixel scale (arcsec/pixel) |
| `size_px` | `int` | `> 0` and multiple of `14` (default `224`) | Square dimension compatible with DINOv2 patch grid (16x16 patches) |

### 1.2 Local Record & Manifest (`CutoutRecord`, `CatalogManifest`)
Each ingested cutout produces a validated `CutoutRecord`:
- `raw_sha256` (`^[0-9a-f]{64}$`): SHA-256 digest of the cached raw FITS file (`raw_path`).
- `sha256` (`^[0-9a-f]{64}$`): SHA-256 digest of the preprocessed 8-bit PNG (`cache_path`).
- `masked_fraction` (`0.0 <= masked_fraction <= 1.0`): fraction of non-finite (`NaN`/`Inf`) or zero-masked pixels in the raw FITS cutout.
- `preprocess_version` (default `"v1"`): deterministic preprocessing version tag.

All records are persisted atomically in `<cache_dir>/manifest.json` (`CatalogManifest`) with a deterministic `manifest_sha256` computed over the canonical JSON serialization sorted by `object_id`.
- **Idempotency**: if an entry matches the requested `CutoutSpec` + `preprocess_version` and both `raw_path` and `cache_path` match their recorded SHA-256 digests, no HTTP request or image reprocessing is performed. If only `raw_path` is valid, preprocessing is re-run locally without re-downloading.
- **Changed request**: a cached raw FITS is reused only if the recorded `ra_deg`, `dec_deg`, `survey`, `pixscale_arcsec` and `size_px` all match the request; otherwise it is downloaded again.
- **Partial failure**: a cutout that cannot be downloaded or decoded is reported in `IngestSummary.failures` and the batch goes on; the error is raised only when no cutout succeeds.
- **Manifest merge**: records outside the current batch are kept. To start from a clean manifest, use a new `cache_dir`.
- **Bounded batch**: `max_batch_size` (default `256`, hard cap `500`) bounds every run to stay within local CPU/RAM budgets.
- **Deterministic preprocessing (`preprocess_version = "v1"`)**: sky background median subtraction, MAD noise scaling, Lupton-style `asinh` stretch (`softening = 10.0`, `clip_percentile = 99.8`), and bicubic resize to `224x224` RGB PNG.

---

## 2. Engine & HITL Contract (`Phases 2–3`, `engine.py`, `feedback.py`)

- **Frozen backbone**: `dinov2_vits14` in CPU inference mode (`torch.inference_mode()`), zero fine-tuning.
- **Granularity & persistence**: L2-normalized patch tokens `(N, 256, 384)` and `[CLS]` tokens `(N, 384)` saved together atomically in an `.npz` archive (`object_ids`, `image_paths`, `patch_embeddings`, `cls_embeddings`, `grid_size`, `backbone_name`).
- **Indexing & scoring**: `faiss-cpu` (`IndexFlatIP` on normalized vectors; exact `numpy` fallback when `faiss` is absent) with `knn_k = 5` and **leave-one-image-out** self-exclusion (`neighbor_image_id != query_image_id`). Patch score = mean cosine distance `1 - cos_sim` to the `k` external nearest neighbors. Image score = mean of the **top 1% patches** (`ceil(256 * 0.01) = 3` patches).
- **Persistent incremental reference index (`index.py`)**: the reference corpus is separated from the current batch. `PatchIndex` is saved to / loaded from a directory (`index.faiss` or `vectors.npy` + `meta.json`), keyed by cutout `sha256` (fallback `object_id`). `add_bundle` appends **only unseen keys** (no recomputation, no re-add); `score_against_index` applies the same leave-one-image-out rule against the persistent corpus. Index kinds: `flat` (`IndexFlatIP`, default for small corpora and unit tests), `ivf_flat`, `ivf_sq8` (`IndexIVFScalarQuantizer`, 8-bit codes) and `auto` (flat until `scalable_threshold = 500,000` patches, then upgraded in place to `ivf_sq8`, `nlist ~ 4*sqrt(N)`, `nprobe = 16`). Without FAISS the exact numpy backend is used and never upgraded. IVF kinds are approximate; flat remains exact.
- **Typed embedding cache (`cache.py`)**: `<root>/<backbone>/<sha[:2]>/<sha256>.npz` with a typed header (`schema_version`, backbone, image/patch size, `preprocess_version`, shape). Stale, corrupt or non-finite entries are treated as misses.
- **Early masked rejection (`engine.extract_records_with_cache`)**: cutouts with `masked_fraction > 0.15` are rejected **before** any DINOv2 inference (they are still exported as `abstained / masked_pixels`, never `uncatalogued`).
- **Explainability**: spatial `16x16` anomaly heatmap upsampled bilinearly to `224x224` and overlaid onto the cutout.
- **Human-in-the-loop (HITL)**:
  - The user labels 10–20 examples (`artifact`, `interesting`, `normal`).
  - Artifact embeddings populate a lightweight vector memory bank.
  - Any candidate whose cosine similarity to an artifact prototype exceeds `similarity_threshold` (`0.85`) receives a deterministic penalty (`artifact_penalty_weight = 0.75`) without retraining.
  - **Per-type thresholds**: `FeedbackEntry.artifact_type` (`masked_edge`, `diffraction_spike`, `cosmic_ray`, `other`) is stored per prototype; `MemoryBankConfig.artifact_type_thresholds` overrides the global threshold for that type (prototypes with no type use `similarity_threshold`). `AdjustedScore` exposes `artifact_match` and `matched_artifact_type`; Phase 4 abstains with `artifact_bank_match` on `suppressed_by_artifact or artifact_match`. Legacy banks (no `prototype_types`) still load.

---

## 3. Astronomical Verification Contract (`Phase 4`, `verify.py`)

- **Hard cap**: `astroquery` cross-matching (SIMBAD / NED) runs only on the `top_k` anomalies (default `50`), with `rate_limit_seconds >= 0.5` and a local disk cache.
- **Trinary status (`VerificationStatus`)**:
  - `catalogued`: at least one known counterpart found within `search_radius_arcsec` (`5.0"`).
  - `uncatalogued`: SIMBAD/NED query succeeded, zero counterparts found within the search radius, and no abstention rule triggered.
  - `abstained`: the system refuses to make a claim (see Section 4).

---

6. **Peak not worth querying (`peak_masked`, `peak_near_edge`)**: in `sky-outlier run`, more than 15% of the pixels within the search radius of the heatmap peak are masked, or that cone leaves the cutout. No query is made.
7. **Peak without signal (`low_snr_peak`)**: in `sky-outlier run`, nothing within the search radius reaches `SNR >= 5`. The raw bands are averaged and smoothed to about 1.3 arcsec; the background and its MAD scatter come from an annulus of 1 to 2.5 search radii. This also abstains on smooth, extended light (the outskirts of a galaxy), which has little contrast against its own annulus, so the cross-match covers compact peaks only, not tidal tails, bridges or other extended structures. No query is made. Known limit: a bright diffraction spike passes this test and is caught only by the artifact memory bank (label it `Artifact`).

A catalogue response that holds rows but cannot be read (missing identifier or position column, unparsable value) counts as a failed query, not as zero matches.

---

## 4. Abstention Rules (Mandatory)

A candidate **must** be assigned `abstained` (with an explicit `abstention_reason`) rather than `uncatalogued` if any of the following conditions holds:
1. **Degraded image (`masked_pixels`)**: fraction of masked, zero, or `NaN` pixels exceeds `15%` (`max_masked_fraction = 0.15`).
2. **Known optical artifact (`artifact_bank_match`)**: cosine similarity to the artifact memory bank exceeds `similarity_threshold` (`0.85`).
3. **Catalogue coverage (`network_unavailable`, `partial_catalog_coverage`)**: a counterpart found by either catalogue is enough to classify (`catalogued` or `crowded_field`), but an absence needs both. A network outage must **never** produce a false `uncatalogued` label.

| SIMBAD | NED | Counterpart found | Outcome |
| :--- | :--- | :--- | :--- |
| replied | replied | yes | `catalogued` or `crowded_field` |
| replied | replied | no | `uncatalogued` |
| one of the two replied | | yes | `catalogued` or `crowded_field`, with that one source in `verified_sources` |
| one of the two replied | | no | `abstained`, `partial_catalog_coverage` |
| failed | failed | none | `abstained`, `network_unavailable` |

A response that cannot be read counts as a failure. Only complete answers are cached, so a missing catalogue is asked again on the next run.
4. **Field confusion (`crowded_field`)**: more than 3 catalog counterparts within `search_radius_arcsec` **and** a weighted effective count above `crowded_weight_threshold` (default `1.5`). Each counterpart weighs `w = 1 / (1 + (sep / 3")^2) x type_weight`, with `sep` the Haversine separation and `type_weight` = `1.0` galaxy-like, `0.6` stars, `0.4` single-band survey sources (IR/radio/UV/X-ray), `0.75` unknown. The raw count gate is kept, so weighting can only remove abstentions (a host plus faint edge-of-cone sources is `catalogued`); it can never turn a failed or ambiguous query into `uncatalogued`. The score is stored in `VerificationResult.crowding_score`. The weights are heuristics, not calibrated on labelled data.
5. **Not queried (`not_verified`)**: the candidate has no verification result, for example because it fell outside the `top_k` cap. It must remain an abstention, not an `uncatalogued` result.

---

## 5. Local Static Viewer Export Contract (`Phase 5`, `export.py`)

The local static viewer consumes a frozen bundle containing `catalog.json` (and optionally `catalog.parquet`) plus WebP thumbnails (`224x224`, quality `82`). The bundle is generated under `artifacts/web_bundle/` by default and is ignored by Git.

Records without a corresponding verification result are exported as `abstained` with `abstention_reason = "not_verified"` (unless the image already requires the `masked_pixels` abstention). They must not be presented as `uncatalogued`.

### 5.1 Size Budget
- Target for `catalog.json`: `< 500 KB` (gzipped).
- Target for WebP thumbnails: `< 15 KB` per cutout. This is not enforced by the exporter; the current 50-cutout DR10 bundle has a maximum WebP size of about `38.41 KB`.

### 5.2 JSON Schema (`schema_version = "1.3.0"`; `1.0.0`, `1.1.0` and `1.2.0` still accepted by the validator)
```json
{
  "schema_version": "1.3.0",
  "generated_at": "2026-12-24T20:00:00Z",
  "survey": "ls-dr10",
  "backbone": "dinov2_vits14",
  "items": [
    {
      "object_id": "ls-dr10-001",
      "ra_deg": 150.1191667,
      "dec_deg": 2.2058333,
      "raw_score": 0.842,
      "adjusted_score": 0.842,
      "status": "uncatalogued",
      "abstention_reason": null,
      "verified": true,
      "top_match": null,
      "coords_3d": [-0.8664, 0.4978, 0.0385],
      "embedding_3d": [0.412, -0.185, 0.629],
      "thumbnail_webp": "thumbnails/ls-dr10-001.webp",
      "heatmap_webp": "heatmaps/ls-dr10-001.webp",
      "ra_center": 150.1191667,
      "dec_center": 2.2058333,
      "ra_peak": 150.1178,
      "dec_peak": 2.2071,
      "peak_xy": [0.59375, 0.59375],
      "peak_snr": 12.4,
      "feedback_label": null,
      "verified_sources": ["simbad", "ned"]
    }
  ]
}
```
- `coords_3d`: unit vector `[x, y, z]` on the celestial sphere (`x = cos(dec)cos(ra)`, `y = cos(dec)sin(ra)`, `z = sin(dec)`).
- `embedding_3d`: optional 3D PCA projection (`[-1, 1]^3`) of the cutout embeddings when an `EmbeddingBundle` is supplied, or `null`.
- `ra_center` / `dec_center` (since `1.2.0`) repeat `ra_deg` / `dec_deg`.
- `ra_peak` / `dec_peak` / `peak_xy` / `peak_snr`: sky position, image fraction (`x`, `y` from the top left) and signal-to-noise ratio of the highest-scoring patch after the artifact penalty, or `null`. `sky-outlier run` queries the catalogues there; `phase4_verify.py` queries the centre and exports no peak.
- `feedback_label`: the label applied in this run, or `null`.
- `verified_sources` (since `1.3.0`): the catalogues that replied, among `simbad` and `ned`; empty when none was asked or none replied.
- `verified` (since `1.1.0`): `true` only when the catalogue answer settled the status (`catalogued` or `uncatalogued`). `status = "uncatalogued"` is valid **only** with `verified = true`; `abstained` entries are never `verified`.
- `status = "uncatalogued"` is valid only after both SIMBAD and NED replied and found no counterpart; it does not confirm a scientific discovery.

### 5.3 CI validation (`python -m sky_outlier.schema_check <catalog.json>`)
Rejects `NaN` / `Infinity` literals, non-finite or out-of-range numbers, non-unit `coords_3d`, `embedding_3d` outside `[-1, 1]`, duplicate ids, `catalogued` without `top_match`, `abstained` without a reason, **any `uncatalogued` without `verified = true`** or, since `1.3.0`, without both sources, `catalogued` without any source, and missing thumbnail/heatmap files. CI runs it on `web/fixtures/bundle/catalog.json` and runs a Playwright browser test against an exported bundle.

---

## 6. Target Evaluation Metrics (`eval/`)

Reproducible benchmark comparing **Patch top-1% (+ HITL)** against the **Global `[CLS]` baseline**:

| Category | Metric | Minimum Target |
| :--- | :--- | :--- |
| Detection (pre-HITL) | `PR-AUC` & `AUROC` | Measurable positive gain over `[CLS]` baseline |
| HITL filtering (10–20 labels) | `Precision@20` | Clear improvement after artifact penalty |
| CPU latency (Ryzen 7 7735U) | Inference + scoring latency | `< 150 ms / cutout` (p95) on a 256-cutout batch |
| Memory footprint | Peak RSS RAM | `< 2.5 GiB` |

Two protocols exist and must be reported separately:
- **Synthetic** (`eval/benchmark.py`, `--mode index-scale`): constructed vectors; synthetic detection scores are not evidence of discovery performance. The phase3 `p95_ms` is an estimate (`1.15 x p50`); index-scale latency is measured per single-cutout query.
- **Real DR10 control set** (`eval/real_dr10/`, `--mode real-dr10`): 240 real cutouts, strict `feedback_pool` / `eval_holdout` split (anomalies never in the pool), NED-based labels, bootstrap CIs. Result: patch top-1% AUROC `0.592` vs `0.525` (`[CLS]`) on lens+merger vs normals; the "measurable positive gain over `[CLS]`" target is met only within overlapping confidence intervals, and holds for mergers (`0.875`) but not strong lenses (`0.391`). HITL on real data: with calibrated per-type thresholds 91% of holdout artifacts are flagged for abstention (3% with the single `0.85` threshold). The score penalty only helps ranking once matches are grown on the patch grid (`match_dilation=4`, chosen on the pool only): AUROC with artifacts as negatives goes from `0.528` to `0.604`, while the artifact-free AUROC stays at `0.59`. The holdout has 35 artifacts, so the gain is indicative.
- **Budgets (Ryzen 7 CPU)**: index-scale Peak RSS `1.50 GiB` for 1.55 M patch vectors (`< 2.5 GiB` met); per-cutout scoring p95 `66 ms` and single-view end-to-end p95 `112 ms` (each `< 150 ms`).
