"""Build ``targets.json``: NED-resolved lenses/mergers/galaxies, bright stars, random fields.

Stage 1 (``--resolve``): resolve curated names through NED (cached in data/real_dr10), add bright
stars and random-field candidates, and download every cutout through the idempotent ingest.
Stage 2 (same command): classify random candidates by *measured* masked fraction into
``random_field`` (clean, <2% masked), ``masked_edge`` artifacts (>15% masked) or discard, then
assign feedback_pool / eval_holdout (artifacts only enter the pool; seeded, stratified by type).

Footprint policy: only dec in [-27, 30] deg (DECam / DR10-south) so that every label shares the
same instrument and processing; northern BASS/MzLS fields are excluded to avoid an
instrument-vs-label confound.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from eval.real_dr10.targets import ArtifactKind, Group, Role, Target, TargetSet, save_targets
from sky_outlier.ingest import CutoutSpec, IngestConfig, ingest_catalog

DATA_DIR = Path("data/real_dr10")
SEED = 2026
DEC_RANGE = (-27.0, 30.0)
PIXSCALE = 0.5

CURATED: dict[str, list[str]] = {
    # Catalogued strong lenses (SLACS / CASTLES / classics). Resolved + typed by NED.
    "lens": [
        "Q2237+030", "Cosmic Horseshoe", "SDSS J0946+1006", "SDSS J1029+2623", "SDSS J0912+0029",
        "SDSS J2321-0939", "SDSS J1320+1644", "RX J1131-1231", "HE 0435-1223", "PG 1115+080",
        "B1422+231", "SDSS J0924+0219", "H1413+117", "MG J0414+0534", "SDSS J1627-0053",
        "SDSS J0029-0055", "SDSS J0959+0410", "SDSS J1403+0006", "SDSS J0252+0039",
        "SDSS J1251+2935", "SDSS J0216-0813", "SDSS J0330-0020", "SDSS J0822+2652",
        "SDSS J0935-0003", "SDSS J0936+0913", "SDSS J1020+1122", "SDSS J1112+0826",
        "SDSS J1142+1001", "SDSS J1204+0358", "SDSS J1218+0830", "SDSS J1250+0523",
        "SDSS J1451-0239", "SDSS J1531-0105", "HE 1104-1805", "HE 2149-2745",
        "SDSS J1335+0118", "SDSS J1138+0314",
    ],
    # Interacting / merging systems (Arp atlas and classic mergers).
    "merger": [
        "NGC 4038", "NGC 4676A", "Arp 220", "NGC 6240", "NGC 2623", "NGC 520", "NGC 7252",
        "Arp 272", "Arp 245", "Arp 256", "NGC 5331", "Arp 82", "NGC 1614", "NGC 7592",
        "NGC 2207", "NGC 4747", "IC 1623", "NGC 7714", "NGC 7469", "NGC 7679", "Arp 87",
        "NGC 5426", "NGC 5953", "NGC 3227", "Arp 107", "Arp 105", "NGC 4410",
    ],
    # Regular, undisturbed early/late-type galaxies of comparable apparent size.
    "normal_galaxy": [
        "NGC 3379", "NGC 3115", "NGC 4621", "NGC 4660", "NGC 3377", "NGC 4473", "NGC 4564",
        "NGC 628", "NGC 4651", "NGC 4725", "NGC 3351", "NGC 3368", "NGC 4192", "NGC 4216",
        "NGC 4429", "NGC 4526", "NGC 4570", "NGC 4636", "NGC 4697", "NGC 5813", "NGC 3607",
        "NGC 3608", "NGC 4382", "NGC 4406", "NGC 4472", "NGC 3338", "NGC 3521", "NGC 3627",
        "NGC 4254", "NGC 4303", "NGC 4321", "NGC 4536", "NGC 4569", "NGC 4579", "NGC 4594",
        "NGC 4689", "NGC 4698", "NGC 5248", "NGC 5364", "NGC 3184", "NGC 4457", "NGC 4477",
        "NGC 4503", "NGC 4550", "NGC 4552", "NGC 4694",
    ],
}  # fmt: skip

# Bright stars (V < ~4.5) in the DR10-south footprint: saturation, bleeds, spikes, ghosts.
BRIGHT_STARS: dict[str, tuple[float, float]] = {
    "regulus": (152.09296, 11.96721), "arcturus": (213.91530, 19.18241),
    "spica": (201.29825, -11.16132), "denebola": (177.26491, 14.57206),
    "vindemiatrix": (195.54415, 10.95915), "alphard": (141.89685, -8.65860),
    "zavijava": (177.67380, 1.76470), "algorab": (187.46606, -16.51512),
    "porrima": (190.41510, -1.44936), "zubenelgenubi": (222.71963, -16.04177),
    "zubeneschamali": (229.25172, -9.38292), "unukalhai": (236.06697, 6.42563),
    "alphecca": (233.67195, 26.71469), "sabik": (257.59422, -15.72491),
    "rasalhague": (263.73362, 12.56004), "kraz": (188.59679, -23.39676),
    "zaniah": (189.29760, -0.66680), "heze": (203.67330, -0.59580),
    "syrma": (214.00360, -6.00080), "chort": (168.56000, 15.42960),
    "zosma": (168.52710, 20.52360), "algieba": (154.99310, 19.84150),
    "adhafera": (154.17260, 23.41740), "rasalas": (148.19090, 26.00700),
}  # fmt: skip
STAR_OFFSET_ARCSEC = 40.0  # off-centre variant: halo and spikes cross the frame edge


def _resolve_ned(names: list[str], cache_path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    )
    missing = [n for n in names if n not in cache]
    if missing:
        from astroquery.ipac.ned import Ned

        Ned.TIMEOUT = 40
        for name in missing:
            try:
                row = Ned.query_object(name)[0]
            except Exception as exc:
                print(f"  NED unresolved {name!r}: {str(exc)[:60]}")
                continue
            cache[name] = {
                "ned_name": str(row["Object Name"]),
                "ra": float(row["RA"]),
                "dec": float(row["Dec"]),
                "phys_type": str(row["Phys Type"]),
            }
            time.sleep(0.4)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=1) + "\n", encoding="utf-8")
    return cache


def main() -> None:
    """Resolve, download, classify, split and write targets.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-random", type=int, default=140)
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    ned = _resolve_ned(
        [n for names in CURATED.values() for n in names], DATA_DIR / "ned_cache.json"
    )
    # Pending targets before role assignment: (id, group, ra, dec, source, ned_name, ned_type).
    pending: list[tuple[str, Group, float, float, str, str | None, str | None]] = []
    seen_ned: set[str] = set()
    for group, names in CURATED.items():
        for name in names:
            hit = ned.get(name)
            if hit is None or not DEC_RANGE[0] <= hit["dec"] <= DEC_RANGE[1]:
                continue
            if hit["ned_name"] in seen_ned:
                continue
            seen_ned.add(hit["ned_name"])
            slug = "".join(c if c.isalnum() else "-" for c in hit["ned_name"]).strip("-").lower()
            pending.append(
                (
                    f"{group.split('_')[0]}-{slug}",
                    group,  # type: ignore[arg-type]
                    hit["ra"],
                    hit["dec"],
                    f"NED object '{name}' (position + type from NED query_object)",
                    hit["ned_name"],
                    hit["phys_type"],
                )
            )
    for star, (ra, dec) in BRIGHT_STARS.items():
        pending.append(
            (f"star-{star}", "bright_star", ra, dec, "bright star, Hipparcos position", None, None)
        )
        d_dec = STAR_OFFSET_ARCSEC / 3600.0
        d_ra = d_dec / max(np.cos(np.radians(dec)), 1e-3)
        pending.append(
            (f"star-{star}-off", "bright_star", (ra + d_ra) % 360.0, dec + d_dec,
             "bright star, off-centre (+40\" RA/Dec)", None, None)
        )  # fmt: skip
    # Random candidate fields: uniform on the sphere in a wide DR10-south box (incl. edges/holes).
    sin_lo, sin_hi = np.sin(np.radians(-27.0)), np.sin(np.radians(30.0))
    for i in range(args.n_random):
        ra = float(rng.uniform(95.0, 290.0))
        dec = float(np.degrees(np.arcsin(rng.uniform(sin_lo, sin_hi))))
        pending.append(
            (f"cand-{i:03d}", "random_field", ra, dec, "seeded random sky position", None, None)
        )

    specs = [
        CutoutSpec(object_id=p[0], ra_deg=p[2], dec_deg=p[3], pixscale_arcsec=PIXSCALE)
        for p in pending
    ]
    ingest_cfg = IngestConfig(
        cache_dir=DATA_DIR / "cache", rate_limit_seconds=0.2, max_batch_size=500
    )
    good: list[CutoutSpec] = []
    for spec in specs:  # tolerate out-of-footprint positions (HTTP 500 / empty FITS)
        try:
            ingest_catalog([spec], ingest_cfg)
            good.append(spec)
        except (httpx.HTTPError, ValueError) as exc:
            print(f"  no DR10 data for {spec.object_id}: {str(exc)[:70]}")
    summary = ingest_catalog(good, ingest_cfg)  # re-assemble the manifest from the raw cache
    masked = {r.object_id: r.masked_fraction for r in summary.records}

    kept: list[
        tuple[str, Group, float, float, str, str | None, str | None, ArtifactKind | None]
    ] = []
    n_edge = 0
    n_random = 0
    for oid, group, ra, dec, src, ned_name, ned_type in pending:
        frac = masked.get(oid)
        if frac is None:
            continue  # download failed / out of footprint
        if oid.startswith("cand-"):
            if frac > 0.15 and n_edge < 16:
                n_edge += 1
                edge_src = f"random position, measured masked_fraction={frac:.2f}"
                kept.append(
                    (f"edge-{oid[5:]}", "masked_edge", ra, dec, edge_src, None, None, "masked_edge")
                )
            elif frac < 0.02 and n_random < 80:
                n_random += 1
                kept.append((f"field-{oid[5:]}", "random_field", ra, dec, src, None, None, None))
            continue
        if group == "bright_star":
            kept.append((oid, group, ra, dec, src, None, None, "diffraction_spike"))
        elif frac > 0.15:
            print(f"  dropping {oid}: masked_fraction={frac:.2f}")
        else:
            kept.append((oid, group, ra, dec, src, ned_name, ned_type, None))

    # Seeded, stratified split by *source object*: 40% of artifact sources (per type, at least 1)
    # form the feedback pool, plus 20% of normals/fields labelled normal. The centred and
    # off-centre variants of one star always share a role, so near-duplicates can never
    # straddle feedback_pool and eval_holdout.
    roles: dict[str, Role] = {}
    for kind in ("diffraction_spike", "masked_edge"):
        groups: dict[str, list[str]] = {}
        for entry in kept:
            if entry[7] == kind:
                groups.setdefault(entry[0].removesuffix("-off"), []).append(entry[0])
        keys = sorted(groups)
        order = rng.permutation(len(keys))
        n_pool = max(1, round(0.4 * len(keys))) if keys else 0
        for rank, pos in enumerate(order):
            for oid in groups[keys[pos]]:
                roles[oid] = "feedback_pool" if rank < n_pool else "eval_holdout"

    # Labelled-normal feedback examples (calibrate per-type thresholds without touching holdout):
    # 20% of normal galaxies and of random fields, seeded; never anomalies.
    for grp in ("normal_galaxy", "random_field"):
        ids = sorted(k[0] for k in kept if k[1] == grp)
        order = rng.permutation(len(ids))
        for pos in order[: round(0.2 * len(ids))]:
            roles[ids[pos]] = "feedback_pool"

    targets = [
        Target(
            object_id=oid, group=group, ra_deg=ra % 360.0, dec_deg=dec,
            role=roles.get(oid, "eval_holdout"), artifact_type=art, source=src,
            ned_name=ned_name, ned_phys_type=ned_type,
        )
        for oid, group, ra, dec, src, ned_name, ned_type, art in kept
    ]  # fmt: skip
    target_set = TargetSet(
        pixscale_arcsec=PIXSCALE,
        seed=SEED,
        generated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        notes="Footprint dec in [-27, 30] (DECam only). Labels are catalogue-level (NED).",
        targets=tuple(targets),
    )
    path = save_targets(target_set)
    counts: dict[str, int] = {}
    for t in targets:
        counts[f"{t.group}/{t.role}"] = counts.get(f"{t.group}/{t.role}", 0) + 1
    print(json.dumps(counts, indent=1))
    print(f"Wrote {path} ({len(targets)} targets)")


if __name__ == "__main__":
    main()
