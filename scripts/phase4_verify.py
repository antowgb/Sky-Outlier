"""Phase 4 demo CLI: capped SIMBAD/NED cross-matching with abstention and disk cache."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from sky_outlier.engine import EngineConfig, load_embeddings, score_patch_embeddings
from sky_outlier.feedback import (
    AdjustedScore,
    MemoryBankConfig,
    rescore_with_feedback,
)
from sky_outlier.ingest import load_manifest
from sky_outlier.verify import (
    ALL_SOURCES,
    CatalogMatch,
    CatalogQueryError,
    ConeSearch,
    VerificationConfig,
    crossmatch_top_anomalies,
    save_verification_results,
)


class _MockSyntheticCatalogClient:
    """Offline deterministic catalog client exercising all Phase 4 outcomes."""

    def __init__(self) -> None:
        self.calls = 0

    def query_cone(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_arcsec: float,
    ) -> ConeSearch:
        matches = self._matches(ra_deg, dec_deg, radius_arcsec)
        return ConeSearch(matches=tuple(matches), verified_sources=ALL_SOURCES)

    def _matches(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> list[CatalogMatch]:
        self.calls += 1
        bucket = round(ra_deg * 20.0) % 4
        if bucket == 0:
            return [
                CatalogMatch(
                    catalog="SIMBAD",
                    identifier=f"SDSS J{ra_deg:.2f}{dec_deg:+.2f}",
                    object_type="Galaxy",
                    separation_arcsec=min(1.4, radius_arcsec),
                )
            ]
        if bucket == 1:
            return []
        if bucket == 2:
            return [
                CatalogMatch(
                    catalog="SIMBAD",
                    identifier=f"CROWD-{idx}",
                    object_type="Star",
                    separation_arcsec=0.5 + idx * 0.4,
                )
                for idx in range(4)
            ]
        raise CatalogQueryError("Simulated SIMBAD timeout for demo.")


def main() -> None:
    """Run Phase 4 cross-matching in synthetic offline mode or live astroquery mode."""
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Sky Outlier Phase 4 verification CLI.")
    parser.add_argument(
        "--mode",
        choices=("synthetic", "live"),
        default="synthetic",
        help="Use offline mock catalog or query live SIMBAD/NED via astroquery.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Phase 1 cache directory containing manifest.json.",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=None,
        help="Optional Phase 2 embeddings .npz for ranking candidates.",
    )
    parser.add_argument(
        "--bank",
        type=Path,
        default=None,
        help="Optional Phase 3 artifact memory bank .npz for HITL abstention.",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Cap on candidates to verify.")
    args = parser.parse_args()

    if args.mode == "synthetic":
        data_dir = args.data_dir or Path("data/demo_synthetic")
        cache_path = Path("artifacts/phase4_synthetic_cache.json")
        if cache_path.exists():
            cache_path.unlink()
        output_path = Path("artifacts/phase4_verifications.json")
        manifest = load_manifest(data_dir / "manifest.json")
        if manifest is None:
            raise FileNotFoundError(
                f"Missing manifest in {data_dir}. Run scripts/phase1_demo.py --mode synthetic."
            )
        config = VerificationConfig(
            top_k=args.top_k,
            rate_limit_seconds=0.0,
            max_masked_fraction=0.075,
            cache_path=cache_path,
        )
        client = _MockSyntheticCatalogClient()
        crossmatch_top_anomalies(manifest.records, config, client=client)
        calls_run1 = client.calls
        run2 = crossmatch_top_anomalies(manifest.records, config, client=client)
        calls_run2 = client.calls - calls_run1
        save_verification_results(run2, output_path)
        print(
            f"[Phase 4 | mode=synthetic] candidates={len(run2)} "
            f"network_calls_run1={calls_run1} network_calls_run2={calls_run2}"
        )
        results = run2
    else:
        data_dir = args.data_dir or Path("data/ls_dr10")
        manifest = load_manifest(data_dir / "manifest.json")
        if manifest is None:
            raise FileNotFoundError(f"Missing manifest in {data_dir}.")
        adjusted_scores: list[AdjustedScore] | None = None
        if args.embeddings is not None:
            bundle = load_embeddings(args.embeddings)
            raw_results = score_patch_embeddings(bundle, EngineConfig())
            if args.bank is not None:
                adjusted_scores = rescore_with_feedback(
                    raw_results, args.bank, MemoryBankConfig(), bundle=bundle
                )
            else:
                adjusted_scores = [
                    AdjustedScore(
                        object_id=item.object_id,
                        raw_score=item.image_score,
                        adjusted_score=item.image_score,
                        suppressed_by_artifact=False,
                    )
                    for item in raw_results
                ]

        config = VerificationConfig(
            top_k=args.top_k,
            cache_path=data_dir / "verify_cache.json",
        )
        results = crossmatch_top_anomalies(
            manifest.records,
            config,
            adjusted_scores=adjusted_scores,
        )
        output_path = Path("artifacts/phase4_live_verifications.json")
        save_verification_results(results, output_path)

    print("| Object ID | Status | Reason | Matches | Cached |")
    print("| :--- | :--- | :--- | ---: | :--- |")
    for item in results:
        print(
            f"| {item.object_id} | {item.status} | {item.abstention_reason or '-'} | "
            f"{len(item.matches)} | {item.from_cache} |"
        )
    print(f"Verification results written to {output_path}")


if __name__ == "__main__":
    main()
