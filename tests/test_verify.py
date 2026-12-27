"""Offline unit tests for Phase 4 SIMBAD/NED cross-matching, caching, and abstention."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from sky_outlier.feedback import AdjustedScore
from sky_outlier.ingest import CutoutRecord
from sky_outlier.verify import (
    ALL_SOURCES,
    AstroqueryCatalogClient,
    CatalogMatch,
    CatalogQueryError,
    ConeSearch,
    VerificationConfig,
    _finalize_catalog_matches,
    _init_simbad_with_failover,
    _is_ned_empty_error,
    _parse_catalog_ra_dec,
    _pick_column,
    angular_separation_arcsec,
    crossmatch_top_anomalies,
    load_verification_results,
    save_verification_results,
)

_DUMMY_SHA = "0" * 64


def _make_record(
    object_id: str,
    *,
    ra_deg: float = 150.0,
    dec_deg: float = 2.0,
    masked_fraction: float = 0.0,
) -> CutoutRecord:
    return CutoutRecord(
        object_id=object_id,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        survey="ls-dr10",
        pixscale_arcsec=0.262,
        size_px=224,
        raw_sha256=_DUMMY_SHA,
        sha256=_DUMMY_SHA,
        raw_path=Path(f"data/raw/{object_id}.fits"),
        cache_path=Path(f"data/processed/{object_id}.png"),
        masked_fraction=masked_fraction,
    )


class _StubCatalogClient:
    """Offline mock client keyed by object RA coordinate."""

    def __init__(self, responses: dict[float, list[CatalogMatch] | ConeSearch | Exception]) -> None:
        self._responses = responses
        self.calls: list[float] = []

    def query_cone(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_arcsec: float,
    ) -> ConeSearch:
        del dec_deg, radius_arcsec
        self.calls.append(ra_deg)
        outcome = self._responses[ra_deg]
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, ConeSearch):
            return outcome
        return _full(outcome)


def _full(matches: list[CatalogMatch]) -> ConeSearch:
    return ConeSearch(matches=tuple(matches), verified_sources=ALL_SOURCES)


def test_angular_separation_arcsec_handles_wrap_and_poles() -> None:
    """Verify Haversine separation handles RA=0/360 wrap-around and cos(dec) scaling."""
    assert angular_separation_arcsec(150.0, 2.0, 150.0, 2.0) == pytest.approx(0.0, abs=1e-9)
    assert angular_separation_arcsec(150.0, 0.0, 150.0, 1.0) == pytest.approx(3600.0, abs=1e-4)
    # 0.02 deg across RA=359.99 -> 0.01 at the equator = 72.0 arcsec.
    assert angular_separation_arcsec(359.99, 0.0, 0.01, 0.0) == pytest.approx(72.0, abs=1e-3)
    # At Dec=60 deg, cos(60)=0.5 -> 0.02 deg in RA = 36.0 arcsec.
    assert angular_separation_arcsec(359.99, 60.0, 0.01, 60.0) == pytest.approx(36.0, abs=1e-3)


def test_local_abstention_short_circuits_without_network_calls() -> None:
    """Abstain locally for masked cutouts and HITL-flagged artifacts with zero client calls."""
    masked = _make_record("masked-obj", ra_deg=10.0, masked_fraction=0.20)
    artifact = _make_record("art-obj", ra_deg=20.0, masked_fraction=0.0)
    scores = [
        AdjustedScore(
            object_id="masked-obj",
            raw_score=0.9,
            adjusted_score=0.9,
            suppressed_by_artifact=False,
        ),
        AdjustedScore(
            object_id="art-obj",
            raw_score=0.8,
            adjusted_score=0.2,
            suppressed_by_artifact=True,
            max_artifact_similarity=0.92,
        ),
    ]
    client = _StubCatalogClient({})
    config = VerificationConfig(rate_limit_seconds=0.0)

    results = crossmatch_top_anomalies(
        [masked, artifact],
        config,
        adjusted_scores=scores,
        client=client,
    )
    assert client.calls == []
    assert [(r.object_id, r.status, r.abstention_reason) for r in results] == [
        ("masked-obj", "abstained", "masked_pixels"),
        ("art-obj", "abstained", "artifact_bank_match"),
    ]


def test_remote_classification_all_outcomes_and_top_k_cap() -> None:
    """Verify catalogued, uncatalogued, crowded_field, network_unavailable, and top_k cap."""
    records = [
        _make_record("known", ra_deg=1.0),
        _make_record("novel", ra_deg=2.0),
        _make_record("crowded", ra_deg=3.0),
        _make_record("timeout", ra_deg=4.0),
        _make_record("beyond-cap", ra_deg=5.0),
    ]
    client = _StubCatalogClient(
        {
            1.0: [
                CatalogMatch(
                    catalog="NED",
                    identifier="NED-B",
                    object_type="G",
                    separation_arcsec=2.1,
                ),
                CatalogMatch(
                    catalog="SIMBAD",
                    identifier="SIMBAD-A",
                    object_type="Galaxy",
                    separation_arcsec=0.8,
                ),
            ],
            2.0: [],
            3.0: [
                CatalogMatch(
                    catalog="SIMBAD",
                    identifier=f"STAR-{idx}",
                    object_type="*",
                    separation_arcsec=0.5 + idx,
                )
                for idx in range(4)
            ],
            4.0: CatalogQueryError("timeout"),
        }
    )
    config = VerificationConfig(top_k=4, rate_limit_seconds=0.0, max_crowded_matches=3)
    results = crossmatch_top_anomalies(records, config, client=client)

    assert len(results) == 4
    by_id = {item.object_id: item for item in results}

    assert by_id["known"].status == "catalogued"
    assert [m.identifier for m in by_id["known"].matches] == ["SIMBAD-A", "NED-B"]
    assert by_id["novel"].status == "uncatalogued"
    assert by_id["novel"].abstention_reason is None
    assert by_id["crowded"].status == "abstained"
    assert by_id["crowded"].abstention_reason == "crowded_field"
    assert by_id["timeout"].status == "abstained"
    assert by_id["timeout"].abstention_reason == "network_unavailable"


def test_disk_cache_reuses_successes_and_retries_network_failures(tmp_path: Path) -> None:
    """Verify successful queries hit disk cache on run 2 while network errors are retried."""
    records = [_make_record("ok-obj", ra_deg=11.0), _make_record("flaky-obj", ra_deg=12.0)]
    cache_path = tmp_path / "verify_cache.json"
    config = VerificationConfig(rate_limit_seconds=0.0, cache_path=cache_path)

    client1 = _StubCatalogClient(
        {
            11.0: [
                CatalogMatch(
                    catalog="SIMBAD",
                    identifier="OBJ-11",
                    object_type="G",
                    separation_arcsec=1.2,
                )
            ],
            12.0: CatalogQueryError("temporary 503"),
        }
    )
    run1 = crossmatch_top_anomalies(records, config, client=client1)
    assert client1.calls == [11.0, 12.0]
    assert run1[0].from_cache is False
    assert run1[1].status == "abstained"

    # Run 2: 11.0 is served from disk cache (0 call), 12.0 is retried and succeeds.
    client2 = _StubCatalogClient({12.0: []})
    run2 = crossmatch_top_anomalies(records, config, client=client2)
    assert client2.calls == [12.0]
    assert run2[0].from_cache is True
    assert run2[0].status == "catalogued"
    assert run2[1].from_cache is False
    assert run2[1].status == "uncatalogued"

    results_path = tmp_path / "results.json"
    save_verification_results(run2, results_path)
    reloaded = load_verification_results(results_path)
    assert reloaded == run2


def test_parse_catalog_ra_dec_and_ned_empty_detection() -> None:
    """Verify decimal-degree, Quantity, and sexagesimal coordinate parsing plus NED empty msg."""

    class _FakeQuantity:
        def __init__(self, deg: float) -> None:
            self._deg = deg

        def to_value(self, unit: str) -> float:
            assert unit == "deg"
            return self._deg

    assert _parse_catalog_ra_dec(150.25, 2.5) == pytest.approx((150.25, 2.5))
    assert _parse_catalog_ra_dec("150.25", "2.5") == pytest.approx((150.25, 2.5))
    assert _parse_catalog_ra_dec(_FakeQuantity(150.5), _FakeQuantity(-27.25)) == pytest.approx(
        (150.5, -27.25)
    )

    assert _is_ned_empty_error(RuntimeError("ERROR: No object found in NED")) is True
    assert _is_ned_empty_error(RuntimeError("HTTP 503 Service Unavailable")) is False


def test_simbad_mirror_failover() -> None:
    """Fall back to a healthy SIMBAD mirror when the primary server returns 404."""

    class _FakeSimbad:
        servers_list = ("simbad.cds.unistra.fr", "simbad.harvard.edu")

        def __init__(self) -> None:
            self.server = "simbad.cds.unistra.fr"
            self._timeout = 10.0

        @property
        def timeout(self) -> float:
            return self._timeout

        @timeout.setter
        def timeout(self, value: float) -> None:
            if self.server == "simbad.cds.unistra.fr":
                raise RuntimeError("404 Not Found")
            self._timeout = value

        def add_votable_fields(self, *args: str) -> None:
            assert args == ("otype",)

    selected = _init_simbad_with_failover(_FakeSimbad, timeout_seconds=15.0)
    assert selected.server == "simbad.harvard.edu"
    assert selected.timeout == 15.0


def test_finalize_catalog_matches_degrades_gracefully_on_partial_outage() -> None:
    """Confirm NED matches survive a SIMBAD outage while a double outage still raises."""
    ned_match = CatalogMatch(
        catalog="NED",
        identifier="SDSS-1",
        object_type="G",
        separation_arcsec=1.1,
    )
    partial = _finalize_catalog_matches([ned_match], simbad_error="SIMBAD 404", ned_error=None)
    assert partial == ConeSearch(matches=(ned_match,), verified_sources=("ned",))
    assert _finalize_catalog_matches([], simbad_error=None, ned_error=None) == _full([])
    empty = _finalize_catalog_matches([], simbad_error="SIMBAD 404", ned_error=None)
    assert empty.verified_sources == ("ned",) and not empty.complete
    with pytest.raises(CatalogQueryError, match="SIMBAD 404"):
        _finalize_catalog_matches([], simbad_error="SIMBAD 404", ned_error="NED timeout")


def test_pick_column_case_insensitive_for_ned_votables() -> None:
    """Resolve mixed-case NED VOTable column names like Dec and Phys Type."""
    ned_cols = ["No.", "Object Name", "RA", "Dec", "Phys Type"]
    assert _pick_column(ned_cols, "Object Name", "prefname") == "Object Name"
    assert _pick_column(ned_cols, "DEC", "Dec") == "Dec"
    assert _pick_column(ned_cols, "Type", "Phys Type") == "Phys Type"
    assert _pick_column(ned_cols, "missing") is None


def test_crowded_field_is_weighted_by_separation_and_object_type() -> None:
    """Many faint stars at the cone edge must not trigger crowded_field; real rivals must."""
    from sky_outlier.verify import (
        CatalogMatch,
        _classify_matches,
        angular_weight,
        crowding_score,
        object_type_weight,
    )

    assert angular_weight(0.0, 3.0) == pytest.approx(1.0)
    assert angular_weight(3.0, 3.0) == pytest.approx(0.5)
    assert object_type_weight("GiG") == 1.0
    assert object_type_weight("IrS") < object_type_weight("PM*") < object_type_weight("G")
    assert object_type_weight("PM*") < object_type_weight("") < object_type_weight("G")

    host_plus_stars = [
        CatalogMatch(catalog="NED", identifier="host", object_type="G", separation_arcsec=0.8),
        *(
            CatalogMatch(catalog="NED", identifier=f"s{i}", object_type=kind, separation_arcsec=4.5)
            for i, kind in enumerate(("IrS", "RadioS", "UvS"))
        ),
    ]
    assert len(host_plus_stars) > 3
    calm = _classify_matches("a", _full(host_plus_stars), max_crowded_matches=3, from_cache=False)
    assert calm.status == "catalogued" and calm.crowding_score is not None
    assert calm.crowding_score == pytest.approx(crowding_score(host_plus_stars))

    rivals = [
        CatalogMatch(
            catalog="NED", identifier=f"g{i}", object_type="G", separation_arcsec=1.0 + i * 0.5
        )
        for i in range(5)
    ]
    crowded = _classify_matches("b", _full(rivals), max_crowded_matches=3, from_cache=False)
    assert crowded.status == "abstained" and crowded.abstention_reason == "crowded_field"

    # Within the raw cap the status is never crowded, whatever the weights.
    few = _classify_matches("c", _full(rivals[:3]), max_crowded_matches=3, from_cache=False)
    assert few.status == "catalogued"


class _FakeTable(list[dict[str, object]]):
    def __init__(self, colnames: list[str], rows: list[dict[str, object]]) -> None:
        super().__init__(rows)
        self.colnames = colnames


@pytest.mark.parametrize(
    "table",
    [
        _FakeTable(["unexpected"], [{"unexpected": 1}]),
        _FakeTable(["main_id", "Object Name", "ra", "dec"], [
            {"main_id": "x", "Object Name": "x", "ra": "n/a", "dec": "n/a"}
        ]),
    ],
)  # fmt: skip
def test_unreadable_catalog_rows_are_a_failed_query_not_zero_matches(
    monkeypatch: pytest.MonkeyPatch, table: _FakeTable
) -> None:
    """A response holding rows that cannot be parsed must never yield `uncatalogued`."""
    service = MagicMock()
    service.query_region.return_value = table
    client = AstroqueryCatalogClient()
    monkeypatch.setattr(
        client, "_ensure_clients", lambda: (service, service, MagicMock(), MagicMock())
    )
    with pytest.raises(CatalogQueryError, match="unreadable"):
        client.query_cone(10.0, 0.0, 5.0)

    service.query_region.return_value = _FakeTable([], [])
    assert client.query_cone(10.0, 0.0, 5.0) == _full([])


_MATCH = CatalogMatch(catalog="NED", identifier="X", object_type="G", separation_arcsec=1.0)
_RIVALS = tuple(
    CatalogMatch(catalog="NED", identifier=f"G{i}", object_type="G", separation_arcsec=0.5)
    for i in range(4)
)


@pytest.mark.parametrize(
    ("simbad_ok", "ned_ok", "matches", "status", "reason"),
    [
        (True, True, (_MATCH,), "catalogued", None),
        (True, True, _RIVALS, "abstained", "crowded_field"),
        (True, True, (), "uncatalogued", None),
        (True, False, (_MATCH,), "catalogued", None),
        (True, False, _RIVALS, "abstained", "crowded_field"),
        (True, False, (), "abstained", "partial_catalog_coverage"),
        (False, True, (_MATCH,), "catalogued", None),
        (False, True, (), "abstained", "partial_catalog_coverage"),
        (False, False, (), "abstained", "network_unavailable"),
    ],
)
def test_catalog_coverage_matrix(
    simbad_ok: bool,
    ned_ok: bool,
    matches: tuple[CatalogMatch, ...],
    status: str,
    reason: str | None,
) -> None:
    """One catalogue can confirm a counterpart; only both can establish an absence."""

    class _Client:
        def query_cone(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> ConeSearch:
            return _finalize_catalog_matches(
                matches,
                simbad_error=None if simbad_ok else "down",
                ned_error=None if ned_ok else "down",
            )

    config = VerificationConfig(rate_limit_seconds=0.0)
    (result,) = crossmatch_top_anomalies(
        [_make_record("obj", ra_deg=1.0)], config, client=_Client()
    )
    assert (result.status, result.abstention_reason) == (status, reason)
    expected = [name for name, ok in (("simbad", simbad_ok), ("ned", ned_ok)) if ok]
    assert list(result.verified_sources) == expected


def test_partial_and_legacy_empty_answers_are_queried_again(tmp_path: Path) -> None:
    """Neither a one-catalogue answer nor a legacy empty entry settles a position."""
    cache_path = tmp_path / "verify_cache.json"
    records = [_make_record("partial", ra_deg=1.0), _make_record("legacy", ra_deg=2.0)]
    config = VerificationConfig(rate_limit_seconds=0.0, cache_path=cache_path)
    legacy_key = f"{records[1].ra_deg:.6f}_{records[1].dec_deg:.6f}_5.00"
    cache_path.write_text(json.dumps({legacy_key: []}), encoding="utf-8")
    partial = ConeSearch(matches=(_MATCH,), verified_sources=("ned",))

    for _ in range(2):
        client = _StubCatalogClient({1.0: partial, 2.0: CatalogQueryError("down")})
        results = crossmatch_top_anomalies(records, config, client=client)
        assert client.calls == [1.0, 2.0]
        assert [r.status for r in results] == ["catalogued", "abstained"]
