"""Phase 4: capped astroquery cross-matching (SIMBAD/NED) with abstention rules."""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from sky_outlier.feedback import AdjustedScore
from sky_outlier.ingest import CutoutRecord

logger = logging.getLogger(__name__)

VerificationStatus = Literal["catalogued", "uncatalogued", "abstained"]
AbstentionReason = Literal[
    "masked_pixels",
    "artifact_bank_match",
    "network_unavailable",
    "partial_catalog_coverage",
    "crowded_field",
    "not_verified",
    "peak_masked",
    "peak_near_edge",
    "low_snr_peak",
]


CatalogSource = Literal["simbad", "ned"]
ALL_SOURCES: tuple[CatalogSource, ...] = ("simbad", "ned")


class CatalogQueryError(RuntimeError):
    """Raised when an external catalog query fails or times out."""


class CatalogMatch(BaseModel):
    """Closest external catalog counterpart returned by SIMBAD or NED."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    catalog: str = Field(min_length=1)
    identifier: str = Field(min_length=1)
    object_type: str = ""
    separation_arcsec: float = Field(ge=0.0)


class ConeSearch(BaseModel):
    """Answer of one cone search: the counterparts and the catalogues that replied."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    matches: tuple[CatalogMatch, ...] = ()
    verified_sources: tuple[CatalogSource, ...]

    @property
    def complete(self) -> bool:
        """True when both SIMBAD and NED replied."""
        return set(self.verified_sources) == set(ALL_SOURCES)


class VerificationConfig(BaseModel):
    """Rate-limited cross-match settings capped to the top-K anomaly candidates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    top_k: int = Field(default=50, ge=1, le=200)
    search_radius_arcsec: float = Field(default=5.0, gt=0.0, le=60.0)
    rate_limit_seconds: float = Field(default=0.5, ge=0.0)
    max_masked_fraction: float = Field(default=0.15, ge=0.0, le=1.0)
    artifact_similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    max_crowded_matches: int = Field(default=3, ge=1, le=50)
    crowded_weight_threshold: float = Field(default=1.5, gt=0.0)
    separation_scale_arcsec: float = Field(default=3.0, gt=0.0)
    cache_path: Path | None = None
    timeout_seconds: float = Field(default=15.0, gt=0.0)


class VerificationResult(BaseModel):
    """Trinary verification outcome (`catalogued`, `uncatalogued`, or `abstained`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_id: str = Field(min_length=1)
    status: VerificationStatus
    matches: tuple[CatalogMatch, ...] = ()
    abstention_reason: AbstentionReason | None = None
    from_cache: bool = False
    crowding_score: float | None = None
    verified_sources: tuple[CatalogSource, ...] = ()


class CatalogClient(Protocol):
    """Protocol for astronomical cone-search clients (astroquery or offline mock)."""

    def query_cone(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_arcsec: float,
    ) -> ConeSearch:
        """Query external catalogs around (ra_deg, dec_deg) within radius_arcsec."""
        ...


def angular_separation_arcsec(
    ra1_deg: float,
    dec1_deg: float,
    ra2_deg: float,
    dec2_deg: float,
) -> float:
    """Compute exact spherical angular separation in arcseconds via Haversine."""
    ra1 = math.radians(ra1_deg)
    dec1 = math.radians(dec1_deg)
    ra2 = math.radians(ra2_deg)
    dec2 = math.radians(dec2_deg)
    d_ra = ra2 - ra1
    d_dec = dec2 - dec1
    hav = math.sin(d_dec / 2.0) ** 2 + math.cos(dec1) * math.cos(dec2) * (math.sin(d_ra / 2.0) ** 2)
    angle_rad = 2.0 * math.asin(min(1.0, math.sqrt(max(0.0, hav))))
    return math.degrees(angle_rad) * 3600.0


def _parse_catalog_ra_dec(
    ra_val: object,
    dec_val: object,
    sexagesimal_parser: Callable[[str, str], tuple[float, float]] | None = None,
) -> tuple[float, float]:
    """Parse RA/Dec returned as Astropy Quantities, decimal degrees, or sexagesimal strings."""
    if hasattr(ra_val, "to_value") and hasattr(dec_val, "to_value"):
        return float(ra_val.to_value("deg")), float(dec_val.to_value("deg"))
    if isinstance(ra_val, int | float) and isinstance(dec_val, int | float):
        return float(ra_val), float(dec_val)

    ra_str = str(ra_val).strip()
    dec_str = str(dec_val).strip()
    if (" " in ra_str or ":" in ra_str) and sexagesimal_parser is not None:
        return sexagesimal_parser(ra_str, dec_str)
    return float(ra_str), float(dec_str)


def _is_ned_empty_error(exc: Exception) -> bool:
    """Return True when NED reports zero objects as a RemoteServiceError."""
    msg = str(exc).lower()
    return "no object" in msg or "0 objects" in msg


def _pick_column(colnames: Sequence[str], *candidates: str) -> str | None:
    """Find the first matching column name case-insensitively."""
    lower_map = {col.lower(): col for col in colnames}
    for candidate in candidates:
        matched = lower_map.get(candidate.lower())
        if matched is not None:
            return matched
    return None


def _table_matches(
    catalog: str,
    table: Any,  # noqa: ANN401 - astropy Table, an optional dependency
    columns: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]],
    ra_deg: float,
    dec_deg: float,
    sexagesimal_parser: Callable[[str, str], tuple[float, float]],
) -> list[CatalogMatch]:
    """Convert a non-empty result table, raising when rows exist but cannot be read.

    ``columns`` holds the candidate names of the identifier, type, RA and Dec columns.
    """
    id_col, otype_col, ra_col, dec_col = (_pick_column(table.colnames, *c) for c in columns)
    if id_col is None or ra_col is None or dec_col is None:
        raise CatalogQueryError(f"missing identifier or position column in {table.colnames}")
    matches: list[CatalogMatch] = []
    for row in table:
        row_ra, row_dec = _parse_catalog_ra_dec(row[ra_col], row[dec_col], sexagesimal_parser)
        matches.append(
            CatalogMatch(
                catalog=catalog,
                identifier=str(row[id_col]).strip(),
                object_type=str(row[otype_col]).strip() if otype_col is not None else "",
                separation_arcsec=angular_separation_arcsec(ra_deg, dec_deg, row_ra, row_dec),
            )
        )
    return matches


class _SimbadLike(Protocol):
    server: str
    timeout: float

    def add_votable_fields(self, *args: str) -> object: ...


def _init_simbad_with_failover[SimbadT: _SimbadLike](
    simbad_cls: Callable[[], SimbadT],
    timeout_seconds: float,
) -> SimbadT:
    """Instantiate Simbad and fall back across official mirrors if Strasbourg returns an error."""
    probe = simbad_cls()
    mirrors = list(
        getattr(
            probe,
            "servers_list",
            ("simbad.cds.unistra.fr", "simbad.harvard.edu", "simbad.idia.ac.za"),
        )
    )
    errors: list[str] = []
    for mirror in mirrors:
        candidate = simbad_cls()
        try:
            candidate.server = mirror
            candidate.timeout = timeout_seconds
            candidate.add_votable_fields("otype")
        except Exception as exc:
            errors.append(f"{mirror}: {exc}")
            continue
        logger.info("Connected to SIMBAD mirror %s", mirror)
        return candidate
    raise CatalogQueryError(f"All SIMBAD mirrors failed ({'; '.join(errors)})")


def _finalize_catalog_matches(
    matches: Sequence[CatalogMatch],
    *,
    simbad_error: str | None,
    ned_error: str | None,
) -> ConeSearch:
    """Deduplicate matches and record which catalogues replied; raise when neither did."""
    deduped: dict[tuple[str, str], CatalogMatch] = {}
    for match in matches:
        key = (match.catalog, match.identifier)
        if key not in deduped or match.separation_arcsec < deduped[key].separation_arcsec:
            deduped[key] = match

    if not deduped and simbad_error is not None and ned_error is not None:
        raise CatalogQueryError(f"{simbad_error}; {ned_error}")

    sources: list[CatalogSource] = []
    if simbad_error is None:
        sources.append("simbad")
    if ned_error is None:
        sources.append("ned")
    return ConeSearch(
        matches=tuple(sorted(deduped.values(), key=lambda item: item.separation_arcsec)),
        verified_sources=tuple(sources),
    )


class AstroqueryCatalogClient:
    """Lazy-loaded SIMBAD + NED cone-search client built on astroquery and astropy."""

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self._timeout_seconds = timeout_seconds
        self._simbad: Any | None = None
        self._simbad_error: str | None = None
        self._simbad_checked: bool = False
        self._ned: Any | None = None
        self._coords_mod: Any | None = None
        self._units_mod: Any | None = None

    def _ensure_clients(self) -> tuple[Any | None, Any, Any, Any]:
        if (
            self._simbad_checked
            and self._ned is not None
            and self._coords_mod is not None
            and self._units_mod is not None
        ):
            return self._simbad, self._ned, self._coords_mod, self._units_mod

        try:
            simbad_mod = importlib.import_module("astroquery.simbad")
            ned_mod = importlib.import_module("astroquery.ipac.ned")
            coords_mod = importlib.import_module("astropy.coordinates")
            units_mod = importlib.import_module("astropy.units")
        except ImportError as exc:
            raise ImportError(
                "astroquery and astropy are required for live SIMBAD/NED queries. "
                "Install astro extras with: uv sync --python 3.12 --extra astro --extra dev"
            ) from exc

        if not self._simbad_checked:
            self._simbad_checked = True
            try:
                self._simbad = _init_simbad_with_failover(simbad_mod.Simbad, self._timeout_seconds)
            except CatalogQueryError as exc:
                self._simbad_error = str(exc)
                logger.warning("SIMBAD unavailable; falling back to NED only (%s)", exc)

        ned = ned_mod.Ned()
        ned.TIMEOUT = self._timeout_seconds

        self._ned = ned
        self._coords_mod = coords_mod
        self._units_mod = units_mod
        return self._simbad, ned, coords_mod, units_mod

    def query_cone(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_arcsec: float,
    ) -> ConeSearch:
        """Query SIMBAD and NED around (ra_deg, dec_deg) and return sorted matches."""
        simbad, ned, coords_mod, units_mod = self._ensure_clients()
        sky_coord = coords_mod.SkyCoord(
            ra=ra_deg * units_mod.deg,
            dec=dec_deg * units_mod.deg,
            frame="icrs",
        )
        radius = radius_arcsec * units_mod.arcsec
        matches: list[CatalogMatch] = []
        simbad_error = self._simbad_error
        ned_error: str | None = None

        def _parse_sexagesimal(ra_str: str, dec_str: str) -> tuple[float, float]:
            coord = coords_mod.SkyCoord(
                ra=ra_str,
                dec=dec_str,
                unit=(units_mod.hourangle, units_mod.deg),
                frame="icrs",
            )
            return float(coord.ra.deg), float(coord.dec.deg)

        # Query SIMBAD if a healthy mirror was initialized.
        if simbad is not None:
            try:
                simbad_table = simbad.query_region(sky_coord, radius=radius)
            except Exception as exc:
                simbad_error = f"SIMBAD query failed: {exc}"
                simbad_table = None

            if simbad_table is not None and len(simbad_table) > 0:
                try:
                    matches.extend(
                        _table_matches(
                            "SIMBAD",
                            simbad_table,
                            (("main_id",), ("otype",), ("ra",), ("dec",)),
                            ra_deg,
                            dec_deg,
                            _parse_sexagesimal,
                        )
                    )
                except Exception as exc:
                    simbad_error = f"SIMBAD response unreadable: {exc!r}"

        # Query NED independently so SIMBAD outages do not block confirmed NED matches.
        try:
            ned_table = ned.query_region(sky_coord, radius=radius)
        except Exception as exc:
            if _is_ned_empty_error(exc):
                ned_table = None
            else:
                ned_error = f"NED query failed: {exc}"
                ned_table = None

        if ned_table is not None and len(ned_table) > 0:
            try:
                matches.extend(
                    _table_matches(
                        "NED",
                        ned_table,
                        (("Object Name", "prefname"), ("Type", "Phys Type"), ("RA",), ("Dec",)),
                        ra_deg,
                        dec_deg,
                        _parse_sexagesimal,
                    )
                )
            except Exception as exc:
                ned_error = f"NED response unreadable: {exc!r}"

        return _finalize_catalog_matches(
            matches,
            simbad_error=simbad_error,
            ned_error=ned_error,
        )


def _atomic_write_text(path: Path, text: str) -> Path:
    """Write UTF-8 text atomically using a temporary sibling file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return path


def _cache_key(ra_deg: float, dec_deg: float, radius_arcsec: float) -> str:
    """Build deterministic cache key from coordinate and cone radius."""
    return f"{ra_deg:.6f}_{dec_deg:.6f}_{radius_arcsec:.2f}"


def load_verification_cache(cache_path: Path | None) -> dict[str, ConeSearch]:
    """Load cached cone searches from disk, returning empty dict if absent.

    Entries written before coverage was recorded are bare match lists. Their sources are
    taken from the matches; an empty one is dropped, so that it is queried again.
    """
    if cache_path is None or not cache_path.exists():
        return {}
    raw: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8"))
    cache: dict[str, ConeSearch] = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            cache[key] = ConeSearch.model_validate(value)
            continue
        matches = tuple(CatalogMatch.model_validate(item) for item in value)
        if matches:
            seen = {match.catalog.lower() for match in matches}
            cache[key] = ConeSearch(
                matches=matches,
                verified_sources=tuple(src for src in ALL_SOURCES if src in seen),
            )
    return cache


def save_verification_cache(cache: dict[str, ConeSearch], cache_path: Path) -> Path:
    """Persist cone-search cache atomically as formatted JSON."""
    payload = {key: item.model_dump(mode="json") for key, item in sorted(cache.items())}
    return _atomic_write_text(cache_path, json.dumps(payload, indent=2) + "\n")


def save_verification_results(results: Sequence[VerificationResult], output_path: Path) -> Path:
    """Persist verification results atomically as formatted JSON."""
    payload = [item.model_dump(mode="json") for item in results]
    return _atomic_write_text(output_path, json.dumps(payload, indent=2) + "\n")


def load_verification_results(path: Path) -> list[VerificationResult]:
    """Load and validate saved verification results from JSON."""
    raw: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return [VerificationResult.model_validate(item) for item in raw]


_STAR_TYPES = frozenset({"*", "**", "!*", "star", "pm*", "hb*", "v*", "wd*", "em*", "ir*"})
_SURVEY_SOURCE_TYPES = frozenset(
    {"ir", "irs", "rad", "radios", "radio", "uv", "uvs", "x", "xrays", "fir", "nir", "cm", "mmr"}
)
_GALAXY_TYPES = frozenset(
    {
        "g", "gig", "ig", "pag", "grg", "clg", "ggroup", "gpair", "gtrpl", "agn", "qso", "qsr",
        "sy1", "sy2", "lsb", "emg", "rg", "sbg", "bclg", "vclg", "leg", "lei", "lens", "gravlens",
    }
)  # fmt: skip


def object_type_weight(object_type: str) -> float:
    """Weight how strongly a catalog entry of this type competes as the cutout's counterpart.

    Extended galaxy-like entries are the real competitors (1.0); stars and single-band survey
    sources (radio/IR/UV/X-ray) are usually point-like foreground or duplicate entries of the
    same host (0.6 for stars, 0.4 for survey sources); unknown types get 0.75. Heuristic,
    tunable, documented in SPEC.md.
    """
    key = object_type.strip().lower()
    if key in _GALAXY_TYPES:
        return 1.0
    if key in _STAR_TYPES or key.endswith("*"):
        return 0.6
    if key in _SURVEY_SOURCE_TYPES:
        return 0.4
    return 0.75


def angular_weight(separation_arcsec: float, scale_arcsec: float) -> float:
    """Lorentzian falloff: 1.0 at zero separation, 0.5 at ``scale_arcsec``."""
    ratio = separation_arcsec / scale_arcsec
    return 1.0 / (1.0 + ratio * ratio)


def association_weight(match: CatalogMatch, scale_arcsec: float = 3.0) -> float:
    """Combined angular (Haversine separation) x object-type weight of a counterpart."""
    return angular_weight(match.separation_arcsec, scale_arcsec) * object_type_weight(
        match.object_type
    )


def crowding_score(matches: Sequence[CatalogMatch], scale_arcsec: float = 3.0) -> float:
    """Sum of association weights: the effective number of competing counterparts."""
    return float(sum(association_weight(m, scale_arcsec) for m in matches))


def _classify_matches(
    object_id: str,
    search: ConeSearch,
    *,
    max_crowded_matches: int,
    from_cache: bool,
    crowded_weight_threshold: float = 1.5,
    separation_scale_arcsec: float = 3.0,
) -> VerificationResult:
    """Apply the coverage matrix: a match counts from one source, an absence needs both."""
    ordered = tuple(sorted(search.matches, key=lambda item: item.separation_arcsec))
    sources = search.verified_sources
    if not ordered and not search.complete:
        return VerificationResult(
            object_id=object_id,
            status="abstained",
            abstention_reason="partial_catalog_coverage" if sources else "network_unavailable",
            from_cache=from_cache,
            verified_sources=sources,
        )
    if not ordered:
        return VerificationResult(
            object_id=object_id,
            status="uncatalogued",
            matches=(),
            abstention_reason=None,
            from_cache=from_cache,
            verified_sources=sources,
        )
    score = crowding_score(ordered, separation_scale_arcsec)
    # Crowded only when BOTH the raw count exceeds the cap and the weighted (angular x type)
    # effective count shows real competition; weighting can only lower, never add, abstentions.
    if len(ordered) > max_crowded_matches and score > crowded_weight_threshold:
        return VerificationResult(
            object_id=object_id,
            status="abstained",
            matches=ordered,
            abstention_reason="crowded_field",
            from_cache=from_cache,
            crowding_score=score,
            verified_sources=sources,
        )
    return VerificationResult(
        object_id=object_id,
        status="catalogued",
        matches=ordered,
        abstention_reason=None,
        from_cache=from_cache,
        crowding_score=score,
        verified_sources=sources,
    )


def crossmatch_top_anomalies(
    candidates: Sequence[CutoutRecord],
    config: VerificationConfig,
    *,
    adjusted_scores: Sequence[AdjustedScore] | None = None,
    client: CatalogClient | None = None,
    positions: Mapping[str, tuple[float, float]] | None = None,
    skip: Mapping[str, AbstentionReason] | None = None,
) -> list[VerificationResult]:
    """Query SIMBAD/NED for the top-K anomalies and apply strict abstention rules.

    ``positions`` overrides the queried (RA, Dec) per object (default: the cutout centre).
    ``skip`` names objects to abstain on, with the given reason, without any query.
    """
    records_by_id = {record.object_id: record for record in candidates}
    scores_by_id: dict[str, AdjustedScore] = (
        {score.object_id: score for score in adjusted_scores} if adjusted_scores is not None else {}
    )

    if adjusted_scores is not None:
        ordered_candidates = [
            records_by_id[score.object_id]
            for score in adjusted_scores
            if score.object_id in records_by_id
        ]
    else:
        ordered_candidates = list(candidates)

    capped = ordered_candidates[: config.top_k]
    cache = load_verification_cache(config.cache_path)
    active_client: CatalogClient = (
        AstroqueryCatalogClient(timeout_seconds=config.timeout_seconds)
        if client is None
        else client
    )

    results: list[VerificationResult] = []
    network_calls = 0
    cache_dirty = False

    for record in capped:
        # 1. Local pre-check: degraded / masked cutout (>15% NaN or zero pixels).
        if record.masked_fraction > config.max_masked_fraction:
            results.append(
                VerificationResult(
                    object_id=record.object_id,
                    status="abstained",
                    abstention_reason="masked_pixels",
                )
            )
            continue

        # 2. Local pre-check: artifact flagged by Phase 3 HITL memory bank.
        adj = scores_by_id.get(record.object_id)
        if adj is not None and (
            adj.suppressed_by_artifact
            or adj.artifact_match
            or adj.max_artifact_similarity >= config.artifact_similarity_threshold
        ):
            results.append(
                VerificationResult(
                    object_id=record.object_id,
                    status="abstained",
                    abstention_reason="artifact_bank_match",
                )
            )
            continue

        if skip is not None and record.object_id in skip:
            results.append(
                VerificationResult(
                    object_id=record.object_id,
                    status="abstained",
                    abstention_reason=skip[record.object_id],
                )
            )
            continue

        # 3. Disk cache check before making any external network request.
        ra_deg, dec_deg = (positions or {}).get(record.object_id, (record.ra_deg, record.dec_deg))
        key = _cache_key(ra_deg, dec_deg, config.search_radius_arcsec)
        if key in cache:
            results.append(
                _classify_matches(
                    record.object_id,
                    cache[key],
                    max_crowded_matches=config.max_crowded_matches,
                    from_cache=True,
                    crowded_weight_threshold=config.crowded_weight_threshold,
                    separation_scale_arcsec=config.separation_scale_arcsec,
                )
            )
            continue

        # 4. Live rate-limited query; network failures NEVER become 'uncatalogued'.
        if network_calls > 0 and config.rate_limit_seconds > 0.0:
            time.sleep(config.rate_limit_seconds)
        network_calls += 1

        try:
            search = active_client.query_cone(
                ra_deg,
                dec_deg,
                config.search_radius_arcsec,
            )
        except CatalogQueryError as exc:
            logger.warning("Catalog query failed for %s: %s", record.object_id, exc)
            results.append(
                VerificationResult(
                    object_id=record.object_id,
                    status="abstained",
                    abstention_reason="network_unavailable",
                )
            )
            continue

        # Partial answers are not cached, so the missing catalogue is asked again next run.
        if search.complete:
            cache[key] = search
            cache_dirty = True
        results.append(
            _classify_matches(
                record.object_id,
                search,
                max_crowded_matches=config.max_crowded_matches,
                from_cache=False,
                crowded_weight_threshold=config.crowded_weight_threshold,
                separation_scale_arcsec=config.separation_scale_arcsec,
            )
        )

    if config.cache_path is not None and cache_dirty:
        save_verification_cache(cache, config.cache_path)

    return results
