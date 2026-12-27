"""Strict validation of an exported ``catalog.json`` (used locally and in CI).

Checks, beyond the pydantic schema:
- strict JSON: no ``NaN`` / ``Infinity`` / ``-Infinity`` literals anywhere;
- finite, in-range numbers (RA/Dec, unit-vector ``coords_3d``, ``embedding_3d`` in [-1, 1]);
- status invariants: ``catalogued`` needs a counterpart, ``uncatalogued`` must be backed by a
  successful catalog query (``verified``), ``abstained`` needs an explicit reason, and
  ``not_verified`` can never coexist with ``verified``;
- unique ``object_id`` and, when a bundle directory is given, existing thumbnail/heatmap files.

Usage: ``python -m sky_outlier.schema_check artifacts/web_bundle/catalog.json``
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from pydantic import ValidationError

from sky_outlier.export import ExportCatalog

SUPPORTED_SCHEMAS = frozenset({"1.0.0", "1.1.0", "1.2.0", "1.3.0"})


def _reject_constant(token: str) -> float:
    raise ValueError(f"Non-finite JSON literal {token!r} is not allowed.")


def _walk_finite(node: object, path: str, errors: list[str]) -> None:
    if isinstance(node, float) and not math.isfinite(node):
        errors.append(f"{path}: non-finite number")
    elif isinstance(node, dict):
        for key, value in node.items():
            _walk_finite(value, f"{path}.{key}", errors)
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            _walk_finite(value, f"{path}[{idx}]", errors)


def validate_catalog(catalog_path: Path, *, check_files: bool = True) -> list[str]:
    """Return a list of human-readable violations (empty means the catalog is valid)."""
    try:
        raw = json.loads(catalog_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, ValueError) as exc:
        return [f"cannot parse {catalog_path}: {exc}"]

    errors: list[str] = []
    _walk_finite(raw, "$", errors)
    try:
        catalog = ExportCatalog.model_validate(raw)
    except ValidationError as exc:
        return [*errors, *(f"schema: {e['loc']}: {e['msg']}" for e in exc.errors())]

    if catalog.schema_version not in SUPPORTED_SCHEMAS:
        errors.append(f"unsupported schema_version {catalog.schema_version!r}")
    has_verified_flag = catalog.schema_version != "1.0.0"
    seen: set[str] = set()
    for item in catalog.items:
        tag = f"item[{item.object_id}]"
        if item.object_id in seen:
            errors.append(f"{tag}: duplicate object_id")
        seen.add(item.object_id)
        if not (0.0 <= item.ra_deg < 360.0 and -90.0 <= item.dec_deg <= 90.0):
            errors.append(f"{tag}: coordinates out of range")
        if catalog.schema_version in ("1.2.0", "1.3.0"):
            if (item.ra_center, item.dec_center) != (item.ra_deg, item.dec_deg):
                errors.append(f"{tag}: ra_center/dec_center must repeat ra_deg/dec_deg")
            if (item.ra_peak is None) != (item.dec_peak is None):
                errors.append(f"{tag}: ra_peak and dec_peak go together")
            if item.ra_peak is not None and not 0.0 <= item.ra_peak < 360.0:
                errors.append(f"{tag}: ra_peak out of range")
            if item.dec_peak is not None and not -90.0 <= item.dec_peak <= 90.0:
                errors.append(f"{tag}: dec_peak out of range")
            if item.peak_xy is not None and not all(0.0 <= v <= 1.0 for v in item.peak_xy):
                errors.append(f"{tag}: peak_xy outside [0, 1]")
        if catalog.schema_version == "1.3.0":
            if item.status == "uncatalogued" and set(item.verified_sources) != {"simbad", "ned"}:
                errors.append(f"{tag}: uncatalogued needs both SIMBAD and NED")
            if item.status == "catalogued" and not item.verified_sources:
                errors.append(f"{tag}: catalogued without verified_sources")
        norm = math.sqrt(sum(c * c for c in item.coords_3d))
        if abs(norm - 1.0) > 1e-3:
            errors.append(f"{tag}: coords_3d is not a unit vector (norm={norm:.4f})")
        if item.embedding_3d is not None and any(abs(c) > 1.0 + 1e-6 for c in item.embedding_3d):
            errors.append(f"{tag}: embedding_3d outside [-1, 1]")

        if item.status == "catalogued":
            if item.top_match is None:
                errors.append(f"{tag}: catalogued without top_match")
            if item.abstention_reason is not None:
                errors.append(f"{tag}: catalogued must not carry abstention_reason")
        elif item.status == "uncatalogued":
            if item.top_match is not None or item.abstention_reason is not None:
                errors.append(f"{tag}: uncatalogued must have no top_match/abstention_reason")
            if has_verified_flag and item.verified is not True:
                errors.append(f"{tag}: FALSE uncatalogued on an unverified entry")
        else:
            if item.abstention_reason is None:
                errors.append(f"{tag}: abstained without abstention_reason")
        if has_verified_flag:
            if item.verified is None:
                errors.append(f"{tag}: missing 'verified' (required since 1.1.0)")
            elif item.verified and item.status == "abstained":
                errors.append(f"{tag}: verified entry cannot be abstained")
            elif item.abstention_reason == "not_verified" and item.verified:
                errors.append(f"{tag}: not_verified but verified=true")

        if check_files:
            base = catalog_path.parent
            for rel in (item.thumbnail_webp, item.heatmap_webp):
                if rel is not None and not (base / rel).is_file():
                    errors.append(f"{tag}: missing asset {rel}")
    return errors


def main(argv: list[str] | None = None) -> int:
    """CLI: exit code 1 when any violation is found."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m sky_outlier.schema_check <catalog.json>", file=sys.stderr)
        return 2
    problems = validate_catalog(Path(args[0]))
    for problem in problems:
        print(f"ERROR {problem}")
    print(f"{args[0]}: {'OK' if not problems else f'{len(problems)} violation(s)'}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
