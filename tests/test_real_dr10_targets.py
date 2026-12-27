"""Integrity tests for the checked-in real DR10 target set (no network needed)."""

from __future__ import annotations

import pytest
from eval.real_dr10.targets import Target, load_targets
from pydantic import ValidationError


def test_checked_in_targets_respect_feedback_holdout_separation() -> None:
    ts = load_targets()
    pool = {t.object_id for t in ts.targets if t.role == "feedback_pool"}
    holdout = {t.object_id for t in ts.targets if t.role == "eval_holdout"}
    assert pool and holdout and not (pool & holdout)
    # The pool holds typed artifacts and labelled normals only; anomalies can never leak into it.
    pool_targets = [t for t in ts.targets if t.role == "feedback_pool"]
    assert not any(t.is_anomaly for t in pool_targets)
    assert all(t.artifact_type for t in pool_targets if t.is_artifact)
    assert any(not t.is_artifact for t in pool_targets)  # normals exist to calibrate thresholds
    # A star and its off-centre variant must share a role (no near-duplicate across the split).
    role_of = {t.object_id: t.role for t in ts.targets}
    for oid, role in role_of.items():
        if oid.endswith("-off"):
            assert role_of[oid.removesuffix("-off")] == role
    # The holdout keeps both positives and unseen artifacts, otherwise the metrics are vacuous.
    assert any(t.is_anomaly for t in ts.targets if t.role == "eval_holdout")
    assert any(t.is_artifact for t in ts.targets if t.role == "eval_holdout")


def test_targets_cover_real_catalogued_groups_and_single_instrument_footprint() -> None:
    ts = load_targets()
    groups = {t.group for t in ts.targets}
    assert {"lens", "merger", "normal_galaxy", "random_field", "bright_star"} <= groups
    # DECam-only footprint policy; measured coverage-boundary edge cutouts may sit slightly
    # north (the boundary itself is the point), but never beyond the DR10 limit.
    assert all(
        -27.0 <= t.dec_deg <= (34.0 if t.group == "masked_edge" else 30.0) for t in ts.targets
    )
    for t in ts.targets:
        if t.group in ("lens", "merger", "normal_galaxy"):
            assert t.ned_name, f"{t.object_id} lacks NED provenance"


def test_target_model_blocks_label_leakage() -> None:
    with pytest.raises(ValidationError, match="feedback_pool"):
        Target(
            object_id="x", group="lens", ra_deg=1.0, dec_deg=1.0, role="feedback_pool", source="s"
        )
    ok = Target(
        object_id="n",
        group="normal_galaxy",
        ra_deg=1.0,
        dec_deg=1.0,
        role="feedback_pool",
        source="s",
    )
    assert not ok.is_anomaly
    with pytest.raises(ValidationError, match="artifact_type"):
        Target(
            object_id="x",
            group="bright_star",
            ra_deg=1.0,
            dec_deg=1.0,
            role="eval_holdout",
            source="s",
        )
