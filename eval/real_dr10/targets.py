"""Typed target list for the real DR10 control set, with strict feedback/holdout separation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Group = Literal["lens", "merger", "normal_galaxy", "random_field", "bright_star", "masked_edge"]
Role = Literal["feedback_pool", "eval_holdout"]
ArtifactKind = Literal["masked_edge", "diffraction_spike", "cosmic_ray", "other"]

ANOMALY_GROUPS: frozenset[str] = frozenset({"lens", "merger"})
ARTIFACT_GROUPS: frozenset[str] = frozenset({"bright_star", "masked_edge"})
TARGETS_PATH = Path(__file__).with_name("targets.json")


class Target(BaseModel):
    """One real DR10 cutout request with provenance and its benchmark role."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_id: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    group: Group
    ra_deg: float = Field(ge=0.0, lt=360.0)
    dec_deg: float = Field(ge=-90.0, le=90.0)
    role: Role
    artifact_type: ArtifactKind | None = None
    source: str = Field(
        min_length=1, description="Provenance: how the label/position was obtained."
    )
    ned_name: str | None = None
    ned_phys_type: str | None = None

    @property
    def is_anomaly(self) -> bool:
        """Morphological-anomaly positive: a catalogued lens or interacting/merging system."""
        return self.group in ANOMALY_GROUPS

    @property
    def is_artifact(self) -> bool:
        """Real imaging artifact (bright-star halo/spikes or masked footprint edge)."""
        return self.group in ARTIFACT_GROUPS

    @model_validator(mode="after")
    def _check_role(self) -> Target:
        if self.role == "feedback_pool" and self.is_anomaly:
            raise ValueError(
                "Anomalies must never enter feedback_pool (no label leakage); only artifacts "
                "and labelled-normal cutouts may."
            )
        if self.is_artifact and self.artifact_type is None:
            raise ValueError("Artifact targets require artifact_type.")
        return self


class TargetSet(BaseModel):
    """Versioned list of targets plus the generation provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0.0"
    dataset_name: str = "real-dr10-v1"
    survey: str = "ls-dr10"
    pixscale_arcsec: float = 0.5
    size_px: int = 224
    seed: int
    generated_at: str
    notes: str = ""
    targets: tuple[Target, ...]

    @model_validator(mode="after")
    def _unique_ids(self) -> TargetSet:
        ids = [t.object_id for t in self.targets]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate object_id in target set.")
        return self


def load_targets(path: Path = TARGETS_PATH) -> TargetSet:
    """Load and validate the checked-in target set."""
    return TargetSet.model_validate(json.loads(path.read_text(encoding="utf-8")))


def save_targets(targets: TargetSet, path: Path = TARGETS_PATH) -> Path:
    """Write the target set as stable, sorted JSON."""
    ordered = sorted(targets.targets, key=lambda t: t.object_id)
    payload = targets.model_copy(update={"targets": tuple(ordered)}).model_dump(mode="json")
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path
