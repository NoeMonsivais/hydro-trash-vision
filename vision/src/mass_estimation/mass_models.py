"""Calibrated mass models, from a plain average to a power law.

All models are one regression on logarithms,

    ln(mass) = intercept[group] + slope * ln(area) + error,

with constraints that form a ladder. Each step has to beat the previous
one on objects it has not seen to justify its extra complexity:

    global_mean  one intercept,        slope = 0
    group_mean   intercept per group,  slope = 0
    areal        intercept per group,  slope = 1  (mass = k * area)
    power        intercept per group,  slope fitted, shared by groups

Logarithms make errors relative, so a 5 g bag and a 40 g container
weigh the same in the fit.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import stats

MODEL_KINDS = ("global_mean", "group_mean", "areal", "power")
ALL_GROUPS = "*"

# Weight, in objects, of the pooled variance on each group's own variance.
VARIANCE_PRIOR_OBJECTS = 4.0


@dataclass(frozen=True, slots=True)
class MassPrediction:
    """Predicted dry mass of one object, in grams."""

    median_g: float
    mean_g: float
    low_g: float
    high_g: float
    confidence: float
    extrapolated: bool


@dataclass(frozen=True, slots=True)
class GroupFit:
    """Fitted parameters of one group."""

    intercept: float
    variance: float
    objects: int
    dof: float
    log_area_min: float
    log_area_max: float


@dataclass(frozen=True, slots=True)
class MassModel:
    """A fitted model. Build it with ``fit_mass_model``."""

    kind: str
    calibration_id: str
    slope: float
    slope_variance: float
    log_area_mean: dict[str, float]
    groups: dict[str, GroupFit]

    def supports(self, group: str) -> bool:
        """Whether the calibration included this group."""
        return group in self.groups or ALL_GROUPS in self.groups

    def predict(
        self,
        group: str,
        area_cm2: float,
        area_rel_sigma: float = 0.0,
        confidence: float = 0.90,
    ) -> MassPrediction:
        """Predict mass and a prediction interval for a new object."""
        if not self.supports(group):
            raise KeyError(f"group without calibration: {group}")
        if not math.isfinite(area_cm2) or area_cm2 <= 0:
            raise ValueError("area_cm2 must be finite and positive")
        if not math.isfinite(area_rel_sigma) or area_rel_sigma < 0:
            raise ValueError("area_rel_sigma must be finite and >= 0")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be between 0 and 1")

        key = ALL_GROUPS if ALL_GROUPS in self.groups else group
        fit = self.groups[key]
        log_area = math.log(area_cm2)
        center = fit.intercept + self.slope * log_area
        variance = (
            fit.variance * (1.0 + 1.0 / fit.objects)
            + self.slope_variance * (log_area - self.log_area_mean[key]) ** 2
            + (self.slope * area_rel_sigma) ** 2
        )
        half = stats.t.ppf(0.5 + confidence / 2, fit.dof) * math.sqrt(variance)
        return MassPrediction(
            median_g=math.exp(center),
            # Object scatter only: area noise is not real mass scatter.
            mean_g=math.exp(center + fit.variance / 2),
            low_g=math.exp(center - half),
            high_g=math.exp(center + half),
            confidence=confidence,
            extrapolated=self.slope != 0.0 and not (
                fit.log_area_min <= log_area <= fit.log_area_max
            ),
        )

    def save(self, path: Path | str) -> None:
        """Write the calibration as readable JSON."""
        Path(path).write_text(
            json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path | str) -> "MassModel":
        """Read a calibration written by ``save``."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload["groups"] = {
            name: GroupFit(**values)
            for name, values in payload["groups"].items()
        }
        return cls(**payload)


def fit_mass_model(
    kind: str,
    object_ids: Sequence[str],
    groups: Sequence[str],
    areas_cm2: Sequence[float],
    masses_g: Sequence[float],
    calibration_id: str,
) -> MassModel:
    """Fit one model of the ladder.

    Rows are photos. An object photographed k times gives each row a
    weight of 1/k, and degrees of freedom count objects, so repeating
    photos never makes the model look more certain than it is.
    """
    if kind not in MODEL_KINDS:
        raise ValueError(f"kind must be one of {MODEL_KINDS}")
    if not calibration_id.strip():
        raise ValueError("calibration_id must not be empty")

    ids = np.asarray(object_ids, dtype=str)
    names = np.asarray(groups, dtype=str)
    area = np.asarray(areas_cm2, dtype=float)
    mass = np.asarray(masses_g, dtype=float)
    if not ids.shape == names.shape == area.shape == mass.shape:
        raise ValueError("all columns must have the same length")
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("at least one row is required")
    for values, label in ((area, "areas_cm2"), (mass, "masses_g")):
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError(f"{label} must be finite and positive")
    if ALL_GROUPS in names:
        raise ValueError(f"'{ALL_GROUPS}' is reserved")

    unique, position, counts = np.unique(
        ids, return_inverse=True, return_counts=True
    )
    for name in unique:
        rows = ids == name
        if len(set(names[rows])) > 1 or np.ptp(mass[rows]) > 0:
            raise ValueError(f"object {name} has inconsistent group or mass")

    if kind == "global_mean":
        names = np.full(names.shape, ALL_GROUPS)
    weight = 1.0 / counts[position]
    log_area, log_mass = np.log(area), np.log(mass)

    labels = np.unique(names)
    dof = unique.size - labels.size - (kind == "power")
    members = {g: np.unique(ids[names == g]).size for g in labels}
    if dof < 1 or min(members.values()) < 2:
        raise ValueError("at least two objects per group are required")

    def center(values: np.ndarray, rows: np.ndarray) -> float:
        return float(np.average(values[rows], weights=weight[rows]))

    area_mean = {g: center(log_area, names == g) for g in labels}
    mass_mean = {g: center(log_mass, names == g) for g in labels}
    dx = log_area - np.array([area_mean[g] for g in names])
    dy = log_mass - np.array([mass_mean[g] for g in names])

    slope, spread = 0.0, 0.0
    if kind == "areal":
        slope = 1.0
    elif kind == "power":
        spread = float((weight * dx**2).sum())
        if spread <= 1e-12:
            raise ValueError("areas must vary within groups to fit a slope")
        slope = float((weight * dx * dy).sum() / spread)

    squared = weight * (dy - slope * dx) ** 2
    pooled = float(squared.sum()) / dof
    prior = VARIANCE_PRIOR_OBJECTS
    fits = {}
    for g in labels:
        rows = names == g
        own_dof = members[g] - 1
        fits[str(g)] = GroupFit(
            intercept=mass_mean[g] - slope * area_mean[g],
            variance=(prior * pooled + float(squared[rows].sum()))
            / (prior + own_dof),
            objects=members[g],
            dof=float(min(dof, prior + own_dof)),
            log_area_min=float(log_area[rows].min()),
            log_area_max=float(log_area[rows].max()),
        )

    return MassModel(
        kind=kind,
        calibration_id=calibration_id,
        slope=slope,
        slope_variance=pooled / spread if spread else 0.0,
        log_area_mean={str(g): v for g, v in area_mean.items()},
        groups=fits,
    )
