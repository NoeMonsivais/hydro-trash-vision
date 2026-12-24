"""Error budget in grams: which stage causes the error?

Each stage (object type, mask, scale) can use its reference value or its
estimated value. Running all eight combinations covers the planned
experiments: R0 uses only references, R1 estimates only scale, and the
full system estimates everything.

Swapping stages one at a time gives results that depend on the order.
Shapley values average over every order, so the contributions add up
exactly to the error of the full system minus the error of R0.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import factorial

import numpy as np

from vision.src.mass_estimation.area import MM2_PER_CM2
from vision.src.mass_estimation.evaluation import bootstrap_by_object
from vision.src.mass_estimation.mass_models import fit_mass_model

STAGES = ("type", "mask", "scale")
Combination = frozenset[str]


@dataclass(frozen=True, slots=True)
class Observation:
    """One photo of one weighed object.

    ``*_angular`` is the mask area on the normalized plane and
    ``*_scale_mm`` the effective range that converts it to real size.
    An estimated angular area of 0 means the object was not detected.
    """

    object_id: str
    mass_g: float
    true_group: str
    true_angular: float
    true_scale_mm: float
    est_group: str
    est_angular: float
    est_scale_mm: float

    def __post_init__(self) -> None:
        positive = (
            self.mass_g, self.true_angular,
            self.true_scale_mm, self.est_scale_mm,
        )
        if not np.all(np.isfinite(positive)) or min(positive) <= 0:
            raise ValueError("references and scales must be positive")
        if not np.isfinite(self.est_angular) or self.est_angular < 0:
            raise ValueError("est_angular must be finite and >= 0")

    def area_cm2(self, estimated: Combination = frozenset()) -> float:
        """Projected area using estimates only for the given stages."""
        angular = (
            self.est_angular if "mask" in estimated else self.true_angular
        )
        scale = (
            self.est_scale_mm if "scale" in estimated else self.true_scale_mm
        )
        return angular * scale**2 / MM2_PER_CM2


@dataclass(frozen=True, slots=True)
class ErrorBudget:
    """Mean absolute error, in grams, split by stage."""

    model_kind: str
    mae_g: dict[Combination, float]
    contribution_g: dict[str, float]
    interval_g: dict[str, tuple[float, float]]

    @property
    def model_only_g(self) -> float:
        """Error left when type, mask, and scale are perfect (R0)."""
        return self.mae_g[frozenset()]

    @property
    def full_system_g(self) -> float:
        return self.mae_g[frozenset(STAGES)]


def all_combinations() -> list[Combination]:
    return [
        frozenset(subset)
        for size in range(len(STAGES) + 1)
        for subset in combinations(STAGES, size)
    ]


def leave_one_object_out(
    observations: Sequence[Observation],
    kind: str,
) -> dict[Combination, np.ndarray]:
    """Predict each object with a model that never saw it.

    Models are always fitted on reference values, so the stages under
    test affect prediction only.
    """
    ids = np.array([o.object_id for o in observations])
    combos = all_combinations()
    predictions = {c: np.zeros(len(observations)) for c in combos}

    for held_out in np.unique(ids):
        train = [o for o in observations if o.object_id != held_out]
        model = fit_mass_model(
            kind,
            [o.object_id for o in train],
            [o.true_group for o in train],
            [o.area_cm2() for o in train],
            [o.mass_g for o in train],
            calibration_id=f"without-{held_out}",
        )
        for row in np.flatnonzero(ids == held_out):
            item = observations[row]
            for combo in combos:
                area = item.area_cm2(combo)
                if area == 0:
                    continue  # Missed object: it contributes 0 g.
                group = (
                    item.est_group if "type" in combo else item.true_group
                )
                predictions[combo][row] = model.predict(group, area).median_g
    return predictions


def _shapley(errors: dict[Combination, float]) -> dict[str, float]:
    total = factorial(len(STAGES))
    return {
        stage: sum(
            factorial(len(c)) * factorial(len(STAGES) - len(c) - 1) / total
            * (errors[c | {stage}] - errors[c])
            for c in errors
            if stage not in c
        )
        for stage in STAGES
    }


def error_budget(
    observations: Sequence[Observation],
    kind: str,
    samples: int = 2000,
    seed: int = 0,
) -> ErrorBudget:
    """Split the mean absolute error, with intervals by object."""
    predictions = leave_one_object_out(observations, kind)
    mass = np.array([o.mass_g for o in observations])
    absolute = {c: np.abs(p - mass) for c, p in predictions.items()}

    def split(rows: np.ndarray) -> dict[str, float]:
        return _shapley({c: float(e[rows].mean())
                         for c, e in absolute.items()})

    low, high = bootstrap_by_object(
        [o.object_id for o in observations],
        lambda rows: np.array([split(rows)[s] for s in STAGES]),
        samples=samples,
        seed=seed,
    )
    everything = np.arange(len(observations))
    return ErrorBudget(
        model_kind=kind,
        mae_g={c: float(e.mean()) for c, e in absolute.items()},
        contribution_g=split(everything),
        interval_g={
            s: (float(low[i]), float(high[i])) for i, s in enumerate(STAGES)
        },
    )
