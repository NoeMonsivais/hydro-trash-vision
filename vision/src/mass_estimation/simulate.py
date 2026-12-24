"""Synthetic tank campaign. NOT experimental evidence.

Generates thin-walled objects from assumed sizes and thicknesses, takes
"photos" of them through an exactly refracted flat port, and adds
assumed noise per stage. It serves three purposes: exercise the code
before real data exists, find which stages deserve the most care, and
check that the error budget recovers known errors.

Run it with:

    python -m vision.src.mass_estimation.simulate
"""

import argparse
import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from vision.src.mass_estimation.budget import (
    STAGES,
    Observation,
    error_budget,
    leave_one_object_out,
)
from vision.src.mass_estimation.evaluation import mass_metrics
from vision.src.mass_estimation.mass_models import MODEL_KINDS
from vision.src.mass_estimation.refraction import (
    WATER_INDEX,
    paraxial_range_offset,
    project_radius,
)
from vision.src.mass_estimation.shell import (
    cylinder_projection,
    cylinder_surface,
)

DISTANCES_MM = (600.0, 800.0, 1000.0)
CALIBRATION_RANGES_MM = (600.0, 700.0, 800.0, 900.0, 1000.0)
TILTS_RAD = (0.0, math.radians(20), math.radians(40))
PUPIL_TO_PORT_MM = 15.0
GROUPS = ("bag", "bottle", "can", "container")


@dataclass(frozen=True, slots=True)
class Scenario:
    """Assumed quality of each measured stage."""

    name: str = "water calibration + direct range"
    calibration: str = "water"  # "water", "water_no_offset", or "air"
    range_surface: str = "silhouette"  # or "support"
    range_rel_sigma: float = 0.01
    use_box: bool = False
    mask_sigma: float = 0.08
    miss_rate: float = 0.05
    type_error: float = 0.05


SCALE_SCENARIOS = (
    Scenario(),
    Scenario(name="ultrasound, about 1 cm", range_rel_sigma=0.0125),
    Scenario(name="water calibration, port offset ignored",
             calibration="water_no_offset"),
    Scenario(name="distance to the floor, height ignored",
             range_surface="support"),
    Scenario(name="camera calibrated in air", calibration="air"),
)


@dataclass(frozen=True, slots=True)
class SyntheticObject:
    object_id: str
    group: str
    mass_g: float
    projections_mm2: tuple[float, ...]
    box_ratios: tuple[float, ...]
    half_height_mm: float


def make_objects(per_group: int, seed: int) -> list[SyntheticObject]:
    """Draw objects from assumed size and wall thickness ranges."""
    rng = np.random.default_rng(seed)
    objects = []
    for group in GROUPS:
        for index in range(per_group):
            crushed = group != "container" and rng.random() < 0.4
            if group in ("bottle", "can"):
                if group == "bottle":
                    diameter = rng.uniform(60, 95)
                    length = diameter * rng.uniform(2.9, 3.6)
                    grams_mm2 = 1.38e-3 * 0.25 * rng.lognormal(0, 0.15)
                else:
                    diameter = rng.uniform(52, 67)
                    length = rng.uniform(100, 168)
                    grams_mm2 = 2.70e-3 * 0.15 * rng.lognormal(0, 0.06)
                mass = grams_mm2 * cylinder_surface(diameter, length)
                flatten = rng.uniform(0.9, 1.4) if crushed else 1.0
                areas = [
                    flatten * cylinder_projection(diameter, length, t)
                    for t in TILTS_RAD
                ]
                half_height = diameter * (0.2 if crushed else 0.5)
                sides = (length, diameter)
            elif group == "bag":
                width, height = rng.uniform(200, 400, size=2)
                film_mm = 0.022 * rng.lognormal(0, 0.35)
                mass = 0.93e-3 * film_mm * 2 * width * height
                areas = width * height * rng.uniform(0.35, 0.9, size=3)
                half_height = rng.uniform(5, 30)
                sides = (height, width)
            else:
                length, width = rng.uniform(110, 200), rng.uniform(90, 140)
                depth = rng.uniform(40, 80)
                wall = 0.45 * rng.lognormal(0, 0.15)
                surface = length * width + 2 * depth * (length + width)
                mass = 0.91e-3 * wall * surface
                areas = [
                    length * width * math.cos(t)
                    + length * depth * math.sin(t)
                    for t in TILTS_RAD
                ]
                half_height = depth / 2
                sides = (length, width)

            angles = rng.uniform(0, math.pi / 2, size=3)
            boxes = [_box_ratio(*sides, angle) for angle in angles]
            objects.append(
                SyntheticObject(
                    object_id=f"{group}-{index:03d}",
                    group=group,
                    mass_g=float(mass),
                    projections_mm2=tuple(float(a) for a in areas),
                    box_ratios=tuple(boxes),
                    half_height_mm=float(half_height),
                )
            )
    return objects


def _box_ratio(length: float, width: float, angle: float) -> float:
    """Axis-aligned box area over the area of a rotated rectangle."""
    cos, sin = math.cos(angle), math.sin(angle)
    return (
        (length * cos + width * sin)
        * (length * sin + width * cos)
        / (length * width)
    )


@lru_cache(maxsize=None)
def _water_calibration() -> tuple[float, ...]:
    """Radial model fitted in water at several board distances.

    Mimics a normal calibration: a focal factor plus two distortion
    terms that absorb refraction as well as they can. Board distances
    are free in a real calibration, so they include the port offset.
    """
    offset_mm = paraxial_range_offset(PUPIL_TO_PORT_MM)
    radii = np.linspace(1.0, 450.0, 60)
    measured, target = [], []
    for z in CALIBRATION_RANGES_MM:
        measured.append(project_radius(radii, z, PUPIL_TO_PORT_MM))
        target.append(radii / (z + offset_mm))
    x, y = np.concatenate(measured), np.concatenate(target)
    design = np.column_stack([x, x**3, x**5])
    return tuple(np.linalg.lstsq(design, y, rcond=None)[0])


def angular_area(
    area_mm2: float,
    radius_mm: float,
    z_mm: float,
    calibration: str,
) -> float:
    """Normalized area that each calibration would report."""
    step = 0.5
    radii = np.array([radius_mm - step, radius_mm, radius_mm + step])
    image = project_radius(radii, z_mm, PUPIL_TO_PORT_MM)
    if calibration != "air":
        c0, c1, c2 = _water_calibration()
        image = c0 * image + c1 * image**3 + c2 * image**5
    radial = (image[2] - image[0]) / (2 * step)
    return float(area_mm2 * radial * image[1] / radius_mm)


def make_observations(
    objects: list[SyntheticObject],
    scenario: Scenario,
    seed: int,
) -> list[Observation]:
    """Photograph each object at three tilts and three distances."""
    rng = np.random.default_rng(seed)
    offset = paraxial_range_offset(PUPIL_TO_PORT_MM)
    observations = []
    for item in objects:
        for view, area in enumerate(item.projections_mm2):
            for z in DISTANCES_MM:
                # Draw every noise term, even if unused, so scenarios
                # share random numbers and differ only by design.
                radius = rng.uniform(5, 250)
                range_noise, mask_noise = rng.normal(size=2)
                miss, confuse = rng.random(2)
                other = rng.choice([g for g in GROUPS if g != item.group])

                measured_z = z * (1 + scenario.range_rel_sigma * range_noise)
                if scenario.range_surface == "support":
                    measured_z += item.half_height_mm
                if scenario.calibration == "water":
                    measured_z += offset

                mask_ratio = math.exp(scenario.mask_sigma * mask_noise)
                if scenario.use_box:
                    mask_ratio *= item.box_ratios[view]
                if miss < scenario.miss_rate:
                    mask_ratio = 0.0

                # The scale stage carries range and camera errors, so the
                # reference is the true area on the same angular mask.
                angular = angular_area(
                    area, radius, z, scenario.calibration
                )
                observations.append(
                    Observation(
                        object_id=item.object_id,
                        mass_g=item.mass_g,
                        true_group=item.group,
                        true_angular=angular,
                        true_scale_mm=math.sqrt(area / angular),
                        est_group=(
                            str(other) if confuse < scenario.type_error
                            else item.group
                        ),
                        est_angular=angular * mask_ratio,
                        est_scale_mm=measured_z,
                    )
                )
    return observations


def scale_area_errors(observations: list[Observation]) -> np.ndarray:
    """Relative area error caused by scale alone."""
    return np.array(
        [o.area_cm2(frozenset({"scale"})) / o.area_cm2() - 1.0
         for o in observations]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-group", type=int, default=18)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print("SYNTHETIC DATA: assumed objects and noise, not measurements\n")
    objects = make_objects(args.per_group, args.seed)

    print("Area error caused by scale alone")
    for scenario in SCALE_SCENARIOS:
        errors = scale_area_errors(
            make_observations(objects, scenario, args.seed + 1)
        )
        print(
            f"  {scenario.name:42s} mean {errors.mean():+7.1%}   "
            f"mean abs {np.abs(errors).mean():6.1%}"
        )

    base = Scenario()
    observations = make_observations(objects, base, args.seed + 1)
    mass = [o.mass_g for o in observations]
    print("\nMass error with perfect inputs, on unseen objects")
    for kind in MODEL_KINDS:
        predicted = leave_one_object_out(observations, kind)[frozenset()]
        metrics = mass_metrics(mass, predicted)
        print(
            f"  {kind:12s} MAE {metrics['mae_g']:5.2f} g   "
            f"median APE {metrics['median_ape']:6.1%}"
        )

    print("\nError budget, power model (g, 95% interval by object)")
    for scenario in (
        base,
        replace(base, name="box instead of mask", use_box=True),
        SCALE_SCENARIOS[-1],
    ):
        budget = error_budget(
            make_observations(objects, scenario, args.seed + 1), "power"
        )
        print(f"  {scenario.name}")
        print(f"    model only (R0)  {budget.model_only_g:6.2f}")
        for stage in STAGES:
            low, high = budget.interval_g[stage]
            print(
                f"    + {stage:14s} {budget.contribution_g[stage]:6.2f}"
                f"   [{low:.2f}, {high:.2f}]"
            )
        print(f"    full system      {budget.full_system_g:6.2f}")


if __name__ == "__main__":
    main()
