"""Projected area from a mask, a camera, and a range."""

import math
from dataclasses import dataclass

import numpy as np

from vision.src.mass_estimation.camera import CameraModel
from vision.src.mass_estimation.ranging import RangeEstimate

MM2_PER_CM2 = 100.0


@dataclass(frozen=True, slots=True)
class AreaEstimate:
    """Projected area and the relative error of each contribution."""

    value_cm2: float
    mask_rel_sigma: float
    range_rel_sigma: float
    camera_rel_sigma: float

    @property
    def rel_sigma(self) -> float:
        """Combined relative error, assuming independent sources."""
        return math.sqrt(
            self.mask_rel_sigma**2
            + self.range_rel_sigma**2
            + self.camera_rel_sigma**2
        )


def projected_area(
    mask: np.ndarray,
    camera: CameraModel,
    distance: RangeEstimate,
    mask_rel_sigma: float = 0.0,
) -> AreaEstimate:
    """Compute A = angular_area * effective_range^2.

    Area grows with the square of range and falls with the square of
    focal length, so both relative errors enter doubled.
    """
    if distance.surface != "silhouette":
        raise ValueError("range must refer to the silhouette plane")
    angular = camera.angular_area(mask)
    if angular <= 0:
        raise ValueError("mask is empty")
    effective = camera.effective_range(distance.value_mm)
    return AreaEstimate(
        value_cm2=angular * effective**2 / MM2_PER_CM2,
        mask_rel_sigma=mask_rel_sigma,
        range_rel_sigma=2.0 * distance.sigma_mm / effective,
        camera_rel_sigma=2.0 * math.hypot(
            camera.focal_rel_sigma,
            camera.range_offset_sigma_mm / effective,
        ),
    )
