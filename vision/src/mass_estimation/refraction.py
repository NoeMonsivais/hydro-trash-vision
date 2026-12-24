"""Exact refraction through a flat camera port.

Used to simulate captures and to quantify the error of simpler camera
models. The housing glass is treated as thin: a pane of thickness t only
adds about t / n_glass to ``pupil_to_port_mm``.

Coordinates are radial: the optical axis is normal to the port, and
``z_mm`` is measured from the outer face of the port into the water.
"""

import math

import numpy as np

WATER_INDEX = 1.333


def water_radius(
    air_slope: np.ndarray | float,
    z_mm: np.ndarray | float,
    pupil_to_port_mm: float,
    water_index: float = WATER_INDEX,
) -> np.ndarray:
    """Radius reached at depth z by a ray leaving the pupil.

    ``air_slope`` is the tangent of the ray angle in air, which is also
    the normalized image radius of an ideal pinhole camera.
    """
    slope = np.asarray(air_slope, dtype=float)
    sin_air = slope / np.sqrt(1.0 + slope**2)
    sin_water = sin_air / water_index
    tan_water = sin_water / np.sqrt(1.0 - sin_water**2)
    return pupil_to_port_mm * slope + np.asarray(z_mm) * tan_water


def project_radius(
    radius_mm: np.ndarray | float,
    z_mm: np.ndarray | float,
    pupil_to_port_mm: float,
    water_index: float = WATER_INDEX,
) -> np.ndarray:
    """Normalized in-air image radius of a submerged point.

    Inverts ``water_radius`` by bisection. That function is monotonic in
    the slope, so the root is unique.
    """
    radius, depth = np.broadcast_arrays(
        np.asarray(radius_mm, dtype=float),
        np.asarray(z_mm, dtype=float),
    )
    if np.any(radius < 0) or np.any(depth <= 0) or pupil_to_port_mm < 0:
        raise ValueError(
            "radius and pupil distance must be >= 0, and depth > 0"
        )

    # Rays in water never exceed the critical angle.
    limit = depth * math.tan(math.asin(1.0 / water_index))
    if pupil_to_port_mm == 0 and np.any(radius >= limit):
        raise ValueError("point lies outside the refracted field of view")

    low = np.zeros(radius.shape)
    high = np.ones(radius.shape)
    while np.any(
        short := water_radius(high, depth, pupil_to_port_mm, water_index)
        < radius
    ):
        high = np.where(short, high * 2.0, high)

    for _ in range(80):
        middle = 0.5 * (low + high)
        below = (
            water_radius(middle, depth, pupil_to_port_mm, water_index)
            < radius
        )
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)

    return 0.5 * (low + high)


def paraxial_range_offset(
    pupil_to_port_mm: float,
    water_index: float = WATER_INDEX,
) -> float:
    """Range offset that makes a water-calibrated pinhole exact on axis.

    Near the axis a submerged point at radius X and depth Z projects to
    x_air = n * X / (Z + n * d). A camera calibrated in water absorbs the
    factor n into its focal length, so it behaves as a pinhole at range
    Z + n * d. This function returns n * d.
    """
    return water_index * pupil_to_port_mm
