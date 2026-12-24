"""Expected mass per projected area of thin-walled objects.

Most litter is a thin shell: mass = density * thickness * surface. The
camera sees projected area instead of surface, so the coefficient to
calibrate is

    k = mass / projected_area = density * thickness * (surface / projected)

These formulas give a value to expect before weighing anything, and a
sanity check for the fitted coefficients.
"""

import math

# Cauchy: a convex body's surface is four times its projected area,
# averaged over all orientations.
CONVEX_SURFACE_RATIO = 4.0


def areal_density(
    density_g_cm3: float,
    thickness_mm: float,
    surface_ratio: float = CONVEX_SURFACE_RATIO,
) -> float:
    """Expected k in g/cm^2 of projected area."""
    if min(density_g_cm3, thickness_mm, surface_ratio) <= 0:
        raise ValueError("density, thickness, and ratio must be positive")
    return density_g_cm3 * thickness_mm / 10.0 * surface_ratio


def cylinder_surface(diameter: float, length: float) -> float:
    """Closed cylinder surface, in the square of the input unit."""
    return math.pi * diameter * length + math.pi * diameter**2 / 2


def cylinder_projection(
    diameter: float,
    length: float,
    tilt_rad: float,
) -> float:
    """Projected area of a cylinder tilted out of the image plane."""
    return (
        diameter * length * abs(math.cos(tilt_rad))
        + math.pi * diameter**2 / 4 * abs(math.sin(tilt_rad))
    )
