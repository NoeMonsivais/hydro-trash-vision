"""Range estimates from every candidate distance source.

All sources return the same record, so they can be swapped and compared.
What differs is *which surface* they measure:

- ``silhouette``: the plane that contains the visible outline.
- ``nearest``: the closest point of the object (laser spot, ultrasound).
- ``support``: the plane the object rests on (tank floor).

Mass estimation needs the silhouette plane. For an object lying on its
side it sits half an object height away from the other two surfaces.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

import numpy as np

from vision.src.core.contracts import Detection, FramePacket

Surface = Literal["silhouette", "nearest", "support"]

# Marczak (1997), pure water at atmospheric pressure, 0-95 degrees C.
_SOUND_SPEED_COEFFS = (
    1.402385e3, 5.038813, -5.799136e-2,
    3.287156e-4, -1.398845e-6, 2.787860e-9,
)


@dataclass(frozen=True, slots=True)
class RangeEstimate:
    """Distance from the camera port, with one standard deviation."""

    value_mm: float
    sigma_mm: float
    source_id: str
    surface: Surface = "silhouette"

    def __post_init__(self) -> None:
        if not math.isfinite(self.value_mm) or self.value_mm <= 0:
            raise ValueError("value_mm must be finite and positive")
        if not math.isfinite(self.sigma_mm) or self.sigma_mm < 0:
            raise ValueError("sigma_mm must be finite and non-negative")
        if not self.source_id.strip():
            raise ValueError("source_id must not be empty")
        if self.surface not in ("silhouette", "nearest", "support"):
            raise ValueError("unsupported range surface")

    def to_silhouette(
        self,
        half_height_mm: float,
        half_height_sigma_mm: float,
    ) -> "RangeEstimate":
        """Move the estimate to the plane of the object's outline."""
        if self.surface == "silhouette":
            return self
        if half_height_mm < 0 or half_height_sigma_mm < 0:
            raise ValueError("object heights must be non-negative")
        sign = 1.0 if self.surface == "nearest" else -1.0
        return replace(
            self,
            value_mm=self.value_mm + sign * half_height_mm,
            sigma_mm=math.hypot(self.sigma_mm, half_height_sigma_mm),
            surface="silhouette",
        )


class RangeSource(Protocol):
    """Provides the distance to one detected object."""

    source_id: str

    def measure(
        self,
        detection: Detection,
        mask: np.ndarray,
        frame: FramePacket,
    ) -> RangeEstimate | None:
        """Return a range, or None when it cannot be measured."""
        ...


class FixedRange:
    """One known distance for every frame, as in a rigid tank mount."""

    def __init__(self, estimate: RangeEstimate) -> None:
        self.source_id = estimate.source_id
        self._estimate = estimate

    def measure(
        self,
        detection: Detection,
        mask: np.ndarray,
        frame: FramePacket,
    ) -> RangeEstimate | None:
        return self._estimate


class RecordedRange:
    """Distances logged during capture, looked up by frame id."""

    def __init__(
        self,
        source_id: str,
        by_frame: Mapping[str, RangeEstimate],
    ) -> None:
        self.source_id = source_id
        self._by_frame = dict(by_frame)

    def measure(
        self,
        detection: Detection,
        mask: np.ndarray,
        frame: FramePacket,
    ) -> RangeEstimate | None:
        return self._by_frame.get(frame.frame_id)


def triangulate_range(
    disparity: float,
    disparity_sigma: float,
    baseline_mm: float,
    baseline_sigma_mm: float = 0.0,
) -> tuple[float, float]:
    """Effective range and sigma from a baseline and its disparity.

    Two cases share this equation, with disparity in normalized units:

    - Stereo: baseline between cameras, disparity between images.
    - Two parallel lasers: baseline between beams, disparity between
      both spots in one image.

    The result starts at the effective projection center. Subtract the
    camera's ``range_offset_mm`` to refer it to the port.
    """
    if disparity <= 0 or baseline_mm <= 0:
        raise ValueError("disparity and baseline must be positive")
    if disparity_sigma < 0 or baseline_sigma_mm < 0:
        raise ValueError("uncertainties must be non-negative")
    value = baseline_mm / disparity
    relative = math.hypot(
        disparity_sigma / disparity, baseline_sigma_mm / baseline_mm
    )
    return value, value * relative


@dataclass(frozen=True, slots=True)
class LaserSpotCalibration:
    """Range from the image position of a single laser spot.

    A fixed laser beam gives x = direction + shift / effective_range,
    where x is the spot's normalized coordinate along its track. Fitting
    both constants also absorbs a beam that is not exactly parallel.
    """

    direction: float
    shift_mm: float
    residual: float

    @classmethod
    def fit(
        cls,
        spot_x: Sequence[float],
        effective_range_mm: Sequence[float],
    ) -> "LaserSpotCalibration":
        """Fit spots projected on a flat target at known ranges."""
        x = np.asarray(spot_x, dtype=float)
        ranges = np.asarray(effective_range_mm, dtype=float)
        if x.shape != ranges.shape or x.ndim != 1 or x.size < 3:
            raise ValueError("at least three paired spots are required")
        if np.any(ranges <= 0) or np.ptp(ranges) == 0:
            raise ValueError("ranges must be positive and different")
        design = np.column_stack([np.ones(x.size), 1.0 / ranges])
        solution = np.linalg.lstsq(design, x, rcond=None)[0]
        error = x - design @ solution
        residual = math.sqrt(float(error @ error) / (x.size - 2))
        return cls(float(solution[0]), float(solution[1]), residual)

    def locate(self, spot_x: float, spot_sigma: float) -> tuple[float, float]:
        """Return effective range and sigma for one detected spot."""
        parallax = spot_x - self.direction
        if parallax * self.shift_mm <= 0:
            raise ValueError("spot lies outside the calibrated track")
        value = self.shift_mm / parallax
        sigma = value**2 * math.hypot(spot_sigma, self.residual) / abs(
            self.shift_mm
        )
        return value, sigma


def sound_speed_water(temperature_c: float) -> float:
    """Speed of sound in fresh water, in m/s."""
    if not 0.0 <= temperature_c <= 95.0:
        raise ValueError("temperature must be between 0 and 95 C")
    return sum(
        c * temperature_c**i for i, c in enumerate(_SOUND_SPEED_COEFFS)
    )


def correct_acoustic_range(
    reading_mm: float,
    assumed_speed_m_s: float,
    temperature_c: float,
) -> float:
    """Rescale an ultrasonic reading to the real water temperature."""
    if reading_mm <= 0 or assumed_speed_m_s <= 0:
        raise ValueError("reading and assumed speed must be positive")
    return reading_mm * sound_speed_water(temperature_c) / assumed_speed_m_s
