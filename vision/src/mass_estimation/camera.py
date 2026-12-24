"""Camera model, mask-to-angular-area conversion, and calibration files.

Convention: ranges are measured along the optical axis from the outer
face of the camera port to the plane of the object's silhouette. The
model adds ``range_offset_mm`` to reach its effective projection center.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True, eq=False, slots=True)
class CameraModel:
    """Intrinsics valid for one camera, capture mode, and medium."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]
    medium: Literal["air", "water"]
    calibration_id: str
    lens: Literal["pinhole", "fisheye"] = "pinhole"
    range_offset_mm: float = 0.0
    focal_rel_sigma: float = 0.0
    range_offset_sigma_mm: float = 0.0

    def __post_init__(self) -> None:
        matrix = np.array(self.camera_matrix, dtype=float)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("camera_matrix must be a finite 3x3 matrix")
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            raise ValueError("focal lengths must be positive")

        coeffs = np.array(self.dist_coeffs, dtype=float).reshape(-1)
        if not np.all(np.isfinite(coeffs)):
            raise ValueError("dist_coeffs must be finite")
        if self.lens not in ("pinhole", "fisheye"):
            raise ValueError("lens must be 'pinhole' or 'fisheye'")
        if self.lens == "fisheye" and coeffs.size != 4:
            raise ValueError("a fisheye lens needs four coefficients")
        if self.medium not in ("air", "water"):
            raise ValueError("medium must be 'air' or 'water'")
        if not self.calibration_id.strip():
            raise ValueError("calibration_id must not be empty")
        if min(self.image_size) <= 0:
            raise ValueError("image_size must be positive (width, height)")
        if not math.isfinite(self.range_offset_mm):
            raise ValueError("range_offset_mm must be finite")
        for sigma in (self.focal_rel_sigma, self.range_offset_sigma_mm):
            if not math.isfinite(sigma) or sigma < 0:
                raise ValueError("uncertainties must be finite and >= 0")

        matrix.setflags(write=False)
        coeffs.setflags(write=False)
        object.__setattr__(self, "camera_matrix", matrix)
        object.__setattr__(self, "dist_coeffs", coeffs)
        object.__setattr__(self, "image_size", tuple(self.image_size))

    def normalize(self, pixels: np.ndarray) -> np.ndarray:
        """Undistort (N, 2) pixels into normalized image coordinates."""
        points = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
        if self.lens == "fisheye":
            result = cv2.fisheye.undistortPoints(
                points, self.camera_matrix, self.dist_coeffs
            )
        else:
            criteria = (
                cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10
            )
            result = cv2.undistortPoints(
                points, self.camera_matrix, self.dist_coeffs,
                criteria=criteria,
            )
        return result.reshape(-1, 2)

    def angular_area(self, mask: np.ndarray) -> float:
        """Area of a mask on the normalized plane (dimensionless).

        Multiplying it by the squared effective range gives real area.
        Each pixel is undistorted as a quadrilateral, so holes and lens
        distortion are handled without contour approximations.
        """
        mask = np.asarray(mask)
        width, height = self.image_size
        if mask.dtype != np.bool_ or mask.shape != (height, width):
            raise ValueError("mask must be boolean and match image_size")
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            return 0.0

        top, bottom = int(rows.min()), int(rows.max()) + 1
        left, right = int(cols.min()), int(cols.max()) + 1
        # Integer coordinates are pixel centers, so corners sit at +-0.5.
        grid_x, grid_y = np.meshgrid(
            np.arange(left, right + 1) - 0.5,
            np.arange(top, bottom + 1) - 0.5,
        )
        corners = self.normalize(
            np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
        ).reshape(*grid_x.shape, 2)

        main = corners[1:, 1:] - corners[:-1, :-1]
        other = corners[1:, :-1] - corners[:-1, 1:]
        quads = 0.5 * np.abs(
            main[..., 0] * other[..., 1] - main[..., 1] * other[..., 0]
        )
        return float(quads[mask[top:bottom, left:right]].sum())

    def effective_range(self, range_mm: float) -> float:
        """Distance from the effective projection center."""
        result = range_mm + self.range_offset_mm
        if not math.isfinite(result) or result <= 0:
            raise ValueError("effective range must be positive")
        return result

    def save(self, path: Path | str) -> None:
        """Write the calibration as readable JSON."""
        payload = {
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "image_size": list(self.image_size),
            "medium": self.medium,
            "calibration_id": self.calibration_id,
            "lens": self.lens,
            "range_offset_mm": self.range_offset_mm,
            "focal_rel_sigma": self.focal_rel_sigma,
            "range_offset_sigma_mm": self.range_offset_sigma_mm,
        }
        Path(path).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path | str) -> "CameraModel":
        """Read a calibration written by ``save``."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload["image_size"] = tuple(payload["image_size"])
        return cls(**payload)


def fit_range_offset(
    board_range_mm: Sequence[float],
    ruler_range_mm: Sequence[float],
) -> tuple[float, float, float]:
    """Fit board range = gain * ruler range + offset.

    ``board_range_mm`` is the board depth recovered by the calibrated
    camera; ``ruler_range_mm`` is measured from the port. Returns gain,
    offset, and the offset's standard error. A gain far from 1 means the
    intrinsics are wrong and the camera must be recalibrated.
    """
    board = np.asarray(board_range_mm, dtype=float)
    ruler = np.asarray(ruler_range_mm, dtype=float)
    if board.shape != ruler.shape or board.ndim != 1 or board.size < 3:
        raise ValueError("at least three paired ranges are required")
    spread = float(((ruler - ruler.mean()) ** 2).sum())
    if spread == 0:
        raise ValueError("ranges must span different distances")

    gain = float(
        ((ruler - ruler.mean()) * (board - board.mean())).sum() / spread
    )
    offset = float(board.mean() - gain * ruler.mean())
    residual = board - gain * ruler - offset
    variance = float((residual**2).sum()) / (board.size - 2)
    sigma = math.sqrt(
        variance * (1.0 / board.size + ruler.mean() ** 2 / spread)
    )
    return gain, offset, sigma
