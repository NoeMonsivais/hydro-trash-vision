"""Calibrate the camera from checkerboard photos taken under water.

Example:

    python -m vision.src.mass_estimation.calibrate_camera \
        --images path/to/photos --columns 9 --rows 6 --square-mm 25 \
        --calibration-id tank-2027-02 --output camera_water.json

``--columns`` and ``--rows`` count inner corners. If ``--ranges`` points
to a CSV with columns ``image,ruler_range_mm`` for boards held parallel
to the port, the port offset is fitted as well.
"""

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from vision.src.mass_estimation.camera import CameraModel, fit_range_offset

MIN_VIEWS = 10
MAX_GAIN_ERROR = 0.02
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def calibrate(
    corner_sets: Sequence[np.ndarray],
    board_points: np.ndarray,
    image_size: tuple[int, int],
    calibration_id: str,
    medium: str = "water",
) -> tuple[CameraModel, float, list[float]]:
    """Return the model, reprojection RMS in px, and each board depth."""
    if len(corner_sets) < MIN_VIEWS:
        raise ValueError(
            f"{MIN_VIEWS} detected boards are required, "
            f"got {len(corner_sets)}"
        )
    objects = [board_points.astype(np.float32).reshape(-1, 1, 3)] * len(
        corner_sets
    )
    images = [c.astype(np.float32).reshape(-1, 1, 2) for c in corner_sets]
    result = cv2.calibrateCameraExtended(
        objects, images, image_size, None, None
    )
    rms, matrix, coeffs, rotations, translations, sigma = result[:6]

    center = np.append(board_points[:, :2].mean(axis=0), 0.0)
    depths = [
        float((cv2.Rodrigues(r)[0] @ center + t.ravel())[2])
        for r, t in zip(rotations, translations, strict=True)
    ]
    model = CameraModel(
        camera_matrix=matrix,
        dist_coeffs=coeffs,
        image_size=image_size,
        medium=medium,
        calibration_id=calibration_id,
        focal_rel_sigma=float(sigma.ravel()[0] / matrix[0, 0]),
    )
    return model, float(rms), depths


def with_range_offset(
    model: CameraModel,
    board_range_mm: Sequence[float],
    ruler_range_mm: Sequence[float],
) -> CameraModel:
    """Add the fitted port offset, rejecting inconsistent intrinsics."""
    gain, offset, sigma = fit_range_offset(board_range_mm, ruler_range_mm)
    if abs(gain - 1.0) > MAX_GAIN_ERROR:
        raise ValueError(
            f"range gain is {gain:.3f}, expected 1: recalibrate the camera"
        )
    return CameraModel(
        camera_matrix=model.camera_matrix,
        dist_coeffs=model.dist_coeffs,
        image_size=model.image_size,
        medium=model.medium,
        calibration_id=model.calibration_id,
        lens=model.lens,
        range_offset_mm=offset,
        focal_rel_sigma=model.focal_rel_sigma,
        range_offset_sigma_mm=sigma,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--columns", type=int, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--square-mm", type=float, required=True)
    parser.add_argument("--calibration-id", required=True)
    parser.add_argument("--medium", choices=("air", "water"),
                        default="water")
    parser.add_argument("--ranges", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pattern = (args.columns, args.rows)
    grid = np.mgrid[0:args.columns, 0:args.rows].T.reshape(-1, 2)
    board = np.column_stack([grid, np.zeros(len(grid))]) * args.square_mm

    names, corner_sets, size = [], [], None
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"cannot read {path}")
        if size is not None and gray.shape[::-1] != size:
            raise ValueError(f"{path} has a different size: mixed modes")
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCornersSB(gray, pattern)
        if found:
            names.append(path.name)
            corner_sets.append(corners)
        else:
            print(f"board not found, skipped: {path.name}")

    if size is None:
        raise ValueError(f"no images in {args.images}")
    model, rms, depths = calibrate(
        corner_sets, board, size, args.calibration_id, args.medium
    )
    if args.ranges is not None:
        with args.ranges.open(newline="", encoding="utf-8") as handle:
            ruler = {
                row["image"]: float(row["ruler_range_mm"])
                for row in csv.DictReader(handle)
            }
        pairs = [
            (depth, ruler[name])
            for name, depth in zip(names, depths, strict=True)
            if name in ruler
        ]
        model = with_range_offset(
            model, [p[0] for p in pairs], [p[1] for p in pairs]
        )

    model.save(args.output)
    print(f"{len(names)} boards, reprojection RMS {rms:.3f} px")
    print(f"range offset {model.range_offset_mm:.1f} mm")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
