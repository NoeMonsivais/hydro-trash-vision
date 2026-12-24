"""Reference masks from source polygons.

Polygons use continuous coordinates with a half-open canvas, so the
center of pixel (row, col) sits at (col + 0.5, row + 0.5). A pixel
belongs to the mask when the polygon covers at least half of it. Filling
polygons directly with OpenCV would also paint their outline, which
inflates small objects by several percent.
"""

import cv2
import numpy as np

from vision.src.detection.dataset_v2.geometry import (
    Box,
    clip_box,
    polygons_to_xyxy,
)
from vision.src.detection.dataset_v2.manifest import AnnotationRecord

SUPERSAMPLING = 8
MIN_BOX_IOU = 0.9


def rasterize_polygons(
    polygons: tuple[tuple[float, ...], ...],
    width: int,
    height: int,
) -> np.ndarray:
    """Return the boolean union of all polygons on the image canvas."""
    canvas = np.zeros(
        (height * SUPERSAMPLING, width * SUPERSAMPLING), dtype=np.uint8
    )
    for polygon in polygons:
        points = np.asarray(polygon, dtype=float).reshape(-1, 1, 2)
        points = np.round(points * SUPERSAMPLING - 0.5).astype(np.int32)
        cv2.fillPoly(canvas, [points], 1)
    blocks = canvas.reshape(height, SUPERSAMPLING, width, SUPERSAMPLING)
    return blocks.mean(axis=(1, 3)) >= 0.5


def _box_iou(first: Box, second: Box) -> float:
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    shared = max(0.0, width) * max(0.0, height)
    areas = sum((b[2] - b[0]) * (b[3] - b[1]) for b in (first, second))
    return shared / (areas - shared)


def reference_mask(
    annotation: AnnotationRecord,
    width: int,
    height: int,
) -> tuple[np.ndarray | None, str | None]:
    """Return a usable mask, or None and the reason for excluding it.

    The checks catch polygons that disagree with their box. They cannot
    tell whether the annotator followed the object's outline.
    """
    if not annotation.detection_eligible:
        return None, "annotation not accepted for detection"
    if annotation.original_polygons is None:
        return None, "no valid polygon"
    if any(annotation.boundary_contact):
        return None, "object cut by the image border"

    extent = clip_box(
        polygons_to_xyxy(annotation.original_polygons), width, height
    )
    if extent is None or _box_iou(
        extent, annotation.visible_box
    ) < MIN_BOX_IOU:
        return None, "polygon and box disagree"

    mask = rasterize_polygons(annotation.original_polygons, width, height)
    if not mask.any():
        return None, "mask smaller than one pixel"
    return mask, None
