"""Mask providers: from a detection box to the pixels of the object."""

from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from vision.src.core.contracts import Detection, FramePacket


class MaskProvider(Protocol):
    """Returns a boolean full-frame mask, or None when it fails."""

    mask_id: str

    def segment(
        self,
        detection: Detection,
        frame: FramePacket,
    ) -> np.ndarray | None:
        ...


def _box_slices(
    detection: Detection,
    frame: FramePacket,
) -> tuple[slice, slice]:
    x1, y1, x2, y2 = detection.bbox_xyxy
    left, top = max(0, round(x1)), max(0, round(y1))
    right = min(frame.width, max(left + 1, round(x2)))
    bottom = min(frame.height, max(top + 1, round(y2)))
    return slice(top, bottom), slice(left, right)


class BoxMask:
    """Fill the whole box. Lower baseline: it overestimates area."""

    mask_id = "box"

    def segment(
        self,
        detection: Detection,
        frame: FramePacket,
    ) -> np.ndarray | None:
        mask = np.zeros((frame.height, frame.width), dtype=bool)
        mask[_box_slices(detection, frame)] = True
        return mask


class GrabCutMask:
    """GrabCut initialized with the box, as in Ajith et al. (2024)."""

    mask_id = "grabcut"

    def __init__(self, iterations: int = 5, margin: float = 0.15) -> None:
        if iterations < 1 or margin <= 0:
            raise ValueError("iterations and margin must be positive")
        self._iterations = iterations
        self._margin = margin

    def segment(
        self,
        detection: Detection,
        frame: FramePacket,
    ) -> np.ndarray | None:
        rows, cols = _box_slices(detection, frame)
        pad_y = max(2, round((rows.stop - rows.start) * self._margin))
        pad_x = max(2, round((cols.stop - cols.start) * self._margin))
        top, left = max(0, rows.start - pad_y), max(0, cols.start - pad_x)
        crop = frame.image[
            top:rows.stop + pad_y, left:cols.stop + pad_x
        ].copy()

        labels = np.full(crop.shape[:2], cv2.GC_BGD, dtype=np.uint8)
        labels[
            rows.start - top:rows.stop - top,
            cols.start - left:cols.stop - left,
        ] = cv2.GC_PR_FGD
        if np.all(labels == cv2.GC_PR_FGD):
            return None  # The box fills the frame: no background sample.

        cv2.setRNGSeed(0)
        background, foreground = np.zeros((1, 65)), np.zeros((1, 65))
        cv2.grabCut(
            crop, labels, None, background, foreground,
            self._iterations, cv2.GC_INIT_WITH_MASK,
        )
        found = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
        if not found.any():
            return None
        mask = np.zeros((frame.height, frame.width), dtype=bool)
        mask[top:top + crop.shape[0], left:left + crop.shape[1]] = found
        return mask


class SamMask:
    """Segment Anything prompted with the detection box.

    It needs no training on this project's data. ``mobile_sam.pt`` runs
    on a CPU; Ultralytics downloads it when the file is missing.
    """

    mask_id = "mobile_sam"

    def __init__(
        self,
        checkpoint: Path | str = "mobile_sam.pt",
        *,
        model: Any | None = None,
        device: str = "cpu",
    ) -> None:
        if model is None:
            # Imported here so the other providers do not need PyTorch.
            from ultralytics import SAM

            model = SAM(str(checkpoint))
        self._model = model
        self._device = device

    def segment(
        self,
        detection: Detection,
        frame: FramePacket,
    ) -> np.ndarray | None:
        result = self._model.predict(
            frame.image.copy(),
            bboxes=[list(detection.bbox_xyxy)],
            device=self._device,
            verbose=False,
        )[0]
        if result.masks is None or len(result.masks.data) == 0:
            return None
        mask = result.masks.data[0].cpu().numpy().astype(bool)
        if mask.shape != (frame.height, frame.width):
            raise RuntimeError("SAM returned a mask of another size")
        return mask if mask.any() else None
