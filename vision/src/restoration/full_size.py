"""Restore photos of any size with a network trained at 256x256.

On a larger photo the network sees less of the scene at a time, and in turbid
water it restores less. Here it always sees the whole photo at 256x256. What
it changed is written as a gain and an offset around each pixel, and those are
enlarged and applied to the original photo, which keeps its fine detail.

This is the fast guided filter of He and Sun (2015).
"""

from collections.abc import Callable

import cv2
import numpy as np

SIZE = 256  # the size of the training photos
WINDOW = (9, 9)
MIN_VARIANCE = 1e-4  # keeps the gain low where the photo is flat


def restore_full_size(
    photo: np.ndarray, restore: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Restore a BGR photo at 256x256 and transfer the change to all of it."""
    small = cv2.resize(photo, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    before = small.astype(np.float32) / 255
    after = restore(small).astype(np.float32) / 255

    # Least squares in a window around each pixel: after = gain*before + offset
    mean_before = cv2.blur(before, WINDOW)
    mean_after = cv2.blur(after, WINDOW)
    covariance = cv2.blur(before * after, WINDOW) - mean_before * mean_after
    variance = cv2.blur(before * before, WINDOW) - mean_before**2
    gain = covariance / (variance + MIN_VARIANCE)
    offset = mean_after - gain * mean_before

    height, width = photo.shape[:2]
    gain, offset = (
        cv2.resize(cv2.blur(part, WINDOW), (width, height))
        for part in (gain, offset)
    )
    restored = gain * (photo.astype(np.float32) / 255) + offset
    return np.clip(np.rint(restored * 255), 0, 255).astype(np.uint8)
