"""
Reimplementation of the enhancement stage of Ajith et al. (ICMIP 2024),
"Revitalising Ocean Ecosystems", doi:10.1145/3665026.3665034.

Stages, in the order given by the paper:
1. Bilateral filter (sigmaColor=90, sigmaSpace=65, diameter in 3-7).
2. Rayleigh stretching followed by CLAHE.
3. Gray World white balance with the red gain limited to 1.5.

The paper does not publish code. These choices are ours, because the text
does not specify them: a diameter of 5, Rayleigh stretching applied per
channel through its cumulative distribution (scale 0.35), and CLAHE on the L
channel with clip limit 2.0 and an 8x8 grid. Results obtained with this file
are those of a reimplementation, not of the authors' software.
"""

import cv2
import numpy as np

from vision.src.restoration.classical import clahe_per_channel

MAX_RED_GAIN = 1.5


def rayleigh_stretch(img: np.ndarray, scale: float = 0.35) -> np.ndarray:
    """Remap each channel so its histogram follows a Rayleigh distribution."""
    result = np.empty_like(img)

    for c in range(3):
        histogram = np.bincount(img[:, :, c].ravel(), minlength=256)
        # Midpoint CDF: stays strictly inside (0, 1), so the log is finite.
        cdf = (np.cumsum(histogram) - 0.5 * histogram) / histogram.sum()
        cdf = np.clip(cdf, 1e-6, 1 - 1e-6)

        rayleigh = scale * np.sqrt(-2.0 * np.log(1.0 - cdf))
        table = np.clip(rayleigh * 255.0, 0, 255).astype(np.uint8)
        result[:, :, c] = table[img[:, :, c]]

    return result


def limited_gray_world(img: np.ndarray) -> np.ndarray:
    """Gray World white balance with the red gain limited to 1.5."""
    means = img.reshape(-1, 3).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-6)
    gains[2] = min(gains[2], MAX_RED_GAIN)  # BGR order: index 2 is red

    return np.clip(img * gains, 0, 255).astype(np.uint8)


def restore_reference_pipeline(img: np.ndarray, diameter: int = 5) -> np.ndarray:
    """Run the three stages on a BGR uint8 image."""
    denoised = cv2.bilateralFilter(img, diameter, 90, 65)
    contrast = clahe_per_channel(rayleigh_stretch(denoised))
    return limited_gray_world(contrast)
