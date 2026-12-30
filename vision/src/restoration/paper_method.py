"""Enhancement method of Ajith et al. (ICMIP 2024), rebuilt from its text.

Stage 1 removes noise, stage 2 raises the contrast and stage 3 corrects the
color. The authors did not publish code and the text leaves some values open.
There are two sets of them:

TUNED      favors the method against clean photos. Every comparison uses it,
           so that the method competes at its best.
PUBLISHED  imitates the result they show in their Figure 2.

Running this module on their six TrashCan frames compares PUBLISHED with
their Table 1. We only get close to their final PSNR when it is computed with
8-bit integers. They may have done so, but they have not confirmed it.
"""

import sys
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from vision.src.restoration.classical import clahe_per_channel
from vision.src.restoration.strength import PUBLISHED_PSNR

# Values given in the paper.
SIGMA_COLOR = 90
SIGMA_SPACE = 65
MAX_RED_GAIN = 1.5


class Settings(NamedTuple):
    """Values left open: the text only says the diameter goes from 3 to 7."""

    diameter: int
    rayleigh_scale: float
    stretch_range: bool  # spread the levels of each channel before the curve
    clahe_clip_limit: float


# Among the best of 129 combinations on 120 UIEB training photos.
TUNED = Settings(3, 0.4, True, 0.5)

# The closest of 2646 combinations to the can of their Figure 2.
PUBLISHED = Settings(5, 0.29, False, 3.0)

# PSNR against the original after stage 1 (their Table 1). The rows of frames
# 105 and 112 seem to be exchanged there: ours match if they are swapped.
PUBLISHED_STAGE1_PSNR = {
    "vid_000002_frame0000022": 37.92,
    "vid_000102_frame0000027": 34.19,
    "vid_000105_frame0000037": 38.39,
    "vid_000112_frame0000044": 35.99,
    "vid_000116_frame0000032": 38.78,
    "vid_000138_frame0000017": 37.02,
}


def remove_noise(
    image: np.ndarray, settings: Settings = TUNED
) -> np.ndarray:
    """Stage 1: smooth flat areas while keeping the edges."""
    return cv2.bilateralFilter(
        image, settings.diameter, SIGMA_COLOR, SIGMA_SPACE
    )


def rayleigh_stretch(
    image: np.ndarray, settings: Settings = TUNED
) -> np.ndarray:
    """Stage 2: apply the Rayleigh curve to each channel."""
    stretched = np.empty_like(image)

    for channel in range(3):
        values = image[:, :, channel]
        low, high = 0, 255
        if settings.stretch_range:
            low, high = np.percentile(values, [1, 99])
        level = np.clip((values - low) / max(high - low, 1), 0, 0.999)
        curve = settings.rayleigh_scale * np.sqrt(-2 * np.log(1 - level))
        stretched[:, :, channel] = np.clip(255 * curve, 0, 255)

    return stretched


def balance_color(image: np.ndarray) -> np.ndarray:
    """Stage 3: gray world, without multiplying red by more than 1.5."""
    means = image.reshape(-1, 3).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-6)
    gains[2] = min(gains[2], MAX_RED_GAIN)  # OpenCV order: blue, green, red
    return np.clip(image * gains, 0, 255).astype(np.uint8)


def restore_paper_method(
    image: np.ndarray, settings: Settings = TUNED
) -> np.ndarray:
    """Run the three stages on a BGR uint8 image."""
    stretched = rayleigh_stretch(remove_noise(image, settings), settings)
    contrasted = clahe_per_channel(stretched, settings.clahe_clip_limit)
    return balance_color(contrasted)


def psnr_8_bits(original: np.ndarray, restored: np.ndarray) -> float:
    """PSNR as it comes out when uint8 images are subtracted directly.

    An 8-bit integer starts again from 0 after 255, so the squared error of
    a pixel never exceeds 255 and two very different images still get about
    28 dB. It is here to explain their table, not to compare methods.
    """
    error = np.mean((original - restored) ** 2)
    return float(10 * np.log10(255**2 / error))


def main(frames_dir: Path) -> None:
    rows = []
    for name, stage1_db in PUBLISHED_STAGE1_PSNR.items():
        original = cv2.imread(str(frames_dir / f"{name}.jpg"))
        if original is None:
            raise FileNotFoundError(f"{name}.jpg is not in {frames_dir}")

        denoised = remove_noise(original, PUBLISHED)
        final = restore_paper_method(original, PUBLISHED)
        rows.append([
            stage1_db,
            peak_signal_noise_ratio(original, denoised),
            PUBLISHED_PSNR[name],
            psnr_8_bits(original, final),
            peak_signal_noise_ratio(original, final),
        ])

    print(f"{'':24} {'stage 1':>13} {'stage 3':>14}")
    print(f"{'frame':24}  paper   ours  paper 8 bits   true")
    labels = [*PUBLISHED_STAGE1_PSNR, "mean"]
    for label, row in zip(labels, [*rows, np.mean(rows, axis=0)]):
        print(f"{label:24}" + "".join(f"{value:7.1f}" for value in row))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
