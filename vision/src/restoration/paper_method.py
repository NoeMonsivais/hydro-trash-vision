"""Enhancement method of Ajith et al. (ICMIP 2024), rebuilt from its text.

Stage 1 removes noise, stage 2 raises the contrast and stage 3 corrects the
color. The authors did not publish code and the text leaves some values open.
We set them in favor of the method, so that it competes at its best.

Running this module on their six TrashCan frames compares the PSNR of our
version with the one they published.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from vision.src.restoration.classical import clahe_per_channel
from vision.src.restoration.strength import PUBLISHED_PSNR

# Values given in the paper.
SIGMA_COLOR = 90
SIGMA_SPACE = 65
MAX_RED_GAIN = 1.5

# Values left open: the text only says that the diameter goes from 3 to 7.
# These were among the best of 129 combinations on 120 UIEB training photos.
DIAMETER = 3
RAYLEIGH_SCALE = 0.4
CLAHE_CLIP_LIMIT = 0.5

# PSNR against the original after stage 1 (their Table 1).
PUBLISHED_STAGE1_PSNR = {
    "vid_000002_frame0000022": 37.92,
    "vid_000102_frame0000027": 34.19,
    "vid_000105_frame0000037": 38.39,
    "vid_000112_frame0000044": 35.99,
    "vid_000116_frame0000032": 38.78,
    "vid_000138_frame0000017": 37.02,
}


def remove_noise(image: np.ndarray) -> np.ndarray:
    """Stage 1: smooth flat areas while keeping the edges."""
    return cv2.bilateralFilter(image, DIAMETER, SIGMA_COLOR, SIGMA_SPACE)


def rayleigh_stretch(image: np.ndarray) -> np.ndarray:
    """Stage 2: use the full range of each channel, favoring dark levels."""
    stretched = np.empty_like(image)

    for channel in range(3):
        values = image[:, :, channel]
        low, high = np.percentile(values, [1, 99])
        level = np.clip((values - low) / max(high - low, 1), 0, 0.999)
        curve = RAYLEIGH_SCALE * np.sqrt(-2 * np.log(1 - level))
        stretched[:, :, channel] = np.clip(255 * curve, 0, 255)

    return stretched


def balance_color(image: np.ndarray) -> np.ndarray:
    """Stage 3: gray world, without multiplying red by more than 1.5."""
    means = image.reshape(-1, 3).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-6)
    gains[2] = min(gains[2], MAX_RED_GAIN)  # OpenCV order: blue, green, red
    return np.clip(image * gains, 0, 255).astype(np.uint8)


def restore_paper_method(image: np.ndarray) -> np.ndarray:
    """Run the three stages on a BGR uint8 image."""
    stretched = rayleigh_stretch(remove_noise(image))
    contrasted = clahe_per_channel(stretched, CLAHE_CLIP_LIMIT)
    return balance_color(contrasted)


def main(frames_dir: Path) -> None:
    rows = []
    for name, stage1_db in PUBLISHED_STAGE1_PSNR.items():
        original = cv2.imread(str(frames_dir / f"{name}.jpg"))
        if original is None:
            raise FileNotFoundError(f"{name}.jpg is not in {frames_dir}")

        denoised = remove_noise(original)
        final = restore_paper_method(original)
        rows.append([
            stage1_db,
            peak_signal_noise_ratio(original, denoised),
            PUBLISHED_PSNR[name],
            peak_signal_noise_ratio(original, final),
        ])

    print(f"{'':24} {'stage 1':>13} {'stage 3':>14}")
    print(f"{'frame':24}" + "  paper   ours" * 2)
    labels = [*PUBLISHED_STAGE1_PSNR, "mean"]
    for label, row in zip(labels, [*rows, np.mean(rows, axis=0)]):
        print(f"{label:24}" + "".join(f"{value:7.1f}" for value in row))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
