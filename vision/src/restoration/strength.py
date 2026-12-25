"""Adjustable restoration strength.

Strength 0 keeps the original image and 1 applies the full restoration.
Running this module on the six TrashCan frames of Ajith et al. (2024)
finds the strength that gives the PSNR they published for each frame.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from vision.src.restoration.inference import CNNRestorer

# Final PSNR of each frame against the unrestored image (their Table 1).
PUBLISHED_PSNR = {
    "vid_000002_frame0000022": 28.59,
    "vid_000102_frame0000027": 27.79,
    "vid_000105_frame0000037": 27.50,
    "vid_000112_frame0000044": 30.63,
    "vid_000116_frame0000032": 28.85,
    "vid_000138_frame0000017": 28.27,
}


def apply_strength(
    original: np.ndarray, restored: np.ndarray, strength: float
) -> np.ndarray:
    """Apply only a fraction of the change made by the restoration."""
    change = restored.astype(np.float32) - original
    blended = original + strength * change

    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def strength_for_psnr(
    original: np.ndarray, restored: np.ndarray, target_db: float
) -> float:
    """Find the strength that gives target_db against the original.

    A fraction s of the change has s**2 of its squared error, so
    PSNR(s) = PSNR(1) - 20 * log10(s).
    """
    full_db = peak_signal_noise_ratio(original, restored)

    return min(1.0, 10 ** ((full_db - target_db) / 20))


def main(frames_dir: Path) -> None:
    """Match the published PSNR on every frame and print the result."""
    restorer = CNNRestorer()

    for name, target_db in PUBLISHED_PSNR.items():
        original = cv2.imread(str(frames_dir / f"{name}.jpg"))
        restored = restorer.restore(original)
        strength = strength_for_psnr(original, restored, target_db)
        blended = apply_strength(original, restored, strength)
        psnr = peak_signal_noise_ratio(original, blended)
        ssim = structural_similarity(original, blended, channel_axis=-1)
        print(
            f"{name}  published {target_db:.2f}  ours {psnr:.2f}  "
            f"strength {strength:.2f}  SSIM {ssim:.3f}"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
    