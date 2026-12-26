"""Compare restoration methods after the same amount of change.

Ajith et al. (2024) report how little their method changes a photo, not how
close it gets to a clean one. Here every method is weakened until it changes
the photo as much as they report, and then it is scored against the clean
reference photos of UIEB.
"""

import json

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from vision.src.restoration.color_unet import trained_models
from vision.src.restoration.dataset import DATASET_SOURCES, SPLITS_PATH
from vision.src.restoration.inference import ClassicalRestorer, CNNRestorer
from vision.src.restoration.paper_method import restore_paper_method
from vision.src.restoration.strength import (
    PUBLISHED_PSNR,
    apply_strength,
    strength_for_psnr,
)

TARGET_DB = float(np.mean(list(PUBLISHED_PSNR.values())))


def load_pair(name: str) -> list[np.ndarray]:
    """Read an underwater photo and its clean reference at 256x256."""
    pair = []
    for folder in DATASET_SOURCES["UIEB"]:
        image = cv2.imread(str(folder / name))
        if image is None:
            raise FileNotFoundError(folder / name)
        pair.append(cv2.resize(image, (256, 256)))
    return pair


def limit_change(photo: np.ndarray, restored: np.ndarray) -> np.ndarray:
    """Weaken a restoration until it changes the photo by TARGET_DB."""
    strength = strength_for_psnr(photo, restored, TARGET_DB)
    return apply_strength(photo, restored, strength)


def psnr_each(references: list, images: list) -> np.ndarray:
    """PSNR of every image against its own reference."""
    return np.array([
        peak_signal_noise_ratio(reference, image)
        for reference, image in zip(references, images)
    ])


def main() -> None:
    methods = {
        "classical": ClassicalRestorer().restore,
        "paper": restore_paper_method,
        "cnn": CNNRestorer().restore,
    }
    for name, model in trained_models().items():
        methods[name] = CNNRestorer(model=model).restore


    # The test photos are kept for the final table of the article.
    names = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))["UIEB"]["val"]
    photos, references = zip(*(load_pair(name) for name in names))
    before = psnr_each(references, photos)

    print(f"{len(names)} photos, {before.mean():.2f} dB without restoration")
    print("method       full  equal   gain  improved")
    for label, restore in methods.items():
        restored = [restore(photo) for photo in photos]
        limited = [limit_change(*pair) for pair in zip(photos, restored)]
        full = psnr_each(references, restored)
        equal = psnr_each(references, limited)
        gain = equal - before
        print(
            f"{label:10} {full.mean():6.2f} {equal.mean():6.2f} "
            f"{gain.mean():+6.2f} {np.mean(gain > 0):9.0%}"
        )


if __name__ == "__main__":
    main()
