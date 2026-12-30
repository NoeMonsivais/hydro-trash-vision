"""Compare restoration methods after the same amount of change.

A strong method can win only because it changes the photo more. Here, on each
photo, every method is weakened until it changes it as little as the mildest
of them. Then it is scored against the clean reference photos of UIEB.
"""

import json

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from vision.src.restoration.color_unet import trained_models
from vision.src.restoration.dataset import DATASET_SOURCES, SPLITS_PATH
from vision.src.restoration.inference import ClassicalRestorer, CNNRestorer
from vision.src.restoration.paper_method import restore_paper_method
from vision.src.restoration.strength import apply_strength, strength_for_psnr


def load_pair(name: str) -> list[np.ndarray]:
    """Read an underwater photo and its clean reference at 256x256."""
    pair = []
    for folder in DATASET_SOURCES["UIEB"]:
        image = cv2.imread(str(folder / name))
        if image is None:
            raise FileNotFoundError(folder / name)
        pair.append(cv2.resize(image, (256, 256)))
    return pair


def equal_change(photo: np.ndarray, restored: list) -> list[np.ndarray]:
    """Weaken every restoration of a photo to the change of the mildest one."""
    mildest = max(peak_signal_noise_ratio(photo, image) for image in restored)
    return [
        apply_strength(photo, image, strength_for_psnr(photo, image, mildest))
        for image in restored
    ]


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

    restored = {
        label: [restore(photo) for photo in photos]
        for label, restore in methods.items()
    }
    limited = [
        equal_change(photo, versions)
        for photo, *versions in zip(photos, *restored.values())
    ]

    print(f"{len(names)} photos, {before.mean():.2f} dB without restoration")
    print("method       full  equal   gain  improved")
    for label, images in zip(restored, zip(*limited)):
        full = psnr_each(references, restored[label])
        equal = psnr_each(references, images)
        gain = equal - before
        print(
            f"{label:10} {full.mean():6.2f} {equal.mean():6.2f} "
            f"{gain.mean():+6.2f} {np.mean(gain > 0):9.0%}"
        )


if __name__ == "__main__":
    main()
