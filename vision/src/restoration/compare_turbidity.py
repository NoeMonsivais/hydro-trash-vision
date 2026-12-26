"""Compare restoration methods as the water gets more turbid.

TUB (Aalborg University, CC BY 4.0) repeats each tank scene in clear water
and at nine turbidity levels, with fixed cameras. The clear photo is a real
reference, unlike those of UIEB, which people chose among the results of
several enhancement methods.

The clear water of that tank looks yellowish. So that no method wins or
loses because of that tint, every photo first gets the global color change
that brings it closest to the clear one.
"""

import csv

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from vision.src.restoration.color_unet import trained_models
from vision.src.restoration.color_unet import trained_models
from vision.src.restoration.dataset import DATA_ROOT
from vision.src.restoration.inference import ClassicalRestorer, CNNRestorer
from vision.src.restoration.paper_method import restore_paper_method

TUB = DATA_ROOT / "TUB"

# Scenes 3, 5, 6, 21, 25 and 28 are kept for the final table of the article.
SCENES = (9, 18, 20, 24)
CAMERAS = (1, 2, 3, 4)
BANDS = ((0, 8), (8, 18), (18, 25))  # NTU; above 25 almost nothing is visible


def read_photo(
    scene: int, camera: int, stage: int, size: tuple[int, int]
) -> np.ndarray:
    path = TUB / "images" / f"Exp{scene}_Cam{camera}_Stage{stage:02d}.jpg"
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def load_photos(
    size: tuple[int, int] = (256, 256)
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Return the turbidity, turbid photo and clear photo of each pair."""
    with open(TUB / "av_turbidity.csv", encoding="utf-8") as file:
        ntu = {
            (row["Exp_id"], int(row["stage"])): float(row["avg"])
            for row in csv.DictReader(file)
        }

    photos = []
    for scene in SCENES:
        for camera in CAMERAS:
            clear = read_photo(scene, camera, 1, size)
            for stage in range(2, 11):
                turbidity = ntu[f"Exp{scene}", stage]
                if turbidity < BANDS[-1][1]:
                    turbid = read_photo(scene, camera, stage, size)
                    photos.append((turbidity, turbid, clear))
    return photos


def match_color(image: np.ndarray, clear: np.ndarray) -> np.ndarray:
    """Apply the single color change that brings image closest to clear."""
    pixels = np.column_stack([image.reshape(-1, 3), np.ones(image.size // 3)])
    target = clear.reshape(-1, 3).astype(float)

    # Least squares: the 3x3 color matrix and offset with the smallest error.
    change = np.linalg.lstsq(pixels.T @ pixels, pixels.T @ target, rcond=None)
    matched = np.clip(np.rint(pixels @ change[0]), 0, 255)
    return matched.reshape(image.shape).astype(np.uint8)


def main() -> None:
    methods = {
        "untouched": lambda photo: photo,
        "classical": ClassicalRestorer().restore,
        "paper": restore_paper_method,
        "cnn": CNNRestorer().restore,
    }
    for name, model in trained_models().items():
        methods[name] = CNNRestorer(model=model).restore


    turbidity, turbid, clear = zip(*load_photos())
    turbidity = np.array(turbidity)

    print(f"{len(turbid)} photos, PSNR in dB against clear water")
    print(f"{'NTU':10}" + "".join(f"{f'{a}-{b}':>8}" for a, b in BANDS))
    for label, restore in methods.items():
        matched = [match_color(restore(a), b) for a, b in zip(turbid, clear)]
        psnr = np.array([
            peak_signal_noise_ratio(b, a) for a, b in zip(matched, clear)
        ])
        means = [
            psnr[(turbidity >= low) & (turbidity < high)].mean()
            for low, high in BANDS
        ]
        print(f"{label:10}" + "".join(f"{mean:8.1f}" for mean in means))


if __name__ == "__main__":
    main()
