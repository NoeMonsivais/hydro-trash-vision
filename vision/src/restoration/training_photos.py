"""Photos to train the restoration network, in random batches.

Sea: the pairs of UIEB. Tank: the turbid photos of TUB, each with the photo
of the same scene and camera in clear water. All the tank photos share the
tank and the framing, and a network can learn to draw them. So each one is
cut at a random place every time it is used.

Running this module saves a batch as a picture, to check it by eye.
"""

import csv
import json

import cv2
import numpy as np

from vision.src.restoration.compare_turbidity import CAMERAS, TUB
from vision.src.restoration.dataset import DATA_ROOT, DATASET_SOURCES, SPLITS_PATH

# Scenes 1, 2, 7, 12, 14 and 26 are left out because their clear photo is
# hazy, and 3, 5, 6, 21, 25 and 28 because they are the test.
TANK_SCENES = {
    "train": (4, 8, 10, 11, 13, 15, 16, 17, 19, 22, 23, 27, 29, 30, 31, 32, 33),
    "val": (9, 18, 20, 24),
}
MAX_NTU = 25  # above this almost nothing is visible
MIN_CUT = 0.35  # smallest cut, as a fraction of each side
SIZE = (256, 256)  # input of the network
PICTURE = DATA_ROOT.parent / "processed" / "training_batch.png"

Pair = tuple[np.ndarray, np.ndarray]  # degraded and clean, BGR


def load_sea(split: str) -> list[Pair]:
    """Load the UIEB pairs of a split."""
    names = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))["UIEB"][split]
    pairs = []
    for name in names:
        pair = [cv2.imread(str(side / name)) for side in DATASET_SOURCES["UIEB"]]
        if any(photo is None for photo in pair):
            raise FileNotFoundError(f"{name} of UIEB is missing")
        pairs.append(tuple(cv2.resize(photo, SIZE) for photo in pair))
    return pairs


def load_tank(split: str) -> list[Pair]:
    """Load the TUB pairs of a split.

    Training also pairs the clear photo with itself, so that the network
    learns to leave clear water alone.
    """
    with open(TUB / "av_turbidity.csv", encoding="utf-8") as file:
        ntu = {
            (row["Exp_id"], int(row["stage"])): float(row["avg"])
            for row in csv.DictReader(file)
        }

    pairs = []
    for scene in TANK_SCENES[split]:
        for camera in CAMERAS:
            clear = None
            for stage in range(1, 11):  # stage 1 is clear water
                if ntu[f"Exp{scene}", stage] > MAX_NTU:
                    continue
                name = f"Exp{scene}_Cam{camera}_Stage{stage:02d}.jpg"
                photo = cv2.imread(str(TUB / "images" / name))
                if photo is None:
                    raise FileNotFoundError(f"{name} of TUB is missing")
                photo = cv2.resize(
                    photo, (640, 360), interpolation=cv2.INTER_AREA
                )
                if stage == 1:
                    clear = photo
                if stage > 1 or split == "train":
                    pairs.append((photo, clear))
    return pairs


def cut(photo: np.ndarray, scale: float, down: float, right: float) -> np.ndarray:
    """Cut a part of the photo and resize it to the input of the network."""
    height, width = photo.shape[:2]
    rows, columns = int(height * scale), int(width * scale)
    top, left = int((height - rows) * down), int((width - columns) * right)
    part = photo[top : top + rows, left : left + columns]
    return cv2.resize(part, SIZE, interpolation=cv2.INTER_AREA)


def random_batch(
    sea: list[Pair], tank: list[Pair], seed: int, step: int, size: int = 16
) -> Pair:
    """Draw a batch that is, on average, half sea and half tank.

    Both photos of a pair get the same cut, turn and flip. The same seed and
    step always give the same batch, so that a training can be repeated.
    """
    rng = np.random.default_rng((seed, step))
    sources = np.arange(len(sea)), len(sea) + np.arange(len(tank))
    chosen = [
        rng.choice(sources[source])
        for source in rng.choice(2, size=size, p=[0.5, 0.5])
    ]
    turns = rng.integers(0, 4, size=size)
    flips = rng.random(size) < 0.5
    cuts = np.random.default_rng(chosen)  # apart, as in the runs of the README

    batch = []
    for index, turn, flip in zip(chosen, turns, flips):
        if index < len(sea):
            pair = sea[index]
        else:
            place = cuts.uniform(MIN_CUT, 1), cuts.random(), cuts.random()
            pair = [cut(photo, *place) for photo in tank[index - len(sea)]]
        pair = [np.rot90(photo, turn) for photo in pair]
        batch.append([photo[:, ::-1] if flip else photo for photo in pair])

    degraded, clean = (np.stack(side) for side in zip(*batch))
    return degraded, clean


def main() -> None:
    sea, tank = load_sea("train"), load_tank("train")
    print(f"{len(sea)} sea pairs and {len(tank)} tank pairs")
    degraded, clean = random_batch(sea, tank, seed=0, step=0, size=8)
    PICTURE.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PICTURE), np.vstack([np.hstack(degraded), np.hstack(clean)]))
    print(f"Degraded above and clean below, in {PICTURE}")


if __name__ == "__main__":
    main()
