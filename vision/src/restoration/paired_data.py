"""
Paired UIEB/EUVP images for training and comparing restoration models.

Uses the same fixed splits and the same 256x256 bilinear resize as dataset.py,
so results stay comparable with the ones already documented. Two things
differ: the image folders are located by name under any root (Kaggle mounts
datasets with extra parent folders), and every split is decoded once into
memory, because decoding full-size UIEB images each epoch is the slow part.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

VISION_ROOT = Path(__file__).resolve().parents[2]
SPLITS_PATH = VISION_ROOT / "configs" / "datasets_splits.json"
IMAGE_SIZE = 256

# Trailing path components that identify each (degraded, reference) folder.
FOLDER_SUFFIXES = {
    "UIEB": (("raw-890",), ("reference-890",)),
    "EUVP-underwater_imagenet": (
        ("underwater_imagenet", "trainA"),
        ("underwater_imagenet", "trainB"),
    ),
    "EUVP-underwater_scenes": (
        ("underwater_scenes", "trainA"),
        ("underwater_scenes", "trainB"),
    ),
    "EUVP-underwater_dark": (
        ("underwater_dark", "trainA"),
        ("underwater_dark", "trainB"),
    ),
}


def find_sources(
    data_root: Path, labels: list[str] | None = None
) -> dict[str, tuple[Path, Path]]:
    """Locate the folders of the given datasets (default: all) in data_root.

    Raises:
        FileNotFoundError: if any folder is missing, listing all of them.
    """
    labels = labels or list(FOLDER_SUFFIXES)
    wanted: dict[tuple[str, ...], Path | None] = {
        suffix: None for label in labels for suffix in FOLDER_SUFFIXES[label]
    }

    for current, _, filenames in os.walk(data_root, followlinks=True):
        if not filenames:
            continue
        parts = Path(current).parts
        for suffix, found in wanted.items():
            if found is None and parts[-len(suffix):] == suffix:
                wanted[suffix] = Path(current)

    missing = ["/".join(suffix) for suffix, path in wanted.items() if path is None]
    if missing:
        raise FileNotFoundError(
            f"Folders not found under {data_root}: {', '.join(missing)}"
        )

    return {
        label: tuple(wanted[suffix] for suffix in FOLDER_SUFFIXES[label])
        for label in labels
    }


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"OpenCV could not read image: {path}")
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class PairedImages:
    """One split held in memory as uint8 RGB tensors of shape (N, 3, H, W)."""

    def __init__(
        self,
        split: str,
        data_root: Path,
        splits_path: Path = SPLITS_PATH,
        limit_per_source: int | None = None,
        labels: list[str] | None = None,
    ):
        sources = find_sources(data_root, labels)
        splits = json.loads(splits_path.read_text(encoding="utf-8"))

        self.labels: list[str] = []
        self.filenames: list[str] = []
        for label in sources:
            for filename in splits[label][split][:limit_per_source]:
                self.labels.append(label)
                self.filenames.append(filename)

        shape = (len(self.labels), 3, IMAGE_SIZE, IMAGE_SIZE)
        self.degraded = torch.empty(shape, dtype=torch.uint8)
        self.reference = torch.empty(shape, dtype=torch.uint8)

        def load(index: int) -> None:
            folders = sources[self.labels[index]]
            for folder, target in zip(folders, (self.degraded, self.reference)):
                rgb = _read_rgb(folder / self.filenames[index])
                target[index] = torch.from_numpy(rgb).permute(2, 0, 1)

        with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
            list(pool.map(load, range(len(self))))

    def __len__(self) -> int:
        return len(self.labels)

    def indices_by_source(self) -> dict[str, np.ndarray]:
        labels = np.array(self.labels)
        return {
            str(label): np.flatnonzero(labels == label)
            for label in dict.fromkeys(self.labels)
        }

    def batch(
        self, indices: np.ndarray, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (degraded, reference) as float32 tensors in [0, 1]."""
        index = torch.as_tensor(indices)
        return (
            self.degraded[index].to(device).float() / 255.0,
            self.reference[index].to(device).float() / 255.0,
        )


def augment_pair(
    degraded: torch.Tensor,
    reference: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one random flip/rotation per image, identical for both sides.

    Only geometry changes. Color jitter would alter the very relation between
    degraded and reference colors that the model has to learn.
    """
    pair = torch.cat([degraded, reference], dim=1).clone()
    turns = rng.integers(0, 4, size=len(pair))
    flips = rng.random(len(pair)) < 0.5

    for i in range(len(pair)):
        image = torch.rot90(pair[i], int(turns[i]), dims=(1, 2))
        pair[i] = image.flip(2) if flips[i] else image

    return pair[:, :3], pair[:, 3:]
