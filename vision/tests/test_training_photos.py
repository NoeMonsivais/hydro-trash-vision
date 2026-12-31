"""Tests for the photos that train the restoration network."""

import json

import cv2
import numpy as np

from vision.src.restoration import training_photos
from vision.src.restoration.training_photos import cut, random_batch

RNG = np.random.default_rng(0)


def make_pairs(count: int, height: int, width: int) -> list:
    """Pairs whose clean photo is the degraded one plus 100."""
    photos = RNG.integers(0, 100, (count, height, width, 3), dtype=np.uint8)
    return [(photo, photo + 100) for photo in photos]


SEA = make_pairs(3, 256, 256)
TANK = make_pairs(3, 360, 640)


def test_both_photos_of_a_pair_are_moved_together():
    degraded, clean = random_batch(SEA, TANK, seed=0, step=0)
    assert degraded.shape == clean.shape == (16, 256, 256, 3)

    # Averaging the pixels of a cut can round each photo differently by one.
    difference = clean.astype(int) - degraded
    assert np.abs(difference - 100).max() <= 1


def test_a_step_can_be_repeated():
    first, _ = random_batch(SEA, TANK, seed=0, step=5)
    again, _ = random_batch(SEA, TANK, seed=0, step=5)
    other, _ = random_batch(SEA, TANK, seed=0, step=6)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_half_of_the_photos_are_from_the_tank():
    sea = [(np.zeros((256, 256, 3), np.uint8),) * 2]
    tank = [(np.full((360, 640, 3), 255, np.uint8),) * 2] * 9
    batches = [random_batch(sea, tank, 0, step)[0] for step in range(40)]
    assert 0.45 < np.mean(batches) / 255 < 0.55


def test_cut_takes_the_requested_part():
    photo = np.zeros((360, 640, 3), dtype=np.uint8)
    photo[180:, 320:] = 255
    assert cut(photo, 0.5, 1, 1).min() == 255
    assert cut(photo, 0.5, 0, 0).max() == 0


def test_the_test_scenes_are_never_loaded():
    train, val = (set(training_photos.TANK_SCENES[s]) for s in ("train", "val"))
    assert not train & val
    assert not (train | val) & {3, 5, 6, 21, 25, 28}


def test_sea_pairs_follow_the_split(tmp_path, monkeypatch):
    sides = tmp_path / "raw", tmp_path / "reference"
    for side, value in zip(sides, (50, 90)):
        side.mkdir()
        for name in ("a.png", "b.png"):
            photo = np.full((20, 30, 3), value, dtype=np.uint8)
            cv2.imwrite(str(side / name), photo)
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"UIEB": {"train": ["a.png"], "val": ["b.png"]}}))

    monkeypatch.setitem(training_photos.DATASET_SOURCES, "UIEB", sides)
    monkeypatch.setattr(training_photos, "SPLITS_PATH", splits)
    (degraded, clean), = training_photos.load_sea("train")
    assert degraded.shape == (256, 256, 3)
    assert degraded.mean() == 50 and clean.mean() == 90


def test_tank_pairs_use_the_clear_photo_of_the_scene(tmp_path, monkeypatch):
    # Turbidity grows 6 NTU per stage, so stages 5 to 10 are above the limit.
    (tmp_path / "images").mkdir()
    rows = ["Exp_id,stage,avg,std"]
    for stage in range(1, 11):
        rows.append(f"Exp4,{stage},{6 * stage},0")
        photo = np.full((36, 64, 3), 10 * stage, dtype=np.uint8)
        name = f"Exp4_Cam1_Stage{stage:02d}.jpg"
        cv2.imwrite(str(tmp_path / "images" / name), photo)
    (tmp_path / "av_turbidity.csv").write_text("\n".join(rows))

    monkeypatch.setattr(training_photos, "TUB", tmp_path)
    monkeypatch.setattr(training_photos, "CAMERAS", (1,))
    monkeypatch.setattr(
        training_photos, "TANK_SCENES", {"train": (4,), "val": (4,)}
    )
    train = training_photos.load_tank("train")
    val = training_photos.load_tank("val")

    assert [photo.mean() for photo, _ in train] == [10, 20, 30, 40]
    assert [photo.mean() for photo, _ in val] == [20, 30, 40]
    assert all(clear.mean() == 10 for _, clear in train + val)
