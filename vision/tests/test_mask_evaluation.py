"""Synthetic tests for reference masks and the provider comparison."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from vision.src.core.contracts import CLASS_NAMES, Detection, FramePacket
from vision.src.detection.dataset_v2.masks import (
    rasterize_polygons,
    reference_mask,
)
from vision.src.mass_estimation import evaluate_masks
from vision.src.mass_estimation.evaluate_masks import (
    MaskScore,
    score_providers,
    select_objects,
    summarize,
)
from vision.src.mass_estimation.segmentation import (
    BoxMask,
    GrabCutMask,
    SamMask,
)

TRIANGLE = (20.0, 20.0, 100.0, 20.0, 100.0, 80.0)


def write_trashcan(root, videos=30, frames=4):
    """Bright triangles on dark images, one object per image."""
    entries = {"train": [], "val": []}
    labels = {"train": [], "val": []}
    number = 0
    for video in range(videos):
        for frame in range(frames):
            number += 1
            split = "val" if frame == 3 else "train"
            name = f"vid_{video:06d}_frame{frame:07d}.jpg"
            (root / split).mkdir(parents=True, exist_ok=True)
            picture = np.full((120, 160, 3), (90, 60, 30), dtype=np.uint8)
            # Unique brightness keeps every file distinct.
            picture[100:, :40] = number
            points = np.array(TRIANGLE).reshape(-1, 1, 2).astype(np.int32)
            cv2.fillPoly(picture, [points], (200, 210, 220))
            cv2.imwrite(str(root / split / name), picture)
            entries[split].append({
                "id": number, "file_name": name, "width": 160, "height": 120
            })
            labels[split].append({
                "id": number, "image_id": number,
                "category_id": (video + frame) % 9,
                "bbox": [20, 20, 80, 60], "segmentation": [list(TRIANGLE)],
            })
    for split in ("train", "val"):
        (root / f"instances_{split}_trashcan.json").write_text(json.dumps({
            "images": entries[split], "annotations": labels[split],
            "categories": [
                {"id": i, "name": n} for i, n in enumerate(CLASS_NAMES)
            ],
        }))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("source") / "TrashCan"
    write_trashcan(root)
    images, annotations, frozen, _ = evaluate_masks.build(root, {})
    return root, images, annotations, frozen


def test_raster_area_is_not_inflated_by_the_outline():
    square = ((10.0, 10.0, 20.0, 10.0, 20.0, 20.0, 10.0, 20.0),)
    mask = rasterize_polygons(square, 40, 30)
    assert mask.shape == (30, 40)
    assert mask.sum() == 100
    assert mask[10:20, 10:20].all()
    assert rasterize_polygons((TRIANGLE,), 160, 120).sum() == pytest.approx(
        80 * 60 / 2, rel=0.02
    )


def test_raster_joins_parts_without_counting_overlap_twice():
    first = (0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0)
    second = (5.0, 0.0, 15.0, 0.0, 15.0, 10.0, 5.0, 10.0)
    assert rasterize_polygons((first, second), 20, 20).sum() == 150


def test_reference_mask_explains_exclusions(dataset):
    _, _, annotations, _ = dataset
    good = annotations[0]
    assert reference_mask(good, 160, 120)[1] is None
    cases = {
        "border": replace(
            good, boundary_contact=(True, False, False, False)
        ),
        "polygon": replace(good, original_polygons=None),
        "disagree": replace(
            good, original_polygons=((20.0, 20.0, 50.0, 20.0, 50.0, 40.0),)
        ),
        "accepted": replace(good, detection_eligible=False),
    }
    for word, item in cases.items():
        mask, reason = reference_mask(item, 160, 120)
        assert mask is None
        assert word in reason


def test_selection_uses_only_validation_waste(dataset):
    _, images, annotations, _ = dataset
    chosen, _ = select_objects(images, annotations, None)
    assert chosen
    assert {image.final_split for image, _, _ in chosen} == {"val"}
    assert "rov" not in {item.source_class_name for _, item, _ in chosen}


def test_selection_covers_groups_before_repeating(dataset):
    _, images, annotations, _ = dataset
    everything, _ = select_objects(images, annotations, None)
    groups = {image.group_id for image, _, _ in everything}
    chosen, _ = select_objects(images, annotations, len(groups))
    assert {image.group_id for image, _, _ in chosen} == groups
    assert [a.annotation_id for _, a, _ in chosen] == [
        a.annotation_id
        for _, a, _ in select_objects(images, annotations, len(groups))[0]
    ]


def test_scores_measure_the_box_bias(dataset):
    root, images, annotations, _ = dataset
    objects, _ = select_objects(images, annotations, 6)
    scores = score_providers(objects, [BoxMask(), GrabCutMask()], root)
    box, grabcut = (
        summarize([s for s in scores if s.provider == name])
        for name in ("box", "grabcut")
    )
    # A right triangle covers half of its box.
    assert box["median_area_ratio"] == pytest.approx(2.0, rel=0.03)
    assert box["mean_iou"] == pytest.approx(0.5, abs=0.02)
    assert grabcut["mean_iou"] > 0.9


def test_missing_mask_counts_as_zero_iou():
    row = MaskScore("x", "a", "g1", "trash_metal", 100, 0.8, 1.1, 5.0)
    lost = replace(row, group_id="g2", iou=0.0, area_ratio=0.0)
    summary = summarize([row, lost])
    assert summary["mean_iou"] == pytest.approx(0.4)
    assert summary["median_area_ratio"] == pytest.approx(1.1)
    assert summary["no_mask"] == 1


class _FakeSam:
    def __init__(self, mask):
        self.mask = mask
        self.boxes = None

    def predict(self, image, *, bboxes, device, verbose):
        self.boxes = bboxes
        if self.mask is None:
            return [SimpleNamespace(masks=None)]
        torch = pytest.importorskip("torch")
        data = torch.from_numpy(self.mask[None])
        return [SimpleNamespace(masks=SimpleNamespace(data=data))]


def test_sam_adapter():
    frame = FramePacket(np.zeros((20, 30, 3), np.uint8), "f", "s", "image")
    detection = Detection(3, 1.0, (2.0, 3.0, 12.0, 13.0))
    truth = np.zeros((20, 30), dtype=bool)
    truth[4:10, 4:10] = True
    fake = _FakeSam(truth)
    np.testing.assert_array_equal(
        SamMask(model=fake).segment(detection, frame), truth
    )
    assert fake.boxes == [[2.0, 3.0, 12.0, 13.0]]
    assert SamMask(model=_FakeSam(None)).segment(detection, frame) is None
    with pytest.raises(RuntimeError, match="size"):
        SamMask(model=_FakeSam(truth[:10])).segment(detection, frame)


def test_command_writes_the_report(dataset, tmp_path, monkeypatch, capsys):
    root, _, _, frozen = dataset
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(frozen))
    monkeypatch.setattr(evaluate_masks, "SOURCE_ROOT", root)
    monkeypatch.setattr(evaluate_masks, "SPLIT_PATH", split_path)
    monkeypatch.setattr(
        evaluate_masks, "MERGES_PATH", tmp_path / "missing.json"
    )
    argv = ["evaluate_masks", "--limit", "5", "--providers", "box",
            "grabcut", "--output", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", argv)
    evaluate_masks.main()
    report = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert set(report["providers"]) == {"box", "grabcut"}
    assert report["providers"]["box"]["all"]["objects"] == 5
    assert "grabcut" in capsys.readouterr().out

    split_path.write_text("{}")
    with pytest.raises(SystemExit, match="differs"):
        evaluate_masks.main()
