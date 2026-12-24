"""Synthetic tests for dataset-v2 policy, YOLO export, and build."""

import json
from dataclasses import replace

import pytest
from PIL import Image

from vision.src.core.contracts import CLASS_NAMES
from vision.src.detection.dataset_v2 import build as build_module
from vision.src.detection.dataset_v2.build import (
    build,
    load_group_merges,
    merge_groups,
)
from vision.src.detection.dataset_v2.export_yolo import export_yolo
from vision.src.detection.dataset_v2.policy import apply_trashcan_policy

CATEGORIES = (*CLASS_NAMES, "animal_fish", "mystery")


def write_source(root, boxes_by_video):
    """Write a TrashCan tree: {video: [(category, coco_box) or None, ...]}."""
    images = {"train": [], "val": []}
    annotations = {"train": [], "val": []}
    number = 0
    for video, frames in boxes_by_video.items():
        for frame, item in enumerate(frames):
            number += 1
            split = "val" if frame % 4 == 3 else "train"
            name = f"vid_{video:06d}_frame{frame:07d}.jpg"
            (root / split).mkdir(parents=True, exist_ok=True)
            # A binary pattern keeps every JPEG distinct after compression.
            picture = Image.new("RGB", (480, 270))
            for bit in range(8):
                if number >> bit & 1:
                    picture.paste((255, 255, 255), (bit * 48, 0, bit * 48 + 48, 48))
            picture.save(root / split / name)
            images[split].append(
                {"id": number, "file_name": name, "width": 480, "height": 270}
            )
            if item is not None:
                category, box = item
                annotations[split].append({
                    "id": number,
                    "image_id": number,
                    "category_id": CATEGORIES.index(category),
                    "bbox": box,
                    "segmentation": [[5, 5, 25, 5, 25, 25]],
                })
    for split in ("train", "val"):
        (root / f"instances_{split}_trashcan.json").write_text(json.dumps({
            "images": images[split],
            "annotations": annotations[split],
            "categories": [
                {"id": index, "name": name}
                for index, name in enumerate(CATEGORIES)
            ],
        }))


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "TrashCan"
    videos = {
        video: [
            (CLASS_NAMES[(video + frame) % 9], [10 + frame, 20, 30, 40])
            for frame in range(4)
        ] + [None]
        for video in range(30)
    }
    videos[0][0] = ("trash_metal", [440.0, 100.0, 40.998, 50.0])
    videos[1][0] = ("trash_metal", [440.0, 100.0, 45.0, 50.0])
    videos[2][0] = ("animal_fish", [10, 10, 20, 20])
    videos[3][0] = ("mystery", [10, 10, 20, 20])
    write_source(root, videos)
    return root


def by_frame(images, annotations, video, frame=0):
    name = f"vid_{video:06d}_frame{frame:07d}.jpg"
    image = next(i for i in images if i.relative_path.endswith(name))
    return image, [a for a in annotations if a.image_id == image.image_id]


def test_policy_clips_only_one_pixel_excess(source):
    images, annotations, _, _ = build(source, {})
    image, (item,) = by_frame(images, annotations, 0)
    assert item.outcome == "clipped"
    assert item.visible_box == (440.0, 100.0, 480.0, 150.0)
    assert item.original_box == (440.0, 100.0, 40.998, 50.0)
    assert item.boundary_contact == (False, False, True, False)
    assert image.final_split != "quarantine"


@pytest.mark.parametrize("video", [1, 3])
def test_unresolved_labels_quarantine_the_image(source, video):
    images, annotations, _, _ = build(source, {})
    image, (item,) = by_frame(images, annotations, video)
    assert item.outcome == "review_required"
    assert not item.detection_eligible
    assert image.final_split == "quarantine"


def test_biological_image_is_kept_as_negative(source):
    images, annotations, _, _ = build(source, {})
    image, (item,) = by_frame(images, annotations, 2)
    assert item.outcome == "rejected"
    assert image.final_split in ("train", "val", "test")


def test_policy_rejects_exact_duplicates(source):
    images, annotations, _, _ = build(source, {})
    _, (item,) = by_frame(images, annotations, 5)
    copy = replace(item, annotation_id="TrashCan:train:copy")
    first, second = apply_trashcan_policy(images, [item, copy])
    assert first.detection_eligible
    assert second.outcome == "rejected"
    assert "duplicate" in second.reason


def test_every_annotation_and_image_has_an_outcome(source):
    images, annotations, _, report = build(source, {})
    assert sum(report["images"].values()) == len(images) == 150
    assert sum(report["annotation_outcomes"].values()) == len(annotations) == 120


def test_no_group_crosses_splits(source):
    images, _, _, _ = build(source, {})
    groups = {}
    for image in images:
        if image.final_split != "quarantine":
            groups.setdefault(image.group_id, set()).add(image.final_split)
    assert all(len(splits) == 1 for splits in groups.values())


def test_build_is_reproducible(source):
    assert build(source, {}) == build(source, {})


def test_merged_videos_share_one_split(source):
    merges = {f"vid_{video:06d}": "a" for video in (4, 9, 17)}
    images, _, frozen, _ = build(source, merges)
    splits = {
        image.final_split
        for image in images
        if image.group_id == "TrashCan:dive_a"
    }
    assert len(splits) == 1
    assert "TrashCan:dive_a" in frozen["assignments"]
    assert "TrashCan:vid_000004" not in frozen["assignments"]


def test_merges_reject_unknown_or_repeated_videos(source, tmp_path):
    images, _, _, _ = build(source, {})
    with pytest.raises(ValueError, match="not in the dataset"):
        merge_groups(images, {"vid_999999": "a"})
    path = tmp_path / "merges.json"
    path.write_text('{"a": ["vid_000001"], "b": ["vid_000001"]}')
    with pytest.raises(ValueError, match="listed twice"):
        load_group_merges(path)
    assert load_group_merges(tmp_path / "missing.json") == {}


def test_size_mismatch_stops_the_build(source):
    path = next((source / "train").glob("*.jpg"))
    Image.new("RGB", (100, 100)).save(path)
    with pytest.raises(ValueError, match="Size mismatch"):
        build(source, {})


def test_export_writes_verified_portable_dataset(source, tmp_path):
    images, annotations, _, report = build(source, {})
    output = tmp_path / "out"
    totals = export_yolo(images, annotations, source, output)
    exported = 150 - report["images"]["quarantine"]
    assert sum(t["images"] for t in totals.values()) == exported
    assert sum(t["annotations"] for t in totals.values()) == sum(
        a.detection_eligible for a in annotations
    )
    copied = list((output / "images").glob("*/*.jpg"))
    assert len(copied) == exported
    assert not any(path.is_symlink() for path in copied)
    assert str(tmp_path) not in (output / "data.yaml").read_text()
    assert not output.with_name("out.tmp").exists()


def test_export_never_overwrites(source, tmp_path):
    images, annotations, _, _ = build(source, {})
    output = tmp_path / "out"
    output.mkdir()
    with pytest.raises(FileExistsError):
        export_yolo(images, annotations, source, output)


def test_failed_export_leaves_nothing_behind(source, tmp_path):
    images, annotations, _, _ = build(source, {})
    next((source / "val").glob("*.jpg")).unlink()
    with pytest.raises(FileNotFoundError):
        export_yolo(images, annotations, source, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "out.tmp").exists()


def test_main_dry_run_then_write_then_frozen(source, tmp_path, monkeypatch):
    paths = {
        "SOURCE_ROOT": source,
        "OUTPUT_DIR": tmp_path / "v2" / "trashcan",
        "MERGES_PATH": tmp_path / "merges.json",
        "SPLIT_PATH": tmp_path / "split.json",
        "REPORT_PATH": tmp_path / "report.json",
    }
    for name, value in paths.items():
        monkeypatch.setattr(build_module, name, value)

    monkeypatch.setattr("sys.argv", ["build"])
    build_module.main()
    assert not paths["OUTPUT_DIR"].exists()
    assert not paths["SPLIT_PATH"].exists()

    monkeypatch.setattr("sys.argv", ["build", "--write"])
    build_module.main()
    assert (paths["OUTPUT_DIR"] / "data.yaml").exists()
    frozen = paths["SPLIT_PATH"].read_text()

    paths["MERGES_PATH"].write_text('{"a": ["vid_000004", "vid_000009"]}')
    with pytest.raises(SystemExit, match="Frozen split"):
        build_module.main()
    assert paths["SPLIT_PATH"].read_text() == frozen
