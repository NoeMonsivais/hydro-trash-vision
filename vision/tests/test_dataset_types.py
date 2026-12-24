"""Synthetic tests for object-type labels and their dataset."""

import json
import sys
from hashlib import sha256

import pytest
from PIL import Image

from vision.src.core.contracts import CLASS_NAMES
from vision.src.detection.dataset_v2 import build_types as module
from vision.src.detection.dataset_v2.build_types import (
    build_types,
    concentration,
)
from vision.src.detection.dataset_v2.object_types import (
    NAMED_TYPES,
    OBJECT_TYPES,
    derive_types,
    load_types,
)
from vision.src.detection.dataset_v2.splits import GroupProfile, SplitPlan

PLASTIC = CLASS_NAMES.index("trash_plastic")
ROV = CLASS_NAMES.index("rov")
TYPE_NAMES = (*NAMED_TYPES, "trash_cup", "rov")


def write_versions(root, videos=60, frames=5):
    """Frame 0..3 holds one box; frame 4 is empty.

    Videos rotate through the types. One cup box is left out of the type
    version, like the 208 boxes missing in the real dataset.
    """
    material, types = root / "material", root / "types"
    types.mkdir(parents=True)
    images = {"train": [], "val": []}
    first = {"train": [], "val": []}
    second = {"train": [], "val": []}
    number = 0
    for video in range(videos):
        kind = video % len(TYPE_NAMES)
        for frame in range(frames):
            number += 1
            split = "val" if frame == 3 else "train"
            name = f"vid_{video:06d}_frame{frame:07d}.jpg"
            (material / split).mkdir(parents=True, exist_ok=True)
            picture = Image.new("RGB", (480, 270))
            for bit in range(9):
                if number >> bit & 1:
                    picture.paste(
                        (255, 255, 255), (bit * 48, 0, bit * 48 + 48, 48)
                    )
            picture.save(material / split / name)
            images[split].append(
                {"id": number, "file_name": name, "width": 480, "height": 270}
            )
            if frame == 4:
                continue
            item = {
                "id": number, "image_id": number,
                "category_id": ROV if TYPE_NAMES[kind] == "rov" else PLASTIC,
                "bbox": [10 + frame, 20, 30, 40],
                "segmentation": [[5, 5, 25, 5, 25, 25]],
            }
            first[split].append(item)
            if (video, frame) != (4, 0):
                second[split].append(
                    item | {"id": number + 5000, "category_id": kind}
                )
    for split in ("train", "val"):
        for folder, rows, names in (
            (material, first, CLASS_NAMES), (types, second, TYPE_NAMES)
        ):
            (folder / f"instances_{split}_trashcan.json").write_text(
                json.dumps({
                    "images": images[split], "annotations": rows[split],
                    "categories": [
                        {"id": i, "name": n} for i, n in enumerate(names)
                    ],
                })
            )
    return material, types


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("types")
    material, types = write_versions(root)
    path = root / "types.json"
    path.write_text(json.dumps(derive_types(material, types)))
    return material, types, path, build_types(
        material, {}, path, seeds=range(42, 46)
    )


def test_types_follow_the_box_not_the_annotation_id(built):
    _, _, _, (images, labels, _, _) = built
    video = {
        i.image_id: int(i.relative_path.split("vid_")[1][:6]) for i in images
    }
    for item in labels["type"]:
        source = TYPE_NAMES[video[item.image_id] % len(TYPE_NAMES)]
        expected = "other_trash" if source == "trash_cup" else source
        assert OBJECT_TYPES[item.class_id] == expected


def test_box_missing_from_the_type_version_is_kept(built):
    _, _, _, (images, labels, _, _) = built
    image = next(
        i for i in images
        if i.relative_path.endswith("vid_000004_frame0000000.jpg")
    )
    (item,) = [a for a in labels["type"] if a.image_id == image.image_id]
    assert item.detection_eligible
    assert OBJECT_TYPES[item.class_id] == "other_trash"


def test_both_label_sets_share_boxes_and_split(built):
    _, _, _, (_, labels, _, _) = built
    assert [(a.annotation_id, a.visible_box) for a in labels["type"]] == [
        (a.annotation_id, a.visible_box) for a in labels["material"]
    ]


def test_split_is_disjoint_and_covers_every_type(built):
    _, _, _, (images, _, frozen, report) = built
    splits = {}
    for image in images:
        assert splits.setdefault(
            image.group_id, image.final_split
        ) == image.final_split
    for split in ("train", "val", "test"):
        assert min(report["annotations_per_type"][split].values()) > 0
    assert frozen["assignments"] == splits


def test_frozen_split_is_reused_and_checked(built):
    material, _, path, (images, _, frozen, _) = built
    again = build_types(material, {}, path, frozen)
    assert again[0] == images
    other = frozen | {"merged_videos": {"vid_000001": "x"}}
    with pytest.raises(ValueError, match="another TrashCan copy"):
        build_types(material, {}, path, other)


def test_concentration_detects_a_dominant_dive():
    def plan_for(counts):
        profiles, assignments = [], []
        for split in ("train", "val", "test"):
            for index, count in enumerate(counts):
                name = f"TrashCan:{split}{index}"
                profiles.append(GroupProfile(
                    "TrashCan", name, (name,), (count,) * 7, 0, 0
                ))
                assignments.append((name, split))
        return profiles, SplitPlan(tuple(assignments), (0, 0, 0), (), ())

    assert concentration(*plan_for([10, 10, 10, 10])) == pytest.approx(0.25)
    assert concentration(*plan_for([97, 1, 1, 1])) > 0.9


def test_types_from_another_copy_are_rejected(built, tmp_path):
    _, _, path, _ = built
    with pytest.raises(ValueError, match="another TrashCan copy"):
        load_types(path, {"instances_train_trashcan.json": "0" * 64})


def test_unmatched_typed_box_is_rejected(tmp_path):
    material, types = write_versions(tmp_path, videos=6)
    path = types / "instances_val_trashcan.json"
    data = json.loads(path.read_text())
    data["annotations"][0]["bbox"][0] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="match no material box"):
        derive_types(material, types)


def test_command_exports_both_label_sets(built, tmp_path, monkeypatch):
    material, _, types_path, _ = built
    for name, value in {
        "SOURCE_ROOT": material,
        "TYPES_PATH": types_path,
        "MERGES_PATH": tmp_path / "none.json",
        "OUTPUT_ROOT": tmp_path / "out",
        "SPLIT_PATH": tmp_path / "split.json",
        "REPORT_PATH": tmp_path / "report.json",
    }.items():
        monkeypatch.setattr(module, name, value)

    search = module.select_plan
    monkeypatch.setattr(
        module, "select_plan", lambda p, _: search(p, range(42, 44))
    )
    monkeypatch.setattr(sys, "argv", ["build_types"])
    module.main()
    assert not (tmp_path / "out").exists()

    names = {}
    for labels in ("type", "material"):
        monkeypatch.setattr(
            sys, "argv", ["build_types", "--write", "--labels", labels]
        )
        module.main()
        folder = "types" if labels == "type" else "material"
        root = tmp_path / "out" / f"trashcan_{folder}"
        names[labels] = {
            f"{p.parent.name}/{p.name}": sha256(p.read_bytes()).hexdigest()
            for p in (root / "images").glob("*/*")
        }
        text = (root / "data.yaml").read_text()
        assert ("0: trash_bag" in text) == (labels == "type")
    assert names["type"] == names["material"]
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["export"]["train"]["negative_images"] > 0

    changed = json.loads((tmp_path / "split.json").read_text())
    changed["seed"] = -1
    (tmp_path / "split.json").write_text(json.dumps(changed))
    monkeypatch.setattr(sys, "argv", ["build_types", "--search"])
    with pytest.raises(SystemExit, match="differs"):
        module.main()
