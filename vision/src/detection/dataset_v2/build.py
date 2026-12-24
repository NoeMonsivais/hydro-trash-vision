"""Build the TrashCan part of detection dataset v2.

Default mode is a dry run that only prints the report:
    python -m vision.src.detection.dataset_v2.build
Write the dataset, the frozen split, and the report:
    python -m vision.src.detection.dataset_v2.build --write
"""

import argparse
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from PIL import Image

from vision.src.core.contracts import CLASS_NAMES
from vision.src.detection.dataset_v2.export_yolo import export_yolo
from vision.src.detection.dataset_v2.parsers import parse_trashcan_split
from vision.src.detection.dataset_v2.policy import (
    MAX_CLIP_OVERFLOW_PX,
    apply_trashcan_policy,
    assign_final_splits,
)
from vision.src.detection.dataset_v2.splits import (
    SPLITS,
    build_group_profiles,
    refine_trashcan_splits,
)


VISION_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = VISION_ROOT / "data" / "public_datasets"
SOURCE_ROOT = DATA_ROOT / "TrashCan"
OUTPUT_DIR = DATA_ROOT / "detection_yolo_v2" / "trashcan"
MERGES_PATH = VISION_ROOT / "configs" / "trashcan_group_merges.json"
SPLIT_PATH = VISION_ROOT / "configs" / "detection_v2_trashcan_split.json"
REPORT_PATH = (
    VISION_ROOT / "docs" / "detection_training" / "dataset_v2_report.json"
)
SEEDS = range(42, 62)


def load_group_merges(path: Path) -> dict[str, str]:
    """Read {"dive name": ["vid_000001", ...]} as video -> dive."""
    if not path.exists():
        return {}

    merges = {}
    for dive, videos in json.loads(path.read_text(encoding="utf-8")).items():
        for video in videos:
            if video in merges:
                raise ValueError(f"Video listed twice: {video}")
            merges[video] = dive
    return merges


def merge_groups(images, merges: Mapping[str, str]):
    """Replace video groups by their shared dive where one is declared."""
    known = {image.group_id.split(":", 1)[1] for image in images}
    unknown = sorted(set(merges) - known)
    if unknown:
        raise ValueError(f"Merged videos not in the dataset: {unknown}")

    return tuple(
        replace(image, group_id=f"TrashCan:dive_{merges[video]}")
        if (video := image.group_id.split(":", 1)[1]) in merges
        else image
        for image in images
    )


def check_image_sizes(images, source_root: Path) -> None:
    """Confirm declared dimensions against the image files."""
    for image in images:
        with Image.open(source_root / image.relative_path) as file:
            if file.size != (image.width, image.height):
                raise ValueError(f"Size mismatch: {image.relative_path}")


def select_plan(profiles):
    """Use the first seed without warnings, or the one with fewest."""
    best = None
    for seed in SEEDS:
        plan = refine_trashcan_splits(profiles, seed=seed)
        if best is None or len(plan.warnings) < len(best[1].warnings):
            best = seed, plan
        if not plan.warnings:
            break
    return best


def load_records(source_root: Path, merges: Mapping[str, str]):
    """Return grouped images, accepted annotations, and source hashes."""
    images, annotations = [], []
    fingerprints = {}

    for split in ("train", "val"):
        path = source_root / f"instances_{split}_trashcan.json"
        fingerprints[path.name] = sha256(path.read_bytes()).hexdigest()
        parsed = parse_trashcan_split(path, source_root / split, split)
        images.extend(parsed[0])
        annotations.extend(parsed[1])

    check_image_sizes(images, source_root)
    images = merge_groups(images, merges)
    return images, apply_trashcan_policy(images, annotations), fingerprints


def build(source_root: Path, merges: Mapping[str, str]):
    """Return final records, the frozen split, and the build report."""
    images, annotations, fingerprints = load_records(source_root, merges)
    seed, plan = select_plan(build_group_profiles(images, annotations))
    images = assign_final_splits(images, annotations, plan.assignments)

    split_of = {image.image_id: image.final_split for image in images}
    support = {split: Counter() for split in SPLITS}
    for item in annotations:
        if item.detection_eligible and split_of[item.image_id] in SPLITS:
            support[split_of[item.image_id]][item.class_id] += 1

    frozen = {
        "algorithm": "dataset-v2-split-v2",
        "seed": seed,
        "source_annotations_sha256": fingerprints,
        "merged_videos": dict(sorted(merges.items())),
        "assignments": dict(plan.assignments),
    }
    report = {
        "seed": seed,
        "warnings": list(plan.warnings),
        "clip_tolerance_px": MAX_CLIP_OVERFLOW_PX,
        "groups": len(plan.assignments),
        "images": dict(sorted(Counter(split_of.values()).items())),
        "annotation_outcomes": dict(sorted(
            Counter(
                item.outcome if item.reason is None
                else f"{item.outcome}: {item.reason}"
                for item in annotations
            ).items()
        )),
        "annotations_per_class": {
            split: {
                name: support[split][index]
                for index, name in enumerate(CLASS_NAMES)
            }
            for split in SPLITS
        },
    }
    return images, annotations, frozen, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()

    images, annotations, frozen, report = build(
        SOURCE_ROOT, load_group_merges(MERGES_PATH)
    )

    if arguments.write:
        # Never replace a frozen split silently: results depend on it.
        if SPLIT_PATH.exists() and json.loads(
            SPLIT_PATH.read_text(encoding="utf-8")
        ) != frozen:
            raise SystemExit(f"Frozen split differs from {SPLIT_PATH}")

        report["export"] = export_yolo(
            images, annotations, SOURCE_ROOT, OUTPUT_DIR
        )
        for path, content in ((SPLIT_PATH, frozen), (REPORT_PATH, report)):
            path.write_text(
                json.dumps(content, indent=2) + "\n", encoding="utf-8"
            )

    print(json.dumps(report, indent=2))
    print("Dataset written." if arguments.write else "Dry run: nothing written.")


if __name__ == "__main__":
    main()
