"""Build the TrashCan dataset for the object-type detector.

    python -m vision.src.detection.dataset_v2.build_types          # check
    python -m vision.src.detection.dataset_v2.build_types --write

The split keeps every dive in one partition, like dataset v2, but it is
balanced by object type and by images without trash. ``--labels
material`` exports the same images and split with material classes, so
both detectors can be compared on equal terms.
"""

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path

from vision.src.core.contracts import CLASS_NAMES
from vision.src.detection.dataset_v2.build import (
    DATA_ROOT,
    MERGES_PATH,
    SEEDS,
    SOURCE_ROOT,
    VISION_ROOT,
    load_group_merges,
    load_records,
)
from vision.src.detection.dataset_v2.export_yolo import export_yolo
from vision.src.detection.dataset_v2.manifest import (
    AnnotationRecord,
    ImageRecord,
)
from vision.src.detection.dataset_v2.object_types import (
    OBJECT_TYPES,
    TYPES_PATH,
    load_types,
    relabel_by_type,
)
from vision.src.detection.dataset_v2.policy import assign_final_splits
from vision.src.detection.dataset_v2.splits import (
    SPLIT_RATIOS,
    SPLITS,
    GroupProfile,
    SplitPlan,
    build_group_profiles,
    refine_trashcan_splits,
)

OUTPUT_ROOT = DATA_ROOT / "detection_yolo_types"
SPLIT_PATH = VISION_ROOT / "configs" / "detection_types_split.json"
REPORT_PATH = (
    VISION_ROOT / "docs" / "detection_training" / "dataset_types_report.json"
)
# Images without trash are balanced as if they were one more class.
BALANCED = (*OBJECT_TYPES, "no_trash_image")


def type_profiles(
    images: Iterable[ImageRecord],
    annotations: Iterable[AnnotationRecord],
) -> tuple[GroupProfile, ...]:
    """Count object types and empty images in every dive."""
    images, annotations = tuple(images), tuple(annotations)
    labeled = {a.image_id for a in annotations if a.detection_eligible}
    empty = Counter(
        image.group_id for image in images if image.image_id not in labeled
    )
    return tuple(
        replace(
            profile,
            candidate_class_counts=(
                *profile.candidate_class_counts, empty[profile.group_id]
            ),
        )
        for profile in build_group_profiles(images, annotations, OBJECT_TYPES)
    )


def imbalance(profiles: Iterable[GroupProfile], plan: SplitPlan) -> float:
    """Squared deviation from 70/15/15, added over balanced classes."""
    split_of = dict(plan.assignments)
    counts = {split: [0] * len(BALANCED) for split in SPLITS}
    for profile in profiles:
        for index, count in enumerate(profile.candidate_class_counts):
            counts[split_of[profile.group_id]][index] += count

    error = 0.0
    for index in range(len(BALANCED)):
        total = sum(counts[split][index] for split in SPLITS)
        for split, ratio in zip(SPLITS, SPLIT_RATIOS, strict=True):
            if total:
                share = counts[split][index] / total
                error += (share - ratio) ** 2 / ratio
    return round(error, 9)


def select_plan(profiles: tuple[GroupProfile, ...]) -> tuple[int, SplitPlan]:
    """Fewest warnings, then best balance, then lowest seed.

    The rule reads label counts only, never detector results.
    """
    plans = [
        (seed, refine_trashcan_splits(profiles, seed, class_names=BALANCED))
        for seed in SEEDS
    ]
    return min(
        plans,
        key=lambda item: (
            len(item[1].warnings), imbalance(profiles, item[1]), item[0]
        ),
    )


def build_types(
    source_root: Path,
    merges: Mapping[str, str],
    types_path: Path,
):
    """Return images, both label sets, the frozen split, and a report."""
    images, materials, fingerprints = load_records(source_root, merges)
    typed = relabel_by_type(materials, load_types(types_path, fingerprints))
    profiles = type_profiles(images, typed)
    seed, plan = select_plan(profiles)
    images = assign_final_splits(images, typed, plan.assignments)

    split_of = {image.image_id: image.final_split for image in images}
    group_of = {image.image_id: image.group_id for image in images}
    rows = [
        (split_of[a.image_id], OBJECT_TYPES[a.class_id], group_of[a.image_id])
        for a in typed if a.detection_eligible
    ]
    frozen = {
        "algorithm": "dataset-types-split-v1",
        "seed": seed,
        "source_annotations_sha256": fingerprints,
        "merged_videos": dict(sorted(merges.items())),
        "assignments": dict(plan.assignments),
    }
    report = {
        "seed": seed,
        "warnings": list(plan.warnings),
        "images": dict(sorted(Counter(split_of.values()).items())),
        "annotations_per_type": {
            split: {
                name: sum(r[:2] == (split, name) for r in rows)
                for name in OBJECT_TYPES
            }
            for split in SPLITS
        },
        "groups_per_type": {
            split: {
                name: len({r[2] for r in rows if r[:2] == (split, name)})
                for name in OBJECT_TYPES
            }
            for split in SPLITS
        },
    }
    return images, {"type": typed, "material": materials}, frozen, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--labels", choices=("type", "material"), default="type"
    )
    arguments = parser.parse_args()

    images, labels, frozen, report = build_types(
        SOURCE_ROOT, load_group_merges(MERGES_PATH), TYPES_PATH
    )
    # Never replace a frozen split silently: results depend on it.
    if SPLIT_PATH.exists() and json.loads(
        SPLIT_PATH.read_text(encoding="utf-8")
    ) != frozen:
        raise SystemExit(f"Frozen split differs from {SPLIT_PATH}")

    if arguments.write:
        by_type = arguments.labels == "type"
        output = OUTPUT_ROOT / (
            "trashcan_types" if by_type else "trashcan_material"
        )
        report["export"] = export_yolo(
            images, labels[arguments.labels], SOURCE_ROOT, output,
            OBJECT_TYPES if by_type else CLASS_NAMES,
        )
        contents = {SPLIT_PATH: frozen}
        if by_type:
            contents[REPORT_PATH] = report
        for path, content in contents.items():
            path.write_text(
                json.dumps(content, indent=2) + "\n", encoding="utf-8"
            )

    print(json.dumps(report, indent=2))
    print(
        f"Dataset written: {output}" if arguments.write
        else "Check only: nothing written."
    )


if __name__ == "__main__":
    main()
