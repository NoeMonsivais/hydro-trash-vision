"""Build the TrashCan dataset for the object-type detector.

    python -m vision.src.detection.dataset_v2.build_types          # check
    python -m vision.src.detection.dataset_v2.build_types --write

The split keeps every dive in one partition, like dataset v2, but it is
balanced by object type and by images without trash, and it avoids
partitions dominated by one dive. The split is read from its frozen file;
``--search`` repeats the selection and checks that it gives the same one.

``--labels material`` exports the same images and split with material classes, so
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
SEEDS = range(42, 202)
MAX_IMBALANCE = 0.06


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


def _counts_by_split(
    profiles: Iterable[GroupProfile],
    plan: SplitPlan,
) -> dict[str, list[tuple[int, ...]]]:
    """Per split, the class counts of each of its dives."""
    split_of = dict(plan.assignments)
    counts = {split: [] for split in SPLITS}
    for profile in profiles:
        counts[split_of[profile.group_id]].append(
            profile.candidate_class_counts
        )
    return counts


def imbalance(profiles: Iterable[GroupProfile], plan: SplitPlan) -> float:
    """Squared deviation from 70/15/15, added over balanced classes."""
    counts = _counts_by_split(profiles, plan)
    error = 0.0
    for index in range(len(BALANCED)):
        sums = [sum(row[index] for row in counts[s]) for s in SPLITS]
        for part, ratio in zip(sums, SPLIT_RATIOS, strict=True):
            if sum(sums):
                error += (part / sum(sums) - ratio) ** 2 / ratio
    return round(error, 9)


def concentration(profiles: Iterable[GroupProfile], plan: SplitPlan) -> float:
    """How much single dives dominate val and test, from 0 to 1.

    For each object type it adds the squared share of every dive, so 1
    means one dive holds all its boxes. Frames of a dive look alike, and
    a dominated partition measures that dive instead of the detector.
    """
    counts = _counts_by_split(profiles, plan)
    values = []
    for split in ("val", "test"):
        for index in range(len(OBJECT_TYPES)):
            boxes = [row[index] for row in counts[split]]
            total = sum(boxes)
            values.append(
                sum((n / total) ** 2 for n in boxes) if total else 1.0
            )
    return round(sum(values) / len(values), 9)


def select_plan(
    profiles: tuple[GroupProfile, ...],
    seeds: Iterable[int] = SEEDS,
) -> tuple[int, SplitPlan]:
    """Fewest warnings, acceptable balance, then least concentration.

    The rule reads label counts only, never detector results.
    """
    def rank(item: tuple[int, SplitPlan]):
        seed, plan = item
        excess = max(0.0, imbalance(profiles, plan) - MAX_IMBALANCE)
        return (
            len(plan.warnings), excess, concentration(profiles, plan), seed
        )

    return min(
        (
            (seed, refine_trashcan_splits(
                profiles, seed, class_names=BALANCED
            ))
            for seed in seeds
        ),
        key=rank,
    )


def _largest_share(groups: list[str]) -> float:
    """Fraction of boxes that come from the most frequent dive."""
    if not groups:
        return 0.0
    return round(max(Counter(groups).values()) / len(groups), 3)


def build_types(
    source_root: Path,
    merges: Mapping[str, str],
    types_path: Path,
    frozen: dict | None = None,
    seeds: Iterable[int] = SEEDS,
):
    """Return images, both label sets, the split, and a report.

    ``frozen`` reuses a stored split instead of searching for one.
    """
    images, materials, fingerprints = load_records(source_root, merges)
    typed = relabel_by_type(materials, load_types(types_path, fingerprints))
    if frozen is None:
        seed, plan = select_plan(type_profiles(images, typed), seeds)
        frozen = {
            "algorithm": "dataset-types-split-v2",
            "seed": seed,
            "source_annotations_sha256": fingerprints,
            "merged_videos": dict(sorted(merges.items())),
            "assignments": dict(plan.assignments),
        }
    elif (
        frozen["source_annotations_sha256"] != fingerprints
        or frozen["merged_videos"] != dict(merges)
    ):
        raise ValueError("The frozen split belongs to another TrashCan copy")
    images = assign_final_splits(
        images, typed, frozen["assignments"].items()
    )

    split_of = {image.image_id: image.final_split for image in images}
    group_of = {image.image_id: image.group_id for image in images}
    rows = [
        (split_of[a.image_id], OBJECT_TYPES[a.class_id], group_of[a.image_id])
        for a in typed if a.detection_eligible
    ]
    report = {
        "seed": frozen["seed"],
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
        "largest_group_share_per_type": {
            split: {
                name: _largest_share(
                    [r[2] for r in rows if r[:2] == (split, name)]
                )
                for name in OBJECT_TYPES
            }
            for split in SPLITS
        },
    }
    return images, {"type": typed, "material": materials}, frozen, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--search", action="store_true")
    parser.add_argument(
        "--labels", choices=("type", "material"), default="type"
    )
    arguments = parser.parse_args()

    stored = (
        json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
        if SPLIT_PATH.exists() else None
    )
    images, labels, frozen, report = build_types(
        SOURCE_ROOT,
        load_group_merges(MERGES_PATH),
        TYPES_PATH,
        None if arguments.search else stored,
    )
    # Never replace a frozen split silently: results depend on it.
    if stored is not None and stored != frozen:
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
