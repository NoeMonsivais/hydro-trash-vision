
"""Group-level inventory for detection dataset v2 splitting.

Group statistics are provisional until source annotations have been
reviewed. This module does not assign final dataset partitions yet.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from vision.src.core.contracts import CLASS_NAMES
from vision.src.detection.dataset_v2.manifest import (
    AnnotationRecord,
    ImageRecord,
    Source,
)


@dataclass(frozen=True, slots=True)
class GroupProfile:
    """Immutable inventory of a source-qualified acquisition group."""

    source: Source
    group_id: str
    image_ids: tuple[str, ...]
    candidate_class_counts: tuple[int, ...]
    unmapped_annotation_count: int
    rejected_annotation_count: int


def build_group_profiles(
    images: Iterable[ImageRecord],
    annotations: Iterable[AnnotationRecord],
    class_names: Sequence[str] = CLASS_NAMES,
) -> tuple[GroupProfile, ...]:
    """Build deterministic group profiles without assigning splits."""
    image_by_id = {}
    group_images = defaultdict(list)
    hash_groups = {}

    for image in images:
        if image.image_id in image_by_id:
            raise ValueError(
                f"Duplicate image ID: {image.image_id}"
            )

        if image.final_split is not None:
            raise ValueError(
                "Group inventory requires images without final splits"
            )

        image_by_id[image.image_id] = image
        group_images[image.group_id].append(image)

        previous_group = hash_groups.get(image.image_sha256)

        if (
            previous_group is not None
            and previous_group != image.group_id
        ):
            raise ValueError(
                "Identical image content occurs in different groups"
            )

        hash_groups[image.image_sha256] = image.group_id

    group_annotations = defaultdict(list)
    seen_annotation_ids = set()

    for annotation in annotations:
        if annotation.annotation_id in seen_annotation_ids:
            raise ValueError(
                f"Duplicate annotation ID: {annotation.annotation_id}"
            )

        seen_annotation_ids.add(annotation.annotation_id)

        image = image_by_id.get(annotation.image_id)

        if image is None:
            raise ValueError(
                "Annotation references an unknown image"
            )

        if annotation.source != image.source:
            raise ValueError(
                "Annotation and image sources do not match"
            )

        group_annotations[image.group_id].append(annotation)

    profiles = []

    for group_id in sorted(group_images):
        group = group_images[group_id]
        sources = {image.source for image in group}

        if len(sources) != 1:
            raise ValueError(
                "Acquisition group contains multiple sources"
            )

        class_counts = [0] * len(class_names)
        unmapped_count = 0
        rejected_count = 0

        for annotation in group_annotations[group_id]:
            if annotation.outcome == "rejected":
                rejected_count += 1
            elif annotation.class_id is None:
                unmapped_count += 1
            else:
                class_counts[annotation.class_id] += 1

        profiles.append(
            GroupProfile(
                source=group[0].source,
                group_id=group_id,
                image_ids=tuple(
                    sorted(image.image_id for image in group)
                ),
                candidate_class_counts=tuple(class_counts),
                unmapped_annotation_count=unmapped_count,
                rejected_annotation_count=rejected_count,
            )
        )

    return tuple(profiles)

Split = Literal["train", "val", "test"]
SPLITS = ("train", "val", "test")
SPLIT_RATIOS = (0.70, 0.15, 0.15)


@dataclass(frozen=True, slots=True)
class SplitPlan:
    """Provisional, deterministic group-level partition plan."""

    assignments: tuple[tuple[str, Split], ...]
    image_counts: tuple[int, int, int]
    candidate_class_group_counts: tuple[tuple[int, ...], ...]
    warnings: tuple[str, ...]


def plan_trashcan_splits(
    profiles: Iterable[GroupProfile],
    seed: int = 42,
    class_names: Sequence[str] = CLASS_NAMES,
) -> SplitPlan:
    """Plan group-disjoint TrashCan splits with coverage diagnostics."""
    if type(seed) is not int:
        raise TypeError("seed must be an integer")

    groups = tuple(profiles)

    if len(groups) < 3:
        raise ValueError(
            "At least three TrashCan groups are required"
        )

    known_groups = set()
    known_images = set()

    for profile in groups:
        if not isinstance(profile, GroupProfile):
            raise TypeError("Expected GroupProfile")

        if (
            profile.source != "TrashCan"
            or not profile.group_id.startswith("TrashCan:")
        ):
            raise ValueError(
                "Only source-qualified TrashCan groups are supported"
            )

        if profile.group_id in known_groups:
            raise ValueError("Duplicate group ID")

        known_groups.add(profile.group_id)

        if not profile.image_ids:
            raise ValueError("Groups cannot be empty")

        if (
            len(set(profile.image_ids)) != len(profile.image_ids)
            or any(
                image_id in known_images
                for image_id in profile.image_ids
            )
        ):
            raise ValueError(
                "Image ID is repeated between or within groups"
            )

        known_images.update(profile.image_ids)

        if (
            len(profile.candidate_class_counts) != len(class_names)
            or any(
                type(count) is not int or count < 0
                for count in profile.candidate_class_counts
            )
        ):
            raise ValueError("Invalid candidate class counts")

    def stable_rank(key: str) -> str:
        value = f"dataset-v2-split-v1|{seed}|{key}"
        return sha256(value.encode("utf-8")).hexdigest()

    ordered = sorted(
        groups,
        key=lambda profile: (
            -len(profile.image_ids),
            stable_rank(profile.group_id),
            profile.group_id,
        ),
    )

    total_images = sum(
        len(profile.image_ids)
        for profile in groups
    )

    targets = (
        0.70 * total_images,
        0.15 * total_images,
        0.15 * total_images,
    )

    sizes = [0, 0, 0]
    assigned = {}

    for offset, profile in enumerate(ordered):
        empty = [
            index
            for index, count in enumerate(sizes)
            if count == 0
        ]

        remaining = len(ordered) - offset

        choices = (
            empty
            if remaining == len(empty)
            else range(3)
        )

        def score(index: int) -> tuple[float, str]:
            candidate = sizes.copy()
            candidate[index] += len(profile.image_ids)

            error = sum(
                (candidate[i] - targets[i]) ** 2
                / max(targets[i], 1.0)
                for i in range(3)
            )

            return (
                error,
                stable_rank(
                    profile.group_id + "|" + SPLITS[index]
                ),
            )

        chosen = min(choices, key=score)

        assigned[profile.group_id] = SPLITS[chosen]
        sizes[chosen] += len(profile.image_ids)

    class_group_counts = [
        [0] * len(class_names)
        for _ in SPLITS
    ]

    for profile in groups:
        split_index = SPLITS.index(
            assigned[profile.group_id]
        )

        for class_id, count in enumerate(
            profile.candidate_class_counts
        ):
            if count > 0:
                class_group_counts[split_index][class_id] += 1

    warnings = []

    for class_id, class_name in enumerate(class_names):
        support = sum(
            row[class_id]
            for row in class_group_counts
        )

        if support < 3:
            warnings.append(
                f"{class_name}: only {support} candidate groups; "
                "three-way coverage is impossible"
            )
        elif any(
            row[class_id] == 0
            for row in class_group_counts
        ):
            warnings.append(
                f"{class_name}: missing candidate coverage "
                "in one or more splits; feasibility not established"
            )

        if (
            support >= 5
            and (
                class_group_counts[1][class_id] < 2
                or class_group_counts[2][class_id] < 2
            )
        ):
            warnings.append(
                f"{class_name}: fewer than two candidate groups "
                "in validation or test; feasibility not established"
            )

    return SplitPlan(
        assignments=tuple(sorted(assigned.items())),
        image_counts=tuple(sizes),
        candidate_class_group_counts=tuple(
            tuple(row)
            for row in class_group_counts
        ),
        warnings=tuple(warnings),
    )

@dataclass(frozen=True, slots=True)
class ClassCoverageTarget:
    """Count-based coverage requirements for a candidate class."""

    class_name: str
    supporting_groups: int
    minimum_group_counts: tuple[int, int, int]
    three_way_possible_by_count: bool
    two_holdout_possible_by_count: bool


def candidate_coverage_targets(
    plan: SplitPlan,
    class_names: Sequence[str] = CLASS_NAMES,
) -> tuple[ClassCoverageTarget, ...]:
    """Derive necessary group-count targets, not joint feasibility."""
    if not isinstance(plan, SplitPlan):
        raise TypeError("Expected SplitPlan")

    counts = plan.candidate_class_group_counts

    if (
        len(counts) != len(SPLITS)
        or any(
            len(row) != len(class_names)
            or any(type(value) is not int or value < 0 for value in row)
            for row in counts
        )
    ):
        raise ValueError("Invalid class-group count matrix")

    targets = []

    for class_id, class_name in enumerate(class_names):
        support = sum(row[class_id] for row in counts)

        if support >= 5:
            minimum = (1, 2, 2)
        elif support >= 3:
            minimum = (1, 1, 1)
        else:
            minimum = (0, 0, 0)

        targets.append(
            ClassCoverageTarget(
                class_name=class_name,
                supporting_groups=support,
                minimum_group_counts=minimum,
                three_way_possible_by_count=support >= 3,
                two_holdout_possible_by_count=support >= 5,
            )
        )

    return tuple(targets)

def refine_trashcan_splits(
    profiles: Iterable[GroupProfile],
    seed: int = 42,
    max_moves: int = 100,
    class_names: Sequence[str] = CLASS_NAMES,
) -> SplitPlan:
    """Improve a provisional plan through deterministic whole-group changes.

    Each step applies the best single-group move. When no move helps, it
    applies the best swap of two groups from different partitions, which
    escapes cases where a dominant group blocks every single move. This
    local search does not guarantee globally optimal coverage.
    """
    if type(max_moves) is not int:
        raise TypeError("max_moves must be an integer")
    if max_moves < 0:
        raise ValueError("max_moves must be non-negative")

    groups = tuple(profiles)
    baseline = plan_trashcan_splits(
        groups, seed=seed, class_names=class_names
    )
    coverage_targets = candidate_coverage_targets(baseline, class_names)
    minimums = tuple(
        target.minimum_group_counts for target in coverage_targets
    )
    class_ids = range(len(class_names))

    assignments = {
        group_id: SPLITS.index(split)
        for group_id, split in baseline.assignments
    }
    sizes = [0, 0, 0]
    group_counts = [0, 0, 0]
    class_counts = [[0] * len(class_names) for _ in SPLITS]
    annotation_counts = [[0] * len(class_names) for _ in SPLITS]

    def transfer(profile: GroupProfile, index: int, sign: int) -> None:
        """Add (+1) or remove (-1) one group from a partition's totals."""
        sizes[index] += sign * len(profile.image_ids)
        group_counts[index] += sign
        for class_id, count in enumerate(profile.candidate_class_counts):
            if count > 0:
                class_counts[index][class_id] += sign
                annotation_counts[index][class_id] += sign * count

    for profile in groups:
        transfer(profile, assignments[profile.group_id], 1)

    total_images = sum(sizes)
    annotation_totals = tuple(
        sum(row[class_id] for row in annotation_counts)
        for class_id in class_ids
    )

    def quality() -> tuple[int, float]:
        """Rank coverage deficits before image and annotation imbalance."""
        deficit = sum(
            max(0, minimums[class_id][index] - class_counts[index][class_id])
            for class_id in class_ids
            for index in range(3)
        )
        error = 0.0

        for index, ratio in enumerate(SPLIT_RATIOS):
            error += (sizes[index] / total_images - ratio) ** 2 / ratio
            for class_id, total in enumerate(annotation_totals):
                if total > 0:
                    share = annotation_counts[index][class_id] / total
                    error += (share - ratio) ** 2 / ratio

        # Rounding keeps ties independent of floating-point noise.
        return deficit, round(error, 9)

    def apply(change: tuple[tuple[GroupProfile, int, int], ...]) -> None:
        for profile, source, target in change:
            transfer(profile, source, -1)
            transfer(profile, target, 1)

    def undo(change: tuple[tuple[GroupProfile, int, int], ...]) -> None:
        for profile, source, target in change:
            transfer(profile, target, -1)
            transfer(profile, source, 1)

    ordered = sorted(groups, key=lambda profile: profile.group_id)

    def single_moves():
        for profile in ordered:
            source = assignments[profile.group_id]
            # Never empty an existing partition.
            if group_counts[source] > 1:
                for target in range(3):
                    if target != source:
                        yield ((profile, source, target),)

    def swaps():
        for position, first in enumerate(ordered):
            first_split = assignments[first.group_id]
            for second in ordered[position + 1:]:
                second_split = assignments[second.group_id]
                if first_split != second_split:
                    yield (
                        (first, first_split, second_split),
                        (second, second_split, first_split),
                    )

    for _ in range(max_moves):
        best_quality = quality()
        best_change = None

        for candidates in (single_moves, swaps):
            # Sorted groups and strict improvement make ties reproducible.
            for change in list(candidates()):
                apply(change)
                candidate_quality = quality()
                undo(change)
                if candidate_quality < best_quality:
                    best_quality = candidate_quality
                    best_change = change
            if best_change is not None:
                break

        if best_change is None:
            break

        apply(best_change)
        for profile, _, target in best_change:
            assignments[profile.group_id] = target

    warnings = []

    for class_id, target in enumerate(coverage_targets):
        actual = tuple(class_counts[index][class_id] for index in range(3))
        total = annotation_totals[class_id]

        if not target.three_way_possible_by_count:
            warnings.append(
                f"{target.class_name}: only "
                f"{target.supporting_groups} candidate groups; "
                "three-way coverage is impossible by count"
            )
            continue

        if any(
            actual[index] < target.minimum_group_counts[index]
            for index in range(3)
        ):
            warnings.append(
                f"{target.class_name}: unmet provisional coverage "
                f"target; actual={actual}, "
                f"minimum={target.minimum_group_counts}"
            )

        if annotation_counts[0][class_id] < 0.50 * total:
            warnings.append(
                f"{target.class_name}: train holds only "
                f"{annotation_counts[0][class_id]} of {total} annotations"
            )

    for index, split in enumerate(SPLITS):
        if abs(sizes[index] / total_images - SPLIT_RATIOS[index]) > 0.10:
            warnings.append(
                f"{split}: image share differs by more than "
                "10 percentage points from the target"
            )

    return SplitPlan(
        assignments=tuple(sorted(
            (group_id, SPLITS[index])
            for group_id, index in assignments.items()
        )),
        image_counts=tuple(sizes),
        candidate_class_group_counts=tuple(
            tuple(row) for row in class_counts
        ),
        warnings=tuple(warnings),
    )
