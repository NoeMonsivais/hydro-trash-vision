"""Synthetic tests for refine_trashcan_splits."""

import pytest

from vision.src.core.contracts import CLASS_NAMES
from vision.src.detection.dataset_v2.splits import (
    GroupProfile,
    plan_trashcan_splits,
    refine_trashcan_splits,
)

SPLIT_NAMES = ("train", "val", "test")


def make_group(index, size=1, counts=None):
    vector = [0] * len(CLASS_NAMES)
    for class_id, count in (counts or {}).items():
        vector[class_id] = count
    return GroupProfile(
        source="TrashCan",
        group_id=f"TrashCan:group_{index:03d}",
        image_ids=tuple(
            f"TrashCan:group_{index:03d}:image_{i}" for i in range(size)
        ),
        candidate_class_counts=tuple(vector),
        unmapped_annotation_count=0,
        rejected_annotation_count=0,
    )


def concentrated_groups():
    """Seven class-6 groups; one holds most annotations, as rubber does."""
    rubber = (62, 10, 10, 8, 4, 3, 3)
    return tuple(
        make_group(
            index,
            size=index % 5 + 1,
            counts={6: rubber[index]} if index < 7 else {5: 1},
        )
        for index in range(40)
    )


def annotation_share(profiles, plan, class_id, split):
    assigned = dict(plan.assignments)
    total = sum(p.candidate_class_counts[class_id] for p in profiles)
    held = sum(
        p.candidate_class_counts[class_id]
        for p in profiles
        if assigned[p.group_id] == split
    )
    return held / total


def test_refine_is_deterministic_and_order_independent():
    profiles = concentrated_groups()
    expected = refine_trashcan_splits(profiles)
    assert refine_trashcan_splits(profiles) == expected
    assert refine_trashcan_splits(reversed(profiles)) == expected


def test_refine_assigns_each_group_once_and_counts_match():
    profiles = concentrated_groups()
    plan = refine_trashcan_splits(profiles)
    assigned = dict(plan.assignments)
    assert len(plan.assignments) == len(profiles)
    assert set(assigned) == {p.group_id for p in profiles}
    for index, split in enumerate(SPLIT_NAMES):
        members = [p for p in profiles if assigned[p.group_id] == split]
        assert plan.image_counts[index] == sum(len(p.image_ids) for p in members)
        for class_id in range(len(CLASS_NAMES)):
            assert plan.candidate_class_group_counts[index][class_id] == sum(
                p.candidate_class_counts[class_id] > 0 for p in members
            )


def test_refine_meets_minimum_group_coverage():
    plan = refine_trashcan_splits(concentrated_groups())
    train, val, test = (row[6] for row in plan.candidate_class_group_counts)
    assert train >= 1 and val >= 2 and test >= 2


@pytest.mark.parametrize("seed", range(10))
def test_refine_keeps_or_flags_low_train_share(seed):
    profiles = concentrated_groups()
    plan = refine_trashcan_splits(profiles, seed=seed)
    flagged = any("trash_rubber: train holds only" in w for w in plan.warnings)
    assert flagged == (annotation_share(profiles, plan, 6, "train") < 0.5)


def test_refine_with_zero_moves_keeps_the_baseline_assignment():
    profiles = concentrated_groups()
    assert (
        refine_trashcan_splits(profiles, max_moves=0).assignments
        == plan_trashcan_splits(profiles).assignments
    )


def test_refine_never_empties_a_partition():
    plan = refine_trashcan_splits([make_group(i, counts={5: 1}) for i in range(3)])
    assert all(count > 0 for count in plan.image_counts)


def test_refine_warns_when_train_lacks_annotations():
    groups = [make_group(0, 1, {6: 90})] + [
        make_group(i, 1, {6: 1}) for i in range(1, 12)
    ]
    warned = [
        plan
        for plan in (
            refine_trashcan_splits(groups, seed=s, max_moves=0) for s in range(40)
        )
        if any("train holds only" in w for w in plan.warnings)
    ]
    assert warned, "Fixture should exercise the train-share warning"


@pytest.mark.parametrize("value", [None, True, 1.0, "40"])
def test_refine_rejects_noninteger_max_moves(value):
    with pytest.raises(TypeError, match="max_moves"):
        refine_trashcan_splits(concentrated_groups(), max_moves=value)


def test_refine_rejects_negative_max_moves():
    with pytest.raises(ValueError, match="non-negative"):
        refine_trashcan_splits(concentrated_groups(), max_moves=-1)