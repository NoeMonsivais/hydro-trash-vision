"""Synthetic tests for the provisional dataset-v2 acquisition-group inventory.

No real images, GPU, model checkpoints, or trained detectors are required.
These tests cover S1 inventory and the provisional S2.1 group planner.
"""

from dataclasses import FrozenInstanceError

import pytest

from vision.src.core.contracts import CLASS_NAMES
from vision.src.detection.dataset_v2.manifest import (
    AnnotationRecord,
    ImageRecord,
)
from vision.src.detection.dataset_v2.splits import (
    GroupProfile,
    build_group_profiles,
    SplitPlan,
    ClassCoverageTarget,
    candidate_coverage_targets,
    plan_trashcan_splits,
)


def make_image(
    index=1,
    *,
    source="TrashCan",
    group="video_a",
    digest=None,
    final_split=None,
    quarantine_reason=None,
):
    """Create a valid image with stable, source-qualified identifiers."""
    return ImageRecord(
        source=source,
        image_id=f"{source}:img_{index}",
        relative_path=f"images/img_{index}.jpg",
        width=480,
        height=270,
        group_id=f"{source}:{group}",
        original_split="train" if source == "TrashCan" else "unspecified",
        image_sha256=digest if digest is not None else f"{index:064x}",
        final_split=final_split,
        quarantine_reason=quarantine_reason,
    )


def make_annotation(
    index=1,
    *,
    image=None,
    class_id=5,
    outcome="review_required",
    detection_eligible=False,
):
    """Create an annotation whose export status is independent of its class."""
    if image is None:
        image = make_image()
    accepted = outcome in ("valid", "clipped")
    return AnnotationRecord(
        source=image.source,
        annotation_id=f"{image.source}:ann_{index}",
        image_id=image.image_id,
        source_class_name="unmapped" if class_id is None else CLASS_NAMES[class_id],
        class_id=class_id,
        raw_annotation='{"synthetic": true}',
        original_box=(1.0, 2.0, 10.0, 12.0),
        original_box_format="coco_xywh",
        original_polygons=None,
        visible_box=(1.0, 2.0, 11.0, 14.0) if accepted else None,
        outcome=outcome,
        reason=None if outcome == "valid" else "pending review or rejected",
        detection_eligible=detection_eligible,
    )


def test_inventory_accepts_empty_inputs():
    assert build_group_profiles([], []) == ()


def test_inventory_builds_single_empty_group():
    image = make_image()
    (profile,) = build_group_profiles([image], [])
    assert isinstance(profile, GroupProfile)
    assert profile.source == "TrashCan"
    assert profile.group_id == "TrashCan:video_a"
    assert profile.image_ids == (image.image_id,)
    assert profile.candidate_class_counts == (0,) * len(CLASS_NAMES)
    assert profile.unmapped_annotation_count == 0
    assert profile.rejected_annotation_count == 0


def test_inventory_returns_tuples_for_profiles_and_image_ids():
    result = build_group_profiles([make_image()], [])
    assert isinstance(result, tuple)
    assert isinstance(result[0].image_ids, tuple)
    assert isinstance(result[0].candidate_class_counts, tuple)


def test_group_profile_is_frozen_and_slotted():
    profile = build_group_profiles([make_image()], [])[0]
    with pytest.raises(FrozenInstanceError):
        profile.group_id = "TrashCan:another"
    assert not hasattr(profile, "__dict__")


def test_inventory_sorts_groups_by_qualified_id():
    images = [
        make_image(1, group="z"),
        make_image(2, group="a"),
        make_image(3, group="m"),
    ]
    profiles = build_group_profiles(images, [])
    assert tuple(p.group_id for p in profiles) == (
        "TrashCan:a", "TrashCan:m", "TrashCan:z"
    )


def test_inventory_sorts_image_ids_within_group():
    images = [make_image(9), make_image(2), make_image(10)]
    (profile,) = build_group_profiles(images, [])
    assert profile.image_ids == (
        "TrashCan:img_10", "TrashCan:img_2", "TrashCan:img_9"
    )


def test_inventory_is_independent_of_input_order():
    images = [make_image(1, group="z"), make_image(2, group="a")]
    annotations = [
        make_annotation(1, image=images[0], class_id=5),
        make_annotation(2, image=images[1], class_id=0),
    ]
    assert build_group_profiles(images, annotations) == build_group_profiles(
        reversed(images), reversed(annotations)
    )


def test_inventory_accepts_single_pass_iterators():
    images = [make_image(1), make_image(2)]
    annotations = [make_annotation(1, image=images[0])]
    profiles = build_group_profiles(iter(images), iter(annotations))
    assert len(profiles) == 1
    assert len(profiles[0].image_ids) == 2


def test_inventory_does_not_modify_input_records():
    image = make_image()
    annotation = make_annotation(image=image)
    images = [image]
    annotations = [annotation]
    build_group_profiles(images, annotations)
    assert images == [image]
    assert annotations == [annotation]
    assert image.final_split is None
    assert annotation.outcome == "review_required"
    assert not annotation.detection_eligible


@pytest.mark.parametrize("source", ["TrashCan", "RiSID", "WPBB"])
def test_inventory_retains_source_qualified_groups(source):
    image = make_image(source=source)
    profile = build_group_profiles([image], [])[0]
    assert profile.source == source
    assert profile.group_id == f"{source}:video_a"


def test_inventory_does_not_merge_equal_local_group_names_across_sources():
    images = [
        make_image(1, source="TrashCan"),
        make_image(2, source="RiSID"),
        make_image(3, source="WPBB"),
    ]
    profiles = build_group_profiles(images, [])
    assert len(profiles) == 3
    assert {p.source for p in profiles} == {"TrashCan", "RiSID", "WPBB"}


def test_inventory_counts_multiple_annotations_per_image():
    image = make_image()
    annotations = [
        make_annotation(1, image=image, class_id=5),
        make_annotation(2, image=image, class_id=5),
        make_annotation(3, image=image, class_id=0),
    ]
    profile = build_group_profiles([image], annotations)[0]
    assert profile.candidate_class_counts[5] == 2
    assert profile.candidate_class_counts[0] == 1
    assert sum(profile.candidate_class_counts) == 3


@pytest.mark.parametrize("class_id", [0, 1, 5, len(CLASS_NAMES) - 1])
def test_inventory_counts_each_mapped_class_as_candidate(class_id):
    image = make_image()
    annotation = make_annotation(image=image, class_id=class_id)
    profile = build_group_profiles([image], [annotation])[0]
    assert profile.candidate_class_counts[class_id] == 1
    assert sum(profile.candidate_class_counts) == 1


@pytest.mark.parametrize("outcome", ["review_required", "valid", "clipped"])
def test_inventory_counts_mapped_labels_regardless_of_review_status(outcome):
    image = make_image()
    annotation = make_annotation(image=image, outcome=outcome)
    profile = build_group_profiles([image], [annotation])[0]
    assert profile.candidate_class_counts[5] == 1


def test_inventory_counts_accepted_but_export_ineligible_label_as_candidate():
    image = make_image()
    annotation = make_annotation(image=image, outcome="valid", detection_eligible=False)
    profile = build_group_profiles([image], [annotation])[0]
    assert profile.candidate_class_counts[5] == 1


def test_inventory_counts_unmapped_annotations_separately():
    image = make_image()
    annotations = [
        make_annotation(1, image=image, class_id=None),
        make_annotation(2, image=image, class_id=5),
        make_annotation(3, image=image, class_id=None),
    ]
    profile = build_group_profiles([image], annotations)[0]
    assert profile.unmapped_annotation_count == 2
    assert profile.candidate_class_counts[5] == 1
    assert profile.rejected_annotation_count == 0


def test_inventory_counts_rejected_even_if_class_is_known():
    image = make_image()
    annotation = make_annotation(image=image, class_id=5, outcome="rejected")
    profile = build_group_profiles([image], [annotation])[0]
    assert profile.rejected_annotation_count == 1
    assert profile.unmapped_annotation_count == 0
    assert sum(profile.candidate_class_counts) == 0


def test_inventory_counts_rejected_unmapped_only_as_rejected():
    image = make_image()
    annotation = make_annotation(image=image, class_id=None, outcome="rejected")
    profile = build_group_profiles([image], [annotation])[0]
    assert profile.rejected_annotation_count == 1
    assert profile.unmapped_annotation_count == 0


def test_inventory_assigns_annotation_to_group_of_its_image():
    first = make_image(1, group="first")
    second = make_image(2, group="second")
    annotations = [make_annotation(1, image=second, class_id=8)]
    profiles = build_group_profiles([first, second], annotations)
    counts = {p.group_id: p.candidate_class_counts for p in profiles}
    assert sum(counts["TrashCan:first"]) == 0
    assert counts["TrashCan:second"][8] == 1


def test_inventory_allows_multiple_images_with_one_group_and_one_hash():
    images = [
        make_image(1, digest="a" * 64),
        make_image(2, digest="a" * 64),
    ]
    profile = build_group_profiles(images, [])[0]
    assert len(profile.image_ids) == 2


def test_inventory_rejects_same_hash_in_two_groups():
    images = [
        make_image(1, group="a", digest="f" * 64),
        make_image(2, group="b", digest="f" * 64),
    ]
    with pytest.raises(ValueError, match="Identical image content"):
        build_group_profiles(images, [])


def test_inventory_rejects_same_hash_in_two_sources():
    images = [
        make_image(1, source="TrashCan", digest="f" * 64),
        make_image(2, source="RiSID", digest="f" * 64),
    ]
    with pytest.raises(ValueError, match="Identical image content"):
        build_group_profiles(images, [])


def test_inventory_rejects_duplicate_image_ids():
    image = make_image()
    with pytest.raises(ValueError, match="Duplicate image ID"):
        build_group_profiles([image, image], [])


def test_inventory_rejects_duplicate_annotation_ids():
    image = make_image()
    annotation = make_annotation(image=image)
    with pytest.raises(ValueError, match="Duplicate annotation ID"):
        build_group_profiles([image], [annotation, annotation])


def test_inventory_rejects_annotation_referencing_unknown_image():
    image = make_image(1)
    other = make_image(2)
    annotation = make_annotation(image=other)
    with pytest.raises(ValueError, match="unknown image"):
        build_group_profiles([image], [annotation])


def test_inventory_rejects_annotations_when_there_are_no_images():
    with pytest.raises(ValueError, match="unknown image"):
        build_group_profiles([], [make_annotation()])


@pytest.mark.parametrize("split", ["train", "val", "test", "quarantine"])
def test_inventory_rejects_images_with_existing_final_split(split):
    image = make_image(
        final_split=split,
        quarantine_reason="reviewed missing labels" if split == "quarantine" else None,
    )
    with pytest.raises(ValueError, match="without final splits"):
        build_group_profiles([image], [])


def test_inventory_cannot_assign_a_final_split_implicitly():
    images = [make_image(1, group="a"), make_image(2, group="b")]
    build_group_profiles(images, [])
    assert all(image.final_split is None for image in images)


def test_inventory_does_not_require_annotations_for_every_image():
    first = make_image(1)
    second = make_image(2)
    profile = build_group_profiles([first, second], [make_annotation(image=first)])[0]
    assert len(profile.image_ids) == 2
    assert profile.candidate_class_counts[5] == 1


def test_inventory_counts_mapped_unmapped_and_rejected_independently():
    image = make_image()
    annotations = [
        make_annotation(1, image=image, class_id=0),
        make_annotation(2, image=image, class_id=5),
        make_annotation(3, image=image, class_id=None),
        make_annotation(4, image=image, class_id=5, outcome="rejected"),
        make_annotation(5, image=image, class_id=None, outcome="rejected"),
    ]
    profile = build_group_profiles([image], annotations)[0]
    assert profile.candidate_class_counts[0] == 1
    assert profile.candidate_class_counts[5] == 1
    assert sum(profile.candidate_class_counts) == 2
    assert profile.unmapped_annotation_count == 1
    assert profile.rejected_annotation_count == 2


# -----------------------------------------------------------------------------
# S2.1: provisional group-disjoint TrashCan partition planning
# -----------------------------------------------------------------------------


def make_profile(index, *, size=1, classes=(), source="TrashCan", group_id=None):
    """Make a synthetic group without source images or annotations."""
    counts = [0] * len(CLASS_NAMES)
    for class_id in classes:
        counts[class_id] += 1
    return GroupProfile(
        source=source,
        group_id=group_id or f"{source}:group_{index:03d}",
        image_ids=tuple(f"{source}:group_{index:03d}:image_{i}" for i in range(size)),
        candidate_class_counts=tuple(counts),
        unmapped_annotation_count=0,
        rejected_annotation_count=0,
    )


def sample_profiles():
    """Use unequal sizes and class co-occurrence to exercise the planner."""
    return tuple(
        make_profile(
            index,
            size=index % 5 + 1,
            classes=(index % len(CLASS_NAMES), (index + 3) % len(CLASS_NAMES)),
        )
        for index in range(20)
    )


def test_planner_returns_frozen_slotted_plan():
    plan = plan_trashcan_splits(sample_profiles())
    assert isinstance(plan, SplitPlan)
    with pytest.raises(FrozenInstanceError):
        plan.image_counts = (0, 0, 0)
    assert not hasattr(plan, "__dict__")


def test_planner_is_reproducible_for_same_seed():
    profiles = sample_profiles()
    assert plan_trashcan_splits(profiles, seed=42) == plan_trashcan_splits(
        profiles, seed=42
    )


def test_planner_is_independent_of_profile_order():
    profiles = sample_profiles()
    forward = plan_trashcan_splits(profiles)
    backward = plan_trashcan_splits(reversed(profiles))
    assert forward == backward


def test_planner_accepts_single_pass_iterators():
    profiles = sample_profiles()
    assert plan_trashcan_splits(iter(profiles)) == plan_trashcan_splits(profiles)


@pytest.mark.parametrize("seed", [-100, 0, 1, 42, 10**12])
def test_planner_accepts_integer_seeds(seed):
    assert len(plan_trashcan_splits(sample_profiles(), seed=seed).assignments) == 20


@pytest.mark.parametrize("seed", [None, True, 42.0, "42", [], {}])
def test_planner_rejects_noninteger_seeds(seed):
    with pytest.raises(TypeError, match="seed"):
        plan_trashcan_splits(sample_profiles(), seed=seed)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_planner_rejects_too_few_groups(count):
    with pytest.raises(ValueError, match="At least three"):
        plan_trashcan_splits(tuple(make_profile(i) for i in range(count)))


@pytest.mark.parametrize("invalid", [None, 1, "not a profile", {}])
def test_planner_rejects_nonprofile_members(invalid):
    with pytest.raises(TypeError, match="Expected GroupProfile"):
        plan_trashcan_splits([make_profile(1), make_profile(2), invalid])


def test_planner_assigns_each_group_once():
    profiles = sample_profiles()
    plan = plan_trashcan_splits(profiles)
    assert len(plan.assignments) == len(profiles)
    assert {group for group, _ in plan.assignments} == {
        profile.group_id for profile in profiles
    }
    assert len(dict(plan.assignments)) == len(profiles)


def test_planner_assignments_are_sorted_by_group_id():
    plan = plan_trashcan_splits(reversed(sample_profiles()))
    assert plan.assignments == tuple(sorted(plan.assignments))


def test_planner_never_splits_a_group():
    profiles = sample_profiles()
    assignments = dict(plan_trashcan_splits(profiles).assignments)
    assert all(assignments[profile.group_id] in ("train", "val", "test") for profile in profiles)
    assert all(profile.group_id in assignments for profile in profiles)


def test_planner_uses_all_three_partitions():
    plan = plan_trashcan_splits(sample_profiles())
    assert {split for _, split in plan.assignments} == {"train", "val", "test"}
    assert all(count > 0 for count in plan.image_counts)


def test_planner_image_counts_match_actual_assignments():
    profiles = sample_profiles()
    plan = plan_trashcan_splits(profiles)
    assigned = dict(plan.assignments)
    counts = tuple(
        sum(len(p.image_ids) for p in profiles if assigned[p.group_id] == split)
        for split in ("train", "val", "test")
    )
    assert plan.image_counts == counts
    assert sum(counts) == sum(len(p.image_ids) for p in profiles)


def test_planner_equal_size_groups_track_ratio_with_one_image_tolerance():
    profiles = [make_profile(i) for i in range(20)]
    plan = plan_trashcan_splits(profiles)
    assert all(
        abs(actual - target) <= 1
        for actual, target in zip(plan.image_counts, (14, 3, 3))
    )


def test_planner_class_group_counts_match_assignments():
    profiles = sample_profiles()
    plan = plan_trashcan_splits(profiles)
    assigned = dict(plan.assignments)
    expected = tuple(
        tuple(
            sum(
                p.candidate_class_counts[class_id] > 0
                for p in profiles
                if assigned[p.group_id] == split
            )
            for class_id in range(len(CLASS_NAMES))
        )
        for split in ("train", "val", "test")
    )
    assert plan.candidate_class_group_counts == expected


def test_planner_counts_groups_not_annotation_multiplicity():
    groups = [
        make_profile(1, classes=(5, 5, 5)),
        make_profile(2, classes=(5,)),
        make_profile(3, classes=(5,)),
    ]
    plan = plan_trashcan_splits(groups)
    assert sum(row[5] for row in plan.candidate_class_group_counts) == 3


def test_planner_reports_impossible_three_way_coverage():
    groups = [make_profile(1, classes=(5,)), make_profile(2), make_profile(3)]
    plan = plan_trashcan_splits(groups)
    assert any("trash_plastic:" in warning and "impossible" in warning for warning in plan.warnings)


def test_planner_warns_on_zero_support():
    plan = plan_trashcan_splits([make_profile(i) for i in range(3)])
    assert any("trash_plastic: only 0 candidate groups" in w for w in plan.warnings)


def test_planner_warns_on_unbalanced_three_way_coverage():
    # All five candidate groups support the same class, so at least one
    # val/test split has fewer than two independent groups.
    profiles = [make_profile(i, classes=(5,)) for i in range(5)]
    plan = plan_trashcan_splits(profiles)
    assert any("trash_plastic: fewer than two candidate groups" in w for w in plan.warnings)


def test_planner_does_not_claim_three_way_infeasible_with_three_groups():
    profiles = [make_profile(i, classes=(5,)) for i in range(3)]
    plan = plan_trashcan_splits(profiles)
    assert plan.candidate_class_group_counts[0][5] == 1
    assert plan.candidate_class_group_counts[1][5] == 1
    assert plan.candidate_class_group_counts[2][5] == 1
    assert not any(w.startswith("trash_plastic:") for w in plan.warnings)


def test_planner_reports_missing_coverage_without_claiming_infeasibility():
    # Search across deterministic seeds for a coverage gap; report it as
    # unresolved rather than mathematically impossible.
    profiles = [make_profile(i, classes=(5,) if i < 3 else ()) for i in range(12)]
    plans = [plan_trashcan_splits(profiles, seed=seed) for seed in range(40)]
    with_gap = [
        p for p in plans
        if any(row[5] == 0 for row in p.candidate_class_group_counts)
    ]
    assert with_gap, "Fixture should exercise missing candidate coverage"
    assert any(
        "trash_plastic: missing candidate coverage" in warning
        for warning in with_gap[0].warnings
    )


def test_planner_does_not_modify_profiles():
    profiles = list(sample_profiles())
    baseline = list(profiles)
    plan_trashcan_splits(profiles)
    assert profiles == baseline


def test_planner_accepts_exactly_three_groups():
    plan = plan_trashcan_splits([make_profile(i) for i in range(3)])
    assert len(plan.assignments) == 3
    assert {split for _, split in plan.assignments} == {"train", "val", "test"}


def test_planner_rejects_nontrashcan_source():
    profiles = [make_profile(1), make_profile(2), make_profile(3, source="RiSID")]
    with pytest.raises(ValueError, match="Only source-qualified TrashCan"):
        plan_trashcan_splits(profiles)


def test_planner_rejects_wrong_group_prefix():
    profiles = [
        make_profile(1), make_profile(2),
        make_profile(3, group_id="WPBB:group_3"),
    ]
    with pytest.raises(ValueError, match="Only source-qualified TrashCan"):
        plan_trashcan_splits(profiles)


def test_planner_rejects_duplicate_group_id():
    profiles = [make_profile(1), make_profile(2), make_profile(1, size=2)]
    with pytest.raises(ValueError, match="Duplicate group ID"):
        plan_trashcan_splits(profiles)


def test_planner_rejects_group_without_images():
    profiles = [make_profile(1), make_profile(2), make_profile(3, size=0)]
    with pytest.raises(ValueError, match="Groups cannot be empty"):
        plan_trashcan_splits(profiles)


def test_planner_rejects_duplicate_image_within_group():
    profile = make_profile(3)
    duplicate = GroupProfile(
        source=profile.source,
        group_id=profile.group_id,
        image_ids=("TrashCan:shared", "TrashCan:shared"),
        candidate_class_counts=profile.candidate_class_counts,
        unmapped_annotation_count=0,
        rejected_annotation_count=0,
    )
    with pytest.raises(ValueError, match="Image ID is repeated"):
        plan_trashcan_splits([make_profile(1), make_profile(2), duplicate])


def test_planner_rejects_duplicate_image_between_groups():
    first = make_profile(1)
    second = make_profile(2)
    third = make_profile(3)
    third = GroupProfile(
        source=third.source,
        group_id=third.group_id,
        image_ids=first.image_ids,
        candidate_class_counts=third.candidate_class_counts,
        unmapped_annotation_count=0,
        rejected_annotation_count=0,
    )
    with pytest.raises(ValueError, match="Image ID is repeated"):
        plan_trashcan_splits([first, second, third])


@pytest.mark.parametrize(
    "invalid_counts",
    [
        (0,) * (len(CLASS_NAMES) - 1),
        (0,) * (len(CLASS_NAMES) + 1),
        (-1,) + (0,) * (len(CLASS_NAMES) - 1),
        (True,) + (0,) * (len(CLASS_NAMES) - 1),
        (1.0,) + (0,) * (len(CLASS_NAMES) - 1),
    ],
)
def test_planner_rejects_invalid_candidate_count_vectors(invalid_counts):
    profile = make_profile(3)
    malformed = GroupProfile(
        source=profile.source,
        group_id=profile.group_id,
        image_ids=profile.image_ids,
        candidate_class_counts=invalid_counts,
        unmapped_annotation_count=0,
        rejected_annotation_count=0,
    )
    with pytest.raises(ValueError, match="Invalid candidate class counts"):
        plan_trashcan_splits([make_profile(1), make_profile(2), malformed])


# S2.2-A: group-count coverage requirements (append to test_dataset_v2_splits.py)
# Add ClassCoverageTarget and candidate_coverage_targets to the existing
# imports from vision.src.detection.dataset_v2.splits.


def _coverage_plan(distribution):
    """Construct a plan with synthetic class-5 group support."""
    rows = [[0] * len(CLASS_NAMES) for _ in range(3)]
    for split_index, count in enumerate(distribution):
        rows[split_index][5] = count
    return SplitPlan(
        assignments=(),
        image_counts=(0, 0, 0),
        candidate_class_group_counts=tuple(tuple(row) for row in rows),
        warnings=(),
    )


@pytest.mark.parametrize(
    "distribution,minimum,three_way,two_holdout",
    [
        ((0, 0, 0), (0, 0, 0), False, False),
        ((1, 0, 0), (0, 0, 0), False, False),
        ((1, 1, 0), (0, 0, 0), False, False),
        ((1, 1, 1), (1, 1, 1), True, False),
        ((4, 0, 0), (1, 1, 1), True, False),
        ((5, 0, 0), (1, 2, 2), True, True),
        ((1, 2, 2), (1, 2, 2), True, True),
        ((2, 3, 4), (1, 2, 2), True, True),
    ],
)
def test_coverage_requirements_follow_group_counts(
    distribution, minimum, three_way, two_holdout
):
    target = candidate_coverage_targets(_coverage_plan(distribution))[5]
    assert target.class_name == "trash_plastic"
    assert target.supporting_groups == sum(distribution)
    assert target.minimum_group_counts == minimum
    assert target.three_way_possible_by_count is three_way
    assert target.two_holdout_possible_by_count is two_holdout


def test_coverage_targets_follow_canonical_class_order():
    targets = candidate_coverage_targets(_coverage_plan((1, 2, 2)))
    assert isinstance(targets, tuple)
    assert tuple(target.class_name for target in targets) == CLASS_NAMES
    assert all(isinstance(target, ClassCoverageTarget) for target in targets)
    assert all(target.supporting_groups == 0 for target in targets[:5])
    assert all(target.supporting_groups == 0 for target in targets[6:])


def test_coverage_feasibility_is_only_count_based():
    target = candidate_coverage_targets(_coverage_plan((5, 0, 0)))[5]
    assert target.two_holdout_possible_by_count
    # The function must not claim that the CURRENT assignment meets 1/2/2.
    assert target.minimum_group_counts == (1, 2, 2)


def test_coverage_targets_preserve_input_and_are_frozen():
    plan = _coverage_plan((1, 1, 1))
    original_counts = plan.candidate_class_group_counts
    targets = candidate_coverage_targets(plan)
    assert plan.candidate_class_group_counts == original_counts
    with pytest.raises(FrozenInstanceError):
        targets[5].supporting_groups = 99
    assert not hasattr(targets[5], "__dict__")


def test_coverage_counts_agree_with_a_real_provisional_plan():
    plan = plan_trashcan_splits(sample_profiles())
    targets = candidate_coverage_targets(plan)
    for class_id, target in enumerate(targets):
        assert target.supporting_groups == sum(
            row[class_id] for row in plan.candidate_class_group_counts
        )


@pytest.mark.parametrize("bad_plan", [None, 3, [], "not a plan"])
def test_coverage_rejects_nonplan_arguments(bad_plan):
    with pytest.raises(TypeError, match="Expected SplitPlan"):
        candidate_coverage_targets(bad_plan)


@pytest.mark.parametrize(
    "bad_matrix",
    [
        (),
        ((0,) * len(CLASS_NAMES),) * 2,
        ((0,) * (len(CLASS_NAMES) - 1),) * 3,
        ((-1,) + (0,) * (len(CLASS_NAMES) - 1),) * 3,
        ((True,) + (0,) * (len(CLASS_NAMES) - 1),) * 3,
        ((1.5,) + (0,) * (len(CLASS_NAMES) - 1),) * 3,
    ],
)
def test_coverage_rejects_invalid_class_count_matrix(bad_matrix):
    plan = SplitPlan(
        assignments=(),
        image_counts=(0, 0, 0),
        candidate_class_group_counts=bad_matrix,
        warnings=(),
    )
    with pytest.raises(ValueError, match="Invalid class-group count matrix"):
        candidate_coverage_targets(plan)

