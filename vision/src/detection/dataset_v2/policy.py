"""Annotation policies for detection dataset v2.

Policies turn unresolved parser records into accepted, rejected, or
review-required records. Original geometry and provenance are preserved.
"""

from collections.abc import Iterable
from dataclasses import replace

from vision.src.detection.dataset_v2.geometry import (
    Box,
    classify_box,
    clip_box,
    coco_xywh_to_xyxy,
)
from vision.src.detection.dataset_v2.manifest import (
    AnnotationRecord,
    ImageRecord,
)


# The audit found that every out-of-canvas TrashCan box exceeds an edge
# by about one pixel or less, so only that systematic excess is clipped.
MAX_CLIP_OVERFLOW_PX = 1.01

EXCLUDED_TRASHCAN_CATEGORIES = frozenset({
    "plant",
    "animal_fish",
    "animal_starfish",
    "animal_shells",
    "animal_crab",
    "animal_eel",
    "animal_etc",
})


def _max_overflow(box: Box, width: int, height: int) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, -x1, -y1, x2 - width, y2 - height)


def _boundary_contact(
    box: Box,
    width: int,
    height: int,
) -> tuple[bool, bool, bool, bool]:
    x1, y1, x2, y2 = box
    return x1 <= 0, y1 <= 0, x2 >= width, y2 >= height


def _resolve(
    annotation: AnnotationRecord,
    image: ImageRecord,
) -> AnnotationRecord:
    def unresolved(outcome: str, reason: str) -> AnnotationRecord:
        return replace(
            annotation,
            visible_box=None,
            outcome=outcome,
            reason=reason,
            detection_eligible=False,
            segmentation_eligible=False,
        )

    if annotation.class_id is None:
        if annotation.source_class_name in EXCLUDED_TRASHCAN_CATEGORIES:
            return unresolved("rejected", "excluded biological category")
        return unresolved("review_required", "unknown source category")

    if annotation.original_box is None:
        return unresolved("review_required", "missing or invalid source box")

    try:
        box = coco_xywh_to_xyxy(annotation.original_box)
    except ValueError as error:
        return unresolved("review_required", f"invalid source box: {error}")

    size = image.width, image.height

    if classify_box(box, *size) == "contained":
        visible, outcome, reason = box, "valid", None
    elif _max_overflow(box, *size) <= MAX_CLIP_OVERFLOW_PX:
        visible = clip_box(box, *size)
        outcome, reason = "clipped", "boundary excess of about one pixel"
        if visible is None:
            return unresolved("review_required", "no visible area")
    else:
        return unresolved(
            "review_required", "box exceeds the clipping tolerance"
        )

    # Polygons are kept, but masks have not been validated yet.
    return replace(
        annotation,
        visible_box=visible,
        outcome=outcome,
        reason=reason,
        boundary_contact=_boundary_contact(visible, *size),
        detection_eligible=True,
        segmentation_eligible=False,
    )


def apply_trashcan_policy(
    images: Iterable[ImageRecord],
    annotations: Iterable[AnnotationRecord],
) -> tuple[AnnotationRecord, ...]:
    """Resolve TrashCan annotations; order and count are preserved."""
    image_by_id = {image.image_id: image for image in images}
    seen = set()
    resolved = []

    for annotation in annotations:
        if annotation.source != "TrashCan":
            raise ValueError("Only TrashCan annotations are supported")

        image = image_by_id.get(annotation.image_id)
        if image is None:
            raise ValueError("Annotation references an unknown image")

        record = _resolve(annotation, image)

        if record.detection_eligible:
            key = record.image_id, record.class_id, record.visible_box
            if key in seen:
                record = replace(
                    record,
                    visible_box=None,
                    outcome="rejected",
                    reason="exact duplicate annotation",
                    boundary_contact=(False, False, False, False),
                    detection_eligible=False,
                )
            seen.add(key)

        resolved.append(record)

    return tuple(resolved)


def assign_final_splits(
    images: Iterable[ImageRecord],
    annotations: Iterable[AnnotationRecord],
    assignments: Iterable[tuple[str, str]],
) -> tuple[ImageRecord, ...]:
    """Apply a group plan; quarantine images with unresolved labels."""
    split_by_group = dict(assignments)
    unresolved = {
        annotation.image_id
        for annotation in annotations
        if annotation.outcome == "review_required"
    }
    result = []

    for image in images:
        if image.group_id not in split_by_group:
            raise ValueError(f"Group without a split: {image.group_id}")

        if image.image_id in unresolved:
            result.append(replace(
                image,
                final_split="quarantine",
                quarantine_reason="annotation requires review",
            ))
        else:
            result.append(replace(
                image,
                final_split=split_by_group[image.group_id],
            ))

    return tuple(result)
