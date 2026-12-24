"""Compare mask providers with TrashCan reference masks.

Every provider receives the same annotated box, so the comparison
isolates segmentation from detection. Only the validation split is used:
test stays untouched until every method is final.

    python -m vision.src.mass_estimation.evaluate_masks --limit 20
    python -m vision.src.mass_estimation.evaluate_masks --limit 300

Mass depends on area, so besides IoU the report gives the area ratio
(predicted / reference): its median is the bias, and its spread is the
``mask_rel_sigma`` that the mass estimator expects.
"""

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.src.core.contracts import Detection, FramePacket
from vision.src.detection.dataset_v2.build import (
    MERGES_PATH,
    SOURCE_ROOT,
    SPLIT_PATH,
    build,
    load_group_merges,
)
from vision.src.detection.dataset_v2.manifest import (
    AnnotationRecord,
    ImageRecord,
)
from vision.src.detection.dataset_v2.masks import reference_mask
from vision.src.mass_estimation.evaluation import bootstrap_by_object
from vision.src.mass_estimation.segmentation import (
    BoxMask,
    GrabCutMask,
    MaskProvider,
    SamMask,
)

EVALUATION_SPLIT = "val"
PROVIDERS: dict[str, Callable[[], MaskProvider]] = {
    "box": BoxMask,
    "grabcut": GrabCutMask,
    "mobile_sam": SamMask,
}
MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True, slots=True)
class MaskScore:
    """Result of one provider on one object."""

    provider: str
    annotation_id: str
    group_id: str
    class_name: str
    reference_px: int
    iou: float
    area_ratio: float
    milliseconds: float


def select_objects(
    images: Iterable[ImageRecord],
    annotations: Iterable[AnnotationRecord],
    limit: int | None,
    seed: int = 0,
) -> tuple[
    list[tuple[ImageRecord, AnnotationRecord, np.ndarray]], Counter[str]
]:
    """Pick validation waste objects, alternating between groups.

    Frames of one dive look alike, so taking turns covers more dives
    than drawing objects at random.
    """
    by_id = {
        image.image_id: image for image in images
        if image.final_split == EVALUATION_SPLIT
    }
    excluded: Counter[str] = Counter()
    queues = defaultdict(list)
    for item in annotations:
        image = by_id.get(item.image_id)
        if image is None or not item.detection_eligible:
            continue
        if item.source_class_name == "rov":
            continue
        mask, reason = reference_mask(item, image.width, image.height)
        if mask is None:
            excluded[reason] += 1
        else:
            queues[image.group_id].append((image, item))

    rng = np.random.default_rng(seed)
    order = []
    for name in sorted(queues):
        for turn, index in enumerate(rng.permutation(len(queues[name]))):
            order.append((turn, name, queues[name][index]))
    order.sort(key=lambda entry: entry[:2])
    chosen = [entry[2] for entry in order[:limit]]
    return [
        (image, item, reference_mask(item, image.width, image.height)[0])
        for image, item in chosen
    ], excluded


def score_providers(
    objects: Sequence[tuple[ImageRecord, AnnotationRecord, np.ndarray]],
    providers: Sequence[MaskProvider],
    source_root: Path,
) -> list[MaskScore]:
    """Segment every object with every provider."""
    scores = []
    for image, item, truth in objects:
        picture = cv2.imread(str(source_root / image.relative_path))
        if picture is None:
            raise FileNotFoundError(source_root / image.relative_path)
        frame = FramePacket(picture, image.image_id, "TrashCan", "image")
        detection = Detection(item.class_id, 1.0, item.visible_box)
        for provider in providers:
            start = time.perf_counter()
            mask = provider.segment(detection, frame)
            elapsed = (time.perf_counter() - start) * 1000
            if mask is None:
                mask = np.zeros_like(truth)
            scores.append(MaskScore(
                provider=provider.mask_id,
                annotation_id=item.annotation_id,
                group_id=image.group_id,
                class_name=item.source_class_name,
                reference_px=int(truth.sum()),
                iou=float((mask & truth).sum() / (mask | truth).sum()),
                area_ratio=float(mask.sum() / truth.sum()),
                milliseconds=elapsed,
            ))
    return scores


def summarize(scores: Sequence[MaskScore]) -> dict[str, float | int | list]:
    """Aggregate one provider. A missing mask counts as IoU 0."""
    iou = np.array([s.iou for s in scores])
    ratio = np.array([s.area_ratio for s in scores])
    found = ratio > 0
    logs = np.log(ratio[found])
    center = float(np.median(logs)) if found.any() else float("nan")
    summary = {
        "objects": len(scores),
        "groups": len({s.group_id for s in scores}),
        "mean_iou": float(iou.mean()),
        "median_area_ratio": float(np.exp(center)),
        "area_log_sigma": (
            float(MAD_TO_SIGMA * np.median(np.abs(logs - center)))
            if found.any() else float("nan")
        ),
        "no_mask": int((~found).sum()),
        "median_ms": float(np.median([s.milliseconds for s in scores])),
    }
    if summary["groups"] >= 2:
        low, high = bootstrap_by_object(
            [s.group_id for s in scores], lambda rows: iou[rows].mean()
        )
        summary["mean_iou_95"] = [float(low), float(high)]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--providers", nargs="+", choices=PROVIDERS, default=list(PROVIDERS)
    )
    parser.add_argument("--output", type=Path, default=Path("runs/masks"))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    print("Reading TrashCan and rebuilding the split...")
    images, annotations, frozen, _ = build(
        SOURCE_ROOT, load_group_merges(MERGES_PATH)
    )
    if json.loads(SPLIT_PATH.read_text(encoding="utf-8")) != frozen:
        raise SystemExit(f"Rebuilt split differs from {SPLIT_PATH}")

    objects, excluded = select_objects(
        images, annotations, args.limit, args.seed
    )
    print(f"{len(objects)} objects; excluded: {dict(excluded)}")
    scores = score_providers(
        objects, [PROVIDERS[name]() for name in args.providers], SOURCE_ROOT
    )

    report = {
        "split": EVALUATION_SPLIT,
        "seed": args.seed,
        "limit": args.limit,
        "excluded": dict(excluded),
        "providers": {},
    }
    print(f"\n{'provider':12s}{'mean IoU':>10s}{'area ratio':>12s}"
          f"{'spread':>9s}{'no mask':>9s}{'ms':>7s}")
    for name in args.providers:
        rows = [s for s in scores if s.provider == name]
        total = summarize(rows)
        report["providers"][name] = {
            "all": total,
            "by_class": {
                label: summarize([s for s in rows if s.class_name == label])
                for label in sorted({s.class_name for s in rows})
            },
        }
        print(
            f"{name:12s}{total['mean_iou']:10.3f}"
            f"{total['median_area_ratio']:12.2f}"
            f"{total['area_log_sigma']:9.2f}{total['no_mask']:9d}"
            f"{total['median_ms']:7.0f}"
        )

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output / "objects.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, MaskScore.__dataclass_fields__)
        writer.writeheader()
        writer.writerows(asdict(s) for s in scores)
    print(f"\nSaved {args.output}/summary.json and objects.csv")


if __name__ == "__main__":
    main()
