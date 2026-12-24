"""YOLO detection export for dataset v2.

The export is written to a temporary sibling directory, verified, and
only then renamed, so a failed build never leaves a partial dataset.
Images are copied and data.yaml has no absolute path, which keeps the
dataset usable after moving it to another machine.
"""

import shutil
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from vision.src.core.contracts import CLASS_NAMES
from vision.src.detection.dataset_v2.geometry import (
    xyxy_to_yolo,
    yolo_to_xyxy,
)
from vision.src.detection.dataset_v2.manifest import (
    AnnotationRecord,
    ImageRecord,
)


EXPORT_SPLITS = ("train", "val", "test")
ROUND_TRIP_TOLERANCE_PX = 0.01


def _label_line(annotation: AnnotationRecord, image: ImageRecord) -> str:
    values = xyxy_to_yolo(annotation.visible_box, image.width, image.height)
    return " ".join(
        [str(annotation.class_id), *(f"{value:.8f}" for value in values)]
    )


def _write(
    root: Path,
    source_root: Path,
    images: list[ImageRecord],
    labels: dict[str, list[AnnotationRecord]],
    class_names: Sequence[str],
) -> None:
    for split in EXPORT_SPLITS:
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)

    for image in images:
        name = Path(image.relative_path).name
        shutil.copyfile(
            source_root / image.relative_path,
            root / "images" / image.final_split / name,
        )
        lines = [_label_line(item, image) for item in labels[image.image_id]]
        label_path = root / "labels" / image.final_split / name
        label_path.with_suffix(".txt").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    names = "\n".join(
        f"  {index}: {name}" for index, name in enumerate(class_names)
    )
    (root / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )


def _verify(
    root: Path,
    images: list[ImageRecord],
    labels: dict[str, list[AnnotationRecord]],
) -> None:
    """Read the written files back and compare them with the records."""
    for kind in ("images", "labels"):
        written = sum(1 for path in (root / kind).glob("*/*") if path.is_file())
        if written != len(images):
            raise RuntimeError(f"Expected {len(images)} {kind}, got {written}")

    for image in images:
        name = Path(image.relative_path).with_suffix(".txt").name
        path = root / "labels" / image.final_split / name
        lines = path.read_text(encoding="utf-8").splitlines()
        expected = labels[image.image_id]

        if len(lines) != len(expected):
            raise RuntimeError(f"Label count mismatch: {path}")

        for line, annotation in zip(lines, expected):
            class_id, *values = line.split()
            box = yolo_to_xyxy(
                [float(value) for value in values], image.width, image.height
            )
            if int(class_id) != annotation.class_id or any(
                abs(actual - original) > ROUND_TRIP_TOLERANCE_PX
                for actual, original in zip(box, annotation.visible_box)
            ):
                raise RuntimeError(f"Label round trip failed: {path}")


def export_yolo(
    images: Iterable[ImageRecord],
    annotations: Iterable[AnnotationRecord],
    source_root: Path,
    output_dir: Path,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, dict[str, int]]:
    """Export non-quarantined images and return per-split totals."""
    source_root, output_dir = Path(source_root), Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")

    images = list(images)
    if any(image.final_split is None for image in images):
        raise ValueError("Every image needs a final split before export")

    exported = [i for i in images if i.final_split in EXPORT_SPLITS]
    stems = {Path(image.relative_path).stem for image in exported}
    if len(stems) != len(exported):
        raise ValueError("Image filename collision")

    split_by_group = {}
    for image in exported:
        previous = split_by_group.setdefault(image.group_id, image.final_split)
        if previous != image.final_split:
            raise ValueError(f"Group crosses splits: {image.group_id}")

    labels = defaultdict(list)
    for annotation in annotations:
        if annotation.detection_eligible:
            labels[annotation.image_id].append(annotation)

    temporary = output_dir.with_name(output_dir.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Remove the unfinished build: {temporary}")

    temporary.mkdir(parents=True)
    try:
        _write(temporary, source_root, exported, labels, class_names)
        _verify(temporary, exported, labels)
        temporary.rename(output_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    return {
        split: {
            "images": sum(i.final_split == split for i in exported),
            "negative_images": sum(
                i.final_split == split and not labels[i.image_id]
                for i in exported
            ),
            "annotations": sum(
                len(labels[i.image_id])
                for i in exported
                if i.final_split == split
            ),
        }
        for split in EXPORT_SPLITS
    }
