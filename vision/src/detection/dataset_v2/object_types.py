"""Object-type labels for the TrashCan boxes.

TrashCan ships two label sets for the same images: by material and by
object type ("instance version"). Mass per area depends on the type, so
the main detector uses it.

Boxes always come from the material version, which is more complete: 208
of its boxes are missing from the type version. Reading that version
directly would leave visible trash unlabeled and teach the detector to
ignore it. Those boxes are kept here as ``other_trash``.

The matched labels are stored in ``configs/trashcan_object_types.json``,
so nobody needs the type version to build the dataset. To derive that
file again:

    python -m vision.src.detection.dataset_v2.object_types \
        --material path/to/material_version --types path/to/instance_version
"""

import argparse
import json
from collections.abc import Iterable, Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from vision.src.core.contracts import CLASS_NAMES
from vision.src.detection.dataset_v2.manifest import AnnotationRecord

NAMED_TYPES = ("trash_bag", "trash_bottle", "trash_can", "trash_container")
OTHER_TRASH = "other_trash"
OBJECT_TYPES = (*NAMED_TYPES, OTHER_TRASH, "rov")
TYPES_PATH = (
    Path(__file__).resolve().parents[3]
    / "configs" / "trashcan_object_types.json"
)
ROV_MATERIAL_ID = CLASS_NAMES.index("rov")


def _boxes(root: Path):
    """Yield (split, id, file name, box, category) for one version."""
    for split in ("train", "val"):
        path = root / f"instances_{split}_trashcan.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        names = {item["id"]: item["name"] for item in data["categories"]}
        files = {item["id"]: item["file_name"] for item in data["images"]}
        for item in data["annotations"]:
            box = tuple(round(value, 2) for value in item["bbox"])
            yield (
                split, item["id"], files[item["image_id"]], box,
                names[item["category_id"]],
            )


def derive_types(material_root: Path, types_root: Path) -> dict:
    """Match both versions by image and box; keep only named types."""
    by_box: dict[tuple, str] = {}
    for _, _, name, box, category in _boxes(types_root):
        if by_box.setdefault((name, box), category) != category:
            raise ValueError(f"Two types share one box in {name}")

    types: dict[str, list[str]] = {name: [] for name in NAMED_TYPES}
    matched = set()
    for split, number, name, box, _ in _boxes(material_root):
        category = by_box.get((name, box))
        if category is not None:
            matched.add((name, box))
        if category in types:
            types[category].append(f"TrashCan:{split}:{number}")

    if len(matched) != len(by_box):
        raise ValueError(
            f"{len(by_box) - len(matched)} typed boxes match no material box"
        )
    return {
        "source": "TrashCan 1.0, instance version (Hong et al., 2020)",
        "material_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in (
                material_root / f"instances_{split}_trashcan.json"
                for split in ("train", "val")
            )
        },
        "types": types,
    }


def load_types(
    path: Path,
    material_sha256: Mapping[str, str],
) -> dict[str, str]:
    """Read annotation id -> type, checking it fits the local dataset."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["material_sha256"] != dict(material_sha256):
        raise ValueError("Object types belong to another TrashCan copy")
    if tuple(data["types"]) != NAMED_TYPES:
        raise ValueError("Unexpected object types")

    result: dict[str, str] = {}
    for name, ids in data["types"].items():
        for annotation_id in ids:
            if annotation_id in result:
                raise ValueError(f"Annotation typed twice: {annotation_id}")
            result[annotation_id] = name
    return result


def relabel_by_type(
    annotations: Iterable[AnnotationRecord],
    types: Mapping[str, str],
) -> tuple[AnnotationRecord, ...]:
    """Replace material classes with object types; boxes stay equal."""
    annotations = tuple(annotations)
    unknown = set(types) - {item.annotation_id for item in annotations}
    if unknown:
        raise ValueError(f"{len(unknown)} typed annotations do not exist")

    def class_id(item: AnnotationRecord) -> int | None:
        if item.class_id is None:
            return None
        if item.class_id == ROV_MATERIAL_ID:
            return OBJECT_TYPES.index("rov")
        return OBJECT_TYPES.index(types.get(item.annotation_id, OTHER_TRASH))

    return tuple(
        replace(item, class_id=class_id(item)) for item in annotations
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--material", type=Path, required=True)
    parser.add_argument("--types", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=TYPES_PATH)
    arguments = parser.parse_args()

    data = derive_types(arguments.material, arguments.types)
    arguments.output.write_text(
        json.dumps(data, indent=0) + "\n", encoding="utf-8"
    )
    for name, ids in data["types"].items():
        print(f"{name}: {len(ids)}")


if __name__ == "__main__":
    main()
