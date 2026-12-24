"""Weighing log: the reference masses, read from CSV.

Required columns: object_id, group, state, weigh1_g, weigh2_g, weigh3_g,
length_mm, width_mm, height_mm. Extra columns, such as notes, are
ignored. A template lives in ``vision/docs/mass_estimation``.
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

WEIGH_COLUMNS = ("weigh1_g", "weigh2_g", "weigh3_g")
SIZE_COLUMNS = ("length_mm", "width_mm", "height_mm")
STATES = ("intact", "crushed")


@dataclass(frozen=True, slots=True)
class WeighedObject:
    """One physical object, clean and dry."""

    object_id: str
    group: str
    state: str
    weighings_g: tuple[float, float, float]
    size_mm: tuple[float, float, float]

    @property
    def mass_g(self) -> float:
        return sum(self.weighings_g) / len(self.weighings_g)

    @property
    def spread_g(self) -> float:
        """Largest difference between weighings, to catch typos."""
        return max(self.weighings_g) - min(self.weighings_g)


def load_objects(
    path: Path | str,
    max_spread_g: float = 0.3,
) -> dict[str, WeighedObject]:
    """Read and validate the log, reporting the offending line."""
    objects: dict[str, WeighedObject] = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            try:
                item = _parse(row)
                if item.object_id in objects:
                    raise ValueError(f"repeated id {item.object_id}")
                if item.spread_g > max_spread_g:
                    raise ValueError(
                        f"weighings differ by {item.spread_g:.2f} g"
                    )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}, line {line}: {error}") from error
            objects[item.object_id] = item
    return objects


def _parse(row: dict[str, str]) -> WeighedObject:
    def number(column: str) -> float:
        value = float(row[column])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{column} must be positive")
        return value

    object_id, group = row["object_id"].strip(), row["group"].strip()
    state = row["state"].strip().lower()
    if not object_id or not group:
        raise ValueError("object_id and group are required")
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}")
    return WeighedObject(
        object_id=object_id,
        group=group,
        state=state,
        weighings_g=tuple(number(c) for c in WEIGH_COLUMNS),
        size_mm=tuple(number(c) for c in SIZE_COLUMNS),
    )
