"""Mass estimator compatible with the pipeline coordinator."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from vision.src.core.contracts import Detection, FramePacket, MassEstimate
from vision.src.mass_estimation.area import AreaEstimate, projected_area
from vision.src.mass_estimation.camera import CameraModel
from vision.src.mass_estimation.mass_models import MassModel, MassPrediction
from vision.src.mass_estimation.ranging import RangeEstimate, RangeSource
from vision.src.mass_estimation.segmentation import MaskProvider

GroupResolver = Callable[[Detection, FramePacket], str]


def material_group(detection: Detection, frame: FramePacket) -> str:
    """Use the detector class as the calibration group."""
    return detection.class_name


@dataclass(frozen=True, slots=True)
class MassDetail:
    """Intermediate values behind one numerical estimate."""

    group: str
    distance: RangeEstimate
    area: AreaEstimate
    prediction: MassPrediction


class ProjectedAreaMassEstimator:
    """Estimate mass from mask, range, camera, and a fitted model.

    ``half_height_mm`` maps each group to (mean, sigma) of half its
    height above the tank floor. It is needed only when the range source
    does not measure the silhouette plane directly.
    """

    mass_estimator_id = "projected_area"

    def __init__(
        self,
        *,
        mask_provider: MaskProvider,
        range_source: RangeSource,
        camera: CameraModel | None = None,
        model: MassModel | None = None,
        group_resolver: GroupResolver = material_group,
        half_height_mm: Mapping[str, tuple[float, float]] | None = None,
        mask_rel_sigma: float = 0.0,
    ) -> None:
        self._masks = mask_provider
        self._ranges = range_source
        self._camera = camera
        self._model = model
        self._group = group_resolver
        self._half_height = dict(half_height_mm or {})
        self._mask_rel_sigma = mask_rel_sigma

    def estimate(
        self,
        detection: Detection,
        frame: FramePacket,
    ) -> MassEstimate:
        """Return the contract used by the pipeline."""
        return self.estimate_with_detail(detection, frame)[0]

    def estimate_with_detail(
        self,
        detection: Detection,
        frame: FramePacket,
    ) -> tuple[MassEstimate, MassDetail | None]:
        """Also return area, range, and the prediction interval."""
        if self._camera is None or self._model is None:
            missing = "camera" if self._camera is None else "mass model"
            return MassEstimate(
                status="uncalibrated",
                method_id=self.mass_estimator_id,
                reason=f"No {missing} calibration loaded",
            ), None
        if self._camera.medium != "water":
            return MassEstimate(
                status="uncalibrated",
                method_id=self.mass_estimator_id,
                reason="Camera calibration was not made under water",
            ), None
        if self._camera.image_size != (frame.width, frame.height):
            return self._unavailable("Frame size differs from calibration")

        x1, y1, x2, y2 = detection.bbox_xyxy
        if (
            x1 < 1 or y1 < 1
            or x2 > frame.width - 1 or y2 > frame.height - 1
        ):
            return self._unavailable("Object is cut by the image border")

        group = self._group(detection, frame)
        if not self._model.supports(group):
            return self._unavailable(f"No mass calibration for {group}")

        mask = self._masks.segment(detection, frame)
        if mask is None or not mask.any():
            return self._unavailable("Segmentation found no object")

        distance = self._ranges.measure(detection, mask, frame)
        if distance is None:
            return self._unavailable("No range measurement for this frame")
        if distance.surface != "silhouette":
            if group not in self._half_height:
                return self._unavailable(f"No object height for {group}")
            distance = distance.to_silhouette(*self._half_height[group])

        area = projected_area(
            mask, self._camera, distance, self._mask_rel_sigma
        )
        prediction = self._model.predict(
            group, area.value_cm2, area.rel_sigma
        )

        assumptions = [
            "Dry mass of an object similar to the calibration set",
            f"Mask: {self._masks.mask_id}",
            f"Range: {distance.source_id}",
        ]
        if prediction.extrapolated:
            assumptions.append("Area is outside the calibrated range")

        return MassEstimate(
            status="estimated",
            value_g=prediction.median_g,
            method_id=f"{self.mass_estimator_id}:{self._model.kind}",
            calibration_id=(
                f"{self._camera.calibration_id}/{self._model.calibration_id}"
            ),
            assumptions=tuple(assumptions),
        ), MassDetail(group, distance, area, prediction)

    @staticmethod
    def _unavailable(reason: str) -> tuple[MassEstimate, None]:
        return MassEstimate(status="unavailable", reason=reason), None
