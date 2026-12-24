"""Tests for segmentation, the estimator adapter, and the simulation."""

import cv2
import numpy as np
import pytest

from vision.src.core.contracts import CLASS_NAMES, Detection, FramePacket
from vision.src.mass_estimation.camera import CameraModel
from vision.src.mass_estimation.estimator import ProjectedAreaMassEstimator
from vision.src.mass_estimation.mass_models import fit_mass_model
from vision.src.mass_estimation.ranging import (
    FixedRange,
    RangeEstimate,
    RecordedRange,
)
from vision.src.mass_estimation.segmentation import BoxMask, GrabCutMask
from vision.src.mass_estimation.simulate import (
    SCALE_SCENARIOS,
    Scenario,
    make_objects,
    make_observations,
    scale_area_errors,
)
from vision.src.pipeline import Pipeline

METAL = CLASS_NAMES.index("trash_metal")
CORNERS = np.array([[250, 210], [400, 150], [430, 230], [280, 290]])


def make_frame() -> tuple[FramePacket, np.ndarray]:
    """A bright tilted rectangle on a noisy blue background."""
    rng = np.random.default_rng(0)
    image = np.full((480, 640, 3), (140, 90, 40), dtype=np.uint8)
    truth = np.zeros((480, 640), dtype=np.uint8)
    cv2.fillConvexPoly(truth, CORNERS, 1)
    image[truth == 1] = (200, 210, 220)
    image = np.clip(
        image + rng.normal(0, 6, image.shape), 0, 255
    ).astype(np.uint8)
    return FramePacket(image, "f1", "tank", "image"), truth.astype(bool)


def make_detection(class_id=METAL, box=(250.0, 150.0, 431.0, 291.0)):
    return Detection(class_id, 0.9, box)


def make_camera(**changes) -> CameraModel:
    values = {
        "camera_matrix": [[900, 0, 319.5], [0, 900, 239.5], [0, 0, 1]],
        "dist_coeffs": [0, 0, 0, 0, 0],
        "image_size": (640, 480),
        "medium": "water",
        "calibration_id": "cam1",
        "range_offset_mm": 20.0,
    }
    return CameraModel(**(values | changes))


def make_model():
    areas = [60, 80, 100, 120, 140]
    return fit_mass_model(
        "areal", list("abcde"), ["trash_metal"] * 5, areas,
        [0.16 * a for a in areas], "mass1",
    )


def make_estimator(**changes) -> ProjectedAreaMassEstimator:
    values = {
        "mask_provider": GrabCutMask(),
        "range_source": FixedRange(RangeEstimate(780, 8, "ruler")),
        "camera": make_camera(),
        "model": make_model(),
    }
    return ProjectedAreaMassEstimator(**(values | changes))


class _Detector:
    detector_id = "fake"

    def __init__(self, *detections):
        self._detections = detections

    def detect(self, image):
        return self._detections


# --- Masks --------------------------------------------------------------

def test_grabcut_beats_the_box():
    frame, truth = make_frame()

    def iou(provider):
        mask = provider.segment(make_detection(), frame)
        return (mask & truth).sum() / (mask | truth).sum()

    assert iou(GrabCutMask()) > 0.95
    assert iou(BoxMask()) < 0.7


def test_grabcut_needs_background():
    frame, _ = make_frame()
    full = make_detection(box=(0.0, 0.0, 640.0, 480.0))
    assert GrabCutMask().segment(full, frame) is None


# --- Estimator ----------------------------------------------------------

def test_pipeline_produces_a_correct_mass():
    frame, truth = make_frame()
    rov = make_detection(CLASS_NAMES.index("rov"), (1.0, 1.0, 30.0, 30.0))
    result = Pipeline(
        detector=_Detector(make_detection(), rov),
        mass_estimator=make_estimator(),
    ).run(frame)

    mass, skipped = (pair[1] for pair in result.object_results)
    expected = 0.16 * truth.sum() / 900**2 * 800**2 / 100
    assert mass.status == "estimated"
    assert mass.value_g == pytest.approx(expected, rel=0.03)
    assert mass.calibration_id == "cam1/mass1"
    assert skipped.status == "unavailable"


def test_detail_exposes_the_interval():
    frame, _ = make_frame()
    estimate, detail = make_estimator().estimate_with_detail(
        make_detection(), frame
    )
    assert detail.prediction.low_g < estimate.value_g
    assert estimate.value_g < detail.prediction.high_g


def test_range_moves_to_the_silhouette():
    frame, _ = make_frame()
    floor = FixedRange(RangeEstimate(813, 5, "floor", "support"))
    direct = make_estimator().estimate(make_detection(), frame)
    corrected = make_estimator(
        range_source=floor, half_height_mm={"trash_metal": (33.0, 5.0)}
    ).estimate(make_detection(), frame)
    assert corrected.value_g == pytest.approx(direct.value_g)
    missing = make_estimator(range_source=floor).estimate(
        make_detection(), frame
    )
    assert missing.status == "unavailable"


@pytest.mark.parametrize(
    "changes",
    [{"camera": None}, {"model": None},
     {"camera": make_camera(medium="air")}],
)
def test_missing_calibration_never_gives_a_number(changes):
    frame, _ = make_frame()
    estimate = make_estimator(**changes).estimate(make_detection(), frame)
    assert estimate.status == "uncalibrated"
    assert estimate.value_g is None


@pytest.mark.parametrize(
    ("detection", "changes", "reason"),
    [
        (make_detection(box=(0.0, 150.0, 431.0, 291.0)), {}, "border"),
        (make_detection(CLASS_NAMES.index("trash_wood")), {}, "trash_wood"),
        (make_detection(), {"range_source": RecordedRange("log", {})},
         "range"),
        (make_detection(), {"camera": make_camera(image_size=(64, 48))},
         "size"),
    ],
)
def test_unsupported_cases_explain_why(detection, changes, reason):
    frame, _ = make_frame()
    estimate = make_estimator(**changes).estimate(detection, frame)
    assert estimate.status == "unavailable"
    assert reason in estimate.reason


# --- Simulation ---------------------------------------------------------

def test_simulation_is_reproducible():
    objects = make_objects(3, seed=5)
    first = make_observations(objects, Scenario(), seed=6)
    assert first == make_observations(objects, Scenario(), seed=6)
    assert len(first) == 4 * 3 * 9


def test_simulated_scale_errors_match_theory():
    objects = make_objects(8, seed=1)
    errors = {
        s.name: scale_area_errors(make_observations(objects, s, 2)).mean()
        for s in SCALE_SCENARIOS
    }
    assert abs(errors["water calibration + direct range"]) < 0.01
    # An in-air focal length is n times too short: area grows by n^2.
    assert errors["camera calibrated in air"] == pytest.approx(
        1.333**2 - 1, abs=0.06
    )
    # Dropping a 20 mm offset at 600-1000 mm loses about 5 % of area.
    assert errors[
        "water calibration, port offset ignored"
    ] == pytest.approx(-0.05, abs=0.01)
    assert errors["distance to the floor, height ignored"] > 0.03
