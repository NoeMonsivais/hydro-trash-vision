"""Tests for refraction, camera calibration, and range sources."""

import math

import cv2
import numpy as np
import pytest

from vision.src.mass_estimation.area import projected_area
from vision.src.mass_estimation.calibrate_camera import (
    calibrate,
    with_range_offset,
)
from vision.src.mass_estimation.camera import CameraModel, fit_range_offset
from vision.src.mass_estimation.ranging import (
    LaserSpotCalibration,
    RangeEstimate,
    correct_acoustic_range,
    sound_speed_water,
    triangulate_range,
)
from vision.src.mass_estimation.refraction import (
    WATER_INDEX,
    paraxial_range_offset,
    project_radius,
    water_radius,
)


def make_camera(**changes) -> CameraModel:
    values = {
        "camera_matrix": [[500, 0, 319.5], [0, 500, 239.5], [0, 0, 1]],
        "dist_coeffs": [0, 0, 0, 0, 0],
        "image_size": (640, 480),
        "medium": "water",
        "calibration_id": "test",
    }
    return CameraModel(**(values | changes))


# --- Refraction ---------------------------------------------------------

def test_projection_inverts_ray_tracing():
    slopes = np.array([0.0, 0.1, 0.5, 1.2])
    radii = water_radius(slopes, 700.0, 15.0)
    np.testing.assert_allclose(
        project_radius(radii, 700.0, 15.0), slopes, atol=1e-9
    )


def test_ray_tracing_obeys_snell():
    slope = 0.6
    tan_water = water_radius(slope, 1.0, 0.0)
    ratio = math.sin(math.atan(slope)) / math.sin(math.atan(tan_water))
    assert ratio == pytest.approx(WATER_INDEX)


@pytest.mark.parametrize("z", [400.0, 800.0, 1500.0])
def test_paraxial_offset_is_exact_near_the_axis(z):
    offset = paraxial_range_offset(20.0)
    expected = WATER_INDEX * 0.5 / (z + offset)
    assert project_radius(0.5, z, 20.0) == pytest.approx(expected, rel=1e-5)


def test_point_beyond_critical_angle_is_rejected():
    with pytest.raises(ValueError, match="field of view"):
        project_radius(5000.0, 100.0, 0.0)


# --- Camera -------------------------------------------------------------

def test_angular_area_without_distortion_is_pixels_over_focal_squared():
    mask = np.zeros((480, 640), dtype=bool)
    mask[100:200, 50:300] = True
    mask[120:140, 100:150] = False  # A hole must not count.
    expected = (100 * 250 - 20 * 50) / 500**2
    assert make_camera().angular_area(mask) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("lens", "coeffs"),
    [("pinhole", [-0.25, 0.08, 0, 0, 0]), ("fisheye", [0.05, 0.01, 0, 0])],
)
def test_angular_area_corrects_lens_distortion(lens, coeffs):
    """A square drawn through the lens recovers its true size."""
    camera = make_camera(lens=lens, dist_coeffs=coeffs)
    left, top, side = 0.25, 0.15, 0.15
    steps = np.linspace(0, side, 200)
    outline = np.concatenate([
        np.column_stack([left + steps, np.full(200, top)]),
        np.column_stack([np.full(200, left + side), top + steps]),
        np.column_stack([left + steps[::-1], np.full(200, top + side)]),
        np.column_stack([np.full(200, left), top + steps[::-1]]),
    ])
    matrix, dist = camera.camera_matrix, camera.dist_coeffs
    if lens == "fisheye":
        pixels = cv2.fisheye.distortPoints(
            outline.reshape(-1, 1, 2), np.array(matrix), np.array(dist)
        )
    else:
        points = np.column_stack([outline, np.ones(len(outline))])
        pixels = cv2.projectPoints(
            points, np.zeros(3), np.zeros(3), np.array(matrix),
            np.array(dist),
        )[0]
    canvas = np.zeros((480, 640), dtype=np.uint8)
    shift = 6
    cv2.fillPoly(
        canvas,
        [np.round(pixels * 2**shift).astype(np.int32).reshape(-1, 1, 2)],
        1,
        shift=shift,
    )
    corrected = camera.angular_area(canvas.astype(bool))
    naive = canvas.sum() / 500**2
    # fillPoly also paints the outline: about half a pixel per side.
    assert corrected == pytest.approx(side**2, rel=0.035)
    assert abs(corrected - side**2) < abs(naive - side**2)


def test_angular_area_rejects_wrong_masks():
    with pytest.raises(ValueError, match="image_size"):
        make_camera().angular_area(np.zeros((10, 10), dtype=bool))
    with pytest.raises(ValueError, match="boolean"):
        make_camera().angular_area(np.zeros((480, 640), dtype=np.uint8))


def test_camera_round_trip(tmp_path):
    camera = make_camera(range_offset_mm=18.5, focal_rel_sigma=0.002)
    camera.save(tmp_path / "camera.json")
    loaded = CameraModel.load(tmp_path / "camera.json")
    np.testing.assert_array_equal(loaded.camera_matrix, camera.camera_matrix)
    assert loaded.range_offset_mm == 18.5
    assert loaded.image_size == (640, 480)


@pytest.mark.parametrize(
    "changes",
    [
        {"medium": "oil"},
        {"lens": "fisheye"},
        {"calibration_id": " "},
        {"camera_matrix": np.zeros((3, 3))},
        {"focal_rel_sigma": -0.1},
    ],
)
def test_camera_rejects_invalid_values(changes):
    with pytest.raises(ValueError):
        make_camera(**changes)


def test_range_offset_fit():
    ruler = np.array([500.0, 700.0, 900.0, 1100.0])
    gain, offset, sigma = fit_range_offset(ruler * 1.001 + 20, ruler)
    assert gain == pytest.approx(1.001)
    assert offset == pytest.approx(20)
    assert sigma == pytest.approx(0, abs=1e-6)


def test_underwater_calibration_recovers_focal_and_port_offset():
    """Boards seen through a refracting port give n * f and n * d."""
    focal_air, pupil = 700.0, 15.0
    grid = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 25.0
    board = np.column_stack([grid, np.zeros(len(grid))])
    rng = np.random.default_rng(3)

    corners, parallel = [], []
    for index in range(20):
        z = rng.uniform(600, 1000)
        flat = index % 2 == 0
        tilt = np.zeros(3) if flat else rng.uniform(-0.45, 0.45, size=3)
        center = np.array([*rng.uniform(-90, 90, size=2), z])
        points = (
            board - [100, 62.5, 0]
        ) @ cv2.Rodrigues(tilt)[0].T + center
        radius = np.hypot(points[:, 0], points[:, 1])
        image_radius = project_radius(radius, points[:, 2], pupil)
        corners.append(
            points[:, :2] / radius[:, None] * image_radius[:, None]
            * focal_air + [639.5, 479.5]
        )
        if flat:
            parallel.append((index, z))

    model, rms, depths = calibrate(corners, board, (1280, 960), "sim")
    assert rms < 0.1
    assert model.camera_matrix[0, 0] == pytest.approx(
        WATER_INDEX * focal_air, rel=0.01
    )

    model = with_range_offset(
        model, [depths[i] for i, _ in parallel], [z for _, z in parallel]
    )
    assert model.range_offset_mm == pytest.approx(
        paraxial_range_offset(pupil), abs=8
    )
    # What matters is the resulting scale, not each constant alone.
    effective = np.array([model.effective_range(z) for _, z in parallel])
    np.testing.assert_allclose(
        effective, [depths[i] for i, _ in parallel], rtol=0.003
    )


def test_calibration_needs_enough_boards():
    with pytest.raises(ValueError, match="boards"):
        calibrate([], np.zeros((4, 3)), (640, 480), "x")


def test_inconsistent_gain_is_rejected():
    with pytest.raises(ValueError, match="recalibrate"):
        with_range_offset(make_camera(), [600, 800, 1000], [450, 600, 750])


# --- Range and area -----------------------------------------------------

def test_surfaces_move_to_the_silhouette_plane():
    near = RangeEstimate(767.0, 3.0, "laser", "nearest")
    floor = RangeEstimate(833.0, 3.0, "ruler", "support")
    assert near.to_silhouette(33, 4).value_mm == 800
    assert floor.to_silhouette(33, 4).value_mm == 800
    assert near.to_silhouette(33, 4).sigma_mm == pytest.approx(5)


def test_triangulation_value_and_sigma():
    value, sigma = triangulate_range(0.125, 0.00125, 100.0, 1.0)
    assert value == pytest.approx(800)
    assert sigma == pytest.approx(800 * math.sqrt(2) * 0.01)


def test_laser_spot_calibration_handles_a_tilted_beam():
    ranges = np.array([500.0, 700.0, 900.0, 1100.0])
    spots = 0.02 + 80.0 / ranges
    laser = LaserSpotCalibration.fit(spots, ranges)
    value, sigma = laser.locate(0.02 + 80.0 / 800, 0.0005)
    assert value == pytest.approx(800)
    assert sigma == pytest.approx(800**2 * 0.0005 / 80, rel=1e-3)
    with pytest.raises(ValueError, match="track"):
        laser.locate(0.01, 0.0005)


def test_sound_speed_matches_reference_at_20_c():
    assert sound_speed_water(20.0) == pytest.approx(1482.4, abs=0.2)


def test_acoustic_correction():
    assert correct_acoustic_range(1000, 1500, 20) == pytest.approx(
        988.3, abs=0.2
    )


def test_area_and_its_uncertainty():
    mask = np.zeros((480, 640), dtype=bool)
    mask[200:250, 200:300] = True
    camera = make_camera(range_offset_mm=20, focal_rel_sigma=0.003)
    area = projected_area(
        mask, camera, RangeEstimate(780, 8, "ruler"), mask_rel_sigma=0.05
    )
    assert area.value_cm2 == pytest.approx(5000 / 500**2 * 800**2 / 100)
    assert area.range_rel_sigma == pytest.approx(0.02)
    assert area.camera_rel_sigma == pytest.approx(0.006)
    assert area.rel_sigma == pytest.approx(math.sqrt(
        0.05**2 + 0.02**2 + 0.006**2
    ))


def test_area_requires_the_silhouette_range():
    mask = np.ones((480, 640), dtype=bool)
    with pytest.raises(ValueError, match="silhouette"):
        projected_area(
            mask, make_camera(), RangeEstimate(800, 1, "laser", "nearest")
        )
