"""Tests for mass models, metrics, records, and the error budget."""

import math

import numpy as np
import pytest

from vision.src.mass_estimation.budget import (
    STAGES,
    Observation,
    error_budget,
)
from vision.src.mass_estimation.evaluation import (
    bootstrap_by_object,
    mass_metrics,
)
from vision.src.mass_estimation.mass_models import (
    MODEL_KINDS,
    MassModel,
    fit_mass_model,
)
from vision.src.mass_estimation.records import load_objects
from vision.src.mass_estimation.shell import (
    CONVEX_SURFACE_RATIO,
    areal_density,
    cylinder_projection,
    cylinder_surface,
)


def power_data(slope=0.8, noise=0.0, count=12, seed=0):
    rng = np.random.default_rng(seed)
    ids, groups, areas, masses = [], [], [], []
    for group, factor in (("can", 0.3), ("bag", 0.02)):
        for index in range(count):
            area = rng.uniform(60, 300)
            ids.append(f"{group}{index}")
            groups.append(group)
            areas.append(area)
            masses.append(
                factor * area**slope * math.exp(noise * rng.normal())
            )
    return ids, groups, areas, masses


# --- Models -------------------------------------------------------------

def test_power_model_recovers_exact_parameters():
    model = fit_mass_model("power", *power_data(), "exact")
    assert model.slope == pytest.approx(0.8)
    assert model.predict("can", 100).median_g == pytest.approx(
        0.3 * 100**0.8
    )
    assert model.predict("bag", 100).median_g == pytest.approx(
        0.02 * 100**0.8
    )


def test_areal_model_is_proportional_to_area():
    model = fit_mass_model("areal", *power_data(slope=1.0), "k")
    assert model.predict("can", 200).median_g == pytest.approx(60)


def test_mean_models_ignore_area():
    data = power_data()
    grouped = fit_mass_model("group_mean", *data, "g")
    overall = fit_mass_model("global_mean", *data, "o")
    assert (
        grouped.predict("can", 80).median_g
        == grouped.predict("can", 250).median_g
    )
    assert (
        overall.predict("can", 80).median_g
        == overall.predict("never seen", 80).median_g
    )


def test_unknown_group_has_no_prediction():
    model = fit_mass_model("areal", *power_data(), "k")
    assert not model.supports("tire")
    with pytest.raises(KeyError):
        model.predict("tire", 100)


def test_extrapolation_is_flagged():
    model = fit_mass_model("power", *power_data(), "p")
    assert not model.predict("can", 150).extrapolated
    assert model.predict("can", 3000).extrapolated


def test_area_uncertainty_widens_the_interval():
    model = fit_mass_model("power", *power_data(noise=0.1), "p")
    sharp, blurry = (
        model.predict("can", 150, sigma) for sigma in (0.0, 0.3)
    )
    assert blurry.low_g < sharp.low_g < sharp.high_g < blurry.high_g
    assert blurry.median_g == sharp.median_g


def test_repeated_photos_do_not_add_confidence():
    ids, groups, areas, masses = power_data(noise=0.2)
    once = fit_mass_model("power", ids, groups, areas, masses, "a")
    many = fit_mass_model(
        "power", ids * 5, groups * 5, areas * 5, masses * 5, "b"
    )
    first, second = (m.predict("can", 150) for m in (once, many))
    assert first.low_g == pytest.approx(second.low_g)
    assert first.high_g == pytest.approx(second.high_g)


def test_prediction_interval_covers_new_objects():
    hits = []
    for seed in range(150):
        ids, groups, areas, masses = power_data(
            noise=0.25, count=16, seed=seed
        )
        model = fit_mass_model(
            "power", ids[1:], groups[1:], areas[1:], masses[1:], "cv"
        )
        prediction = model.predict(groups[0], areas[0])
        hits.append(prediction.low_g <= masses[0] <= prediction.high_g)
    assert 0.83 <= np.mean(hits) <= 0.96  # Nominal 0.90.


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_model_round_trip(kind, tmp_path):
    model = fit_mass_model(kind, *power_data(noise=0.1), "v1")
    model.save(tmp_path / "model.json")
    loaded = MassModel.load(tmp_path / "model.json")
    assert loaded == model
    assert loaded.predict("can", 120) == model.predict("can", 120)


def test_fit_rejects_bad_data():
    with pytest.raises(ValueError, match="two objects"):
        fit_mass_model("areal", ["a", "b"], ["x", "y"], [1, 2], [1, 2], "c")
    with pytest.raises(ValueError, match="inconsistent"):
        fit_mass_model(
            "areal", ["a", "a", "b"], ["x"] * 3, [1, 2, 3], [5, 6, 7], "c"
        )
    with pytest.raises(ValueError, match="positive"):
        fit_mass_model("areal", ["a", "b"], ["x"] * 2, [0, 2], [1, 2], "c")
    with pytest.raises(ValueError, match="vary"):
        fit_mass_model(
            "power", ["a", "b", "c"], ["x"] * 3, [2, 2, 2], [1, 2, 3], "c"
        )


# --- Shell geometry -----------------------------------------------------

def test_cauchy_ratio_matches_random_cylinder_orientations():
    """Average projection over the sphere is a quarter of the surface."""
    sines = np.linspace(0, 1, 20001)
    mean = np.mean(
        [cylinder_projection(6.6, 12.2, math.asin(s)) for s in sines]
    )
    assert cylinder_surface(6.6, 12.2) / mean == pytest.approx(
        CONVEX_SURFACE_RATIO, rel=1e-3
    )


def test_expected_areal_density_of_a_can():
    assert areal_density(2.70, 0.15) == pytest.approx(0.162)


# --- Evaluation ---------------------------------------------------------

def test_metrics():
    metrics = mass_metrics([10, 20, 40], [12, 0, 38])
    assert metrics["mae_g"] == pytest.approx(8)
    assert metrics["bias_g"] == pytest.approx(-20 / 3)
    assert metrics["median_ape"] == pytest.approx(0.2)
    assert metrics["within_factor_2"] == pytest.approx(2 / 3)
    assert metrics["total_rel_error"] == pytest.approx(-20 / 70)


def test_bootstrap_does_not_narrow_with_repeated_photos():
    values = np.random.default_rng(1).normal(size=20)
    once = bootstrap_by_object(
        [str(i) for i in range(20)], lambda r: values[r].mean(), 500
    )
    repeated = np.tile(values, 10)
    many = bootstrap_by_object(
        [str(i) for i in range(20)] * 10, lambda r: repeated[r].mean(), 500
    )
    np.testing.assert_allclose(once, many)


# --- Error budget -------------------------------------------------------

def make_observations(**errors) -> list[Observation]:
    result = []
    for name, group, area, mass in zip(
        *power_data(noise=0.05), strict=True
    ):
        angular = area * 100 / 800**2
        result.append(Observation(
            object_id=name, mass_g=mass, true_group=group,
            true_angular=angular, true_scale_mm=800,
            est_group=errors.get("group", group),
            est_angular=angular * errors.get("mask", 1.0),
            est_scale_mm=800 * errors.get("scale", 1.0),
        ))
    return result


def test_budget_adds_up_to_the_full_system():
    budget = error_budget(
        make_observations(mask=1.5, scale=1.2), "power", samples=50
    )
    assert budget.model_only_g + sum(
        budget.contribution_g.values()
    ) == pytest.approx(budget.full_system_g)


@pytest.mark.parametrize(
    ("errors", "guilty"),
    [({"mask": 1.6}, "mask"), ({"scale": 1.3}, "scale"),
     ({"group": "can"}, "type")],
)
def test_budget_blames_only_the_faulty_stage(errors, guilty):
    budget = error_budget(make_observations(**errors), "power", samples=50)
    for stage in STAGES:
        if stage == guilty:
            assert budget.contribution_g[stage] > 1
        else:
            assert budget.contribution_g[stage] == pytest.approx(0)


def test_missed_objects_count_as_their_whole_mass():
    observations = make_observations(mask=0.0)
    budget = error_budget(observations, "group_mean", samples=50)
    assert budget.full_system_g == pytest.approx(
        np.mean([o.mass_g for o in observations])
    )


# --- Weighing log -------------------------------------------------------

HEADER = (
    "object_id,group,state,weigh1_g,weigh2_g,weigh3_g,"
    "length_mm,width_mm,height_mm,notes\n"
)


def test_load_objects(tmp_path):
    path = tmp_path / "objects.csv"
    path.write_text(
        HEADER + "C-001,can,intact,13.1,13.0,13.2,122,66,66,cola\n",
        encoding="utf-8-sig",  # Excel adds this mark.
    )
    item = load_objects(path)["C-001"]
    assert item.mass_g == pytest.approx(13.1)
    assert item.size_mm == (122, 66, 66)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("C-1,can,intact,13.1,31.0,13.2,122,66,66,", "differ"),
        ("C-1,can,broken,13,13,13,122,66,66,", "state"),
        ("C-1,can,intact,13,13,,122,66,66,", "line 2"),
        ("C-1,can,intact,13,13,0,122,66,66,", "positive"),
        (" ,can,intact,13,13,13,122,66,66,", "required"),
    ],
)
def test_load_objects_reports_bad_rows(tmp_path, row, message):
    path = tmp_path / "objects.csv"
    path.write_text(HEADER + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_objects(path)


def test_load_objects_rejects_repeated_ids(tmp_path):
    row = "C-1,can,intact,13,13,13,122,66,66,\n"
    path = tmp_path / "objects.csv"
    path.write_text(HEADER + row * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="line 3.*repeated"):
        load_objects(path)
