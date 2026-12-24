"""Tests for the second round of restoration experiments."""

import json

import cv2
import numpy as np
import pytest
import torch

from vision.src.restoration import paired_data
from vision.src.restoration.color_unet import ColorUNet
from vision.src.restoration.compare_restoration import (
    PSNR_CAP,
    main as compare,
    paired_difference,
    score,
)
from vision.src.restoration.deep_model import RestorationCNN
from vision.src.restoration.inference import CNNRestorer
from vision.src.restoration.losses import RestorationLoss, ssim
from vision.src.restoration.models import build_model, load_model
from vision.src.restoration.paired_data import (
    FOLDER_SUFFIXES,
    PairedImages,
    augment_pair,
    find_sources,
)
from vision.src.restoration.reference_method import (
    limited_gray_world,
    rayleigh_stretch,
    restore_reference_pipeline,
)
from vision.src.restoration.train_color_unet import (
    learning_rate,
    parse_args,
    sample_batch,
    train,
)

CPU = torch.device("cpu")


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    """Small UIEB/EUVP lookalike nested the way Kaggle mounts datasets."""
    rng = np.random.default_rng(0)
    root = tmp_path / "input"
    splits = {}

    for label, (degraded, reference) in FOLDER_SUFFIXES.items():
        names = [f"{i}.png" for i in range(6)]
        splits[label] = {
            "train": names[:4], "val": names[4:5], "test": names[5:]
        }
        for suffix in (degraded, reference):
            folder = root.joinpath("some-dataset", label, *suffix)
            folder.mkdir(parents=True)
            for name in names:
                image = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
                cv2.imwrite(str(folder / name), image)

    splits_path = tmp_path / "splits.json"
    splits_path.write_text(json.dumps(splits), encoding="utf-8")
    monkeypatch.setattr(PairedImages.__init__, "__defaults__", (splits_path, None, None))
    monkeypatch.setattr(paired_data, "IMAGE_SIZE", 32)
    return root


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------

def test_color_unet_starts_as_identity():
    image = torch.rand(2, 3, 32, 48)
    output = ColorUNet().eval()(image)
    assert torch.allclose(output, image, atol=1e-6)


def test_color_unet_output_is_bounded_only_at_inference():
    model = ColorUNet()
    torch.nn.init.constant_(model.residual.bias, 5.0)
    image = torch.rand(1, 3, 16, 16)
    assert model.train()(image).max() > 1
    assert model.eval()(image).max() <= 1


def test_every_color_unet_parameter_receives_gradient_after_one_step():
    torch.manual_seed(0)
    model = ColorUNet().train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    image, target = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)

    # Zero-initialized output layers block the gradient on the first step.
    for _ in range(2):
        optimizer.zero_grad()
        RestorationLoss()(model(image), target).backward()
        optimizer.step()

    assert all(p.grad.abs().sum() > 0 for p in model.parameters())


def test_checkpoints_of_both_formats_load_and_run(tmp_path):
    old, new = tmp_path / "old.pt", tmp_path / "new.pt"
    torch.save(RestorationCNN().state_dict(), old)
    torch.save(
        {"architecture": "color_unet", "state_dict": ColorUNet().state_dict()},
        new,
    )
    assert isinstance(load_model(old, CPU), RestorationCNN)
    assert isinstance(load_model(new, CPU), ColorUNet)

    image = np.random.default_rng(0).integers(0, 256, (45, 61, 3), np.uint8)
    restored = CNNRestorer(checkpoint_path=new, device="cpu").restore(image)
    assert np.abs(restored.astype(int) - image).max() <= 1


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model("missing")


# ------------------------------------------------------------
# Loss
# ------------------------------------------------------------

def test_loss_matches_skimage_ssim_and_is_zero_for_equal_images():
    from skimage.metrics import structural_similarity

    rng = np.random.default_rng(0)
    first = rng.random((3, 48, 48), dtype=np.float32)
    second = np.clip(first + rng.normal(0, 0.1, first.shape), 0, 1)
    second = second.astype(np.float32)

    _, full_map = structural_similarity(
        first, second, channel_axis=0, data_range=1.0, gaussian_weights=True,
        sigma=1.5, use_sample_covariance=False, full=True,
    )
    ours = ssim(torch.from_numpy(first)[None], torch.from_numpy(second)[None])
    assert float(ours) == pytest.approx(full_map[:, 5:-5, 5:-5].mean(), abs=1e-4)

    image = torch.from_numpy(first)[None]
    assert float(RestorationLoss()(image, image)) == pytest.approx(0, abs=1e-6)


# ------------------------------------------------------------
# Data
# ------------------------------------------------------------

def test_find_sources_lists_missing_folders(tmp_path):
    with pytest.raises(FileNotFoundError, match="raw-890.*underwater_dark/trainB"):
        find_sources(tmp_path)


def test_pairs_match_the_files_on_disk(data_root):
    data = PairedImages("train", data_root)
    assert len(data) == 16
    path = data_root / "some-dataset" / "UIEB" / "reference-890" / "2.png"
    expected = cv2.resize(cv2.imread(str(path)), (32, 32))[:, :, ::-1]
    actual = data.reference[data.filenames.index("2.png")]
    assert np.array_equal(actual.permute(1, 2, 0).numpy(), expected)


def test_augmentation_keeps_pairs_aligned():
    image = torch.rand(8, 3, 16, 16)
    first, second = augment_pair(image, 1 - image, np.random.default_rng(1))
    assert torch.allclose(first, 1 - second)
    assert not torch.equal(first, image)


def test_balanced_sampling_follows_the_weights():
    groups = {
        "UIEB": np.arange(10), "EUVP-underwater_dark": np.arange(10, 1000)
    }
    drawn = sample_batch(groups, 6_000, np.random.default_rng(0))
    assert (drawn < 10).mean() == pytest.approx(0.4 / 0.6, abs=0.03)


# ------------------------------------------------------------
# Reference method and comparison
# ------------------------------------------------------------

def test_red_gain_is_limited():
    image = np.full((8, 8, 3), (120, 120, 20), np.uint8)
    assert limited_gray_world(image)[0, 0, 2] == 30


def test_rayleigh_stretch_expands_contrast_and_handles_flat_images():
    ramp = np.tile(np.arange(100, 130, dtype=np.uint8), (30, 1))
    image = np.dstack([ramp] * 3)
    assert np.ptp(rayleigh_stretch(image)) > np.ptp(image)
    flat = np.full((16, 16, 3), 90, np.uint8)
    assert restore_reference_pipeline(flat).shape == flat.shape


def test_returning_the_input_is_perfect_against_the_input_only():
    rng = np.random.default_rng(0)
    degraded, reference = rng.integers(0, 256, (2, 32, 32, 3), dtype=np.uint8)
    result = score(degraded, reference, degraded)
    assert result["psnr_input"] == PSNR_CAP
    assert result["ssim_input"] == pytest.approx(1)
    assert result["psnr"] < 15


def test_paired_difference_interval_contains_the_mean():
    baseline = np.random.default_rng(0).normal(20, 3, 200)
    noise = np.random.default_rng(1).normal(0, 0.5, 200)
    result = paired_difference(baseline + 1 + noise, baseline)
    assert result["low"] < result["mean"] < result["high"]
    assert result["low"] > 0.8


# ------------------------------------------------------------
# Training
# ------------------------------------------------------------

def test_learning_rate_warms_up_and_decays():
    rates = [learning_rate(step, 1000, 1.0) for step in range(1000)]
    assert rates[0] == pytest.approx(0.05)
    assert max(rates) == pytest.approx(1.0)
    assert rates[-1] < 0.011


def test_resumed_training_matches_an_uninterrupted_run(
    data_root, tmp_path, monkeypatch
):
    def arguments(output, *extra):
        return parse_args(
            ["--data-root", str(data_root), "--output", str(tmp_path / output),
             "--steps", "4", "--val-every", "2", "--batch-size", "2", *extra]
        )

    full = train(arguments("full")).with_name("last.pt")

    # Interrupt the second run right after its first checkpoint.
    import vision.src.restoration.train_color_unet as module
    original = module.sample_batch
    calls = []

    def interrupted(*args):
        calls.append(1)
        if len(calls) > 2:
            raise KeyboardInterrupt
        return original(*args)

    monkeypatch.setattr(module, "sample_batch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        train(arguments("cut"))
    monkeypatch.setattr(module, "sample_batch", original)

    with pytest.raises(FileExistsError):
        train(arguments("cut"))
    resumed = train(arguments("cut", "--resume")).with_name("last.pt")

    first, second = (torch.load(p, weights_only=True) for p in (full, resumed))
    for key, value in first["ema"].items():
        assert torch.allclose(value, second["ema"][key], atol=1e-6), key


def test_training_can_use_only_uieb(data_root, tmp_path):
    for folder in data_root.glob("some-dataset/EUVP*"):
        folder.rename(tmp_path / folder.name)  # EUVP is not even required

    best = train(
        parse_args(
            ["--data-root", str(data_root), "--output", str(tmp_path / "runs"),
             "--sources", "UIEB", "--smoke"]
        )
    )
    assert best.parent.name == "color_unet_uieb_seed0"
    assert set(torch.load(best, weights_only=True)["val_psnr"]) == {
        "UIEB", "mean"
    }


@pytest.mark.parametrize("model", ["color_unet", "simple_cnn"])
def test_smoke_training_and_comparison_run_end_to_end(data_root, tmp_path, model):
    best = train(
        parse_args(
            ["--data-root", str(data_root), "--output", str(tmp_path / "runs"),
             "--model", model, "--smoke"]
        )
    )
    compare(
        ["--data-root", str(data_root), "--output", str(tmp_path / "report"),
         "--checkpoint", f"mine={best}"]
    )
    report = (tmp_path / "report" / "val" / "report.md").read_text()
    assert "| mine |" in report and "## All (n=4)" in report
    assert len(list((tmp_path / "report" / "val" / "gallery").iterdir())) == 4
