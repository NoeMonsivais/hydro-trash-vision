"""Tests for the second restoration network."""

import torch

from vision.src.restoration import color_unet
from vision.src.restoration.color_unet import ColorBranch, ColorUNet


def test_new_network_returns_the_photo_untouched():
    photo = torch.rand(2, 3, 32, 48)
    restored = ColorUNet().eval()(photo)
    assert torch.allclose(restored, photo, atol=1e-6)


def test_color_branch_changes_all_the_photo_in_the_same_way():
    branch = ColorBranch()
    with torch.no_grad():
        # Red gains 10% of itself, and blue gains a fixed 0.2.
        branch.head[-1].bias[0] = 0.1
        branch.head[-1].bias[11] = 0.2

    photo = torch.rand(1, 3, 40, 40)
    red, green, blue = branch(photo)[0]
    assert torch.allclose(red, photo[0, 0] * 1.1, atol=1e-6)
    assert torch.allclose(green, photo[0, 1], atol=1e-6)
    assert torch.allclose(blue, photo[0, 2] + 0.2, atol=1e-6)


def test_loads_the_checkpoints_of_the_folder_by_name(tmp_path, monkeypatch):
    monkeypatch.setattr(color_unet, "CHECKPOINT_DIR", tmp_path)
    assert color_unet.trained_models() == {}

    network = ColorUNet()
    torch.nn.init.constant_(network.residual.bias, 0.1)
    torch.save({"state_dict": network.state_dict()}, tmp_path / "unet_sea.pt")

    models = color_unet.trained_models()
    assert list(models) == ["unet_sea"]
    photo = torch.full((1, 3, 16, 16), 0.5)
    assert torch.allclose(models["unet_sea"](photo), photo + 0.1, atol=1e-6)
