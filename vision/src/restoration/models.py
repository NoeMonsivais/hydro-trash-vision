"""Registry of restoration networks and their checkpoint format."""

from pathlib import Path

import torch
from torch import nn

from vision.src.restoration.color_unet import ColorUNet
from vision.src.restoration.deep_model import RestorationCNN

ARCHITECTURES: dict[str, type[nn.Module]] = {
    "simple_cnn": RestorationCNN,
    "color_unet": ColorUNet,
}


def build_model(architecture: str) -> nn.Module:
    if architecture not in ARCHITECTURES:
        raise ValueError(
            f"Unknown architecture {architecture!r}, "
            f"expected one of {sorted(ARCHITECTURES)}"
        )
    return ARCHITECTURES[architecture]()


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    """Load a checkpoint in evaluation mode.

    Accepts both formats used in the project: the original one, a bare
    state_dict of RestorationCNN, and the current one, a dictionary that also
    records the architecture name.
    """
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )

    if "architecture" in checkpoint:
        model = build_model(checkpoint["architecture"])
        state_dict = checkpoint["state_dict"]
    else:
        model = build_model("simple_cnn")
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    return model.to(device).eval()
