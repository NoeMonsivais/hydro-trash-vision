"""ColorUNet, the second restoration network of the project.

RestorationCNN draws the whole photo again. This network only predicts what
to change in it, in two parts:

1. A color branch looks at a thumbnail of the photo and predicts one color
   change for all of it: a 3x3 matrix and an offset.
2. A U-Net receives the untouched and the color-corrected photo, and predicts
   a correction to add, which recovers contrast.

Both parts start by changing nothing, so the training does not have to learn
to copy the photo first.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

VISION_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = VISION_ROOT / "checkpoints" / "color_unet"


class ConvBlock(nn.Module):
    """Two Conv -> GroupNorm -> SiLU layers.

    GroupNorm uses the statistics of the photo itself. BatchNorm uses
    averages of the training photos, and those of the sea and of a tank are
    very different.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ColorBranch(nn.Module):
    """Predict and apply one color change per photo."""

    def __init__(self):
        super().__init__()
        # Without normalization: the absolute color is the signal here.
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )
        # The mean and deviation of each channel, the numbers that classical
        # white balance uses, are added to the 64 learned ones.
        self.head = nn.Sequential(
            nn.Linear(64 + 6, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 12),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        thumbnail = F.adaptive_avg_pool2d(x, 64)
        features = self.encoder(thumbnail).mean(dim=(2, 3))
        statistics = [thumbnail.mean(dim=(2, 3)), thumbnail.std(dim=(2, 3))]
        change = self.head(torch.cat([features, *statistics], dim=1))

        identity = torch.eye(3, device=x.device)
        matrix = identity + change[:, :9].reshape(-1, 3, 3)
        offset = change[:, 9:].reshape(-1, 3, 1, 1)
        return torch.einsum("bij,bjhw->bihw", matrix, x) + offset


class ColorUNet(nn.Module):
    """Color branch followed by a residual U-Net.

    Takes and returns RGB photos in [0, 1] with shape (batch, 3, H, W), where
    H and W are multiples of 8, like RestorationCNN.
    """

    def __init__(self):
        super().__init__()
        self.color = ColorBranch()

        self.enc1 = ConvBlock(6, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.bottleneck = ConvBlock(128, 128)

        self.dec3 = ConvBlock(128 + 128, 64)
        self.dec2 = ConvBlock(64 + 64, 32)
        self.dec1 = ConvBlock(32 + 32, 32)

        self.residual = nn.Conv2d(32, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        balanced = self.color(x)

        skip1 = self.enc1(torch.cat([x, balanced], dim=1))
        skip2 = self.enc2(F.avg_pool2d(skip1, 2))
        skip3 = self.enc3(F.avg_pool2d(skip2, 2))
        deep = self.bottleneck(F.avg_pool2d(skip3, 2))

        up3 = self.dec3(torch.cat([self._double(deep), skip3], dim=1))
        up2 = self.dec2(torch.cat([self._double(up3), skip2], dim=1))
        up1 = self.dec1(torch.cat([self._double(up2), skip1], dim=1))

        restored = balanced + self.residual(up1)

        # Clamping while training would hide from the loss how far a pixel
        # went out of range.
        return restored if self.training else restored.clamp(0, 1)

    @staticmethod
    def _double(x: torch.Tensor) -> torch.Tensor:
        # A transposed convolution tends to leave a checkerboard pattern.
        return F.interpolate(
            x, scale_factor=2, mode="bilinear", align_corners=False
        )


def trained_models() -> dict[str, ColorUNet]:
    """Load every checkpoint of CHECKPOINT_DIR, by file name."""
    models = {}
    for path in sorted(CHECKPOINT_DIR.glob("*.pt")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = ColorUNet()
        model.load_state_dict(checkpoint["state_dict"])
        models[path.stem] = model.eval()
    return models
