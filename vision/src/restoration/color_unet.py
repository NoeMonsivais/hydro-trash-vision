"""
Color-aware U-Net: second-generation underwater restoration model.

RestorationCNN has to correct the global color cast with local convolutions
only, and its receptive field covers a small part of the image. This model
splits the problem in two:

1. A global branch looks at a small thumbnail of the whole image and predicts
   one affine color transform (3x3 matrix plus offset) for that image.
2. A U-Net receives both the original and the color-corrected image and
   predicts a residual that recovers local contrast and detail.

Both parts start as the identity, so training begins from "return the input"
instead of having to learn to copy the image first.

Expects tensors of shape (batch, 3, H, W), float32 in [0, 1], RGB, with H and
W divisible by 8 -- the same contract as RestorationCNN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two Conv -> GroupNorm -> SiLU layers.

    GroupNorm replaces BatchNorm because it keeps no running statistics:
    training batches mix UIEB and EUVP, whose color statistics are very
    different, so shared running averages would fit neither at inference.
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


class GlobalColorBranch(nn.Module):
    """Predict and apply one affine color transform per image.

    The input is always reduced to a fixed-size thumbnail, so the predicted
    color correction barely depends on the resolution of the image.
    """

    def __init__(self, thumbnail_size: int = 64, width: int = 32):
        super().__init__()
        self.thumbnail_size = thumbnail_size

        # No normalization here: absolute color is exactly the signal needed.
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width * 2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(width * 2, width * 2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )
        # Channel means and standard deviations are the statistics used by
        # classical white balance, so they are given explicitly.
        self.head = nn.Sequential(
            nn.Linear(width * 2 + 6, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 12),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        thumbnail = F.adaptive_avg_pool2d(x, self.thumbnail_size)
        features = self.encoder(thumbnail).mean(dim=(2, 3))
        statistics = torch.cat(
            [thumbnail.mean(dim=(2, 3)), thumbnail.std(dim=(2, 3))], dim=1
        )
        params = self.head(torch.cat([features, statistics], dim=1))

        identity = torch.eye(3, device=x.device, dtype=params.dtype)
        matrix = identity + params[:, :9].reshape(-1, 3, 3)
        offset = params[:, 9:].reshape(-1, 3, 1, 1)

        return torch.einsum("bij,bjhw->bihw", matrix, x) + offset


class ColorUNet(nn.Module):
    """Global color correction followed by residual local refinement."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.color = GlobalColorBranch()

        self.enc1 = ConvBlock(6, width)
        self.enc2 = ConvBlock(width, width * 2)
        self.enc3 = ConvBlock(width * 2, width * 4)
        self.bottleneck = ConvBlock(width * 4, width * 4)

        self.dec3 = ConvBlock(width * 8, width * 2)
        self.dec2 = ConvBlock(width * 4, width)
        self.dec1 = ConvBlock(width * 2, width)

        self.residual = nn.Conv2d(width, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    @staticmethod
    def _up(x: torch.Tensor) -> torch.Tensor:
        # Interpolation instead of a transposed convolution, which tends to
        # leave checkerboard patterns.
        return F.interpolate(
            x, scale_factor=2, mode="bilinear", align_corners=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        balanced = self.color(x)

        skip1 = self.enc1(torch.cat([x, balanced], dim=1))
        skip2 = self.enc2(F.avg_pool2d(skip1, 2))
        skip3 = self.enc3(F.avg_pool2d(skip2, 2))
        deep = self.bottleneck(F.avg_pool2d(skip3, 2))

        up3 = self.dec3(torch.cat([self._up(deep), skip3], dim=1))
        up2 = self.dec2(torch.cat([self._up(up3), skip2], dim=1))
        up1 = self.dec1(torch.cat([self._up(up2), skip1], dim=1))

        restored = balanced + self.residual(up1)

        # Clamping during training would zero the gradient of every
        # out-of-range pixel, so it is applied only at inference.
        return restored if self.training else restored.clamp(0.0, 1.0)
