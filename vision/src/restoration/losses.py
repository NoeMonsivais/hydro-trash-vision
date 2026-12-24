"""Training losses for the restoration models."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Mean SSIM of a batch in [0, 1], with a Gaussian window (Wang, 2004)."""
    channels = prediction.shape[1]

    # float32 even under autocast: the variances are differences between
    # nearly equal numbers and lose too much precision in float16.
    with torch.autocast(prediction.device.type, enabled=False):
        x, y = prediction.float(), target.float()

        coords = torch.arange(window_size, device=x.device, dtype=x.dtype)
        kernel = torch.exp(-((coords - window_size // 2) ** 2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        horizontal = kernel.reshape(1, 1, 1, -1).repeat(channels, 1, 1, 1)
        vertical = kernel.reshape(1, 1, -1, 1).repeat(channels, 1, 1, 1)

        def blur(image: torch.Tensor) -> torch.Tensor:
            image = F.conv2d(image, horizontal, groups=channels)
            return F.conv2d(image, vertical, groups=channels)

        mean_x, mean_y = blur(x), blur(y)
        var_x = blur(x * x) - mean_x**2
        var_y = blur(y * y) - mean_y**2
        covariance = blur(x * y) - mean_x * mean_y

        c1, c2 = 0.01**2, 0.03**2
        score = ((2 * mean_x * mean_y + c1) * (2 * covariance + c2)) / (
            (mean_x**2 + mean_y**2 + c1) * (var_x + var_y + c2)
        )
        return score.mean()


class RestorationLoss(nn.Module):
    """L1 plus an optional structural term: L1 + weight * (1 - SSIM)."""

    def __init__(self, ssim_weight: float = 0.2):
        super().__init__()
        self.ssim_weight = ssim_weight

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        loss = F.l1_loss(prediction, target)
        if self.ssim_weight > 0:
            loss = loss + self.ssim_weight * (1 - ssim(prediction, target))
        return loss
