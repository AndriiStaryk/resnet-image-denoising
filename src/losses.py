"""Pixel-wise and structural loss functions for Experiment 1–4 (`mse`, `charbonnier`, `l1_ssim`)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def create_gaussian_window_2d(
    window_size: int = 11,
    sigma: float = 1.5,
    channels: int = 3,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a normalized separable 2D Gaussian convolution kernel of shape `(C, 1, K, K)`."""
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    gauss_1d = torch.exp(-(coords.pow(2)) / (2.0 * sigma * sigma))
    gauss_1d = gauss_1d / gauss_1d.sum()
    gauss_2d = torch.outer(gauss_1d, gauss_1d)
    kernel = gauss_2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, window_size, window_size)
    return kernel.contiguous()


def differentiable_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    window_sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Compute differentiable Structural Similarity Index (SSIM) in float32 over `(B, C, H, W)` tensors.

    Casting to `float32` prevents catastrophic cancellation in $\\mathbb{E}[X^2] - \\mathbb{E}[X]^2$
    when called inside a `torch.amp.autocast('cuda', dtype=torch.bfloat16)` region.
    """
    pred_f32 = prediction.float()
    targ_f32 = target.float()

    _, channels, height, width = pred_f32.shape
    eff_win_size = min(window_size, height, width)
    if eff_win_size % 2 == 0:
        eff_win_size = max(1, eff_win_size - 1)

    window = create_gaussian_window_2d(
        window_size=eff_win_size,
        sigma=window_sigma,
        channels=channels,
        device=pred_f32.device,
        dtype=torch.float32,
    )
    padding = eff_win_size // 2

    mu_x = F.conv2d(pred_f32, window, padding=padding, groups=channels)
    mu_y = F.conv2d(targ_f32, window, padding=padding, groups=channels)

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    # Clamp variances >= 0 for floating-point safety in flat image patches.
    sigma_x_sq = torch.clamp(
        F.conv2d(pred_f32 * pred_f32, window, padding=padding, groups=channels) - mu_x_sq,
        min=0.0,
    )
    sigma_y_sq = torch.clamp(
        F.conv2d(targ_f32 * targ_f32, window, padding=padding, groups=channels) - mu_y_sq,
        min=0.0,
    )
    sigma_xy = F.conv2d(pred_f32 * targ_f32, window, padding=padding, groups=channels) - mu_xy

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = numerator / denominator
    return ssim_map.mean()


class MSELoss(nn.Module):
    """Standard pixel-wise Mean Squared Error (L2) loss maximizing expected PSNR."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(prediction.float(), target.float())


class CharbonnierLoss(nn.Module):
    """Smooth L1 Charbonnier loss: $\\mathcal{L}(\\hat{x}, x) = \\text{mean}(\\sqrt{(\\hat{x} - x)^2 + \\varepsilon^2})$."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        if eps <= 0.0:
            raise ValueError(f"Charbonnier eps must be positive, got {eps}.")
        self.eps = float(eps)
        self.eps_sq = self.eps * self.eps

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = prediction.float() - target.float()
        loss = torch.sqrt(diff * diff + self.eps_sq)
        return loss.mean()


class CombinedL1SSIMLoss(nn.Module):
    """Composite perceptual/structural loss: $\\|\\hat{x} - x\\|_1 + \\lambda_{\\text{ssim}} (1 - \\text{SSIM}(\\hat{x}, x))$."""

    def __init__(
        self,
        ssim_weight: float = 0.1,
        window_size: int = 11,
        data_range: float = 1.0,
    ) -> None:
        super().__init__()
        if ssim_weight < 0.0:
            raise ValueError(f"ssim_weight must be non-negative, got {ssim_weight}.")
        self.ssim_weight = float(ssim_weight)
        self.window_size = int(window_size)
        self.data_range = float(data_range)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f32 = prediction.float()
        targ_f32 = target.float()
        l1_component = F.l1_loss(pred_f32, targ_f32)
        ssim_value = differentiable_ssim(
            pred_f32,
            targ_f32,
            window_size=self.window_size,
            data_range=self.data_range,
        )
        return l1_component + self.ssim_weight * (1.0 - ssim_value)


def build_loss(
    loss_name: str,
    charbonnier_eps: float = 1e-3,
    ssim_weight: float = 0.1,
) -> nn.Module:
    """Factory to instantiate `"mse"`, `"charbonnier"`, or `"l1_ssim"` loss functions."""
    normalized = loss_name.strip().lower()
    if normalized in ("mse", "l2"):
        return MSELoss()
    if normalized == "charbonnier":
        return CharbonnierLoss(eps=charbonnier_eps)
    if normalized in ("l1_ssim", "l1+ssim", "combined_l1_ssim"):
        return CombinedL1SSIMLoss(ssim_weight=ssim_weight)
    raise ValueError(
        f"Unknown loss_name '{loss_name}'. Choose from: 'mse', 'charbonnier', 'l1_ssim'."
    )
