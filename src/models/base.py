"""Base denoiser interface and spatial padding/initialization helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def pad_to_multiple(
    tensor_bchw: torch.Tensor,
    multiple: int,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Pad spatial dimensions `(H, W)` of a `(B, C, H, W)` tensor to be divisible by `multiple`.

    Essential for multi-scale encoder-decoder architectures (e.g. `ResUNet`, `NAFNetLite`)
    when evaluating on odd-sized images such as CBSD68 (`481x321`) or 1080p (`1920x1080`).
    """
    _, _, height, width = tensor_bchw.shape
    pad_h = (multiple - (height % multiple)) % multiple
    pad_w = (multiple - (width % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor_bchw, (height, width)

    pad_mode = "reflect" if (height > pad_h and width > pad_w) else "replicate"
    padded = F.pad(tensor_bchw, (0, pad_w, 0, pad_h), mode=pad_mode)
    return padded, (height, width)


def crop_to_size(
    tensor_bchw: torch.Tensor,
    original_hw: tuple[int, int],
) -> torch.Tensor:
    """Crop a padded `(B, C, H_pad, W_pad)` tensor back to `original_hw = (H, W)`."""
    orig_h, orig_w = original_hw
    return tensor_bchw[:, :, :orig_h, :orig_w]


def initialize_kaiming_weights(module: nn.Module) -> None:
    """Apply He et al. (2015) Kaiming normal initialization to Conv2d and standard init to BatchNorm."""
    for submodule in module.modules():
        if isinstance(submodule, nn.Conv2d):
            nn.init.kaiming_normal_(submodule.weight, mode="fan_out", nonlinearity="relu")
            if submodule.bias is not None:
                nn.init.zeros_(submodule.bias)
        elif isinstance(submodule, nn.BatchNorm2d):
            if submodule.weight is not None:
                nn.init.ones_(submodule.weight)
            if submodule.bias is not None:
                nn.init.zeros_(submodule.bias)


class BaseDenoiser(nn.Module, ABC):
    """Strict base contract for all neural and classical image denoisers.

    Tensor shape convention:
      - `noisy_image`: `(B, C, H, W)` float32/bfloat16 tensor in `[0.0, 1.0]` scale.
      - Return value:  `(B, C, H, W)` restored clean estimate $\\hat{x}$.

    During training, `forward` returns unclamped predictions so gradients do not saturate
    at `[0.0, 1.0]` boundaries. During inference/evaluation, call `denoise(..., clamp_output=True)`.
    """

    is_trainable: bool = True

    @abstractmethod
    def forward(
        self,
        noisy_image: torch.Tensor,
        sigma: Optional[float] = None,
    ) -> torch.Tensor:
        """Predict clean image $\\hat{x}$ from noisy input $y$.

        Args:
            noisy_image: Input batch of shape `(B, C, H, W)`.
            sigma: Optional noise std on `[0, 255]` scale (used by non-blind classical baselines).

        Returns:
            Unclamped restored image tensor of shape `(B, C, H, W)`.
        """

    def denoise(
        self,
        noisy_image: torch.Tensor,
        sigma: Optional[float] = None,
        clamp_output: bool = True,
    ) -> torch.Tensor:
        """Inference helper that predicts $\\hat{x}$ and clamps pixel intensities to `[0.0, 1.0]`."""
        restored = self.forward(noisy_image, sigma=sigma)
        if clamp_output:
            restored = torch.clamp(restored, 0.0, 1.0)
        return restored

    def predict_noise_map(
        self,
        noisy_image: torch.Tensor,
        sigma: Optional[float] = None,
    ) -> torch.Tensor:
        """Compute predicted residual noise map $R(y) = y - \\hat{x}$ for visual diagnostics."""
        restored = self.forward(noisy_image, sigma=sigma)
        return noisy_image - restored

    @abstractmethod
    def get_model_kwargs(self) -> dict[str, Any]:
        """Return constructor keyword arguments needed to reconstruct this model from a checkpoint."""
