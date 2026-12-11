"""Multi-scale Residual U-Net denoiser (Member 2 starter architecture)."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import (
    BaseDenoiser,
    crop_to_size,
    initialize_kaiming_weights,
    pad_to_multiple,
)


class _UNetResBlock(nn.Module):
    """Residual convolutional stage projecting `in_ch -> out_ch` with a 1x1 projection shortcut if needed."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True)
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True)
        self.shortcut: nn.Module = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.conv1(x))
        out = self.conv2(out)
        return self.act(out + residual)


class ResUNet(BaseDenoiser):
    """Multi-scale Residual U-Net with encoder-decoder skip connections and global noise subtraction.

    Starter implementation for Member 2 (Experiment 2 & Experiment 4).
    Automatically pads arbitrary image resolutions (e.g. CBSD68 `481x321`, Full HD `1920x1080`)
    to multiples of $2^{\\text{num\\_downs}}$ and crops back seamlessly.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        channel_multipliers: tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        if in_channels != out_channels:
            raise ValueError(
                f"ResUNet global residual requires in_channels == out_channels, "
                f"got {in_channels} vs {out_channels}."
            )
        if len(channel_multipliers) < 2:
            raise ValueError("ResUNet requires at least 2 scale levels in channel_multipliers.")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.channel_multipliers = tuple(int(m) for m in channel_multipliers)
        self.spatial_multiple = 2 ** (len(self.channel_multipliers) - 1)

        channels_per_level = [self.base_channels * m for m in self.channel_multipliers]

        self.stem = nn.Conv2d(self.in_channels, channels_per_level[0], kernel_size=3, padding=1)

        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for level_idx in range(len(channels_per_level) - 1):
            curr_ch = channels_per_level[level_idx]
            next_ch = channels_per_level[level_idx + 1]
            self.encoders.append(_UNetResBlock(curr_ch, curr_ch))
            self.downsamples.append(
                nn.Conv2d(curr_ch, next_ch, kernel_size=2, stride=2, bias=True)
            )

        bottleneck_ch = channels_per_level[-1]
        self.bottleneck = nn.Sequential(
            _UNetResBlock(bottleneck_ch, bottleneck_ch),
            _UNetResBlock(bottleneck_ch, bottleneck_ch),
        )

        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for level_idx in reversed(range(len(channels_per_level) - 1)):
            skip_ch = channels_per_level[level_idx]
            deep_ch = channels_per_level[level_idx + 1]
            self.upsamples.append(nn.Conv2d(deep_ch, skip_ch, kernel_size=1, bias=True))
            self.decoders.append(_UNetResBlock(skip_ch * 2, skip_ch))

        self.head_out = nn.Conv2d(channels_per_level[0], self.out_channels, kernel_size=3, padding=1)

        initialize_kaiming_weights(self)

    def forward(
        self,
        noisy_image: torch.Tensor,
        sigma: Optional[float] = None,
    ) -> torch.Tensor:
        """Predict multi-scale noise residual $R(y)$ and return $\\hat{x} = y - R(y)$."""
        del sigma
        padded_input, original_hw = pad_to_multiple(noisy_image, self.spatial_multiple)

        feat = self.stem(padded_input)
        skips: list[torch.Tensor] = []
        for encoder, down in zip(self.encoders, self.downsamples):
            feat = encoder(feat)
            skips.append(feat)
            feat = down(feat)

        feat = self.bottleneck(feat)

        for up_proj, decoder, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            feat = F.interpolate(feat, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            feat = up_proj(feat)
            feat = decoder(torch.cat([feat, skip], dim=1))

        predicted_noise = crop_to_size(self.head_out(feat), original_hw)
        return noisy_image - predicted_noise

    def get_model_kwargs(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "base_channels": self.base_channels,
            "channel_multipliers": list(self.channel_multipliers),
        }
