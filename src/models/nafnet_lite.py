"""NAFNet-Lite: Nonlinear Activation Free Network for Image Denoising (Member 2 starter).

Reference:
  Chen et al., "Simple Baselines for Image Restoration", ECCV 2022.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import torch
import torch.nn as nn

from src.models.base import BaseDenoiser, crop_to_size, pad_to_multiple


class LayerNorm2d(nn.Module):
    """Channel-wise Layer Normalization over `(B, C, H, W)` feature maps (computed in float32)."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        mean = x_f32.mean(dim=1, keepdim=True)
        var = (x_f32 - mean).pow(2).mean(dim=1, keepdim=True)
        normalized = (x_f32 - mean) / torch.sqrt(var + self.eps)
        out = normalized * self.weight.float() + self.bias.float()
        return out.to(orig_dtype)


class SimpleGate(nn.Module):
    """Nonlinear-activation-free gating: splits channels into two halves and multiplies elementwise."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Core NAFNet block using `LayerNorm2d`, Depthwise Conv, `SimpleGate`, and Simplified Channel Attention."""

    def __init__(
        self,
        channels: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
    ) -> None:
        super().__init__()
        dw_channels = channels * dw_expand
        ffn_channels = channels * ffn_expand

        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_channels, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(
            dw_channels,
            dw_channels,
            kernel_size=3,
            padding=1,
            groups=dw_channels,
            bias=True,
        )
        self.sg = SimpleGate()

        # Simplified Channel Attention (SCA)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channels // 2, dw_channels // 2, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(dw_channels // 2, channels, kernel_size=1, bias=True)

        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, ffn_channels, kernel_size=1, bias=True)
        self.ffn2 = nn.Conv2d(ffn_channels // 2, channels, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros((1, channels, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, channels, 1, 1)), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.sg(y)
        y = y * self.sca(y)
        y = self.conv3(y)

        x = x + y * self.beta

        z = self.norm2(x)
        z = self.ffn1(z)
        z = self.sg(z)
        z = self.ffn2(z)

        return x + z * self.gamma


class NAFNetLite(BaseDenoiser):
    """Compact NAFNet architecture tailored for single-GPU L4 training and low-latency denoising.

    Starter implementation for Member 2 (Experiment 2, Experiment 4, and Experiment 5).
    Member 2 can scale `base_channels`, `encoder_blocks`, `middle_blocks`, and `decoder_blocks`
    to explore the Pareto frontier between PSNR and 1080p inference latency.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        encoder_blocks: Sequence[int] = (1, 2, 4),
        middle_blocks: int = 4,
        decoder_blocks: Sequence[int] = (2, 1, 1),
    ) -> None:
        super().__init__()
        if in_channels != out_channels:
            raise ValueError(
                f"NAFNetLite global residual requires in_channels == out_channels, "
                f"got {in_channels} vs {out_channels}."
            )
        if len(encoder_blocks) != len(decoder_blocks):
            raise ValueError(
                f"encoder_blocks ({len(encoder_blocks)}) and decoder_blocks ({len(decoder_blocks)}) "
                "must have equal length."
            )

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.encoder_blocks = tuple(int(n) for n in encoder_blocks)
        self.middle_blocks = int(middle_blocks)
        self.decoder_blocks = tuple(int(n) for n in decoder_blocks)
        self.spatial_multiple = 2 ** len(self.encoder_blocks)

        self.intro = nn.Conv2d(self.in_channels, self.base_channels, kernel_size=3, padding=1)
        self.ending = nn.Conv2d(self.base_channels, self.out_channels, kernel_size=3, padding=1)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()

        chan = self.base_channels
        for num_blocks in self.encoder_blocks:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num_blocks)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, kernel_size=2, stride=2))
            chan *= 2

        self.middle = nn.Sequential(*[NAFBlock(chan) for _ in range(self.middle_blocks)])

        for num_blocks in self.decoder_blocks:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num_blocks)]))

    def forward(
        self,
        noisy_image: torch.Tensor,
        sigma: Optional[float] = None,
    ) -> torch.Tensor:
        """Predict residual noise $R(y)$ and return restored image $\\hat{x} = y - R(y)$."""
        del sigma
        padded_input, original_hw = pad_to_multiple(noisy_image, self.spatial_multiple)

        x = self.intro(padded_input)
        encoder_skips: list[torch.Tensor] = []

        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encoder_skips.append(x)
            x = down(x)

        x = self.middle(x)

        for up, decoder, skip in zip(self.ups, self.decoders, reversed(encoder_skips)):
            x = up(x)
            x = x + skip
            x = decoder(x)

        predicted_noise = crop_to_size(self.ending(x), original_hw)
        return noisy_image - predicted_noise

    def get_model_kwargs(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "base_channels": self.base_channels,
            "encoder_blocks": list(self.encoder_blocks),
            "middle_blocks": self.middle_blocks,
            "decoder_blocks": list(self.decoder_blocks),
        }
