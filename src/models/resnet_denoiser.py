"""ResNet denoiser combining local residual skip blocks (He et al., 2015) and global residual learning."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from src.models.base import BaseDenoiser, initialize_kaiming_weights


class ResidualBlock(nn.Module):
    """Two-layer `3x3` residual block with identity shortcut: `out = ReLU(x + F(x))`."""

    def __init__(self, channels: int, use_batchnorm: bool = True) -> None:
        super().__init__()
        use_bias = not use_batchnorm

        first_stage: list[nn.Module] = [
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=use_bias)
        ]
        if use_batchnorm:
            first_stage.append(nn.BatchNorm2d(channels))
        first_stage.append(nn.ReLU(inplace=True))

        second_stage: list[nn.Module] = [
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=use_bias)
        ]
        if use_batchnorm:
            second_stage.append(nn.BatchNorm2d(channels))

        self.block = nn.Sequential(*first_stage, *second_stage)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.activation(features + self.block(features))


class ResNetDenoiser(BaseDenoiser):
    """Deep Residual Denoiser with **local identity shortcuts + global noise subtraction**.

    Designed for controlled comparison against `PlainCNN` and `DnCNN` at identical depths
    (e.g., `depth` in `{8, 17, 26}`) with exact `Conv2d` count and parameter parity:
      - `head`: 1 `Conv2d` (`in_channels -> hidden_channels`)
      - `res_blocks`: `(depth - 2) // 2` two-conv `ResidualBlock`s
      - `post_block_conv`: 1 `Conv2d` when `(depth - 2)` is odd (e.g., `depth = 17` -> 7 blocks + 1 conv),
        followed by a feature-space skip connection `head_features + body_features`
      - `tail`: 1 `Conv2d` (`hidden_channels -> out_channels`) predicting $R(y)$
      - Global restoration: $\\hat{x} = y - R(y)$.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        hidden_channels: int = 64,
        depth: int = 17,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        if depth < 4:
            raise ValueError(f"ResNetDenoiser depth must be >= 4, got {depth}.")
        if in_channels != out_channels:
            raise ValueError(
                f"ResNetDenoiser global residual subtraction requires in_channels == out_channels, "
                f"got {in_channels} vs {out_channels}."
            )

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.hidden_channels = int(hidden_channels)
        self.depth = int(depth)
        self.use_batchnorm = bool(use_batchnorm)

        self.head = nn.Sequential(
            nn.Conv2d(self.in_channels, self.hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

        num_inner_convs = self.depth - 2
        num_res_blocks = num_inner_convs // 2
        has_odd_fusion_conv = (num_inner_convs % 2) == 1

        self.res_blocks = nn.Sequential(
            *[
                ResidualBlock(self.hidden_channels, use_batchnorm=self.use_batchnorm)
                for _ in range(num_res_blocks)
            ]
        )

        self.post_block_conv: Optional[nn.Module]
        if has_odd_fusion_conv:
            fusion_layers: list[nn.Module] = [
                nn.Conv2d(
                    self.hidden_channels,
                    self.hidden_channels,
                    kernel_size=3,
                    padding=1,
                    bias=not self.use_batchnorm,
                )
            ]
            if self.use_batchnorm:
                fusion_layers.append(nn.BatchNorm2d(self.hidden_channels))
            self.post_block_conv = nn.Sequential(*fusion_layers)
        else:
            self.post_block_conv = None

        self.tail = nn.Conv2d(
            self.hidden_channels,
            self.out_channels,
            kernel_size=3,
            padding=1,
            bias=True,
        )

        initialize_kaiming_weights(self)

    def forward(
        self,
        noisy_image: torch.Tensor,
        sigma: Optional[float] = None,
    ) -> torch.Tensor:
        """Predict residual noise $R(y)$ via local + feature skip paths and return $\\hat{x} = y - R(y)$."""
        del sigma
        head_features = self.head(noisy_image)
        body_features = self.res_blocks(head_features)
        if self.post_block_conv is not None:
            body_features = head_features + self.post_block_conv(body_features)
        predicted_noise = self.tail(body_features)
        return noisy_image - predicted_noise

    def get_model_kwargs(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "hidden_channels": self.hidden_channels,
            "depth": self.depth,
            "use_batchnorm": self.use_batchnorm,
        }
