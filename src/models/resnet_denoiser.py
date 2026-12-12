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
    """Deep Residual Denoiser with **local identity shortcuts** and optional **global noise subtraction**.

    Designed for a controlled 2x2 comparison at identical depth and parameter count:

    |                        | no local skips | local skips                                  |
    |------------------------|----------------|----------------------------------------------|
    | direct prediction      | `PlainCNN`     | `ResNetDenoiser(global_residual=False)`      |
    | global residual y-R(y) | `DnCNN`        | `ResNetDenoiser(global_residual=True)`       |

    `PlainCNN` vs `ResNetDenoiser(global_residual=False)` is the exact setting of He et al. (2015):
    the same target, the same layers, the only difference being identity shortcuts.

    Layout for `depth = D` (exactly `D` `Conv2d` layers, parameter parity with `PlainCNN(D)`):
      - `head`: 1 `Conv2d` (`in_channels -> hidden_channels`) + ReLU
      - `pre_block_conv`: 1 plain Conv-BN-ReLU layer only when `D - 2` is odd (e.g. `D = 17`)
      - `res_blocks`: `(D - 2) // 2` two-conv `ResidualBlock`s (`out = ReLU(x + F(x))`)
      - `tail`: 1 `Conv2d` (`hidden_channels -> out_channels`)
      - Output: $\\hat{x} = y - R(y)$ if `global_residual` else $\\hat{x} = F(y)$.

    Even depths (10, 18, 34, 50, ...) are recommended for Exp 1 so that every depth has exactly the
    same structure (only residual blocks). Odd depths add one plain layer, never an extra shortcut.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        hidden_channels: int = 64,
        depth: int = 18,
        use_batchnorm: bool = True,
        global_residual: bool = True,
    ) -> None:
        super().__init__()
        if depth < 4:
            raise ValueError(f"ResNetDenoiser depth must be >= 4, got {depth}.")
        if global_residual and in_channels != out_channels:
            raise ValueError(
                f"ResNetDenoiser global residual subtraction requires in_channels == out_channels, "
                f"got {in_channels} vs {out_channels}."
            )

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.hidden_channels = int(hidden_channels)
        self.depth = int(depth)
        self.use_batchnorm = bool(use_batchnorm)
        self.global_residual = bool(global_residual)

        self.head = nn.Sequential(
            nn.Conv2d(self.in_channels, self.hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

        num_inner_convs = self.depth - 2
        num_res_blocks = num_inner_convs // 2
        has_extra_plain_conv = (num_inner_convs % 2) == 1

        self.pre_block_conv: Optional[nn.Module]
        if has_extra_plain_conv:
            extra_layers: list[nn.Module] = [
                nn.Conv2d(
                    self.hidden_channels,
                    self.hidden_channels,
                    kernel_size=3,
                    padding=1,
                    bias=not self.use_batchnorm,
                )
            ]
            if self.use_batchnorm:
                extra_layers.append(nn.BatchNorm2d(self.hidden_channels))
            extra_layers.append(nn.ReLU(inplace=True))
            self.pre_block_conv = nn.Sequential(*extra_layers)
        else:
            self.pre_block_conv = None

        self.res_blocks = nn.Sequential(
            *[
                ResidualBlock(self.hidden_channels, use_batchnorm=self.use_batchnorm)
                for _ in range(num_res_blocks)
            ]
        )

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
        """Run head -> (plain layer) -> residual blocks -> tail; subtract from input if `global_residual`."""
        del sigma
        features = self.head(noisy_image)
        if self.pre_block_conv is not None:
            features = self.pre_block_conv(features)
        features = self.res_blocks(features)
        output = self.tail(features)
        if self.global_residual:
            return noisy_image - output
        return output

    def get_model_kwargs(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "hidden_channels": self.hidden_channels,
            "depth": self.depth,
            "use_batchnorm": self.use_batchnorm,
            "global_residual": self.global_residual,
        }
