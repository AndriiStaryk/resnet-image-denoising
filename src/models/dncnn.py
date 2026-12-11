"""DnCNN denoiser with global residual noise prediction (Zhang et al., TIP 2017)."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from src.models.base import BaseDenoiser, initialize_kaiming_weights


class DnCNN(BaseDenoiser):
    """Denoising CNN with **global residual learning only**: $\\hat{x} = y - R(y)$.

    Shares the exact same convolutional trunk and parameter count as `PlainCNN(depth=D)`,
    isolating the effect of global target reformulation ($R(y) \\approx v$ near zero)
    from local block-level skip connections (`ResNetDenoiser`).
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
        if depth < 3:
            raise ValueError(f"DnCNN depth must be >= 3, got {depth}.")
        if in_channels != out_channels:
            raise ValueError(
                f"DnCNN global residual subtraction requires in_channels == out_channels, "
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

        body_blocks: list[nn.Module] = []
        for _ in range(self.depth - 2):
            layers: list[nn.Module] = [
                nn.Conv2d(
                    self.hidden_channels,
                    self.hidden_channels,
                    kernel_size=3,
                    padding=1,
                    bias=not self.use_batchnorm,
                )
            ]
            if self.use_batchnorm:
                layers.append(nn.BatchNorm2d(self.hidden_channels))
            layers.append(nn.ReLU(inplace=True))
            body_blocks.append(nn.Sequential(*layers))
        self.body = nn.Sequential(*body_blocks)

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
        """Predict noise residual $R(y)$ and return restored image $\\hat{x} = y - R(y)$."""
        del sigma
        features = self.head(noisy_image)
        features = self.body(features)
        predicted_noise = self.tail(features)
        return noisy_image - predicted_noise

    def get_model_kwargs(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "hidden_channels": self.hidden_channels,
            "depth": self.depth,
            "use_batchnorm": self.use_batchnorm,
        }
