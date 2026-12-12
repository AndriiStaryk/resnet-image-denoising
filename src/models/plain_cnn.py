"""Plain feed-forward CNN denoiser without local or global skip connections."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from src.models.base import BaseDenoiser, initialize_kaiming_weights


class PlainCNN(BaseDenoiser):
    """Plain feed-forward convolutional network predicting the clean image directly: $\\hat{x} = F(y)$.

    Used in Experiment 1 & 2 as the non-residual control architecture to demonstrate the
    degradation problem (He et al., 2015) as depth scales (Exp 1 sweep: 10, 18, 34, 50 layers).
    Total number of `Conv2d` layers is strictly equal to `depth`.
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
            raise ValueError(f"PlainCNN depth must be >= 3, got {depth}.")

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
        """Directly regress clean image $\\hat{x} = F(y)$ without residual shortcuts.

        Args:
            noisy_image: `(B, C_in, H, W)` noisy input tensor.
            sigma: Unused by blind/fixed neural CNN; accepted for `BaseDenoiser` compatibility.

        Returns:
            `(B, C_out, H, W)` predicted clean image tensor.
        """
        del sigma
        features = self.head(noisy_image)
        features = self.body(features)
        clean_estimate = self.tail(features)
        return clean_estimate

    def get_model_kwargs(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "hidden_channels": self.hidden_channels,
            "depth": self.depth,
            "use_batchnorm": self.use_batchnorm,
        }
