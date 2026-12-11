"""Classical non-neural BM3D denoiser wrapped in the unified `BaseDenoiser` interface."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch

from src.models.base import BaseDenoiser


class BM3DWrapper(BaseDenoiser):
    """Inference wrapper around Block-Matching and 3D Filtering (Dabov et al., TIP 2007).

    Notes:
      - `is_trainable = False`: BM3D has zero learnable parameters and runs on CPU via `bm3d`.
      - When `sigma` (on `[0, 255]` scale) is provided, `sigma_psd = sigma / 255.0` is used.
      - When `sigma` is `None` or `<= 0` (e.g., paired real smartphone noise on SIDD), noise std
        is automatically estimated per image using wavelet MAD (`skimage.restoration.estimate_sigma`).
    """

    is_trainable: bool = False

    def __init__(
        self,
        default_sigma: float = 25.0,
        in_channels: int = 3,
        out_channels: int = 3,
    ) -> None:
        super().__init__()
        self.default_sigma = float(default_sigma)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)

    @staticmethod
    def _estimate_sigma_normalized(image_hwc: np.ndarray) -> float:
        """Estimate normalized noise standard deviation on `[0, 1]` scale when `sigma` is unknown."""
        try:
            from skimage.restoration import estimate_sigma

            estimated = estimate_sigma(image_hwc, channel_axis=-1, average_sigmas=True)
            return max(float(estimated), 1.0 / 255.0)
        except Exception:
            # Conservative fallback if scikit-image wavelet estimator is unavailable.
            return 15.0 / 255.0

    def forward(
        self,
        noisy_image: torch.Tensor,
        sigma: Optional[float] = None,
    ) -> torch.Tensor:
        """Apply BM3D collaborative filtering to each image in a `(B, C, H, W)` batch."""
        try:
            import bm3d as bm3d_lib
        except ImportError as exc:
            raise ImportError(
                "The 'bm3d' package is required to run the BM3D baseline. "
                "Install it via `pip install bm3d`."
            ) from exc

        orig_device = noisy_image.device
        orig_dtype = noisy_image.dtype

        batch_np = noisy_image.detach().float().cpu().numpy()
        batch_size, channels, _, _ = batch_np.shape
        denoised_list: list[np.ndarray] = []

        effective_sigma = self.default_sigma if sigma is None else float(sigma)

        for b_idx in range(batch_size):
            img_hwc = np.ascontiguousarray(batch_np[b_idx].transpose(1, 2, 0))
            if effective_sigma > 0.0:
                sigma_psd = effective_sigma / 255.0
            else:
                sigma_psd = self._estimate_sigma_normalized(img_hwc)

            if channels == 3:
                restored_hwc = bm3d_lib.bm3d_rgb(img_hwc, sigma_psd=sigma_psd)
            elif channels == 1:
                restored_2d = bm3d_lib.bm3d(img_hwc[:, :, 0], sigma_psd=sigma_psd)
                restored_hwc = restored_2d[:, :, np.newaxis]
            else:
                # Process independent channels if C not in {1, 3}
                ch_outputs = [
                    bm3d_lib.bm3d(img_hwc[:, :, ch], sigma_psd=sigma_psd)
                    for ch in range(channels)
                ]
                restored_hwc = np.stack(ch_outputs, axis=-1)

            restored_chw = np.ascontiguousarray(
                np.asarray(restored_hwc, dtype=np.float32).transpose(2, 0, 1)
            )
            denoised_list.append(restored_chw)

        stacked = np.stack(denoised_list, axis=0)
        return torch.from_numpy(stacked).to(device=orig_device, dtype=orig_dtype)

    def get_model_kwargs(self) -> dict[str, Any]:
        return {
            "default_sigma": self.default_sigma,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
        }
