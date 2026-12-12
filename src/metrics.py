"""Image quality metrics (PSNR, SSIM, LPIPS) and engineering profiling (Params, GFLOPs, GPU Latency)."""

from __future__ import annotations

import copy
import math
import time
import warnings
from contextlib import nullcontext
from typing import Any, Literal, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses import differentiable_ssim
from src.models.base import BaseDenoiser

_LPIPS_CACHE: dict[tuple[str, bool, str], nn.Module] = {}
_WARNED_MISSING_LPIPS = False
_WARNED_MISSING_THOP = False


def _ensure_4d_bchw(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 3:
        return tensor.unsqueeze(0)
    if tensor.ndim == 4:
        return tensor
    raise ValueError(f"Expected 3D (C, H, W) or 4D (B, C, H, W) tensor, got shape {tuple(tensor.shape)}.")


def compute_psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> float:
    """Compute mean per-image Peak Signal-to-Noise Ratio (dB) over `[0, data_range]` images."""
    pred_4d = _ensure_4d_bchw(prediction).detach().float()
    targ_4d = _ensure_4d_bchw(target).detach().float()
    if pred_4d.shape != targ_4d.shape:
        raise ValueError(
            f"PSNR shape mismatch: prediction {tuple(pred_4d.shape)} vs target {tuple(targ_4d.shape)}."
        )

    batch_size = pred_4d.shape[0]
    max_val_sq = data_range * data_range
    psnr_sum = 0.0

    for idx in range(batch_size):
        mse = float(torch.mean((pred_4d[idx] - targ_4d[idx]).pow(2)).item())
        if mse <= 1e-12:
            psnr_sum += 100.0
        else:
            psnr_sum += 10.0 * math.log10(max_val_sq / mse)

    return psnr_sum / batch_size


def compute_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> float:
    """Compute mean per-image SSIM using `scikit-image` with the standard Wang et al. (2004) protocol.

    Gaussian weighting (sigma=1.5, 11x11 window) and population covariance, i.e. the settings
    used by the reference MATLAB implementation and most denoising papers, so numbers are
    comparable with published tables. Very small images (< 11 px) fall back to a uniform window.
    """
    pred_4d = _ensure_4d_bchw(prediction).detach().float()
    targ_4d = _ensure_4d_bchw(target).detach().float()
    if pred_4d.shape != targ_4d.shape:
        raise ValueError(
            f"SSIM shape mismatch: prediction {tuple(pred_4d.shape)} vs target {tuple(targ_4d.shape)}."
        )

    try:
        from skimage.metrics import structural_similarity as skimage_ssim

        pred_np = pred_4d.cpu().numpy()
        targ_np = targ_4d.cpu().numpy()
        ssim_values: list[float] = []

        for idx in range(pred_np.shape[0]):
            pred_hwc = np.transpose(pred_np[idx], (1, 2, 0))
            targ_hwc = np.transpose(targ_np[idx], (1, 2, 0))
            min_side = min(pred_hwc.shape[0], pred_hwc.shape[1])
            if min_side >= 11:
                score = skimage_ssim(
                    targ_hwc,
                    pred_hwc,
                    data_range=data_range,
                    channel_axis=-1,
                    gaussian_weights=True,
                    sigma=1.5,
                    use_sample_covariance=False,
                )
            else:
                win_size = min_side if min_side % 2 == 1 else max(1, min_side - 1)
                score = skimage_ssim(
                    targ_hwc,
                    pred_hwc,
                    data_range=data_range,
                    channel_axis=-1,
                    win_size=win_size,
                )
            ssim_values.append(float(score))
        return float(sum(ssim_values) / len(ssim_values))
    except ImportError:
        with torch.no_grad():
            return float(differentiable_ssim(pred_4d, targ_4d, data_range=data_range).item())


def _get_cached_lpips_model(
    net: Literal["alex", "vgg"],
    pretrained: bool,
    device: torch.device,
) -> Optional[nn.Module]:
    """Lazily instantiate and cache the LPIPS perceptual network on `device`."""
    global _WARNED_MISSING_LPIPS
    cache_key = (net, pretrained, str(device))
    if cache_key in _LPIPS_CACHE:
        return _LPIPS_CACHE[cache_key]

    try:
        import lpips
    except ImportError:
        if not _WARNED_MISSING_LPIPS:
            warnings.warn(
                "Package 'lpips' is not installed; LPIPS metric will be reported as None.",
                RuntimeWarning,
                stacklevel=2,
            )
            _WARNED_MISSING_LPIPS = True
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lpips_model = lpips.LPIPS(net=net, pretrained=pretrained, verbose=False)
    lpips_model.to(device)
    lpips_model.eval()
    for param in lpips_model.parameters():
        param.requires_grad_(False)
    _LPIPS_CACHE[cache_key] = lpips_model
    return lpips_model


def compute_lpips(
    prediction: torch.Tensor,
    target: torch.Tensor,
    net: Literal["alex", "vgg"] = "alex",
    pretrained: bool = True,
) -> Optional[float]:
    """Compute Learned Perceptual Image Patch Similarity (lower is better) on `[0, 1]` RGB images."""
    pred_4d = _ensure_4d_bchw(prediction).detach().float()
    targ_4d = _ensure_4d_bchw(target).detach().float()
    if pred_4d.shape != targ_4d.shape:
        raise ValueError(
            f"LPIPS shape mismatch: prediction {tuple(pred_4d.shape)} vs target {tuple(targ_4d.shape)}."
        )

    if pred_4d.shape[1] == 1:
        pred_4d = pred_4d.repeat(1, 3, 1, 1)
        targ_4d = targ_4d.repeat(1, 3, 1, 1)

    lpips_model = _get_cached_lpips_model(net=net, pretrained=pretrained, device=pred_4d.device)
    if lpips_model is None:
        return None

    # Ensure spatial dimensions are at least 64x64 for AlexNet/VGG stride/pooling stages.
    _, _, height, width = pred_4d.shape
    if height < 64 or width < 64:
        target_hw = (max(64, height), max(64, width))
        pred_4d = F.interpolate(pred_4d, size=target_hw, mode="bilinear", align_corners=False)
        targ_4d = F.interpolate(targ_4d, size=target_hw, mode="bilinear", align_corners=False)

    # Rescale from [0, 1] to [-1, 1] per LPIPS specification.
    pred_scaled = torch.clamp(pred_4d, 0.0, 1.0) * 2.0 - 1.0
    targ_scaled = torch.clamp(targ_4d, 0.0, 1.0) * 2.0 - 1.0

    with torch.no_grad():
        distance = lpips_model(pred_scaled, targ_scaled)
    return float(distance.mean().item())


def count_parameters(model: nn.Module) -> dict[str, int | float]:
    """Count total parameters, trainable parameters, and millions of parameters."""
    if not getattr(model, "is_trainable", True):
        return {
            "total_params": 0,
            "trainable_params": 0,
            "params_millions": 0.0,
        }

    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "params_millions": float(total_params / 1e6),
    }


def compute_gflops(
    model: BaseDenoiser,
    input_resolution: tuple[int, int, int] = (3, 256, 256),
    device: torch.device | str = "cpu",
) -> Optional[float]:
    """Estimate model GFLOPs as `2 x GMACs` (one multiply-accumulate = 2 FLOPs)."""
    gmacs = compute_gmacs(model, input_resolution=input_resolution, device=device)
    return None if gmacs is None else 2.0 * gmacs


def compute_gmacs(
    model: BaseDenoiser,
    input_resolution: tuple[int, int, int] = (3, 256, 256),
    device: torch.device | str = "cpu",
) -> Optional[float]:
    """Estimate model GMACs via `thop.profile` without mutating `model` buffers."""
    global _WARNED_MISSING_THOP
    if not getattr(model, "is_trainable", True):
        return 0.0

    try:
        from thop import profile
    except ImportError:
        if not _WARNED_MISSING_THOP:
            warnings.warn(
                "Package 'thop' is not installed; GFLOPs will be reported as None.",
                RuntimeWarning,
                stacklevel=2,
            )
            _WARNED_MISSING_THOP = True
        return None

    target_device = torch.device(device)
    # Deep-copy prevents `thop.profile` from polluting `model.state_dict()` with `total_ops` keys.
    model_copy = copy.deepcopy(model).to(target_device).eval()
    channels, height, width = input_resolution
    dummy_input = torch.zeros((1, channels, height, width), device=target_device, dtype=torch.float32)

    with torch.no_grad():
        macs, _ = profile(model_copy, inputs=(dummy_input,), verbose=False)
    del model_copy
    return float(macs) / 1e9


def measure_inference_latency_ms(
    model: BaseDenoiser,
    input_resolution: tuple[int, int, int] = (3, 1080, 1920),
    device: torch.device | str = "cpu",
    warmup_runs: int = 5,
    timed_runs: int = 20,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    sigma: float = 25.0,
) -> dict[str, float]:
    """Benchmark single-image inference latency (ms) with CUDA warmup and `torch.cuda.synchronize()`.

    Default resolution `(3, 1080, 1920)` measures Full HD (1920x1080) denoising latency
    for Experiment 5 (Quality vs. Speed engineering trade-off).
    """
    target_device = torch.device(device)
    model.eval()

    channels, height, width = input_resolution
    dummy_input = torch.rand(
        (1, channels, height, width),
        device=target_device,
        dtype=torch.float32,
    )

    # Non-neural CPU baselines (e.g. BM3D) are very slow on 1080p; run 1 timed pass unless small.
    is_trainable = getattr(model, "is_trainable", True)
    if not is_trainable and (height * width >= 512 * 512):
        eff_warmup = 0
        eff_timed = 1
    else:
        eff_warmup = max(0, warmup_runs)
        eff_timed = max(1, timed_runs)

    amp_enabled = use_amp and target_device.type == "cuda" and is_trainable
    autocast_ctx: Any = (
        torch.amp.autocast("cuda", dtype=amp_dtype) if amp_enabled else nullcontext()
    )

    timings_ms: list[float] = []
    with torch.inference_mode(), autocast_ctx:
        for _ in range(eff_warmup):
            _ = model.denoise(dummy_input, sigma=sigma)

        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
            for _ in range(eff_timed):
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                _ = model.denoise(dummy_input, sigma=sigma)
                end_event.record()
                torch.cuda.synchronize(target_device)
                timings_ms.append(float(start_event.elapsed_time(end_event)))
        else:
            for _ in range(eff_timed):
                start_time = time.perf_counter()
                _ = model.denoise(dummy_input, sigma=sigma)
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                timings_ms.append(float(elapsed_ms))

    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "min_ms": float(np.min(arr)),
        "num_timed_runs": float(eff_timed),
    }
