"""Unified deterministic CLI evaluation script for all neural checkpoints and BM3D baseline.

Usage examples:
  # Evaluate a trained ResNetDenoiser checkpoint on CBSD68 at sigma=25
  python -m src.eval \
      --checkpoint /content/drive/MyDrive/resnet-image-denoising/checkpoints/exp1_resnet17_sigma25/best.pt \
      --dataset-dir /content/data/CBSD68 \
      --noise-mode fixed \
      --sigma 25 \
      --output-json /content/drive/MyDrive/resnet-image-denoising/results/exp1_resnet17_cbsd68_s25.json

  # Evaluate classical BM3D baseline on Kodak24 at sigma=50
  python -m src.eval \
      --model bm3d \
      --dataset-dir /content/data/Kodak24 \
      --noise-mode fixed \
      --sigma 50 \
      --output-json /content/drive/MyDrive/resnet-image-denoising/results/bm3d_kodak24_s50.json

  # Zero-shot or fine-tuned evaluation on real smartphone noise (SIDD-Small val)
  python -m src.eval \
      --checkpoint /content/drive/MyDrive/resnet-image-denoising/checkpoints/exp2_nafnet_blind/best.pt \
      --dataset-dir /content/data/SIDD_Small/val \
      --noise-mode paired \
      --output-json /content/drive/MyDrive/resnet-image-denoising/results/exp4_nafnet_zeroshot_sidd.json
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal, Optional

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PrecisionMode
from src.data.denoising_dataset import build_eval_dataloader
from src.metrics import (
    compute_gmacs,
    compute_lpips,
    compute_psnr,
    compute_ssim,
    count_parameters,
    measure_inference_latency_ms,
)
from src.models.base import BaseDenoiser
from src.models.registry import build_model
from src.utils.checkpoints import load_model_from_checkpoint
from src.utils.seed import seed_everything


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _resolve_amp_context(
    device: torch.device,
    mixed_precision: PrecisionMode,
    is_trainable: bool,
) -> tuple[Any, bool, torch.dtype]:
    if device.type != "cuda" or mixed_precision == "none" or not is_trainable:
        return nullcontext(), False, torch.float32
    amp_dtype = torch.bfloat16 if mixed_precision == "bfloat16" else torch.float16
    return torch.amp.autocast("cuda", dtype=amp_dtype), True, amp_dtype


def evaluate_denoiser(
    model: BaseDenoiser,
    model_name: str,
    dataset_dir: Path | str,
    noise_mode: Literal["fixed", "paired"] = "fixed",
    sigma: float = 25.0,
    seed: int = 42,
    device: torch.device | str = "auto",
    mixed_precision: PrecisionMode = "none",
    checkpoint_path: Optional[Path | str] = None,
    output_json: Optional[Path | str] = None,
    compute_lpips_metric: bool = True,
    lpips_pretrained: bool = True,
    gflops_resolution: tuple[int, int, int] = (3, 256, 256),
    latency_resolution: Optional[tuple[int, int, int]] = (3, 1080, 1920),
    latency_warmup_runs: int = 5,
    latency_timed_runs: int = 20,
    num_workers: int = 2,
    max_images: Optional[int] = None,
    show_progress: bool = True,
    latency_mixed_precision: PrecisionMode = "bfloat16",
    quantize_output: bool = True,
) -> dict[str, Any]:
    """Run deterministic end-to-end denoising evaluation and engineering profiling.

    Quality metrics are computed in full fp32 by default (`mixed_precision="none"`) and on the
    8-bit-quantized output (`quantize_output=True`), as is standard in denoising papers. Latency
    is benchmarked separately with `latency_mixed_precision` (bf16 = realistic deployment speed).
    """
    seed_everything(seed, deterministic_cudnn=True)
    target_device = _resolve_device(str(device))

    model = model.to(target_device)
    model.eval()

    dataloader = build_eval_dataloader(
        dataset_dir=dataset_dir,
        noise_mode=noise_mode,
        sigma=sigma,
        seed=seed,
        num_workers=num_workers,
    )

    is_trainable = getattr(model, "is_trainable", True)
    autocast_ctx, use_amp, amp_dtype = _resolve_amp_context(
        device=target_device,
        mixed_precision=mixed_precision,
        is_trainable=is_trainable,
    )

    per_image_records: list[dict[str, Any]] = []
    psnr_list: list[float] = []
    ssim_list: list[float] = []
    lpips_list: list[float] = []

    iterator = tqdm(dataloader, desc=f"Evaluating {model_name}", disable=not show_progress)
    eval_sigma_arg: Optional[float] = sigma if noise_mode == "fixed" else None

    with torch.inference_mode():
        for step_idx, batch in enumerate(iterator):
            if max_images is not None and step_idx >= max_images:
                break

            noisy = batch["noisy"]
            clean = batch["clean"]
            filenames = batch["filename"]
            assert isinstance(noisy, torch.Tensor) and isinstance(clean, torch.Tensor)
            filename_str = filenames[0] if isinstance(filenames, list) else str(filenames)

            noisy_dev = noisy.to(target_device, non_blocking=True)
            clean_dev = clean.to(target_device, non_blocking=True)

            with autocast_ctx:
                restored = model.denoise(noisy_dev, sigma=eval_sigma_arg, clamp_output=True)

            restored_f32 = restored.float()
            if quantize_output:
                restored_f32 = torch.round(restored_f32 * 255.0) / 255.0
            img_psnr = compute_psnr(restored_f32, clean_dev)
            img_ssim = compute_ssim(restored_f32, clean_dev)
            img_lpips: Optional[float] = None
            if compute_lpips_metric:
                img_lpips = compute_lpips(
                    restored_f32,
                    clean_dev,
                    net="alex",
                    pretrained=lpips_pretrained,
                )

            psnr_list.append(img_psnr)
            ssim_list.append(img_ssim)
            if img_lpips is not None:
                lpips_list.append(img_lpips)

            per_image_records.append(
                {
                    "filename": filename_str,
                    "psnr_db": round(img_psnr, 4),
                    "ssim": round(img_ssim, 4),
                    "lpips": round(img_lpips, 4) if img_lpips is not None else None,
                }
            )

    if not per_image_records:
        raise RuntimeError(f"Evaluation produced 0 images from dataset_dir='{dataset_dir}'.")

    param_stats = count_parameters(model)
    gmacs_val = compute_gmacs(
        model,
        input_resolution=gflops_resolution,
        device=target_device,
    )

    _, latency_use_amp, latency_amp_dtype = _resolve_amp_context(
        device=target_device,
        mixed_precision=latency_mixed_precision,
        is_trainable=is_trainable,
    )
    latency_stats: Optional[dict[str, float]] = None
    if latency_resolution is not None:
        latency_stats = measure_inference_latency_ms(
            model=model,
            input_resolution=latency_resolution,
            device=target_device,
            warmup_runs=latency_warmup_runs,
            timed_runs=latency_timed_runs,
            use_amp=latency_use_amp,
            amp_dtype=latency_amp_dtype,
            sigma=sigma,
        )

    avg_psnr = float(sum(psnr_list) / len(psnr_list))
    avg_ssim = float(sum(ssim_list) / len(ssim_list))
    avg_lpips = float(sum(lpips_list) / len(lpips_list)) if lpips_list else None

    report: dict[str, Any] = {
        "model_name": model_name,
        "model_kwargs": model.get_model_kwargs(),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "dataset_dir": str(dataset_dir),
        "noise_mode": noise_mode,
        "sigma": float(sigma) if noise_mode == "fixed" else None,
        "seed": int(seed),
        "device": str(target_device),
        "mixed_precision": mixed_precision if use_amp else "none",
        "latency_mixed_precision": latency_mixed_precision if latency_use_amp else "none",
        "quantized_8bit_output": bool(quantize_output),
        "num_images": len(per_image_records),
        "summary": {
            "psnr_db": round(avg_psnr, 4),
            "ssim": round(avg_ssim, 4),
            "lpips": round(avg_lpips, 4) if avg_lpips is not None else None,
            "params_millions": round(float(param_stats["params_millions"]), 4),
            "total_params": int(param_stats["total_params"]),
            "trainable_params": int(param_stats["trainable_params"]),
            # GFLOPs = 2 x GMACs (thop counts multiply-accumulates).
            "gmacs": round(gmacs_val, 4) if gmacs_val is not None else None,
            "gflops": round(2.0 * gmacs_val, 4) if gmacs_val is not None else None,
            "gflops_input_resolution": list(gflops_resolution),
            "latency_1080p_ms": (
                round(latency_stats["mean_ms"], 3) if latency_stats is not None else None
            ),
            "latency_1080p_std_ms": (
                round(latency_stats["std_ms"], 3) if latency_stats is not None else None
            ),
            "latency_input_resolution": (
                list(latency_resolution) if latency_resolution is not None else None
            ),
        },
        "per_image": per_image_records,
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for unified model evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained denoiser checkpoint (or --model bm3d) and export a JSON report."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to a saved .pt checkpoint file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model identifier when evaluating without a checkpoint (e.g. 'bm3d').",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Directory containing evaluation images (e.g. /content/data/CBSD68 or SIDD_Small/val).",
    )
    parser.add_argument(
        "--noise-mode",
        type=str,
        choices=["fixed", "paired"],
        default="fixed",
        help="Evaluation noise protocol: 'fixed' synthetic Gaussian or 'paired' real noisy/clean.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=25.0,
        help="Noise std on [0, 255] scale when --noise-mode is 'fixed' (default: 25.0).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Destination file path for the standardized JSON evaluation report.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for synthetic evaluation noise (default: 42).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: 'auto', 'cuda', or 'cpu' (default: auto).",
    )
    parser.add_argument(
        "--mixed-precision",
        type=str,
        choices=["bfloat16", "float16", "none"],
        default="none",
        help="Autocast precision for quality metrics (default: none = fp32, use for final tables).",
    )
    parser.add_argument(
        "--latency-mixed-precision",
        type=str,
        choices=["bfloat16", "float16", "none"],
        default="bfloat16",
        help="Autocast precision for the 1080p latency benchmark (default: bfloat16).",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Do not round restored images to 8-bit before computing PSNR/SSIM/LPIPS.",
    )
    parser.add_argument(
        "--no-lpips",
        action="store_true",
        help="Skip LPIPS perceptual metric computation.",
    )
    parser.add_argument(
        "--skip-latency",
        action="store_true",
        help="Skip 1920x1080 inference latency benchmarking.",
    )
    parser.add_argument(
        "--latency-height",
        type=int,
        default=1080,
        help="Height for latency benchmark tensor (default: 1080).",
    )
    parser.add_argument(
        "--latency-width",
        type=int,
        default=1920,
        help="Width for latency benchmark tensor (default: 1920).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="Number of DataLoader worker processes (default: 2).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of evaluated images (for quick debugging).",
    )
    return parser


def main() -> None:
    """CLI entry point for `src/eval.py`."""
    args = build_arg_parser().parse_args()
    if args.checkpoint is None and args.model is None:
        raise ValueError("Provide either `--checkpoint <path.pt>` or `--model bm3d` (or another model name).")

    target_device = _resolve_device(args.device)

    if args.checkpoint is not None:
        model, ckpt_meta = load_model_from_checkpoint(args.checkpoint, device=target_device)
        model_name = str(ckpt_meta["model_name"])
    else:
        assert args.model is not None
        model_name = args.model
        extra_kwargs: dict[str, Any] = {}
        if model_name.strip().lower() == "bm3d":
            # Paired real noise: sigma <= 0 makes BM3D estimate the noise level per image.
            extra_kwargs["default_sigma"] = args.sigma if args.noise_mode == "fixed" else 0.0
        model = build_model(model_name, **extra_kwargs)

    latency_res: Optional[tuple[int, int, int]] = (
        None if args.skip_latency else (3, args.latency_height, args.latency_width)
    )

    report = evaluate_denoiser(
        model=model,
        model_name=model_name,
        dataset_dir=args.dataset_dir,
        noise_mode=args.noise_mode,
        sigma=args.sigma,
        seed=args.seed,
        device=target_device,
        mixed_precision=args.mixed_precision,
        checkpoint_path=args.checkpoint,
        output_json=args.output_json,
        compute_lpips_metric=not args.no_lpips,
        latency_resolution=latency_res,
        num_workers=args.num_workers,
        max_images=args.max_images,
        show_progress=True,
        latency_mixed_precision=args.latency_mixed_precision,
        quantize_output=not args.no_quantize,
    )

    summary = report["summary"]
    print(
        f"\n[Evaluation Summary — {report['model_name']}]\n"
        f"  Dataset      : {report['dataset_dir']} ({report['num_images']} images, "
        f"mode={report['noise_mode']}, sigma={report['sigma']})\n"
        f"  PSNR (dB)    : {summary['psnr_db']:.2f}\n"
        f"  SSIM         : {summary['ssim']:.4f}\n"
        f"  LPIPS        : {summary['lpips']}\n"
        f"  Params (M)   : {summary['params_millions']:.3f} M\n"
        f"  GFLOPs (256) : {summary['gflops']} (GMACs: {summary['gmacs']})\n"
        f"  Latency 1080p: {summary['latency_1080p_ms']} ms\n"
        f"  Report saved : {args.output_json}"
    )


if __name__ == "__main__":
    main()
