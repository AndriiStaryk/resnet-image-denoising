"""Unified CLI training script for ResNet Image Denoising experiments (Colab L4 + bfloat16 ready).

Examples:
  # Experiment 1: PlainCNN vs ResNet (local skips only, same target) at depth 50
  python train.py --experiment-name exp1_plain50_s25 --model plain_cnn --depth 50 --log-grad-norms
  python train.py --experiment-name exp1_resnetlocal50_s25 --model resnet_denoiser --depth 50 \
      --no-global-residual --log-grad-norms

  # Whole experiment queues (auto-resume, auto-eval) are easier: see scripts/run_queue.py

  # Experiment 2: Blind denoising (sigma ~ Uniform[5, 55]) with NAFNetLite
  python train.py \
      --config configs/default.yaml \
      --experiment-name exp2_nafnet_blind \
      --model nafnet_lite \
      --noise-mode blind --sigma-min 5 --sigma-max 55 \
      --loss charbonnier

  # Experiment 3: Loss ablation with L1 + 0.1 * (1 - SSIM)
  python train.py \
      --config configs/default.yaml \
      --experiment-name exp3_resnet17_l1ssim \
      --model resnet_denoiser --depth 17 \
      --loss l1_ssim

  # Fast pipeline verification (1 epoch, 2 train steps, 2 val images)
  python train.py --config configs/default.yaml --fast-dev-run
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.config import ExperimentConfig, load_config, save_config
from src.data.denoising_dataset import build_train_dataloader, build_val_dataloader
from src.losses import build_loss
from src.metrics import compute_psnr, compute_ssim, count_parameters
from src.models.base import BaseDenoiser
from src.models.registry import build_model, list_registered_models
from src.utils.checkpoints import load_checkpoint, save_checkpoint
from src.utils.gradients import GradientNormTracker
from src.utils.seed import seed_everything


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with YAML base config and clean per-field overrides."""
    parser = argparse.ArgumentParser(
        description="Train neural image denoisers with bfloat16 mixed precision and Drive checkpointing."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to base YAML configuration file (default: configs/default.yaml).",
    )
    parser.add_argument("--experiment-name", type=str, default=None, help="Override experiment_name.")
    parser.add_argument("--seed", type=int, default=None, help="Override global random seed.")

    # Data overrides
    parser.add_argument("--train-dir", type=Path, default=None, help="Override training dataset dir.")
    parser.add_argument("--val-dir", type=Path, default=None, help="Override validation dataset dir.")
    parser.add_argument("--patch-size", type=int, default=None, help="Override random crop patch size.")
    parser.add_argument(
        "--patches-per-image",
        type=int,
        default=None,
        help="Override virtual patches sampled per image per epoch.",
    )
    parser.add_argument(
        "--noise-mode",
        type=str,
        choices=["fixed", "blind", "paired"],
        default=None,
        help="Override training noise mode ('fixed', 'blind', or 'paired').",
    )
    parser.add_argument("--sigma", type=float, default=None, help="Override fixed noise sigma [0, 255].")
    parser.add_argument("--sigma-min", type=float, default=None, help="Override blind min sigma.")
    parser.add_argument("--sigma-max", type=float, default=None, help="Override blind max sigma.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader num_workers.")
    parser.add_argument(
        "--val-crop-size",
        type=int,
        default=None,
        help="Validation center crop size (0 = full resolution).",
    )
    parser.add_argument(
        "--val-max-images",
        type=int,
        default=None,
        help="Number of validation images to use (0 = all).",
    )
    parser.add_argument(
        "--no-ram-cache",
        action="store_true",
        help="Disable the uint8 RAM image cache (only for low-RAM runtimes; much slower).",
    )

    # Model overrides
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Override model architecture ({', '.join(list_registered_models())}).",
    )
    parser.add_argument("--depth", type=int, default=None, help="Override model depth (e.g. 8, 17, 26).")
    parser.add_argument(
        "--hidden-channels",
        type=int,
        default=None,
        help="Override hidden feature channels (default: 64).",
    )
    parser.add_argument(
        "--no-batchnorm",
        action="store_true",
        help="Disable BatchNorm layers in PlainCNN / DnCNN / ResNetDenoiser.",
    )
    parser.add_argument(
        "--no-global-residual",
        action="store_true",
        help="ResNetDenoiser only: predict the clean image directly (local skips only), "
        "i.e. the exact He et al. (2015) counterpart of PlainCNN.",
    )

    # Training overrides
    parser.add_argument("--epochs", type=int, default=None, help="Override total training epochs.")
    parser.add_argument("--lr", type=float, default=None, help="Override initial learning rate.")
    parser.add_argument("--min-lr", type=float, default=None, help="Override cosine min learning rate.")
    parser.add_argument("--weight-decay", type=float, default=None, help="Override AdamW weight decay.")
    parser.add_argument(
        "--loss",
        type=str,
        choices=["mse", "charbonnier", "l1_ssim"],
        default=None,
        help="Override loss function ('mse', 'charbonnier', 'l1_ssim').",
    )
    parser.add_argument("--ssim-weight", type=float, default=None, help="Override SSIM weight for l1_ssim.")
    parser.add_argument("--grad-clip-norm", type=float, default=None, help="Override max grad L2 norm.")
    parser.add_argument(
        "--mixed-precision",
        type=str,
        choices=["bfloat16", "float16", "none"],
        default=None,
        help="Override mixed precision mode (default: bfloat16).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Override root directory for checkpoints and logs.",
    )
    parser.add_argument(
        "--save-every-epochs",
        type=int,
        default=None,
        help="Override periodic epoch checkpoint saving interval.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume training state (weights, optimizer, scheduler, epoch) from checkpoint.",
    )
    parser.add_argument(
        "--pretrained-weights",
        type=Path,
        default=None,
        help="Initialize model weights from a checkpoint (e.g. DIV2K -> SIDD fine-tuning in Exp 4) "
        "while starting a fresh optimizer and epoch counter.",
    )
    parser.add_argument(
        "--log-grad-norms",
        action="store_true",
        help="Record per-layer L2 gradient norms across epochs (for Experiment 1).",
    )
    parser.add_argument(
        "--grad-norm-every",
        type=int,
        default=None,
        help="Sample per-layer gradient norms every N steps (default: 20).",
    )
    parser.add_argument(
        "--no-channels-last",
        action="store_true",
        help="Disable NHWC (channels_last) memory format.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Wrap the model with torch.compile (longer start-up, usually faster steps on L4/A100).",
    )

    # W&B & runtime flags
    parser.add_argument("--use-wandb", action="store_true", help="Enable Weights & Biases logging.")
    parser.add_argument("--wandb-project", type=str, default=None, help="Override W&B project name.")
    parser.add_argument("--wandb-run-name", type=str, default=None, help="Override W&B run name.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: 'auto', 'cuda', or 'cpu' (default: auto).",
    )
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="Run 1 epoch with at most 2 train batches and 2 val images to verify the full loop.",
    )
    return parser


def apply_cli_overrides(config: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    """Apply non-None CLI arguments onto a loaded `ExperimentConfig`."""
    if args.experiment_name is not None:
        config.experiment_name = args.experiment_name
    if args.seed is not None:
        config.seed = args.seed

    if args.train_dir is not None:
        config.data.train_dir = Path(args.train_dir)
    if args.val_dir is not None:
        config.data.val_dir = Path(args.val_dir)
    if args.patch_size is not None:
        config.data.patch_size = args.patch_size
    if args.patches_per_image is not None:
        config.data.patches_per_image = args.patches_per_image
    if args.noise_mode is not None:
        config.data.noise_mode = args.noise_mode
    if args.sigma is not None:
        config.data.sigma = args.sigma
    if args.sigma_min is not None:
        config.data.sigma_min = args.sigma_min
    if args.sigma_max is not None:
        config.data.sigma_max = args.sigma_max
    if args.batch_size is not None:
        config.data.batch_size = args.batch_size
    if args.num_workers is not None:
        config.data.num_workers = args.num_workers
    if args.val_crop_size is not None:
        config.data.val_crop_size = args.val_crop_size
    if args.val_max_images is not None:
        config.data.val_max_images = args.val_max_images
    if args.no_ram_cache:
        config.data.cache_in_ram = False

    if args.model is not None:
        config.model.name = args.model
    if args.depth is not None:
        config.model.depth = args.depth
    if args.hidden_channels is not None:
        config.model.hidden_channels = args.hidden_channels
    if args.no_batchnorm:
        config.model.use_batchnorm = False
    if args.no_global_residual:
        if config.model.name.strip().lower() not in ("resnet_denoiser", "resnet", "resnetdenoiser"):
            raise ValueError("--no-global-residual is only supported for --model resnet_denoiser.")
        config.model.extra_kwargs["global_residual"] = False

    if args.epochs is not None:
        config.train.epochs = args.epochs
    if args.lr is not None:
        config.train.learning_rate = args.lr
    if args.min_lr is not None:
        config.train.min_learning_rate = args.min_lr
    if args.weight_decay is not None:
        config.train.weight_decay = args.weight_decay
    if args.loss is not None:
        config.train.loss_name = args.loss
    if args.ssim_weight is not None:
        config.train.ssim_weight = args.ssim_weight
    if args.grad_clip_norm is not None:
        config.train.grad_clip_norm = args.grad_clip_norm
    if args.mixed_precision is not None:
        config.train.mixed_precision = args.mixed_precision
    if args.checkpoint_dir is not None:
        config.train.checkpoint_dir = Path(args.checkpoint_dir)
    if args.save_every_epochs is not None:
        config.train.save_every_epochs = args.save_every_epochs
    if args.log_grad_norms:
        config.train.log_grad_norms = True
    if args.grad_norm_every is not None:
        config.train.grad_norm_every = args.grad_norm_every
    if args.no_channels_last:
        config.train.channels_last = False
    if args.compile:
        config.train.compile_model = True

    if args.use_wandb:
        config.wandb.enabled = True
    if args.wandb_project is not None:
        config.wandb.project = args.wandb_project
    if args.wandb_run_name is not None:
        config.wandb.run_name = args.wandb_run_name

    # Re-validate sub-configs after mutation
    config.data.__post_init__()
    config.train.__post_init__()
    return config


def validate_one_epoch(
    model: BaseDenoiser,
    val_loader: Any,
    criterion: nn.Module,
    device: torch.device,
    autocast_ctx: Any,
    max_batches: Optional[int] = None,
    memory_format: torch.memory_format = torch.contiguous_format,
) -> dict[str, float]:
    """Evaluate validation loss, PSNR, and SSIM deterministically (metrics averaged per image)."""
    model.eval()
    val_loss_sum = 0.0
    val_psnr_sum = 0.0
    val_ssim_sum = 0.0
    count = 0

    with torch.inference_mode():
        for step_idx, batch in enumerate(val_loader):
            if max_batches is not None and step_idx >= max_batches:
                break

            noisy = batch["noisy"].to(device, non_blocking=True).contiguous(memory_format=memory_format)
            clean = batch["clean"].to(device, non_blocking=True)
            batch_n = int(noisy.shape[0])

            with autocast_ctx:
                raw_pred = model(noisy)
                loss = criterion(raw_pred, clean)

            clamped_pred = torch.clamp(raw_pred.float(), 0.0, 1.0).contiguous()
            # compute_psnr / compute_ssim return the mean over the batch -> weight by batch size.
            val_loss_sum += float(loss.item()) * batch_n
            val_psnr_sum += compute_psnr(clamped_pred, clean) * batch_n
            val_ssim_sum += compute_ssim(clamped_pred, clean) * batch_n
            count += batch_n

    denom = max(1, count)
    return {
        "val_loss": val_loss_sum / denom,
        "val_psnr": val_psnr_sum / denom,
        "val_ssim": val_ssim_sum / denom,
    }


def run_training(
    config: ExperimentConfig,
    device: torch.device,
    resume_path: Optional[Path] = None,
    pretrained_weights_path: Optional[Path] = None,
    fast_dev_run: bool = False,
) -> dict[str, Any]:
    """Execute full training loop and return final summary metrics and artifact paths."""
    seed_everything(config.seed)

    model = build_model(config.model.name, **config.model.to_model_kwargs())
    if not getattr(model, "is_trainable", True):
        raise ValueError(
            f"Model '{config.model.name}' is a non-trainable classical baseline (is_trainable=False). "
            "Evaluate it directly with `python -m src.eval --model bm3d ...`."
        )
    model = model.to(device)
    use_channels_last = config.train.channels_last and device.type == "cuda"
    memory_format = torch.channels_last if use_channels_last else torch.contiguous_format
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    param_info = count_parameters(model)
    print(
        f"[Setup] Experiment='{config.experiment_name}' | Model='{config.model.name}' "
        f"({param_info['params_millions']:.3f}M params) | Device='{device}' | "
        f"Precision='{config.train.mixed_precision}'"
    )

    train_loader = build_train_dataloader(config.data, seed=config.seed)
    val_loader = build_val_dataloader(config.data, seed=config.seed)

    criterion = build_loss(
        loss_name=config.train.loss_name,
        charbonnier_eps=config.train.charbonnier_eps,
        ssim_weight=config.train.ssim_weight,
    ).to(device)

    total_epochs = 1 if fast_dev_run else config.train.epochs
    max_train_batches: Optional[int] = 2 if fast_dev_run else None
    max_val_batches: Optional[int] = 2 if fast_dev_run else None

    optimizer = AdamW(
        model.parameters(),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_epochs),
        eta_min=config.train.min_learning_rate,
    )

    start_epoch = 1
    best_val_psnr = float("-inf")

    if pretrained_weights_path is not None and resume_path is not None:
        raise ValueError("Specify either --resume or --pretrained-weights, not both.")

    if pretrained_weights_path is not None:
        ckpt = load_checkpoint(pretrained_weights_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        print(f"[Fine-tune] Loaded pretrained model weights from {pretrained_weights_path}")

    if resume_path is not None:
        ckpt = load_checkpoint(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if ckpt["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_psnr = float(ckpt["best_val_psnr"])
        print(
            f"[Resume] Restored epoch {ckpt['epoch']} (best_val_psnr={best_val_psnr:.2f} dB) "
            f"from {resume_path}"
        )

    use_cuda_amp = device.type == "cuda" and config.train.mixed_precision != "none"
    use_fp16_scaler = device.type == "cuda" and config.train.mixed_precision == "float16"
    amp_dtype = (
        torch.bfloat16 if config.train.mixed_precision == "bfloat16" else torch.float16
    )
    autocast_ctx: Any = (
        torch.amp.autocast("cuda", dtype=amp_dtype) if use_cuda_amp else nullcontext()
    )
    grad_scaler: Optional[torch.amp.GradScaler] = (
        torch.amp.GradScaler("cuda") if use_fp16_scaler else None
    )

    run_dir = config.train.checkpoint_dir / config.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, run_dir / "resolved_config.yaml")

    grad_tracker: Optional[GradientNormTracker] = (
        GradientNormTracker(conv_weights_only=True) if config.train.log_grad_norms else None
    )

    history: list[dict[str, Any]] = []
    history_path = run_dir / "training_history.json"
    grad_norms_path = run_dir / "gradient_norms.json"
    if resume_path is not None:
        # Keep the epochs recorded before the Colab disconnect instead of overwriting them.
        if history_path.is_file():
            with history_path.open("r", encoding="utf-8") as handle:
                history = [rec for rec in json.load(handle) if int(rec["epoch"]) < start_epoch]
        if grad_tracker is not None and grad_norms_path.is_file():
            grad_tracker.load_json(grad_norms_path, max_epoch=start_epoch - 1)
        print(f"[Resume] Restored {len(history)} epochs of training history.")

    # `train_model` may be a torch.compile wrapper; checkpoints always store the raw `model`.
    train_model: nn.Module = model
    if config.train.compile_model and device.type == "cuda":
        train_model = torch.compile(model)  # type: ignore[assignment]

    wandb_run: Any = None
    if config.wandb.enabled and not fast_dev_run:
        import wandb

        wandb_run = wandb.init(
            project=config.wandb.project,
            entity=config.wandb.entity,
            name=config.wandb.run_name or config.experiment_name,
            tags=config.wandb.tags or None,
            config=config.to_serializable_dict(),
        )

    best_ckpt_path = run_dir / "best.pt"
    diverged = False
    latest_ckpt_path = run_dir / "latest.pt"

    for epoch in range(start_epoch, total_epochs + 1):
        epoch_start_time = time.perf_counter()
        train_model.train()

        # Accumulate on the GPU and synchronize once per epoch (a per-step `.item()` stalls the GPU).
        running_loss = torch.zeros((), device=device, dtype=torch.float32)
        running_grad_norm = torch.zeros((), device=device, dtype=torch.float32)
        num_steps = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch:03d}/{total_epochs:03d}",
            leave=False,
        )
        for step_idx, batch in enumerate(progress):
            if max_train_batches is not None and step_idx >= max_train_batches:
                break

            noisy = batch["noisy"].to(device, non_blocking=True).contiguous(memory_format=memory_format)
            clean = batch["clean"].to(device, non_blocking=True).contiguous(memory_format=memory_format)

            optimizer.zero_grad(set_to_none=True)

            with autocast_ctx:
                predicted_clean = train_model(noisy)
                loss = criterion(predicted_clean, clean)

            if grad_scaler is not None:
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
            else:
                loss.backward()

            # Record unclipped per-layer L2 gradient norms for Experiment 1 (sampled every N steps)
            if grad_tracker is not None and step_idx % config.train.grad_norm_every == 0:
                grad_tracker.update(model)

            # clip_grad_norm_ returns the total (pre-clipping) norm; max_norm=inf means "measure only".
            max_norm = config.train.grad_clip_norm if config.train.grad_clip_norm > 0.0 else math.inf
            total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)

            if grad_scaler is not None:
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                optimizer.step()

            running_loss += loss.detach().float()
            running_grad_norm += total_grad_norm.detach().float()
            num_steps += 1
            if step_idx % 50 == 0:
                progress.set_postfix(loss=f"{float(loss.item()):.5f}")

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = float(running_loss.item()) / max(1, num_steps)
        mean_total_grad_norm = float(running_grad_norm.item()) / max(1, num_steps)
        if not math.isfinite(train_loss):
            # Divergence of a deep plain net is itself an Exp 1 result: record it and stop cleanly.
            diverged = True
            print(
                f"[Diverged] epoch {epoch}: train_loss={train_loss}. Stopping this run "
                "(keep --lr identical across compared depths; report divergence as a result)."
            )
            history.append({"epoch": epoch, "lr": current_lr, "train_loss": None, "diverged": True})
            with history_path.open("w", encoding="utf-8") as handle:
                json.dump(history, handle, indent=2)
            break

        should_validate = (
            (epoch % config.train.val_every_epochs == 0)
            or (epoch == total_epochs)
            or fast_dev_run
        )
        val_metrics: dict[str, float] = {}
        if should_validate:
            val_metrics = validate_one_epoch(
                model=train_model,  # type: ignore[arg-type]
                val_loader=val_loader,
                criterion=criterion,
                device=device,
                autocast_ctx=autocast_ctx,
                max_batches=max_val_batches,
                memory_format=memory_format,
            )
            val_psnr = val_metrics["val_psnr"]
            is_new_best = val_psnr > best_val_psnr
            if is_new_best:
                best_val_psnr = val_psnr
                save_checkpoint(
                    checkpoint_path=best_ckpt_path,
                    model_name=config.model.name,
                    model=model,
                    epoch=epoch,
                    best_val_psnr=best_val_psnr,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config.to_serializable_dict(),
                )

        # Always update latest checkpoint for seamless Colab session preemption recovery
        save_checkpoint(
            checkpoint_path=latest_ckpt_path,
            model_name=config.model.name,
            model=model,
            epoch=epoch,
            best_val_psnr=best_val_psnr,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config.to_serializable_dict(),
        )

        if config.train.save_every_epochs > 0 and (epoch % config.train.save_every_epochs == 0):
            save_checkpoint(
                checkpoint_path=run_dir / f"epoch_{epoch:03d}.pt",
                model_name=config.model.name,
                model=model,
                epoch=epoch,
                best_val_psnr=best_val_psnr,
                optimizer=optimizer,
                scheduler=scheduler,
                config=config.to_serializable_dict(),
            )

        epoch_seconds = time.perf_counter() - epoch_start_time
        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_loss, 6),
            "mean_grad_norm": round(mean_total_grad_norm, 6),
            "epoch_time_sec": round(epoch_seconds, 2),
        }
        if val_metrics:
            epoch_record["val_loss"] = round(val_metrics["val_loss"], 6)
            epoch_record["val_psnr"] = round(val_metrics["val_psnr"], 4)
            epoch_record["val_ssim"] = round(val_metrics["val_ssim"], 4)
            epoch_record["best_val_psnr"] = round(best_val_psnr, 4)

        wandb_log_payload: dict[str, Any] = dict(epoch_record)
        if grad_tracker is not None:
            layer_means = grad_tracker.finalize_epoch(epoch)
            grad_tracker.save_json(grad_norms_path)
            wandb_log_payload.update(grad_tracker.to_wandb_dict(layer_means))

        history.append(epoch_record)
        with history_path.open("w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)

        if wandb_run is not None:
            wandb_run.log(wandb_log_payload, step=epoch)

        val_msg = (
            f" | val_psnr={val_metrics['val_psnr']:.2f} dB (best={best_val_psnr:.2f} dB) "
            f"| val_ssim={val_metrics['val_ssim']:.4f}"
            if val_metrics
            else ""
        )
        print(
            f"[Epoch {epoch:03d}/{total_epochs:03d}] "
            f"train_loss={train_loss:.5f} | grad_norm={mean_total_grad_norm:.4f} | "
            f"lr={current_lr:.2e}{val_msg} ({epoch_seconds:.1f}s)"
        )

    if wandb_run is not None:
        wandb_run.finish()

    # Completion marker used by scripts/run_queue.py to skip finished runs after a reconnect.
    if not fast_dev_run:
        with (run_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "completed": True,
                    "diverged": diverged,
                    "experiment_name": config.experiment_name,
                    "model_name": config.model.name,
                    "model_kwargs": model.get_model_kwargs(),
                    "params_millions": param_info["params_millions"],
                    "epochs": total_epochs,
                    "best_val_psnr": best_val_psnr,
                    "final_train_loss": history[-1].get("train_loss") if history else None,
                    "total_train_time_sec": round(
                        sum(float(r.get("epoch_time_sec", 0.0)) for r in history), 1
                    ),
                },
                handle,
                indent=2,
            )

    return {
        "run_dir": run_dir,
        "best_checkpoint": best_ckpt_path,
        "latest_checkpoint": latest_ckpt_path,
        "best_val_psnr": best_val_psnr,
        "epochs_completed": total_epochs,
    }


def main() -> None:
    """CLI entry point for `train.py`."""
    args = build_arg_parser().parse_args()
    base_config = load_config(args.config if args.config.is_file() else None)
    config = apply_cli_overrides(base_config, args)
    target_device = _resolve_device(args.device)

    summary = run_training(
        config=config,
        device=target_device,
        resume_path=args.resume,
        pretrained_weights_path=args.pretrained_weights,
        fast_dev_run=args.fast_dev_run,
    )
    print(
        f"\n[Training Complete] Best Val PSNR: {summary['best_val_psnr']:.2f} dB | "
        f"Artifacts saved to: {summary['run_dir']}"
    )


if __name__ == "__main__":
    main()
