"""Unified checkpoint contract for seamless team interoperability across `train.py` and `src/eval.py`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from src.models.base import BaseDenoiser
from src.models.registry import build_model

CHECKPOINT_REQUIRED_KEYS: tuple[str, ...] = (
    "model_name",
    "model_kwargs",
    "epoch",
    "best_val_psnr",
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "config",
)


def save_checkpoint(
    checkpoint_path: Path | str,
    model_name: str,
    model: BaseDenoiser,
    epoch: int,
    best_val_psnr: float,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[LRScheduler] = None,
    config: Optional[dict[str, Any]] = None,
    model_kwargs: Optional[dict[str, Any]] = None,
) -> Path:
    """Save a training or evaluation checkpoint adhering to the shared team schema.

    Writes via a temporary file in the same directory and renames atomically so
    interrupted Google Drive syncs never corrupt an existing `best.pt` or `latest.pt`.
    """
    resolved_path = Path(checkpoint_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    effective_model_kwargs = (
        dict(model_kwargs) if model_kwargs is not None else model.get_model_kwargs()
    )

    payload: dict[str, Any] = {
        "model_name": model_name,
        "model_kwargs": effective_model_kwargs,
        "epoch": int(epoch),
        "best_val_psnr": float(best_val_psnr),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "config": dict(config) if config is not None else {},
    }

    temp_path = resolved_path.with_suffix(resolved_path.suffix + ".tmp")
    torch.save(payload, temp_path)
    temp_path.replace(resolved_path)
    return resolved_path


def load_checkpoint(
    checkpoint_path: Path | str,
    map_location: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load and validate a standardized checkpoint dictionary from disk."""
    resolved_path = Path(checkpoint_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {resolved_path}")

    checkpoint: dict[str, Any] = torch.load(
        resolved_path,
        map_location=map_location,
        weights_only=False,
    )
    missing_keys = [key for key in CHECKPOINT_REQUIRED_KEYS if key not in checkpoint]
    if missing_keys:
        raise KeyError(
            f"Checkpoint '{resolved_path}' violates the shared contract; "
            f"missing required keys: {missing_keys}."
        )
    return checkpoint


def load_model_from_checkpoint(
    checkpoint_path: Path | str,
    device: torch.device | str = "cpu",
) -> tuple[BaseDenoiser, dict[str, Any]]:
    """Instantiate the exact model architecture and load trained weights from a checkpoint."""
    target_device = torch.device(device)
    checkpoint = load_checkpoint(checkpoint_path, map_location=target_device)

    model_name: str = str(checkpoint["model_name"])
    model_kwargs: dict[str, Any] = dict(checkpoint["model_kwargs"] or {})

    model = build_model(model_name, **model_kwargs)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(target_device)
    model.eval()
    return model, checkpoint
