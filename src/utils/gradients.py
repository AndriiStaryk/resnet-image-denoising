"""Per-layer L2 gradient norm computation and epoch-level aggregation for Experiment 1."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def compute_layer_gradient_norms(
    model: nn.Module,
    conv_weights_only: bool = True,
) -> dict[str, float]:
    """Compute L2 gradient norms $\\|\\nabla_W \\mathcal{L}\\|_2$ across model layers in topological order.

    Args:
        model: Neural denoiser after `loss.backward()` (and typically before `clip_grad_norm_`).
        conv_weights_only: When `True` (default), records 4D convolutional kernel weight tensors
            so `PlainCNN` and `ResNetDenoiser` layer indices align 1-to-1 from layer 1 to `depth`.
            When `False`, records every parameter that has a non-None gradient.

    Returns:
        Ordered dictionary mapping parameter/layer name to its scalar L2 gradient norm.
    """
    names: list[str] = []
    norms: list[torch.Tensor] = []
    for param_name, param in model.named_parameters():
        if param.grad is None:
            continue
        if conv_weights_only and (param.ndim != 4 or not param_name.endswith(".weight")):
            continue
        names.append(param_name)
        norms.append(torch.linalg.vector_norm(param.grad.detach().float(), ord=2))
    if not names:
        return {}
    # One host-device synchronization for all layers instead of one per layer.
    values = torch.stack(norms).cpu().tolist()
    return dict(zip(names, (float(v) for v in values)))


def compute_total_gradient_norm(model: nn.Module) -> float:
    """Compute global L2 norm across all parameter gradients in `model`."""
    sq_sum = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        norm_val = float(torch.linalg.vector_norm(param.grad.detach().float(), ord=2).item())
        sq_sum += norm_val * norm_val
    return math.sqrt(sq_sum)


class GradientNormTracker:
    """Accumulates per-layer gradient norms over batches and exports epoch summaries to JSON / W&B."""

    def __init__(self, conv_weights_only: bool = True) -> None:
        self.conv_weights_only = conv_weights_only
        self._step_accumulator: dict[str, list[float]] = defaultdict(list)
        self.epoch_history: list[dict[str, Any]] = []

    def update(self, model: nn.Module) -> dict[str, float]:
        """Extract current step's per-layer gradient norms and append to running epoch buffer."""
        norms = compute_layer_gradient_norms(
            model,
            conv_weights_only=self.conv_weights_only,
        )
        for layer_name, value in norms.items():
            self._step_accumulator[layer_name].append(value)
        return norms

    def finalize_epoch(self, epoch: int) -> dict[str, float]:
        """Compute mean per-layer gradient norms for `epoch`, append to history, and reset step buffer."""
        mean_norms: dict[str, float] = {}
        for layer_name, values in self._step_accumulator.items():
            if values:
                mean_norms[layer_name] = float(sum(values) / len(values))

        if mean_norms:
            ordered_vals = list(mean_norms.values())
            first_layer_norm = ordered_vals[0]
            last_layer_norm = ordered_vals[-1]
            ratio_first_to_last = (
                first_layer_norm / max(last_layer_norm, 1e-12)
                if ordered_vals
                else 0.0
            )
        else:
            first_layer_norm = 0.0
            last_layer_norm = 0.0
            ratio_first_to_last = 0.0

        summary: dict[str, Any] = {
            "epoch": int(epoch),
            "first_conv_grad_norm": first_layer_norm,
            "last_conv_grad_norm": last_layer_norm,
            "first_to_last_ratio": ratio_first_to_last,
            "per_layer_mean_l2_norm": mean_norms,
        }
        self.epoch_history.append(summary)
        self._step_accumulator.clear()
        return mean_norms

    def to_wandb_dict(self, latest_mean_norms: dict[str, float]) -> dict[str, float]:
        """Format latest epoch per-layer norms for Weights & Biases logging."""
        wandb_metrics: dict[str, float] = {}
        for idx, (layer_name, norm_val) in enumerate(latest_mean_norms.items(), start=1):
            wandb_metrics[f"grad_norm/layer_{idx:02d}_{layer_name}"] = norm_val
        if latest_mean_norms:
            vals = list(latest_mean_norms.values())
            wandb_metrics["grad_norm/first_conv"] = vals[0]
            wandb_metrics["grad_norm/last_conv"] = vals[-1]
            wandb_metrics["grad_norm/first_to_last_ratio"] = vals[0] / max(vals[-1], 1e-12)
        return wandb_metrics

    def load_json(self, input_path: Path | str, max_epoch: int | None = None) -> None:
        """Restore epoch history (e.g. after `--resume`), keeping only epochs `<= max_epoch`."""
        resolved = Path(input_path)
        with resolved.open("r", encoding="utf-8") as handle:
            loaded: list[dict[str, Any]] = json.load(handle)
        if max_epoch is not None:
            loaded = [rec for rec in loaded if int(rec["epoch"]) <= max_epoch]
        self.epoch_history = loaded

    def save_json(self, output_path: Path | str) -> Path:
        """Persist full epoch-by-epoch gradient norm history to JSON for Experiment 1 plots."""
        resolved = Path(output_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with resolved.open("w", encoding="utf-8") as handle:
            json.dump(self.epoch_history, handle, indent=2)
        return resolved
