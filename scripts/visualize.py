"""Local analytics, tables, and dark street-art presentation figures for ResNet Image Denoising.

Reads either `bundle_for_local.zip` (created in Colab) or an extracted results directory and
produces all 9 presentation figures (`figures/01_*.png` .. `09_*.png`) plus Markdown/CSV tables
(`tables/analytics_report.md` and `tables/exp*.csv`) without requiring PyTorch or pandas.

Usage:
  python scripts/visualize.py --bundle path/to/bundle_for_local.zip --out-dir outputs/final
  python scripts/visualize.py --demo-mock --out-dir outputs/mock_preview
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

# --------------------------------------------------------------------------- Theme & Color Spec
BG_FIG = "#13151A"
BG_AX = "#181B22"
BG_CARD = "#1D212B"
GRID_COLOR = "#262A34"
BORDER_COLOR = "#2D323E"
TEXT_PRIMARY = "#F5F7FA"
TEXT_MUTED = "#9CA3AF"

# Strict "One Model = One Color" rule across all figures, bars, bubbles, and image crops.
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "plain": {"label": "PlainCNN", "color": "#F97316", "linestyle": "-", "marker": "s"},
    "resnetlocal": {"label": "ResNet-local", "color": "#22D3EE", "linestyle": "-", "marker": "^"},
    "dncnn": {"label": "DnCNN", "color": "#FF2E88", "linestyle": "-", "marker": "D"},
    "resnet": {"label": "ResNetDenoiser", "color": "#B8FF2C", "linestyle": "-", "marker": "o"},
    "resunet": {"label": "ResUNet", "color": "#A855F7", "linestyle": "-", "marker": "P"},
    "nafnet": {"label": "NAFNetLite", "color": "#FACC15", "linestyle": "-", "marker": "*"},
    "bm3d": {"label": "BM3D", "color": "#E2E8F0", "linestyle": "--", "marker": "X"},
}

LOSS_SPECS: dict[str, dict[str, str]] = {
    # All three are ResNet-18, so they stay in ResNetDenoiser's green family (MSE = neutral baseline);
    # cyan/other model hues would read as "a different model".
    "mse": {"label": "MSE (L2)", "color": "#9CA3AF", "marker": "o"},
    "charbonnier": {"label": "Charbonnier", "color": "#7DB82A", "marker": "s"},
    "l1ssim": {"label": "L1 + 0.1·(1−SSIM)", "color": "#B8FF2C", "marker": "D"},
}

EXP1_ARCH_ORDER = ("plain", "resnetlocal", "dncnn", "resnet")
EXP2_MODEL_ORDER = ("bm3d", "plain18", "dncnn18", "resnet18", "resunet", "nafnet")
EXP4_MODEL_ORDER = ("plain18", "dncnn18", "resnet18", "resunet", "nafnet")
ARCH_KEY_MAP = {
    "plain": "plain",
    "plain18": "plain",
    "plain_cnn": "plain",
    "resnetlocal": "resnetlocal",
    "dncnn": "dncnn",
    "dncnn18": "dncnn",
    "resnet": "resnet",
    "resnet18": "resnet",
    "resnet_denoiser": "resnet",
    "resunet": "resunet",
    "res_unet": "resunet",
    "nafnet": "nafnet",
    "nafnet_lite": "nafnet",
    "bm3d": "bm3d",
}


def apply_street_art_theme() -> None:
    """Configure Matplotlib globally to match PRESENTATION_STYLE.md."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "axes.facecolor": BG_AX,
            "axes.edgecolor": BORDER_COLOR,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_PRIMARY,
            "legend.facecolor": BG_CARD,
            "legend.edgecolor": BORDER_COLOR,
            "legend.fontsize": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "axes.unicode_minus": False,
            "savefig.facecolor": BG_FIG,
            "savefig.dpi": 220,
        }
    )


def model_style(key: str) -> dict[str, Any]:
    canonical = ARCH_KEY_MAP.get(key.lower(), key.lower())
    return MODEL_SPECS[canonical]


# --------------------------------------------------------------------------- Bundle Reader
class BundleReader:
    """Unified read-only interface over either `bundle_for_local.zip` or a plain directory."""

    def __init__(self, source: Path) -> None:
        self.source = source
        self._zf: Optional[zipfile.ZipFile] = None
        if source.is_file() and source.suffix.lower() == ".zip":
            self._zf = zipfile.ZipFile(source, "r")
            self._entries = {
                name.replace("\\", "/").lstrip("./"): name for name in self._zf.namelist() if not name.endswith("/")
            }
        elif source.is_dir():
            self._entries = {
                p.relative_to(source).as_posix(): p.relative_to(source).as_posix()
                for p in source.rglob("*")
                if p.is_file()
            }
        else:
            raise FileNotFoundError(f"Bundle not found (expected .zip or folder): {source}")

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()

    def exists(self, rel_path: str) -> bool:
        return rel_path.replace("\\", "/") in self._entries

    def list_files(self, prefix: str = "", suffix: str = "") -> list[str]:
        norm_prefix = prefix.replace("\\", "/")
        return sorted(
            k for k in self._entries if k.startswith(norm_prefix) and (not suffix or k.endswith(suffix))
        )

    def read_bytes(self, rel_path: str) -> bytes:
        key = self._entries[rel_path.replace("\\", "/")]
        if self._zf is not None:
            return self._zf.read(key)
        return (self.source / key).read_bytes()

    def read_json(self, rel_path: str) -> Optional[Any]:
        if not self.exists(rel_path):
            return None
        try:
            return json.loads(self.read_bytes(rel_path).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None

    def read_csv_rows(self, rel_path: str) -> list[dict[str, str]]:
        if not self.exists(rel_path):
            return []
        text = self.read_bytes(rel_path).decode("utf-8")
        return list(csv.DictReader(io.StringIO(text)))

    def read_image(self, rel_path: str) -> np.ndarray:
        with Image.open(io.BytesIO(self.read_bytes(rel_path))) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def read_npy(self, rel_path: str) -> np.ndarray:
        return np.load(io.BytesIO(self.read_bytes(rel_path)))


# --------------------------------------------------------------------------- Data Extraction
@dataclass
class Exp1Run:
    run_name: str
    arch: str
    depth: int
    seed: int
    params_m: float
    completed: bool
    diverged: bool
    final_train_loss: Optional[float]
    best_val_psnr: Optional[float]
    cbsd68_psnr: Optional[float]
    cbsd68_ssim: Optional[float]
    kodak24_psnr: Optional[float]
    kodak24_ssim: Optional[float]
    history: list[dict[str, Any]]
    grad_norms: list[dict[str, Any]]


_EXP1_RE = re.compile(r"^exp1_(plain|resnetlocal|dncnn|resnet)(\d+)_s25(?:_seed(\d+))?$")


def load_exp1_runs(bundle: BundleReader) -> list[Exp1Run]:
    run_names: set[str] = set()
    for p in bundle.list_files("checkpoints/exp1_", "run_summary.json"):
        run_names.add(p.split("/")[1])
    for p in bundle.list_files("checkpoints/exp1_", "training_history.json"):
        run_names.add(p.split("/")[1])

    runs: list[Exp1Run] = []
    for name in sorted(run_names):
        m = _EXP1_RE.match(name)
        if not m:
            continue
        arch, depth_s, seed_s = m.group(1), m.group(2), m.group(3)
        depth = int(depth_s)
        seed = int(seed_s) if seed_s else 42
        summary = bundle.read_json(f"checkpoints/{name}/run_summary.json") or {}
        history = bundle.read_json(f"checkpoints/{name}/training_history.json") or []
        grad_norms = bundle.read_json(f"checkpoints/{name}/gradient_norms.json") or []
        train_losses = [float(r["train_loss"]) for r in history if r.get("train_loss") is not None]
        cbsd = bundle.read_json(f"results/{name}__CBSD68_s25.json") or {}
        kodak = bundle.read_json(f"results/{name}__Kodak24_s25.json") or {}
        cbsd_sum = cbsd.get("summary") or {}
        kodak_sum = kodak.get("summary") or {}
        runs.append(
            Exp1Run(
                run_name=name,
                arch=arch,
                depth=depth,
                seed=seed,
                params_m=float(summary.get("params_millions") or cbsd_sum.get("params_millions") or 0.0),
                completed=bool(summary.get("completed", False)),
                diverged=bool(summary.get("diverged", False)),
                final_train_loss=train_losses[-1] if train_losses else None,
                best_val_psnr=summary.get("best_val_psnr"),
                cbsd68_psnr=cbsd_sum.get("psnr_db"),
                cbsd68_ssim=cbsd_sum.get("ssim"),
                kodak24_psnr=kodak_sum.get("psnr_db"),
                kodak24_ssim=kodak_sum.get("ssim"),
                history=history,
                grad_norms=grad_norms,
            )
        )
    return runs


def load_eval_reports(bundle: BundleReader) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Index `results/<run>__<dataset>_<sigma_tag>.json` by `(run, dataset, sigma_tag)`."""
    reports: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in bundle.list_files("results/", ".json"):
        if "/visuals/" in path:
            continue
        stem = Path(path).stem
        if "__" not in stem:
            continue
        run_name, rest = stem.split("__", 1)
        if "_" not in rest:
            continue
        dataset_tag, sigma_tag = rest.rsplit("_", 1)
        data = bundle.read_json(path)
        if isinstance(data, dict) and "summary" in data:
            reports[(run_name, dataset_tag, sigma_tag)] = data
    return reports


# --------------------------------------------------------------------------- Helpers
def _finalize_fig(fig: plt.Figure, out_path: Path, is_mock: bool, footer_note: str = "") -> None:
    if is_mock:
        tag = "[MOCK DATA PREVIEW — демонстрація формату до прогону на L4]"
        text = f"{footer_note}   •   {tag}" if footer_note else tag
    else:
        text = footer_note
    if text:
        fig.text(
            0.99,
            0.012,
            text,
            ha="right",
            va="bottom",
            fontsize=8.2,
            color="#6B7280",
            style="italic",
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)


def _save_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- Plot Builders
def plot_exp1_degradation_and_curves(
    runs: list[Exp1Run], out_dir: Path, is_mock: bool
) -> bool:
    if not runs:
        return False

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.14)
    fig.suptitle(
        "Exp 1 — Проблема деградації: Train Loss vs Глибина (DIV2K, σ = 25, MSE)",
        fontsize=15,
        fontweight="bold",
        y=0.96,
    )

    depths_all = sorted({r.depth for r in runs})
    by_arch_depth: dict[tuple[str, int], list[Exp1Run]] = defaultdict(list)
    for r in runs:
        by_arch_depth[(r.arch, r.depth)].append(r)

    # Left: Final train loss vs depth (with optional mean +/- std across seeds)
    diverged_notes: list[tuple[int, float, str]] = []
    for arch in EXP1_ARCH_ORDER:
        st = model_style(arch)
        xs, ys, yerrs = [], [], []
        for d in depths_all:
            group = by_arch_depth.get((arch, d), [])
            valid_losses = [g.final_train_loss for g in group if not g.diverged and g.final_train_loss is not None]
            if valid_losses:
                m, sd = _mean_std(valid_losses)
                xs.append(d)
                ys.append(m)
                yerrs.append(sd)
            elif group and all(g.diverged for g in group):
                diverged_notes.append((d, 0.0, st["label"]))
        if not xs:
            continue
        if any(e > 0 for e in yerrs):
            ax_left.errorbar(
                xs, ys, yerr=yerrs, label=st["label"], color=st["color"],
                marker=st["marker"], linewidth=2.6, markersize=7.5, capsize=4, zorder=4
            )
        else:
            ax_left.plot(
                xs, ys, label=st["label"], color=st["color"],
                marker=st["marker"], linewidth=2.6, markersize=7.5, zorder=4
            )
        # Value label on the deepest point
        ax_left.annotate(
            f"{ys[-1]:.5f}",
            (xs[-1], ys[-1]),
            textcoords="offset points",
            xytext=(7, 3 if arch in ("plain", "dncnn") else -8),
            fontsize=8.8,
            color=st["color"],
            fontweight="bold",
        )

    # A diverged run has no loss value: draw it at the top edge (axes coords), not at a made-up y.
    top_edge = ax_left.get_xaxis_transform()
    for d_div, _, lbl in diverged_notes:
        ax_left.scatter([d_div], [0.96], marker="X", s=130, color="#EF4444", zorder=6,
                        transform=top_edge, clip_on=False)
        ax_left.annotate(
            f"{lbl}-{d_div}: розійшлась (NaN) ↑",
            (d_div, 0.96),
            xycoords=top_edge,
            textcoords="offset points",
            xytext=(-12, -4),
            ha="right",
            va="center",
            fontsize=9,
            color="#FCA5A5",
            fontweight="bold",
        )

    ax_left.set_title("Фінальний Train Loss (MSE) залежно від глибини")
    ax_left.set_xlabel("Глибина мережі (кількість згорткових шарів)")
    ax_left.set_ylabel("Фінальний Train Loss (MSE ↓)")
    ax_left.set_xticks(depths_all)
    ax_left.set_xlim(min(depths_all) - 3, max(depths_all) + 7)
    ymin_l, ymax_l = ax_left.get_ylim()
    ax_left.set_ylim(ymin_l, ymax_l + (ymax_l - ymin_l) * (0.18 if diverged_notes else 0.06))
    ax_left.legend(loc="center right" if diverged_notes else "best", frameon=True)

    # Right: Training curves (seed 42) comparing shallow (min depth) vs deep (max depth)
    min_d, max_d = min(depths_all), max(depths_all)
    seed42 = {(r.arch, r.depth): r for r in runs if r.seed == 42}
    curve_specs = [
        ("plain", min_d, f"PlainCNN-{min_d}", "--", 1.8, 0.75),
        ("plain", max_d, f"PlainCNN-{max_d}", "-", 2.6, 1.0),
        ("resnetlocal", max_d, f"ResNet-local-{max_d}", "-", 2.6, 1.0),
        ("dncnn", max_d, f"DnCNN-{max_d}", "-", 2.2, 0.9),
        ("resnet", max_d, f"ResNetDenoiser-{max_d}", "-", 2.8, 1.0),
    ]
    for arch, depth, label, ls, lw, alpha in curve_specs:
        run = seed42.get((arch, depth))
        if run is None or not run.history:
            continue
        epochs = [int(rec["epoch"]) for rec in run.history if rec.get("train_loss") is not None]
        losses = [float(rec["train_loss"]) for rec in run.history if rec.get("train_loss") is not None]
        if not epochs:
            continue
        st = model_style(arch)
        ax_right.plot(epochs, losses, label=label, color=st["color"], linestyle=ls, linewidth=lw, alpha=alpha)

    ax_right.set_yscale("log")
    ax_right.set_title(f"Криві навчання по епохах (глибина {min_d} vs {max_d})")
    ax_right.set_xlabel("Епоха")
    ax_right.set_ylabel("Train Loss (MSE, log-шкала ↓)")
    ax_right.legend(loc="upper right", frameon=True)

    _finalize_fig(fig, out_dir / "figures/01_exp1_degradation_and_curves.png", is_mock)
    return True


def plot_exp1_psnr_and_2x2(runs: list[Exp1Run], out_dir: Path, is_mock: bool) -> bool:
    if not runs:
        return False

    fig = plt.figure(figsize=(13.6, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.22, top=0.83, bottom=0.13)
    ax_left = fig.add_subplot(gs[0, 0])
    ax_mat = fig.add_subplot(gs[0, 1])
    fig.suptitle(
        "Exp 1 — Тестова якість (CBSD68, σ = 25) та факторний дизайн 2×2",
        fontsize=15,
        fontweight="bold",
        y=0.96,
    )

    depths_all = sorted({r.depth for r in runs})
    by_arch_depth: dict[tuple[str, int], list[Exp1Run]] = defaultdict(list)
    for r in runs:
        by_arch_depth[(r.arch, r.depth)].append(r)

    for arch in EXP1_ARCH_ORDER:
        st = model_style(arch)
        xs, ys, yerrs = [], [], []
        for d in depths_all:
            vals = [g.cbsd68_psnr for g in by_arch_depth.get((arch, d), []) if g.cbsd68_psnr is not None]
            if vals:
                m, sd = _mean_std(vals)
                xs.append(d)
                ys.append(m)
                yerrs.append(sd)
        if not xs:
            continue
        ax_left.errorbar(
            xs, ys, yerr=(yerrs if any(e > 0 for e in yerrs) else None),
            label=st["label"], color=st["color"], marker=st["marker"],
            linewidth=2.5, markersize=7.5, capsize=4,
        )

    ax_left.set_title("Тестовий PSNR на CBSD68 (σ = 25)")
    ax_left.set_xlabel("Глибина мережі (шарів)")
    ax_left.set_ylabel("PSNR (dB ↑)")
    ax_left.set_xticks(depths_all)
    ax_left.legend(loc="lower right", frameon=True)

    # Right: 2x2 factorial matrix at max depth
    max_d = max(depths_all)
    ax_mat.set_axis_off()
    ax_mat.set_xlim(0, 1)
    ax_mat.set_ylim(0, 1)
    ax_mat.set_title(f"Матриця 2×2 при однаковій кількості параметрів (Depth = {max_d})", pad=14)

    # Column and row headers
    ax_mat.text(0.375, 0.94, "Без локальних skip-ів", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEXT_MUTED)
    ax_mat.text(0.785, 0.94, "З локальними skip-ами", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEXT_MUTED)
    ax_mat.text(0.08, 0.69, "Пряме\nF(y)", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEXT_MUTED)
    ax_mat.text(0.08, 0.25, "Глобальний\ny − R(y)", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEXT_MUTED)

    cells = [
        ("plain", 0.19, 0.50),
        ("resnetlocal", 0.60, 0.50),
        ("dncnn", 0.19, 0.06),
        ("resnet", 0.60, 0.06),
    ]
    for arch, x0, y0 in cells:
        st = model_style(arch)
        group = [r for r in by_arch_depth.get((arch, max_d), []) if r.seed == 42] or by_arch_depth.get((arch, max_d), [])
        run = group[0] if group else None
        card = patches.FancyBboxPatch(
            (x0, y0), 0.37, 0.37,
            boxstyle="round,pad=0.015,rounding_size=0.03",
            facecolor=BG_CARD, edgecolor=st["color"], linewidth=2.2,
        )
        ax_mat.add_patch(card)
        ax_mat.text(x0 + 0.185, y0 + 0.30, st["label"], ha="center", va="center", fontsize=12, fontweight="bold", color=st["color"])
        if run is None:
            ax_mat.text(x0 + 0.185, y0 + 0.16, "Немає даних", ha="center", va="center", fontsize=10, color=TEXT_MUTED)
        elif run.diverged:
            ax_mat.text(x0 + 0.185, y0 + 0.17, "DIVERGED (NaN)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#FCA5A5")
            ax_mat.text(x0 + 0.185, y0 + 0.07, f"Params: {run.params_m:.2f}M", ha="center", va="center", fontsize=9.5, color=TEXT_MUTED)
        else:
            psnr_str = f"{run.cbsd68_psnr:.2f} dB" if run.cbsd68_psnr is not None else "—"
            loss_str = f"{run.final_train_loss:.5f}" if run.final_train_loss is not None else "—"
            ax_mat.text(x0 + 0.185, y0 + 0.20, f"CBSD68: {psnr_str}", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY)
            ax_mat.text(x0 + 0.185, y0 + 0.12, f"Train Loss: {loss_str}", ha="center", va="center", fontsize=9.5, color=TEXT_MUTED)
            ax_mat.text(x0 + 0.185, y0 + 0.05, f"Params: {run.params_m:.2f}M", ha="center", va="center", fontsize=9, color=TEXT_MUTED)

    _finalize_fig(fig, out_dir / "figures/02_exp1_psnr_and_2x2_matrix.png", is_mock)
    return True


def plot_exp1_gradient_norms(runs: list[Exp1Run], out_dir: Path, is_mock: bool) -> bool:
    seed42 = {(r.arch, r.depth): r for r in runs if r.seed == 42 and r.grad_norms}
    if not seed42:
        return False
    max_d = max(d for _, d in seed42)

    fig, ax = plt.subplots(figsize=(11.5, 5.1))
    fig.subplots_adjust(top=0.84, bottom=0.14)
    fig.suptitle(
        f"Exp 1 — L2-норми градієнтів по шарах (Depth = {max_d}): перевірка тези He et al.",
        fontsize=14.5,
        fontweight="bold",
        y=0.96,
    )

    def _finite_recs(run: Exp1Run) -> list[dict[str, Any]]:
        out = []
        for rec in run.grad_norms:
            vals = list((rec.get("per_layer_mean_l2_norm") or {}).values())
            if vals and all(v is not None and math.isfinite(float(v)) for v in vals):
                out.append(rec)
        return out

    # Compare all models over the SAME epochs. A diverged run stops early and its last epochs show the
    # blow-up itself, so the window ends at the last epoch every compared run still had finite gradients.
    finite = {
        arch: _finite_recs(seed42[(arch, max_d)])
        for arch in ("plain", "resnetlocal", "dncnn", "resnet")
        if (arch, max_d) in seed42
    }
    finite = {a: recs for a, recs in finite.items() if recs}
    if not finite:
        plt.close(fig)
        return False
    common_last = min(int(recs[-1]["epoch"]) for recs in finite.values())
    any_diverged = any(seed42[(a, max_d)].diverged for a in finite)
    if any_diverged:
        # Stay a few epochs before the blow-up of the diverged run.
        common_last = max(1, common_last - 2)
    window_first = max(1, common_last - 4)

    plotted = 0
    for arch in ("plain", "resnetlocal", "dncnn", "resnet"):
        recs_all = finite.get(arch)
        if not recs_all:
            continue
        run = seed42[(arch, max_d)]
        st = model_style(arch)
        tail_recs = [r for r in recs_all if window_first <= int(r["epoch"]) <= common_last] or recs_all[:1]
        layer_names = list((tail_recs[0].get("per_layer_mean_l2_norm") or {}).keys())
        if not layer_names:
            continue
        indices = np.arange(1, len(layer_names) + 1)
        mean_vals = [
            float(np.mean([rec["per_layer_mean_l2_norm"][ln] for rec in tail_recs if ln in rec.get("per_layer_mean_l2_norm", {})]))
            for ln in layer_names
        ]
        ratio = mean_vals[0] / max(mean_vals[-1], 1e-12)
        ax.plot(
            indices, mean_vals,
            label=f"{st['label']}-{max_d} (шар 1 / шар {len(indices)} = {ratio:.2g}×)",
            color=st["color"], linewidth=2.4, linestyle=st["linestyle"], alpha=0.95,
        )
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return False

    ax.set_yscale("log")
    epoch_txt = f"епоха {common_last}" if window_first == common_last else f"епохи {window_first}–{common_last}"
    ax.set_title(
        r"Середня L2-норма градієнта $\|\nabla_W \mathcal{L}\|_2$ по згорткових шарах"
        f" ({epoch_txt}, однаково для всіх)"
    )
    ax.set_xlabel(f"Індекс згорткового шару (1 = вхідний шар → {max_d} = вихідний шар)")
    ax.set_ylabel("L2-норма градієнта (log-шкала)")
    ax.legend(loc="best", frameon=True)

    _finalize_fig(
        fig,
        out_dir / "figures/03_exp1_gradient_norms.png",
        is_mock,
        footer_note="Норми до кліпінгу (clip = 1.0 однаковий для всіх); середнє по кроках епохи",
    )
    return True


def plot_exp3_loss_ablation(
    reports: dict[tuple[str, str, str], dict[str, Any]], out_dir: Path, is_mock: bool
) -> bool:
    loss_runs = [
        ("mse", "exp1_resnet18_s25"),
        ("charbonnier", "exp3_resnet18_charbonnier"),
        ("l1ssim", "exp3_resnet18_l1ssim"),
    ]
    datasets = ("CBSD68", "Kodak24")
    available = any((run_name, ds, "s25") in reports for _, run_name in loss_runs for ds in datasets)
    if not available:
        return False

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9))
    fig.subplots_adjust(wspace=0.28, top=0.80, bottom=0.16)
    fig.suptitle(
        "Exp 3 — Абляція функцій втрат на ResNet-18 (σ = 25)",
        fontsize=14.5,
        fontweight="bold",
        y=0.96,
    )

    metrics = [
        ("psnr_db", "PSNR (dB ↑)", "{:.2f}"),
        ("ssim", "SSIM ↑", "{:.4f}"),
        ("lpips", "LPIPS ↓ (краще менше)", "{:.4f}"),
    ]
    x = np.arange(len(datasets))
    width = 0.24

    for ax, (m_key, m_title, fmt) in zip(axes, metrics):
        all_vals: list[float] = []
        for idx, (loss_key, run_name) in enumerate(loss_runs):
            st = LOSS_SPECS[loss_key]
            vals = []
            for ds in datasets:
                rep = reports.get((run_name, ds, "s25"))
                v = (rep or {}).get("summary", {}).get(m_key)
                vals.append(float(v) if v is not None else float("nan"))
            valid = [v for v in vals if math.isfinite(v)]
            all_vals.extend(valid)
            xpos = x + (idx - 1) * width
            ax.scatter(
                xpos, vals, s=120, marker=st["marker"], color=st["color"],
                edgecolor=BG_FIG, linewidth=1.2, label=st["label"], zorder=4,
            )
            for xp, v in zip(xpos, vals):
                if math.isfinite(v):
                    ax.annotate(
                        fmt.format(v), (xp, v), textcoords="offset points", xytext=(0, 10),
                        ha="center", va="bottom", fontsize=8.3, color=st["color"],
                        fontweight="bold", zorder=5,
                    )
        if all_vals:
            lo, hi = min(all_vals), max(all_vals)
            span = max(hi - lo, 1e-4)
            ax.set_ylim(lo - 0.35 * span, hi + 0.35 * span)
        ax.set_title(m_title)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets)
        ax.set_xlim(-0.5, len(datasets) - 0.5)
        ax.grid(axis="x", visible=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 0.01), frameon=True)
    _finalize_fig(fig, out_dir / "figures/04_exp3_loss_ablation.png", is_mock)
    return True


def _exp2_label(key: str) -> str:
    """Plain/DnCNN/ResNet in Exp 2 are the depth-18 variants."""
    st = model_style(key)
    return f"{st['label']}-18" if key.endswith("18") else st["label"]


def plot_exp2_architectures(
    reports: dict[tuple[str, str, str], dict[str, Any]], out_dir: Path, is_mock: bool
) -> bool:
    datasets = ("CBSD68", "Kodak24", "Urban100")
    sigmas = (15, 25, 50)
    model_runs = [
        ("bm3d", "bm3d"),
        ("plain18", "exp2_plain18_blind"),
        ("dncnn18", "exp2_dncnn18_blind"),
        ("resnet18", "exp2_resnet18_blind"),
        ("resunet", "exp2_resunet_blind"),
        ("nafnet", "exp2_nafnet_blind"),
    ]
    has_any = any((rn, ds, f"s{s}") in reports for _, rn in model_runs for ds in datasets for s in sigmas)
    if not has_any:
        return False

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.1), sharey=True)
    fig.subplots_adjust(wspace=0.12, top=0.80, bottom=0.18)
    fig.suptitle(
        r"Exp 2 — Битва архітектур у сліпому денойзингу ($\sigma_{\mathrm{train}} \in [5, 55]$, MSE)",
        fontsize=15,
        fontweight="bold",
        y=0.96,
    )

    for ax, ds in zip(axes, datasets):
        for arch_key, run_name in model_runs:
            st = model_style(arch_key)
            xs, ys = [], []
            for s in sigmas:
                rep = reports.get((run_name, ds, f"s{s}"))
                val = (rep or {}).get("summary", {}).get("psnr_db")
                if val is not None:
                    xs.append(s)
                    ys.append(float(val))
            if xs:
                ax.plot(
                    xs, ys, label=_exp2_label(arch_key), color=st["color"],
                    linestyle=st["linestyle"], marker=st["marker"],
                    linewidth=2.4, markersize=7.5,
                )
        ax.set_title(ds)
        ax.set_xlabel("Рівень шуму σ")
        ax.set_xticks(list(sigmas))
        ax.set_xlim(11, 54)

    axes[0].set_ylabel("PSNR (dB ↑)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 0.03), frameon=True)

    _finalize_fig(fig, out_dir / "figures/05_exp2_blind_architectures.png", is_mock)
    return True


def _pick_detail_roi(clean_img: np.ndarray, crop_size: int = 64) -> tuple[int, int, int, int]:
    """Pick a high-detail (high local gradient energy) square ROI deterministically."""
    h, w = clean_img.shape[:2]
    size = min(crop_size, h, w)
    gray = clean_img.astype(np.float32).mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy
    best_score = -1.0
    best_box = ((h - size) // 2, (w - size) // 2, size, size)
    stride = max(8, size // 4)
    for top in range(0, max(1, h - size + 1), stride):
        for left in range(0, max(1, w - size + 1), stride):
            score = float(grad[top : top + size, left : left + size].mean())
            if score > best_score:
                best_score = score
                best_box = (top, left, size, size)
    return best_box


def plot_exp2_visual_lab(bundle: BundleReader, out_dir: Path, is_mock: bool) -> bool:
    index = bundle.read_json("results/visuals/index.json")
    if not isinstance(index, list):
        return False
    candidates = [e for e in index if e.get("group") == "exp2_synthetic" and e.get("has_clean")]
    if not candidates:
        return False

    # Prefer CBSD68_s25 or Urban100_s25 for crisp detail visualization
    chosen = next((c for c in candidates if "Urban100_s25" in c.get("set", "")), None)
    if chosen is None:
        chosen = next((c for c in candidates if "CBSD68_s25" in c.get("set", "")), candidates[0])

    rel_dir = f"results/visuals/{str(chosen['dir']).replace(chr(92), '/')}"
    clean = bundle.read_image(f"{rel_dir}/clean.png")
    noisy = bundle.read_image(f"{rel_dir}/noisy.png")
    metrics = bundle.read_json(f"{rel_dir}/metrics.json") or {}
    top, left, size, _ = _pick_detail_roi(clean, crop_size=min(72, clean.shape[0] // 2 or 64))

    ordered_cols: list[tuple[str, str, str, Optional[str]]] = [("noisy", "Noisy", "#9CA3AF", None)]
    for run in (
        "bm3d",
        "exp2_plain18_blind",
        "exp2_dncnn18_blind",
        "exp2_resnet18_blind",
        "exp2_resunet_blind",
        "exp2_nafnet_blind",
    ):
        if bundle.exists(f"{rel_dir}/{run}.png"):
            key = run.replace("exp2_", "").replace("_blind", "")
            st = model_style(key)
            ordered_cols.append((run, _exp2_label(key), st["color"], run))
    ordered_cols.append(("clean", "Clean (GT)", TEXT_PRIMARY, None))

    ncols = len(ordered_cols)
    fig, axes = plt.subplots(3, ncols, figsize=(2.15 * ncols, 6.7))
    fig.subplots_adjust(wspace=0.08, hspace=0.22, top=0.84, bottom=0.06, left=0.06, right=0.98)
    fig.suptitle(
        f"Exp 2 — Візуальна лабораторія ({chosen['set']} / {chosen['image']}, 4× zoom-in)",
        fontsize=14.5,
        fontweight="bold",
        y=0.96,
    )

    row_labels = ["Відновлений кроп\n(4× zoom)", "Передбачений шум\nR(y) = y − x̂", "Карта похибки\n|x̂ − x| (×5)"]
    for r_idx, r_lbl in enumerate(row_labels):
        axes[r_idx, 0].set_ylabel(r_lbl, fontsize=9.5, fontweight="bold", color=TEXT_PRIMARY, labelpad=8)

    for c_idx, (file_stem, title, accent, run_id) in enumerate(ordered_cols):
        img = clean if file_stem == "clean" else (noisy if file_stem == "noisy" else bundle.read_image(f"{rel_dir}/{file_stem}.png"))
        crop_rgb = img[top : top + size, left : left + size]

        ax0 = axes[0, c_idx]
        ax0.imshow(crop_rgb)
        for sp in ax0.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(accent)
            sp.set_linewidth(2.0)
            if file_stem == "clean":
                sp.set_linestyle((0, (4, 2)))
        m = metrics.get(file_stem, {})
        sub = f"{m['psnr_db']:.2f} dB" if "psnr_db" in m else ("еталон" if file_stem == "clean" else "")
        ax0.set_title(f"{title}\n{sub}" if sub else title, fontsize=9.5, color=accent, pad=6)

        ax1 = axes[1, c_idx]
        if run_id is not None and bundle.exists(f"{rel_dir}/{run_id}_noise.npy"):
            nmap = bundle.read_npy(f"{rel_dir}/{run_id}_noise.npy").astype(np.float32)
            ncrop = np.clip(0.5 + nmap[top : top + size, left : left + size] * 2.5, 0.0, 1.0)
            ax1.imshow(ncrop)
        elif file_stem == "noisy":
            true_n = noisy.astype(np.float32) / 255.0 - clean.astype(np.float32) / 255.0
            ax1.imshow(np.clip(0.5 + true_n[top : top + size, left : left + size] * 2.5, 0.0, 1.0))
        else:
            ax1.set_facecolor(BG_FIG)
            ax1.text(0.5, 0.5, "—", ha="center", va="center", color=TEXT_MUTED, transform=ax1.transAxes)

        ax2 = axes[2, c_idx]
        if run_id is not None and bundle.exists(f"{rel_dir}/{run_id}_err.npy"):
            emap = bundle.read_npy(f"{rel_dir}/{run_id}_err.npy").astype(np.float32)
            ecrop = np.clip(emap[top : top + size, left : left + size].mean(axis=2), 0.0, 0.16)
            ax2.imshow(ecrop, cmap="inferno", vmin=0.0, vmax=0.16)
        elif file_stem == "noisy":
            raw_err = np.abs(noisy.astype(np.float32) / 255.0 - clean.astype(np.float32) / 255.0)
            ax2.imshow(np.clip(raw_err[top : top + size, left : left + size].mean(axis=2), 0.0, 0.16), cmap="inferno", vmin=0.0, vmax=0.16)
        else:
            ax2.set_facecolor(BG_FIG)
            ax2.text(0.5, 0.5, "0.00", ha="center", va="center", color=TEXT_MUTED, transform=ax2.transAxes)

        for r_idx in range(3):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    _finalize_fig(fig, out_dir / "figures/06_exp2_visual_lab_grid.png", is_mock)
    return True


def plot_exp4_sidd_domain_gap(
    reports: dict[tuple[str, str, str], dict[str, Any]], out_dir: Path, is_mock: bool
) -> bool:
    ds_tag = "SIDD_Small-val"
    has_any = any((f"exp4_zeroshot_{k}", ds_tag, "paired") in reports or (f"exp4_finetune_{k}", ds_tag, "paired") in reports for k in EXP4_MODEL_ORDER)
    if not has_any:
        return False

    fig, (ax_psnr, ax_ssim) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    fig.subplots_adjust(wspace=0.22, top=0.80, bottom=0.18)
    fig.suptitle(
        "Exp 4 — Доменний розрив (SIDD-Small val): Zero-shot AWGN vs Fine-tuning на реальному шумі",
        fontsize=14.2,
        fontweight="bold",
        y=0.96,
    )

    x = np.arange(len(EXP4_MODEL_ORDER))
    width = 0.35
    bm3d_rep = reports.get(("bm3d", ds_tag, "paired"))

    for ax, metric_key, title, fmt in (
        (ax_psnr, "psnr_db", "PSNR на реальних парах SIDD (dB ↑)", "{:.2f}"),
        (ax_ssim, "ssim", "SSIM на реальних парах SIDD (↑)", "{:.3f}"),
    ):
        zs_vals, ft_vals, colors, labels = [], [], [], []
        for k in EXP4_MODEL_ORDER:
            st = model_style(k)
            zs = (reports.get((f"exp4_zeroshot_{k}", ds_tag, "paired")) or {}).get("summary", {}).get(metric_key)
            ft = (reports.get((f"exp4_finetune_{k}", ds_tag, "paired")) or {}).get("summary", {}).get(metric_key)
            zs_vals.append(float(zs) if zs is not None else float("nan"))
            ft_vals.append(float(ft) if ft is not None else float("nan"))
            colors.append(st["color"])
            labels.append(st["label"].replace("Denoiser", ""))

        for idx, (zv, fv, c) in enumerate(zip(zs_vals, ft_vals, colors)):
            if math.isfinite(zv):
                ax.scatter([idx], [zv], s=110, facecolor=BG_AX, edgecolor=c, linewidth=2.2, zorder=5)
                ax.annotate(fmt.format(zv), (idx, zv), textcoords="offset points", xytext=(0, -15),
                            ha="center", fontsize=8.4, color=TEXT_MUTED)
            if math.isfinite(fv):
                ax.scatter([idx], [fv], s=130, color=c, edgecolor=BG_FIG, linewidth=1.2, zorder=6)
                ax.annotate(fmt.format(fv), (idx, fv), textcoords="offset points", xytext=(0, 9),
                            ha="center", fontsize=8.8, color=c, fontweight="bold")
            if math.isfinite(zv) and math.isfinite(fv):
                ax.annotate("", xy=(idx, fv), xytext=(idx, zv),
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, alpha=0.8, shrinkA=7, shrinkB=8), zorder=4)
                delta = fv - zv
                ax.annotate(
                    (f"{delta:+.1f} dB" if metric_key == "psnr_db" else f"{delta:+.2f}"),
                    (idx, (zv + fv) / 2), textcoords="offset points", xytext=(9, 0),
                    ha="left", va="center", fontsize=8.2, color=TEXT_PRIMARY, fontweight="bold",
                )

        bm3d_v = (bm3d_rep or {}).get("summary", {}).get(metric_key)
        if bm3d_v is not None:
            ax.axhline(float(bm3d_v), color=model_style("bm3d")["color"], linestyle="--", linewidth=1.6, label=f"BM3D ({fmt.format(float(bm3d_v))})")

        valid_all = [v for v in zs_vals + ft_vals + ([float(bm3d_v)] if bm3d_v is not None else []) if math.isfinite(v)]
        if valid_all:
            lo, hi = min(valid_all), max(valid_all)
            span = max(hi - lo, 0.05)
            ax.set_ylim(lo - 0.18 * span, hi + 0.15 * span)

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xlim(-0.6, len(x) - 0.4)
        ax.set_xticklabels(labels, rotation=10)
        ax.grid(axis="x", visible=False)
        legend_handles = [
            plt.Line2D([0], [0], marker="o", linestyle="none", markersize=9, markerfacecolor=BG_AX,
                       markeredgecolor="#9CA3AF", markeredgewidth=2.0, label="Zero-shot (DIV2K → SIDD)"),
            plt.Line2D([0], [0], marker="o", linestyle="none", markersize=9, color="#9CA3AF",
                       label="Fine-tuned (SIDD-train → val)"),
        ]
        if bm3d_v is not None:
            legend_handles.append(
                plt.Line2D([0], [0], color=model_style("bm3d")["color"], linestyle="--", linewidth=1.6, label=f"BM3D ({fmt.format(float(bm3d_v))})")
            )
        if ax is ax_psnr:
            fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles),
                       bbox_to_anchor=(0.5, 0.01), frameon=True, fontsize=9)

    _finalize_fig(fig, out_dir / "figures/07_exp4_sidd_domain_gap.png", is_mock)
    return True


def plot_exp5_pareto(
    reports: dict[tuple[str, str, str], dict[str, Any]], out_dir: Path, is_mock: bool
) -> bool:
    points: list[dict[str, Any]] = []
    for key in ("plain18", "dncnn18", "resnet18", "resunet", "nafnet"):
        rep = reports.get((f"exp5_{key}", "CBSD68", "s25")) or reports.get((f"exp2_{key}_blind", "CBSD68", "s25"))
        if rep is None:
            continue
        s = rep.get("summary") or {}
        if s.get("latency_1080p_ms") is None or s.get("psnr_db") is None:
            continue
        st = model_style(key)
        points.append(
            {
                "key": key,
                "label": st["label"],
                "color": st["color"],
                "lat": float(s["latency_1080p_ms"]),
                "psnr": float(s["psnr_db"]),
                "params": float(s.get("params_millions") or 0.5),
                "gflops": s.get("gflops"),
            }
        )
    if not points:
        return False

    fig, ax = plt.subplots(figsize=(11.8, 5.4))
    fig.subplots_adjust(top=0.84, bottom=0.14)
    fig.suptitle(
        "Exp 5 — Інженерний компроміс: Якість (CBSD68, σ = 25) vs Швидкість 1080p (L4, bf16)",
        fontsize=14.5,
        fontweight="bold",
        y=0.96,
    )

    # Setup axes limits & clean ticks BEFORE placing smart non-overlapping labels
    ax.set_xscale("log")
    lats = [p["lat"] for p in points]
    psnrs = [p["psnr"] for p in points]
    # Always keep the 30 FPS line (33.3 ms) in view: whether any model is real-time is part of the message.
    x_min = min(min(lats) * 0.68, 25.0)
    x_max = max(max(lats) * 1.6, 52.0)
    y_min = min(psnrs) - 0.65
    y_max = max(psnrs) + 0.65
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    tick_candidates = [t for t in (8, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 400, 600, 1000) if x_min <= t <= x_max]
    if tick_candidates:
        ax.set_xticks(tick_candidates)
        ax.set_xticklabels([str(t) for t in tick_candidates])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())

    # Pareto frontier (non-dominated in min latency, max PSNR)
    pts_sorted = sorted(points, key=lambda p: p["lat"])
    pareto_pts: list[dict[str, Any]] = []
    best_psnr = float("-inf")
    for p in pts_sorted:
        if p["psnr"] > best_psnr:
            pareto_pts.append(p)
            best_psnr = p["psnr"]
    if len(pareto_pts) >= 2:
        ax.plot(
            [p["lat"] for p in pareto_pts],
            [p["psnr"] for p in pareto_pts],
            linestyle="--", color="#94A3B8", linewidth=1.6, alpha=0.8, label="Фронт Парето", zorder=2,
        )

    # Plot bubbles
    for p in points:
        bubble = 120 + 280 * math.sqrt(max(p["params"], 0.05))
        ax.scatter([p["lat"]], [p["psnr"]], s=bubble, color=p["color"], edgecolor=BG_FIG, linewidth=1.6, alpha=0.92, zorder=5)

    ax.axvline(33.3, color="#22C55E", linestyle=":", linewidth=1.6, label="Поріг 30 FPS (33.3 мс)")
    bm3d_rep = reports.get(("bm3d", "CBSD68", "s25"))
    if bm3d_rep is not None:
        bs = bm3d_rep.get("summary") or {}
        if bs.get("psnr_db") is not None:
            ax.axhline(float(bs["psnr_db"]), color=model_style("bm3d")["color"], linestyle="--", linewidth=1.5, alpha=0.75, label=f"BM3D PSNR ({bs['psnr_db']:.2f} dB)")
            if bs.get("latency_1080p_ms") is not None:
                ax.text(
                    0.985, 0.06,
                    f"BM3D (CPU): {bs['psnr_db']:.2f} dB | {bs['latency_1080p_ms']/1000:.1f} с/кадр (поза межами шкали)",
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=9, color=model_style("bm3d")["color"],
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_CARD, edgecolor=BORDER_COLOR),
                )

    # Smart greedy non-overlapping label placement in display-pixel coordinates
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer)
    placed_boxes: list[Any] = []
    # Reserve bubble hitboxes so labels don't overlap any scatter circle
    bubble_boxes = []
    for p in points:
        px, py = ax.transData.transform((p["lat"], p["psnr"]))
        rad = 10 + 9 * math.sqrt(max(p["params"], 0.05))
        bubble_boxes.append(matplotlib.transforms.Bbox.from_bounds(px - rad, py - rad, 2 * rad, 2 * rad))

    candidate_offsets = [
        (16, 14), (16, -24), (-16, 14), (-16, -24),
        (24, 34), (24, -40), (-24, 34), (-24, -40),
        (38, 0), (-38, 0), (0, 42), (0, -48),
        (48, 28), (48, -34), (-48, 28), (-48, -34),
    ]
    for p in sorted(points, key=lambda item: -item["psnr"]):
        gf_txt = f", {p['gflops']:.1f} GFLOPs" if p["gflops"] is not None else ""
        label_str = f"{p['label']}\n{p['psnr']:.2f} dB | {p['lat']:.1f} мс ({p['params']:.2f}M{gf_txt})"
        best_ann = None
        best_score = float("inf")
        best_bbox = None
        for dx, dy in candidate_offsets:
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
            ann = ax.annotate(
                label_str,
                (p["lat"], p["psnr"]),
                textcoords="offset points", xytext=(dx, dy),
                ha=ha, va=va, fontsize=8.6, color=p["color"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_CARD, edgecolor=BORDER_COLOR, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color=p["color"], lw=1.0, alpha=0.75, shrinkA=0, shrinkB=6),
                zorder=6,
            )
            fig.canvas.draw()
            bbox = ann.get_window_extent(renderer).padded(4)
            overlap_area = 0.0
            for prev in placed_boxes + bubble_boxes:
                inter = matplotlib.transforms.Bbox.intersection(bbox, prev)
                if inter is not None:
                    overlap_area += inter.width * inter.height
            out_penalty = 0.0
            if bbox.x0 < ax_bbox.x0 + 4 or bbox.x1 > ax_bbox.x1 - 4 or bbox.y0 < ax_bbox.y0 + 4 or bbox.y1 > ax_bbox.y1 - 4:
                out_penalty = 1e6
            score = overlap_area * 100.0 + out_penalty + (abs(dx) + abs(dy)) * 0.05
            if score < best_score:
                best_score = score
                best_bbox = bbox
                if best_ann is not None:
                    best_ann.remove()
                best_ann = ann
            else:
                ann.remove()
            if overlap_area == 0.0 and out_penalty == 0.0:
                break
        if best_bbox is not None:
            placed_boxes.append(best_bbox)

    ax.set_title("Площа кола пропорційна Params (M) • Краще = вище та лівіше")
    ax.set_xlabel("Latency на кадр 1920×1080 (мс, log-шкала ↓)")
    ax.set_ylabel("CBSD68 PSNR при σ = 25 (dB ↑)")
    ax.legend(loc="lower left", frameon=True)

    _finalize_fig(fig, out_dir / "figures/08_exp5_pareto_speed_quality.png", is_mock)
    return True


def plot_phone_night_demo(bundle: BundleReader, out_dir: Path, is_mock: bool, variant: str = "real") -> bool:
    """Own-photo demo with the blind Exp 2 models (Exp 4 / SIDD fine-tunes were dropped).

    variant="real": the photo as-is (real camera noise, no ground truth).
    variant="synthetic": the photo + AWGN from `export_visuals.py --phone-sigma` (photo = ground truth).
    """
    index = bundle.read_json("results/visuals/index.json")
    if not isinstance(index, list):
        return False
    phone_items = [
        e for e in index
        if e.get("group") == "phone" and str(e.get("set", "")).endswith("_real") == (variant == "real")
    ]
    if not phone_items:
        return False

    chosen = phone_items[0]
    rel_dir = f"results/visuals/{str(chosen['dir']).replace(chr(92), '/')}"
    noisy = bundle.read_image(f"{rel_dir}/noisy.png")
    top, left, size, _ = _pick_detail_roi(noisy, crop_size=min(96, noisy.shape[0] // 2 or 64))

    metrics = bundle.read_json(f"{rel_dir}/metrics.json") or {}

    def _psnr_txt(stem: str) -> str:
        m = metrics.get(stem) or {}
        return f"\n{m['psnr_db']:.2f} dB" if "psnr_db" in m else ""

    panels: list[tuple[str, str, str, np.ndarray]] = []
    noisy_title = "Оригінал (реальний шум)" if variant == "real" else f"З шумом σ = {chosen['set'].rsplit('_s', 1)[-1]}"
    panels.append((noisy_title + _psnr_txt("noisy"), "#9CA3AF", "noisy", noisy[top : top + size, left : left + size]))
    for run, key in (("bm3d", "bm3d"), ("exp2_dncnn18_blind", "dncnn18"), ("exp2_nafnet_blind", "nafnet")):
        if bundle.exists(f"{rel_dir}/{run}.png"):
            st = model_style(key)
            img = bundle.read_image(f"{rel_dir}/{run}.png")
            if key == "bm3d":
                label = "BM3D (σ оцінено)" if variant == "real" else "BM3D (σ відоме)"
            else:
                label = _exp2_label(key)
            panels.append((label + _psnr_txt(run), st["color"], run, img[top : top + size, left : left + size]))
    if variant != "real" and bundle.exists(f"{rel_dir}/clean.png"):
        clean_img = bundle.read_image(f"{rel_dir}/clean.png")
        panels.append(("Фото без шуму (еталон)", TEXT_PRIMARY, "clean", clean_img[top : top + size, left : left + size]))

    # NAFNet removed noise map R(y) if available
    noise_panel: Optional[np.ndarray] = None
    if variant == "real" and bundle.exists(f"{rel_dir}/exp2_nafnet_blind_noise.npy"):
        nmap = bundle.read_npy(f"{rel_dir}/exp2_nafnet_blind_noise.npy").astype(np.float32)
        noise_panel = np.clip(0.5 + nmap[top : top + size, left : left + size] * 3.0, 0.0, 1.0)

    total_cols = 1 + len(panels) + (1 if noise_panel is not None else 0)
    fig, axes = plt.subplots(1, total_cols, figsize=(2.75 * total_cols, 4.1))
    fig.subplots_adjust(wspace=0.10, top=0.80, bottom=0.08, left=0.02, right=0.98)
    fig.suptitle(
        (f"Демо на власному фото, реальний шум камери ({chosen['image']})" if variant == "real"
         else f"Демо на власному фото + синтетичний шум ({chosen['image']})"),
        fontsize=14,
        fontweight="bold",
        y=0.95,
    )

    # Column 0: full frame with ROI rectangle
    ax_full = axes[0]
    ax_full.imshow(noisy)
    rect = patches.Rectangle((left, top), size, size, linewidth=2.0, edgecolor=TEXT_PRIMARY, facecolor="none", linestyle="--")
    ax_full.add_patch(rect)
    ax_full.set_title("Повний кадр + ROI", fontsize=10, color=TEXT_PRIMARY)
    ax_full.set_xticks([])
    ax_full.set_yticks([])

    for idx, (title, color, _, crop) in enumerate(panels, start=1):
        ax = axes[idx]
        ax.imshow(crop)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(color)
            sp.set_linewidth(2.0)
        ax.set_title(title, fontsize=10, color=color, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    if noise_panel is not None:
        ax_n = axes[-1]
        ax_n.imshow(noise_panel)
        ax_n.set_title("Видалений шум R(y), NAFNet", fontsize=10, color=model_style("nafnet")["color"], fontweight="bold")
        ax_n.set_xticks([])
        ax_n.set_yticks([])

    name = "09_demo_photo_real" if variant == "real" else "09b_demo_photo_synthetic"
    _finalize_fig(fig, out_dir / f"figures/{name}.png", is_mock)
    return True


# --------------------------------------------------------------------------- Tables & Report
def build_tables_and_report(
    exp1_runs: list[Exp1Run],
    reports: dict[tuple[str, str, str], dict[str, Any]],
    out_dir: Path,
    is_mock: bool,
) -> Path:
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    sections: list[str] = ["# Зведені таблиці експериментів — ResNet Image Denoising\n"]
    if is_mock:
        sections.append("> **Примітка:** таблиці згенеровано на **мокових даних** для перевірки формату перед прогоном на L4.\n")

    # Exp 1 table
    if exp1_runs:
        rows1 = []
        for r in sorted(exp1_runs, key=lambda x: (x.depth, EXP1_ARCH_ORDER.index(x.arch), x.seed)):
            rows1.append(
                {
                    "run": r.run_name,
                    "model": model_style(r.arch)["label"],
                    "depth": r.depth,
                    "seed": r.seed,
                    "params_M": f"{r.params_m:.3f}",
                    "diverged": r.diverged,
                    "final_train_loss": f"{r.final_train_loss:.6f}" if r.final_train_loss is not None else "NaN",
                    "best_val_psnr": f"{r.best_val_psnr:.2f}" if r.best_val_psnr is not None else "—",
                    "CBSD68_psnr": f"{r.cbsd68_psnr:.2f}" if r.cbsd68_psnr is not None else "—",
                    "Kodak24_psnr": f"{r.kodak24_psnr:.2f}" if r.kodak24_psnr is not None else "—",
                }
            )
        _save_csv(tables_dir / "exp1_table.csv", list(rows1[0].keys()), rows1)
        sections.append("## Exp 1 — Проблема деградації (DIV2K, σ = 25, MSE)\n")
        sections.append("| Запуск | Модель | Depth | Params (M) | Final Train Loss | Val PSNR | CBSD68 PSNR | Kodak24 PSNR |")
        sections.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for r in rows1:
            loss_txt = "**DIVERGED**" if r["diverged"] else r["final_train_loss"]
            sections.append(
                f"| `{r['run']}` | {r['model']} | {r['depth']} | {r['params_M']} | {loss_txt} | {r['best_val_psnr']} | {r['CBSD68_psnr']} | {r['Kodak24_psnr']} |"
            )
        sections.append("")

    # Exp 2 table
    exp2_models = [
        ("bm3d", "bm3d"),
        ("plain", "exp2_plain18_blind"),
        ("dncnn", "exp2_dncnn18_blind"),
        ("resnet", "exp2_resnet18_blind"),
        ("resunet", "exp2_resunet_blind"),
        ("nafnet", "exp2_nafnet_blind"),
    ]
    rows2 = []
    for arch, run_name in exp2_models:
        row: dict[str, Any] = {"model": model_style(arch)["label"]}
        for ds in ("CBSD68", "Kodak24", "Urban100"):
            for s in (15, 25, 50):
                rep = reports.get((run_name, ds, f"s{s}"))
                sm = (rep or {}).get("summary") or {}
                row[f"{ds}_s{s}_psnr"] = f"{sm['psnr_db']:.2f}" if sm.get("psnr_db") is not None else "—"
                row[f"{ds}_s{s}_ssim"] = f"{sm['ssim']:.4f}" if sm.get("ssim") is not None else "—"
        if any(v != "—" for k, v in row.items() if k != "model"):
            rows2.append(row)
    if rows2:
        _save_csv(tables_dir / "exp2_table.csv", list(rows2[0].keys()), rows2)
        sections.append("## Exp 2 — Битва архітектур у сліпому денойзингу (PSNR dB / SSIM)\n")
        sections.append("| Модель | CBSD68 σ=15 | CBSD68 σ=25 | CBSD68 σ=50 | Kodak24 σ=25 | Urban100 σ=25 |")
        sections.append("|---|---:|---:|---:|---:|---:|")
        for r in rows2:
            sections.append(
                f"| {r['model']} | {r['CBSD68_s15_psnr']} | {r['CBSD68_s25_psnr']} | {r['CBSD68_s50_psnr']} | {r['Kodak24_s25_psnr']} | {r['Urban100_s25_psnr']} |"
            )
        sections.append("")

    # Exp 3 table
    rows3 = []
    for lkey, run_name in (("mse", "exp1_resnet18_s25"), ("charbonnier", "exp3_resnet18_charbonnier"), ("l1ssim", "exp3_resnet18_l1ssim")):
        for ds in ("CBSD68", "Kodak24"):
            rep = reports.get((run_name, ds, "s25"))
            if rep is None:
                continue
            sm = rep["summary"]
            rows3.append(
                {
                    "loss": LOSS_SPECS[lkey]["label"],
                    "dataset": ds,
                    "psnr_db": f"{sm['psnr_db']:.2f}",
                    "ssim": f"{sm['ssim']:.4f}",
                    "lpips": f"{sm['lpips']:.4f}" if sm.get("lpips") is not None else "—",
                }
            )
    if rows3:
        _save_csv(tables_dir / "exp3_table.csv", list(rows3[0].keys()), rows3)
        sections.append("## Exp 3 — Абляція функцій втрат (ResNet-18, σ = 25)\n")
        sections.append("| Loss | Датасет | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |")
        sections.append("|---|---|---:|---:|---:|")
        for r in rows3:
            sections.append(f"| {r['loss']} | {r['dataset']} | {r['psnr_db']} | {r['ssim']} | {r['lpips']} |")
        sections.append("")

    # Exp 4 table
    rows4 = []
    for key in EXP4_MODEL_ORDER:
        zs = (reports.get((f"exp4_zeroshot_{key}", "SIDD_Small-val", "paired")) or {}).get("summary") or {}
        ft = (reports.get((f"exp4_finetune_{key}", "SIDD_Small-val", "paired")) or {}).get("summary") or {}
        if not zs and not ft:
            continue
        gain = (ft["psnr_db"] - zs["psnr_db"]) if ("psnr_db" in zs and "psnr_db" in ft) else None
        rows4.append(
            {
                "model": model_style(key)["label"],
                "zeroshot_psnr": f"{zs['psnr_db']:.2f}" if "psnr_db" in zs else "—",
                "zeroshot_ssim": f"{zs['ssim']:.4f}" if "ssim" in zs else "—",
                "finetune_psnr": f"{ft['psnr_db']:.2f}" if "psnr_db" in ft else "—",
                "finetune_ssim": f"{ft['ssim']:.4f}" if "ssim" in ft else "—",
                "psnr_gain_db": f"+{gain:.2f}" if gain is not None else "—",
            }
        )
    bm3d_sidd = (reports.get(("bm3d", "SIDD_Small-val", "paired")) or {}).get("summary") or {}
    if bm3d_sidd:
        rows4.insert(
            0,
            {
                "model": "BM3D (без навчання)",
                "zeroshot_psnr": f"{bm3d_sidd['psnr_db']:.2f}",
                "zeroshot_ssim": f"{bm3d_sidd['ssim']:.4f}",
                "finetune_psnr": "—",
                "finetune_ssim": "—",
                "psnr_gain_db": "—",
            },
        )
    if rows4:
        _save_csv(tables_dir / "exp4_table.csv", list(rows4[0].keys()), rows4)
        sections.append("## Exp 4 — Доменний розрив на реальному шумі (SIDD-Small val)\n")
        sections.append("| Модель | Zero-shot PSNR | Zero-shot SSIM | Fine-tune PSNR | Fine-tune SSIM | Приріст |")
        sections.append("|---|---:|---:|---:|---:|---:|")
        for r in rows4:
            sections.append(f"| {r['model']} | {r['zeroshot_psnr']} | {r['zeroshot_ssim']} | {r['finetune_psnr']} | {r['finetune_ssim']} | {r['psnr_gain_db']} |")
        sections.append("")

    # Exp 5 table
    rows5 = []
    for arch, run_name in (("bm3d", "bm3d"), ("plain", "exp5_plain18"), ("dncnn", "exp5_dncnn18"), ("resnet", "exp5_resnet18"), ("resunet", "exp5_resunet"), ("nafnet", "exp5_nafnet")):
        rep = reports.get((run_name, "CBSD68", "s25"))
        if rep is None and run_name.startswith("exp5_"):
            rep = reports.get((run_name.replace("exp5_", "exp2_") + "_blind", "CBSD68", "s25"))
        if rep is None:
            continue
        sm = rep["summary"]
        rows5.append(
            {
                "model": model_style(arch)["label"],
                "psnr_db": f"{sm['psnr_db']:.2f}",
                "params_M": f"{sm['params_millions']:.3f}",
                "gflops_256": f"{sm['gflops']:.2f}" if sm.get("gflops") is not None else "—",
                "latency_1080p_ms": f"{sm['latency_1080p_ms']:.2f}" if sm.get("latency_1080p_ms") is not None else "—",
            }
        )
    if rows5:
        _save_csv(tables_dir / "exp5_table.csv", list(rows5[0].keys()), rows5)
        sections.append("## Exp 5 — Інженерний компроміс (CBSD68, σ = 25, 1920×1080)\n")
        sections.append("| Модель | PSNR (dB) ↑ | Params (M) | GFLOPs (256×256) | Latency 1080p (мс) ↓ |")
        sections.append("|---|---:|---:|---:|---:|")
        for r in rows5:
            sections.append(f"| {r['model']} | {r['psnr_db']} | {r['params_M']} | {r['gflops_256']} | {r['latency_1080p_ms']} |")
        sections.append("")

    report_path = tables_dir / "analytics_report.md"
    report_path.write_text("\n".join(sections), encoding="utf-8")
    return report_path


# --------------------------------------------------------------------------- Mock Bundle Generator
def _make_night_architecture_scene(h: int = 192, w: int = 256) -> np.ndarray:
    """Synthesize a crisp night urban scene (gradient sky + illuminated building facade + street)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Night sky gradient
    img[:, :, 0] = 0.04 + 0.06 * (yy / h)
    img[:, :, 1] = 0.07 + 0.09 * (yy / h)
    img[:, :, 2] = 0.16 + 0.14 * (1.0 - yy / h)
    # Building silhouettes with sharp brick/window grids
    b1 = (xx >= 24) & (xx < 118) & (yy >= 34) & (yy < 168)
    b2 = (xx >= 132) & (xx < 236) & (yy >= 18) & (yy < 168)
    img[b1] = np.array([0.13, 0.14, 0.18])
    img[b2] = np.array([0.11, 0.12, 0.16])
    # Illuminated warm/cyan windows
    for wx in range(32, 110, 14):
        for wy in range(44, 152, 16):
            if (wx * 7 + wy * 3) % 5 != 0:
                col = np.array([0.96, 0.80, 0.42]) if (wx + wy) % 3 else np.array([0.35, 0.85, 0.96])
                img[wy : wy + 8, wx : wx + 7] = col
    for wx in range(140, 228, 13):
        for wy in range(28, 154, 14):
            if (wx * 5 + wy * 11) % 4 != 0:
                img[wy : wy + 7, wx : wx + 6] = np.array([0.94, 0.72, 0.36])
    # Diagonal street crosswalk stripes at the bottom
    road = yy >= 168
    img[road] = np.array([0.08, 0.09, 0.11])
    stripe = road & (((xx - 0.5 * (yy - 168)) % 28) < 12) & (yy >= 174) & (yy <= 186)
    img[stripe] = np.array([0.85, 0.86, 0.88])
    return np.clip(img, 0.0, 1.0)


def create_mock_bundle(zip_path: Path) -> Path:
    """Create a schema-exact mock `bundle_for_local.zip` for offline testing."""
    rng = np.random.default_rng(42)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    epochs_total = 50
    depths = (10, 18, 50)
    params_by_depth = {10: 0.300, 18: 0.596, 50: 1.779}

    # Realistic benchmark numbers aligned with literature anchors (CBSD68 s25: BM3D~30.7, DnCNN~31.2)
    exp1_final = {
        ("plain", 10): (0.00295, 29.85, 30.10),
        ("plain", 18): (0.00342, 29.28, 29.55),
        ("plain", 50): (None, None, None),  # diverged example
        ("resnetlocal", 10): (0.00268, 30.24, 30.48),
        ("resnetlocal", 18): (0.00238, 30.74, 30.98),
        ("resnetlocal", 50): (0.00215, 31.12, 31.36),
        ("dncnn", 10): (0.00229, 30.90, 31.14),
        ("dncnn", 18): (0.00210, 31.22, 31.48),
        ("dncnn", 50): (0.00202, 31.35, 31.60),
        ("resnet", 10): (0.00222, 31.02, 31.26),
        ("resnet", 18): (0.00199, 31.42, 31.67),
        ("resnet", 50): (0.00182, 31.78, 32.02),
    }

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        def write_json(rel: str, obj: Any) -> None:
            zf.writestr(rel, json.dumps(obj, indent=2))

        # 1. Exp 1 checkpoints + results
        summary_rows = []
        for depth in depths:
            for arch in EXP1_ARCH_ORDER:
                run = f"exp1_{arch}{depth}_s25"
                f_loss, cbsd_p, kodak_p = exp1_final[(arch, depth)]
                diverged = f_loss is None
                hist = []
                if diverged:
                    for ep in range(1, 14):
                        hist.append({"epoch": ep, "lr": 1e-3, "train_loss": round(0.012 * (1.14 ** ep), 6), "val_psnr": 22.0 - 0.5 * ep})
                    hist.append({"epoch": 14, "lr": 8e-4, "train_loss": None, "diverged": True})
                else:
                    start_l = 0.024 if arch in ("plain", "resnetlocal") else 0.0085
                    for ep in range(1, epochs_total + 1):
                        t = (ep - 1) / (epochs_total - 1)
                        tl = f_loss + (start_l - f_loss) * math.exp(-4.2 * t)
                        vp = (cbsd_p - 4.0) + 4.2 * (1.0 - math.exp(-4.5 * t))
                        hist.append({"epoch": ep, "lr": 1e-3 * (0.5 * (1 + math.cos(math.pi * t))), "train_loss": round(tl, 6), "val_psnr": round(vp, 4)})
                write_json(f"checkpoints/{run}/training_history.json", hist)
                write_json(
                    f"checkpoints/{run}/run_summary.json",
                    {
                        "completed": True,
                        "diverged": diverged,
                        "experiment_name": run,
                        "model_name": arch,
                        "model_kwargs": {"depth": depth, "global_residual": arch in ("dncnn", "resnet")},
                        "params_millions": params_by_depth[depth],
                        "epochs": epochs_total,
                        "best_val_psnr": None if diverged else round(cbsd_p + 0.18, 2),
                        "final_train_loss": f_loss,
                        "total_train_time_sec": round(depth * 32.0, 1),
                    },
                )
                if depth == 50:
                    gn = []
                    base_g = {"plain": 0.045, "resnetlocal": 0.056, "dncnn": 0.066, "resnet": 0.078}[arch]
                    # Like the real trainer: a diverged run logs epochs only up to the blow-up,
                    # and its last epochs show exploding gradients.
                    mock_epochs = list(range(1, 14)) if diverged else list(range(1, 51))
                    for ep in mock_epochs:
                        blowup = 40.0 ** (ep - 11) if diverged and ep > 11 else 1.0
                        per_layer = {
                            f"conv_{i:02d}.weight": round(blowup * base_g * (0.985 ** i if arch == "plain" else 1.0 - 0.005 * math.sin(i / 4)), 5)
                            for i in range(1, 51)
                        }
                        vals = list(per_layer.values())
                        gn.append({"epoch": ep, "first_conv_grad_norm": vals[0], "last_conv_grad_norm": vals[-1], "first_to_last_ratio": vals[0] / vals[-1], "per_layer_mean_l2_norm": per_layer})
                    write_json(f"checkpoints/{run}/gradient_norms.json", gn)

                if not diverged:
                    for ds, psnr_v in (("CBSD68", cbsd_p), ("Kodak24", kodak_p)):
                        write_json(f"results/{run}__{ds}_s25.json", {"model_name": arch, "summary": {"psnr_db": psnr_v, "ssim": round(0.84 + (psnr_v - 29.0) * 0.022, 4), "lpips": round(0.19 - (psnr_v - 29.0) * 0.02, 4), "params_millions": params_by_depth[depth]}})

                summary_rows.append(
                    {
                        "run": run, "model": arch, "depth": depth,
                        "global_residual": arch in ("dncnn", "resnet"),
                        "params_M": params_by_depth[depth], "completed": True, "diverged": diverged,
                        "epochs_logged": len(hist), "final_train_loss": f_loss,
                        "min_train_loss": f_loss, "best_val_psnr": None if diverged else round(cbsd_p + 0.18, 2),
                        "train_time_min": round(depth * 0.55, 1),
                        "CBSD68_psnr": cbsd_p, "CBSD68_ssim": None, "Kodak24_psnr": kodak_p, "Kodak24_ssim": None,
                    }
                )
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
        zf.writestr("results/exp1_summary.csv", buf.getvalue())

        # 2. Exp 2 + BM3D + Exp 5
        exp2_base_s25 = {"bm3d": 30.71, "plain18": 29.65, "dncnn18": 31.18, "resnet18": 31.38, "resunet": 31.72, "nafnet": 32.06}
        meta_exp5 = {
            "bm3d": (0.0, 0.0, 14500.0),
            "plain18": (0.596, 78.1, 18.4),
            "dncnn18": (0.596, 78.1, 19.1),
            "resnet18": (0.596, 78.1, 20.5),
            "resunet": (7.76, 46.4, 14.2),
            "nafnet": (1.84, 21.8, 12.6),
        }
        ds_offset = {"CBSD68": 0.0, "Kodak24": 0.65, "Urban100": -0.25}
        sig_offset = {15: 2.65, 25: 0.0, 50: -3.25}
        for key, base_p in exp2_base_s25.items():
            run = "bm3d" if key == "bm3d" else f"exp2_{key}_blind"
            pm, gf, lat = meta_exp5[key]
            for ds, doff in ds_offset.items():
                for s, soff in sig_offset.items():
                    # Give multi-scale models extra edge on Urban100
                    urban_bonus = 0.45 if (ds == "Urban100" and key in ("resunet", "nafnet")) else 0.0
                    p = round(base_p + doff + soff + urban_bonus, 2)
                    ssim = round(min(0.96, 0.72 + (p - 25.0) * 0.025), 4)
                    lpips = round(max(0.03, 0.34 - (p - 25.0) * 0.028), 4)
                    write_json(f"results/{run}__{ds}_s{s}.json", {"model_name": key, "summary": {"psnr_db": p, "ssim": ssim, "lpips": lpips, "params_millions": pm, "gflops": gf, "latency_1080p_ms": lat}})
            if key != "bm3d":
                write_json(f"results/exp5_{key}__CBSD68_s25.json", {"model_name": key, "summary": {"psnr_db": base_p, "ssim": 0.888, "params_millions": pm, "gflops": gf, "latency_1080p_ms": lat}})

        # 3. Exp 3 (Loss ablation)
        for run, dp, dss, dlp in (
            ("exp3_resnet18_charbonnier", -0.05, +0.0022, -0.012),
            ("exp3_resnet18_l1ssim", -0.18, +0.0068, -0.038),
        ):
            for ds, bp, bs, bl in (("CBSD68", 31.42, 0.8875, 0.128), ("Kodak24", 31.67, 0.8920, 0.118)):
                write_json(f"results/{run}__{ds}_s25.json", {"model_name": "resnet_denoiser", "summary": {"psnr_db": round(bp + dp, 2), "ssim": round(bs + dss, 4), "lpips": round(bl + dlp, 4)}})

        # 4. Exp 4 (SIDD)
        sidd_vals = {
            "plain18": (24.1, 0.56, 33.4, 0.885),
            "dncnn18": (25.2, 0.60, 35.1, 0.912),
            "resnet18": (25.8, 0.62, 35.7, 0.921),
            "resunet": (26.3, 0.64, 37.2, 0.939),
            "nafnet": (26.9, 0.66, 37.9, 0.946),
        }
        write_json("results/bm3d__SIDD_Small-val_paired.json", {"model_name": "bm3d", "summary": {"psnr_db": 28.4, "ssim": 0.725}})
        for key, (zp, zs, fp, fs) in sidd_vals.items():
            write_json(f"results/exp4_zeroshot_{key}__SIDD_Small-val_paired.json", {"model_name": key, "summary": {"psnr_db": zp, "ssim": zs}})
            write_json(f"results/exp4_finetune_{key}__SIDD_Small-val_paired.json", {"model_name": key, "summary": {"psnr_db": fp, "ssim": fs}})

        # 5. Visuals (Exp 2 Urban100_s25 + Phone night photo)
        clean_f = _make_night_architecture_scene(192, 256)
        noise = rng.normal(0.0, 25.0 / 255.0, size=clean_f.shape).astype(np.float32)
        noisy_f = np.clip(clean_f + noise, 0.0, 1.0)

        def put_img(rel: str, arr01: np.ndarray) -> None:
            b = io.BytesIO()
            Image.fromarray(np.round(np.clip(arr01, 0.0, 1.0) * 255.0).astype(np.uint8)).save(b, format="PNG")
            zf.writestr(rel, b.getvalue())

        def put_npy(rel: str, arr: np.ndarray) -> None:
            b = io.BytesIO()
            np.save(b, arr.astype(np.float16))
            zf.writestr(rel, b.getvalue())

        # Box-blur helper in pure numpy for realistic residual errors
        def smooth3(x: np.ndarray) -> np.ndarray:
            p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
            return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0

        blurred = smooth3(clean_f)
        vis_dir = "results/visuals/exp2_synthetic/Urban100_s25/img_004"
        put_img(f"{vis_dir}/clean.png", clean_f)
        put_img(f"{vis_dir}/noisy.png", noisy_f)
        vis_metrics = {"noisy": {"psnr_db": 20.17, "ssim": 0.412}}
        model_vis = [
            ("bm3d", 0.30, 0.16, 30.71, 0.871),
            ("exp2_plain18_blind", 0.55, 0.24, 29.65, 0.842),
            ("exp2_dncnn18_blind", 0.22, 0.14, 31.18, 0.882),
            ("exp2_resnet18_blind", 0.16, 0.12, 31.38, 0.888),
            ("exp2_resunet_blind", 0.09, 0.08, 32.17, 0.909),
            ("exp2_nafnet_blind", 0.04, 0.05, 32.51, 0.919),
        ]
        for run, blur_w, res_n, psnr_v, ssim_v in model_vis:
            pred = np.clip((1.0 - blur_w) * clean_f + blur_w * blurred + res_n * noise, 0.0, 1.0)
            put_img(f"{vis_dir}/{run}.png", pred)
            put_npy(f"{vis_dir}/{run}_noise.npy", noisy_f - pred)
            put_npy(f"{vis_dir}/{run}_err.npy", np.abs(pred - clean_f))
            vis_metrics[run] = {"psnr_db": psnr_v, "ssim": ssim_v}
        write_json(f"{vis_dir}/metrics.json", vis_metrics)

        phone_dir = "results/visuals/phone/night_real/my_night_01"
        phone_noise = rng.normal(0.0, 32.0 / 255.0, size=clean_f.shape).astype(np.float32)
        phone_noisy = np.clip(clean_f + phone_noise, 0.0, 1.0)
        put_img(f"{phone_dir}/noisy.png", phone_noisy)
        for run, res_n, bw in (("bm3d", 0.32, 0.30), ("exp2_dncnn18_blind", 0.10, 0.08), ("exp2_nafnet_blind", 0.04, 0.03)):
            pred = np.clip((1.0 - bw) * clean_f + bw * blurred + res_n * phone_noise, 0.0, 1.0)
            put_img(f"{phone_dir}/{run}.png", pred)
            put_npy(f"{phone_dir}/{run}_noise.npy", phone_noisy - pred)
        write_json(f"{phone_dir}/metrics.json", {})

        write_json(
            "results/visuals/index.json",
            [
                {"group": "exp2_synthetic", "set": "Urban100_s25", "image": "img_004", "dir": "exp2_synthetic/Urban100_s25/img_004", "runs": [m[0] for m in model_vis], "has_clean": True},
                {"group": "phone", "set": "night_real", "image": "my_night_01", "dir": "phone/night_real/my_night_01", "runs": ["bm3d", "exp2_dncnn18_blind", "exp2_nafnet_blind"], "has_clean": False},
            ],
        )
    return zip_path


# --------------------------------------------------------------------------- CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Build presentation plots & tables from bundle_for_local.zip.")
    parser.add_argument("--bundle", type=Path, default=None, help="Path to bundle_for_local.zip or extracted folder.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/presentation"), help="Output directory for figures/ and tables/.")
    parser.add_argument("--demo-mock", action="store_true", help="Generate a mock bundle zip and preview all plots.")
    args = parser.parse_args()

    if not args.demo_mock and args.bundle is None:
        raise SystemExit("Specify --bundle <bundle_for_local.zip> or --demo-mock.")

    apply_street_art_theme()
    is_mock = bool(args.demo_mock)
    bundle_path = create_mock_bundle(args.out_dir / "mock_bundle_for_local.zip") if is_mock else args.bundle
    assert bundle_path is not None

    bundle = BundleReader(bundle_path)
    try:
        exp1_runs = load_exp1_runs(bundle)
        reports = load_eval_reports(bundle)

        built = {
            "01_exp1_degradation_and_curves": plot_exp1_degradation_and_curves(exp1_runs, args.out_dir, is_mock),
            "02_exp1_psnr_and_2x2_matrix": plot_exp1_psnr_and_2x2(exp1_runs, args.out_dir, is_mock),
            "03_exp1_gradient_norms": plot_exp1_gradient_norms(exp1_runs, args.out_dir, is_mock),
            "04_exp3_loss_ablation": plot_exp3_loss_ablation(reports, args.out_dir, is_mock),
            "05_exp2_blind_architectures": plot_exp2_architectures(reports, args.out_dir, is_mock),
            "06_exp2_visual_lab_grid": plot_exp2_visual_lab(bundle, args.out_dir, is_mock),
            # Exp 4 (SIDD) was dropped from the project; plot_exp4_sidd_domain_gap is kept but not built.
            "08_exp5_pareto_speed_quality": plot_exp5_pareto(reports, args.out_dir, is_mock),
            "09_demo_photo_real": plot_phone_night_demo(bundle, args.out_dir, is_mock, "real"),
            "09b_demo_photo_synthetic": plot_phone_night_demo(bundle, args.out_dir, is_mock, "synthetic"),
        }
        report_path = build_tables_and_report(exp1_runs, reports, args.out_dir, is_mock)
    finally:
        bundle.close()

    ok = [name for name, done in built.items() if done]
    skipped = [name for name, done in built.items() if not done]
    print(f"[visualize] Generated {len(ok)}/9 figure(s) -> {args.out_dir / 'figures'}")
    if skipped:
        print(f"[visualize] Skipped (missing data in bundle): {skipped}")
    print(f"[visualize] Analytics report -> {report_path}")


if __name__ == "__main__":
    main()
