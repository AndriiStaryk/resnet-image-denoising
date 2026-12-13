"""Export denoised images, noise maps and error maps of trained models for local plotting.

Run once on the GPU (Colab) after training. Everything needed for the report / slides is then
plotted locally from plain PNG / NPY files, without a GPU:

  <out_dir>/<group>/<dataset>_<sigma>/<image_stem>/
      clean.png              ground truth (absent for real phone photos)
      noisy.png              noisy input (identical noise to src/eval.py: same seed + index)
      <run>.png              restored image of each model
      <run>_noise.npy        predicted noise map R(y) = y - x_hat   (float16, H x W x 3)
      <run>_err.npy          absolute error |x_hat - x|               (float16, H x W x 3)
      metrics.json           per-model PSNR / SSIM on this image
  <out_dir>/index.json       list of everything exported

Groups exported by default:
  exp2_synthetic   Exp 2 blind models + BM3D on CBSD68 (s25, s50), Kodak24 (s25), Urban100 (s25)
  exp3_losses      ResNet-18 trained with MSE / Charbonnier / L1+SSIM on CBSD68 (s25)
  exp4_sidd        zero-shot (DIV2K) vs fine-tuned (SIDD) models + BM3D on SIDD val
  phone            Exp 2 blind models + BM3D on photos (center crop 1024):
                   `--phone-dir`: noisy photos as-is (real camera noise, no ground truth);
                   `--phone-clean-dir`: clean photos + synthetic noise `--phone-sigma` (photo = ground
                   truth, so PSNR is available)

Usage:
  python scripts/export_visuals.py
  python scripts/export_visuals.py --phone-dir /content/drive/MyDrive/phone_photos --images-per-set 4
  python scripts/export_visuals.py --only-group phone --phone-dir <noisy_photos> --phone-clean-dir <clean_photos>

index.json is merged with the existing one, so exporting one group later keeps the others.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.denoising_dataset import IMAGE_EXTENSIONS, DenoisingDataset  # noqa: E402
from src.metrics import compute_psnr, compute_ssim  # noqa: E402
from src.models.base import BaseDenoiser  # noqa: E402
from src.models.registry import build_model  # noqa: E402
from src.utils.checkpoints import load_model_from_checkpoint  # noqa: E402

DRIVE_ROOT = Path("/content/drive/MyDrive/resnet-image-denoising")
EXP2_KEYS = ("plain18", "dncnn18", "resnet18", "resunet", "nafnet")


@dataclass
class VisualGroup:
    name: str
    dataset: str  # folder relative to data_root, or an absolute folder for unpaired photos
    sigma: Optional[float]  # None -> paired (SIDD) or unpaired (phone photos)
    runs: list[str]  # checkpoint run names, or "bm3d"
    unpaired: bool = False
    max_side: Optional[int] = None  # center crop for big unpaired photos


def default_groups(
    phone_dir: Optional[Path],
    phone_clean_dir: Optional[Path] = None,
    phone_sigma: float = 50.0,
) -> list[VisualGroup]:
    exp2_runs = [f"exp2_{key}_blind" for key in EXP2_KEYS] + ["bm3d"]
    groups = [
        VisualGroup("exp2_synthetic", "CBSD68", 25.0, exp2_runs),
        VisualGroup("exp2_synthetic", "CBSD68", 50.0, exp2_runs),
        VisualGroup("exp2_synthetic", "Kodak24", 25.0, exp2_runs),
        VisualGroup("exp2_synthetic", "Urban100", 25.0, exp2_runs),
        VisualGroup(
            "exp3_losses",
            "CBSD68",
            25.0,
            ["exp1_resnet18_s25", "exp3_resnet18_charbonnier", "exp3_resnet18_l1ssim"],
        ),
        VisualGroup(
            "exp4_sidd",
            "SIDD_Small/val",
            None,
            [f"exp2_{key}_blind" for key in EXP2_KEYS]
            + [f"exp4_finetune_{key}" for key in EXP2_KEYS]
            + ["bm3d"],
        ),
    ]
    # No SIDD fine-tunes exist (Exp 4 dropped), so the photo demo uses the blind Exp 2 models.
    phone_runs = [f"exp2_{key}_blind" for key in EXP2_KEYS] + ["bm3d"]
    if phone_dir is not None:
        groups.append(VisualGroup("phone", str(phone_dir), None, phone_runs, unpaired=True, max_side=1024))
    if phone_clean_dir is not None and phone_sigma > 0:
        groups.append(
            VisualGroup("phone", str(phone_clean_dir), phone_sigma, phone_runs, unpaired=True, max_side=1024)
        )
    return groups


def _weights_path(ckpt_root: Path, run: str) -> Path:
    # SIDD fine-tunes are tested with their final weights (see scripts/run_queue.py, Exp 4).
    filename = "latest.pt" if run.startswith("exp4_finetune") else "best.pt"
    return ckpt_root / run / filename


def _to_uint8_hwc(tensor_chw: torch.Tensor) -> np.ndarray:
    array = tensor_chw.detach().float().clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
    return np.round(array * 255.0).astype(np.uint8)


def _hwc_f16(tensor_chw: torch.Tensor) -> np.ndarray:
    return tensor_chw.detach().float().cpu().numpy().transpose(1, 2, 0).astype(np.float16)


def _load_unpaired(folder: Path, max_side: Optional[int]) -> list[tuple[str, torch.Tensor]]:
    items: list[tuple[str, torch.Tensor]] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        if max_side is not None:
            height, width = array.shape[:2]
            top = max(0, (height - max_side) // 2)
            left = max(0, (width - max_side) // 2)
            array = array[top : top + max_side, left : left + max_side]
        tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).float() / 255.0
        items.append((path.stem, tensor))
    return items


def _pick_indices(num_items: int, count: int) -> list[int]:
    """Evenly spaced deterministic image indices (so every group shows varied content)."""
    if num_items <= count:
        return list(range(num_items))
    return sorted({int(round(i * (num_items - 1) / max(1, count - 1))) for i in range(count)})


def export_visuals(
    groups: list[VisualGroup],
    ckpt_root: Path,
    data_root: Path,
    out_dir: Path,
    images_per_set: int = 3,
    device: str = "auto",
    with_bm3d: bool = True,
    seed: int = 42,
) -> list[dict]:
    target_device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    model_cache: dict[str, Optional[BaseDenoiser]] = {}

    def get_model(run: str) -> Optional[BaseDenoiser]:
        if run in model_cache:
            return model_cache[run]
        model: Optional[BaseDenoiser] = None
        if run == "bm3d":
            model = build_model("bm3d") if with_bm3d else None
        else:
            weights = _weights_path(ckpt_root, run)
            if weights.is_file():
                model, _ = load_model_from_checkpoint(weights, device=target_device)
                model.eval()
            else:
                print(f"[visuals] missing checkpoint {weights} -> '{run}' skipped")
        model_cache[run] = model
        return model

    index: list[dict] = []
    for group in groups:
        sigma_tag = "paired" if group.sigma is None else f"s{int(group.sigma)}"
        dataset_path = Path(group.dataset)
        if not dataset_path.is_absolute():
            dataset_path = data_root / group.dataset
        if not dataset_path.is_dir():
            print(f"[visuals] dataset {dataset_path} not found -> group '{group.name}' skipped")
            continue

        samples: list[tuple[str, torch.Tensor, Optional[torch.Tensor], Optional[float]]] = []
        if group.unpaired and group.sigma is None:
            sigma_tag = "real"
            for stem, noisy in _load_unpaired(dataset_path, group.max_side):
                samples.append((stem, noisy, None, None))
        elif group.unpaired:
            # The photo itself is the reference; add the same kind of AWGN as in the benchmarks.
            for photo_idx, (stem, photo) in enumerate(_load_unpaired(dataset_path, group.max_side)):
                generator = torch.Generator().manual_seed(seed + photo_idx)
                noise = torch.randn(photo.shape, generator=generator) * (group.sigma / 255.0)
                samples.append((stem, photo + noise, photo, group.sigma))
        else:
            dataset = DenoisingDataset(
                root_dir=dataset_path,
                noise_mode="paired" if group.sigma is None else "fixed",
                sigma=25.0 if group.sigma is None else group.sigma,
                is_train=False,
                patch_size=None,
                seed=seed,
            )
            for idx in _pick_indices(len(dataset), images_per_set):
                item = dataset[idx]
                stem = Path(str(item["filename"])).stem
                samples.append((stem, item["noisy"], item["clean"], group.sigma))  # type: ignore[arg-type]

        dataset_label = (
            dataset_path.name if Path(group.dataset).is_absolute() else group.dataset.replace("/", "-")
        )
        set_name = f"{dataset_label}_{sigma_tag}"
        for stem, noisy, clean, sigma in samples:
            image_dir = out_dir / group.name / set_name / stem
            image_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(_to_uint8_hwc(noisy)).save(image_dir / "noisy.png")
            metrics: dict[str, dict[str, float]] = {}
            if clean is not None:
                Image.fromarray(_to_uint8_hwc(clean)).save(image_dir / "clean.png")
                noisy_q = torch.round(noisy.clamp(0, 1) * 255.0) / 255.0
                metrics["noisy"] = {
                    "psnr_db": round(compute_psnr(noisy_q, clean), 4),
                    "ssim": round(compute_ssim(noisy_q, clean), 4),
                }

            exported_runs: list[str] = []
            for run in group.runs:
                model = get_model(run)
                if model is None:
                    continue
                with torch.inference_mode():
                    noisy_dev = noisy.unsqueeze(0).to(target_device)
                    # sigma=0 -> BM3D estimates the noise level (real noise); networks ignore it.
                    sigma_arg = sigma if sigma is not None else 0.0
                    restored = model.denoise(noisy_dev, sigma=sigma_arg, clamp_output=True)[0].float().cpu()
                restored_q = torch.round(restored * 255.0) / 255.0
                Image.fromarray(_to_uint8_hwc(restored_q)).save(image_dir / f"{run}.png")
                np.save(image_dir / f"{run}_noise.npy", _hwc_f16(noisy - restored))
                if clean is not None:
                    np.save(image_dir / f"{run}_err.npy", _hwc_f16((restored_q - clean).abs()))
                    metrics[run] = {
                        "psnr_db": round(compute_psnr(restored_q, clean), 4),
                        "ssim": round(compute_ssim(restored_q, clean), 4),
                    }
                exported_runs.append(run)

            with (image_dir / "metrics.json").open("w", encoding="utf-8") as handle:
                json.dump(metrics, handle, indent=2)
            index.append(
                {
                    "group": group.name,
                    "set": set_name,
                    "image": stem,
                    "dir": str(image_dir.relative_to(out_dir)),
                    "runs": exported_runs,
                    "has_clean": clean is not None,
                }
            )
            print(f"[visuals] {group.name}/{set_name}/{stem}: {len(exported_runs)} model(s)")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Merge with an earlier export so that re-exporting one group (e.g. --only-group phone)
    # does not drop the entries of the others.
    index_path = out_dir / "index.json"
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as handle:
            previous = json.load(handle)
        new_dirs = {entry["dir"] for entry in index}
        index = [entry for entry in previous if entry.get("dir") not in new_dirs] + index
    with index_path.open("w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2)
    print(f"[visuals] Exported {len(index)} image set(s) to {out_dir}")
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model outputs for local visualization.")
    parser.add_argument("--ckpt-root", type=Path, default=DRIVE_ROOT / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=DRIVE_ROOT / "results" / "visuals")
    parser.add_argument("--data-root", type=Path, default=Path("/content/data"))
    parser.add_argument("--phone-dir", type=Path, default=None, help="Folder with noisy photos (real noise).")
    parser.add_argument("--phone-clean-dir", type=Path, default=None,
                        help="Folder with clean photos; synthetic noise --phone-sigma is added to them.")
    parser.add_argument("--phone-sigma", type=float, default=50.0, help="Synthetic noise for --phone-clean-dir.")
    parser.add_argument("--images-per-set", type=int, default=3)
    parser.add_argument("--no-bm3d", action="store_true", help="Skip BM3D (slow on large images).")
    parser.add_argument("--only-group", type=str, default=None, help="e.g. exp2_synthetic")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    groups = default_groups(args.phone_dir, args.phone_clean_dir, args.phone_sigma)
    if args.only_group:
        groups = [g for g in groups if g.name == args.only_group]
    export_visuals(
        groups=groups,
        ckpt_root=args.ckpt_root,
        data_root=args.data_root,
        out_dir=args.out_dir,
        images_per_set=args.images_per_set,
        device=args.device,
        with_bm3d=not args.no_bm3d,
    )


if __name__ == "__main__":
    main()
