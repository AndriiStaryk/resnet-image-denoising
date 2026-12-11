"""Unified PyTorch Dataset and DataLoader builders for synthetic and real-noise denoising."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config import DataConfig, NoiseMode

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})


def _pil_to_rgb_tensor(image: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a contiguous float32 RGB tensor in [0.0, 1.0] of shape (3, H, W)."""
    rgb_image = image.convert("RGB")
    array_hwc = np.asarray(rgb_image, dtype=np.float32) / 255.0
    # Transpose (H, W, C) -> (C, H, W) and copy to ensure writeable, contiguous PyTorch storage.
    tensor_chw = torch.from_numpy(np.ascontiguousarray(array_hwc.transpose(2, 0, 1)))
    return tensor_chw


def _pad_if_smaller(tensor_chw: torch.Tensor, target_size: int) -> torch.Tensor:
    """Reflect-pad a `(C, H, W)` tensor if height or width is smaller than `target_size`."""
    _, height, width = tensor_chw.shape
    pad_bottom = max(0, target_size - height)
    pad_right = max(0, target_size - width)
    if pad_bottom == 0 and pad_right == 0:
        return tensor_chw

    pad_mode = "reflect" if (height > pad_bottom and width > pad_right) else "replicate"
    padded = F.pad(
        tensor_chw.unsqueeze(0),
        (0, pad_right, 0, pad_bottom),
        mode=pad_mode,
    )
    return padded.squeeze(0)


def _discover_single_image_files(root_dir: Path) -> list[Path]:
    """Discover clean images inside `root_dir` sorted alphabetically."""
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root_dir}")

    direct_files = sorted(
        path
        for path in root_dir.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if direct_files:
        return direct_files

    recursive_files = sorted(
        path
        for path in root_dir.rglob("*")
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not recursive_files:
        raise FileNotFoundError(f"No image files found inside: {root_dir}")
    return recursive_files


def _discover_paired_image_files(root_dir: Path) -> list[tuple[Path, Path]]:
    """Discover `(noisy_path, clean_path)` image pairs for real-noise datasets (e.g. SIDD).

    Supports two directory conventions:
      1. `<root_dir>/noisy/<name>` paired with `<root_dir>/clean/<name>` (or `<root_dir>/gt/<name>`).
      2. Official SIDD scene layout `<root_dir>/**/<prefix>NOISY_SRGB<suffix>` paired with
         `<prefix>GT_SRGB<suffix>`.
    """
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Paired dataset directory does not exist: {root_dir}")

    noisy_subdir = root_dir / "noisy"
    clean_subdir = root_dir / "clean"
    if not clean_subdir.is_dir():
        clean_subdir = root_dir / "gt"

    pairs: list[tuple[Path, Path]] = []
    if noisy_subdir.is_dir() and clean_subdir.is_dir():
        clean_by_stem = {
            path.stem: path
            for path in clean_subdir.iterdir()
            if path.is_file()
            and not path.name.startswith(".")
            and path.suffix.lower() in IMAGE_EXTENSIONS
        }
        for noisy_path in sorted(noisy_subdir.iterdir()):
            if (
                not noisy_path.is_file()
                or noisy_path.name.startswith(".")
                or noisy_path.suffix.lower() not in IMAGE_EXTENSIONS
            ):
                continue
            exact_clean = clean_subdir / noisy_path.name
            if exact_clean.is_file():
                pairs.append((noisy_path, exact_clean))
            elif noisy_path.stem in clean_by_stem:
                pairs.append((noisy_path, clean_by_stem[noisy_path.stem]))

        if not pairs:
            raise FileNotFoundError(
                f"No matching noisy/clean image pairs found under {noisy_subdir} and {clean_subdir}."
            )
        return pairs

    # Fallback: official SIDD_Small_sRGB_Only scene subdirectories.
    for noisy_path in sorted(root_dir.rglob("*NOISY_SRGB*")):
        if not noisy_path.is_file() or noisy_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        gt_candidate = noisy_path.with_name(noisy_path.name.replace("NOISY_SRGB", "GT_SRGB"))
        if gt_candidate.is_file():
            pairs.append((noisy_path, gt_candidate))

    if not pairs:
        raise FileNotFoundError(
            f"Could not find paired noisy/clean subdirectories or SIDD NOISY_SRGB/GT_SRGB files in {root_dir}."
        )
    return pairs


class DenoisingDataset(Dataset[dict[str, torch.Tensor | str]]):
    """Unified PyTorch Dataset for synthetic Gaussian and real paired smartphone denoising.

    Returned sample dictionary keys:
      - `"noisy"`:    FloatTensor `(3, H, W)` — noisy input observation $y$.
      - `"clean"`:    FloatTensor `(3, H, W)` — clean ground-truth image $x$ in `[0.0, 1.0]`.
      - `"sigma"`:    FloatTensor `()` — Gaussian noise $\\sigma$ on `[0, 255]` scale (`0.0` for paired).
      - `"filename"`: `str` — source image filename for per-image evaluation reports.

    Note on synthetic AWGN convention:
      Following academic denoising benchmarks (DnCNN, BM3D, Restormer, NAFNet), additive white
      Gaussian noise $y = x + \\mathcal{N}(0, (\\sigma / 255)^2 I)$ is left unclamped by default so
      the noise distribution remains truly Gaussian near pixel intensities 0 and 1.
    """

    def __init__(
        self,
        root_dir: Path | str,
        noise_mode: NoiseMode = "fixed",
        sigma: float = 25.0,
        sigma_min: float = 5.0,
        sigma_max: float = 55.0,
        is_train: bool = True,
        patch_size: Optional[int] = 128,
        patches_per_image: int = 1,
        seed: int = 42,
        clamp_noisy: bool = False,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.noise_mode: NoiseMode = noise_mode
        self.sigma = float(sigma)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.is_train = bool(is_train)
        self.patch_size = patch_size
        self.patches_per_image = int(patches_per_image) if is_train else 1
        self.seed = int(seed)
        self.clamp_noisy = bool(clamp_noisy)

        if self.noise_mode not in ("fixed", "blind", "paired"):
            raise ValueError(f"Unsupported noise_mode: '{self.noise_mode}'.")
        if self.patches_per_image <= 0:
            raise ValueError(f"patches_per_image must be >= 1, got {self.patches_per_image}.")

        self.clean_paths: list[Path] = []
        self.paired_paths: list[tuple[Path, Path]] = []

        if self.noise_mode == "paired":
            self.paired_paths = _discover_paired_image_files(self.root_dir)
        else:
            self.clean_paths = _discover_single_image_files(self.root_dir)

    @property
    def num_unique_images(self) -> int:
        """Number of underlying unique source images or pairs."""
        if self.noise_mode == "paired":
            return len(self.paired_paths)
        return len(self.clean_paths)

    def __len__(self) -> int:
        return self.num_unique_images * self.patches_per_image

    def _apply_train_crop_and_augment(
        self,
        clean_chw: torch.Tensor,
        noisy_chw: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply synchronized random crop, random flips, and random 90-degree rotations."""
        if self.patch_size is not None:
            clean_chw = _pad_if_smaller(clean_chw, self.patch_size)
            if noisy_chw is not None:
                noisy_chw = _pad_if_smaller(noisy_chw, self.patch_size)

            _, height, width = clean_chw.shape
            top = int(torch.randint(0, height - self.patch_size + 1, size=(1,)).item())
            left = int(torch.randint(0, width - self.patch_size + 1, size=(1,)).item())

            clean_chw = clean_chw[:, top : top + self.patch_size, left : left + self.patch_size]
            if noisy_chw is not None:
                noisy_chw = noisy_chw[
                    :, top : top + self.patch_size, left : left + self.patch_size
                ]

        # Random horizontal flip (dim=2 is W)
        if bool(torch.rand(1).item() < 0.5):
            clean_chw = torch.flip(clean_chw, dims=(2,))
            if noisy_chw is not None:
                noisy_chw = torch.flip(noisy_chw, dims=(2,))

        # Random vertical flip (dim=1 is H)
        if bool(torch.rand(1).item() < 0.5):
            clean_chw = torch.flip(clean_chw, dims=(1,))
            if noisy_chw is not None:
                noisy_chw = torch.flip(noisy_chw, dims=(1,))

        # Random 90-degree rotation k in {0, 1, 2, 3} across spatial dims (1, 2)
        rot_k = int(torch.randint(0, 4, size=(1,)).item())
        if rot_k > 0:
            clean_chw = torch.rot90(clean_chw, k=rot_k, dims=(1, 2))
            if noisy_chw is not None:
                noisy_chw = torch.rot90(noisy_chw, k=rot_k, dims=(1, 2))

        return clean_chw.contiguous(), (
            noisy_chw.contiguous() if noisy_chw is not None else None
        )

    def _apply_eval_center_crop(
        self,
        clean_chw: torch.Tensor,
        noisy_chw: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Optionally apply a deterministic center crop during validation if `patch_size` is set."""
        if self.patch_size is None:
            return clean_chw, noisy_chw

        clean_chw = _pad_if_smaller(clean_chw, self.patch_size)
        if noisy_chw is not None:
            noisy_chw = _pad_if_smaller(noisy_chw, self.patch_size)

        _, height, width = clean_chw.shape
        top = (height - self.patch_size) // 2
        left = (width - self.patch_size) // 2

        clean_chw = clean_chw[:, top : top + self.patch_size, left : left + self.patch_size]
        if noisy_chw is not None:
            noisy_chw = noisy_chw[:, top : top + self.patch_size, left : left + self.patch_size]
        return clean_chw.contiguous(), (
            noisy_chw.contiguous() if noisy_chw is not None else None
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        if index < 0 or index >= len(self):
            raise IndexError(f"Dataset index {index} out of range for length {len(self)}.")

        image_index = index % self.num_unique_images

        if self.noise_mode == "paired":
            noisy_path, clean_path = self.paired_paths[image_index]
            with Image.open(noisy_path) as noisy_pil, Image.open(clean_path) as clean_pil:
                noisy_chw = _pil_to_rgb_tensor(noisy_pil)
                clean_chw = _pil_to_rgb_tensor(clean_pil)

            if noisy_chw.shape != clean_chw.shape:
                raise ValueError(
                    f"Paired image shapes do not match for '{noisy_path.name}': "
                    f"noisy={tuple(noisy_chw.shape)} vs clean={tuple(clean_chw.shape)}."
                )

            if self.is_train:
                clean_chw, noisy_opt = self._apply_train_crop_and_augment(clean_chw, noisy_chw)
            else:
                clean_chw, noisy_opt = self._apply_eval_center_crop(clean_chw, noisy_chw)

            assert noisy_opt is not None
            return {
                "noisy": noisy_opt,
                "clean": clean_chw,
                "sigma": torch.tensor(0.0, dtype=torch.float32),
                "filename": noisy_path.name,
            }

        # Synthetic Gaussian noise modes: "fixed" or "blind"
        clean_path = self.clean_paths[image_index]
        with Image.open(clean_path) as clean_pil:
            clean_chw = _pil_to_rgb_tensor(clean_pil)

        if self.is_train:
            clean_chw, _ = self._apply_train_crop_and_augment(clean_chw, None)
            if self.noise_mode == "blind":
                sigma_val = float(
                    torch.empty(1).uniform_(self.sigma_min, self.sigma_max).item()
                )
            else:
                sigma_val = self.sigma
            noise = torch.randn_like(clean_chw) * (sigma_val / 255.0)
        else:
            clean_chw, _ = self._apply_eval_center_crop(clean_chw, None)
            # Isolated per-sample generator guarantees identical validation noise across
            # epochs, worker processes, and distinct model checkpoints.
            eval_generator = torch.Generator()
            eval_generator.manual_seed(self.seed + index)
            if self.noise_mode == "blind":
                rand_u = float(torch.rand(1, generator=eval_generator).item())
                sigma_val = self.sigma_min + rand_u * (self.sigma_max - self.sigma_min)
            else:
                sigma_val = self.sigma
            noise = torch.randn(
                clean_chw.shape,
                generator=eval_generator,
                dtype=clean_chw.dtype,
            ) * (sigma_val / 255.0)

        noisy_chw = clean_chw + noise
        if self.clamp_noisy:
            noisy_chw = torch.clamp(noisy_chw, 0.0, 1.0)

        return {
            "noisy": noisy_chw,
            "clean": clean_chw,
            "sigma": torch.tensor(sigma_val, dtype=torch.float32),
            "filename": clean_path.name,
        }


def _seed_dataloader_worker(worker_id: int) -> None:
    """Seed Python, NumPy, and PyTorch inside each DataLoader worker subprocess."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_train_dataloader(data_cfg: DataConfig, seed: int = 42) -> DataLoader[dict[str, torch.Tensor | str]]:
    """Construct the training DataLoader with random 128x128 patches and geometric augmentations."""
    dataset = DenoisingDataset(
        root_dir=data_cfg.train_dir,
        noise_mode=data_cfg.noise_mode,
        sigma=data_cfg.sigma,
        sigma_min=data_cfg.sigma_min,
        sigma_max=data_cfg.sigma_max,
        is_train=True,
        patch_size=data_cfg.patch_size,
        patches_per_image=data_cfg.patches_per_image,
        seed=seed,
    )
    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)

    use_persistent = data_cfg.num_workers > 0
    return DataLoader(
        dataset,
        batch_size=data_cfg.batch_size,
        shuffle=True,
        num_workers=data_cfg.num_workers,
        pin_memory=data_cfg.pin_memory and torch.cuda.is_available(),
        drop_last=len(dataset) >= data_cfg.batch_size,
        worker_init_fn=_seed_dataloader_worker,
        generator=loader_generator,
        persistent_workers=use_persistent,
    )


def build_val_dataloader(data_cfg: DataConfig, seed: int = 42) -> DataLoader[dict[str, torch.Tensor | str]]:
    """Construct deterministic full-resolution validation DataLoader (`batch_size=1` for variable HxW)."""
    # During blind training, validate at fixed `data_cfg.sigma` (default 25) unless paired mode is active.
    val_noise_mode: NoiseMode = "paired" if data_cfg.noise_mode == "paired" else "fixed"

    dataset = DenoisingDataset(
        root_dir=data_cfg.val_dir,
        noise_mode=val_noise_mode,
        sigma=data_cfg.sigma,
        sigma_min=data_cfg.sigma_min,
        sigma_max=data_cfg.sigma_max,
        is_train=False,
        patch_size=None,  # Full resolution so CBSD68 (481x321 / 321x481) is evaluated authentically
        patches_per_image=1,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=min(2, data_cfg.num_workers),
        pin_memory=data_cfg.pin_memory and torch.cuda.is_available(),
    )


def build_eval_dataloader(
    dataset_dir: Path | str,
    noise_mode: NoiseMode = "fixed",
    sigma: float = 25.0,
    seed: int = 42,
    num_workers: int = 2,
) -> DataLoader[dict[str, torch.Tensor | str]]:
    """Construct deterministic full-resolution DataLoader for `src/eval.py`."""
    if noise_mode == "blind":
        raise ValueError(
            "Evaluation requires either 'fixed' (with explicit --sigma) or 'paired' noise_mode."
        )
    dataset = DenoisingDataset(
        root_dir=dataset_dir,
        noise_mode=noise_mode,
        sigma=sigma,
        is_train=False,
        patch_size=None,
        patches_per_image=1,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
