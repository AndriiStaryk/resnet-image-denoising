"""Unified PyTorch Dataset and DataLoader builders for synthetic and real-noise denoising.

Performance note (why there is an in-RAM cache):
  DIV2K images are ~2040x1400 PNGs. Decoding one of them takes ~0.1 s of CPU time, and the
  original pipeline decoded a full image (and converted it to a 34 MB float32 tensor) for every
  single 128x128 training patch. On a Colab L4/A100 this starved the GPU by an order of
  magnitude. Now images are decoded once into a uint8 cache (~7 GB for DIV2K-train, shared with
  forked DataLoader workers copy-on-write), patches are cropped from uint8 arrays, and only the
  small crop is converted to float.
"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config import DataConfig, NoiseMode

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})


def _load_rgb_uint8(path: Path) -> np.ndarray:
    """Decode an image file into a contiguous `(H, W, 3)` uint8 RGB array."""
    with Image.open(path) as image:
        return np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))


def _uint8_hwc_to_tensor(array_hwc: np.ndarray) -> torch.Tensor:
    """Convert a `(H, W, 3)` uint8 array into a float32 `(3, H, W)` tensor in `[0.0, 1.0]`."""
    tensor_chw = torch.from_numpy(np.ascontiguousarray(array_hwc.transpose(2, 0, 1)))
    return tensor_chw.float().div_(255.0)


def _pad_hwc_if_smaller(array_hwc: np.ndarray, target_size: int) -> np.ndarray:
    """Reflect-pad (or edge-pad for tiny images) an `(H, W, C)` array up to `target_size`."""
    height, width = array_hwc.shape[:2]
    pad_bottom = max(0, target_size - height)
    pad_right = max(0, target_size - width)
    if pad_bottom == 0 and pad_right == 0:
        return array_hwc
    mode = "reflect" if (height > pad_bottom and width > pad_right) else "edge"
    return np.pad(array_hwc, ((0, pad_bottom), (0, pad_right), (0, 0)), mode=mode)


def _load_many(paths: list[Path], num_threads: int = 8, desc: str = "") -> list[np.ndarray]:
    """Decode many images in parallel threads (Pillow releases the GIL while decoding)."""
    if not paths:
        return []
    try:
        from tqdm import tqdm

        progress = tqdm(total=len(paths), desc=f"Caching {desc}".strip(), leave=False)
    except ImportError:  # pragma: no cover
        progress = None

    results: list[Optional[np.ndarray]] = [None] * len(paths)
    with ThreadPoolExecutor(max_workers=max(1, num_threads)) as pool:
        futures = {pool.submit(_load_rgb_uint8, path): idx for idx, path in enumerate(paths)}
        for future in futures:
            results[futures[future]] = future.result()
            if progress is not None:
                progress.update(1)
    if progress is not None:
        progress.close()
    return [array for array in results if array is not None]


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

    Args (selected):
      patch_size: Train: random crop size. Eval: deterministic center crop size (`None` = full image).
      max_images: Use only the first `max_images` files (sorted), e.g. a small validation subset.
      cache_in_ram: Decode all images once into uint8 arrays (strongly recommended for training).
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
        max_images: Optional[int] = None,
        cache_in_ram: bool = False,
        cache_threads: int = 8,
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
        self.cache_in_ram = bool(cache_in_ram)

        if self.noise_mode not in ("fixed", "blind", "paired"):
            raise ValueError(f"Unsupported noise_mode: '{self.noise_mode}'.")
        if self.patches_per_image <= 0:
            raise ValueError(f"patches_per_image must be >= 1, got {self.patches_per_image}.")

        self.clean_paths: list[Path] = []
        self.paired_paths: list[tuple[Path, Path]] = []

        if self.noise_mode == "paired":
            self.paired_paths = _discover_paired_image_files(self.root_dir)
            if max_images is not None:
                self.paired_paths = self.paired_paths[: int(max_images)]
        else:
            self.clean_paths = _discover_single_image_files(self.root_dir)
            if max_images is not None:
                self.clean_paths = self.clean_paths[: int(max_images)]

        self._clean_cache: list[np.ndarray] = []
        self._noisy_cache: list[np.ndarray] = []
        if self.cache_in_ram:
            label = self.root_dir.name
            if self.noise_mode == "paired":
                self._noisy_cache = _load_many(
                    [pair[0] for pair in self.paired_paths], cache_threads, f"{label}/noisy"
                )
                self._clean_cache = _load_many(
                    [pair[1] for pair in self.paired_paths], cache_threads, f"{label}/clean"
                )
            else:
                self._clean_cache = _load_many(self.clean_paths, cache_threads, label)

    @property
    def num_unique_images(self) -> int:
        """Number of underlying unique source images or pairs."""
        if self.noise_mode == "paired":
            return len(self.paired_paths)
        return len(self.clean_paths)

    def __len__(self) -> int:
        return self.num_unique_images * self.patches_per_image

    # ------------------------------------------------------------------ uint8 access helpers
    def _get_clean_uint8(self, image_index: int) -> np.ndarray:
        if self.cache_in_ram:
            return self._clean_cache[image_index]
        if self.noise_mode == "paired":
            return _load_rgb_uint8(self.paired_paths[image_index][1])
        return _load_rgb_uint8(self.clean_paths[image_index])

    def _get_noisy_uint8(self, image_index: int) -> np.ndarray:
        if self.cache_in_ram:
            return self._noisy_cache[image_index]
        return _load_rgb_uint8(self.paired_paths[image_index][0])

    def _crop_uint8(
        self,
        clean_hwc: np.ndarray,
        noisy_hwc: Optional[np.ndarray],
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Random (train) or center (eval) crop applied on uint8 arrays before float conversion."""
        if self.patch_size is None:
            return clean_hwc, noisy_hwc

        size = int(self.patch_size)
        clean_hwc = _pad_hwc_if_smaller(clean_hwc, size)
        if noisy_hwc is not None:
            noisy_hwc = _pad_hwc_if_smaller(noisy_hwc, size)

        height, width = clean_hwc.shape[:2]
        if self.is_train:
            top = int(torch.randint(0, height - size + 1, size=(1,)).item())
            left = int(torch.randint(0, width - size + 1, size=(1,)).item())
        else:
            top = (height - size) // 2
            left = (width - size) // 2

        clean_hwc = clean_hwc[top : top + size, left : left + size]
        if noisy_hwc is not None:
            noisy_hwc = noisy_hwc[top : top + size, left : left + size]
        return clean_hwc, noisy_hwc

    @staticmethod
    def _random_flip_rotate(
        clean_chw: torch.Tensor,
        noisy_chw: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Synchronized random horizontal/vertical flips and 90-degree rotations (8 dihedral variants)."""
        if bool(torch.rand(1).item() < 0.5):
            clean_chw = torch.flip(clean_chw, dims=(2,))
            if noisy_chw is not None:
                noisy_chw = torch.flip(noisy_chw, dims=(2,))
        if bool(torch.rand(1).item() < 0.5):
            clean_chw = torch.flip(clean_chw, dims=(1,))
            if noisy_chw is not None:
                noisy_chw = torch.flip(noisy_chw, dims=(1,))
        rot_k = int(torch.randint(0, 4, size=(1,)).item())
        if rot_k > 0:
            clean_chw = torch.rot90(clean_chw, k=rot_k, dims=(1, 2))
            if noisy_chw is not None:
                noisy_chw = torch.rot90(noisy_chw, k=rot_k, dims=(1, 2))
        return clean_chw.contiguous(), (noisy_chw.contiguous() if noisy_chw is not None else None)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        if index < 0 or index >= len(self):
            raise IndexError(f"Dataset index {index} out of range for length {len(self)}.")

        image_index = index % self.num_unique_images

        if self.noise_mode == "paired":
            noisy_path, _ = self.paired_paths[image_index]
            clean_hwc = self._get_clean_uint8(image_index)
            noisy_hwc_full = self._get_noisy_uint8(image_index)
            if noisy_hwc_full.shape != clean_hwc.shape:
                raise ValueError(
                    f"Paired image shapes do not match for '{noisy_path.name}': "
                    f"noisy={tuple(noisy_hwc_full.shape)} vs clean={tuple(clean_hwc.shape)}."
                )
            clean_hwc, noisy_hwc = self._crop_uint8(clean_hwc, noisy_hwc_full)
            assert noisy_hwc is not None
            clean_chw = _uint8_hwc_to_tensor(clean_hwc)
            noisy_chw: Optional[torch.Tensor] = _uint8_hwc_to_tensor(noisy_hwc)
            if self.is_train:
                clean_chw, noisy_chw = self._random_flip_rotate(clean_chw, noisy_chw)
            assert noisy_chw is not None
            return {
                "noisy": noisy_chw,
                "clean": clean_chw,
                "sigma": torch.tensor(0.0, dtype=torch.float32),
                "filename": noisy_path.name,
            }

        # Synthetic Gaussian noise modes: "fixed" or "blind"
        clean_path = self.clean_paths[image_index]
        clean_hwc, _ = self._crop_uint8(self._get_clean_uint8(image_index), None)
        clean_chw = _uint8_hwc_to_tensor(clean_hwc)

        if self.is_train:
            clean_chw, _ = self._random_flip_rotate(clean_chw, None)
            if self.noise_mode == "blind":
                sigma_val = float(torch.empty(1).uniform_(self.sigma_min, self.sigma_max).item())
            else:
                sigma_val = self.sigma
            noise = torch.randn_like(clean_chw) * (sigma_val / 255.0)
        else:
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

        noisy_chw_syn = clean_chw + noise
        if self.clamp_noisy:
            noisy_chw_syn = torch.clamp(noisy_chw_syn, 0.0, 1.0)

        return {
            "noisy": noisy_chw_syn,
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
    """Construct the training DataLoader with random patches and geometric augmentations."""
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
        cache_in_ram=data_cfg.cache_in_ram,
    )
    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)

    use_workers = data_cfg.num_workers > 0
    return DataLoader(
        dataset,
        batch_size=data_cfg.batch_size,
        shuffle=True,
        num_workers=data_cfg.num_workers,
        pin_memory=data_cfg.pin_memory and torch.cuda.is_available(),
        drop_last=len(dataset) >= data_cfg.batch_size,
        worker_init_fn=_seed_dataloader_worker,
        generator=loader_generator,
        persistent_workers=use_workers,
        prefetch_factor=4 if use_workers else None,
    )


def build_val_dataloader(data_cfg: DataConfig, seed: int = 42) -> DataLoader[dict[str, torch.Tensor | str]]:
    """Construct the deterministic validation DataLoader.

    Validation is done on a held-out subset (default: first 40 DIV2K-val images, center crop 256),
    NOT on the test benchmarks (CBSD68 / Kodak24 / Urban100), so `best.pt` selection never sees
    the test images.
    """
    # During blind training, validate at fixed `data_cfg.sigma` (default 25) unless paired mode is active.
    val_noise_mode: NoiseMode = "paired" if data_cfg.noise_mode == "paired" else "fixed"

    dataset = DenoisingDataset(
        root_dir=data_cfg.val_dir,
        noise_mode=val_noise_mode,
        sigma=data_cfg.sigma,
        sigma_min=data_cfg.sigma_min,
        sigma_max=data_cfg.sigma_max,
        is_train=False,
        patch_size=data_cfg.val_crop_size,
        patches_per_image=1,
        seed=seed,
        max_images=data_cfg.val_max_images,
        cache_in_ram=data_cfg.cache_in_ram,
    )
    # Equal-sized crops can be batched; full-resolution images of varying size cannot.
    val_batch_size = 8 if data_cfg.val_crop_size is not None else 1
    return DataLoader(
        dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=0 if data_cfg.cache_in_ram else min(2, data_cfg.num_workers),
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
