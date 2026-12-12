"""CLI utility to download, cache, and organize denoising benchmark datasets.

Supported datasets:
  - div2k:    DIV2K high-resolution training (800) and validation (100) images.
  - cbsd68:   Color BSD68 benchmark (68 clean lossless images).
  - kodak24:  Kodak Lossless True Color Image Suite (24 clean PNG images).
  - urban100: Urban100 high-frequency architectural test set (100 clean HR images).
  - sidd:     SIDD-Small (sRGB) real smartphone noise helper (Kaggle download + leak-free scene split/tiling).

Usage examples:
  python -m src.data.download_datasets --data-root /content/data --datasets div2k cbsd68 kodak24 urban100
  python -m src.data.download_datasets --data-root /content/data --datasets sidd \
      --sidd-zip /content/drive/MyDrive/datasets/SIDD_Small_sRGB_Only.zip

  # Recommended in Colab: keep downloaded archives on Google Drive so later sessions copy them
  # from Drive (fast) instead of re-downloading 3.5 GB of DIV2K from the ETH server.
  python -m src.data.download_datasets --data-root /content/data --datasets all_synthetic \
      --cache-dir /content/drive/MyDrive/datasets_cache
"""

from __future__ import annotations

import argparse
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable, Optional

from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})

DIV2K_TRAIN_URL = "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
DIV2K_VAL_URL = "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
CBSD68_GITHUB_ZIP_URL = (
    "https://github.com/clausmichele/CBSD68-dataset/archive/refs/heads/master.zip"
)
KODAK_BASE_URL = "http://r0k.us/graphics/kodak/kodak"
# NOTE: the `.zip` variant of this URL returns HTTP 404; the archive is published as `.tar.gz`.
URBAN100_HF_ARCHIVE_URL = (
    "https://huggingface.co/datasets/eugenesiow/Urban100/resolve/main/data/Urban100_HR.tar.gz"
)
# NOTE: this Kaggle slug could not be verified (its page returned HTTP 404 in Dec 2026).
# Preferred route: download `SIDD_Small_sRGB_Only.zip` (~6 GB) from the official SIDD page
# (https://abdokamel.github.io/sidd), put it on Google Drive and pass `--sidd-zip <path>`.
DEFAULT_SIDD_KAGGLE_SLUG = "rajat95gupta/smartphone-image-denoising-dataset"


class _TqdmDownloadProgressBar(tqdm):
    """Progress bar callback compatible with `urllib.request.urlretrieve`."""

    def update_to(
        self,
        block_num: int = 1,
        block_size: int = 1,
        total_size: Optional[int] = None,
    ) -> None:
        if total_size is not None and total_size > 0:
            self.total = total_size
        self.update(block_num * block_size - self.n)


def count_images_in_dir(directory: Path) -> int:
    """Count non-hidden image files directly inside `directory`."""
    if not directory.is_dir():
        return 0
    return sum(
        1
        for item in directory.iterdir()
        if item.is_file()
        and not item.name.startswith(".")
        and item.suffix.lower() in IMAGE_EXTENSIONS
    )


def download_file(url: str, destination: Path, description: str) -> Path:
    """Download a remote URL to `destination` with an interactive progress bar."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (ResNet-Image-Denoising-Research)"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        total_bytes_header = response.headers.get("Content-Length")
        total_bytes = int(total_bytes_header) if total_bytes_header else None
        with (
            destination.open("wb") as out_file,
            _TqdmDownloadProgressBar(
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                miniters=1,
                desc=description,
                total=total_bytes,
            ) as progress,
        ):
            chunk_size = 1024 * 256
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out_file.write(chunk)
                progress.update(len(chunk))
    return destination


def _extract_matching_images_from_zip(
    zip_path: Path,
    target_dir: Path,
    required_path_substring: Optional[str] = None,
) -> int:
    """Extract image files from `zip_path` flat into `target_dir`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted_count = 0
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            member_path = Path(member.filename)
            if member_path.name.startswith(".") or "__MACOSX" in member.filename:
                continue
            if member_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if (
                required_path_substring is not None
                and required_path_substring not in member.filename
            ):
                continue

            output_file = target_dir / member_path.name
            with archive.open(member, "r") as src_stream, output_file.open("wb") as dst_stream:
                shutil.copyfileobj(src_stream, dst_stream)
            extracted_count += 1
    return extracted_count


def _extract_matching_images_from_tar(
    tar_path: Path,
    target_dir: Path,
    required_path_substring: Optional[str] = None,
) -> int:
    """Extract image files from a `.tar` / `.tar.gz` archive flat into `target_dir` (by basename)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted_count = 0
    with tarfile.open(tar_path, "r:*") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            member_path = Path(member.name)
            if member_path.name.startswith(".") or "__MACOSX" in member.name:
                continue
            if member_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if required_path_substring is not None and required_path_substring not in member.name:
                continue
            src_stream = archive.extractfile(member)
            if src_stream is None:
                continue
            with src_stream, (target_dir / member_path.name).open("wb") as dst_stream:
                shutil.copyfileobj(src_stream, dst_stream)
            extracted_count += 1
    return extracted_count


def _extract_images(
    archive_path: Path,
    target_dir: Path,
    required_path_substring: Optional[str] = None,
) -> int:
    """Dispatch to zip or tar extraction based on the archive file name."""
    name = archive_path.name.lower()
    if name.endswith(".zip"):
        return _extract_matching_images_from_zip(archive_path, target_dir, required_path_substring)
    if name.endswith((".tar", ".tar.gz", ".tgz")):
        return _extract_matching_images_from_tar(archive_path, target_dir, required_path_substring)
    raise ValueError(f"Unsupported archive format: {archive_path}")


def _fetch_archive(
    url: str,
    filename: str,
    tmp_dir: Path,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Return a local path to `filename`, reusing/filling an optional persistent `cache_dir`.

    With `cache_dir` on Google Drive, the archive is downloaded from the internet only once;
    later Colab sessions copy it from Drive to the fast local disk instead.
    """
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / filename
        if cached.is_file() and cached.stat().st_size > 0:
            local_copy = tmp_dir / filename
            print(f"[cache] Copying {cached} -> {local_copy}")
            shutil.copyfile(cached, local_copy)
            return local_copy
        downloaded = download_file(url, tmp_dir / filename, description=filename)
        print(f"[cache] Saving archive to {cached} for future sessions")
        shutil.copyfile(downloaded, cached)
        return downloaded
    return download_file(url, tmp_dir / filename, description=filename)


def download_div2k(data_root: Path, include_val: bool = True, cache_dir: Optional[Path] = None) -> None:
    """Download and extract DIV2K high-resolution training (800) and validation (100) sets."""
    train_dir = data_root / "DIV2K" / "train"
    val_dir = data_root / "DIV2K" / "val"

    if count_images_in_dir(train_dir) >= 800:
        print(f"[DIV2K-train] Already cached ({count_images_in_dir(train_dir)} images) at {train_dir}")
    else:
        print(f"[DIV2K-train] Downloading to {train_dir} ...")
        with tempfile.TemporaryDirectory() as tmp_dir:
            zip_path = _fetch_archive(DIV2K_TRAIN_URL, "DIV2K_train_HR.zip", Path(tmp_dir), cache_dir)
            extracted = _extract_images(zip_path, train_dir)
            print(f"[DIV2K-train] Extracted {extracted} images to {train_dir}")

    if include_val:
        if count_images_in_dir(val_dir) >= 100:
            print(f"[DIV2K-val] Already cached ({count_images_in_dir(val_dir)} images) at {val_dir}")
        else:
            print(f"[DIV2K-val] Downloading to {val_dir} ...")
            with tempfile.TemporaryDirectory() as tmp_dir:
                zip_path = _fetch_archive(DIV2K_VAL_URL, "DIV2K_valid_HR.zip", Path(tmp_dir), cache_dir)
                extracted = _extract_images(zip_path, val_dir)
                print(f"[DIV2K-val] Extracted {extracted} images to {val_dir}")


def download_cbsd68(data_root: Path, cache_dir: Optional[Path] = None) -> None:
    """Download the 68 clean lossless images of the CBSD68 benchmark."""
    cbsd_dir = data_root / "CBSD68"
    if count_images_in_dir(cbsd_dir) >= 68:
        print(f"[CBSD68] Already cached ({count_images_in_dir(cbsd_dir)} images) at {cbsd_dir}")
        return

    print(f"[CBSD68] Downloading clean ground-truth images to {cbsd_dir} ...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        zip_path = _fetch_archive(CBSD68_GITHUB_ZIP_URL, "CBSD68.zip", Path(tmp_dir), cache_dir)
        # Filter strictly to `original_png` so pre-noised folders inside the mirror repo are excluded.
        extracted = _extract_images(
            zip_path,
            cbsd_dir,
            required_path_substring="original_png",
        )
        print(f"[CBSD68] Extracted {extracted} clean images to {cbsd_dir}")


def download_kodak24(data_root: Path) -> None:
    """Download the 24 lossless true-color PNG images of Kodak24."""
    kodak_dir = data_root / "Kodak24"
    if count_images_in_dir(kodak_dir) >= 24:
        print(f"[Kodak24] Already cached ({count_images_in_dir(kodak_dir)} images) at {kodak_dir}")
        return

    kodak_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Kodak24] Downloading 24 lossless images to {kodak_dir} ...")
    for image_idx in tqdm(range(1, 25), desc="Kodak24"):
        filename = f"kodim{image_idx:02d}.png"
        target_file = kodak_dir / filename
        if target_file.is_file() and target_file.stat().st_size > 0:
            continue
        url = f"{KODAK_BASE_URL}/{filename}"
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (ResNet-Image-Denoising-Research)"},
        )
        with urllib.request.urlopen(request, timeout=60) as response, target_file.open("wb") as out:
            shutil.copyfileobj(response, out)
    print(f"[Kodak24] Ready ({count_images_in_dir(kodak_dir)} images) at {kodak_dir}")


def download_urban100(data_root: Path, cache_dir: Optional[Path] = None) -> None:
    """Download the 100 clean high-resolution architectural images of Urban100."""
    urban_dir = data_root / "Urban100"
    if count_images_in_dir(urban_dir) >= 100:
        print(f"[Urban100] Already cached ({count_images_in_dir(urban_dir)} images) at {urban_dir}")
        return

    print(f"[Urban100] Downloading clean HR images to {urban_dir} ...")
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            archive_path = _fetch_archive(
                URBAN100_HF_ARCHIVE_URL, "Urban100_HR.tar.gz", Path(tmp_dir), cache_dir
            )
            extracted = _extract_images(archive_path, urban_dir)
            print(f"[Urban100] Extracted {extracted} images to {urban_dir}")
    except Exception as error:
        print(
            f"[Urban100] Direct archive download failed ({error}).\n"
            f"  Fallback: place the 100 Urban100 HR PNG images inside '{urban_dir}' "
            f"or verify HuggingFace connectivity."
        )
        raise


def _discover_raw_sidd_scene_pairs(raw_sidd_root: Path) -> list[tuple[Path, Path, str]]:
    """Locate `(noisy_path, clean_path, scene_id)` pairs inside a raw SIDD-Small directory."""
    pairs: list[tuple[Path, Path, str]] = []
    noisy_candidates = sorted(raw_sidd_root.rglob("*NOISY_SRGB*"))
    for noisy_path in noisy_candidates:
        if not noisy_path.is_file() or noisy_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        expected_gt_name = noisy_path.name.replace("NOISY_SRGB", "GT_SRGB")
        gt_path = noisy_path.with_name(expected_gt_name)
        if gt_path.is_file():
            # Unique capture id, e.g. "0001_001_S6_00100_00060_3200_L" (one capture per folder).
            capture_id = f"{noisy_path.parent.name}_{noisy_path.stem}"
            pairs.append((noisy_path, gt_path, capture_id))

    if pairs:
        return pairs

    # Fallback: check for flat `noisy/` and `clean/` (or `gt/`) subdirectories.
    noisy_dir = raw_sidd_root / "noisy"
    clean_dir = raw_sidd_root / "clean"
    if not clean_dir.is_dir():
        clean_dir = raw_sidd_root / "gt"

    if noisy_dir.is_dir() and clean_dir.is_dir():
        for noisy_path in sorted(noisy_dir.iterdir()):
            if noisy_path.is_file() and noisy_path.suffix.lower() in IMAGE_EXTENSIONS:
                clean_path = clean_dir / noisy_path.name
                if clean_path.is_file():
                    pairs.append((noisy_path, clean_path, noisy_path.stem))

    return pairs


def sidd_scene_number(capture_id: str) -> str:
    """Return the physical scene number of a SIDD capture.

    SIDD folder names follow `<instance>_<scene>_<phone>_<ISO>_<shutter>_<temperature>_<brightness>`,
    e.g. `0001_001_S6_00100_00060_3200_L` -> scene `"001"`. SIDD contains only ~10 physical scenes,
    each photographed many times with different phones / ISO / lighting. Splitting by capture
    folder therefore leaks the same scene content into both train and val; we split by scene.
    Falls back to the full capture id when the name does not follow the convention.
    """
    parts = capture_id.split("_")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return parts[1]
    return capture_id


def prepare_sidd_splits(
    raw_sidd_dir: Path,
    output_sidd_dir: Path,
    val_ratio: float = 0.2,
    train_tile_size: int = 512,
    val_patch_size: int = 256,
    val_patches_per_scene: int = 4,
    seed: int = 42,
) -> None:
    """Create leak-free scene-level train/val splits and fast local tiles for SIDD-Small.

    Full-resolution SIDD smartphone images (~4000x3000) are slow to decode repeatedly
    during random-patch training. This helper:
      1. Splits *physical scenes* (see `sidd_scene_number`) deterministically into train / val
         (~`val_ratio` of the scenes go to val), so no scene appears in both splits.
      2. Pre-tiles training scenes into `train_tile_size x train_tile_size` PNGs under
         `<output_sidd_dir>/train/{noisy,clean}/`.
      3. Extracts deterministic `val_patch_size x val_patch_size` validation patches under
         `<output_sidd_dir>/val/{noisy,clean}/`.
    """
    train_noisy_dir = output_sidd_dir / "train" / "noisy"
    train_clean_dir = output_sidd_dir / "train" / "clean"
    val_noisy_dir = output_sidd_dir / "val" / "noisy"
    val_clean_dir = output_sidd_dir / "val" / "clean"

    if count_images_in_dir(train_noisy_dir) > 0 and count_images_in_dir(val_noisy_dir) > 0:
        print(
            f"[SIDD-Small] Prepared splits already cached at {output_sidd_dir} "
            f"(train={count_images_in_dir(train_noisy_dir)}, val={count_images_in_dir(val_noisy_dir)})."
        )
        return

    pairs = _discover_raw_sidd_scene_pairs(raw_sidd_dir)
    if not pairs:
        raise FileNotFoundError(
            f"Could not find SIDD NOISY_SRGB / GT_SRGB pairs inside '{raw_sidd_dir}'. "
            "Please check the extracted directory structure."
        )

    scenes = sorted({sidd_scene_number(capture_id) for _, _, capture_id in pairs})
    if len(scenes) < 2:
        raise ValueError(
            f"Need at least 2 distinct SIDD scenes for a leak-free split, found {scenes}."
        )
    rng = random.Random(seed)
    shuffled_scenes = list(scenes)
    rng.shuffle(shuffled_scenes)
    num_val_scenes = min(len(scenes) - 1, max(1, int(round(len(scenes) * val_ratio))))
    val_scenes = set(shuffled_scenes[:num_val_scenes])

    val_pairs = [pair for pair in pairs if sidd_scene_number(pair[2]) in val_scenes]
    train_pairs = [pair for pair in pairs if sidd_scene_number(pair[2]) not in val_scenes]
    print(
        f"[SIDD-Small] {len(scenes)} physical scenes -> val scenes {sorted(val_scenes)} "
        f"({len(val_pairs)} captures), train {len(train_pairs)} captures."
    )

    for directory in (train_noisy_dir, train_clean_dir, val_noisy_dir, val_clean_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print(
        f"[SIDD-Small] Tiling {len(train_pairs)} train scenes ({train_tile_size}px) "
        f"and {len(val_pairs)} val scenes ({val_patch_size}px) ..."
    )

    train_tile_count = 0
    for noisy_path, clean_path, scene_id in tqdm(train_pairs, desc="SIDD train tiling"):
        with Image.open(noisy_path) as noisy_img, Image.open(clean_path) as clean_img:
            noisy_rgb = noisy_img.convert("RGB")
            clean_rgb = clean_img.convert("RGB")
            width, height = clean_rgb.size
            if noisy_rgb.size != clean_rgb.size:
                raise ValueError(
                    f"Mismatched SIDD image dimensions for {scene_id}: "
                    f"{noisy_rgb.size} vs {clean_rgb.size}"
                )

            tile_idx = 0
            for top in range(0, max(1, height - train_tile_size + 1), train_tile_size):
                for left in range(0, max(1, width - train_tile_size + 1), train_tile_size):
                    box = (
                        left,
                        top,
                        min(left + train_tile_size, width),
                        min(top + train_tile_size, height),
                    )
                    tile_name = f"{scene_id}_tile{tile_idx:03d}.png"
                    noisy_rgb.crop(box).save(train_noisy_dir / tile_name)
                    clean_rgb.crop(box).save(train_clean_dir / tile_name)
                    tile_idx += 1
                    train_tile_count += 1

    val_patch_count = 0
    for scene_index, (noisy_path, clean_path, scene_id) in enumerate(
        tqdm(val_pairs, desc="SIDD val patches")
    ):
        scene_rng = random.Random(seed + 10_000 + scene_index)
        with Image.open(noisy_path) as noisy_img, Image.open(clean_path) as clean_img:
            noisy_rgb = noisy_img.convert("RGB")
            clean_rgb = clean_img.convert("RGB")
            width, height = clean_rgb.size
            actual_w = min(val_patch_size, width)
            actual_h = min(val_patch_size, height)

            for patch_idx in range(val_patches_per_scene):
                left = scene_rng.randint(0, max(0, width - actual_w))
                top = scene_rng.randint(0, max(0, height - actual_h))
                box = (left, top, left + actual_w, top + actual_h)
                patch_name = f"{scene_id}_val{patch_idx:02d}.png"
                noisy_rgb.crop(box).save(val_noisy_dir / patch_name)
                clean_rgb.crop(box).save(val_clean_dir / patch_name)
                val_patch_count += 1

    print(
        f"[SIDD-Small] Done! Saved {train_tile_count} train tiles and "
        f"{val_patch_count} val patches under {output_sidd_dir}."
    )


def download_sidd_small(
    data_root: Path,
    kaggle_slug: str = DEFAULT_SIDD_KAGGLE_SLUG,
    prepare_splits: bool = True,
    seed: int = 42,
    sidd_zip: Optional[Path] = None,
) -> None:
    """Prepare SIDD-Small from a local official zip (preferred) or via Kaggle CLI, then split it."""
    sidd_dir = data_root / "SIDD_Small"
    raw_dir = sidd_dir / "raw"

    if sidd_zip is not None and not _discover_raw_sidd_scene_pairs(raw_dir):
        if not Path(sidd_zip).is_file():
            raise FileNotFoundError(f"--sidd-zip file not found: {sidd_zip}")
        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"[SIDD-Small] Extracting {sidd_zip} -> {raw_dir} ...")
        with zipfile.ZipFile(sidd_zip, "r") as archive:
            archive.extractall(raw_dir)

    if (
        count_images_in_dir(sidd_dir / "train" / "noisy") > 0
        and count_images_in_dir(sidd_dir / "val" / "noisy") > 0
    ):
        print(f"[SIDD-Small] Already cached and split at {sidd_dir}")
        return

    existing_pairs = _discover_raw_sidd_scene_pairs(sidd_dir)
    if not existing_pairs:
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        has_env_creds = bool(
            shutil.which("kaggle")
            and (
                kaggle_json.is_file()
                or ("KAGGLE_USERNAME" in __import__("os").environ and "KAGGLE_KEY" in __import__("os").environ)
            )
        )
        if not has_env_creds:
            print(
                "\n[SIDD-Small] Manual / Kaggle Authentication Required:\n"
                "  1. Generate an API token on Kaggle (Settings -> API -> Create New Token).\n"
                "  2. In Google Colab, upload `kaggle.json` to `~/.kaggle/kaggle.json` (chmod 600)\n"
                "     OR export `KAGGLE_USERNAME` and `KAGGLE_KEY`.\n"
                f"  3. Re-run: python -m src.data.download_datasets --data-root {data_root} --datasets sidd\n"
                "  Alternatively, download `SIDD_Small_sRGB_Only.zip` from the official SIDD site,\n"
                f"  extract it into '{raw_dir}', and re-run this command to generate leak-free splits.\n"
            )
            return

        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"[SIDD-Small] Downloading Kaggle dataset '{kaggle_slug}' to {raw_dir} ...")
        cmd = [
            "kaggle",
            "datasets",
            "download",
            "-d",
            kaggle_slug,
            "-p",
            str(raw_dir),
            "--unzip",
        ]
        subprocess.run(cmd, check=True)
        existing_pairs = _discover_raw_sidd_scene_pairs(raw_dir)

    if prepare_splits and existing_pairs:
        source_root = raw_dir if _discover_raw_sidd_scene_pairs(raw_dir) else sidd_dir
        prepare_sidd_splits(raw_sidd_dir=source_root, output_sidd_dir=sidd_dir, seed=seed)


def download_selected_datasets(
    data_root: Path,
    datasets: Iterable[str],
    sidd_kaggle_slug: str = DEFAULT_SIDD_KAGGLE_SLUG,
    prepare_sidd: bool = True,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
    sidd_zip: Optional[Path] = None,
) -> None:
    """Dispatch downloads for all requested dataset identifiers."""
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    normalized = [name.lower().strip() for name in datasets]
    if "all_synthetic" in normalized:
        normalized.extend(["div2k", "cbsd68", "kodak24", "urban100"])
    if "all" in normalized:
        normalized.extend(["div2k", "cbsd68", "kodak24", "urban100", "sidd"])

    seen: set[str] = set()
    for name in normalized:
        if name in seen or name in {"all", "all_synthetic"}:
            continue
        seen.add(name)

        if name == "div2k":
            download_div2k(data_root=data_root, include_val=True, cache_dir=cache_dir)
        elif name == "cbsd68":
            download_cbsd68(data_root=data_root, cache_dir=cache_dir)
        elif name == "kodak24":
            download_kodak24(data_root=data_root)
        elif name == "urban100":
            download_urban100(data_root=data_root, cache_dir=cache_dir)
        elif name == "sidd":
            download_sidd_small(
                data_root=data_root,
                kaggle_slug=sidd_kaggle_slug,
                prepare_splits=prepare_sidd,
                seed=seed,
                sidd_zip=sidd_zip,
            )
        else:
            raise ValueError(
                f"Unknown dataset '{name}'. Choose from: "
                "div2k, cbsd68, kodak24, urban100, sidd, all_synthetic, all."
            )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for dataset downloading and caching."""
    parser = argparse.ArgumentParser(
        description="Download and cache denoising benchmark datasets locally (e.g. /content/data)."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/content/data"),
        help="Target local directory to store extracted datasets (default: /content/data).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all_synthetic"],
        choices=["div2k", "cbsd68", "kodak24", "urban100", "sidd", "all_synthetic", "all"],
        help="Datasets to download (default: all_synthetic).",
    )
    parser.add_argument(
        "--sidd-kaggle-slug",
        type=str,
        default=DEFAULT_SIDD_KAGGLE_SLUG,
        help="Kaggle dataset slug used when downloading SIDD-Small.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Persistent archive cache (e.g. /content/drive/MyDrive/datasets_cache). Archives are "
        "downloaded once and copied from here in later Colab sessions.",
    )
    parser.add_argument(
        "--sidd-zip",
        type=Path,
        default=None,
        help="Path to the official SIDD_Small_sRGB_Only.zip (e.g. on Google Drive). Preferred over Kaggle.",
    )
    parser.add_argument(
        "--no-prepare-sidd",
        action="store_true",
        help="Skip tiling/splitting SIDD-Small after raw extraction.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic SIDD train/val scene split.",
    )
    return parser


def main() -> None:
    """Entry point for CLI dataset downloader."""
    args = build_arg_parser().parse_args()
    download_selected_datasets(
        data_root=args.data_root,
        datasets=args.datasets,
        sidd_kaggle_slug=args.sidd_kaggle_slug,
        prepare_sidd=not args.no_prepare_sidd,
        seed=args.seed,
        cache_dir=args.cache_dir,
        sidd_zip=args.sidd_zip,
    )


if __name__ == "__main__":
    main()
