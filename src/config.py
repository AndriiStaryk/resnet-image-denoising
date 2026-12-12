"""Typed configuration dataclasses and YAML loader for training and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import yaml

NoiseMode = Literal["fixed", "blind", "paired"]
LossName = Literal["mse", "charbonnier", "l1_ssim"]
PrecisionMode = Literal["bfloat16", "float16", "none"]

VALID_NOISE_MODES: tuple[str, ...] = ("fixed", "blind", "paired")
VALID_LOSS_NAMES: tuple[str, ...] = ("mse", "charbonnier", "l1_ssim")
VALID_PRECISION_MODES: tuple[str, ...] = ("bfloat16", "float16", "none")


@dataclass
class DataConfig:
    """Dataset paths, noise generation parameters, and DataLoader options."""

    data_root: Path = Path("/content/data")
    train_dir: Path = Path("/content/data/DIV2K/train")
    # Held-out validation set used for `best.pt` selection. Must NOT be a test benchmark
    # (CBSD68 / Kodak24 / Urban100), otherwise test numbers are optimistically biased.
    val_dir: Path = Path("/content/data/DIV2K/val")
    patch_size: int = 128
    patches_per_image: int = 16
    noise_mode: NoiseMode = "fixed"
    sigma: float = 25.0
    sigma_min: float = 5.0
    sigma_max: float = 55.0
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    # Validation: center crop size (None = full resolution) and number of images (None = all).
    val_crop_size: Optional[int] = 256
    val_max_images: Optional[int] = 40
    # Decode all train/val images once into a uint8 RAM cache (~7 GB for DIV2K-train).
    # Disable with `--no-ram-cache` on low-RAM runtimes; training will then be CPU-bound.
    cache_in_ram: bool = True

    def __post_init__(self) -> None:
        self.data_root = Path(self.data_root)
        self.train_dir = Path(self.train_dir)
        self.val_dir = Path(self.val_dir)

        if self.noise_mode not in VALID_NOISE_MODES:
            raise ValueError(
                f"Invalid noise_mode '{self.noise_mode}'. Must be one of {VALID_NOISE_MODES}."
            )
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}.")
        if self.patches_per_image <= 0:
            raise ValueError(
                f"patches_per_image must be positive, got {self.patches_per_image}."
            )
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if self.sigma < 0.0:
            raise ValueError(f"sigma must be non-negative, got {self.sigma}.")
        if self.val_crop_size is not None and self.val_crop_size <= 0:
            self.val_crop_size = None
        if self.val_max_images is not None and self.val_max_images <= 0:
            self.val_max_images = None
        if self.sigma_min < 0.0 or self.sigma_max < self.sigma_min:
            raise ValueError(
                f"Invalid blind noise range [{self.sigma_min}, {self.sigma_max}]."
            )


@dataclass
class ModelConfig:
    """Architecture selection and model constructor hyperparameters."""

    name: str = "resnet_denoiser"
    in_channels: int = 3
    out_channels: int = 3
    hidden_channels: int = 64
    depth: int = 17
    use_batchnorm: bool = True
    extra_kwargs: dict[str, Any] = field(default_factory=dict)

    def to_model_kwargs(self) -> dict[str, Any]:
        """Convert configuration fields into keyword arguments for `build_model`."""
        kwargs: dict[str, Any] = {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "hidden_channels": self.hidden_channels,
            "depth": self.depth,
            "use_batchnorm": self.use_batchnorm,
        }
        kwargs.update(self.extra_kwargs)
        return kwargs


@dataclass
class TrainConfig:
    """Optimization, mixed precision, checkpointing, and diagnostic options."""

    epochs: int = 50
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-6
    weight_decay: float = 1e-4
    loss_name: LossName = "mse"
    ssim_weight: float = 0.1
    charbonnier_eps: float = 1e-3
    grad_clip_norm: float = 1.0
    mixed_precision: PrecisionMode = "bfloat16"
    checkpoint_dir: Path = Path(
        "/content/drive/MyDrive/resnet-image-denoising/checkpoints"
    )
    save_every_epochs: int = 0  # 0 = keep only best.pt + latest.pt (saves Drive space)
    val_every_epochs: int = 1
    log_grad_norms: bool = False
    grad_norm_every: int = 20  # Record per-layer gradient norms every N optimizer steps.
    channels_last: bool = True  # NHWC memory format: faster cuDNN convs on Ampere/Ada GPUs.
    compile_model: bool = False  # Optional `torch.compile` (slower start-up, faster steps).

    def __post_init__(self) -> None:
        self.checkpoint_dir = Path(self.checkpoint_dir)
        if self.loss_name not in VALID_LOSS_NAMES:
            raise ValueError(
                f"Invalid loss_name '{self.loss_name}'. Must be one of {VALID_LOSS_NAMES}."
            )
        if self.mixed_precision not in VALID_PRECISION_MODES:
            raise ValueError(
                f"Invalid mixed_precision '{self.mixed_precision}'. "
                f"Must be one of {VALID_PRECISION_MODES}."
            )
        if self.grad_norm_every <= 0:
            raise ValueError(f"grad_norm_every must be positive, got {self.grad_norm_every}.")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}.")
        if self.learning_rate <= 0.0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}."
            )


@dataclass
class WandbConfig:
    """Weights & Biases experiment tracking configuration."""

    enabled: bool = False
    project: str = "resnet-image-denoising"
    entity: Optional[str] = None
    run_name: Optional[str] = None
    tags: list[str] = field(default_factory=list)


@dataclass
class ExperimentConfig:
    """Top-level strongly typed experiment configuration."""

    experiment_name: str = "exp1_resnet17_sigma25"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    def to_serializable_dict(self) -> dict[str, Any]:
        """Convert config tree to pure Python primitives (strings/floats/ints) for YAML/JSON/checkpoints."""
        raw_dict = asdict(self)
        return _stringify_paths(raw_dict)


def _stringify_paths(obj: Any) -> Any:
    """Recursively convert `Path` instances inside nested dicts/lists into strings."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {key: _stringify_paths(val) for key, val in obj.items()}
    if isinstance(obj, list):
        return [_stringify_paths(item) for item in obj]
    return obj


def load_config(config_path: Optional[Path | str] = None) -> ExperimentConfig:
    """Load an `ExperimentConfig` from a YAML file, falling back to defaults for omitted fields."""
    if config_path is None:
        return ExperimentConfig()

    resolved_path = Path(config_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")

    with resolved_path.open("r", encoding="utf-8") as handle:
        raw_yaml: dict[str, Any] = yaml.safe_load(handle) or {}

    data_cfg = DataConfig(**raw_yaml.get("data", {}))
    model_cfg = ModelConfig(**raw_yaml.get("model", {}))
    train_cfg = TrainConfig(**raw_yaml.get("train", {}))
    wandb_cfg = WandbConfig(**raw_yaml.get("wandb", {}))

    return ExperimentConfig(
        experiment_name=raw_yaml.get("experiment_name", "exp1_resnet17_sigma25"),
        seed=int(raw_yaml.get("seed", 42)),
        data=data_cfg,
        model=model_cfg,
        train=train_cfg,
        wandb=wandb_cfg,
    )


def save_config(config: ExperimentConfig, output_path: Path | str) -> Path:
    """Save an `ExperimentConfig` as a formatted YAML file."""
    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            config.to_serializable_dict(),
            handle,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )
    return resolved_path
