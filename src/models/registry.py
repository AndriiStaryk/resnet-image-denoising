"""Central model registry and factory `build_model(model_name, **model_kwargs)`."""

from __future__ import annotations

import inspect
from typing import Any, Callable, TypeVar

from src.models.base import BaseDenoiser
from src.models.bm3d_wrapper import BM3DWrapper
from src.models.dncnn import DnCNN
from src.models.nafnet_lite import NAFNetLite
from src.models.plain_cnn import PlainCNN
from src.models.res_unet import ResUNet
from src.models.resnet_denoiser import ResNetDenoiser

ModelType = TypeVar("ModelType", bound=BaseDenoiser)

_MODEL_REGISTRY: dict[str, type[BaseDenoiser]] = {}

# Shared config defaults that may be passed generically by `ModelConfig.to_model_kwargs()`
# even when a specific architecture (e.g., ResUNet, NAFNetLite, BM3DWrapper) does not use them.
_OPTIONAL_SHARED_CONFIG_KEYS: frozenset[str] = frozenset(
    {"in_channels", "out_channels", "hidden_channels", "depth", "use_batchnorm"}
)

_MODEL_ALIASES: dict[str, str] = {
    "plaincnn": "plain_cnn",
    "plain": "plain_cnn",
    "dncnn": "dncnn",
    "resnet": "resnet_denoiser",
    "resnetdenoiser": "resnet_denoiser",
    "resnet_denoiser": "resnet_denoiser",
    "resunet": "res_unet",
    "res_unet": "res_unet",
    "nafnet": "nafnet_lite",
    "nafnetlite": "nafnet_lite",
    "nafnet_lite": "nafnet_lite",
    "bm3d": "bm3d",
}


def _normalize_model_name(model_name: str) -> str:
    cleaned = model_name.strip().lower().replace("-", "_")
    return _MODEL_ALIASES.get(cleaned, cleaned)


def register_model(name: str) -> Callable[[type[ModelType]], type[ModelType]]:
    """Decorator to register a `BaseDenoiser` subclass under a canonical identifier."""

    def _decorator(cls: type[ModelType]) -> type[ModelType]:
        canonical = _normalize_model_name(name)
        if not issubclass(cls, BaseDenoiser):
            raise TypeError(f"Registered model '{cls.__name__}' must inherit from BaseDenoiser.")
        _MODEL_REGISTRY[canonical] = cls
        return cls

    return _decorator


def list_registered_models() -> list[str]:
    """Return sorted list of canonical registered denoiser names."""
    return sorted(_MODEL_REGISTRY.keys())


def build_model(model_name: str, **model_kwargs: Any) -> BaseDenoiser:
    """Instantiate any registered denoiser by name with validated constructor arguments.

    Args:
        model_name: Architecture identifier (e.g. `"plain_cnn"`, `"dncnn"`, `"resnet_denoiser"`,
            `"res_unet"`, `"nafnet_lite"`, `"bm3d"`).
        **model_kwargs: Architecture constructor parameters. Generic `ModelConfig` keys that do not
            apply to a given architecture (such as `depth` for `ResUNet`) are filtered safely, while
            typos in custom keyword arguments still raise an explicit `TypeError`.
    """
    canonical = _normalize_model_name(model_name)
    if canonical not in _MODEL_REGISTRY:
        available = ", ".join(list_registered_models())
        raise ValueError(
            f"Unknown model_name '{model_name}' (normalized: '{canonical}'). "
            f"Available models: [{available}]."
        )

    model_cls = _MODEL_REGISTRY[canonical]
    signature = inspect.signature(model_cls.__init__)
    accepts_var_kwargs = any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )

    if accepts_var_kwargs:
        return model_cls(**model_kwargs)

    valid_params = {
        param_name
        for param_name in signature.parameters
        if param_name != "self"
    }

    filtered_kwargs: dict[str, Any] = {}
    for key, value in model_kwargs.items():
        if key in valid_params:
            filtered_kwargs[key] = value
        elif key not in _OPTIONAL_SHARED_CONFIG_KEYS:
            raise TypeError(
                f"Model '{canonical}' ({model_cls.__name__}) received unexpected keyword "
                f"argument '{key}'. Accepted arguments: {sorted(valid_params)}."
            )

    return model_cls(**filtered_kwargs)


# Register all core and modern project architectures
register_model("plain_cnn")(PlainCNN)
register_model("dncnn")(DnCNN)
register_model("resnet_denoiser")(ResNetDenoiser)
register_model("res_unet")(ResUNet)
register_model("nafnet_lite")(NAFNetLite)
register_model("bm3d")(BM3DWrapper)
