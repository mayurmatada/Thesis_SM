"""Model registry for selectable Step 4B downscaling architectures."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch.nn as nn

MODEL_REGISTRY: dict[str, type[nn.Module]] = {}


def register_model(name: str) -> Callable[[type[nn.Module]], type[nn.Module]]:
    """Decorator registering a Step 4B model class under a canonical architecture name."""

    def _decorator(cls: type[nn.Module]) -> type[nn.Module]:
        key = str(name).strip()
        if not key:
            raise ValueError("Model registry name cannot be empty")
        if key in MODEL_REGISTRY and MODEL_REGISTRY[key] is not cls:
            raise ValueError(f"Duplicate model registration for {key!r}")
        MODEL_REGISTRY[key] = cls
        return cls

    return _decorator


def list_models() -> list[str]:
    """Return sorted registered model architecture names."""
    return sorted(MODEL_REGISTRY.keys())


def build_model(name: str, **kwargs: Any) -> nn.Module:
    """Instantiate a registered Step 4B architecture by name."""
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model architecture {name!r}. Registered: {list_models()}")
    return MODEL_REGISTRY[name](**kwargs)
