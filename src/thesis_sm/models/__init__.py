"""Step 4B model registry and neural architectures."""

from thesis_sm.models import unet as _unet  # noqa: F401
from thesis_sm.models.registry import MODEL_REGISTRY, build_model, list_models, register_model
from thesis_sm.models.unet import Exp00ResAttnUNet

__all__ = [
    "Exp00ResAttnUNet",
    "MODEL_REGISTRY",
    "build_model",
    "list_models",
    "register_model",
]
