"""Step 4B model registry and neural architectures."""

from thesis_sm.models import hydro_st_net as _hydro_st_net  # noqa: F401
from thesis_sm.models import local_unet as _local_unet  # noqa: F401
from thesis_sm.models import mega_sm_net as _mega_sm_net  # noqa: F401
from thesis_sm.models import temporal_unet as _temporal_unet  # noqa: F401
from thesis_sm.models import unet as _unet  # noqa: F401
from thesis_sm.models.hydro_st_net import HydroSTNet
from thesis_sm.models.local_unet import (
    LocalResAttnUNet,
    LowRankClimateSoilPrior,
    PostNormDualFiLM,
    apply_porosity_head,
)
from thesis_sm.models.mega_sm_net import MegaSMNet
from thesis_sm.models.registry import MODEL_REGISTRY, build_model, list_models, register_model
from thesis_sm.models.temporal_unet import LocalResAttnUNetTCN
from thesis_sm.models.unet import Exp00ResAttnUNet

__all__ = [
    "Exp00ResAttnUNet",
    "HydroSTNet",
    "LocalResAttnUNet",
    "LocalResAttnUNetTCN",
    "LowRankClimateSoilPrior",
    "MODEL_REGISTRY",
    "MegaSMNet",
    "PostNormDualFiLM",
    "apply_porosity_head",
    "build_model",
    "list_models",
    "register_model",
]
