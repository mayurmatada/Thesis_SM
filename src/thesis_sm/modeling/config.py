"""Typed dataclass configuration and YAML loader for Step 4B downscaling experiments."""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import yaml


def _serialize_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {k: _serialize_value(v) for k, v in asdict(value).items()}
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (tuple, list)):
        return [_serialize_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    return value


@dataclass
class DataPathsConfig:
    """Paths to pipeline config, compiled base arrays, downscale contract, and outputs."""

    pipeline_config: Path = Path("configs/oklahoma.yaml")
    compiled_dir: Path = Path("Data/Oklahoma/Compiled")
    downscale_dir: Path = Path("Data/Oklahoma/Compiled/downscale")
    proxies_dir: Path = Path("Data/Oklahoma/Compiled/downscale/proxies")
    checkpoints_dir: Path = Path("Checkpoints/Step4B/exp00")
    outputs_dir: Path = Path("Outputs/Step4B/exp00")
    mlflow_db: Path = Path("Outputs/Step4B/mlflow.db")
    n_folds: int = 5
    block_size_9km: int = 9
    min_valid_frac_9km: float = 0.5

    def __post_init__(self) -> None:
        self.pipeline_config = Path(self.pipeline_config)
        self.compiled_dir = Path(self.compiled_dir)
        self.downscale_dir = Path(self.downscale_dir)
        self.proxies_dir = Path(self.proxies_dir)
        self.checkpoints_dir = Path(self.checkpoints_dir)
        self.outputs_dir = Path(self.outputs_dir)
        self.mlflow_db = Path(self.mlflow_db)
        if self.n_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {self.n_folds}")
        if self.block_size_9km < 1:
            raise ValueError(f"block_size_9km must be >= 1, got {self.block_size_9km}")
        if not (0.0 <= self.min_valid_frac_9km <= 1.0):
            raise ValueError(f"min_valid_frac_9km must be in [0, 1], got {self.min_valid_frac_9km}")

    @property
    def baselines_dir(self) -> Path:
        """Directory storing Phase 2 baseline evaluation metrics and predictions."""
        return self.outputs_dir.parent / "baselines"

    @property
    def stage1_lgbm_dir(self) -> Path:
        """Directory storing Stage 1 LightGBM tuning, models, and sanity diagnostics."""
        return self.outputs_dir.parent / "stage1_lgbm"


@dataclass
class ModelConfig:
    """Architecture hyperparameters for Step 4B downscaling backbones."""

    arch: str = "exp00_res_attn_unet"
    in_channels: int = 30
    out_channels: int = 1
    channels: tuple[int, ...] = (32, 64, 128, 256)
    norm_groups: int = 8
    decoder_dropout: float = 0.15
    pad_multiple: int = 16
    activation_checkpointing: bool = False

    def __post_init__(self) -> None:
        self.channels = tuple(int(c) for c in self.channels)
        if self.in_channels < 1 or self.out_channels < 1:
            raise ValueError(f"in_channels and out_channels must be >= 1, got {self.in_channels}, {self.out_channels}")
        if len(self.channels) < 2 or any(c < 1 for c in self.channels):
            raise ValueError(f"channels must contain >= 2 positive ints, got {self.channels}")
        if self.norm_groups < 1:
            raise ValueError(f"norm_groups must be >= 1, got {self.norm_groups}")
        if not (0.0 <= self.decoder_dropout < 1.0):
            raise ValueError(f"decoder_dropout must be in [0, 1), got {self.decoder_dropout}")
        if self.pad_multiple < 1 or (self.pad_multiple & (self.pad_multiple - 1)) != 0:
            raise ValueError(f"pad_multiple must be a positive power of 2, got {self.pad_multiple}")


@dataclass
class Stage1LGBMConfig:
    """Stage 1 fold-strict 9 km -> 1 km LightGBM proxy hyperparameters."""

    max_depth_grid: tuple[int, ...] = (6, 8)
    min_child_samples_grid: tuple[int, ...] = (50, 100, 200)
    num_leaves_by_depth: dict[int, int] = field(default_factory=lambda: {6: 31, 8: 63})
    n_estimators: int = 600
    learning_rate: float = 0.05
    colsample_bytree: float = 0.8
    subsample: float = 0.8
    subsample_freq: int = 1
    reg_lambda: float = 1.0
    max_train_rows: int = 500_000
    proxy_dtype: str = "float32"
    n_jobs: int = 4

    def __post_init__(self) -> None:
        self.max_depth_grid = tuple(int(v) for v in self.max_depth_grid)
        self.min_child_samples_grid = tuple(int(v) for v in self.min_child_samples_grid)
        self.num_leaves_by_depth = {int(k): int(v) for k, v in self.num_leaves_by_depth.items()}
        if self.n_estimators < 1 or self.learning_rate <= 0.0:
            raise ValueError("n_estimators must be >= 1 and learning_rate > 0")
        if not (0.0 < self.colsample_bytree <= 1.0) or not (0.0 < self.subsample <= 1.0):
            raise ValueError("colsample_bytree and subsample must be in (0, 1]")
        if self.proxy_dtype not in ("float16", "float32"):
            raise ValueError(f"proxy_dtype must be 'float16' or 'float32', got {self.proxy_dtype!r}")


@dataclass
class Stage1UNetConfig:
    """Stage 1 dense proxy pretraining schedule and loss configuration."""

    epochs: int = 30
    warmup_epochs: int = 2
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    huber_delta: float = 0.02
    w_ssim: float = 0.15
    ssim_window_size: int = 11
    ssim_data_range: float = 0.5
    smap_dropout_prob: float = 0.20
    early_stop_patience: int = 7
    save_every_steps: int = 200

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.warmup_epochs < 0:
            raise ValueError("epochs must be >= 1 and warmup_epochs >= 0")
        if self.lr <= 0.0 or self.min_lr < 0.0:
            raise ValueError("lr must be > 0 and min_lr >= 0")
        if not (0.0 <= self.smap_dropout_prob <= 1.0):
            raise ValueError(f"smap_dropout_prob must be in [0, 1], got {self.smap_dropout_prob}")
        if self.huber_delta <= 0.0 or self.w_ssim < 0.0:
            raise ValueError("huber_delta must be > 0 and w_ssim >= 0")
        if self.ssim_window_size < 3 or self.ssim_window_size % 2 == 0:
            raise ValueError(f"ssim_window_size must be an odd int >= 3, got {self.ssim_window_size}")


@dataclass
class Stage2UNetConfig:
    """Stage 2 sparse ground fine-tuning, inner sweep, and composite loss config."""

    epochs: int = 25
    freeze_encoder_levels: tuple[int, ...] = (0, 1, 2)
    freeze_bottleneck: bool = False
    freeze_decoder_levels: tuple[int, ...] = ()
    decoder_dropout_override: float | None = None
    encoder_deep_lr: float = 1e-6
    encoder_deep_min_lr: float = 1e-7
    decoder_lr: float = 1e-5
    decoder_min_lr: float = 1e-6
    lr_scheduler: str = "cosine"
    warmup_epochs: int = 0
    plateau_factor: float = 0.5
    plateau_patience: int = 2
    plateau_min_delta: float = 1e-4
    plateau_cooldown: int = 0
    reset_head_to_zero: bool = False
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    huber_delta: float = 0.02
    lambda_station: float = 1.0
    lambda_mass: float = 0.5
    lambda_anom: float = 0.5
    lambda_bnd: float = 1.0
    lambda_tv: float = 0.0
    lambda_delta: float = 0.0
    lambda_mass_grid: tuple[float, ...] = (0.2, 0.5, 1.0)
    lambda_anom_grid: tuple[float, ...] = (0.25, 0.5, 1.0)
    inner_val_fold: int = 1
    inner_r2_9km_min: float = 0.95
    bias_ema_momentum: float = 0.95
    year_stratified_sampling: bool = True
    early_stop_patience: int = 7
    inner_max_porosity_viol: float = 0.01
    patch_size: int | None = None
    spatial_augment: bool = False
    station_dropout_prob: float = 0.0
    save_every_steps: int = 200

    def __post_init__(self) -> None:
        self.freeze_encoder_levels = tuple(int(i) for i in self.freeze_encoder_levels)
        self.freeze_decoder_levels = tuple(int(i) for i in self.freeze_decoder_levels)
        self.lambda_mass_grid = tuple(float(v) for v in self.lambda_mass_grid)
        self.lambda_anom_grid = tuple(float(v) for v in self.lambda_anom_grid)
        if self.decoder_dropout_override is not None:
            self.decoder_dropout_override = float(self.decoder_dropout_override)
            if not (0.0 <= self.decoder_dropout_override < 1.0):
                raise ValueError(f"decoder_dropout_override must be in [0, 1), got {self.decoder_dropout_override}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.encoder_deep_lr <= 0.0 or self.decoder_lr <= 0.0:
            raise ValueError("Stage 2 learning rates must be > 0")
        if self.encoder_deep_min_lr < 0.0 or self.decoder_min_lr < 0.0:
            raise ValueError("Stage 2 minimum learning rates must be >= 0")
        self.lr_scheduler = str(self.lr_scheduler).strip().lower()
        if self.lr_scheduler not in ("cosine", "warmup_cosine", "plateau"):
            raise ValueError(
                f"lr_scheduler must be 'cosine', 'warmup_cosine', or 'plateau', got {self.lr_scheduler!r}"
            )
        self.warmup_epochs = int(self.warmup_epochs)
        if self.warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {self.warmup_epochs}")
        self.plateau_factor = float(self.plateau_factor)
        if not (0.0 < self.plateau_factor < 1.0):
            raise ValueError(f"plateau_factor must be in (0, 1), got {self.plateau_factor}")
        self.plateau_patience = int(self.plateau_patience)
        if self.plateau_patience < 0:
            raise ValueError(f"plateau_patience must be >= 0, got {self.plateau_patience}")
        self.plateau_min_delta = float(self.plateau_min_delta)
        if self.plateau_min_delta < 0.0:
            raise ValueError(f"plateau_min_delta must be >= 0, got {self.plateau_min_delta}")
        self.plateau_cooldown = int(self.plateau_cooldown)
        if self.plateau_cooldown < 0:
            raise ValueError(f"plateau_cooldown must be >= 0, got {self.plateau_cooldown}")
        self.reset_head_to_zero = bool(self.reset_head_to_zero)
        if (
            self.huber_delta <= 0.0
            or self.lambda_station < 0.0
            or self.lambda_mass < 0.0
            or self.lambda_anom < 0.0
            or self.lambda_bnd < 0.0
            or self.lambda_tv < 0.0
            or self.lambda_delta < 0.0
        ):
            raise ValueError("Loss weights must be non-negative and huber_delta > 0")
        if not (0.0 <= self.bias_ema_momentum < 1.0):
            raise ValueError(f"bias_ema_momentum must be in [0, 1), got {self.bias_ema_momentum}")
        if self.early_stop_patience < 0:
            raise ValueError(f"early_stop_patience must be >= 0, got {self.early_stop_patience}")
        if not (0.0 <= self.inner_max_porosity_viol <= 1.0):
            raise ValueError(f"inner_max_porosity_viol must be in [0, 1], got {self.inner_max_porosity_viol}")
        if self.patch_size is not None:
            self.patch_size = int(self.patch_size)
            if self.patch_size < 16:
                raise ValueError(f"patch_size must be >= 16 when set, got {self.patch_size}")
        if not (0.0 <= float(self.station_dropout_prob) < 1.0):
            raise ValueError(f"station_dropout_prob must be in [0, 1), got {self.station_dropout_prob}")


@dataclass
class ExtraSidecarConfig:
    """Configuration for one extra multi-modal sidecar group."""

    name: str
    dir: Path
    channels: tuple[str, ...] = ()
    pixel_z_channels: tuple[str, ...] = ()
    modality_group: str = "extra"
    modality_dropout_prob: float = 0.0

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.dir = Path(self.dir)
        self.channels = tuple(str(c) for c in self.channels)
        self.pixel_z_channels = tuple(str(c) for c in self.pixel_z_channels)
        self.modality_group = str(self.modality_group).strip() or "extra"
        self.modality_dropout_prob = float(self.modality_dropout_prob)
        if not (0.0 <= self.modality_dropout_prob < 1.0):
            raise ValueError(f"modality_dropout_prob must be in [0, 1), got {self.modality_dropout_prob}")


@dataclass
class V2TrainConfig:
    """End-to-end training & architecture config for EXP-00 v2 (LocalResAttnUNet / HydroSTNet)."""

    arch: str = "hydro_st_net"
    in_channels: int = 25
    seq_len: int = 14
    patch_size: int = 32
    slab_days: int = 96
    hidden_channels: int = 64
    unet_channels: tuple[int, ...] = (32, 64)
    temporal_channels: int = 32
    temporal_dilations: tuple[int, ...] = (1, 2, 4)
    temporal_fusion: str = "dual"
    temporal_channel_set: str = "hydro_core"
    norm_groups: int = 8
    pad_multiple: int = 8
    temporal_dropout: float = 0.15
    spatial_dropout: float = 0.20
    use_static_film: bool = False
    use_spca: bool = False
    spca_mode: str = "binary"
    pixel_day_average_loss: bool = False
    static_noise_std: float = 0.15
    static_dropout: float = 0.30
    static_weight_decay: float = 0.10
    static_lr_scale: float = 0.5
    film_mode: str = "pre_norm"
    use_climate_prior: bool = False
    prior_noise_std: float = 0.05
    prior_weight_decay: float = 0.10
    porosity_head_mode: str = "sigmoid"
    head_temperature: float = 1.5

    epochs: int = 30
    warmup_epochs: int = 2
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    batch_size: int = 16
    grad_accum_steps: int = 1
    eval_batch_size: int = 4

    huber_delta: float = 0.04
    huber_weight: float = 1.0
    mse_weight: float = 0.5
    lambda_station: float = 1.0
    lambda_anom: float = 1.0
    lambda_kge: float = 0.0
    tail_weight_alpha: float = 0.0
    tail_dry_thresh: float = 0.15
    tail_wet_thresh: float = 0.38
    lambda_9km_corr: float = 0.15
    lambda_mass_raw: float = 0.0
    lambda_tv: float = 0.002

    bias_ema_momentum: float = 0.95
    year_stratified_sampling: bool = True
    spatial_augment: bool = True
    station_dropout_prob: float = 0.20
    early_stop_patience: int = 8
    inner_val_fold: int = 1
    min_pearson_r_9km: float = 0.90
    min_r2_9km: float | None = None
    save_every_steps: int = 200
    extra_feature_dir: Path | None = None
    extra_feature_channels: tuple[str, ...] = ()
    extra_sidecars: tuple[ExtraSidecarConfig, ...] = ()
    extra_static_path: Path | None = None
    extra_static_channels: tuple[str, ...] = ()
    keep_effective_batch_size: bool = False
    modality_dropout_prob: float = 0.0
    eval_every_epochs: int | None = None
    inner_eval_stride: int | None = None

    def __post_init__(self) -> None:
        self.unet_channels = tuple(int(c) for c in self.unet_channels)
        self.temporal_channels = int(self.temporal_channels)
        self.temporal_dilations = tuple(int(d) for d in self.temporal_dilations)
        self.temporal_fusion = str(self.temporal_fusion).strip().lower()
        self.temporal_channel_set = str(self.temporal_channel_set).strip().lower()
        if self.temporal_channels < 4:
            raise ValueError(f"temporal_channels must be >= 4, got {self.temporal_channels}")
        if self.temporal_fusion not in ("dual", "bottleneck", "fullres"):
            raise ValueError(
                f"temporal_fusion must be 'dual', 'bottleneck', or 'fullres', got {self.temporal_fusion!r}"
            )
        if self.temporal_channel_set not in ("hydro_core", "smap_only", "weather_lst", "all"):
            raise ValueError(
                f"temporal_channel_set must be 'hydro_core', 'smap_only', 'weather_lst', or 'all', got {self.temporal_channel_set!r}"
            )
        if self.eval_every_epochs is not None:
            self.eval_every_epochs = int(self.eval_every_epochs)
            if self.eval_every_epochs < 1:
                raise ValueError(f"eval_every_epochs must be >= 1, got {self.eval_every_epochs}")
        if self.inner_eval_stride is not None:
            self.inner_eval_stride = int(self.inner_eval_stride)
            if self.inner_eval_stride < 1:
                raise ValueError(f"inner_eval_stride must be >= 1, got {self.inner_eval_stride}")
        self.extra_feature_dir = Path(self.extra_feature_dir) if self.extra_feature_dir is not None else None
        self.extra_feature_channels = tuple(str(c) for c in self.extra_feature_channels)
        if self.extra_feature_channels and self.extra_feature_dir is None:
            raise ValueError("extra_feature_dir must be set when extra_feature_channels is non-empty")
        normalized_sidecars: list[ExtraSidecarConfig] = []
        for sc in self.extra_sidecars:
            if isinstance(sc, ExtraSidecarConfig):
                normalized_sidecars.append(sc)
            elif isinstance(sc, dict):
                normalized_sidecars.append(ExtraSidecarConfig(**sc))
            else:
                raise TypeError(f"Unsupported extra_sidecars entry type: {type(sc).__name__}")
        self.extra_sidecars = tuple(normalized_sidecars)
        self.extra_static_path = Path(self.extra_static_path) if self.extra_static_path is not None else None
        self.extra_static_channels = tuple(str(c) for c in self.extra_static_channels)
        self.keep_effective_batch_size = bool(self.keep_effective_batch_size)
        self.modality_dropout_prob = float(self.modality_dropout_prob)
        if not (0.0 <= self.modality_dropout_prob < 1.0):
            raise ValueError(f"modality_dropout_prob must be in [0, 1), got {self.modality_dropout_prob}")
        if self.seq_len < 1 or self.patch_size < 16 or self.slab_days < self.seq_len:
            raise ValueError("Invalid seq_len / patch_size / slab_days in V2TrainConfig")
        if self.epochs < 1 or self.lr <= 0.0:
            raise ValueError("epochs must be >= 1 and lr > 0")
        if self.static_lr_scale <= 0.0:
            raise ValueError(f"static_lr_scale must be > 0, got {self.static_lr_scale}")
        self.spca_mode = str(self.spca_mode).strip().lower()
        if self.spca_mode not in ("binary", "network", "sensor_family", "sensor_family_v2"):
            raise ValueError(
                f"spca_mode must be 'binary', 'network', 'sensor_family', or 'sensor_family_v2', got {self.spca_mode!r}"
            )
        if self.pixel_day_average_loss and (
            not self.use_spca or self.spca_mode not in ("sensor_family", "sensor_family_v2")
        ):
            raise ValueError(
                "pixel_day_average_loss requires use_spca=true and spca_mode in ('sensor_family', 'sensor_family_v2')"
            )
        self.film_mode = str(self.film_mode).strip().lower()
        if self.film_mode not in ("pre_norm", "post_norm_dual"):
            raise ValueError(f"film_mode must be 'pre_norm' or 'post_norm_dual', got {self.film_mode!r}")
        self.porosity_head_mode = str(self.porosity_head_mode).strip().lower()
        if self.porosity_head_mode not in ("sigmoid", "linear_clamped", "temp_sigmoid"):
            raise ValueError(
                f"porosity_head_mode must be 'sigmoid', 'linear_clamped', or 'temp_sigmoid', got {self.porosity_head_mode!r}"
            )
        if float(self.head_temperature) <= 0.0:
            raise ValueError(f"head_temperature must be > 0, got {self.head_temperature}")
        if float(self.huber_weight) < 0.0 or float(self.lambda_kge) < 0.0 or float(self.tail_weight_alpha) < 0.0:
            raise ValueError("huber_weight, lambda_kge, and tail_weight_alpha must be >= 0")
        if float(self.tail_dry_thresh) >= float(self.tail_wet_thresh):
            raise ValueError(
                f"tail_dry_thresh ({self.tail_dry_thresh}) must be < tail_wet_thresh ({self.tail_wet_thresh})"
            )


@dataclass
class RuntimeConfig:
    """Explicit batching, compilation, and MLflow logging runtime settings."""

    seed: int = 42
    deterministic: bool = False
    micro_batch_size: int = 4
    grad_accum_steps: int = 4
    loader_threads: int = 3
    loader_prefetch: int = 4
    use_amp: bool = True
    use_channels_last: bool = True
    use_compile: bool = True
    patch_buffer_ram_gb: float = 1.6
    full_grid_cache_ram_gb: float = 2.0
    mlflow_experiment: str = "Thesis_SM_Step4B"
    progress_log_path: Path = Path("/tmp/thesis_sm_progress.log")
    hardware_profile: str = "auto"
    ram_resident: bool | None = None
    amp_dtype: str = "auto"
    drive_sync_dir: Path | None = None
    tensorboard_dir: Path | None = None
    force_compile: bool | None = None

    def __post_init__(self) -> None:
        self.progress_log_path = Path(self.progress_log_path)
        self.hardware_profile = str(self.hardware_profile).strip().lower()
        self.amp_dtype = str(self.amp_dtype).strip().lower()
        self.drive_sync_dir = Path(self.drive_sync_dir) if self.drive_sync_dir is not None else None
        self.tensorboard_dir = Path(self.tensorboard_dir) if self.tensorboard_dir is not None else None
        if self.force_compile is not None:
            self.force_compile = bool(self.force_compile)
        if self.ram_resident is not None:
            self.ram_resident = bool(self.ram_resident)
        self.micro_batch_size = int(self.micro_batch_size)
        self.grad_accum_steps = int(self.grad_accum_steps)
        self.patch_buffer_ram_gb = float(self.patch_buffer_ram_gb)
        self.full_grid_cache_ram_gb = float(self.full_grid_cache_ram_gb)
        if self.micro_batch_size < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {self.micro_batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.loader_threads < 1 or self.loader_prefetch < 1:
            raise ValueError("loader_threads and loader_prefetch must be >= 1")
        if self.patch_buffer_ram_gb <= 0.0:
            raise ValueError(f"patch_buffer_ram_gb must be > 0, got {self.patch_buffer_ram_gb}")
        if self.full_grid_cache_ram_gb < 0.0:
            raise ValueError(f"full_grid_cache_ram_gb must be >= 0, got {self.full_grid_cache_ram_gb}")

    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps


@dataclass
class TemporalHoldoutConfig:
    """Single train/test date split for interannual generalization."""

    train_start_date: str = "2015-03-31"
    train_end_date: str = "2024-12-31"
    test_start_date: str = "2025-01-01"
    test_end_date: str = "2025-12-31"
    preprocessing_chunk_days: int = 32

    def __post_init__(self) -> None:
        dates = (
            dt.date.fromisoformat(self.train_start_date),
            dt.date.fromisoformat(self.train_end_date),
            dt.date.fromisoformat(self.test_start_date),
            dt.date.fromisoformat(self.test_end_date),
        )
        if dates[0] > dates[1] or dates[2] > dates[3] or dates[1] >= dates[2]:
            raise ValueError("Temporal holdout dates must be ordered, non-overlapping train then test ranges")
        if self.preprocessing_chunk_days < 1:
            raise ValueError("preprocessing_chunk_days must be >= 1")


@dataclass
class ExperimentConfig:
    """Top-level Step 4B experiment configuration."""

    name: str = "exp00_unet"
    description: str = "EXP-00 Reference 32-base Residual Attention U-Net"
    data: DataPathsConfig = field(default_factory=DataPathsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    stage1_lgbm: Stage1LGBMConfig = field(default_factory=Stage1LGBMConfig)
    stage1_unet: Stage1UNetConfig = field(default_factory=Stage1UNetConfig)
    stage2_unet: Stage2UNetConfig = field(default_factory=Stage2UNetConfig)
    v2: V2TrainConfig = field(default_factory=V2TrainConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    temporal_holdout: TemporalHoldoutConfig = field(default_factory=TemporalHoldoutConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON/YAML-compatible dictionary."""
        return _serialize_value(self)


def _rebase_extra_path(path: Path, extra_features_dir: Path) -> Path:
    """Rebase a legacy/default extra_features path onto `extra_features_dir` preserving subpath."""
    parts = path.parts
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "extra_features" and i + 1 < len(parts):
            return extra_features_dir.joinpath(*parts[i + 1 :])
    return extra_features_dir / path.name


def resolve_region_data_paths(region_config: str | Path) -> dict[str, Path]:
    """Resolve compiled, downscale, proxies, and extra_features paths from a PipelineConfig YAML."""
    from thesis_sm.config import load_config

    pipe_cfg = load_config(region_config)
    compiled_dir = pipe_cfg.compiled_dir
    downscale_dir = pipe_cfg.downscale_dir
    return {
        "pipeline_config": Path(region_config),
        "region_dir": pipe_cfg.region_dir,
        "compiled_dir": compiled_dir,
        "downscale_dir": downscale_dir,
        "proxies_dir": downscale_dir / "proxies",
        "extra_features_dir": downscale_dir / "extra_features",
    }


def apply_region_config_to_experiment(exp_cfg: ExperimentConfig, region_config: str | Path) -> ExperimentConfig:
    """Override data and extra sidecar directories on `exp_cfg` from a region PipelineConfig YAML."""
    paths = resolve_region_data_paths(region_config)
    exp_cfg.data.pipeline_config = paths["pipeline_config"]
    exp_cfg.data.compiled_dir = paths["compiled_dir"]
    exp_cfg.data.downscale_dir = paths["downscale_dir"]
    exp_cfg.data.proxies_dir = paths["proxies_dir"]

    extra_root = paths["extra_features_dir"]
    if exp_cfg.v2.extra_feature_dir is not None:
        exp_cfg.v2.extra_feature_dir = _rebase_extra_path(exp_cfg.v2.extra_feature_dir, extra_root)
    for sc in exp_cfg.v2.extra_sidecars:
        sc.dir = _rebase_extra_path(sc.dir, extra_root)
    if exp_cfg.v2.extra_static_path is not None:
        exp_cfg.v2.extra_static_path = _rebase_extra_path(exp_cfg.v2.extra_static_path, extra_root)
    return exp_cfg


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping at root of {cfg_path}, got {type(raw).__name__}")

    return ExperimentConfig(
        name=str(raw.get("name", "exp00_unet")),
        description=str(raw.get("description", "EXP-00 Reference 32-base Residual Attention U-Net")),
        data=DataPathsConfig(**(raw.get("data") or {})),
        model=ModelConfig(**(raw.get("model") or {})),
        stage1_lgbm=Stage1LGBMConfig(**(raw.get("stage1_lgbm") or {})),
        stage1_unet=Stage1UNetConfig(**(raw.get("stage1_unet") or {})),
        stage2_unet=Stage2UNetConfig(**(raw.get("stage2_unet") or {})),
        v2=V2TrainConfig(**(raw.get("v2") or {})),
        runtime=RuntimeConfig(**(raw.get("runtime") or {})),
        temporal_holdout=TemporalHoldoutConfig(**(raw.get("temporal_holdout") or {})),
    )
