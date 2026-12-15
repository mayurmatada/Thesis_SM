"""Pydantic configuration schema and YAML loader for Thesis_SM."""

from __future__ import annotations

import datetime as dt
import os
import re
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from rasterio.warp import transform_bounds

DEFAULT_ENABLED_DATASETS: list[str] = [
    "POLARIS",
    "DEM_GLO30",
    "JRC_Water",
    "SMAP_L4",
    "ERA5_Land",
    "Daymet_V4",
    "MODIS_MOD11A1",
    "MODIS_MYD11A1",
    "MODIS_MCD43A4",
]

DEFAULT_STEP_4A_DYN: list[str] = [
    "skin_temperature",
    "snow_cover",
    "LST_Day_1km",
    "LST_Night_1km",
    "lst_imputed_mask",
    "srad",
    "tmax",
    "tmin",
    "prcp",
    "NDVI_smooth",
    "EVI_smooth",
]

DEFAULT_STEP_4A_STATIC: list[str] = [
    "sand_0_5",
    "clay_0_5",
    "dem_1km",
    "slope_1km",
    "twi_1km",
]

DEFAULT_STEP_4B_DYN: list[str] = [
    "sm_surface",
    "dSMAP_1d",
    "prcp",
    "prcp_lag1",
    "API_7d",
    "API_14d",
    "API_30d",
    "days_since_rain",
    "APEI",
    "VPD",
    "VPD_3d_mean",
    "srad",
    "tmax",
    "NDVI_smooth",
    "EVI_smooth",
    "sin_doy",
    "cos_doy",
]

DEFAULT_STEP_4B_STATIC: list[str] = [
    "sand_0_5",
    "clay_0_5",
    "bd_0_5",
    "ksat_0_5",
    "dem_1km",
    "slope_1km",
    "slope_std_1km",
    "twi_1km",
]

DEFAULT_LST_4A_NAMES: list[str] = [
    "LST_Day",
    "LST_Night",
    "DTR",
    "lst_uncertainty",
    "lst_imputed_mask",
]


def _parse_hhmm_minutes(value: str) -> int:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", value.strip())
    if not m:
        raise ValueError(f"Expected HH:MM time string, got {value!r}")
    hh, mm = int(m.group(1)), int(m.group(2))
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(f"Time out of range: {value!r}")
    return hh * 60 + mm


class RegionConfig(BaseModel):
    """Spatial domain, CRS, and master 1 km grid specification."""

    name: str
    task_prefix: str | None = None
    bbox: tuple[float, float, float, float]  # [west, south, east, north]
    snap_to_smap_9km: bool = True
    crs: str = "auto"
    resolution_m: float = 1000.0
    grid_shape: tuple[int, int] | None = None  # [height, width]
    unet_pad_multiple: int = 16

    @field_validator("bbox")
    @classmethod
    def _validate_bbox(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        west, south, east, north = v
        if not (west < east and south < north):
            raise ValueError(f"Invalid bbox [west, south, east, north]: {v}")
        if not (-180.0 <= west <= 180.0 and -180.0 <= east <= 180.0):
            raise ValueError(f"Longitude out of bounds in bbox: {v}")
        if not (-90.0 <= south <= 90.0 and -90.0 <= north <= 90.0):
            raise ValueError(f"Latitude out of bounds in bbox: {v}")
        return v

    @model_validator(mode="after")
    def _snap_bbox_to_smap_edges(self) -> "RegionConfig":
        if self.snap_to_smap_9km:
            from thesis_sm.grid import snap_bbox_to_smap_9km

            self.bbox = snap_bbox_to_smap_9km(self.bbox)
        return self

    @field_validator("resolution_m")
    @classmethod
    def _validate_resolution(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("resolution_m must be positive")
        return v

    def resolved_task_prefix(self) -> str:
        if self.task_prefix:
            return self.task_prefix
        cleaned = re.sub(r"[^A-Za-z0-9]", "", self.name).upper()
        return cleaned[:4] or "REG"

    def resolved_crs(self) -> str:
        if self.crs.lower() != "auto":
            return self.crs
        west, south, east, north = self.bbox
        mid_lon = 0.5 * (west + east)
        mid_lat = 0.5 * (south + north)
        zone = int((mid_lon + 180.0) // 6.0) + 1
        zone = max(1, min(60, zone))
        prefix = "326" if mid_lat >= 0.0 else "327"
        return f"EPSG:{prefix}{zone:02d}"

    def resolved_grid_shape(self) -> tuple[int, int]:
        if self.grid_shape is not None:
            return self.grid_shape
        target_crs = self.resolved_crs()
        minx, miny, maxx, maxy = transform_bounds("EPSG:4326", target_crs, *self.bbox)
        origin_x = float(np.floor(minx / self.resolution_m) * self.resolution_m)
        origin_y = float(np.ceil(maxy / self.resolution_m) * self.resolution_m)
        end_x = float(np.ceil(maxx / self.resolution_m) * self.resolution_m)
        end_y = float(np.floor(miny / self.resolution_m) * self.resolution_m)
        width = int(round((end_x - origin_x) / self.resolution_m))
        height = int(round((origin_y - end_y) / self.resolution_m))
        return (max(1, height), max(1, width))


class TimeConfig(BaseModel):
    """Temporal study window and overpass alignment rules."""

    start_date: str
    end_date: str
    target_utc_time: str = "12:30"
    overpass_window_utc: tuple[str, str] = ("10:30", "13:30")
    ismn_match_policy: Literal["nearest", "window_mean"] = "nearest"
    nearest_max_offset_min: int = 90

    @field_validator("nearest_max_offset_min")
    @classmethod
    def _validate_nearest_max_offset(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"nearest_max_offset_min must be >= 0, got {v}")
        return v

    @model_validator(mode="after")
    def _validate_dates_and_times(self) -> "TimeConfig":
        s = dt.date.fromisoformat(self.start_date)
        e = dt.date.fromisoformat(self.end_date)
        if s > e:
            raise ValueError(f"start_date ({self.start_date}) > end_date ({self.end_date})")
        _parse_hhmm_minutes(self.target_utc_time)
        w0 = _parse_hhmm_minutes(self.overpass_window_utc[0])
        w1 = _parse_hhmm_minutes(self.overpass_window_utc[1])
        if w0 > w1:
            raise ValueError(f"overpass_window_utc invalid: {self.overpass_window_utc}")
        return self

    def start_dt(self) -> dt.date:
        return dt.date.fromisoformat(self.start_date)

    def end_dt(self) -> dt.date:
        return dt.date.fromisoformat(self.end_date)

    def years(self) -> list[int]:
        return list(range(self.start_dt().year, self.end_dt().year + 1))

    def year_window(self, year: int) -> tuple[str, str]:
        """Return [start, end_exclusive) ISO dates for GEE filterDate."""
        s = self.start_dt() if year == self.start_dt().year else dt.date(year, 1, 1)
        e_incl = self.end_dt() if year == self.end_dt().year else dt.date(year, 12, 31)
        e_excl = e_incl + dt.timedelta(days=1)
        return s.isoformat(), e_excl.isoformat()

    def year_inclusive_range(self, year: int) -> tuple[str, str]:
        """Return [start, end_inclusive] ISO dates for pandas date_range."""
        s = self.start_dt() if year == self.start_dt().year else dt.date(year, 1, 1)
        e = self.end_dt() if year == self.end_dt().year else dt.date(year, 12, 31)
        return s.isoformat(), e.isoformat()

    def target_minutes_utc(self) -> int:
        return _parse_hhmm_minutes(self.target_utc_time)

    def overpass_minutes_utc(self) -> tuple[int, int]:
        return (
            _parse_hhmm_minutes(self.overpass_window_utc[0]),
            _parse_hhmm_minutes(self.overpass_window_utc[1]),
        )


class GEEConfig(BaseModel):
    """Google Earth Engine & Drive export settings."""

    project_id: str | None = None
    drive_folder: str | None = None
    rclone_remote: str | None = None
    max_pixels: float = 1e13
    polaris_scale_m: int = 30
    jrc_pre_reduce: bool = False
    jrc_reduce_scale_m: int = 250
    s1_reduce_max_pixels: int = 256
    cdl_reduce_max_pixels: int = 650
    nlcd_reduce_max_pixels: int = 650
    export_in_region_crs: bool = True
    modis_premask_qa: bool = False
    mcd43a4_scale_m: int = 463
    reuse_raw_dirs: list[Path] = Field(default_factory=list)

    @field_validator("polaris_scale_m", "jrc_reduce_scale_m", "mcd43a4_scale_m")
    @classmethod
    def _validate_positive_scale(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"GEE export scale must be > 0, got {v}")
        return v

    @field_validator("s1_reduce_max_pixels", "cdl_reduce_max_pixels", "nlcd_reduce_max_pixels")
    @classmethod
    def _validate_s1_max_pixels(cls, v: int) -> int:
        if v < 16:
            raise ValueError(f"reduce max_pixels must be >= 16, got {v}")
        return v

    def resolved_project_id(self) -> str | None:
        return self.project_id or os.environ.get("GEE_PROJECT_ID")


class ExtraSatelliteSpec(BaseModel):
    """Declarative specification for user-added GEE satellite datasets."""

    name: str
    kind: Literal["static", "dynamic"] = "dynamic"
    gee_collection: str
    bands: list[str]
    scale: int
    dtype: Literal["float32", "int32", "int16"] = "float32"
    batching: Literal["single", "yearly", "half_yearly"] = "yearly"
    hour_range: tuple[int, int] | None = None
    resampling: Literal["bilinear", "average", "nearest"] = "bilinear"
    nodata_lte: float | None = None
    nc_folder: str | None = None
    nc_pattern: str | None = None
    compile_into_base: bool = True

    def resolved_nc_folder(self) -> str:
        return self.nc_folder or self.name

    def resolved_nc_pattern(self) -> str:
        return self.nc_pattern or f"{self.name.lower()}_1km_{{year}}.nc"


class DatasetsConfig(BaseModel):
    """Enabled built-in datasets and custom extra GEE sources."""

    enabled: list[str] = Field(default_factory=lambda: list(DEFAULT_ENABLED_DATASETS))
    extra_sources: list[ExtraSatelliteSpec] = Field(default_factory=list)


class ExtraGroundHoldoutConfig(BaseModel):
    """Optional non-ISMN holdout dataset (e.g., Oklahoma Mesonet)."""

    name: str
    kind: Literal["oklahoma_mesonet", "standardized_parquet"]
    raw_parquet: Path | None = None
    geoinfo_csv: Path | None = None
    derived_parquet: Path | None = None
    dataset_role: str = "mesonet_unseen_holdout"
    optional: bool = True


class GroundConfig(BaseModel):
    """ISMN ground observation rules and optional holdout sources."""

    ismn_raw_dir: Path | None = None
    ismn_parquet: Path | None = None
    primary_networks: Literal["auto"] | list[str] = "auto"
    cosmos_networks: list[str] = Field(default_factory=lambda: ["COSMOS"])
    excluded_networks: list[str] = Field(default_factory=list)
    dead_stations: dict[str, list[str]] = Field(default_factory=dict)
    surface_max_depth_from_m: float = 0.05
    surface_max_depth_to_m: float = 0.10
    frozen_temp_thresh_c: float = 1.5
    sm_valid_range: tuple[float, float] = (0.0, 0.70)
    extra_holdouts: list[ExtraGroundHoldoutConfig] = Field(default_factory=list)


class ProcessingConfig(BaseModel):
    """Local satellite reprojection and feature-engineering parameters."""

    batch_size: int = 16
    nbar_batch_size: int = 24
    strip_count: int = 8
    dem_strip_count: int = 10
    strip_pad: int = 64
    water_occurrence_thresh: float = 80.0
    water_frac_thresh: float = 0.5
    nbar_max_gap: int = 15
    savgol_window: int = 11
    savgol_polyorder: int = 2
    nbar_causal: bool = False
    gdal_cache_mb: int = 256
    gdal_num_threads: int = 4
    overwrite: bool = False


class CompileConfig(BaseModel):
    """Master memmap, spatial CV fold, and scaler compilation rules."""

    block_size_km: int = 40
    n_folds: int = 5
    fold_seed: int = 42
    chunk_t: int = 256
    log1p_channels: list[str] = Field(
        default_factory=lambda: [
            "prcp",
            "prcp_lag1",
            "API_7d",
            "API_14d",
            "API_30d",
            "days_since_rain",
        ]
    )
    # POLARIS ksat_0_5 is already log10(cm/hr) per gee_export_strategy.md; leave empty for new regions.
    log_static_channels: list[str] = Field(default_factory=list)
    step_4a_dyn: list[str] = Field(default_factory=lambda: list(DEFAULT_STEP_4A_DYN))
    step_4a_static: list[str] = Field(default_factory=lambda: list(DEFAULT_STEP_4A_STATIC))
    step_4b_dyn: list[str] = Field(default_factory=lambda: list(DEFAULT_STEP_4B_DYN))
    step_4b_static: list[str] = Field(default_factory=lambda: list(DEFAULT_STEP_4B_STATIC))
    lst_4a_names: list[str] = Field(default_factory=lambda: list(DEFAULT_LST_4A_NAMES))
    dynamic_dtype: Literal["float32", "float16"] = "float32"
    lst_4a_dtype: Literal["float32", "float16"] = "float32"


class PipelineConfig(BaseModel):
    """Top-level pipeline configuration."""

    region: RegionConfig
    time: TimeConfig
    gee: GEEConfig = Field(default_factory=GEEConfig)
    datasets: DatasetsConfig = Field(default_factory=DatasetsConfig)
    ground: GroundConfig = Field(default_factory=GroundConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    compile: CompileConfig = Field(default_factory=CompileConfig)
    data_root: Path = Path("Data")
    checkpoints_root: Path = Path("Checkpoints")
    outputs_root: Path = Path("Outputs")

    @property
    def region_dir(self) -> Path:
        return self.data_root / self.region.name

    @property
    def raw_sat_dir(self) -> Path:
        return self.region_dir / "Satellite" / "Raw"

    @property
    def manifest_dir(self) -> Path:
        return self.raw_sat_dir / "manifests"

    @property
    def proc_sat_dir(self) -> Path:
        return self.region_dir / "Satellite" / "Processed"

    @property
    def static_dir(self) -> Path:
        return self.proc_sat_dir / "Static"

    @property
    def ground_dir(self) -> Path:
        return self.region_dir / "Ground_SM"

    @property
    def ismn_raw_dir(self) -> Path:
        return self.ground.ismn_raw_dir or (self.ground_dir / "ISMN")

    @property
    def ismn_parquet(self) -> Path:
        return self.ground.ismn_parquet or (self.ground_dir / "ISMN_ground_data.parquet")

    def resolved_ismn_raw_dir(self) -> Path:
        return self.ismn_raw_dir

    @property
    def total_ground_parquet(self) -> Path:
        return self.ground_dir / "Total_ground.parquet"

    @property
    def compiled_dir(self) -> Path:
        return self.region_dir / "Compiled"

    @property
    def downscale_dir(self) -> Path:
        return self.compiled_dir / "downscale"

    @property
    def drive_folder(self) -> str:
        return self.gee.drive_folder or f"{self.region.name}_Satellite_Raw"


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML pipeline configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return PipelineConfig.model_validate(raw)
