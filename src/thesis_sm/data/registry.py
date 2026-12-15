"""Declarative registry of built-in and user-configured satellite datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from thesis_sm.config import ExtraSatelliteSpec, PipelineConfig


@dataclass(frozen=True)
class SatelliteSource:
    """Metadata describing a satellite dataset for GEE export, local processing, and compilation."""

    name: str
    kind: Literal["static", "dynamic"]
    gee_collection: str
    bands: tuple[str, ...]
    scale: int
    dtype: Literal["float32", "int32", "int16"] = "float32"
    batching: Literal["single", "yearly", "half_yearly"] = "yearly"
    hour_range: tuple[int, int] | None = None
    resampling: Literal["bilinear", "average", "nearest"] = "bilinear"
    nodata_lte: float | None = None
    raw_subdir: str = ""
    file_prefix_stem: str = ""
    task_stem: str = ""
    nc_folder: str = ""
    nc_pattern: str = ""
    output_vars: tuple[str, ...] = ()
    compile_into_base: bool = True
    is_extra: bool = False
    extra_spec: ExtraSatelliteSpec | None = field(default=None, compare=False)


BUILTIN_SOURCES: dict[str, SatelliteSource] = {
    "POLARIS": SatelliteSource(
        name="POLARIS",
        kind="static",
        gee_collection="projects/sat-io/open-datasets/polaris/{var}_mean",
        bands=("sand", "clay", "bd", "ksat"),
        scale=30,
        dtype="float32",
        batching="single",
        resampling="average",
        raw_subdir="POLARIS",
        file_prefix_stem="polaris_0_5_30m",
        task_stem="POLARIS_0_5_30m",
        nc_folder="Static",
        output_vars=("sand_0_5", "clay_0_5", "bd_0_5", "ksat_0_5", "theta_sat"),
    ),
    "DEM_GLO30": SatelliteSource(
        name="DEM_GLO30",
        kind="static",
        gee_collection="COPERNICUS/DEM/GLO30",
        bands=("DEM",),
        scale=30,
        dtype="float32",
        batching="single",
        resampling="average",
        raw_subdir="DEM_GLO30",
        file_prefix_stem="copernicus_glo30_dem_30m",
        task_stem="DEM_GLO30_30m",
        nc_folder="Static",
        output_vars=("dem_1km", "slope_1km", "slope_std_1km", "twi_1km"),
    ),
    "JRC_Water": SatelliteSource(
        name="JRC_Water",
        kind="static",
        gee_collection="JRC/GSW1_4/GlobalSurfaceWater",
        bands=("occurrence",),
        scale=30,
        dtype="float32",
        batching="single",
        resampling="average",
        raw_subdir="JRC_Water",
        file_prefix_stem="jrc_gsw_occurrence_30m",
        task_stem="JRC_Water_30m",
        nc_folder="Static",
        output_vars=("water_mask_1km",),
    ),
    "SMAP_L4": SatelliteSource(
        name="SMAP_L4",
        kind="dynamic",
        gee_collection="NASA/SMAP/SPL4SMGP/008",
        bands=("sm_surface",),
        scale=10600,
        dtype="float32",
        batching="yearly",
        hour_range=(12, 14),
        resampling="bilinear",
        nodata_lte=-9000.0,
        raw_subdir="SMAP_L4",
        file_prefix_stem="smap_l4",
        task_stem="SMAP_L4",
        nc_folder="SMAP",
        nc_pattern="smap_l4_1km_{year}.nc",
        output_vars=("sm_surface", "dSMAP_1d"),
    ),
    "ERA5_Land": SatelliteSource(
        name="ERA5_Land",
        kind="dynamic",
        gee_collection="ECMWF/ERA5_LAND/HOURLY",
        bands=("skin_temperature", "snow_cover"),
        scale=11132,
        dtype="float32",
        batching="yearly",
        hour_range=(12, 12),
        resampling="bilinear",
        raw_subdir="ERA5_Land",
        file_prefix_stem="era5_land",
        task_stem="ERA5_Land",
        nc_folder="ERA5_Land",
        nc_pattern="era5_land_1km_{year}.nc",
        output_vars=("skin_temperature", "snow_cover"),
    ),
    "Daymet_V4": SatelliteSource(
        name="Daymet_V4",
        kind="dynamic",
        gee_collection="NASA/ORNL/DAYMET_V4",
        bands=("prcp", "tmax", "tmin", "srad", "vp", "swe"),
        scale=1000,
        dtype="float32",
        batching="yearly",
        resampling="bilinear",
        raw_subdir="Daymet_V4",
        file_prefix_stem="daymet_v4",
        task_stem="Daymet_V4",
        nc_folder="Daymet",
        nc_pattern="daymet_1km_{year}.nc",
        output_vars=(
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
            "tmin",
            "swe",
        ),
    ),
    "MODIS_MOD11A1": SatelliteSource(
        name="MODIS_MOD11A1",
        kind="dynamic",
        gee_collection="MODIS/061/MOD11A1",
        bands=("LST_Day_1km", "LST_Night_1km", "QC_Day", "QC_Night"),
        scale=927,
        dtype="int16",
        batching="yearly",
        resampling="bilinear",
        raw_subdir="MODIS_MOD11A1",
        file_prefix_stem="mod11a1",
        task_stem="MOD11A1",
        nc_folder="MODIS_LST",
        nc_pattern="modis_lst_1km_{year}.nc",
        output_vars=("LST_Day_1km", "LST_Night_1km", "lst_imputed_mask"),
    ),
    "MODIS_MYD11A1": SatelliteSource(
        name="MODIS_MYD11A1",
        kind="dynamic",
        gee_collection="MODIS/061/MYD11A1",
        bands=("LST_Day_1km", "LST_Night_1km", "QC_Day", "QC_Night"),
        scale=927,
        dtype="int16",
        batching="yearly",
        resampling="bilinear",
        raw_subdir="MODIS_MYD11A1",
        file_prefix_stem="myd11a1",
        task_stem="MYD11A1",
        nc_folder="MODIS_LST",
        nc_pattern="modis_lst_1km_{year}.nc",
        output_vars=("LST_Day_1km", "LST_Night_1km", "lst_imputed_mask"),
    ),
    "MODIS_MCD43A4": SatelliteSource(
        name="MODIS_MCD43A4",
        kind="dynamic",
        gee_collection="MODIS/061/MCD43A4",
        bands=(
            "Nadir_Reflectance_Band1",
            "Nadir_Reflectance_Band2",
            "Nadir_Reflectance_Band3",
            "BRDF_Albedo_Band_Mandatory_Quality_Band1",
            "BRDF_Albedo_Band_Mandatory_Quality_Band2",
            "BRDF_Albedo_Band_Mandatory_Quality_Band3",
        ),
        scale=463,
        dtype="int16",
        batching="half_yearly",
        resampling="average",
        raw_subdir="MODIS_MCD43A4",
        file_prefix_stem="mcd43a4",
        task_stem="MCD43A4",
        nc_folder="MODIS_NBAR",
        nc_pattern="modis_nbar_1km_{year}.nc",
        output_vars=("NDVI", "EVI", "NDVI_smooth", "EVI_smooth"),
    ),
    "MERIT_Hydro": SatelliteSource(
        name="MERIT_Hydro",
        kind="static",
        gee_collection="MERIT/Hydro/v1_0_1",
        bands=("hnd", "upa"),
        scale=90,
        dtype="float32",
        batching="single",
        resampling="average",
        raw_subdir="MERIT_Hydro",
        file_prefix_stem="merit_hydro_90m",
        task_stem="MERIT_Hydro_90m",
        nc_folder="Static",
        output_vars=("hand_1km", "log_upa_1km"),
        compile_into_base=False,
    ),
    "POLARIS_Extra": SatelliteSource(
        name="POLARIS_Extra",
        kind="static",
        gee_collection="projects/sat-io/open-datasets/polaris/{var}_mean",
        bands=("om_0_5", "theta_s_0_5", "theta_r_0_5", "alpha_0_5", "n_0_5", "clay_5_15", "clay_15_30"),
        scale=30,
        dtype="float32",
        batching="single",
        resampling="average",
        raw_subdir="POLARIS_Extra",
        file_prefix_stem="polaris_extra_30m",
        task_stem="POLARIS_Extra_30m",
        nc_folder="Static",
        output_vars=("om_0_5", "theta_s_0_5", "theta_r_0_5", "alpha_0_5", "n_0_5", "clay_5_15", "clay_15_30"),
        compile_into_base=False,
    ),
    "USDA_CDL": SatelliteSource(
        name="USDA_CDL",
        kind="dynamic",
        gee_collection="USDA/NASS/CDL",
        bands=("frac_winter_wheat", "frac_row_crops", "frac_pasture", "frac_forest", "frac_wetland", "frac_urban_imperv"),
        scale=1000,
        dtype="float32",
        batching="yearly",
        resampling="average",
        raw_subdir="USDA_CDL",
        file_prefix_stem="usda_cdl_1km",
        task_stem="USDA_CDL_1km",
        nc_folder="CDL",
        nc_pattern="usda_cdl_1km_{year}.nc",
        output_vars=("frac_winter_wheat", "frac_row_crops", "frac_pasture", "frac_forest", "frac_wetland", "frac_urban_imperv"),
        compile_into_base=False,
    ),
    "NLCD": SatelliteSource(
        name="NLCD",
        kind="static",
        gee_collection="USGS/NLCD_RELEASES/2021_REL/NLCD",
        bands=("impervious", "landcover"),
        scale=1000,
        dtype="float32",
        batching="single",
        resampling="average",
        raw_subdir="NLCD",
        file_prefix_stem="nlcd_1km",
        task_stem="NLCD_1km",
        nc_folder="Static",
        output_vars=("impervious", "landcover"),
        compile_into_base=False,
    ),
    "MODIS_MCD43A4_SWIR": SatelliteSource(
        name="MODIS_MCD43A4_SWIR",
        kind="dynamic",
        gee_collection="MODIS/061/MCD43A4",
        bands=(
            "Nadir_Reflectance_Band6",
            "Nadir_Reflectance_Band7",
            "BRDF_Albedo_Band_Mandatory_Quality_Band6",
            "BRDF_Albedo_Band_Mandatory_Quality_Band7",
        ),
        scale=463,
        dtype="int16",
        batching="half_yearly",
        resampling="average",
        raw_subdir="MODIS_MCD43A4_SWIR",
        file_prefix_stem="mcd43a4_swir",
        task_stem="MCD43A4_SWIR",
        nc_folder="MODIS_SWIR",
        nc_pattern="modis_swir_1km_{year}.nc",
        output_vars=("optram_str", "ndmi", "nmdi", "swir_valid"),
        compile_into_base=False,
    ),
    "SMAP_L4_Fluxes": SatelliteSource(
        name="SMAP_L4_Fluxes",
        kind="dynamic",
        gee_collection="NASA/SMAP/SPL4SMGP/008",
        bands=(
            "sm_rootzone",
            "sm_profile",
            "land_evapotranspiration_flux",
            "soil_temp_layer1",
            "heat_flux_latent",
            "heat_flux_sensible",
            "leaf_area_index",
        ),
        scale=10600,
        dtype="float32",
        batching="yearly",
        hour_range=(12, 14),
        resampling="bilinear",
        nodata_lte=-9000.0,
        raw_subdir="SMAP_L4_Fluxes",
        file_prefix_stem="smap_l4_fluxes",
        task_stem="SMAP_L4_Fluxes",
        nc_folder="SMAP_Fluxes",
        nc_pattern="smap_l4_fluxes_1km_{year}.nc",
        output_vars=(
            "sm_rootzone",
            "sm_profile",
            "smap_et_flux",
            "soil_temp_l1",
            "lh_flux",
            "sh_flux",
            "smap_lai",
        ),
        compile_into_base=False,
    ),
    "ERA5_Land_Fluxes": SatelliteSource(
        name="ERA5_Land_Fluxes",
        kind="dynamic",
        gee_collection="ECMWF/ERA5_LAND/HOURLY",
        bands=(
            "volumetric_soil_water_layer_1",
            "volumetric_soil_water_layer_2",
            "u_component_of_wind_10m",
            "v_component_of_wind_10m",
            "total_evaporation_hourly",
        ),
        scale=11132,
        dtype="float32",
        batching="yearly",
        hour_range=(12, 12),
        resampling="bilinear",
        raw_subdir="ERA5_Land_Fluxes",
        file_prefix_stem="era5_land_fluxes",
        task_stem="ERA5_Land_Fluxes",
        nc_folder="ERA5_Fluxes",
        nc_pattern="era5_land_fluxes_1km_{year}.nc",
        output_vars=("era5_swvl1", "era5_swvl2", "era5_wind10m", "era5_et"),
        compile_into_base=False,
    ),
    "Sentinel1_SAR": SatelliteSource(
        name="Sentinel1_SAR",
        kind="dynamic",
        gee_collection="COPERNICUS/S1_GRD_FLOAT",
        bands=("VV_asc", "VH_asc", "VV_desc", "VH_desc"),
        scale=1000,
        dtype="float32",
        batching="yearly",
        resampling="average",
        raw_subdir="Sentinel1_SAR",
        file_prefix_stem="s1_sar_1km",
        task_stem="Sentinel1_SAR_1km",
        nc_folder="Sentinel1_SAR",
        nc_pattern="s1_sar_1km_{year}.nc",
        output_vars=("s1_vv_anom", "s1_vh_anom", "s1_vh_vv_rvi", "s1_days_since", "s1_valid_today"),
        compile_into_base=False,
    ),
    "MODIS_MCD43A4_ALL": SatelliteSource(
        name="MODIS_MCD43A4_ALL",
        kind="dynamic",
        gee_collection="MODIS/061/MCD43A4",
        bands=(
            "Nadir_Reflectance_Band1",
            "Nadir_Reflectance_Band2",
            "Nadir_Reflectance_Band3",
            "Nadir_Reflectance_Band6",
            "Nadir_Reflectance_Band7",
            "BRDF_Albedo_Band_Mandatory_Quality_Band1",
            "BRDF_Albedo_Band_Mandatory_Quality_Band2",
            "BRDF_Albedo_Band_Mandatory_Quality_Band3",
            "BRDF_Albedo_Band_Mandatory_Quality_Band6",
            "BRDF_Albedo_Band_Mandatory_Quality_Band7",
        ),
        scale=463,
        dtype="int16",
        batching="half_yearly",
        resampling="average",
        raw_subdir="MODIS_MCD43A4_ALL",
        file_prefix_stem="mcd43a4_all",
        task_stem="MCD43A4_ALL",
        nc_folder="MODIS_NBAR",
        nc_pattern="modis_nbar_1km_{year}.nc",
        output_vars=(
            "NDVI",
            "EVI",
            "NDVI_smooth",
            "EVI_smooth",
            "optram_str",
            "ndmi",
            "nmdi",
            "swir_valid",
        ),
        compile_into_base=True,
    ),
    "SMAP_L4_ALL": SatelliteSource(
        name="SMAP_L4_ALL",
        kind="dynamic",
        gee_collection="NASA/SMAP/SPL4SMGP/008",
        bands=(
            "sm_surface",
            "sm_rootzone",
            "sm_profile",
            "land_evapotranspiration_flux",
            "soil_temp_layer1",
            "heat_flux_latent",
            "heat_flux_sensible",
            "leaf_area_index",
        ),
        scale=10600,
        dtype="float32",
        batching="yearly",
        hour_range=(12, 14),
        resampling="bilinear",
        nodata_lte=-9000.0,
        raw_subdir="SMAP_L4_ALL",
        file_prefix_stem="smap_l4_all",
        task_stem="SMAP_L4_ALL",
        nc_folder="SMAP",
        nc_pattern="smap_l4_1km_{year}.nc",
        output_vars=(
            "sm_surface",
            "dSMAP_1d",
            "sm_rootzone",
            "sm_profile",
            "smap_et_flux",
            "soil_temp_l1",
            "lh_flux",
            "sh_flux",
            "smap_lai",
        ),
        compile_into_base=True,
    ),
    "ERA5_Land_ALL": SatelliteSource(
        name="ERA5_Land_ALL",
        kind="dynamic",
        gee_collection="ECMWF/ERA5_LAND/HOURLY",
        bands=(
            "skin_temperature",
            "snow_cover",
            "volumetric_soil_water_layer_1",
            "volumetric_soil_water_layer_2",
            "u_component_of_wind_10m",
            "v_component_of_wind_10m",
            "total_evaporation_hourly",
        ),
        scale=11132,
        dtype="float32",
        batching="yearly",
        hour_range=(12, 12),
        resampling="bilinear",
        raw_subdir="ERA5_Land_ALL",
        file_prefix_stem="era5_land_all",
        task_stem="ERA5_Land_ALL",
        nc_folder="ERA5_Land",
        nc_pattern="era5_land_1km_{year}.nc",
        output_vars=(
            "skin_temperature",
            "snow_cover",
            "era5_swvl1",
            "era5_swvl2",
            "era5_wind10m",
            "era5_et",
        ),
        compile_into_base=True,
    ),
}


def spec_to_source(spec: ExtraSatelliteSpec) -> SatelliteSource:
    """Convert a user-configured ExtraSatelliteSpec into a SatelliteSource."""
    stem = spec.name.lower()
    return SatelliteSource(
        name=spec.name,
        kind=spec.kind,
        gee_collection=spec.gee_collection,
        bands=tuple(spec.bands),
        scale=spec.scale,
        dtype=spec.dtype,
        batching=spec.batching,
        hour_range=spec.hour_range,
        resampling=spec.resampling,
        nodata_lte=spec.nodata_lte,
        raw_subdir=spec.name,
        file_prefix_stem=stem,
        task_stem=spec.name,
        nc_folder="Static" if spec.kind == "static" else spec.resolved_nc_folder(),
        nc_pattern=spec.resolved_nc_pattern(),
        output_vars=tuple(spec.bands),
        compile_into_base=spec.compile_into_base,
        is_extra=True,
        extra_spec=spec,
    )


def get_active_sources(cfg: PipelineConfig) -> list[SatelliteSource]:
    """Return active built-in sources followed by configured extra sources."""
    sources: list[SatelliteSource] = []
    for name in cfg.datasets.enabled:
        if name not in BUILTIN_SOURCES:
            raise KeyError(
                f"Unknown built-in dataset {name!r}. Available: {sorted(BUILTIN_SOURCES.keys())}"
            )
        sources.append(BUILTIN_SOURCES[name])
    for spec in cfg.datasets.extra_sources:
        sources.append(spec_to_source(spec))
    return sources


def get_dynamic_compile_specs(cfg: PipelineConfig) -> list[tuple[str, str, str]]:
    """Return ordered (nc_folder, nc_pattern, var_name) tuples for dynamic_base.dat."""
    enabled_set = set(cfg.datasets.enabled)
    specs: list[tuple[str, str, str]] = []

    if "SMAP_L4" in enabled_set or "SMAP_L4_ALL" in enabled_set:
        specs.extend([
            ("SMAP", "smap_l4_1km_{year}.nc", "sm_surface"),
            ("SMAP", "smap_l4_1km_{year}.nc", "dSMAP_1d"),
        ])
    if "Daymet_V4" in enabled_set:
        for var in (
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
            "tmin",
            "swe",
        ):
            specs.append(("Daymet", "daymet_1km_{year}.nc", var))
    if "MODIS_MCD43A4" in enabled_set or "MODIS_MCD43A4_ALL" in enabled_set:
        for var in ("NDVI", "EVI", "NDVI_smooth", "EVI_smooth"):
            specs.append(("MODIS_NBAR", "modis_nbar_1km_{year}.nc", var))
    if "MODIS_MOD11A1" in enabled_set and "MODIS_MYD11A1" in enabled_set:
        for var in ("LST_Day_1km", "LST_Night_1km", "lst_imputed_mask"):
            specs.append(("MODIS_LST", "modis_lst_1km_{year}.nc", var))
    if "ERA5_Land" in enabled_set or "ERA5_Land_ALL" in enabled_set:
        for var in ("skin_temperature", "snow_cover"):
            specs.append(("ERA5_Land", "era5_land_1km_{year}.nc", var))

    for extra in cfg.datasets.extra_sources:
        if extra.kind == "dynamic" and extra.compile_into_base:
            folder = extra.resolved_nc_folder()
            pattern = extra.resolved_nc_pattern()
            for var in extra.bands:
                specs.append((folder, pattern, var))

    return specs
