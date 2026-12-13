"""Zero-overwrite extra-feature sidecar builders (G1..G4) and Colab bundle packer."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
from rasterio.warp import Resampling

from thesis_sm.config import PipelineConfig
from thesis_sm.grid import MODIS_GEOREF_TAG, MasterGrid
from thesis_sm.io_utils import find_raw_tifs
from thesis_sm.modeling.runtime import FileProgressLogger


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


G1_CHANNELS: tuple[str, ...] = (
    "hand_1km",
    "log_upa_1km",
    "om_0_5",
    "theta_s_0_5",
    "theta_r_0_5",
    "alpha_0_5",
    "n_0_5",
    "clay_5_15",
    "clay_15_30",
)

G2_CHANNELS: tuple[str, ...] = (
    "frac_winter_wheat",
    "frac_row_crops",
    "frac_pasture",
    "frac_forest",
    "frac_wetland",
    "frac_urban_imperv",
)

G3_CHANNELS: tuple[str, ...] = (
    "optram_str",
    "ndmi",
    "nmdi",
    "swir_valid",
    "sm_rootzone",
    "sm_profile",
    "smap_et_flux",
    "soil_temp_l1",
    "lh_flux",
    "sh_flux",
    "smap_lai",
    "era5_swvl1",
    "era5_swvl2",
    "era5_wind10m",
    "era5_et",
)

G3_PIXEL_Z_CHANNELS: tuple[str, ...] = (
    "optram_str",
    "ndmi",
    "nmdi",
    "sm_rootzone",
    "sm_profile",
    "smap_et_flux",
    "soil_temp_l1",
    "lh_flux",
    "sh_flux",
    "smap_lai",
    "era5_swvl1",
    "era5_swvl2",
    "era5_wind10m",
    "era5_et",
)

G4_CHANNELS: tuple[str, ...] = (
    "s1_vv_anom",
    "s1_vh_anom",
    "s1_vh_vv_rvi",
    "s1_days_since",
    "s1_valid_today",
)


def extra_sidecar_root(downscale_dir: str | Path) -> Path:
    """Return canonical directory for zero-overwrite extra feature sidecars."""
    return Path(downscale_dir) / "extra_features"


def _load_grid_and_masks(compiled_dir: Path) -> tuple[MasterGrid, np.ndarray, np.ndarray]:
    """Load MasterGrid, valid land mask `(H, W)`, and spatial folds `(H, W)`."""
    folds = np.load(compiled_dir / "spatial_folds.npy")
    static = np.load(compiled_dir / "static_1km.npy")
    valid_land = np.isfinite(static[0]) & (folds >= 0)
    meta_path = compiled_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        grid = MasterGrid(
            crs=str(meta["crs"]),
            transform=rasterio.Affine(*meta["transform"][:6]),
            shape=(int(meta["grid_shape"][0]), int(meta["grid_shape"][1])),
        )
    else:
        grid = MasterGrid.from_config_defaults(shape=folds.shape)
    return grid, valid_land, folds


def compute_fold_strict_scalers(
    arr: np.ndarray,
    spatial_folds: np.ndarray,
    valid_land_mask: np.ndarray,
    channel_names: Sequence[str],
    log1p_channels: Sequence[str] = (),
    n_folds: int = 5,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute fold-strict `(mean, std)` scalers using only pixels with `fold != val_fold`."""
    is_static = arr.ndim == 3
    if not is_static and arr.ndim != 4:
        raise ValueError(f"Expected 3D static or 4D dynamic array, got shape {arr.shape}")
    log1p_set = set(log1p_channels)
    scalers: dict[str, dict[str, dict[str, float]]] = {}
    for val_fold in range(int(n_folds)):
        train_mask = valid_land_mask & (spatial_folds != val_fold)
        fold_stats: dict[str, dict[str, float]] = {}
        for c_idx, cname in enumerate(channel_names):
            vals = arr[c_idx, train_mask] if is_static else arr[:, c_idx, train_mask]
            vals = np.asarray(vals, dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if cname in log1p_set and vals.size > 0:
                vals = np.log1p(np.clip(vals, 0.0, None))
            if vals.size == 0:
                mean, std = 0.0, 1.0
            else:
                mean = float(np.mean(vals))
                std = float(np.std(vals))
                if not np.isfinite(std) or std < 1e-6:
                    std = 1.0
            fold_stats[str(cname)] = {"mean": mean, "std": std}
        scalers[f"fold_{val_fold}"] = fold_stats
    return scalers


def compute_pixel_clim_stats(
    arr: np.ndarray,
    valid_land_mask: np.ndarray,
    channel_names: Sequence[str],
    pixel_z_channels: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unsupervised per-pixel `(mean, std)` across all days for `pixel_z_channels`."""
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D (T, C, H, W) array, got shape {arr.shape}")
    _, _, h, w = arr.shape
    c_sel = [list(channel_names).index(c) for c in pixel_z_channels]
    means = np.zeros((len(c_sel), h, w), dtype=np.float32)
    stds = np.ones((len(c_sel), h, w), dtype=np.float32)
    for out_i, src_c in enumerate(c_sel):
        sub = np.asarray(arr[:, src_c, :, :], dtype=np.float32)
        valid = np.isfinite(sub) & valid_land_mask[None, :, :]
        count = valid.sum(axis=0).astype(np.float32)
        safe_sub = np.where(valid, sub, 0.0)
        m = np.where(count > 0, safe_sub.sum(axis=0) / np.maximum(count, 1.0), 0.0)
        diff = np.where(valid, sub - m[None, :, :], 0.0)
        var = np.where(count > 1, (diff * diff).sum(axis=0) / np.maximum(count, 1.0), 1.0)
        s = np.sqrt(np.maximum(var, 1e-6))
        s = np.where(s < 1e-6, 1.0, s)
        means[out_i] = np.where(valid_land_mask, m, 0.0).astype(np.float32)
        stds[out_i] = np.where(valid_land_mask, s, 1.0).astype(np.float32)
    return means, stds


def compute_causal_s1_locf(
    vv_asc: np.ndarray,
    vh_asc: np.ndarray,
    vv_desc: np.ndarray,
    vh_desc: np.ndarray,
    valid_land_mask: np.ndarray,
    max_days_since: float = 30.0,
) -> np.ndarray:
    """Compute orbit-normalized S1 anomalies and strictly causal LOCF stack `(T, 5, H, W)`."""
    t_len, h, w = vv_asc.shape

    def _orbit_anom(x: np.ndarray) -> np.ndarray:
        fin = np.isfinite(x) & valid_land_mask[None, :, :]
        cnt = np.maximum(fin.sum(axis=0), 1).astype(np.float32)
        mu = np.where(fin, x, 0.0).sum(axis=0) / cnt
        anom = x - mu[None, :, :]
        return np.where(fin, anom, np.nan).astype(np.float32)

    vv_asc_a = _orbit_anom(vv_asc)
    vh_asc_a = _orbit_anom(vh_asc)
    vv_desc_a = _orbit_anom(vv_desc)
    vh_desc_a = _orbit_anom(vh_desc)

    # Combine ASC/DESC per day (mean where both exist, otherwise whichever pass exists)
    vv_day = np.nanmean(np.stack([vv_asc_a, vv_desc_a], axis=0), axis=0)
    vh_day = np.nanmean(np.stack([vh_asc_a, vh_desc_a], axis=0), axis=0)

    # Radar Vegetation Index proxy from linear power: 4 * VH_lin / (VV_lin + VH_lin)
    vv_raw = np.nanmean(np.stack([vv_asc, vv_desc], axis=0), axis=0)
    vh_raw = np.nanmean(np.stack([vh_asc, vh_desc], axis=0), axis=0)
    vv_lin = np.power(10.0, np.clip(vv_raw, -40.0, 10.0) / 10.0)
    vh_lin = np.power(10.0, np.clip(vh_raw, -40.0, 10.0) / 10.0)
    rvi_day = np.where(
        np.isfinite(vv_raw) & np.isfinite(vh_raw),
        4.0 * vh_lin / np.maximum(vv_lin + vh_lin, 1e-6),
        np.nan,
    ).astype(np.float32)

    out = np.full((t_len, 5, h, w), np.nan, dtype=np.float16)
    last_vv = np.zeros((h, w), dtype=np.float32)
    last_vh = np.zeros((h, w), dtype=np.float32)
    last_rvi = np.zeros((h, w), dtype=np.float32)
    seen = np.zeros((h, w), dtype=bool)
    days_since = np.full((h, w), float(max_days_since), dtype=np.float32)

    for t in range(t_len):
        obs_today = np.isfinite(vv_day[t]) & np.isfinite(vh_day[t]) & valid_land_mask
        days_since = np.where(seen, np.minimum(days_since + 1.0, float(max_days_since)), float(max_days_since))
        last_vv = np.where(obs_today, vv_day[t], last_vv)
        last_vh = np.where(obs_today, vh_day[t], last_vh)
        last_rvi = np.where(obs_today, np.where(np.isfinite(rvi_day[t]), rvi_day[t], last_rvi), last_rvi)
        days_since = np.where(obs_today, 0.0, days_since)
        seen = seen | obs_today

        vv_out = np.where(valid_land_mask & seen, last_vv, np.nan)
        vh_out = np.where(valid_land_mask & seen, last_vh, np.nan)
        rvi_out = np.where(valid_land_mask & seen, last_rvi, np.nan)
        ds_out = np.where(valid_land_mask, np.clip(days_since, 0.0, float(max_days_since)), np.nan)
        val_out = np.where(valid_land_mask, obs_today.astype(np.float32), np.nan)

        out[t, 0] = vv_out.astype(np.float16)
        out[t, 1] = vh_out.astype(np.float16)
        out[t, 2] = rvi_out.astype(np.float16)
        out[t, 3] = ds_out.astype(np.float16)
        out[t, 4] = val_out.astype(np.float16)
    return out


def _warp_tif_to_master(
    tif_path: Path,
    grid: MasterGrid,
    valid_land_mask: np.ndarray,
    resampling: Resampling = Resampling.bilinear,
    force_modis_sinu: bool = False,
) -> np.ndarray:
    """Read and warp a multi-band GeoTIFF onto `grid`, masking water to NaN."""
    with rasterio.open(tif_path) as src:
        arr = src.read().astype(np.float32)
        if src.nodata is not None:
            arr = np.where(arr == src.nodata, np.nan, arr)
        src_crs = (
            "EPSG:4326"
            if force_modis_sinu
            else (src.crs.to_string() if src.crs is not None else "EPSG:4326")
        )
        warped = grid.reproject_batch(
            arr,
            src_crs=src_crs,
            src_transform=src.transform,
            resampling=resampling,
        )
    warped[:, ~valid_land_mask] = np.nan
    return warped


def build_static_hydro_subsurface_sidecar(
    cfg: PipelineConfig,
    compiled_dir: Path | None = None,
    out_dir: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Build G1 static hydrology/subsurface sidecar (`static_hydro_subsurface.npy` + `scalers.json`)."""
    cdir = Path(compiled_dir or cfg.compiled_dir)
    sdir = Path(out_dir or (extra_sidecar_root(cdir / "downscale") / "static_hydro_subsurface"))
    sdir.mkdir(parents=True, exist_ok=True)
    npy_path = sdir / "static_hydro_subsurface.npy"
    if npy_path.exists() and (sdir / "scalers.json").exists() and not overwrite:
        return sdir

    grid, valid_land, folds = _load_grid_and_masks(cdir)
    h, w = grid.shape
    out = np.full((len(G1_CHANNELS), h, w), np.nan, dtype=np.float32)

    merit_tifs = find_raw_tifs(cfg.raw_sat_dir / "MERIT_Hydro", "*.tif")
    if merit_tifs:
        m_arr = _warp_tif_to_master(merit_tifs[0], grid, valid_land, resampling=Resampling.average)
        if m_arr.shape[0] >= 2:
            out[0] = m_arr[0]
            out[1] = np.log1p(np.clip(m_arr[1], 0.0, None))

    polaris_tifs = find_raw_tifs(cfg.raw_sat_dir / "POLARIS_Extra", "*.tif")
    if polaris_tifs:
        p_arr = _warp_tif_to_master(polaris_tifs[0], grid, valid_land, resampling=Resampling.average)
        n_copy = min(p_arr.shape[0], 7)
        out[2 : 2 + n_copy] = p_arr[:n_copy]

    out[:, ~valid_land] = np.nan
    np.save(npy_path, out)
    scalers = compute_fold_strict_scalers(out, folds, valid_land, G1_CHANNELS, n_folds=cfg.compile.n_folds)
    atomic_write_json(sdir / "scalers.json", scalers)
    atomic_write_json(
        sdir / "meta.json",
        {
            "group": "static_hydro_subsurface",
            "grid_shape": [h, w],
            "channel_names": list(G1_CHANNELS),
            "npy_file": npy_path.name,
            "dtype": "float32",
        },
    )
    return sdir


def build_cdl_nlcd_sidecar(
    cfg: PipelineConfig,
    compiled_dir: Path | None = None,
    out_dir: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Build G2 annual->daily CDL crop/landcover fraction sidecar (`cdl_nlcd.dat`)."""
    cdir = Path(compiled_dir or cfg.compiled_dir)
    sdir = Path(out_dir or (extra_sidecar_root(cdir / "downscale") / "cdl_nlcd"))
    sdir.mkdir(parents=True, exist_ok=True)
    dat_path = sdir / "cdl_nlcd.dat"
    if dat_path.exists() and (sdir / "scalers.json").exists() and not overwrite:
        return sdir

    grid, valid_land, folds = _load_grid_and_masks(cdir)
    dates = cfg.time.date_index()
    n_days = len(dates)
    h, w = grid.shape
    arr = np.full((n_days, len(G2_CHANNELS), h, w), np.nan, dtype=np.float16)

    years_arr = np.array([int(d[:4]) for d in dates], dtype=np.int32)
    with FileProgressLogger("build_cdl_nlcd_sidecar", total=len(cfg.time.years()), log_path=Path("/tmp/thesis_sm_progress.log")) as plog:
        for i, yr in enumerate(cfg.time.years(), start=1):
            tifs = find_raw_tifs(cfg.raw_sat_dir / "USDA_CDL", f"*{yr}*.tif")
            if tifs:
                warped = _warp_tif_to_master(tifs[0], grid, valid_land, resampling=Resampling.average)
                n_c = min(warped.shape[0], len(G2_CHANNELS))
                mask_yr = years_arr == yr
                arr[mask_yr, :n_c] = warped[:n_c].astype(np.float16)[None, :, :, :]
            plog.step(done=i, note=f"year={yr}")

    mm = np.memmap(dat_path, dtype=np.float16, mode="w+", shape=arr.shape)
    mm[:] = arr[:]
    mm.flush()
    del mm

    scalers = compute_fold_strict_scalers(arr, folds, valid_land, G2_CHANNELS, n_folds=cfg.compile.n_folds)
    atomic_write_json(sdir / "scalers.json", scalers)
    atomic_write_json(
        sdir / "meta.json",
        {
            "group": "cdl_nlcd",
            "n_days": n_days,
            "grid_shape": [h, w],
            "channel_names": list(G2_CHANNELS),
            "log1p_channels": [],
            "pixel_z_channels": [],
            "dat_file": dat_path.name,
            "dtype": "float16",
        },
    )
    return sdir


def build_swir_flux_sidecar(
    cfg: PipelineConfig,
    compiled_dir: Path | None = None,
    out_dir: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Build G3 daily SWIR (MCD43A4 analytic Sinu warp) + SMAP/ERA5 fluxes sidecar (`swir_flux.dat`)."""
    cdir = Path(compiled_dir or cfg.compiled_dir)
    sdir = Path(out_dir or (extra_sidecar_root(cdir / "downscale") / "swir_flux"))
    sdir.mkdir(parents=True, exist_ok=True)
    dat_path = sdir / "swir_flux.dat"
    if dat_path.exists() and (sdir / "scalers.json").exists() and (sdir / "pixel_clim_stats.npz").exists() and not overwrite:
        return sdir

    grid, valid_land, folds = _load_grid_and_masks(cdir)
    dates = cfg.time.date_index()
    n_days = len(dates)
    h, w = grid.shape
    arr = np.full((n_days, len(G3_CHANNELS), h, w), np.nan, dtype=np.float16)

    with FileProgressLogger("build_swir_flux_sidecar", total=len(cfg.time.years()), log_path=Path("/tmp/thesis_sm_progress.log")) as plog:
        for i, yr in enumerate(cfg.time.years(), start=1):
            swir_tifs = find_raw_tifs(cfg.raw_sat_dir / "MODIS_MCD43A4_SWIR", f"*{yr}*.tif")
            for tif in swir_tifs:
                warped = _warp_tif_to_master(
                    tif, grid, valid_land, resampling=Resampling.average, force_modis_sinu=True
                )
                # Populate swir_valid=1 where Band6 & Band7 are finite when single-frame/stacked
                if warped.shape[0] >= 2:
                    b6 = warped[0] * 0.0001
                    b7 = warped[1] * 0.0001
                    valid_swir = np.isfinite(b6) & np.isfinite(b7) & valid_land
                    # OPTRAM Shortwave Transformed Reflectance: (1 - R7)^2 / (2 * R7)
                    r7 = np.clip(b7, 1e-4, 1.0)
                    str_val = ((1.0 - r7) ** 2) / (2.0 * r7)
                    yr_idx = np.where(np.array([d.startswith(f"{yr}-") for d in dates]))[0]
                    if yr_idx.size > 0:
                        arr[yr_idx[0], 0] = np.where(valid_swir, str_val, np.nan).astype(np.float16)
                        arr[yr_idx[0], 3] = np.where(valid_land, valid_swir.astype(np.float32), np.nan).astype(np.float16)
            plog.step(done=i, note=f"year={yr}")

    mm = np.memmap(dat_path, dtype=np.float16, mode="w+", shape=arr.shape)
    mm[:] = arr[:]
    mm.flush()
    del mm

    scalers = compute_fold_strict_scalers(arr, folds, valid_land, G3_CHANNELS, n_folds=cfg.compile.n_folds)
    clim_mean, clim_std = compute_pixel_clim_stats(arr, valid_land, G3_CHANNELS, G3_PIXEL_Z_CHANNELS)
    np.savez_compressed(
        sdir / "pixel_clim_stats.npz",
        channel_names=np.array(G3_PIXEL_Z_CHANNELS),
        mean=clim_mean,
        std=clim_std,
    )
    atomic_write_json(sdir / "scalers.json", scalers)
    atomic_write_json(
        sdir / "meta.json",
        {
            "group": "swir_flux",
            "n_days": n_days,
            "grid_shape": [h, w],
            "channel_names": list(G3_CHANNELS),
            "log1p_channels": [],
            "pixel_z_channels": list(G3_PIXEL_Z_CHANNELS),
            "modis_georef_tag": MODIS_GEOREF_TAG,
            "dat_file": dat_path.name,
            "dtype": "float16",
        },
    )
    return sdir


def build_s1_sar_sidecar(
    cfg: PipelineConfig,
    compiled_dir: Path | None = None,
    out_dir: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Build G4 causal Sentinel-1 SAR sidecar (`s1_sar.dat`)."""
    cdir = Path(compiled_dir or cfg.compiled_dir)
    sdir = Path(out_dir or (extra_sidecar_root(cdir / "downscale") / "s1_sar"))
    sdir.mkdir(parents=True, exist_ok=True)
    dat_path = sdir / "s1_sar.dat"
    if dat_path.exists() and (sdir / "scalers.json").exists() and not overwrite:
        return sdir

    grid, valid_land, folds = _load_grid_and_masks(cdir)
    dates = cfg.time.date_index()
    n_days = len(dates)
    h, w = grid.shape

    vv_asc = np.full((n_days, h, w), np.nan, dtype=np.float32)
    vh_asc = np.full((n_days, h, w), np.nan, dtype=np.float32)
    vv_desc = np.full((n_days, h, w), np.nan, dtype=np.float32)
    vh_desc = np.full((n_days, h, w), np.nan, dtype=np.float32)

    with FileProgressLogger("build_s1_sar_sidecar", total=len(cfg.time.years()), log_path=Path("/tmp/thesis_sm_progress.log")) as plog:
        for i, yr in enumerate(cfg.time.years(), start=1):
            tifs = find_raw_tifs(cfg.raw_sat_dir / "Sentinel1_SAR", f"*{yr}*.tif")
            if tifs:
                warped = _warp_tif_to_master(tifs[0], grid, valid_land, resampling=Resampling.average)
                yr_idx = np.where(np.array([d.startswith(f"{yr}-") for d in dates]))[0]
                if yr_idx.size > 0 and warped.shape[0] >= 4:
                    vv_asc[yr_idx[0]] = warped[0]
                    vh_asc[yr_idx[0]] = warped[1]
                    vv_desc[yr_idx[0]] = warped[2]
                    vh_desc[yr_idx[0]] = warped[3]
            plog.step(done=i, note=f"year={yr}")

    arr = compute_causal_s1_locf(vv_asc, vh_asc, vv_desc, vh_desc, valid_land)
    mm = np.memmap(dat_path, dtype=np.float16, mode="w+", shape=arr.shape)
    mm[:] = arr[:]
    mm.flush()
    del mm

    scalers = compute_fold_strict_scalers(arr, folds, valid_land, G4_CHANNELS, n_folds=cfg.compile.n_folds)
    atomic_write_json(sdir / "scalers.json", scalers)
    atomic_write_json(
        sdir / "meta.json",
        {
            "group": "s1_sar",
            "n_days": n_days,
            "grid_shape": [h, w],
            "channel_names": list(G4_CHANNELS),
            "log1p_channels": [],
            "pixel_z_channels": [],
            "dat_file": dat_path.name,
            "dtype": "float16",
        },
    )
    return sdir


def build_all_extra_sidecars(
    cfg: PipelineConfig,
    groups: Sequence[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Build requested extra sidecar groups (G1..G4) without modifying existing base compiled files."""
    selected = set(groups or ("G1", "G2", "G3", "G4"))
    built: dict[str, Path] = {}
    if "G1" in selected:
        built["G1"] = build_static_hydro_subsurface_sidecar(cfg, overwrite=overwrite)
    if "G2" in selected:
        built["G2"] = build_cdl_nlcd_sidecar(cfg, overwrite=overwrite)
    if "G3" in selected:
        built["G3"] = build_swir_flux_sidecar(cfg, overwrite=overwrite)
    if "G4" in selected:
        built["G4"] = build_s1_sar_sidecar(cfg, overwrite=overwrite)
    return built


def pack_colab_bundle(
    cfg: PipelineConfig,
    output_path: str | Path,
    rclone_dest: str | None = None,
) -> Path:
    """Pack `downscale/`, `static_1km.npy`, `spatial_folds.npy`, and `extra_features/` into `.tar.zst` (or `.tar.gz`)."""
    cdir = Path(cfg.compiled_dir)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(f".{out.name}.tmp")

    include_rel = ["downscale", "static_1km.npy", "spatial_folds.npy", "meta.json"]
    present = [rel for rel in include_rel if (cdir / rel).exists()]
    if not present:
        raise FileNotFoundError(f"No compiled bundle files found under {cdir}")

    zstd_bin = shutil.which("zstd")
    if out.suffix == ".zst" and zstd_bin is not None:
        tar_tmp = out.with_name(f".{out.stem}.tar.tmp")
        with tarfile.open(tar_tmp, "w") as tf:
            for rel in present:
                tf.add(cdir / rel, arcname=rel)
        subprocess.run([zstd_bin, "-T0", "-3", "-f", str(tar_tmp), "-o", str(tmp_out)], check=True)
        tar_tmp.unlink(missing_ok=True)
    else:
        if out.suffix == ".zst":
            out = out.with_suffix(".gz")
            tmp_out = out.with_name(f".{out.name}.tmp")
        with tarfile.open(tmp_out, "w:gz") as tf:
            for rel in present:
                tf.add(cdir / rel, arcname=rel)

    os.replace(tmp_out, out)
    if rclone_dest:
        subprocess.run(["rclone", "copyto", str(out), rclone_dest, "--progress"], check=True)
    return out
