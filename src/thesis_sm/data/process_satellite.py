"""Local satellite reprojection, QC filtering, hydrology, and index computation."""

from __future__ import annotations

import calendar
import datetime as dt
import gc
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.warp import Resampling
from rasterio.windows import Window
from scipy.signal import savgol_filter

from thesis_sm.config import ExtraSatelliteSpec, PipelineConfig
from thesis_sm.grid import MODIS_GEOREF_ATTRS, MasterGrid
from thesis_sm.io_utils import (
    configure_gdal,
    find_raw_tifs,
    index_geotiff_bands,
    is_valid_nc,
    make_xr_dataset,
    parse_resampling,
    read_bands_fast,
    save_nc,
    tif_intersects_grid,
)


_PROGRESS_LOG_PATH = Path("/tmp/thesis_sm_progress.log")


def _log_sat(msg: str) -> None:
    """Print flushed progress to stdout and append a timestamped line to /tmp/thesis_sm_progress.log."""
    print(msg, flush=True)
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with _PROGRESS_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except OSError:
        pass


def stream_reproject_variable(
    grid: MasterGrid,
    tif_path: Path,
    band_df: pd.DataFrame,
    var_name: str,
    water_mask: np.ndarray,
    batch_size: int = 16,
    resampling: Resampling = Resampling.bilinear,
    nodata_lte: float | None = None,
) -> tuple[list[str], np.ndarray]:
    """Stream-read and batch-reproject one variable from a multi-band GeoTIFF."""
    sub = band_df[band_df["var"] == var_name].sort_values("date")
    dates = sub["date"].tolist()
    idxs = sub["band_idx"].tolist()
    out = np.full((len(dates), grid.height, grid.width), np.nan, dtype="float32")
    if not idxs:
        return dates, out

    with rasterio.open(tif_path) as src:
        total_b = len(idxs)
        n_batches = (total_b + batch_size - 1) // batch_size
        report_every = max(1, n_batches // 4)
        t_v = time.monotonic()
        is_pixel_ilv = src.interleaving == rasterio.enums.Interleaving.pixel and total_b > 1
        all_raw: np.ndarray | None = None
        all_pos: dict[int, int] = {}
        if is_pixel_ilv:
            all_raw, all_pos = read_bands_fast(src, idxs)
        for b_i, start in enumerate(range(0, total_b, batch_size), start=1):
            chunk_idxs = idxs[start : start + batch_size]
            if all_raw is not None:
                chunk = all_raw[[all_pos[b] for b in chunk_idxs]].astype("float32")
            else:
                chunk = src.read(chunk_idxs).astype("float32")
            if src.nodata is not None:
                chunk[chunk == src.nodata] = np.nan
            if nodata_lte is not None:
                chunk[chunk <= nodata_lte] = np.nan
            warped = grid.reproject_batch(
                chunk, src.crs, src.transform, src_nodata=np.nan, resampling=resampling
            )
            warped[:, water_mask] = np.nan
            out[start : start + len(chunk_idxs)] = warped
            del chunk, warped
            if b_i % report_every == 0 or b_i == n_batches:
                done_b = min(start + len(chunk_idxs), total_b)
                el = time.monotonic() - t_v
                eta = (el / done_b) * (total_b - done_b) if done_b > 0 else 0.0
                _log_sat(
                    f"  [{tif_path.name}:{var_name}] [{done_b}/{total_b} | {100.0 * done_b / total_b:.0f}%] "
                    f"elapsed={el:.1f}s ETA={eta:.1f}s"
                )
        del all_raw
    return dates, out


def process_water_mask(cfg: PipelineConfig, grid: MasterGrid, overwrite: bool = False) -> np.ndarray:
    """Process JRC Global Surface Water occurrence -> binary 1 km permanent water mask."""
    mask_path = cfg.static_dir / "water_mask_1km.tif"
    if not overwrite and mask_path.exists():
        with rasterio.open(mask_path) as src:
            water_mask = src.read(1).astype(bool)
        print(f"[SKIP] Loaded existing {mask_path.name} ({int(water_mask.sum())} masked pixels)")
        return water_mask

    if "JRC_Water" not in cfg.datasets.enabled:
        water_mask = np.zeros((grid.height, grid.width), dtype=bool)
        prof_mask = grid.profile(dtype="uint8", nodata=255)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(mask_path, "w", **prof_mask) as dst:
            dst.write(water_mask.astype("uint8")[None, :, :])
        return water_mask

    jrc_frac_files = find_raw_tifs(cfg.raw_sat_dir, "*jrc_gsw_water_frac_*m*.tif")
    jrc_occ_files = find_raw_tifs(cfg.raw_sat_dir, "*jrc_gsw_occurrence_30m*.tif")
    if cfg.gee.jrc_pre_reduce and jrc_frac_files:
        jrc_path, is_pre_reduced = jrc_frac_files[0], True
    elif jrc_occ_files:
        jrc_path, is_pre_reduced = jrc_occ_files[0], False
    elif jrc_frac_files:
        jrc_path, is_pre_reduced = jrc_frac_files[0], True
    else:
        raise FileNotFoundError(f"Missing JRC Water GeoTIFF in {cfg.raw_sat_dir}")

    water_frac_1km = np.full((grid.height, grid.width), np.nan, dtype="float32")
    with rasterio.open(jrc_path) as src:
        n_strips = max(1, cfg.processing.strip_count)
        step = max(1, int(np.ceil(src.height / n_strips)))
        pad = cfg.processing.strip_pad
        strip_starts = list(range(0, src.height, step))
        total_strips = len(strip_starts)
        t_wm = time.time()
        _log_sat(f"[{cfg.region.name}][water_mask] Processing {src.height}x{src.width} in {total_strips} strips...")
        for s_idx, r0 in enumerate(strip_starts, start=1):
            r1 = min(r0 + step, src.height)
            r0_p = max(0, r0 - pad)
            r1_p = min(src.height, r1 + pad)
            win = Window(0, r0_p, src.width, r1_p - r0_p)
            occ = src.read(1, window=win).astype("float32")
            w30 = occ.copy() if is_pre_reduced else (occ > cfg.processing.water_occurrence_thresh).astype("float32")
            if src.nodata is not None:
                w30[occ == src.nodata] = np.nan
            s1k = grid.reproject_2d(
                w30, src.crs, src.window_transform(win), src_nodata=np.nan, resampling=Resampling.average
            )
            valid_s = ~np.isnan(s1k)
            water_frac_1km[valid_s] = s1k[valid_s]
            del occ, w30, s1k
            _log_sat(
                f"[{cfg.region.name}][water_mask] strip {s_idx}/{total_strips} "
                f"({100.0 * s_idx / total_strips:.0f}%) elapsed={time.time() - t_wm:.1f}s"
            )

    water_mask = (water_frac_1km > cfg.processing.water_frac_thresh) | np.isnan(water_frac_1km)
    prof_mask = grid.profile(dtype="uint8", nodata=255)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(mask_path, "w", **prof_mask) as dst:
        dst.write(water_mask.astype("uint8")[None, :, :])
    gc.collect()
    print(f"Permanent water pixels masked: {int(water_mask.sum())} / {water_mask.size}")
    return water_mask


def process_dem_and_twi(
    cfg: PipelineConfig,
    grid: MasterGrid,
    water_mask: np.ndarray,
    overwrite: bool = False,
) -> None:
    """Compute 1 km DEM, Slope, Slope_std, and full-domain 90 m pysheds D8 TWI."""
    dem_out = cfg.static_dir / "dem_1km.tif"
    twi_out = cfg.static_dir / "twi_1km.tif"
    if not overwrite and dem_out.exists() and twi_out.exists():
        print("[SKIP] Static DEM/Slope/TWI already exist.")
        return

    dem_files = find_raw_tifs(cfg.raw_sat_dir, "*copernicus_glo30_dem_30m*.tif")
    if not dem_files:
        raise FileNotFoundError(f"Missing DEM GeoTIFF in {cfg.raw_sat_dir}")

    # NumPy 2.x compatibility shim required by pysheds 0.5
    if not hasattr(np, "in1d"):
        np.in1d = np.isin  # type: ignore[attr-defined]
    if not hasattr(np, "row_stack"):
        np.row_stack = np.vstack  # type: ignore[attr-defined]
    from pysheds.grid import Grid

    mid_lat = 0.5 * (cfg.region.bbox[1] + cfg.region.bbox[3])
    slope_1km = np.full((grid.height, grid.width), np.nan, dtype="float32")
    slope_sq_1km = np.full((grid.height, grid.width), np.nan, dtype="float32")

    with rasterio.open(dem_files[0]) as src:
        dem_crs = src.crs
        dx_30 = (
            abs(src.transform.a) * 111320.0 * np.cos(np.deg2rad(mid_lat))
            if dem_crs.is_geographic
            else abs(src.transform.a)
        )
        dy_30 = abs(src.transform.e) * 110574.0 if dem_crs.is_geographic else abs(src.transform.e)

        h90 = src.height // 3
        w90 = src.width // 3

        if h90 >= 3 and w90 >= 3:
            dem_90m = np.full((h90, w90), np.nan, dtype="float32")
            tf_90m = src.transform * rasterio.Affine.scale(3, 3)

            n_strips = max(1, cfg.processing.dem_strip_count)
            step = max(3, ((int(np.ceil(src.height / n_strips)) + 2) // 3) * 3)
            pad = cfg.processing.strip_pad
            dem_starts = list(range(0, h90 * 3, step))
            total_dem_strips = len(dem_starts)
            t_dem = time.time()
            _log_sat(
                f"[{cfg.region.name}][dem_twi] Processing 30m DEM ({src.height}x{src.width} -> 90m {h90}x{w90}) "
                f"in {total_dem_strips} strips..."
            )

            for s_idx, r0 in enumerate(dem_starts, start=1):
                r1 = min(r0 + step, h90 * 3)
                r0_pad = max(0, r0 - pad)
                r1_pad = min(src.height, r1 + pad)

                win_pad = Window(0, r0_pad, w90 * 3, r1_pad - r0_pad)
                dem_pad = src.read(1, window=win_pad).astype("float32")
                if src.nodata is not None:
                    dem_pad[dem_pad == src.nodata] = np.nan

                dz_dy, dz_dx = np.gradient(dem_pad, dy_30, dx_30)
                slope_pad = np.rad2deg(np.arctan(np.hypot(dz_dx, dz_dy))).astype("float32")
                del dz_dy, dz_dx

                wtf_pad = src.window_transform(win_pad)
                for arr_p, dst_1km in (
                    (slope_pad, slope_1km),
                    ((slope_pad ** 2).astype("float32"), slope_sq_1km),
                ):
                    s1k = grid.reproject_2d(
                        arr_p, dem_crs, wtf_pad, src_nodata=np.nan, resampling=Resampling.average
                    )
                    valid_s = ~np.isnan(s1k)
                    dst_1km[valid_s] = s1k[valid_s]
                    del s1k

                top = r0 - r0_pad
                bot = top + (r1 - r0)
                dem_c = dem_pad[top:bot]
                blk_h = dem_c.shape[0] // 3
                dem_90m[r0 // 3 : r1 // 3] = np.nanmean(
                    dem_c.reshape(blk_h, 3, w90, 3), axis=(1, 3)
                ).astype("float32")
                del dem_pad, slope_pad, dem_c
                gc.collect()
                _log_sat(
                    f"[{cfg.region.name}][dem_twi] 30m strip {s_idx}/{total_dem_strips} "
                    f"({100.0 * s_idx / total_dem_strips:.0f}%) elapsed={time.time() - t_dem:.1f}s"
                )

            dem_1km = grid.reproject_2d(
                dem_90m, dem_crs, tf_90m, src_nodata=np.nan, resampling=Resampling.average
            )
            slope_std_1km = np.sqrt(np.maximum(slope_sq_1km - slope_1km ** 2, 0.0)).astype("float32")
            del slope_sq_1km

            dx_90 = dx_30 * 3.0
            dy_90 = dy_30 * 3.0
            dz_dy90, dz_dx90 = np.gradient(dem_90m, dy_90, dx_90)
            tan_slope_90 = np.maximum(np.hypot(dz_dx90, dz_dy90), 1e-4).astype("float32")
            del dz_dy90, dz_dx90

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_tif = Path(tmpdir) / "dem90.tif"
                prof90 = {
                    "driver": "GTiff",
                    "height": h90,
                    "width": w90,
                    "count": 1,
                    "dtype": "float32",
                    "crs": dem_crs,
                    "transform": tf_90m,
                    "nodata": -9999.0,
                }
                with rasterio.open(tmp_tif, "w", **prof90) as dst90:
                    dst90.write(np.where(np.isnan(dem_90m), -9999.0, dem_90m).astype("float32"), 1)
                del dem_90m
                gc.collect()

                t_ps = time.time()
                _log_sat(f"[{cfg.region.name}][dem_twi] pysheds 1/6: read_raster ({h90}x{w90})...")
                ps_grid = Grid.from_raster(str(tmp_tif))
                dem_g = ps_grid.read_raster(str(tmp_tif))
                _log_sat(f"[{cfg.region.name}][dem_twi] pysheds 2/6: fill_pits... (elapsed={time.time() - t_ps:.1f}s)")
                pit_filled = ps_grid.fill_pits(dem_g)
                del dem_g
                _log_sat(f"[{cfg.region.name}][dem_twi] pysheds 3/6: fill_depressions... (elapsed={time.time() - t_ps:.1f}s)")
                flooded = ps_grid.fill_depressions(pit_filled)
                del pit_filled
                _log_sat(f"[{cfg.region.name}][dem_twi] pysheds 4/6: resolve_flats... (elapsed={time.time() - t_ps:.1f}s)")
                inflated = ps_grid.resolve_flats(flooded)
                del flooded
                _log_sat(f"[{cfg.region.name}][dem_twi] pysheds 5/6: flowdir... (elapsed={time.time() - t_ps:.1f}s)")
                fdir = ps_grid.flowdir(inflated)
                del inflated
                _log_sat(f"[{cfg.region.name}][dem_twi] pysheds 6/6: accumulation... (elapsed={time.time() - t_ps:.1f}s)")
                acc = ps_grid.accumulation(fdir)
                del fdir, ps_grid
                gc.collect()
                _log_sat(f"[{cfg.region.name}][dem_twi] pysheds complete in {time.time() - t_ps:.1f}s; reprojecting TWI...")

                sca = (np.asarray(acc, dtype="float32") + 1.0) * dx_90
                del acc
                twi_90m = np.log(sca / tan_slope_90).astype("float32")
                del sca, tan_slope_90
                gc.collect()

            twi_1km = grid.reproject_2d(
                twi_90m, dem_crs, tf_90m, src_nodata=np.nan, resampling=Resampling.average
            )
            del twi_90m
        else:
            # Tiny raster fallback (e.g., synthetic smoke tests)
            dem_raw = src.read(1).astype("float32")
            if src.nodata is not None:
                dem_raw[dem_raw == src.nodata] = np.nan
            dz_dy, dz_dx = np.gradient(dem_raw, dy_30, dx_30)
            slope_raw = np.rad2deg(np.arctan(np.hypot(dz_dx, dz_dy))).astype("float32")
            dem_1km = grid.reproject_2d(dem_raw, dem_crs, src.transform, np.nan, Resampling.average)
            slope_1km = grid.reproject_2d(slope_raw, dem_crs, src.transform, np.nan, Resampling.average)
            slope_sq = grid.reproject_2d(
                (slope_raw ** 2).astype("float32"), dem_crs, src.transform, np.nan, Resampling.average
            )
            slope_std_1km = np.sqrt(np.maximum(slope_sq - slope_1km ** 2, 0.0)).astype("float32")
            tan_s = np.maximum(np.tan(np.deg2rad(slope_1km)), 1e-4)
            twi_1km = np.log(grid.resolution_m / tan_s).astype("float32")

    cfg.static_dir.mkdir(parents=True, exist_ok=True)
    prof = grid.profile()
    for name, arr in (
        ("dem_1km", dem_1km),
        ("slope_1km", slope_1km),
        ("slope_std_1km", slope_std_1km),
        ("twi_1km", twi_1km),
    ):
        arr[water_mask] = np.nan
        with rasterio.open(cfg.static_dir / f"{name}.tif", "w", **prof) as dst:
            dst.write(arr[None, :, :])
    gc.collect()
    print("Saved DEM, Slope, Slope_std, and TWI to Static/.")


def process_polaris(
    cfg: PipelineConfig,
    grid: MasterGrid,
    water_mask: np.ndarray,
    overwrite: bool = False,
) -> None:
    """Process POLARIS 0-5 cm soil properties and derive theta_sat = 1 - bd / 2.65."""
    pol_out = cfg.static_dir / "polaris_soil_1km.tif"
    if not overwrite and pol_out.exists():
        print(f"[SKIP] {pol_out.name} already exists.")
        return

    polaris_files = find_raw_tifs(cfg.raw_sat_dir, f"*polaris_0_5_{cfg.gee.polaris_scale_m}m*.tif")
    if not polaris_files:
        polaris_files = find_raw_tifs(cfg.raw_sat_dir, "*polaris_0_5_*m*.tif")
    if not polaris_files:
        raise FileNotFoundError(f"Missing POLARIS GeoTIFF in {cfg.raw_sat_dir}")

    polaris_names = ["sand_0_5", "clay_0_5", "bd_0_5", "ksat_0_5"]
    polaris_1km = {n: np.full((grid.height, grid.width), np.nan, dtype="float32") for n in polaris_names}
    valid_land = ~water_mask

    active_polaris = [p for p in polaris_files if tif_intersects_grid(p, grid)] or polaris_files
    t_pol = time.time()
    for tile_i, pol_path in enumerate(active_polaris, start=1):
        with rasterio.open(pol_path) as src:
            n_strips = max(1, cfg.processing.strip_count)
            step = max(1, int(np.ceil(src.height / n_strips)))
            pad = cfg.processing.strip_pad
            strip_starts = list(range(0, src.height, step))
            total_strips = len(strip_starts)
            _log_sat(
                f"[{cfg.region.name}][polaris] Tile {tile_i}/{len(active_polaris)} ({pol_path.name}, "
                f"{src.height}x{src.width}) in {total_strips} strips..."
            )
            for b_idx, name in enumerate(polaris_names, start=1):
                for r0 in strip_starts:
                    r1 = min(r0 + step, src.height)
                    r0_p = max(0, r0 - pad)
                    r1_p = min(src.height, r1 + pad)
                    win = Window(0, r0_p, src.width, r1_p - r0_p)
                    arr = src.read(b_idx, window=win).astype("float32")
                    if src.nodata is not None:
                        arr[arr == src.nodata] = np.nan
                    s1k = grid.reproject_2d(
                        arr, src.crs, src.window_transform(win), src_nodata=np.nan, resampling=Resampling.average
                    )
                    valid_s = ~np.isnan(s1k)
                    polaris_1km[name][valid_s] = s1k[valid_s]
                    del arr, s1k
                gc.collect()
            _log_sat(
                f"[{cfg.region.name}][polaris] Tile {tile_i}/{len(active_polaris)} done "
                f"elapsed={time.time() - t_pol:.1f}s"
            )
    for name in polaris_names:
        polaris_1km[name][water_mask] = np.nan

    polaris_1km["theta_sat"] = np.where(
        valid_land, 1.0 - (polaris_1km["bd_0_5"] / 2.65), np.nan
    ).astype("float32")

    cfg.static_dir.mkdir(parents=True, exist_ok=True)
    prof_pol = grid.profile(count=len(polaris_1km))
    with rasterio.open(pol_out, "w", **prof_pol) as dst:
        for idx, (name, arr) in enumerate(polaris_1km.items(), start=1):
            dst.write(arr, idx)
            dst.set_band_description(idx, name)
    gc.collect()
    print("Saved polaris_soil_1km.tif.")


def process_smap(
    cfg: PipelineConfig,
    grid: MasterGrid,
    water_mask: np.ndarray,
    overwrite: bool = False,
) -> None:
    """Process yearly SMAP L4 GeoTIFFs -> 1 km NetCDFs (sm_surface, dSMAP_1d)."""
    prev_last_smap: np.ndarray | None = None
    prefer_all = "SMAP_L4_ALL" in cfg.datasets.enabled
    for yr in cfg.time.years():
        out_nc = cfg.proc_sat_dir / "SMAP" / f"smap_l4_1km_{yr}.nc"
        all_tifs = find_raw_tifs(cfg.raw_sat_dir, f"*smap_l4_all_{yr}*.tif")
        leg_tifs = [
            p
            for p in find_raw_tifs(cfg.raw_sat_dir, f"*smap_l4_{yr}*.tif")
            if "fluxes" not in p.name.lower() and "all" not in p.name.lower()
        ]
        if prefer_all and all_tifs:
            tif_path, manifest_csv = all_tifs[0], cfg.manifest_dir / f"SMAP_L4_ALL_{yr}.csv"
        elif leg_tifs:
            tif_path, manifest_csv = leg_tifs[0], cfg.manifest_dir / f"SMAP_L4_{yr}.csv"
        elif all_tifs:
            tif_path, manifest_csv = all_tifs[0], cfg.manifest_dir / f"SMAP_L4_ALL_{yr}.csv"
        else:
            print(f"SMAP {yr}: missing raw file, skipping.")
            continue
        if not overwrite and is_valid_nc(out_nc, "sm_surface"):
            with xr.open_dataset(out_nc) as ds_prev:
                prev_last_smap = ds_prev["sm_surface"].values[-1].copy()
            print(f"[SKIP] {out_nc.name}")
            continue

        t0 = time.time()
        bdf = index_geotiff_bands(tif_path, ["sm_surface"], manifest_csv)
        dates, stack = stream_reproject_variable(
            grid,
            tif_path,
            bdf,
            "sm_surface",
            water_mask,
            batch_size=cfg.processing.batch_size,
            resampling=Resampling.bilinear,
            nodata_lte=-9000.0,
        )
        dsmap = np.full_like(stack, np.nan)
        if prev_last_smap is not None and len(stack) > 0:
            dsmap[0] = stack[0] - prev_last_smap
        if len(stack) > 1:
            dsmap[1:] = stack[1:] - stack[:-1]
        if len(stack) > 0:
            prev_last_smap = stack[-1].copy()

        ds = make_xr_dataset(
            grid,
            {"sm_surface": stack, "dSMAP_1d": dsmap},
            pd.to_datetime(dates),
            attrs={"source": "NASA/SMAP/SPL4SMGP/008"},
        )
        save_nc(ds, out_nc)
        del stack, dsmap, ds
        gc.collect()
        _log_sat(f"[{cfg.region.name}] Saved SMAP {yr} in {time.time() - t0:.1f}s")


def process_era5(
    cfg: PipelineConfig,
    grid: MasterGrid,
    water_mask: np.ndarray,
    overwrite: bool = False,
) -> None:
    """Process yearly ERA5-Land Hourly GeoTIFFs -> 1 km NetCDFs."""
    prefer_all = "ERA5_Land_ALL" in cfg.datasets.enabled
    for yr in cfg.time.years():
        out_nc = cfg.proc_sat_dir / "ERA5_Land" / f"era5_land_1km_{yr}.nc"
        all_tifs = find_raw_tifs(cfg.raw_sat_dir, f"*era5_land_all_{yr}*.tif")
        leg_tifs = [
            p
            for p in find_raw_tifs(cfg.raw_sat_dir, f"*era5_land_{yr}*.tif")
            if "fluxes" not in p.name.lower() and "all" not in p.name.lower()
        ]
        if prefer_all and all_tifs:
            tif_path, manifest_csv = all_tifs[0], cfg.manifest_dir / f"ERA5_Land_ALL_{yr}.csv"
        elif leg_tifs:
            tif_path, manifest_csv = leg_tifs[0], cfg.manifest_dir / f"ERA5_Land_{yr}.csv"
        elif all_tifs:
            tif_path, manifest_csv = all_tifs[0], cfg.manifest_dir / f"ERA5_Land_ALL_{yr}.csv"
        else:
            print(f"ERA5_Land {yr}: missing raw file, skipping.")
            continue
        if not overwrite and is_valid_nc(out_nc, "skin_temperature"):
            print(f"[SKIP] {out_nc.name}")
            continue

        t0 = time.time()
        bdf = index_geotiff_bands(
            tif_path, ["skin_temperature", "snow_cover"], manifest_csv
        )
        dates, skin_t = stream_reproject_variable(
            grid, tif_path, bdf, "skin_temperature", water_mask, cfg.processing.batch_size, Resampling.bilinear
        )
        _, snow_c = stream_reproject_variable(
            grid, tif_path, bdf, "snow_cover", water_mask, cfg.processing.batch_size, Resampling.bilinear
        )
        ds = make_xr_dataset(
            grid,
            {"skin_temperature": skin_t, "snow_cover": snow_c},
            pd.to_datetime(dates),
            attrs={"source": "ECMWF/ERA5_LAND/HOURLY"},
        )
        save_nc(ds, out_nc)
        del skin_t, snow_c, ds
        gc.collect()
        _log_sat(f"[{cfg.region.name}] Saved ERA5_Land {yr} in {time.time() - t0:.1f}s")


def process_daymet(
    cfg: PipelineConfig,
    grid: MasterGrid,
    water_mask: np.ndarray,
    overwrite: bool = False,
) -> None:
    """Process Daymet V4, fill leap-year Dec 31 dates, and derive hydro-met indices."""
    daymet_vars = ["prcp", "tmax", "tmin", "srad", "vp", "swe"]
    prev_prcp: np.ndarray | None = None
    prev_api: dict[int, np.ndarray | None] = {7: None, 14: None, 30: None}
    prev_dsr: np.ndarray | None = None
    prev_vpd_tail: np.ndarray | None = None

    start_d = cfg.time.start_dt()
    end_d = cfg.time.end_dt()

    for yr in cfg.time.years():
        out_nc = cfg.proc_sat_dir / "Daymet" / f"daymet_1km_{yr}.nc"
        tif_matches = find_raw_tifs(cfg.raw_sat_dir, f"*daymet_v4_{yr}*.tif")
        if not tif_matches:
            print(f"Daymet {yr}: missing raw file, skipping.")
            continue
        if not overwrite and is_valid_nc(out_nc, "prcp"):
            with xr.open_dataset(out_nc) as ds_prev:
                prev_prcp = ds_prev["prcp"].values[-1].copy()
                for tau in (7, 14, 30):
                    prev_api[tau] = ds_prev[f"API_{tau}d"].values[-1].copy()
                prev_dsr = ds_prev["days_since_rain"].values[-1].copy()
                prev_vpd_tail = ds_prev["VPD"].values[-2:].copy()
            print(f"[SKIP] {out_nc.name}")
            continue

        t0 = time.time()
        active_tifs = [p for p in tif_matches if tif_intersects_grid(p, grid)] or tif_matches
        manifest_csv = cfg.manifest_dir / f"Daymet_V4_{yr}.csv"
        bdf = index_geotiff_bands(active_tifs[0], daymet_vars, manifest_csv)
        var_dates: dict[str, list[str]] = {}
        var_idxs: dict[str, list[int]] = {}
        for v in daymet_vars:
            sub = bdf[bdf["var"] == v].sort_values("date")
            var_dates[v] = sub["date"].tolist()
            var_idxs[v] = [int(b) for b in sub["band_idx"].tolist()]
        dates = var_dates.get("prcp") or next((ds for ds in var_dates.values() if ds), [])
        if not dates:
            continue

        arrays: dict[str, np.ndarray] = {
            v: np.full((len(var_dates[v]), grid.height, grid.width), np.nan, dtype="float32")
            for v in daymet_vars
        }
        bs = max(16, int(cfg.processing.batch_size))
        all_needed = sorted({b for idxs in var_idxs.values() for b in idxs})
        for tile_i, tif_path in enumerate(active_tifs, start=1):
            with rasterio.open(tif_path) as src:
                raw_all, pos_all = read_bands_fast(src, all_needed)
                src_crs = src.crs
                src_tf = src.transform
                src_nd = src.nodata
            for v in daymet_vars:
                v_idxs = var_idxs[v]
                if not v_idxs:
                    continue
                for start in range(0, len(v_idxs), bs):
                    sub_b = v_idxs[start : start + bs]
                    chunk = raw_all[[pos_all[b] for b in sub_b]].astype("float32")
                    if src_nd is not None:
                        chunk[chunk == src_nd] = np.nan
                    warped = grid.reproject_batch(
                        chunk, src_crs, src_tf, src_nodata=np.nan, resampling=Resampling.bilinear
                    )
                    del chunk
                    warped[:, water_mask] = np.nan
                    dst_sl = arrays[v][start : start + len(sub_b)]
                    ok = np.isfinite(warped)
                    dst_sl[ok] = warped[ok]
                    del warped, ok
            del raw_all
            gc.collect()
            _log_sat(
                f"  [{cfg.region.name}][daymet {yr}] tile {tile_i}/{len(active_tifs)} "
                f"({tif_path.name}) done elapsed={time.time() - t0:.1f}s"
            )

        # Daymet omits Dec 31 on leap years: fill if Dec 31 falls inside study window
        dec31_dt = dt.date(yr, 12, 31)
        dec31_str = dec31_dt.isoformat()
        if calendar.isleap(yr) and start_d <= dec31_dt <= end_d and dec31_str not in dates:
            next_tifs = find_raw_tifs(cfg.raw_sat_dir, f"*daymet_v4_{yr + 1}*.tif")
            active_next = [p for p in next_tifs if tif_intersects_grid(p, grid)] or next_tifs
            dates.append(dec31_str)
            if active_next:
                next_bdf = index_geotiff_bands(
                    active_next[0], daymet_vars, cfg.manifest_dir / f"Daymet_V4_{yr + 1}.csv"
                )
                jan1_bdf = next_bdf[next_bdf["date"] == f"{yr + 1}-01-01"]
                for v in daymet_vars:
                    jan1_mosaic = np.full((grid.height, grid.width), np.nan, dtype="float32")
                    has_jan1 = False
                    for ntif in active_next:
                        _, jan1_arr = stream_reproject_variable(
                            grid, ntif, jan1_bdf, v, water_mask, cfg.processing.batch_size, Resampling.bilinear
                        )
                        if jan1_arr.shape[0] > 0:
                            has_jan1 = True
                            ok = np.isfinite(jan1_arr[0])
                            jan1_mosaic[ok] = jan1_arr[0][ok]
                    dec31_arr = (
                        0.5 * (arrays[v][-1] + jan1_mosaic) if has_jan1 else arrays[v][-1].copy()
                    )
                    arrays[v] = np.concatenate([arrays[v], dec31_arr[None, :, :]], axis=0)
            else:
                for v in daymet_vars:
                    arrays[v] = np.concatenate([arrays[v], arrays[v][-1:]], axis=0)

        t_mean = 0.5 * (arrays["tmax"] + arrays["tmin"])
        e_sat_kpa = 0.6108 * np.exp((17.27 * t_mean) / (t_mean + 237.3))
        vpd = np.maximum(e_sat_kpa - (arrays["vp"] / 1000.0), 0.0).astype("float32")
        del t_mean, e_sat_kpa

        if prev_vpd_tail is not None:
            vpd_pad = np.concatenate([prev_vpd_tail, vpd], axis=0)
            offset = prev_vpd_tail.shape[0]
        else:
            vpd_pad = vpd
            offset = 0
        _valid = ~np.isnan(vpd_pad)
        _csum = np.cumsum(np.where(_valid, vpd_pad, 0.0), axis=0, dtype="float64")
        _ccnt = np.cumsum(_valid, axis=0, dtype="int32")
        _sum3 = _csum.copy()
        _cnt3 = _ccnt.copy()
        if vpd_pad.shape[0] > 3:
            _sum3[3:] -= _csum[:-3]
            _cnt3[3:] -= _ccnt[:-3]
        vpd_3d = np.where(_cnt3 > 0, _sum3 / np.maximum(_cnt3, 1), np.nan)[offset:].astype("float32")
        del vpd_pad, _valid, _csum, _ccnt, _sum3, _cnt3
        prev_vpd_tail = vpd[-2:].copy()

        prcp_np = arrays["prcp"]
        n_t = prcp_np.shape[0]
        prcp_lag1 = np.empty_like(prcp_np)
        prcp_lag1[0] = prev_prcp if prev_prcp is not None else np.zeros((grid.height, grid.width), dtype="float32")
        if n_t > 1:
            prcp_lag1[1:] = prcp_np[:-1]
        prev_prcp = prcp_np[-1].copy()

        arrays["VPD"] = vpd
        arrays["VPD_3d_mean"] = vpd_3d
        arrays["prcp_lag1"] = prcp_lag1

        prcp_clean = np.nan_to_num(prcp_np, nan=0.0)
        for tau in (7, 14, 30):
            k = np.float32(np.exp(-1.0 / tau))
            api = np.empty_like(prcp_np)
            api[0] = (k * prev_api[tau] + prcp_clean[0]) if prev_api[tau] is not None else prcp_clean[0]
            for t in range(1, n_t):
                api[t] = k * api[t - 1] + prcp_clean[t]
            prev_api[tau] = api[-1].copy()
            api[:, water_mask] = np.nan
            arrays[f"API_{tau}d"] = api

        dsr = np.empty_like(prcp_np)
        rained0 = prcp_clean[0] >= 1.0
        if prev_dsr is not None:
            dsr[0] = np.where(rained0, 0.0, prev_dsr + 1.0)
        else:
            dsr[0] = np.where(rained0, 0.0, 1.0)
        for t in range(1, n_t):
            dsr[t] = np.where(prcp_clean[t] >= 1.0, 0.0, dsr[t - 1] + 1.0)
        prev_dsr = dsr[-1].copy()
        dsr[:, water_mask] = np.nan
        arrays["days_since_rain"] = dsr
        arrays["APEI"] = (arrays["API_14d"] / (vpd_3d + 0.1)).astype("float32")

        ds_yr = make_xr_dataset(grid, arrays, pd.to_datetime(dates), attrs={"source": "NASA/ORNL/DAYMET_V4"})
        save_nc(ds_yr, out_nc)
        del arrays, vpd, vpd_3d, prcp_lag1, prcp_clean, dsr, ds_yr
        gc.collect()
        _log_sat(f"[{cfg.region.name}] Saved Daymet {yr} ({len(dates)} days) in {time.time() - t0:.1f}s")


def _warp_modis_lst_tiles(
    grid: MasterGrid,
    tif_paths: list[Path],
    bdf: pd.DataFrame,
    water_mask: np.ndarray,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Read & warp MODIS LST Day+Night across all intersecting spatial tiles in one read per tile."""
    pairs = (("LST_Day_1km", "QC_Day"), ("LST_Night_1km", "QC_Night"))
    plans: list[tuple[list[str], list[int], list[int]]] = []
    all_band_idxs: set[int] = set()
    for val_var, qc_var in pairs:
        v_df = bdf[bdf["var"] == val_var].set_index("date")
        q_df = bdf[bdf["var"] == qc_var].set_index("date")
        has_qc = not q_df.empty
        common_dates = sorted(v_df.index.intersection(q_df.index)) if has_qc else sorted(v_df.index)
        v_idxs = [int(v_df.loc[d, "band_idx"]) for d in common_dates]
        q_idxs = [int(q_df.loc[d, "band_idx"]) for d in common_dates] if has_qc else []
        plans.append((common_dates, v_idxs, q_idxs))
        all_band_idxs.update(v_idxs)
        all_band_idxs.update(q_idxs)

    outs: list[dict[str, np.ndarray]] = [{}, {}]
    if not all_band_idxs:
        return outs[0], outs[1]

    active_tifs = [p for p in tif_paths if tif_intersects_grid(p, grid)] or tif_paths
    bs = max(16, int(batch_size))
    for tif_path in active_tifs:
        with rasterio.open(tif_path) as src:
            raw_all, pos_all = read_bands_fast(src, sorted(all_band_idxs))
            src_crs = src.crs
            src_tf = src.transform
        for out_dict, (common_dates, v_idxs, q_idxs) in zip(outs, plans):
            has_qc = bool(q_idxs)
            for start in range(0, len(common_dates), bs):
                d_chunk = common_dates[start : start + bs]
                sv = v_idxs[start : start + bs]
                vals = raw_all[[pos_all[b] for b in sv]].astype("float32")
                if has_qc:
                    sq = q_idxs[start : start + bs]
                    qcs = raw_all[[pos_all[b] for b in sq]].astype("uint16")
                    valid = ((qcs & 0b11) <= 1) & (vals > 0)
                    del qcs
                else:
                    valid = vals > 0
                vals = np.where(valid, vals * 0.02, np.nan).astype("float32")
                del valid
                warped = grid.reproject_batch(
                    vals, src_crs, src_tf, src_nodata=np.nan, resampling=Resampling.bilinear
                )
                del vals
                warped[:, water_mask] = np.nan
                for j, d in enumerate(d_chunk):
                    frame = warped[j]
                    prev = out_dict.get(d)
                    if prev is None:
                        out_dict[d] = frame.copy()
                    else:
                        ok = np.isfinite(frame)
                        prev[ok] = frame[ok]
                del warped
        del raw_all
        gc.collect()
    return outs[0], outs[1]


def process_modis_lst(
    cfg: PipelineConfig,
    grid: MasterGrid,
    water_mask: np.ndarray,
    overwrite: bool = False,
) -> None:
    """Merge Terra (MOD11A1) + Aqua (MYD11A1) LST with exact sinusoidal warp."""
    lst_vars = ["LST_Day_1km", "LST_Night_1km", "QC_Day", "QC_Night"]
    valid_land = ~water_mask

    for yr in cfg.time.years():
        out_nc = cfg.proc_sat_dir / "MODIS_LST" / f"modis_lst_1km_{yr}.nc"
        mod_tif = find_raw_tifs(cfg.raw_sat_dir, f"*mod11a1_{yr}*.tif")
        myd_tif = find_raw_tifs(cfg.raw_sat_dir, f"*myd11a1_{yr}*.tif")
        if not (mod_tif and myd_tif):
            print(f"MODIS LST {yr}: missing Terra/Aqua raw files, skipping.")
            continue
        if not overwrite and is_valid_nc(out_nc, "LST_Day_1km", MODIS_GEOREF_ATTRS):
            print(f"[SKIP] {out_nc.name}")
            continue

        t0 = time.time()
        mod_bdf = index_geotiff_bands(mod_tif[0], lst_vars, cfg.manifest_dir / f"MODIS_MOD11A1_{yr}.csv")
        myd_bdf = index_geotiff_bands(myd_tif[0], lst_vars, cfg.manifest_dir / f"MODIS_MYD11A1_{yr}.csv")

        s_dt, e_dt = cfg.time.year_inclusive_range(yr)
        full_yr_dates = pd.date_range(s_dt, e_dt, freq="D")
        date_strs = [ts.strftime("%Y-%m-%d") for ts in full_yr_dates]
        n_t = len(date_strs)

        bs = cfg.processing.batch_size
        mod_day, mod_ngt = _warp_modis_lst_tiles(grid, mod_tif, mod_bdf, water_mask, bs)
        myd_day, myd_ngt = _warp_modis_lst_tiles(grid, myd_tif, myd_bdf, water_mask, bs)

        lst_day = np.full((n_t, grid.height, grid.width), np.nan, dtype="float32")
        lst_night = np.full((n_t, grid.height, grid.width), np.nan, dtype="float32")

        def merge_two(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.where(np.isnan(a), b, np.where(np.isnan(b), a, 0.5 * (a + b)))

        for i, d in enumerate(date_strs):
            c_day = [m[d] for m in (mod_day, myd_day) if d in m]
            if c_day:
                lst_day[i] = c_day[0] if len(c_day) == 1 else merge_two(c_day[0], c_day[1])
            c_ngt = [m[d] for m in (mod_ngt, myd_ngt) if d in m]
            if c_ngt:
                lst_night[i] = c_ngt[0] if len(c_ngt) == 1 else merge_two(c_ngt[0], c_ngt[1])

        lst_imputed_mask = (np.isnan(lst_day) & valid_land[None, :, :]).astype("uint8")
        ds_lst = make_xr_dataset(
            grid,
            {"LST_Day_1km": lst_day, "LST_Night_1km": lst_night, "lst_imputed_mask": lst_imputed_mask},
            full_yr_dates,
            attrs={"source": "MODIS/061/MOD11A1 + MYD11A1", "units": "Kelvin", **MODIS_GEOREF_ATTRS},
        )
        save_nc(ds_lst, out_nc)
        del mod_day, myd_day, mod_ngt, myd_ngt, lst_day, lst_night, lst_imputed_mask, ds_lst
        gc.collect()
        _log_sat(f"[{cfg.region.name}] Saved MODIS LST {yr} ({n_t} days) in {time.time() - t0:.1f}s")


def fast_linear_interp_3d(arr: np.ndarray, max_gap: int = 15) -> np.ndarray:
    """Vectorized NumPy linear interpolation along axis=0."""
    t_len, h, w = arr.shape
    prev_v = np.full((t_len, h, w), np.nan, dtype="float32")
    prev_i = np.full((t_len, h, w), -1, dtype="int32")
    next_v = np.full((t_len, h, w), np.nan, dtype="float32")
    next_i = np.full((t_len, h, w), -1, dtype="int32")

    cur_v = np.full((h, w), np.nan, dtype="float32")
    cur_i = np.full((h, w), -1, dtype="int32")
    for t in range(t_len):
        valid = ~np.isnan(arr[t])
        cur_v[valid] = arr[t, valid]
        cur_i[valid] = t
        prev_v[t] = cur_v
        prev_i[t] = cur_i

    cur_v.fill(np.nan)
    cur_i.fill(-1)
    for t in range(t_len - 1, -1, -1):
        valid = ~np.isnan(arr[t])
        cur_v[valid] = arr[t, valid]
        cur_i[valid] = t
        next_v[t] = cur_v
        next_i[t] = cur_i

    out = arr.copy()
    gap = next_i - prev_i
    t_grid = np.arange(t_len, dtype="int32")[:, None, None]
    fill_mask = np.isnan(out) & (prev_i >= 0) & (next_i >= 0) & (gap <= max_gap + 1) & (gap > 0)
    frac = np.where(fill_mask, (t_grid - prev_i) / np.maximum(gap, 1), 0.0).astype("float32")
    out[fill_mask] = (prev_v + (next_v - prev_v) * frac)[fill_mask]
    del prev_v, prev_i, next_v, next_i, gap, t_grid, fill_mask, frac
    return out


def _causal_ema_3d(arr: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal (past-only) forward-fill + trailing EMA smoother."""
    out = arr.copy()
    t_len = out.shape[0]
    alpha = np.float32(2.0 / (max(1, window) + 1.0))
    for t in range(1, t_len):
        m = np.isnan(out[t])
        out[t, m] = out[t - 1, m]
    ema = np.empty_like(out)
    ema[0] = out[0]
    for t in range(1, t_len):
        prev_ok = np.isfinite(ema[t - 1])
        cur_ok = np.isfinite(out[t])
        ema[t] = np.where(
            prev_ok & cur_ok,
            alpha * out[t] + (1.0 - alpha) * ema[t - 1],
            np.where(cur_ok, out[t], ema[t - 1]),
        )
    return ema.astype("float32")


def process_modis_nbar(
    cfg: PipelineConfig,
    grid: MasterGrid,
    water_mask: np.ndarray,
    overwrite: bool = False,
) -> None:
    """Process MODIS MCD43A4 NBAR 500 m NDVI & EVI -> 1 km smoothed/causal NetCDFs."""
    ref_vars = [
        "Nadir_Reflectance_Band1",
        "Nadir_Reflectance_Band2",
        "Nadir_Reflectance_Band3",
    ]
    qa_vars = [
        "BRDF_Albedo_Band_Mandatory_Quality_Band1",
        "BRDF_Albedo_Band_Mandatory_Quality_Band2",
        "BRDF_Albedo_Band_Mandatory_Quality_Band3",
    ]
    nbar_vars = ref_vars + qa_vars
    nbar_batch = cfg.processing.nbar_batch_size

    for yr in cfg.time.years():
        out_nc = cfg.proc_sat_dir / "MODIS_NBAR" / f"modis_nbar_1km_{yr}.nc"
        if not overwrite and is_valid_nc(out_nc, "NDVI", MODIS_GEOREF_ATTRS):
            print(f"[SKIP] {out_nc.name}")
            continue

        t0 = time.time()
        all_dates: list[str] = []
        ndvi_parts: list[np.ndarray] = []
        evi_parts: list[np.ndarray] = []

        part_specs: list[tuple[list[Path], Path | None]] = []
        prefer_all_nbar = "MODIS_MCD43A4_ALL" in cfg.datasets.enabled
        for half in ("H1", "H2"):
            all_h = find_raw_tifs(cfg.raw_sat_dir, f"*mcd43a4_all_{yr}_{half}*.tif")
            leg_h = [
                p
                for p in find_raw_tifs(cfg.raw_sat_dir, f"*mcd43a4_{yr}_{half}*.tif")
                if "swir" not in p.name.lower() and "all" not in p.name.lower()
            ]
            if prefer_all_nbar and all_h:
                part_specs.append((all_h, cfg.manifest_dir / f"MODIS_MCD43A4_ALL_{yr}_{half}.csv"))
            elif leg_h:
                part_specs.append((leg_h, cfg.manifest_dir / f"MODIS_MCD43A4_{yr}_{half}.csv"))
            elif all_h:
                part_specs.append((all_h, cfg.manifest_dir / f"MODIS_MCD43A4_ALL_{yr}_{half}.csv"))
        if not part_specs:
            all_y = find_raw_tifs(cfg.raw_sat_dir, f"*mcd43a4_all_{yr}*.tif")
            leg_y = [
                p
                for p in find_raw_tifs(cfg.raw_sat_dir, f"*mcd43a4_{yr}*.tif")
                if "swir" not in p.name.lower() and "all" not in p.name.lower()
            ]
            if prefer_all_nbar and all_y:
                part_specs.append((all_y, cfg.manifest_dir / f"MODIS_MCD43A4_ALL_{yr}.csv"))
            elif leg_y:
                part_specs.append((leg_y, cfg.manifest_dir / f"MODIS_MCD43A4_{yr}.csv"))
            elif all_y:
                part_specs.append((all_y, cfg.manifest_dir / f"MODIS_MCD43A4_ALL_{yr}.csv"))

        for tile_paths, manifest_csv in part_specs:
            active_tiles = [p for p in tile_paths if tif_intersects_grid(p, grid)] or tile_paths
            bdf = index_geotiff_bands(active_tiles[0], nbar_vars, manifest_csv)
            if bdf.empty:
                continue
            has_qa = set(qa_vars).issubset(set(bdf["var"].unique()))
            active_vars = nbar_vars if has_qa else ref_vars
            piv = bdf.pivot(index="date", columns="var", values="band_idx")
            if not set(active_vars).issubset(set(piv.columns)):
                continue
            piv = piv.dropna(subset=active_vars)
            dates = sorted(piv.index.tolist())
            if not dates:
                continue

            ndvi_half = np.full((len(dates), grid.height, grid.width), np.nan, dtype="float32")
            evi_half = np.full((len(dates), grid.height, grid.width), np.nan, dtype="float32")

            all_needed = sorted({int(piv.loc[d, v]) for v in active_vars for d in dates})
            for tif_path in active_tiles:
                with rasterio.open(tif_path) as src:
                    raw_all, pos_all = read_bands_fast(src, all_needed)
                    src_crs = src.crs
                    src_tf = src.transform
                for start in range(0, len(dates), nbar_batch):
                    d_chunk = dates[start : start + nbar_batch]
                    m = len(d_chunk)
                    b1 = raw_all[[pos_all[int(piv.loc[d, active_vars[0]])] for d in d_chunk]].astype("float32")
                    b2 = raw_all[[pos_all[int(piv.loc[d, active_vars[1]])] for d in d_chunk]].astype("float32")
                    b3 = raw_all[[pos_all[int(piv.loc[d, active_vars[2]])] for d in d_chunk]].astype("float32")
                    if has_qa:
                        q1 = raw_all[[pos_all[int(piv.loc[d, active_vars[3]])] for d in d_chunk]]
                        q2 = raw_all[[pos_all[int(piv.loc[d, active_vars[4]])] for d in d_chunk]]
                        q3 = raw_all[[pos_all[int(piv.loc[d, active_vars[5]])] for d in d_chunk]]
                        good = (q1 <= 1) & (q2 <= 1) & (q3 <= 1)
                        del q1, q2, q3
                    else:
                        good = (b1 > 0) & (b2 > 0) & (b3 > 0)

                    red = np.where(good & (b1 > 0), b1 * 0.0001, np.nan)
                    nir = np.where(good & (b2 > 0), b2 * 0.0001, np.nan)
                    blue = np.where(good & (b3 > 0), b3 * 0.0001, np.nan)
                    del b1, b2, b3, good

                    ndvi_500 = np.clip((nir - red) / np.maximum(nir + red, 1e-5), -1.0, 1.0).astype("float32")
                    evi_500 = np.clip(
                        2.5 * (nir - red) / np.maximum(nir + 6.0 * red - 7.5 * blue + 1.0, 1e-5), -1.0, 1.0
                    ).astype("float32")
                    del red, nir, blue

                    both_500 = np.concatenate([ndvi_500, evi_500], axis=0)
                    del ndvi_500, evi_500
                    warped = grid.reproject_batch(
                        both_500, src_crs, src_tf, resampling=Resampling.average
                    )
                    del both_500
                    warped[:, water_mask] = np.nan
                    w_ndvi = warped[:m]
                    w_evi = warped[m:]
                    ok_n = np.isfinite(w_ndvi)
                    ok_e = np.isfinite(w_evi)
                    ndvi_half[start : start + m][ok_n] = w_ndvi[ok_n]
                    evi_half[start : start + m][ok_e] = w_evi[ok_e]
                    del warped, w_ndvi, w_evi, ok_n, ok_e
                del raw_all
                gc.collect()

            all_dates.extend(dates)
            ndvi_parts.append(ndvi_half)
            evi_parts.append(evi_half)

        if not ndvi_parts:
            print(f"MCD43A4 {yr}: missing raw files, skipping.")
            continue

        ds_yr = make_xr_dataset(
            grid,
            {"NDVI": np.concatenate(ndvi_parts, axis=0), "EVI": np.concatenate(evi_parts, axis=0)},
            pd.to_datetime(all_dates),
            attrs={"source": "MODIS/061/MCD43A4", **MODIS_GEOREF_ATTRS},
        ).sortby("time")
        del ndvi_parts, evi_parts

        for var in ("NDVI", "EVI"):
            if cfg.processing.nbar_causal:
                smoothed = _causal_ema_3d(ds_yr[var].values, window=cfg.processing.savgol_window)
                smoothed[:, water_mask] = np.nan
                ds_yr[f"{var}_smooth"] = (("time", "y", "x"), smoothed)
                del smoothed
            else:
                arr = fast_linear_interp_3d(ds_yr[var].values, max_gap=cfg.processing.nbar_max_gap)
                if arr.shape[0] >= cfg.processing.savgol_window:
                    for _t in range(1, arr.shape[0]):
                        _m = np.isnan(arr[_t])
                        arr[_t, _m] = arr[_t - 1, _m]
                    for _t in range(arr.shape[0] - 2, -1, -1):
                        _m = np.isnan(arr[_t])
                        arr[_t, _m] = arr[_t + 1, _m]
                    all_nan = np.all(np.isnan(arr), axis=0)
                    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                    smoothed = savgol_filter(
                        arr,
                        window_length=cfg.processing.savgol_window,
                        polyorder=cfg.processing.savgol_polyorder,
                        axis=0,
                    ).astype("float32")
                    smoothed[:, water_mask | all_nan] = np.nan
                    ds_yr[f"{var}_smooth"] = (("time", "y", "x"), smoothed)
                    del smoothed
                else:
                    arr[:, water_mask] = np.nan
                    ds_yr[f"{var}_smooth"] = (("time", "y", "x"), arr.astype("float32"))
                del arr

        save_nc(ds_yr, out_nc)
        _log_sat(f"[{cfg.region.name}] Saved MODIS NBAR {yr} ({ds_yr.sizes['time']} days) in {time.time() - t0:.1f}s")
        del ds_yr
        gc.collect()


def process_extra_source(
    cfg: PipelineConfig,
    grid: MasterGrid,
    water_mask: np.ndarray,
    spec: ExtraSatelliteSpec,
    overwrite: bool = False,
) -> None:
    """Generic local processor for any user-added ExtraSatelliteSpec."""
    resampling = parse_resampling(spec.resampling)
    stem = spec.name.lower()

    if spec.kind == "static":
        out_tif = cfg.static_dir / f"{stem}_1km.tif"
        if not overwrite and out_tif.exists():
            print(f"[SKIP] {out_tif.name}")
            return
        tifs = find_raw_tifs(cfg.raw_sat_dir, f"*{stem}*.tif")
        if not tifs:
            print(f"{spec.name}: missing raw static GeoTIFF, skipping.")
            return
        with rasterio.open(tifs[0]) as src:
            arr = src.read().astype("float32")
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            if spec.nodata_lte is not None:
                arr[arr <= spec.nodata_lte] = np.nan
            warped = grid.reproject_batch(
                arr, src.crs, src.transform, src_nodata=np.nan, resampling=resampling
            )
        warped[:, water_mask] = np.nan
        cfg.static_dir.mkdir(parents=True, exist_ok=True)
        prof = grid.profile(count=warped.shape[0])
        with rasterio.open(out_tif, "w", **prof) as dst:
            for idx, band_name in enumerate(spec.bands[: warped.shape[0]], start=1):
                dst.write(warped[idx - 1], idx)
                dst.set_band_description(idx, band_name)
        print(f"Saved extra static {out_tif.name}")
        return

    folder = spec.resolved_nc_folder()
    pattern = spec.resolved_nc_pattern()
    for yr in cfg.time.years():
        out_nc = cfg.proc_sat_dir / folder / pattern.format(year=yr)
        if not overwrite and is_valid_nc(out_nc, spec.bands[0]):
            print(f"[SKIP] {out_nc.name}")
            continue
        tifs = find_raw_tifs(cfg.raw_sat_dir, f"*{stem}_{yr}*.tif")
        if not tifs:
            print(f"{spec.name} {yr}: missing raw file, skipping.")
            continue

        data_parts: dict[str, list[np.ndarray]] = {b: [] for b in spec.bands}
        date_parts: list[str] = []
        for tif_path in tifs:
            manifest_csv = cfg.manifest_dir / f"{spec.name}_{yr}.csv"
            if "_H1" in tif_path.stem:
                manifest_csv = cfg.manifest_dir / f"{spec.name}_{yr}_H1.csv"
            elif "_H2" in tif_path.stem:
                manifest_csv = cfg.manifest_dir / f"{spec.name}_{yr}_H2.csv"
            bdf = index_geotiff_bands(tif_path, spec.bands, manifest_csv)
            dates_tif: list[str] = []
            for b in spec.bands:
                d_b, arr_b = stream_reproject_variable(
                    grid,
                    tif_path,
                    bdf,
                    b,
                    water_mask,
                    batch_size=cfg.processing.batch_size,
                    resampling=resampling,
                    nodata_lte=spec.nodata_lte,
                )
                data_parts[b].append(arr_b)
                if not dates_tif:
                    dates_tif = d_b
            date_parts.extend(dates_tif)

        if not date_parts:
            continue
        merged = {b: np.concatenate(parts, axis=0) for b, parts in data_parts.items()}
        ds = make_xr_dataset(
            grid,
            merged,
            pd.to_datetime(date_parts),
            attrs={"source": spec.gee_collection},
        ).sortby("time")
        save_nc(ds, out_nc)
        print(f"Saved extra {spec.name} {yr} -> {out_nc.name}")


def process_all_satellite(
    cfg: PipelineConfig,
    datasets: list[str] | None = None,
    overwrite: bool | None = None,
) -> MasterGrid:
    """Run local satellite reprojection and feature derivation for enabled datasets."""
    configure_gdal(cfg.processing.gdal_cache_mb, cfg.processing.gdal_num_threads)
    ow = cfg.processing.overwrite if overwrite is None else overwrite

    for sf in ("Static", "SMAP", "ERA5_Land", "Daymet", "MODIS_LST", "MODIS_NBAR"):
        (cfg.proc_sat_dir / sf).mkdir(parents=True, exist_ok=True)
    for extra in cfg.datasets.extra_sources:
        (cfg.proc_sat_dir / extra.resolved_nc_folder()).mkdir(parents=True, exist_ok=True)

    grid = MasterGrid.from_config(cfg)
    grid.save_master_tif(cfg.static_dir / "master_grid.tif")

    enabled = set(cfg.datasets.enabled)
    wanted = set(datasets) if datasets is not None else (enabled | {e.name for e in cfg.datasets.extra_sources})

    water_mask = process_water_mask(cfg, grid, overwrite=ow)

    if "DEM_GLO30" in enabled and "DEM_GLO30" in wanted:
        process_dem_and_twi(cfg, grid, water_mask, overwrite=ow)
    if "POLARIS" in enabled and "POLARIS" in wanted:
        process_polaris(cfg, grid, water_mask, overwrite=ow)
    if ("SMAP_L4" in enabled and "SMAP_L4" in wanted) or ("SMAP_L4_ALL" in enabled and "SMAP_L4_ALL" in wanted):
        process_smap(cfg, grid, water_mask, overwrite=ow)
    if ("ERA5_Land" in enabled and "ERA5_Land" in wanted) or ("ERA5_Land_ALL" in enabled and "ERA5_Land_ALL" in wanted):
        process_era5(cfg, grid, water_mask, overwrite=ow)
    if "Daymet_V4" in enabled and "Daymet_V4" in wanted:
        process_daymet(cfg, grid, water_mask, overwrite=ow)
    if ("MODIS_MOD11A1" in enabled or "MODIS_MYD11A1" in enabled) and (
        "MODIS_MOD11A1" in wanted or "MODIS_MYD11A1" in wanted
    ):
        process_modis_lst(cfg, grid, water_mask, overwrite=ow)
    if ("MODIS_MCD43A4" in enabled and "MODIS_MCD43A4" in wanted) or (
        "MODIS_MCD43A4_ALL" in enabled and "MODIS_MCD43A4_ALL" in wanted
    ):
        process_modis_nbar(cfg, grid, water_mask, overwrite=ow)

    for extra in cfg.datasets.extra_sources:
        if extra.name in wanted:
            process_extra_source(cfg, grid, water_mask, extra, overwrite=ow)

    return grid
