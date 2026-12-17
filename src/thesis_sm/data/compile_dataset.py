"""Compile aligned satellite NetCDFs and ground targets into memmap datasets + fold scalers."""

from __future__ import annotations

import datetime as dt
import gc
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import rasterio

from thesis_sm.config import PipelineConfig
from thesis_sm.data.registry import get_dynamic_compile_specs
from thesis_sm.grid import MasterGrid
from thesis_sm.io_utils import (
    apply_skew_transform,
    evict_memmap_pages,
    open_dynamic_base_memmap,
    open_lst_4a_memmap,
)

try:
    import netCDF4 as nc4

    HAS_NC4 = True
except ImportError:
    import xarray as xr

    HAS_NC4 = False

try:
    from numba import njit, prange

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False


if _HAS_NUMBA:

    @njit(parallel=True, nogil=True, cache=True)
    def _fold_stats_chunk_numba(
        blk: np.ndarray,
        ch_indices: np.ndarray,
        is_log1p: np.ndarray,
        is_log_static: np.ndarray,
        folds: np.ndarray,
        n_folds: int,
        refs: np.ndarray,
        fold_n: np.ndarray,
        fold_sum: np.ndarray,
        fold_sq: np.ndarray,
    ) -> None:
        t_c, _, h, w = blk.shape
        n_ch = ch_indices.shape[0]
        for k in prange(n_ch):
            c_idx = ch_indices[k]
            ref_k = refs[k]
            do_log1p = is_log1p[k]
            do_log_static = is_log_static[k]
            for t in range(t_c):
                for r in range(h):
                    for c in range(w):
                        f = folds[r, c]
                        if 0 <= f < n_folds:
                            v = np.float64(blk[t, c_idx, r, c])
                            if math.isfinite(v):
                                if do_log1p:
                                    v = math.log1p(v if v > 0.0 else 0.0)
                                elif do_log_static:
                                    v = math.log(v if v > 1e-6 else 1e-6)
                                d = v - ref_k
                                fold_n[k, f] += 1
                                fold_sum[k, f] += d
                                fold_sq[k, f] += d * d


_PROGRESS_LOG_PATH = Path("/tmp/thesis_sm_progress.log")


def _log_compile(msg: str) -> None:
    """Print flushed compile progress to stdout and append to /tmp/thesis_sm_progress.log."""
    print(msg, flush=True)
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with _PROGRESS_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except OSError:
        pass


def _study_date_series(cfg: PipelineConfig) -> tuple[pl.Series, list[str]]:
    s = cfg.time.start_dt()
    e = cfg.time.end_dt()
    dates = pl.date_range(pl.date(s.year, s.month, s.day), pl.date(e.year, e.month, e.day), interval="1d", eager=True)
    return dates, dates.dt.strftime("%Y-%m-%d").to_list()


def _read_tif(path: Path, band: int = 1) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(band).astype(np.float32)


def compile_static_and_folds(
    cfg: PipelineConfig,
    grid: MasterGrid,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Stack static 1 km rasters -> static_1km.npy and generate spatial_folds.npy."""
    static_dir = cfg.static_dir
    out_dir = cfg.compiled_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = grid.height, grid.width

    water_path = static_dir / "water_mask_1km.tif"
    water_mask = (_read_tif(water_path) > 0) if water_path.exists() else np.zeros((h, w), dtype=bool)

    enabled = set(cfg.datasets.enabled)
    static_arrays: list[np.ndarray] = []
    static_names: list[str] = []

    if "DEM_GLO30" in enabled:
        for name in ("dem_1km", "slope_1km", "slope_std_1km", "twi_1km"):
            static_arrays.append(_read_tif(static_dir / f"{name}.tif"))
            static_names.append(name)

    if "POLARIS" in enabled:
        pol_path = static_dir / "polaris_soil_1km.tif"
        with rasterio.open(pol_path) as src:
            pol = src.read().astype(np.float32)
            assert pol.shape == (5, h, w), f"Unexpected POLARIS shape: {pol.shape}"
            descs = list(src.descriptions) if any(src.descriptions) else [
                "sand_0_5",
                "clay_0_5",
                "bd_0_5",
                "ksat_0_5",
                "theta_sat",
            ]
        for idx, bname in enumerate(descs):
            static_arrays.append(pol[idx])
            static_names.append(bname or f"polaris_{idx}")

    for extra in cfg.datasets.extra_sources:
        if extra.kind == "static":
            extra_tif = static_dir / f"{extra.name.lower()}_1km.tif"
            if extra_tif.exists():
                with rasterio.open(extra_tif) as src:
                    arr = src.read().astype(np.float32)
                for idx, bname in enumerate(extra.bands[: arr.shape[0]]):
                    static_arrays.append(arr[idx])
                    static_names.append(bname)

    static_arrays.append(water_mask.astype(np.float32))
    static_names.append("water_mask_1km")

    static_stack = np.stack(static_arrays, axis=0).astype(np.float32)
    np.save(out_dir / "static_1km.npy", static_stack)

    block_km = cfg.compile.block_size_km
    n_folds = cfg.compile.n_folds
    rows_grid, cols_grid = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    block_stride = max(100, (w // block_km) + 1)
    block_id = (rows_grid // block_km) * block_stride + (cols_grid // block_km)
    unique_blocks = np.unique(block_id)

    if len(unique_blocks) < n_folds:
        import warnings
        warnings.warn(
            f"Only {len(unique_blocks)} spatial blocks for n_folds={n_folds} (block_size_km={block_km}); "
            "some folds will have 0 pixels. Consider reducing compile.block_size_km.",
            UserWarning,
            stacklevel=2,
        )
    rng = np.random.default_rng(seed=cfg.compile.fold_seed)
    shuffled_blocks = rng.permutation(unique_blocks)
    block_to_fold = {int(b): int(i % n_folds) for i, b in enumerate(shuffled_blocks)}

    spatial_folds = np.vectorize(block_to_fold.get)(block_id).astype(np.int8)
    spatial_folds[water_mask] = -1
    np.save(out_dir / "spatial_folds.npy", spatial_folds)

    print(f"Saved static_1km.npy {static_stack.shape} | Water px: {int(water_mask.sum())}")
    return static_stack, spatial_folds, static_names


def _read_nc_into_memmap(
    nc_path: Path,
    ch_vars: list[tuple[int, str]],
    dyn_mm: np.memmap,
    date_to_idx: dict[str, int],
    h: int,
    w: int,
) -> None:
    if HAS_NC4:
        with nc4.Dataset(nc_path, "r") as ds:
            t_name = "time" if "time" in ds.variables else "date"
            t_var = ds.variables[t_name]
            cftime_vals = nc4.num2date(
                t_var[:], units=t_var.units, calendar=getattr(t_var, "calendar", "standard")
            )
            nc_dates = [f"{d_val.year:04d}-{d_val.month:02d}-{d_val.day:02d}" for d_val in cftime_vals]
            valid_pairs = [(i_nc, date_to_idx[d]) for i_nc, d in enumerate(nc_dates) if d in date_to_idx]
            if not valid_pairs:
                return
            nc_idx = np.array([p[0] for p in valid_pairs], dtype=np.int64)
            mm_idx = np.array([p[1] for p in valid_pairs], dtype=np.int64)
            for ch_idx, var in ch_vars:
                v = ds.variables[var]
                v.set_auto_mask(True)
                arr = v[nc_idx, :, :]
                if np.ma.isMaskedArray(arr):
                    arr = arr.filled(np.nan)
                arr = np.asarray(arr, dtype=dyn_mm.dtype)
                assert arr.shape[1:] == (h, w), f"{nc_path} {var} shape mismatch: {arr.shape}"
                dyn_mm[mm_idx, ch_idx, :, :] = arr
                del arr
    else:
        with xr.open_dataset(nc_path) as ds:
            t_name = "time" if "time" in ds.coords else "date"
            nc_dates = [str(x)[:10] for x in ds[t_name].values]
            valid_pairs = [(i_nc, date_to_idx[d]) for i_nc, d in enumerate(nc_dates) if d in date_to_idx]
            if not valid_pairs:
                return
            nc_idx = [p[0] for p in valid_pairs]
            mm_idx = [p[1] for p in valid_pairs]
            for ch_idx, var in ch_vars:
                arr = ds[var].isel({t_name: nc_idx}).values.astype(dyn_mm.dtype)
                assert arr.shape[1:] == (h, w), f"{nc_path} {var} shape mismatch: {arr.shape}"
                dyn_mm[mm_idx, ch_idx, :, :] = arr
                del arr


def compile_dynamic_base(
    cfg: PipelineConfig,
    grid: MasterGrid,
    dates_pl: pl.Series,
    date_strs: list[str],
    overwrite: bool = False,
) -> list[str]:
    """Stream yearly satellite NetCDFs -> dynamic_base.dat and pre-allocate lst_recon_4a.dat."""
    out_dir = cfg.compiled_dir
    h, w = grid.height, grid.width
    t_len = len(date_strs)
    chunk_t = cfg.compile.chunk_t

    dyn_specs = get_dynamic_compile_specs(cfg)
    seasonal_names = ["sin_doy", "cos_doy"]
    dynamic_names = [s[2] for s in dyn_specs] + seasonal_names
    c_base = len(dynamic_names)
    date_to_idx = {d: i for i, d in enumerate(date_strs)}

    dyn_dtype = np.dtype(cfg.compile.dynamic_dtype)
    dyn_path = out_dir / "dynamic_base.dat"
    lst_4a_names = cfg.compile.lst_4a_names
    lst_4a_dtype = np.dtype(cfg.compile.lst_4a_dtype)
    lst_4a_path = out_dir / "lst_recon_4a.dat"
    expected_dyn_bytes = int(t_len) * int(c_base) * int(h) * int(w) * int(dyn_dtype.itemsize)
    expected_lst_bytes = int(t_len) * int(len(lst_4a_names)) * int(h) * int(w) * int(lst_4a_dtype.itemsize)
    if (
        not overwrite
        and dyn_path.exists()
        and dyn_path.stat().st_size == expected_dyn_bytes
        and lst_4a_path.exists()
        and lst_4a_path.stat().st_size == expected_lst_bytes
    ):
        _log_compile(
            f"[{cfg.region.name}][compile_dynamic] [SKIP] Preserved completed dynamic_base.dat "
            f"({expected_dyn_bytes / 1e9:.2f} GB) and lst_recon_4a.dat"
        )
        return dynamic_names

    dyn_mm = np.memmap(dyn_path, dtype=dyn_dtype, mode="w+", shape=(t_len, c_base, h, w))

    doy = dates_pl.dt.ordinal_day().to_numpy().astype(np.float32)
    is_leap = dates_pl.dt.is_leap_year().to_numpy()
    angle = 2.0 * np.pi * doy / np.where(is_leap, 366.0, 365.0).astype(np.float32)
    sin_vals = np.sin(angle).astype(dyn_dtype)
    cos_vals = np.cos(angle).astype(dyn_dtype)
    sin_idx = dynamic_names.index("sin_doy")
    cos_idx = dynamic_names.index("cos_doy")

    init_step = min(max(1, int(chunk_t)), 64)
    total_dyn_gb = (t_len * c_base * h * w * dyn_dtype.itemsize) / 1e9
    if total_dyn_gb >= 1.0:
        _log_compile(
            f"[{cfg.region.name}][compile_dynamic] Initializing dynamic_base.dat ({total_dyn_gb:.2f} GB) + sin/cos_doy..."
        )
    for t0 in range(0, t_len, init_step):
        t1 = min(t0 + init_step, t_len)
        dyn_mm[t0:t1] = np.nan
        dyn_mm[t0:t1, sin_idx, :, :] = sin_vals[t0:t1, None, None]
        dyn_mm[t0:t1, cos_idx, :, :] = cos_vals[t0:t1, None, None]
        if total_dyn_gb >= 1.0:
            evict_memmap_pages(dyn_mm, t0, t1)
    dyn_mm.flush()

    file_groups: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    for ch_idx, (folder, pattern, var) in enumerate(dyn_specs):
        file_groups[(folder, pattern)].append((ch_idx, var))

    years = cfg.time.years()
    t_yr0 = time.monotonic()
    _log_compile(f"[{cfg.region.name}][compile_dynamic] Writing {len(years)} years into dynamic_base.dat...")
    for y_idx, year in enumerate(years, start=1):
        yr_indices = [idx for idx, d in enumerate(date_strs) if d.startswith(f"{year}-")]
        for (folder, pattern), ch_vars in file_groups.items():
            nc_path = cfg.proc_sat_dir / folder / pattern.format(year=year)
            if not nc_path.exists():
                raise FileNotFoundError(f"Missing NetCDF: {nc_path}")
            _read_nc_into_memmap(nc_path, ch_vars, dyn_mm, date_to_idx, h, w)
        if yr_indices and total_dyn_gb >= 1.0:
            evict_memmap_pages(dyn_mm, yr_indices[0], yr_indices[-1] + 1)
        else:
            dyn_mm.flush()
        gc.collect()
        elapsed = time.monotonic() - t_yr0
        eta = (elapsed / y_idx) * (len(years) - y_idx)
        _log_compile(
            f"[{cfg.region.name}][compile_dynamic] [{y_idx}/{len(years)} | {100.0 * y_idx / len(years):.0f}%] "
            f"year={year} elapsed={elapsed:.1f}s ETA={eta:.1f}s"
        )

    del dyn_mm
    gc.collect()
    print(f"Saved dynamic_base.dat ({t_len}, {c_base}, {h}, {w}) -> {dyn_path.stat().st_size / 1e9:.3f} GB")

    lst_4a_names = cfg.compile.lst_4a_names
    lst_4a_dtype = np.dtype(cfg.compile.lst_4a_dtype)
    lst_4a_path = out_dir / "lst_recon_4a.dat"
    if overwrite or not lst_4a_path.exists():
        lst_4a_mm = np.memmap(lst_4a_path, dtype=lst_4a_dtype, mode="w+", shape=(t_len, len(lst_4a_names), h, w))
        lst_gb = (t_len * len(lst_4a_names) * h * w * lst_4a_dtype.itemsize) / 1e9
        for t0 in range(0, t_len, init_step):
            t1 = min(t0 + init_step, t_len)
            lst_4a_mm[t0:t1] = np.nan
            if lst_gb >= 1.0:
                evict_memmap_pages(lst_4a_mm, t0, t1)
        lst_4a_mm.flush()
        del lst_4a_mm
        gc.collect()
        print(f"Pre-allocated lst_recon_4a.dat ({t_len}, {len(lst_4a_names)}, {h}, {w})")
    else:
        print("[SKIP] Preserved existing lst_recon_4a.dat")

    return dynamic_names


def compile_ground_targets(
    cfg: PipelineConfig,
    grid: MasterGrid,
    date_strs: list[str],
    dynamic_names: list[str],
    water_mask: np.ndarray,
) -> dict[str, int]:
    """Grid ISMN surface targets -> ground_ismn_train.dat and save COSMOS/holdout parquets."""
    out_dir = cfg.compiled_dir
    h, w = grid.height, grid.width
    t_len = len(date_strs)
    chunk_t = cfg.compile.chunk_t
    date_to_idx = {d: i for i, d in enumerate(date_strs)}

    req_cols = [
        "source",
        "network",
        "station_id",
        "dataset_role",
        "date",
        "latitude",
        "longitude",
        "soil_moisture",
        "soil_temp_c",
        "in_bounding_box",
        "in_study_window",
        "is_valid_surface",
        "is_frozen",
    ]

    lf = (
        pl.scan_parquet(cfg.total_ground_parquet)
        .select(req_cols)
        .with_columns(
            [
                pl.col("date").cast(pl.Date).dt.strftime("%Y-%m-%d").alias("date_str"),
                pl.col("in_bounding_box").fill_null(False).cast(pl.Boolean),
                pl.col("in_study_window").fill_null(False).cast(pl.Boolean),
                pl.col("is_valid_surface").fill_null(False).cast(pl.Boolean),
                (
                    pl.col("is_frozen").fill_null(False).cast(pl.Boolean)
                    | (pl.col("soil_temp_c") < cfg.ground.frozen_temp_thresh_c).fill_null(False)
                ).alias("frozen_mask"),
            ]
        )
        .filter(
            pl.col("in_study_window")
            & pl.col("in_bounding_box")
            & pl.col("is_valid_surface")
            & (~pl.col("frozen_mask"))
            & pl.col("date_str").is_in(date_strs)
            & pl.col("soil_moisture").is_not_null()
            & pl.col("soil_moisture").is_finite()
            & pl.col("latitude").is_not_null()
            & pl.col("longitude").is_not_null()
        )
        .select(["source", "network", "station_id", "dataset_role", "date_str", "latitude", "longitude", "soil_moisture"])
    )

    df_clean = lf.collect()
    rows_i, cols_i = grid.lonlat_to_rowcol(df_clean["longitude"].to_numpy(), df_clean["latitude"].to_numpy())
    t_idx_arr = np.array([date_to_idx[d] for d in df_clean["date_str"].to_list()], dtype=np.int32)

    in_grid = (rows_i >= 0) & (rows_i < h) & (cols_i >= 0) & (cols_i < w)
    not_water = np.zeros(len(rows_i), dtype=bool)
    not_water[in_grid] = ~water_mask[rows_i[in_grid], cols_i[in_grid]]
    valid_spatial = in_grid & not_water

    no_snow = valid_spatial.copy()
    if valid_spatial.any():
        swe_idx = dynamic_names.index("swe") if "swe" in dynamic_names else -1
        snow_idx = dynamic_names.index("snow_cover") if "snow_cover" in dynamic_names else -1
        if swe_idx >= 0 or snow_idx >= 0:
            dyn_mm = np.memmap(
                out_dir / "dynamic_base.dat",
                dtype=np.dtype(cfg.compile.dynamic_dtype),
                mode="r",
                shape=(t_len, len(dynamic_names), h, w),
            )
            valid_pos = np.flatnonzero(valid_spatial)
            v_t = t_idx_arr[valid_pos]
            v_r = rows_i[valid_pos]
            v_c = cols_i[valid_pos]
            order = np.argsort(v_t, kind="mergesort")
            s_pos = valid_pos[order]
            s_t = v_t[order]
            s_r = v_r[order]
            s_c = v_c[order]
            uniq_t, first_idx = np.unique(s_t, return_index=True)
            t0_snow = time.monotonic()
            last_evict_t = 0
            n_uniq = len(uniq_t)
            for u_i, t_val in enumerate(uniq_t):
                i0 = int(first_idx[u_i])
                i1 = int(first_idx[u_i + 1]) if (u_i + 1) < n_uniq else len(s_t)
                r_sub = s_r[i0:i1]
                c_sub = s_c[i0:i1]
                keep = np.ones(i1 - i0, dtype=bool)
                if swe_idx >= 0:
                    swe_slice = dyn_mm[int(t_val), swe_idx]
                    keep &= ~(swe_slice[r_sub, c_sub].astype(np.float32) > 0.0)
                if snow_idx >= 0:
                    snow_slice = dyn_mm[int(t_val), snow_idx]
                    keep &= ~(snow_slice[r_sub, c_sub].astype(np.float32) > 0.0)
                if not keep.all():
                    no_snow[s_pos[i0:i1][~keep]] = False
                if int(t_val) - last_evict_t >= 128:
                    evict_memmap_pages(dyn_mm, last_evict_t, int(t_val) + 1)
                    last_evict_t = int(t_val) + 1
            evict_memmap_pages(dyn_mm, last_evict_t, t_len)
            del dyn_mm
            _log_compile(
                f"[{cfg.region.name}][ground] Snow-masked {len(valid_pos):,} obs across {n_uniq:,} days "
                f"in {time.monotonic() - t0_snow:.1f}s"
            )

    df_clean = df_clean.with_columns(
        [
            pl.Series("row", rows_i),
            pl.Series("col", cols_i),
            pl.Series("time_idx", t_idx_arr),
        ]
    ).filter(pl.Series(no_snow))

    pixel_daily = (
        df_clean.filter(pl.col("dataset_role") == "ismn_surface_train_eval")
        .group_by(["time_idx", "row", "col"])
        .agg(pl.col("soil_moisture").mean().cast(pl.Float32))
    )

    g_path = out_dir / "ground_ismn_train.dat"
    g_mm = np.memmap(g_path, dtype=np.float32, mode="w+", shape=(t_len, h, w))
    g_gb = (t_len * h * w * 4) / 1e9
    for t0 in range(0, t_len, chunk_t):
        t1 = min(t0 + chunk_t, t_len)
        g_mm[t0:t1] = np.nan
        if g_gb >= 1.0:
            evict_memmap_pages(g_mm, t0, t1)
    if pixel_daily.height > 0:
        pixel_daily = pixel_daily.sort("time_idx")
        g_mm[
            pixel_daily["time_idx"].to_numpy(),
            pixel_daily["row"].to_numpy(),
            pixel_daily["col"].to_numpy(),
        ] = pixel_daily["soil_moisture"].to_numpy()
    if g_gb >= 1.0:
        evict_memmap_pages(g_mm, 0, t_len)
    g_mm.flush()
    del g_mm

    cosmos_df = df_clean.filter(pl.col("dataset_role") == "ismn_cosmos_benchmark")
    cosmos_df.write_parquet(out_dir / "ground_cosmos_benchmark.parquet")

    counts = {
        "ismn_pixel_days": int(pixel_daily.height),
        "cosmos_rows": int(cosmos_df.height),
    }

    for holdout in cfg.ground.extra_holdouts:
        h_df = df_clean.filter(pl.col("dataset_role") == holdout.dataset_role)
        out_name = "ground_mesonet_holdout.parquet" if holdout.name == "mesonet" else f"ground_{holdout.name}_holdout.parquet"
        if h_df.height > 0 or not holdout.optional:
            h_df.write_parquet(out_dir / out_name)
        counts[f"holdout_{holdout.name}"] = int(h_df.height)

    print(f"Gridded ground_ismn_train.dat: {pixel_daily.height:,} valid pixel-day targets")
    return counts


def _streaming_fold_stats(
    mm_arr: np.memmap,
    ch_idx: int,
    name: str,
    folds: np.ndarray,
    t_len: int,
    n_folds: int,
    chunk_t: int,
    log1p_set: set[str],
    log_static_set: set[str],
    apply_skew: bool = True,
) -> dict[int, dict[str, float]]:
    fold_n = np.zeros(n_folds, dtype=np.int64)
    fold_sum = np.zeros(n_folds, dtype=np.float64)
    fold_sq = np.zeros(n_folds, dtype=np.float64)
    ref: float | None = None
    fold_masks = [(folds == f) for f in range(n_folds)]

    for t0 in range(0, t_len, chunk_t):
        chunk = mm_arr[t0 : t0 + chunk_t, ch_idx, :, :].astype(np.float32, copy=False)
        if apply_skew:
            chunk = apply_skew_transform(chunk, name, log1p_set, log_static_set)
        if ref is None:
            finite = chunk[np.isfinite(chunk)]
            ref = float(np.mean(finite)) if finite.size > 0 else 0.0

        for f in range(n_folds):
            if not fold_masks[f].any():
                continue
            vals = chunk[:, fold_masks[f]]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            shifted = vals.astype(np.float64) - ref
            fold_n[f] += vals.size
            fold_sum[f] += shifted.sum()
            fold_sq[f] += np.dot(shifted, shifted)
        del chunk

    out: dict[int, dict[str, float]] = {}
    base_ref = 0.0 if ref is None else ref
    for val_fold in range(n_folds):
        other = [f for f in range(n_folds) if f != val_fold]
        n = int(fold_n[other].sum())
        if n == 0:
            out[val_fold] = {"mean": 0.0, "std": 1.0}
            continue
        s = fold_sum[other].sum()
        sq = fold_sq[other].sum()
        mean_shifted = s / n
        var = max((sq / n) - (mean_shifted ** 2), 1e-12)
        out[val_fold] = {"mean": float(base_ref + mean_shifted), "std": float(np.sqrt(var))}
    return out


def _streaming_fold_stats_multi(
    mm_arr: np.memmap,
    ch_specs: list[tuple[int, str]],
    folds: np.ndarray,
    t_len: int,
    n_folds: int,
    chunk_t: int,
    log1p_set: set[str],
    log_static_set: set[str],
    apply_skew: bool = True,
    region_label: str = "",
) -> dict[str, dict[int, dict[str, float]]]:
    """Compute fold-strict mean/std for all requested channels in ONE sequential time pass."""
    n_ch = len(ch_specs)
    fold_n = np.zeros((n_ch, n_folds), dtype=np.int64)
    fold_sum = np.zeros((n_ch, n_folds), dtype=np.float64)
    fold_sq = np.zeros((n_ch, n_folds), dtype=np.float64)
    refs: list[float | None] = [None] * n_ch
    fold_masks = [(folds == f) for f in range(n_folds)]
    active_folds = [f for f in range(n_folds) if fold_masks[f].any()]

    step_t = min(max(1, int(chunk_t)), 64)
    starts = list(range(0, t_len, step_t))
    t0_wall = time.monotonic()
    ch_indices_arr = np.asarray([c_idx for c_idx, _ in ch_specs], dtype=np.int64)
    is_log1p_arr = np.asarray([apply_skew and (name in log1p_set) for _, name in ch_specs], dtype=np.bool_)
    is_log_static_arr = np.asarray([apply_skew and (name in log_static_set) for _, name in ch_specs], dtype=np.bool_)
    refs_arr = np.zeros(n_ch, dtype=np.float64)
    refs_init = np.zeros(n_ch, dtype=np.bool_)
    folds_i32 = np.ascontiguousarray(folds, dtype=np.int32)

    for idx_s, t0 in enumerate(starts, start=1):
        t1 = min(t0 + step_t, t_len)
        blk = mm_arr[t0:t1]
        if _HAS_NUMBA:
            if not refs_init.all():
                for k, (c_idx, name) in enumerate(ch_specs):
                    if not refs_init[k]:
                        ch_arr = blk[:, c_idx, :, :].astype(np.float32, copy=False)
                        if apply_skew:
                            ch_arr = apply_skew_transform(ch_arr, name, log1p_set, log_static_set)
                        finite = ch_arr[np.isfinite(ch_arr)]
                        if finite.size > 0:
                            refs_arr[k] = float(np.mean(finite))
                            refs_init[k] = True
            _fold_stats_chunk_numba(
                blk.astype(np.float32, copy=False),
                ch_indices_arr,
                is_log1p_arr,
                is_log_static_arr,
                folds_i32,
                n_folds,
                refs_arr,
                fold_n,
                fold_sum,
                fold_sq,
            )
            for k in range(n_ch):
                if refs_init[k]:
                    refs[k] = float(refs_arr[k])
        else:
            for k, (c_idx, name) in enumerate(ch_specs):
                ch_arr = blk[:, c_idx, :, :].astype(np.float32, copy=False)
                if apply_skew:
                    ch_arr = apply_skew_transform(ch_arr, name, log1p_set, log_static_set)
                if refs[k] is None:
                    finite = ch_arr[np.isfinite(ch_arr)]
                    refs[k] = float(np.mean(finite)) if finite.size > 0 else 0.0
                ref_k = refs[k]
                assert ref_k is not None
                for f in active_folds:
                    vals = ch_arr[:, fold_masks[f]]
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        continue
                    shifted = vals.astype(np.float64) - ref_k
                    fold_n[k, f] += vals.size
                    fold_sum[k, f] += shifted.sum()
                    fold_sq[k, f] += np.dot(shifted, shifted)
        del blk
        if isinstance(mm_arr, np.memmap):
            evict_memmap_pages(mm_arr, t0, t1)
        if region_label and (idx_s == len(starts) or idx_s % max(1, len(starts) // 10) == 0):
            el = time.monotonic() - t0_wall
            eta = (el / idx_s) * (len(starts) - idx_s)
            _log_compile(
                f"[{region_label}][scalers] [{t1}/{t_len} days | {100.0 * t1 / max(t_len, 1):.0f}%] "
                f"elapsed={el:.1f}s ETA={eta:.1f}s"
            )

    out: dict[str, dict[int, dict[str, float]]] = {}
    for k, (_, name) in enumerate(ch_specs):
        base_ref = 0.0 if refs[k] is None else refs[k]
        ch_out: dict[int, dict[str, float]] = {}
        for val_fold in range(n_folds):
            other = [f for f in range(n_folds) if f != val_fold]
            n = int(fold_n[k, other].sum())
            if n == 0:
                ch_out[val_fold] = {"mean": 0.0, "std": 1.0}
                continue
            s = fold_sum[k, other].sum()
            sq = fold_sq[k, other].sum()
            mean_shifted = s / n
            var = max((sq / n) - (mean_shifted ** 2), 1e-12)
            ch_out[val_fold] = {"mean": float(base_ref + mean_shifted), "std": float(np.sqrt(var))}
        out[name] = ch_out
    return out


def compute_fold_scalers(
    cfg: PipelineConfig,
    grid: MasterGrid,
    t_len: int,
    dynamic_names: list[str],
    static_names: list[str],
    dyn_channels: list[str],
    static_channels: list[str],
    use_4a_lst: bool = False,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute fold-strict mean/std in a single chunked pass per channel."""
    out_dir = cfg.compiled_dir
    h, w = grid.height, grid.width
    n_folds = cfg.compile.n_folds
    chunk_t = cfg.compile.chunk_t
    log1p_set = set(cfg.compile.log1p_channels)
    log_static_set = set(cfg.compile.log_static_channels)
    lst_4a_names = cfg.compile.lst_4a_names

    dyn_mm = np.memmap(
        out_dir / "dynamic_base.dat",
        dtype=np.dtype(cfg.compile.dynamic_dtype),
        mode="r",
        shape=(t_len, len(dynamic_names), h, w),
    )
    lst_mm = (
        np.memmap(
            out_dir / "lst_recon_4a.dat",
            dtype=np.dtype(cfg.compile.lst_4a_dtype),
            mode="r",
            shape=(t_len, len(lst_4a_names), h, w),
        )
        if use_4a_lst
        else None
    )
    static_arr = np.load(out_dir / "static_1km.npy")
    folds = np.load(out_dir / "spatial_folds.npy")

    scalers: dict[str, dict[str, dict[str, float]]] = {f"fold_{f}": {} for f in range(n_folds)}

    active_dyn = [n for n in dyn_channels if n in dynamic_names]
    _log_compile(
        f"[{cfg.region.name}][scalers] Computing 5-fold scalers for {len(active_dyn)} dynamic channels (single-pass)..."
    )
    if active_dyn:
        dyn_specs_idx = [(dynamic_names.index(n), n) for n in active_dyn]
        dyn_stats = _streaming_fold_stats_multi(
            dyn_mm,
            dyn_specs_idx,
            folds,
            t_len,
            n_folds,
            chunk_t,
            log1p_set,
            log_static_set,
            apply_skew=True,
            region_label=cfg.region.name,
        )
        for name, stats in dyn_stats.items():
            for f in range(n_folds):
                scalers[f"fold_{f}"][name] = stats[f]

    if use_4a_lst and lst_mm is not None:
        lst_specs_idx: list[tuple[int, str]] = []
        for name in lst_4a_names:
            if name == "lst_imputed_mask":
                for f in range(n_folds):
                    scalers[f"fold_{f}"][name] = {"mean": 0.0, "std": 1.0}
                continue
            lst_specs_idx.append((lst_4a_names.index(name), name))
        if lst_specs_idx:
            lst_stats = _streaming_fold_stats_multi(
                lst_mm,
                lst_specs_idx,
                folds,
                t_len,
                n_folds,
                chunk_t,
                log1p_set,
                log_static_set,
                apply_skew=False,
            )
            for name, stats in lst_stats.items():
                for f in range(n_folds):
                    scalers[f"fold_{f}"][name] = stats[f]

    for name in static_channels:
        if name not in static_names:
            continue
        c_idx = static_names.index(name)
        for val_fold in range(n_folds):
            train_mask = (folds >= 0) & (folds != val_fold)
            vals = apply_skew_transform(static_arr[c_idx][train_mask], name, log1p_set, log_static_set)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                scalers[f"fold_{val_fold}"][name] = {"mean": 0.0, "std": 1.0}
            else:
                scalers[f"fold_{val_fold}"][name] = {
                    "mean": float(np.mean(vals)),
                    "std": float(max(np.std(vals), 1e-6)),
                }

    del dyn_mm, static_arr, folds
    if lst_mm is not None:
        del lst_mm
    gc.collect()
    return scalers


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def compile_all(
    cfg: PipelineConfig,
    overwrite: bool = False,
    recompute_scalers_4b: bool = False,
    prune_processed_nc: bool = False,
) -> Path:
    """Compile static, dynamic, ground targets, scalers_4a.json, and metadata.json."""
    grid = MasterGrid.from_tif(cfg.static_dir / "master_grid.tif", bbox_wgs84=cfg.region.bbox)
    dates_pl, date_strs = _study_date_series(cfg)
    t_len = len(date_strs)

    static_stack, _, static_names = compile_static_and_folds(cfg, grid)
    water_mask = static_stack[static_names.index("water_mask_1km")] > 0
    dynamic_names = compile_dynamic_base(cfg, grid, dates_pl, date_strs, overwrite=overwrite)
    compile_ground_targets(cfg, grid, date_strs, dynamic_names, water_mask)

    extra_dyn = [
        b
        for e in cfg.datasets.extra_sources
        if e.kind == "dynamic" and e.compile_into_base
        for b in e.bands
    ]
    extra_static = [b for e in cfg.datasets.extra_sources if e.kind == "static" for b in e.bands]

    step_4a_dyn = [c for c in cfg.compile.step_4a_dyn if c in dynamic_names]
    step_4a_static = [c for c in cfg.compile.step_4a_static if c in static_names]
    step_4b_dyn = [c for c in cfg.compile.step_4b_dyn if c in dynamic_names] + [
        c for c in extra_dyn if c not in cfg.compile.step_4b_dyn
    ]
    step_4b_static = [c for c in cfg.compile.step_4b_static if c in static_names] + [
        c for c in extra_static if c not in cfg.compile.step_4b_static
    ]

    scalers_4a = compute_fold_scalers(
        cfg, grid, t_len, dynamic_names, static_names, step_4a_dyn, step_4a_static, use_4a_lst=False
    )
    _atomic_write_json(cfg.compiled_dir / "scalers_4a.json", scalers_4a)

    if recompute_scalers_4b:
        scalers_4b = compute_fold_scalers(
            cfg, grid, t_len, dynamic_names, static_names, step_4b_dyn, step_4b_static, use_4a_lst=True
        )
        _atomic_write_json(cfg.compiled_dir / "scalers_4b.json", scalers_4b)

    h_pad, w_pad = grid.padded_shape(cfg.region.unet_pad_multiple)
    metadata = {
        "region_name": cfg.region.name,
        "bbox_wgs84": list(cfg.region.bbox),
        "start_date": cfg.time.start_date,
        "end_date": cfg.time.end_date,
        "n_days": t_len,
        "grid_shape": [grid.height, grid.width],
        "unet_padded_shape": [h_pad, w_pad],
        "crs": grid.crs,
        "transform": list(grid.transform)[:6],
        "target_utc_time": cfg.time.target_utc_time,
        "ismn_match_policy": cfg.time.ismn_match_policy,
        "dates": date_strs,
        "static_names": static_names,
        "dynamic_base_names": dynamic_names,
        "lst_recon_4a_names": cfg.compile.lst_4a_names,
        "step_4a_dyn": step_4a_dyn,
        "step_4a_static": step_4a_static,
        "step_4b_dyn": step_4b_dyn,
        "step_4b_lst_4a": cfg.compile.lst_4a_names,
        "step_4b_static": step_4b_static,
        "log1p_channels": cfg.compile.log1p_channels,
        "log_static_channels": cfg.compile.log_static_channels,
        "dynamic_base_dtype": cfg.compile.dynamic_dtype,
        "lst_recon_4a_dtype": cfg.compile.lst_4a_dtype,
    }
    meta_path = cfg.compiled_dir / "metadata.json"
    _atomic_write_json(meta_path, metadata)
    if prune_processed_nc:
        for folder in ("SMAP", "ERA5_Land", "Daymet", "MODIS_LST", "MODIS_NBAR"):
            folder_dir = cfg.proc_sat_dir / folder
            if folder_dir.exists():
                for nc_file in folder_dir.glob("*.nc"):
                    nc_file.unlink()
    print(f"Saved scalers_4a.json and metadata.json -> {cfg.compiled_dir}")
    return meta_path


def verify_compiled_dataset(cfg: PipelineConfig, check_4b: bool = False) -> dict[str, Any]:
    """Read-only verification of Compiled/ shapes, masks, water safety, and scalers."""
    out_dir = cfg.compiled_dir
    required = [
        "static_1km.npy",
        "spatial_folds.npy",
        "dynamic_base.dat",
        "lst_recon_4a.dat",
        "ground_ismn_train.dat",
        "ground_cosmos_benchmark.parquet",
        "metadata.json",
        "scalers_4a.json",
    ]
    if check_4b:
        required.append("scalers_4b.json")
    missing = [f for f in required if not (out_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing compiled files in {out_dir}: {missing}")

    with (out_dir / "metadata.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    with (out_dir / "scalers_4a.json").open("r", encoding="utf-8") as f:
        scalers_4a = json.load(f)

    t_len = int(meta["n_days"])
    h, w = map(int, meta["grid_shape"])
    c_base = len(meta["dynamic_base_names"])
    chunk_t = cfg.compile.chunk_t

    static = np.load(out_dir / "static_1km.npy")
    folds = np.load(out_dir / "spatial_folds.npy")
    water = static[meta["static_names"].index("water_mask_1km")] > 0
    land = ~water
    assert static.shape == (len(meta["static_names"]), h, w), f"static shape mismatch: {static.shape}"
    assert folds.shape == (h, w), f"folds shape mismatch: {folds.shape}"
    assert np.all(folds[water] == -1), "Water pixels must have fold == -1"
    land_folds = set(np.unique(folds[land]).tolist())
    assert land_folds.issubset(set(range(cfg.compile.n_folds))), f"Unexpected fold IDs: {land_folds}"

    dyn_mm = open_dynamic_base_memmap(out_dir, meta, mode="r")
    g_mm = np.memmap(out_dir / "ground_ismn_train.dat", dtype=np.float32, mode="r", shape=(t_len, h, w))

    if "sm_surface" in meta["dynamic_base_names"] and land.any():
        sm_idx = meta["dynamic_base_names"].index("sm_surface")
        step = max(1, min(50, t_len))
        sample_sm = dyn_mm[::step, sm_idx, :, :][:, land]
        finite_sm = sample_sm[np.isfinite(sample_sm)]
        if finite_sm.size > 0:
            assert float(finite_sm.min()) >= 0.0 and float(finite_sm.max()) <= 1.0, "sm_surface out of [0, 1]"

    sin_idx = meta["dynamic_base_names"].index("sin_doy")
    assert float(np.max(np.abs(dyn_mm[:, sin_idx, 0, 0]))) <= 1.0001, "sin_doy out of [-1, 1]"

    if water.any():
        assert np.isnan(g_mm[:, water]).all(), "Found ground targets on water pixels!"

    dyn_names_list = list(meta["dynamic_base_names"])
    nan_counts = np.zeros(len(dyn_names_list), dtype=np.int64)
    total_land_per_ch = int(land.sum()) * t_len
    ver_step = min(max(1, int(chunk_t)), 64)
    t_ver0 = time.monotonic()
    _log_compile(f"[{cfg.region.name}][verify] Scanning dynamic_base.dat ({t_len} days, single-pass)...")
    for t0 in range(0, t_len, ver_step):
        t1 = min(t0 + ver_step, t_len)
        blk = dyn_mm[t0:t1]
        for i in range(len(dyn_names_list)):
            nan_counts[i] += int(np.isnan(blk[:, i, :, :][:, land]).sum())
        del blk
        if isinstance(dyn_mm, np.memmap):
            evict_memmap_pages(dyn_mm, t0, t1)
    nan_pcts = {
        name: 100.0 * int(nan_counts[i]) / max(total_land_per_ch, 1)
        for i, name in enumerate(dyn_names_list)
    }
    _log_compile(f"[{cfg.region.name}][verify] Single-pass NaN scan done in {time.monotonic() - t_ver0:.1f}s.")

    valid_targets = sum(int(np.isfinite(g_mm[t0 : t0 + chunk_t]).sum()) for t0 in range(0, t_len, chunk_t))
    cosmos_n = pl.scan_parquet(out_dir / "ground_cosmos_benchmark.parquet").select(pl.len()).collect().item()
    mesonet_path = out_dir / "ground_mesonet_holdout.parquet"
    mesonet_n = (
        pl.scan_parquet(mesonet_path).select(pl.len()).collect().item() if mesonet_path.exists() else 0
    )

    for fold_k, ch_dict in scalers_4a.items():
        for ch, st in ch_dict.items():
            assert np.isfinite(st["mean"]) and np.isfinite(st["std"]) and st["std"] > 0, f"Bad scaler: {fold_k}/{ch}"

    lst_land_nans = None
    if check_4b:
        with (out_dir / "scalers_4b.json").open("r", encoding="utf-8") as f:
            scalers_4b = json.load(f)
        for fold_k, ch_dict in scalers_4b.items():
            for ch, st in ch_dict.items():
                assert np.isfinite(st["mean"]) and np.isfinite(st["std"]) and st["std"] > 0, (
                    f"Bad 4B scaler: {fold_k}/{ch}"
                )
        lst_mm = open_lst_4a_memmap(out_dir, meta, mode="r")
        lst_land_nans = sum(
            int(np.isnan(lst_mm[t0 : t0 + chunk_t, :, :, :][:, :, land]).sum())
            for t0 in range(0, t_len, chunk_t)
        )
        del lst_mm

    t0_bench = time.perf_counter()
    if t_len >= 3:
        rng = np.random.default_rng(0)
        t_indices = rng.integers(1, t_len - 1, size=min(16, t_len))
        _ = np.stack([dyn_mm[t - 1 : t + 2] for t in t_indices], axis=0)
    else:
        _ = np.array(dyn_mm[:])
    dt_ms = (time.perf_counter() - t0_bench) * 1000.0
    del dyn_mm, g_mm

    report = {
        "n_days": t_len,
        "grid_shape": [h, w],
        "n_base_channels": c_base,
        "water_pixels": int(water.sum()),
        "valid_ismn_targets": int(valid_targets),
        "cosmos_rows": int(cosmos_n),
        "mesonet_rows": int(mesonet_n),
        "nan_pcts": nan_pcts,
        "lst_4a_land_nans": lst_land_nans,
        "read_latency_ms": round(dt_ms, 2),
    }
    print(
        f"ALL CHECKS PASSED | Days: {t_len} | Grid: ({h}, {w}) | Water px: {int(water.sum())} "
        f"| ISMN targets: {valid_targets:,} | COSMOS: {cosmos_n:,} | Mesonet: {mesonet_n:,}"
    )
    if lst_land_nans is not None:
        print(f"Step 4A lst_recon_4a.dat land NaNs: {lst_land_nans}")
    return report
