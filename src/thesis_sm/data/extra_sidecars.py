"""Zero-overwrite extra-feature sidecar builders (G1..G4) and Colab bundle packer."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling

from thesis_sm.config import PipelineConfig
from thesis_sm.grid import MODIS_GEOREF_TAG, MasterGrid
from thesis_sm.io_utils import (
    DATE_RE,
    evict_memmap_pages,
    find_raw_tifs,
    index_geotiff_bands,
    read_bands_fast,
    tif_intersects_grid,
)
from thesis_sm.modeling.runtime import FileProgressLogger

try:
    from numba import njit, prange

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False


def _gdal_env(num_threads: int | str = "ALL_CPUS") -> rasterio.Env:
    """Return a rasterio GDAL environment configured for multi-threaded LZW/warp I/O."""
    return rasterio.Env(GDAL_NUM_THREADS=str(num_threads), GDAL_CACHEMAX=512)


def _alloc_nan_memmap(path: Path, shape: tuple[int, ...], dtype: Any = np.float16, chunk_t: int = 256) -> np.memmap:
    """Allocate a writable memmap initialized to NaN in bounded time chunks (low RAM)."""
    mm = np.memmap(path, dtype=dtype, mode="w+", shape=shape)
    total_gb = (int(np.prod(shape)) * np.dtype(dtype).itemsize) / 1e9
    if len(shape) >= 1 and shape[0] > 0:
        log_alloc = total_gb >= 1.0
        if log_alloc:
            print(f"[alloc] Initializing {path.name} ({total_gb:.2f} GB) to NaN...", flush=True)
        for t0 in range(0, shape[0], chunk_t):
            t1 = min(t0 + chunk_t, shape[0])
            mm[t0:t1] = np.nan
            if total_gb >= 1.0:
                evict_memmap_pages(mm, t0, t1)
            if log_alloc and (t1 == shape[0] or (t0 // chunk_t) % 4 == 3):
                print(f"  [alloc] {path.name}: {t1}/{shape[0]} ({100.0 * t1 / shape[0]:.0f}%)", flush=True)
    return mm


def _read_bands_once(src: rasterio.DatasetReader, band_indices: Sequence[int]) -> tuple[np.ndarray, dict[int, int]]:
    """Read unique 1-based band indices in a single fast GDAL pass."""
    return read_bands_fast(src, band_indices)


if _HAS_NUMBA:

    @njit(parallel=True, nogil=True, cache=True)
    def _accum_fold_stats_4d_numba(
        blk: np.ndarray,
        fold_map: np.ndarray,
        is_log1p: np.ndarray,
        is_identity: np.ndarray,
        n_buckets: int,
        cnt: np.ndarray,
        mean: np.ndarray,
        m2: np.ndarray,
    ) -> None:
        t_len, n_c, h, w = blk.shape
        for c in prange(n_c):
            if is_identity[c]:
                continue
            do_log = is_log1p[c]
            for t in range(t_len):
                for r in range(h):
                    for col in range(w):
                        bkt = fold_map[r, col]
                        if bkt < 0 or bkt >= n_buckets:
                            continue
                        v = float(blk[t, c, r, col])
                        if not math.isfinite(v):
                            continue
                        if do_log:
                            v = math.log1p(v if v > 0.0 else 0.0)
                        n_new = cnt[bkt, c] + 1
                        delta = v - mean[bkt, c]
                        mean_new = mean[bkt, c] + delta / n_new
                        delta2 = v - mean_new
                        cnt[bkt, c] = n_new
                        mean[bkt, c] = mean_new
                        m2[bkt, c] += delta * delta2

    @njit(parallel=True, nogil=True, cache=True)
    def _accum_pixel_clim_4d_numba(
        blk: np.ndarray,
        c_sel: np.ndarray,
        valid_land: np.ndarray,
        cnt: np.ndarray,
        mean: np.ndarray,
        m2: np.ndarray,
    ) -> None:
        t_len, _, h, w = blk.shape
        n_out = c_sel.shape[0]
        for out_i in prange(n_out):
            src_c = c_sel[out_i]
            for r in range(h):
                for col in range(w):
                    if not valid_land[r, col]:
                        continue
                    n_cur = cnt[out_i, r, col]
                    m_cur = mean[out_i, r, col]
                    m2_cur = m2[out_i, r, col]
                    for t in range(t_len):
                        v = float(blk[t, src_c, r, col])
                        if math.isfinite(v):
                            n_cur += 1
                            delta = v - m_cur
                            m_cur += delta / n_cur
                            m2_cur += delta * (v - m_cur)
                    cnt[out_i, r, col] = n_cur
                    mean[out_i, r, col] = m_cur
                    m2[out_i, r, col] = m2_cur

    @njit(parallel=True, nogil=True, cache=True)
    def _s1_orbit_means_chunk_numba(
        vv_asc: np.ndarray,
        vh_asc: np.ndarray,
        vv_desc: np.ndarray,
        vh_desc: np.ndarray,
        valid_land: np.ndarray,
        sum_acc: np.ndarray,
        cnt_acc: np.ndarray,
    ) -> None:
        t_len, h, w = vv_asc.shape
        hw = h * w
        for idx in prange(hw):
            r = idx // w
            c = idx % w
            if not valid_land[r, c]:
                continue
            s0 = sum_acc[0, r, c]
            n0 = cnt_acc[0, r, c]
            s1 = sum_acc[1, r, c]
            n1 = cnt_acc[1, r, c]
            s2 = sum_acc[2, r, c]
            n2 = cnt_acc[2, r, c]
            s3 = sum_acc[3, r, c]
            n3 = cnt_acc[3, r, c]
            for t in range(t_len):
                v = float(vv_asc[t, r, c])
                if math.isfinite(v):
                    s0 += v
                    n0 += 1
                v = float(vh_asc[t, r, c])
                if math.isfinite(v):
                    s1 += v
                    n1 += 1
                v = float(vv_desc[t, r, c])
                if math.isfinite(v):
                    s2 += v
                    n2 += 1
                v = float(vh_desc[t, r, c])
                if math.isfinite(v):
                    s3 += v
                    n3 += 1
            sum_acc[0, r, c] = s0
            cnt_acc[0, r, c] = n0
            sum_acc[1, r, c] = s1
            cnt_acc[1, r, c] = n1
            sum_acc[2, r, c] = s2
            cnt_acc[2, r, c] = n2
            sum_acc[3, r, c] = s3
            cnt_acc[3, r, c] = n3

    @njit(parallel=True, nogil=True, cache=True)
    def _s1_locf_chunk_numba(
        vv_asc: np.ndarray,
        vh_asc: np.ndarray,
        vv_desc: np.ndarray,
        vh_desc: np.ndarray,
        valid_land: np.ndarray,
        mu: np.ndarray,
        last_vv: np.ndarray,
        last_vh: np.ndarray,
        last_rvi: np.ndarray,
        seen: np.ndarray,
        days_since: np.ndarray,
        max_days_since: float,
        out_f32: np.ndarray,
    ) -> None:
        t_len, h, w = vv_asc.shape
        hw = h * w
        nan32 = np.float32(np.nan)
        for idx in prange(hw):
            r = idx // w
            c = idx % w
            if not valid_land[r, c]:
                for t in range(t_len):
                    out_f32[t, 0, r, c] = nan32
                    out_f32[t, 1, r, c] = nan32
                    out_f32[t, 2, r, c] = nan32
                    out_f32[t, 3, r, c] = nan32
                    out_f32[t, 4, r, c] = nan32
                continue

            mu_vva = mu[0, r, c]
            mu_vha = mu[1, r, c]
            mu_vvd = mu[2, r, c]
            mu_vhd = mu[3, r, c]
            l_vv = last_vv[r, c]
            l_vh = last_vh[r, c]
            l_rvi = last_rvi[r, c]
            s_flag = seen[r, c]
            ds = days_since[r, c]

            for t in range(t_len):
                vva = float(vv_asc[t, r, c])
                vha = float(vh_asc[t, r, c])
                vvd = float(vv_desc[t, r, c])
                vhd = float(vh_desc[t, r, c])

                vv_sum = 0.0
                vv_cnt = 0
                vv_raw_sum = 0.0
                if math.isfinite(vva):
                    vv_sum += vva - mu_vva
                    vv_raw_sum += vva
                    vv_cnt += 1
                if math.isfinite(vvd):
                    vv_sum += vvd - mu_vvd
                    vv_raw_sum += vvd
                    vv_cnt += 1

                vh_sum = 0.0
                vh_cnt = 0
                vh_raw_sum = 0.0
                if math.isfinite(vha):
                    vh_sum += vha - mu_vha
                    vh_raw_sum += vha
                    vh_cnt += 1
                if math.isfinite(vhd):
                    vh_sum += vhd - mu_vhd
                    vh_raw_sum += vhd
                    vh_cnt += 1

                obs_today = (vv_cnt > 0) and (vh_cnt > 0)
                if s_flag:
                    ds = min(ds + 1.0, max_days_since)
                else:
                    ds = max_days_since

                if obs_today:
                    l_vv = vv_sum / vv_cnt
                    l_vh = vh_sum / vh_cnt
                    vv_r = vv_raw_sum / vv_cnt
                    vh_r = vh_raw_sum / vh_cnt
                    vv_c = min(max(vv_r, -40.0), 10.0)
                    vh_c = min(max(vh_r, -40.0), 10.0)
                    vv_lin = 10.0 ** (vv_c / 10.0)
                    vh_lin = 10.0 ** (vh_c / 10.0)
                    denom = vv_lin + vh_lin
                    if denom < 1e-6:
                        denom = 1e-6
                    l_rvi = 4.0 * vh_lin / denom
                    ds = 0.0
                    s_flag = True

                if s_flag:
                    out_f32[t, 0, r, c] = np.float32(l_vv)
                    out_f32[t, 1, r, c] = np.float32(l_vh)
                    out_f32[t, 2, r, c] = np.float32(l_rvi)
                else:
                    out_f32[t, 0, r, c] = nan32
                    out_f32[t, 1, r, c] = nan32
                    out_f32[t, 2, r, c] = nan32
                ds_c = min(max(ds, 0.0), max_days_since)
                out_f32[t, 3, r, c] = np.float32(ds_c)
                out_f32[t, 4, r, c] = np.float32(1.0 if obs_today else 0.0)

            last_vv[r, c] = l_vv
            last_vh[r, c] = l_vh
            last_rvi[r, c] = l_rvi
            seen[r, c] = s_flag
            days_since[r, c] = ds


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

G3_IDENTITY_CHANNELS: tuple[str, ...] = (
    "swir_valid",
)

G4_CHANNELS: tuple[str, ...] = (
    "s1_vv_anom",
    "s1_vh_anom",
    "s1_vh_vv_rvi",
    "s1_days_since",
    "s1_valid_today",
)

G4_IDENTITY_CHANNELS: tuple[str, ...] = (
    "s1_days_since",
    "s1_valid_today",
)


def extra_sidecar_root(downscale_dir: str | Path) -> Path:
    """Return canonical directory for zero-overwrite extra feature sidecars."""
    return Path(downscale_dir) / "extra_features"


def _date_index(cfg: PipelineConfig) -> list[str]:
    """Return daily ISO date strings for `[cfg.time.start_date, cfg.time.end_date]`."""
    return pd.date_range(cfg.time.start_date, cfg.time.end_date, freq="D").strftime("%Y-%m-%d").tolist()


def _load_grid_and_masks(compiled_dir: Path, cfg: PipelineConfig | None = None) -> tuple[MasterGrid, np.ndarray, np.ndarray]:
    """Load MasterGrid, valid land mask `(H, W)`, and spatial folds `(H, W)`."""
    folds = np.load(compiled_dir / "spatial_folds.npy")
    static = np.load(compiled_dir / "static_1km.npy")
    valid_land = np.isfinite(static[0]) & (folds >= 0)
    if cfg is not None:
        grid = MasterGrid.from_config(cfg)
    else:
        raise ValueError("cfg is required to construct MasterGrid")
    return grid, valid_land, folds


def compute_fold_strict_scalers(
    arr: np.ndarray,
    spatial_folds: np.ndarray,
    valid_land_mask: np.ndarray,
    channel_names: Sequence[str],
    log1p_channels: Sequence[str] = (),
    n_folds: int = 5,
    identity_channels: Sequence[str] = (),
    chunk_t: int = 64,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute fold-strict `(mean, std)` scalers using only pixels with `fold != val_fold`."""
    is_static = arr.ndim == 3
    if not is_static and arr.ndim != 4:
        raise ValueError(f"Expected 3D static or 4D dynamic array, got shape {arr.shape}")
    log1p_set = set(log1p_channels)
    identity_set = set(identity_channels)
    n_f = int(n_folds)
    n_c = len(channel_names)

    if is_static or not _HAS_NUMBA:
        scalers: dict[str, dict[str, dict[str, float]]] = {}
        for val_fold in range(n_f):
            train_mask = valid_land_mask & (spatial_folds != val_fold)
            fold_stats: dict[str, dict[str, float]] = {}
            for c_idx, cname in enumerate(channel_names):
                if cname in identity_set:
                    fold_stats[str(cname)] = {"mean": 0.0, "std": 1.0}
                    continue
                if is_static:
                    vals = np.asarray(arr[c_idx, train_mask], dtype=np.float64)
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
                else:
                    # Streaming Chan combine over time chunks (low RAM fallback)
                    n_tot = 0
                    m_tot = 0.0
                    m2_tot = 0.0
                    for t0 in range(0, arr.shape[0], chunk_t):
                        blk = np.asarray(arr[t0 : t0 + chunk_t, c_idx], dtype=np.float64)[:, train_mask]
                        blk = blk[np.isfinite(blk)]
                        if blk.size == 0:
                            continue
                        if cname in log1p_set:
                            blk = np.log1p(np.clip(blk, 0.0, None))
                        nb = int(blk.size)
                        mb = float(np.mean(blk))
                        m2b = float(np.sum((blk - mb) ** 2))
                        if n_tot == 0:
                            n_tot, m_tot, m2_tot = nb, mb, m2b
                        else:
                            delta = mb - m_tot
                            n_new = n_tot + nb
                            m_tot = m_tot + delta * (nb / n_new)
                            m2_tot = m2_tot + m2b + delta * delta * (n_tot * nb / n_new)
                            n_tot = n_new
                    if n_tot == 0:
                        mean, std = 0.0, 1.0
                    else:
                        mean = m_tot
                        std = math.sqrt(max(m2_tot / n_tot, 0.0))
                        if not np.isfinite(std) or std < 1e-6:
                            std = 1.0
                fold_stats[str(cname)] = {"mean": mean, "std": std}
            scalers[f"fold_{val_fold}"] = fold_stats
        return scalers

    # Single-pass chunked Numba accumulation over 4D array/memmap
    n_buckets = n_f + 1  # extra bucket for any valid land pixel with fold outside [0, n_folds)
    fold_map = np.full(spatial_folds.shape, -1, dtype=np.int32)
    in_range = valid_land_mask & (spatial_folds >= 0) & (spatial_folds < n_f)
    fold_map[in_range] = spatial_folds[in_range].astype(np.int32)
    fold_map[valid_land_mask & ~in_range] = n_f

    is_log1p = np.array([c in log1p_set for c in channel_names], dtype=np.bool_)
    is_identity = np.array([c in identity_set for c in channel_names], dtype=np.bool_)
    cnt = np.zeros((n_buckets, n_c), dtype=np.int64)
    mean_b = np.zeros((n_buckets, n_c), dtype=np.float64)
    m2_b = np.zeros((n_buckets, n_c), dtype=np.float64)

    t_total = arr.shape[0]
    is_mm = isinstance(arr, np.memmap)
    for t0 in range(0, t_total, chunk_t):
        t1 = min(t0 + chunk_t, t_total)
        blk = np.ascontiguousarray(arr[t0:t1], dtype=np.float32)
        _accum_fold_stats_4d_numba(blk, fold_map, is_log1p, is_identity, n_buckets, cnt, mean_b, m2_b)
        del blk
        if is_mm:
            evict_memmap_pages(arr, t0, t1)

    scalers = {}
    for val_fold in range(n_f):
        fold_stats = {}
        for c_idx, cname in enumerate(channel_names):
            if cname in identity_set:
                fold_stats[str(cname)] = {"mean": 0.0, "std": 1.0}
                continue
            n_tot = 0
            m_tot = 0.0
            m2_tot = 0.0
            for bkt in range(n_buckets):
                if bkt == val_fold:
                    continue
                nb = int(cnt[bkt, c_idx])
                if nb == 0:
                    continue
                mb = float(mean_b[bkt, c_idx])
                m2v = float(m2_b[bkt, c_idx])
                if n_tot == 0:
                    n_tot, m_tot, m2_tot = nb, mb, m2v
                else:
                    delta = mb - m_tot
                    n_new = n_tot + nb
                    m_tot = m_tot + delta * (nb / n_new)
                    m2_tot = m2_tot + m2v + delta * delta * (n_tot * nb / n_new)
                    n_tot = n_new
            if n_tot == 0:
                mean, std = 0.0, 1.0
            else:
                mean = float(m_tot)
                std = float(math.sqrt(max(m2_tot / n_tot, 0.0)))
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
    chunk_t: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unsupervised per-pixel `(mean, std)` across all days for `pixel_z_channels`."""
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D (T, C, H, W) array, got shape {arr.shape}")
    t_total, _, h, w = arr.shape
    c_sel = np.array([list(channel_names).index(c) for c in pixel_z_channels], dtype=np.int64)
    n_out = len(c_sel)

    if _HAS_NUMBA:
        cnt = np.zeros((n_out, h, w), dtype=np.int64)
        mean_acc = np.zeros((n_out, h, w), dtype=np.float64)
        m2_acc = np.zeros((n_out, h, w), dtype=np.float64)
        v_mask = np.ascontiguousarray(valid_land_mask, dtype=np.bool_)
        is_mm = isinstance(arr, np.memmap)
        for t0 in range(0, t_total, chunk_t):
            t1 = min(t0 + chunk_t, t_total)
            blk = np.ascontiguousarray(arr[t0:t1], dtype=np.float32)
            _accum_pixel_clim_4d_numba(blk, c_sel, v_mask, cnt, mean_acc, m2_acc)
            del blk
            if is_mm:
                evict_memmap_pages(arr, t0, t1)
        means = np.where((cnt > 0) & v_mask[None, :, :], mean_acc, 0.0).astype(np.float32)
        var = np.where(cnt > 1, m2_acc / np.maximum(cnt, 1), 1.0)
        stds = np.sqrt(np.maximum(var, 1e-6))
        stds = np.where(stds < 1e-6, 1.0, stds)
        stds = np.where(v_mask[None, :, :], stds, 1.0).astype(np.float32)
        return means, stds

    means = np.zeros((n_out, h, w), dtype=np.float32)
    stds = np.ones((n_out, h, w), dtype=np.float32)
    for out_i, src_c in enumerate(c_sel):
        sub = np.asarray(arr[:, int(src_c), :, :], dtype=np.float32)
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
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Compute orbit-normalized S1 anomalies and strictly causal LOCF stack `(T, 5, H, W)`."""
    t_len, h, w = vv_asc.shape
    if out is None:
        out = np.full((t_len, 5, h, w), np.nan, dtype=np.float16)

    if _HAS_NUMBA:
        vva32 = np.asarray(vv_asc, dtype=np.float32)
        vha32 = np.asarray(vh_asc, dtype=np.float32)
        vvd32 = np.asarray(vv_desc, dtype=np.float32)
        vhd32 = np.asarray(vh_desc, dtype=np.float32)
        v_mask = np.ascontiguousarray(valid_land_mask, dtype=np.bool_)
        chunk_t = min(64, max(1, t_len))

        # Sequential time-chunked orbit mean accumulation avoids 31.7 GB random page-fault thrashing
        sum_acc = np.zeros((4, h, w), dtype=np.float64)
        cnt_acc = np.zeros((4, h, w), dtype=np.int64)
        for t0 in range(0, t_len, chunk_t):
            t1 = min(t0 + chunk_t, t_len)
            c_vva = np.ascontiguousarray(vva32[t0:t1], dtype=np.float32)
            c_vha = np.ascontiguousarray(vha32[t0:t1], dtype=np.float32)
            c_vvd = np.ascontiguousarray(vvd32[t0:t1], dtype=np.float32)
            c_vhd = np.ascontiguousarray(vhd32[t0:t1], dtype=np.float32)
            _s1_orbit_means_chunk_numba(c_vva, c_vha, c_vvd, c_vhd, v_mask, sum_acc, cnt_acc)
            del c_vva, c_vha, c_vvd, c_vhd
            for orb in (vv_asc, vh_asc, vv_desc, vh_desc):
                if isinstance(orb, np.memmap):
                    evict_memmap_pages(orb, t0, t1)
        mu = np.where(cnt_acc > 0, sum_acc / np.maximum(cnt_acc, 1), 0.0).astype(np.float64)
        del sum_acc, cnt_acc

        last_vv = np.zeros((h, w), dtype=np.float64)
        last_vh = np.zeros((h, w), dtype=np.float64)
        last_rvi = np.zeros((h, w), dtype=np.float64)
        seen = np.zeros((h, w), dtype=np.bool_)
        days_since = np.full((h, w), float(max_days_since), dtype=np.float64)

        buf_f32 = np.empty((chunk_t, 5, h, w), dtype=np.float32)
        out_is_mm = isinstance(out, np.memmap)
        for t0 in range(0, t_len, chunk_t):
            t1 = min(t0 + chunk_t, t_len)
            dt = t1 - t0
            c_vva = np.ascontiguousarray(vva32[t0:t1], dtype=np.float32)
            c_vha = np.ascontiguousarray(vha32[t0:t1], dtype=np.float32)
            c_vvd = np.ascontiguousarray(vvd32[t0:t1], dtype=np.float32)
            c_vhd = np.ascontiguousarray(vhd32[t0:t1], dtype=np.float32)
            sub_out = buf_f32[:dt]
            _s1_locf_chunk_numba(
                c_vva,
                c_vha,
                c_vvd,
                c_vhd,
                v_mask,
                mu,
                last_vv,
                last_vh,
                last_rvi,
                seen,
                days_since,
                float(max_days_since),
                sub_out,
            )
            del c_vva, c_vha, c_vvd, c_vhd
            out[t0:t1] = sub_out.astype(np.float16)
            if out_is_mm:
                evict_memmap_pages(out, t0, t1)
            for orb in (vv_asc, vh_asc, vv_desc, vh_desc):
                if isinstance(orb, np.memmap):
                    evict_memmap_pages(orb, t0, t1)
        return out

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

    vv_day = np.nanmean(np.stack([vv_asc_a, vv_desc_a], axis=0), axis=0)
    vh_day = np.nanmean(np.stack([vh_asc_a, vh_desc_a], axis=0), axis=0)

    vv_raw = np.nanmean(np.stack([vv_asc, vv_desc], axis=0), axis=0)
    vh_raw = np.nanmean(np.stack([vh_asc, vh_desc], axis=0), axis=0)
    vv_lin = np.power(10.0, np.clip(vv_raw, -40.0, 10.0) / 10.0)
    vh_lin = np.power(10.0, np.clip(vh_raw, -40.0, 10.0) / 10.0)
    rvi_day = np.where(
        np.isfinite(vv_raw) & np.isfinite(vh_raw),
        4.0 * vh_lin / np.maximum(vv_lin + vh_lin, 1e-6),
        np.nan,
    ).astype(np.float32)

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


def _find_source_tifs(
    raw_sat_dir: Path,
    subdir: str,
    stem_pattern: str,
    subdir_fallback: str = "*.tif",
) -> list[Path]:
    """Find GeoTIFFs whether stored flat (`raw_sat_dir/*stem*.tif`) or nested (`raw_sat_dir/subdir/*.tif`)."""
    seen: dict[str, Path] = {}
    for p in find_raw_tifs(raw_sat_dir, stem_pattern):
        seen[str(p)] = p
    sub = raw_sat_dir / subdir
    if sub.exists():
        for p in find_raw_tifs(sub, subdir_fallback):
            seen[str(p)] = p
    return sorted(seen.values())


def _warp_tif_to_master(
    tif_path: Path,
    grid: MasterGrid,
    valid_land_mask: np.ndarray,
    resampling: Resampling = Resampling.bilinear,
    force_modis_sinu: bool = False,
    num_threads: int | None = None,
) -> np.ndarray:
    """Read and warp a multi-band GeoTIFF onto `grid`, masking water to NaN."""
    del force_modis_sinu  # MasterGrid.reproject_batch auto-detects Sinusoidal via is_sinusoidal(src.crs)
    gdal_thr: int | str = num_threads if num_threads is not None else "ALL_CPUS"
    with _gdal_env(gdal_thr):
        with rasterio.open(tif_path) as src:
            arr = src.read().astype(np.float32)
            if src.nodata is not None:
                arr = np.where(arr == src.nodata, np.nan, arr)
            src_crs: Any = src.crs if src.crs is not None else "EPSG:4326"
            warped = grid.reproject_batch(
                arr,
                src_crs=src_crs,
                src_transform=src.transform,
                resampling=resampling,
                num_threads=num_threads,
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

    grid, valid_land, folds = _load_grid_and_masks(cdir, cfg)
    h, w = grid.height, grid.width
    out = np.full((len(G1_CHANNELS), h, w), np.nan, dtype=np.float32)

    merit_tifs = _find_source_tifs(cfg.raw_sat_dir, "MERIT_Hydro", "*merit_hydro*.tif")
    polaris_tifs = _find_source_tifs(cfg.raw_sat_dir, "POLARIS_Extra", "*polaris_extra*.tif")
    per_thr = max(2, (os.cpu_count() or 4) // 2)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_merit = (
            pool.submit(_warp_tif_to_master, merit_tifs[0], grid, valid_land, Resampling.average, False, per_thr)
            if merit_tifs
            else None
        )
        f_polaris = (
            pool.submit(_warp_tif_to_master, polaris_tifs[0], grid, valid_land, Resampling.average, False, per_thr)
            if polaris_tifs
            else None
        )
        if f_merit is not None:
            m_arr = f_merit.result()
            if m_arr.shape[0] >= 2:
                out[0] = m_arr[0]
                out[1] = np.log1p(np.clip(m_arr[1], 0.0, None))
        if f_polaris is not None:
            p_arr = f_polaris.result()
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

    grid, valid_land, folds = _load_grid_and_masks(cdir, cfg)
    dates = _date_index(cfg)
    n_days = len(dates)
    h, w = grid.height, grid.width
    tmp_dat = dat_path.with_name(f".{dat_path.name}.tmp")
    mm = _alloc_nan_memmap(tmp_dat, shape=(n_days, len(G2_CHANNELS), h, w), dtype=np.float16)

    nlcd_imp: np.ndarray | None = None
    nlcd_tifs = _find_source_tifs(cfg.raw_sat_dir, "NLCD", "*nlcd*.tif")
    if nlcd_tifs:
        n_arr = _warp_tif_to_master(nlcd_tifs[0], grid, valid_land, resampling=Resampling.average)
        if n_arr.shape[0] >= 1:
            imp = n_arr[0].astype(np.float32)
            fin_imp = np.isfinite(imp) & valid_land
            if fin_imp.any() and float(np.nanmax(imp[fin_imp])) > 1.5:
                imp = imp / 100.0
            nlcd_imp = np.where(fin_imp, np.clip(imp, 0.0, 1.0), np.nan).astype(np.float16)

    years = list(cfg.time.years())
    years_arr = np.array([int(d[:4]) for d in dates], dtype=np.int32)
    max_workers = min(6, max(1, len(years)))
    gdal_thr = max(1, (os.cpu_count() or 4) // max_workers)

    def _process_cdl_year(yr: int) -> int:
        mask_yr = np.where(years_arr == yr)[0]
        if mask_yr.size == 0:
            return yr
        tifs = _find_source_tifs(cfg.raw_sat_dir, "USDA_CDL", f"*usda_cdl*{yr}*.tif", f"*{yr}*.tif")
        if tifs:
            warped = _warp_tif_to_master(
                tifs[0], grid, valid_land, resampling=Resampling.average, num_threads=gdal_thr
            )
            n_c = min(warped.shape[0], len(G2_CHANNELS))
            yr_frame = np.full((len(G2_CHANNELS), h, w), np.nan, dtype=np.float16)
            yr_frame[:n_c] = warped[:n_c].astype(np.float16)
            if nlcd_imp is not None:
                fin_nlcd = np.isfinite(nlcd_imp) & valid_land
                yr_frame[5] = np.where(fin_nlcd, nlcd_imp, yr_frame[5]).astype(np.float16)
            mm[mask_yr] = yr_frame[None, :, :, :]
        elif nlcd_imp is not None:
            mm[mask_yr, 5] = nlcd_imp[None, :, :]
        return yr

    with FileProgressLogger("build_cdl_nlcd_sidecar", total=len(years), log_path=Path("/tmp/thesis_sm_progress.log")) as plog:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_process_cdl_year, yr) for yr in years]
            for done_i, fut in enumerate(as_completed(futs), start=1):
                yr_done = fut.result()
                plog.step(done=done_i, note=f"year={yr_done}")

    mm.flush()
    scalers = compute_fold_strict_scalers(mm, folds, valid_land, G2_CHANNELS, n_folds=cfg.compile.n_folds)
    del mm
    os.replace(tmp_dat, dat_path)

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

    grid, valid_land, folds = _load_grid_and_masks(cdir, cfg)
    dates = _date_index(cfg)
    n_days = len(dates)
    h, w = grid.height, grid.width
    date_to_idx = {d: i for i, d in enumerate(dates)}

    tmp_dat = dat_path.with_name(f".{dat_path.name}.tmp")
    mm = _alloc_nan_memmap(tmp_dat, shape=(n_days, len(G3_CHANNELS), h, w), dtype=np.float16)

    swir_vars = [
        "Nadir_Reflectance_Band6",
        "Nadir_Reflectance_Band7",
        "BRDF_Albedo_Band_Mandatory_Quality_Band6",
        "BRDF_Albedo_Band_Mandatory_Quality_Band7",
    ]
    nir_vars = [
        "Nadir_Reflectance_Band2",
        "BRDF_Albedo_Band_Mandatory_Quality_Band2",
    ]
    smap_map = {
        "sm_rootzone": 4,
        "sm_profile": 5,
        "land_evapotranspiration_flux": 6,
        "soil_temp_layer1": 7,
        "heat_flux_latent": 8,
        "heat_flux_sensible": 9,
        "leaf_area_index": 10,
    }
    era5_vars = [
        "volumetric_soil_water_layer_1",
        "volumetric_soil_water_layer_2",
        "u_component_of_wind_10m",
        "v_component_of_wind_10m",
        "total_evaporation_hourly",
    ]

    years = list(cfg.time.years())
    max_workers = min(3, max(1, (os.cpu_count() or 2) // 2), max(1, len(years)))
    gdal_thr = max(2, (os.cpu_count() or 4) // max_workers)

    def _process_swir_flux_year(yr: int) -> int:
        yr_indices = [idx for idx, d in enumerate(dates) if d.startswith(f"{yr}-")]
        for d_i in yr_indices:
            mm[d_i, 3, valid_land] = np.float16(0.0)

        with _gdal_env(gdal_thr):
            # (a) MODIS MCD43A4 SWIR (Band6, Band7) + aligned base MCD43A4 NIR (Band2)
            # Process half-year by half-year across ALL intersecting spatial tiles to cap RAM
            # and preserve 100% spatial coverage on multi-tile GEE exports.
            prefer_all_mcd = "MODIS_MCD43A4_ALL" in cfg.datasets.enabled

            def _resolve_modis_half(half_tag: str | None) -> tuple[tuple[list[Path], Path | None] | None, tuple[list[Path], Path | None] | None]:
                suf = f"_{half_tag}" if half_tag else ""
                tifs_all = _find_source_tifs(
                    cfg.raw_sat_dir,
                    "MODIS_MCD43A4_ALL",
                    f"*mcd43a4_all_{yr}{suf}*.tif",
                    f"*{yr}{suf}*.tif",
                )
                tifs_swir = _find_source_tifs(
                    cfg.raw_sat_dir,
                    "MODIS_MCD43A4_SWIR",
                    f"*mcd43a4_swir_{yr}{suf}*.tif",
                    f"*{yr}{suf}*.tif",
                )
                tifs_n = [
                    p
                    for p in find_raw_tifs(cfg.raw_sat_dir, f"*mcd43a4_{yr}{suf}*.tif")
                    if "swir" not in p.name.lower() and "all" not in p.name.lower()
                ]
                swir_spec: tuple[list[Path], Path | None] | None = None
                if prefer_all_mcd and tifs_all:
                    swir_spec = (tifs_all, cfg.manifest_dir / f"MODIS_MCD43A4_ALL_{yr}{suf}.csv")
                elif tifs_swir:
                    swir_spec = (tifs_swir, cfg.manifest_dir / f"MODIS_MCD43A4_SWIR_{yr}{suf}.csv")
                elif tifs_all:
                    swir_spec = (tifs_all, cfg.manifest_dir / f"MODIS_MCD43A4_ALL_{yr}{suf}.csv")

                nir_spec: tuple[list[Path], Path | None] | None = None
                if prefer_all_mcd and tifs_all:
                    nir_spec = (tifs_all, cfg.manifest_dir / f"MODIS_MCD43A4_ALL_{yr}{suf}.csv")
                elif tifs_n:
                    nir_spec = (tifs_n, cfg.manifest_dir / f"MODIS_MCD43A4_{yr}{suf}.csv")
                elif tifs_all:
                    nir_spec = (tifs_all, cfg.manifest_dir / f"MODIS_MCD43A4_ALL_{yr}{suf}.csv")
                return swir_spec, nir_spec

            half_pairs = [_resolve_modis_half("H1"), _resolve_modis_half("H2")]
            if not any(sp is not None for sp, _ in half_pairs):
                half_pairs = [_resolve_modis_half(None)]

            for swir_spec, nir_spec in half_pairs:
                if swir_spec is None:
                    continue
                swir_tiles, manifest_csv = swir_spec
                active_swir = [p for p in swir_tiles if tif_intersects_grid(p, grid)] or swir_tiles
                bdf = index_geotiff_bands(active_swir[0], swir_vars, manifest_csv)
                if bdf.empty:
                    continue
                piv = bdf.pivot(index="date", columns="var", values="band_idx")
                if "Nadir_Reflectance_Band6" not in piv.columns or "Nadir_Reflectance_Band7" not in piv.columns:
                    continue
                has_qa = (
                    "BRDF_Albedo_Band_Mandatory_Quality_Band6" in piv.columns
                    and "BRDF_Albedo_Band_Mandatory_Quality_Band7" in piv.columns
                )
                req_cols = swir_vars if has_qa else ["Nadir_Reflectance_Band6", "Nadir_Reflectance_Band7"]
                piv = piv.dropna(subset=req_cols)
                valid_dates = [d for d in sorted(piv.index.tolist()) if d in date_to_idx]
                if not valid_dates:
                    continue

                b6_idx = [int(piv.loc[d, "Nadir_Reflectance_Band6"]) for d in valid_dates]
                b7_idx = [int(piv.loc[d, "Nadir_Reflectance_Band7"]) for d in valid_dates]
                qa6_idx = [int(piv.loc[d, "BRDF_Albedo_Band_Mandatory_Quality_Band6"]) for d in valid_dates] if has_qa else []
                qa7_idx = [int(piv.loc[d, "BRDF_Albedo_Band_Mandatory_Quality_Band7"]) for d in valid_dates] if has_qa else []

                r6_by_day: dict[int, np.ndarray] = {}
                r7_by_day: dict[int, np.ndarray] = {}
                for tif_path in active_swir:
                    with rasterio.open(tif_path) as src:
                        src_crs: Any = src.crs if src.crs is not None else "EPSG:4326"
                        src_tf = src.transform
                        is_pixel_ilv = src.interleaving == rasterio.enums.Interleaving.pixel
                        all_raw: np.ndarray | None = None
                        all_pos: dict[int, int] = {}
                        if is_pixel_ilv:
                            all_raw, all_pos = _read_bands_once(src, b6_idx + b7_idx + qa6_idx + qa7_idx)
                        for c0 in range(0, len(valid_dates), 32):
                            c1 = min(c0 + 32, len(valid_dates))
                            sub_dates = valid_dates[c0:c1]
                            sub_b6 = b6_idx[c0:c1]
                            sub_b7 = b7_idx[c0:c1]
                            sub_qa6 = qa6_idx[c0:c1] if has_qa else []
                            sub_qa7 = qa7_idx[c0:c1] if has_qa else []
                            if all_raw is not None:
                                raw_all, pos = all_raw, all_pos
                            else:
                                raw_all, pos = _read_bands_once(src, sub_b6 + sub_b7 + sub_qa6 + sub_qa7)

                            m = len(sub_dates)
                            b6 = raw_all[[pos[b] for b in sub_b6]].astype(np.float32)
                            b7 = raw_all[[pos[b] for b in sub_b7]].astype(np.float32)
                            if has_qa:
                                good = (raw_all[[pos[b] for b in sub_qa6]] <= 1) & (raw_all[[pos[b] for b in sub_qa7]] <= 1)
                            else:
                                good = np.ones_like(b6, dtype=bool)
                            if all_raw is None:
                                del raw_all

                            both_src = np.empty((2 * m, b6.shape[1], b6.shape[2]), dtype=np.float32)
                            both_src[:m] = np.where(good & (b6 > 0), b6 * 0.0001, np.nan)
                            both_src[m:] = np.where(good & (b7 > 0), b7 * 0.0001, np.nan)
                            del b6, b7, good

                            warped = grid.reproject_batch(
                                both_src, src_crs=src_crs, src_transform=src_tf, resampling=Resampling.average, num_threads=gdal_thr
                            )
                            del both_src
                            warped[:, ~valid_land] = np.nan

                            for k, d_str in enumerate(sub_dates):
                                d_idx = date_to_idx[d_str]
                                w6 = warped[k]
                                w7 = warped[m + k]
                                prev6 = r6_by_day.get(d_idx)
                                if prev6 is None:
                                    r6_by_day[d_idx] = w6.copy()
                                else:
                                    ok6 = np.isfinite(w6)
                                    prev6[ok6] = w6[ok6]
                                prev7 = r7_by_day.get(d_idx)
                                if prev7 is None:
                                    r7_by_day[d_idx] = w7.copy()
                                else:
                                    ok7 = np.isfinite(w7)
                                    prev7[ok7] = w7[ok7]
                            del warped
                        del all_raw
                    gc.collect()

                for d_idx, r6_f in r6_by_day.items():
                    r7_f = r7_by_day[d_idx]
                    v_swir = np.isfinite(r6_f) & np.isfinite(r7_f) & valid_land
                    r7_c = np.clip(r7_f, 1e-4, 1.0)
                    str_val = ((1.0 - r7_c) ** 2) / (2.0 * r7_c)
                    mm[d_idx, 0] = np.where(v_swir, str_val, np.nan).astype(np.float16)
                    mm[d_idx, 3] = np.where(valid_land, v_swir.astype(np.float32), np.nan).astype(np.float16)

                if r6_by_day and nir_spec is not None:
                    nir_tiles, nir_manifest = nir_spec
                    active_nir = [p for p in nir_tiles if tif_intersects_grid(p, grid)] or nir_tiles
                    nbdf = index_geotiff_bands(active_nir[0], nir_vars, nir_manifest)
                    if not nbdf.empty:
                        npiv = nbdf.pivot(index="date", columns="var", values="band_idx")
                        if "Nadir_Reflectance_Band2" in npiv.columns:
                            has_nqa = "BRDF_Albedo_Band_Mandatory_Quality_Band2" in npiv.columns
                            n_cols = nir_vars if has_nqa else ["Nadir_Reflectance_Band2"]
                            npiv = npiv.dropna(subset=n_cols)
                            nir_dates = [d for d in sorted(npiv.index.tolist()) if date_to_idx.get(d) in r6_by_day]
                            if nir_dates:
                                b2_idx = [int(npiv.loc[d, "Nadir_Reflectance_Band2"]) for d in nir_dates]
                                qa2_idx = [int(npiv.loc[d, "BRDF_Albedo_Band_Mandatory_Quality_Band2"]) for d in nir_dates] if has_nqa else []
                                nir_by_day: dict[int, np.ndarray] = {}
                                for nir_tif in active_nir:
                                    with rasterio.open(nir_tif) as src:
                                        src_crs_n: Any = src.crs if src.crs is not None else "EPSG:4326"
                                        src_tf_n = src.transform
                                        is_pixel_ilv_n = src.interleaving == rasterio.enums.Interleaving.pixel
                                        all_raw_n: np.ndarray | None = None
                                        all_pos_n: dict[int, int] = {}
                                        if is_pixel_ilv_n:
                                            all_raw_n, all_pos_n = _read_bands_once(src, b2_idx + qa2_idx)
                                        for c0 in range(0, len(nir_dates), 32):
                                            c1 = min(c0 + 32, len(nir_dates))
                                            sub_ndates = nir_dates[c0:c1]
                                            sub_b2 = b2_idx[c0:c1]
                                            sub_qa2 = qa2_idx[c0:c1] if has_nqa else []
                                            if all_raw_n is not None:
                                                raw_n, pos_n = all_raw_n, all_pos_n
                                            else:
                                                raw_n, pos_n = _read_bands_once(src, sub_b2 + sub_qa2)

                                            b2 = raw_n[[pos_n[b] for b in sub_b2]].astype(np.float32)
                                            good2 = (raw_n[[pos_n[b] for b in sub_qa2]] <= 1) if has_nqa else np.ones_like(b2, dtype=bool)
                                            if all_raw_n is None:
                                                del raw_n
                                            nir_src = np.where(good2 & (b2 > 0), b2 * 0.0001, np.nan).astype(np.float32)
                                            del b2, good2

                                            warped_n = grid.reproject_batch(
                                                nir_src, src_crs=src_crs_n, src_transform=src_tf_n, resampling=Resampling.average, num_threads=gdal_thr
                                            )
                                            del nir_src
                                            warped_n[:, ~valid_land] = np.nan

                                            for k, d_str in enumerate(sub_ndates):
                                                d_idx = date_to_idx[d_str]
                                                wn = warped_n[k]
                                                prev_n = nir_by_day.get(d_idx)
                                                if prev_n is None:
                                                    nir_by_day[d_idx] = wn.copy()
                                                else:
                                                    ok_n = np.isfinite(wn)
                                                    prev_n[ok_n] = wn[ok_n]
                                            del warped_n
                                        del all_raw_n
                                    gc.collect()
                                for d_idx, nir_f in nir_by_day.items():
                                    r6_f = r6_by_day[d_idx]
                                    r7_f = r7_by_day[d_idx]
                                    ok_3 = np.isfinite(nir_f) & np.isfinite(r6_f) & np.isfinite(r7_f) & valid_land
                                    ndmi_v = np.clip((nir_f - r6_f) / np.maximum(nir_f + r6_f, 1e-5), -1.0, 1.0)
                                    nmdi_v = np.clip((nir_f - (r6_f - r7_f)) / np.maximum(nir_f + (r6_f - r7_f), 1e-5), -1.0, 1.0)
                                    mm[d_idx, 1] = np.where(ok_3, ndmi_v, np.nan).astype(np.float16)
                                    mm[d_idx, 2] = np.where(ok_3, nmdi_v, np.nan).astype(np.float16)
                                nir_by_day.clear()
                r6_by_day.clear()
                r7_by_day.clear()
                gc.collect()

            # (b) SMAP L4 Fluxes (channels 4..10)
            smap_all_tifs = _find_source_tifs(
                cfg.raw_sat_dir, "SMAP_L4_ALL", f"*smap_l4_all_{yr}*.tif", f"*{yr}*.tif"
            )
            smap_flux_tifs = _find_source_tifs(
                cfg.raw_sat_dir, "SMAP_L4_Fluxes", f"*smap_l4_fluxes_{yr}*.tif", f"*{yr}*.tif"
            )
            if "SMAP_L4_ALL" in cfg.datasets.enabled and smap_all_tifs:
                smap_tifs, smap_manifest = smap_all_tifs, cfg.manifest_dir / f"SMAP_L4_ALL_{yr}.csv"
            elif smap_flux_tifs:
                smap_tifs, smap_manifest = smap_flux_tifs, cfg.manifest_dir / f"SMAP_L4_Fluxes_{yr}.csv"
            else:
                smap_tifs, smap_manifest = smap_all_tifs, cfg.manifest_dir / f"SMAP_L4_ALL_{yr}.csv"
            for smap_tif in smap_tifs:
                sbdf = index_geotiff_bands(
                    smap_tif, list(smap_map.keys()), smap_manifest
                )
                if sbdf.empty:
                    continue
                s_tasks: list[tuple[int, int, int]] = []
                for _, row in sbdf.iterrows():
                    ch_i = smap_map.get(str(row["var"]))
                    d_i = date_to_idx.get(str(row["date"]))
                    if ch_i is not None and d_i is not None:
                        s_tasks.append((int(row["band_idx"]), ch_i, d_i))
                if s_tasks:
                    with rasterio.open(smap_tif) as src:
                        s_crs: Any = src.crs if src.crs is not None else "EPSG:4326"
                        s_tf = src.transform
                        s_nd = src.nodata
                        # 9 km SMAP raw read is tiny (~68 MB/yr); read once, chunk only the 1 km reprojection!
                        raw_s, pos_s = _read_bands_once(src, [b for b, _, _ in s_tasks])
                    for c0 in range(0, len(s_tasks), 64):
                        sub_tasks = s_tasks[c0 : c0 + 64]
                        blk = raw_s[[pos_s[b] for b, _, _ in sub_tasks]].astype(np.float32)
                        if s_nd is not None:
                            blk = np.where(blk == s_nd, np.nan, blk)
                        blk = np.where(blk <= -9000.0, np.nan, blk)
                        warped = grid.reproject_batch(
                            blk, src_crs=s_crs, src_transform=s_tf, resampling=Resampling.bilinear, num_threads=gdal_thr
                        )
                        del blk
                        warped[:, ~valid_land] = np.nan
                        for k, (_, ch_i, d_i) in enumerate(sub_tasks):
                            mm[d_i, ch_i] = warped[k].astype(np.float16)
                        del warped
                    del raw_s

            # (c) ERA5-Land Fluxes (channels 11..14)
            era5_all_tifs = _find_source_tifs(
                cfg.raw_sat_dir, "ERA5_Land_ALL", f"*era5_land_all_{yr}*.tif", f"*{yr}*.tif"
            )
            era5_flux_tifs = _find_source_tifs(
                cfg.raw_sat_dir, "ERA5_Land_Fluxes", f"*era5_land_fluxes_{yr}*.tif", f"*{yr}*.tif"
            )
            if "ERA5_Land_ALL" in cfg.datasets.enabled and era5_all_tifs:
                era5_tifs, era5_manifest = era5_all_tifs, cfg.manifest_dir / f"ERA5_Land_ALL_{yr}.csv"
            elif era5_flux_tifs:
                era5_tifs, era5_manifest = era5_flux_tifs, cfg.manifest_dir / f"ERA5_Land_Fluxes_{yr}.csv"
            else:
                era5_tifs, era5_manifest = era5_all_tifs, cfg.manifest_dir / f"ERA5_Land_ALL_{yr}.csv"
            u10_by_day: dict[int, np.ndarray] = {}
            v10_by_day: dict[int, np.ndarray] = {}
            for era5_tif in era5_tifs:
                ebdf = index_geotiff_bands(
                    era5_tif, era5_vars, era5_manifest
                )
                if ebdf.empty:
                    continue
                e_tasks: list[tuple[int, str, int]] = []
                for _, row in ebdf.iterrows():
                    vname = str(row["var"])
                    d_i = date_to_idx.get(str(row["date"]))
                    if d_i is not None and vname in era5_vars:
                        e_tasks.append((int(row["band_idx"]), vname, d_i))
                if e_tasks:
                    with rasterio.open(era5_tif) as src:
                        e_crs: Any = src.crs if src.crs is not None else "EPSG:4326"
                        e_tf = src.transform
                        e_nd = src.nodata
                        # 9 km ERA5 raw read is tiny (~48 MB/yr); read once, chunk only the 1 km reprojection!
                        raw_e, pos_e = _read_bands_once(src, [b for b, _, _ in e_tasks])
                    for c0 in range(0, len(e_tasks), 64):
                        sub_tasks = e_tasks[c0 : c0 + 64]
                        blk = raw_e[[pos_e[b] for b, _, _ in sub_tasks]].astype(np.float32)
                        if e_nd is not None:
                            blk = np.where(blk == e_nd, np.nan, blk)
                        warped = grid.reproject_batch(
                            blk, src_crs=e_crs, src_transform=e_tf, resampling=Resampling.bilinear, num_threads=gdal_thr
                        )
                        del blk
                        warped[:, ~valid_land] = np.nan
                        for k, (_, vname, d_i) in enumerate(sub_tasks):
                            frame = warped[k]
                            if vname == "volumetric_soil_water_layer_1":
                                mm[d_i, 11] = frame.astype(np.float16)
                            elif vname == "volumetric_soil_water_layer_2":
                                mm[d_i, 12] = frame.astype(np.float16)
                            elif vname == "total_evaporation_hourly":
                                mm[d_i, 14] = frame.astype(np.float16)
                            elif vname == "u_component_of_wind_10m":
                                u10_by_day[d_i] = frame.copy()
                            elif vname == "v_component_of_wind_10m":
                                v10_by_day[d_i] = frame.copy()
                        del warped
                    del raw_e
            for d_i, u_f in u10_by_day.items():
                v_f = v10_by_day.get(d_i)
                if v_f is not None:
                    w_mag = np.hypot(u_f, v_f)
                    ok_w = np.isfinite(w_mag) & valid_land
                    mm[d_i, 13] = np.where(ok_w, w_mag, np.nan).astype(np.float16)
            u10_by_day.clear()
            v10_by_day.clear()
            if yr_indices:
                evict_memmap_pages(mm, yr_indices[0], yr_indices[-1] + 1)
            gc.collect()
        return yr

    with FileProgressLogger("build_swir_flux_sidecar", total=len(years), log_path=Path("/tmp/thesis_sm_progress.log")) as plog:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_process_swir_flux_year, yr) for yr in years]
            for done_i, fut in enumerate(as_completed(futs), start=1):
                yr_done = fut.result()
                plog.step(done=done_i, note=f"year={yr_done}")

    mm.flush()
    scalers = compute_fold_strict_scalers(
        mm,
        folds,
        valid_land,
        G3_CHANNELS,
        n_folds=cfg.compile.n_folds,
        identity_channels=G3_IDENTITY_CHANNELS,
    )
    clim_mean, clim_std = compute_pixel_clim_stats(mm, valid_land, G3_CHANNELS, G3_PIXEL_Z_CHANNELS)
    del mm
    os.replace(tmp_dat, dat_path)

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
            "identity_channels": list(G3_IDENTITY_CHANNELS),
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

    grid, valid_land, folds = _load_grid_and_masks(cdir, cfg)
    dates = _date_index(cfg)
    n_days = len(dates)
    h, w = grid.height, grid.width
    date_to_idx = {d: i for i, d in enumerate(dates)}

    slots = ("vv_asc", "vh_asc", "vv_desc", "vh_desc")
    orbits_bytes = len(slots) * n_days * h * w * 4
    s1_tmp_ctx = tempfile.TemporaryDirectory(prefix=".s1_orbits_", dir=sdir) if orbits_bytes > 2 * 1024**3 else None
    if s1_tmp_ctx is not None:
        orbits = {
            s: _alloc_nan_memmap(Path(s1_tmp_ctx.name) / f"{s}.dat", shape=(n_days, h, w), dtype=np.float32)
            for s in slots
        }
    else:
        orbits = {s: np.full((n_days, h, w), np.nan, dtype=np.float32) for s in slots}
    suffix_map = (
        ("_vv_asc", "vv_asc"),
        ("_vh_asc", "vh_asc"),
        ("_vv_desc", "vv_desc"),
        ("_vh_desc", "vh_desc"),
    )

    years = list(cfg.time.years())
    max_workers = min(4, max(1, (os.cpu_count() or 2) // 2), max(1, len(years)))
    gdal_thr = max(2, (os.cpu_count() or 4) // max_workers)

    def _process_s1_year(yr: int) -> int:
        yr_day_indices = [idx for idx, d in enumerate(dates) if d.startswith(f"{yr}-")]
        if not yr_day_indices:
            return yr
        d_start = yr_day_indices[0]
        d_len = yr_day_indices[-1] - d_start + 1
        yr_sums = {s: np.zeros((d_len, h, w), dtype=np.float32) for s in slots}
        yr_cnts = {s: np.zeros((d_len, h, w), dtype=np.uint16) for s in slots}

        mdf: pd.DataFrame | None = None
        sys_idx_to_date: dict[str, str] = {}
        manifest_csv = cfg.manifest_dir / f"Sentinel1_SAR_{yr}.csv"
        if manifest_csv.exists() and manifest_csv.stat().st_size > 0:
            mdf = pd.read_csv(manifest_csv)
            if {"system_index", "date"}.issubset(mdf.columns):
                for _, row in mdf.iterrows():
                    sys_idx_to_date[str(row["system_index"])] = str(row["date"])

        tifs = _find_source_tifs(cfg.raw_sat_dir, "Sentinel1_SAR", f"*s1_sar*{yr}*.tif", f"*{yr}*.tif")
        with _gdal_env(gdal_thr):
            for tif in tifs:
                with rasterio.open(tif) as src:
                    descs = list(src.descriptions) if any(src.descriptions) else []
                    src_crs: Any = src.crs if src.crs is not None else "EPSG:4326"
                    src_transform = src.transform
                    src_nodata = src.nodata
                    band_count = src.count

                    matched: list[tuple[int, str, int]] = []
                    for b_idx in range(1, band_count + 1):
                        desc = descs[b_idx - 1] if b_idx - 1 < len(descs) else ""
                        desc_low = desc.lower()
                        slot_match: str | None = None
                        img_id = ""
                        for suf, slot_name in suffix_map:
                            if desc_low.endswith(suf):
                                slot_match = slot_name
                                img_id = desc[: len(desc) - len(suf)]
                                break
                        if slot_match is None:
                            continue
                        date_str = sys_idx_to_date.get(img_id)
                        if date_str is None:
                            m = DATE_RE.search(desc)
                            if m:
                                date_str = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
                        if date_str is None:
                            continue
                        day_idx = date_to_idx.get(date_str)
                        if day_idx is not None and d_start <= day_idx < d_start + d_len:
                            matched.append((b_idx, slot_match, day_idx - d_start))

                    if (
                        not matched
                        and mdf is not None
                        and len(mdf) == band_count
                        and {"system_index", "date", "band"}.issubset(mdf.columns)
                    ):
                        for row_idx, row in mdf.iterrows():
                            orbit = "asc" if str(row["system_index"]).startswith("1_") else "desc"
                            pol = str(row["band"]).lower()
                            slot_name = f"{pol}_{orbit}"
                            if slot_name not in slots:
                                continue
                            day_idx = date_to_idx.get(str(row["date"]))
                            if day_idx is not None and d_start <= day_idx < d_start + d_len:
                                matched.append((int(row_idx) + 1, slot_name, day_idx - d_start))

                    if matched:
                        raw_s1, pos_s1 = _read_bands_once(src, [b for b, _, _ in matched])
                        for c0 in range(0, len(matched), 64):
                            sub_m = matched[c0 : c0 + 64]
                            arr_chunk = raw_s1[[pos_s1[b] for b, _, _ in sub_m]].astype(np.float32)
                            if src_nodata is not None:
                                arr_chunk = np.where(arr_chunk == src_nodata, np.nan, arr_chunk)
                            warped = grid.reproject_batch(
                                arr_chunk,
                                src_crs=src_crs,
                                src_transform=src_transform,
                                resampling=Resampling.average,
                                num_threads=gdal_thr,
                            )
                            del arr_chunk
                            warped[:, ~valid_land] = np.nan
                            for k, (_, slot_name, rel_idx) in enumerate(sub_m):
                                frame = warped[k]
                                fin = np.isfinite(frame)
                                yr_sums[slot_name][rel_idx][fin] += frame[fin]
                                yr_cnts[slot_name][rel_idx][fin] += 1
                            del warped
                        del raw_s1
                    elif band_count >= 4:
                        warped = _warp_tif_to_master(
                            tif, grid, valid_land, resampling=Resampling.average, num_threads=gdal_thr
                        )
                        for k, slot_name in enumerate(slots):
                            frame = warped[k]
                            fin = np.isfinite(frame)
                            yr_sums[slot_name][0][fin] += frame[fin]
                            yr_cnts[slot_name][0][fin] += 1

        for s in slots:
            c_arr = yr_cnts[s]
            orbits[s][d_start : d_start + d_len] = np.where(
                c_arr > 0, yr_sums[s] / np.maximum(c_arr, 1), np.nan
            ).astype(np.float32)
            if isinstance(orbits[s], np.memmap):
                evict_memmap_pages(orbits[s], d_start, d_start + d_len)
        return yr

    try:
        with FileProgressLogger("build_s1_sar_sidecar", total=len(years), log_path=Path("/tmp/thesis_sm_progress.log")) as plog:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_process_s1_year, yr) for yr in years]
                for done_i, fut in enumerate(as_completed(futs), start=1):
                    yr_done = fut.result()
                    plog.step(done=done_i, note=f"year={yr_done}")

        tmp_dat = dat_path.with_name(f".{dat_path.name}.tmp")
        mm = _alloc_nan_memmap(tmp_dat, shape=(n_days, len(G4_CHANNELS), h, w), dtype=np.float16)
        compute_causal_s1_locf(
            orbits["vv_asc"],
            orbits["vh_asc"],
            orbits["vv_desc"],
            orbits["vh_desc"],
            valid_land,
            out=mm,
        )
        orbits.clear()
        gc.collect()
    finally:
        orbits.clear()
        if s1_tmp_ctx is not None:
            s1_tmp_ctx.cleanup()
    mm.flush()

    scalers = compute_fold_strict_scalers(
        mm,
        folds,
        valid_land,
        G4_CHANNELS,
        n_folds=cfg.compile.n_folds,
        identity_channels=G4_IDENTITY_CHANNELS,
    )
    del mm
    os.replace(tmp_dat, dat_path)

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
            "identity_channels": list(G4_IDENTITY_CHANNELS),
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


STEP4A_BUNDLE_FILES: tuple[str, ...] = (
    "metadata.json",
    "scalers_4a.json",
    "static_1km.npy",
    "spatial_folds.npy",
    "dynamic_base.dat",
)


def _try_import_zstd() -> Any | None:
    """Return Python 3.14+ stdlib `compression.zstd` module if available."""
    try:
        from compression import zstd

        return zstd
    except ImportError:  # pragma: no cover
        return None


def _exclude_proxies(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    """Filter out `downscale/proxies/` from Colab archives."""
    norm = tarinfo.name.lstrip("./")
    if norm == "downscale/proxies" or norm.startswith("downscale/proxies/"):
        return None
    return tarinfo


def _write_tar_archive(
    src_dir: Path,
    rel_paths: Sequence[str],
    output_path: str | Path,
    tar_filter: Any | None = None,
    rclone_dest: str | None = None,
    zstd_level: int = 3,
) -> Path:
    """Write `.tar`, `.tar.zst` (external `zstd` or Python 3.14 `compression.zstd`), or `.tar.gz` atomically."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(f".{out.name}.tmp")
    lvl = max(1, int(zstd_level))

    zstd_bin = shutil.which("zstd")
    zstd_mod = _try_import_zstd()
    try:
        if out.suffix == ".tar":
            with tarfile.open(tmp_out, "w") as tf:
                for rel in rel_paths:
                    tf.add(src_dir / rel, arcname=rel, filter=tar_filter)
        elif out.suffix == ".zst" and zstd_bin is not None:
            tar_tmp = out.with_name(f".{out.stem}.tar.tmp")
            try:
                with tarfile.open(tar_tmp, "w") as tf:
                    for rel in rel_paths:
                        tf.add(src_dir / rel, arcname=rel, filter=tar_filter)
                subprocess.run([zstd_bin, "-T0", f"-{lvl}", "-f", str(tar_tmp), "-o", str(tmp_out)], check=True)
            finally:
                tar_tmp.unlink(missing_ok=True)
        elif out.suffix == ".zst" and zstd_mod is not None:
            workers = min(4, os.cpu_count() or 1)
            zstd_opts = {
                zstd_mod.CompressionParameter.compression_level: lvl,
                zstd_mod.CompressionParameter.nb_workers: workers,
            }
            try:
                tf = tarfile.open(tmp_out, "w:zst", options=zstd_opts)
            except (TypeError, ValueError):
                tf = tarfile.open(tmp_out, "w:zst", level=lvl)
            with tf:
                for rel in rel_paths:
                    tf.add(src_dir / rel, arcname=rel, filter=tar_filter)
        else:
            if out.suffix == ".zst":
                out = out.with_suffix(".gz")
                tmp_out = out.with_name(f".{out.name}.tmp")
            with tarfile.open(tmp_out, "w:gz") as tf:
                for rel in rel_paths:
                    tf.add(src_dir / rel, arcname=rel, filter=tar_filter)

        os.replace(tmp_out, out)
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise

    if rclone_dest:
        subprocess.run(["rclone", "copyto", str(out), rclone_dest, "--progress"], check=True)
    return out


def pack_colab_bundle(
    cfg: PipelineConfig,
    output_path: str | Path,
    rclone_dest: str | None = None,
    zstd_level: int = 1,
) -> Path:
    """Pack `downscale/` (excluding `proxies/`), `static_1km.npy`, `spatial_folds.npy`, and `metadata.json` into `.tar`, `.tar.zst`, or `.tar.gz`."""
    cdir = Path(cfg.compiled_dir)
    include_rel = ["downscale", "static_1km.npy", "spatial_folds.npy", "metadata.json", "meta.json"]
    present = [rel for rel in include_rel if (cdir / rel).exists()]
    if not present:
        raise FileNotFoundError(f"No compiled bundle files found under {cdir}")
    return _write_tar_archive(
        cdir,
        present,
        output_path=output_path,
        tar_filter=_exclude_proxies,
        rclone_dest=rclone_dest,
        zstd_level=zstd_level,
    )


def pack_colab_step4a_bundle(
    cfg: PipelineConfig,
    output_path: str | Path | None = None,
    rclone_dest: str | None = None,
    zstd_level: int = 3,
) -> Path:
    """Pack minimal Step 4A Compiled/ inputs into `.tar.zst` (or `.tar`/`.tar.gz`) for Colab L4 training."""
    cdir = Path(cfg.compiled_dir)
    missing = [rel for rel in STEP4A_BUNDLE_FILES if not (cdir / rel).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required Step 4A compiled files under {cdir}: {missing}"
        )
    out = Path(output_path) if output_path is not None else (cfg.region_dir / "colab_step4a_bundle.tar.zst")
    return _write_tar_archive(
        cdir,
        STEP4A_BUNDLE_FILES,
        output_path=out,
        tar_filter=None,
        rclone_dest=rclone_dest,
        zstd_level=zstd_level,
    )


def sync_colab_data_to_drive(
    cfg: PipelineConfig,
    rclone_dest: str,
    dry_run: bool = False,
) -> list[list[str]]:
    """Sync uncompressed compiled dataset (excluding `downscale/proxies/`) directly to Google Drive via rclone."""
    cdir = Path(cfg.compiled_dir)
    downscale_dir = cdir / "downscale"
    if not downscale_dir.exists():
        raise FileNotFoundError(f"Compiled downscale directory not found: {downscale_dir}")

    dest = rclone_dest.rstrip("/")
    cmds: list[list[str]] = []
    for rel in ("metadata.json", "static_1km.npy", "spatial_folds.npy", "meta.json"):
        src_path = cdir / rel
        if src_path.exists():
            cmds.append(["rclone", "copy", str(src_path), dest, "--progress"])
    cmds.append(
        [
            "rclone",
            "sync",
            str(downscale_dir),
            f"{dest}/downscale",
            "--exclude",
            "proxies/**",
            "--transfers",
            "8",
            "--fast-list",
            "--progress",
        ]
    )
    if not dry_run:
        for cmd in cmds:
            subprocess.run(cmd, check=True)
    return cmds
