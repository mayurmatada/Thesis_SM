"""Unsupervised per-pixel temporal climatology (mean/std) for zero-fingerprint Pixel-Z inputs."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from thesis_sm.modeling.runtime import FileProgressLogger

PIXEL_Z_DYN_CHANNELS: tuple[str, ...] = (
    "sm_surface",
    "VPD",
    "APEI",
    "API_7d",
    "API_30d",
    "NDVI_smooth",
    "EVI_smooth",
)
PIXEL_Z_LST_CHANNELS: tuple[str, ...] = (
    "LST_Day",
    "LST_Night",
    "DTR",
)
PIXEL_Z_CHANNELS: tuple[str, ...] = PIXEL_Z_DYN_CHANNELS + PIXEL_Z_LST_CHANNELS
PIXEL_Z_LOG1P_CHANNELS: tuple[str, ...] = ("API_7d", "API_30d")


def default_pixel_clim_path(downscale_dir: str | Path) -> Path:
    """Return canonical cache path `<downscale_dir>/pixel_clim_stats.npz`."""
    return Path(downscale_dir) / "pixel_clim_stats.npz"


def build_pixel_climatology(
    compiled_dir: str | Path,
    downscale_dir: str | Path,
    out_path: str | Path | None = None,
    chunk_t: int = 128,
    overwrite: bool = False,
    log_path: str | Path = Path("/tmp/thesis_sm_progress.log"),
    log1p_channels: tuple[str, ...] = PIXEL_Z_LOG1P_CHANNELS,
) -> Path:
    """Compute unsupervised per-pixel temporal mean and std for the 10 Pixel-Z channels.

    Uses zero ground observations (strictly leak-free across all spatial CV folds).
    """
    cdir = Path(compiled_dir)
    ddir = Path(downscale_dir)
    target_path = Path(out_path) if out_path is not None else default_pixel_clim_path(ddir)

    if not overwrite and target_path.exists() and target_path.stat().st_size > 0:
        print(f"[SKIP] Existing pixel climatology cache -> {target_path}", flush=True)
        return target_path

    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)

    n_days = int(base_meta["n_days"])
    h, w = map(int, base_meta["grid_shape"])
    dyn_base = list(base_meta["dynamic_base_names"])
    lst_base = list(base_meta["lst_recon_4a_names"])

    dyn_idx = [dyn_base.index(c) for c in PIXEL_Z_DYN_CHANNELS]
    lst_idx = [lst_base.index(c) for c in PIXEL_Z_LST_CHANNELS]
    valid_mask = np.load(ddir / "valid_land_mask.npy").astype(bool)

    log1p_set = set(log1p_channels)
    dyn_log1p_flags = [c in log1p_set for c in PIXEL_Z_DYN_CHANNELS]

    n_dyn = len(PIXEL_Z_DYN_CHANNELS)
    n_lst = len(PIXEL_Z_LST_CHANNELS)
    n_ch = n_dyn + n_lst

    sum_arr = np.zeros((n_ch, h, w), dtype=np.float64)
    sumsq_arr = np.zeros((n_ch, h, w), dtype=np.float64)
    cnt_arr = np.zeros((n_ch, h, w), dtype=np.float64)

    dyn_mm = np.memmap(
        cdir / "dynamic_base.dat",
        dtype=np.float32,
        mode="r",
        shape=(n_days, len(dyn_base), h, w),
    )
    lst_mm = np.memmap(
        cdir / "lst_recon_4a.dat",
        dtype=np.float32,
        mode="r",
        shape=(n_days, len(lst_base), h, w),
    )

    step = max(1, int(chunk_t))
    n_chunks = int(math.ceil(n_days / step))
    print(f"Building unsupervised pixel climatology ({n_ch} channels, {n_days} days) -> {target_path}", flush=True)

    try:
        with FileProgressLogger("build-pixel-clim", total=n_chunks, log_path=log_path) as prog:
            for c_i, t0 in enumerate(range(0, n_days, step), start=1):
                t1 = min(n_days, t0 + step)

                dyn_chunk = np.asarray(dyn_mm[t0:t1, dyn_idx, :, :], dtype=np.float32)
                for k_i, is_log in enumerate(dyn_log1p_flags):
                    if is_log:
                        sl = dyn_chunk[:, k_i]
                        fin = np.isfinite(sl)
                        dyn_chunk[:, k_i] = np.where(fin, np.log1p(np.clip(sl, 0.0, None)), np.nan)

                lst_chunk = np.asarray(lst_mm[t0:t1, lst_idx, :, :], dtype=np.float32)
                both = np.concatenate([dyn_chunk, lst_chunk], axis=1)  # (dt, n_ch, H, W)
                fin_both = np.isfinite(both) & valid_mask[None, None, :, :]
                clean = np.where(fin_both, both.astype(np.float64), 0.0)

                sum_arr += clean.sum(axis=0)
                sumsq_arr += (clean * clean).sum(axis=0)
                cnt_arr += fin_both.sum(axis=0, dtype=np.float64)
                prog.step(c_i, note=f"days {t0}..{t1 - 1}")
    finally:
        del dyn_mm, lst_mm

    valid_bc = np.broadcast_to(valid_mask[None, :, :], (n_ch, h, w))
    safe_cnt = np.maximum(cnt_arr, 1.0)
    mean_f64 = np.where(valid_bc & (cnt_arr > 0), sum_arr / safe_cnt, 0.0)
    var_f64 = np.where(valid_bc & (cnt_arr > 0), np.maximum(0.0, sumsq_arr / safe_cnt - mean_f64 * mean_f64), 1.0)
    std_f64 = np.where(valid_bc & (cnt_arr > 0), np.maximum(np.sqrt(var_f64), 1e-5), 1.0)

    mean_f32 = mean_f64.astype(np.float32)
    std_f32 = std_f64.astype(np.float32)

    land_mean = mean_f32[:, valid_mask]
    land_std = std_f32[:, valid_mask]
    if not np.isfinite(land_mean).all() or not np.isfinite(land_std).all():
        raise RuntimeError("Non-finite values detected in pixel climatology stats over valid_land_mask.")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(target_path.name + ".tmp.npz")
    tmp_path.unlink(missing_ok=True)
    np.savez(
        tmp_path,
        channel_names=np.asarray(PIXEL_Z_CHANNELS),
        log1p_channels=np.asarray(sorted(log1p_set)),
        mean=mean_f32,
        std=std_f32,
        n_days=np.int32(n_days),
    )
    os.replace(tmp_path, target_path)
    print(f"Saved pixel climatology cache -> {target_path} ({target_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return target_path


def load_pixel_climatology(path: str | Path) -> dict[str, Any]:
    """Load and validate `<downscale_dir>/pixel_clim_stats.npz`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing pixel climatology cache: {p}. Run `thesis-sm build-pixel-clim` first.")
    with np.load(p, allow_pickle=False) as z:
        channel_names = tuple(str(x) for x in z["channel_names"].tolist())
        log1p_channels = tuple(str(x) for x in z["log1p_channels"].tolist()) if "log1p_channels" in z else ()
        mean = z["mean"].astype(np.float32)
        std = z["std"].astype(np.float32)
        n_days = int(z["n_days"]) if "n_days" in z else -1
    if mean.shape != std.shape or mean.ndim != 3 or mean.shape[0] != len(channel_names):
        raise ValueError(f"Invalid pixel climatology shapes: mean={mean.shape}, std={std.shape}, channels={channel_names}")
    return {
        "channel_names": channel_names,
        "log1p_channels": log1p_channels,
        "mean": mean,
        "std": std,
        "n_days": n_days,
    }
