"""Phase 2 baseline evaluation and streaming domain-wide 9 km / porosity accumulators."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from thesis_sm.eval.diagnostics import _atomic_write_json, evaluate_predictions_table
from thesis_sm.modeling.config import ExperimentConfig
from thesis_sm.modeling.runtime import FileProgressLogger
from thesis_sm.modeling.spatial_ops import aggregate_9km_numpy


class Streaming9kmAccumulator:
    """Streaming float64 accumulator matching `compute_9km_consistency` across day chunks."""

    def __init__(self, block_size: int = 9, min_valid_frac: float = 0.5) -> None:
        self.block_size = int(block_size)
        self.min_valid_frac = float(min_valid_frac)
        self.n_blocks = 0
        self.sum_s = 0.0
        self.sum_s2 = 0.0
        self.sum_p = 0.0
        self.sum_p2 = 0.0
        self.sum_ps = 0.0
        self.sum_err = 0.0
        self.sum_err2 = 0.0

    def update(
        self,
        pred_chunk: np.ndarray,
        smap_chunk: np.ndarray,
        valid_mask: np.ndarray,
        block_filter: np.ndarray | None = None,
    ) -> None:
        """Accumulate 9 km block statistics from `(T, H, W)` or `(H, W)` prediction and SMAP arrays."""
        pred_blk, valid_p = aggregate_9km_numpy(
            pred_chunk,
            valid_mask,
            block_size=self.block_size,
            min_valid_frac=self.min_valid_frac,
        )
        smap_blk, valid_s = aggregate_9km_numpy(
            smap_chunk,
            valid_mask,
            block_size=self.block_size,
            min_valid_frac=self.min_valid_frac,
        )
        both = valid_p & valid_s & np.isfinite(pred_blk) & np.isfinite(smap_blk)
        if block_filter is not None:
            bf = np.asarray(block_filter, dtype=bool)
            both = both & np.broadcast_to(bf, both.shape)

        if not np.any(both):
            return

        p = pred_blk[both].astype(np.float64)
        s = smap_blk[both].astype(np.float64)
        err = p - s

        self.n_blocks += int(p.size)
        self.sum_s += float(np.sum(s))
        self.sum_s2 += float(np.sum(s * s))
        self.sum_p += float(np.sum(p))
        self.sum_p2 += float(np.sum(p * p))
        self.sum_ps += float(np.sum(p * s))
        self.sum_err += float(np.sum(err))
        self.sum_err2 += float(np.sum(err * err))

    def finalize(self) -> dict[str, float | int]:
        """Compute exact `n_blocks`, `r2_9km`, `rmse_9km`, `bias_9km`, and `pearson_r_9km`."""
        n = self.n_blocks
        if n == 0:
            return {
                "n_blocks": 0,
                "r2_9km": float("nan"),
                "rmse_9km": float("nan"),
                "bias_9km": float("nan"),
                "pearson_r_9km": float("nan"),
            }

        rmse = float(math.sqrt(max(0.0, self.sum_err2 / n)))
        bias = float(self.sum_err / n)
        sst = max(0.0, self.sum_s2 - (self.sum_s * self.sum_s) / n)
        sse = max(0.0, self.sum_err2)
        r2 = float(1.0 - sse / sst) if sst > 1e-12 else (1.0 if sse <= 1e-12 else float("nan"))

        var_p_sum = max(0.0, self.sum_p2 - (self.sum_p * self.sum_p) / n)
        den = math.sqrt(var_p_sum * sst)
        if n >= 2 and den > 1e-12:
            cov_sum = self.sum_ps - (self.sum_p * self.sum_s) / n
            r = float(np.clip(cov_sum / den, -1.0, 1.0))
        else:
            r = float("nan")

        return {
            "n_blocks": n,
            "r2_9km": r2,
            "rmse_9km": rmse,
            "bias_9km": bias,
            "pearson_r_9km": r,
        }


class StreamingPorosityAccumulator:
    """Streaming accumulator matching `compute_porosity_violations` across day chunks."""

    def __init__(self) -> None:
        self.n_valid = 0
        self.n_below = 0
        self.n_above = 0
        self.n_viol = 0
        self.max_undershoot = 0.0
        self.max_overshoot = 0.0

    def update(
        self,
        pred_chunk: np.ndarray,
        theta_sat: np.ndarray,
        valid_mask: np.ndarray,
    ) -> None:
        """Accumulate porosity bound violations over `(T, H, W)` or `(H, W)` predictions."""
        mask = np.broadcast_to(np.asarray(valid_mask, dtype=bool), pred_chunk.shape)
        sat = np.broadcast_to(np.asarray(theta_sat, dtype=np.float32), pred_chunk.shape)
        ok = mask & np.isfinite(pred_chunk) & np.isfinite(sat)
        n = int(ok.sum())
        if n == 0:
            return

        p = pred_chunk[ok].astype(np.float64)
        s = sat[ok].astype(np.float64)
        below = p < 0.0
        above = p > s

        self.n_valid += n
        self.n_below += int(np.sum(below))
        self.n_above += int(np.sum(above))
        self.n_viol += int(np.sum(below | above))
        self.max_undershoot = max(self.max_undershoot, float(np.max(np.maximum(0.0, -p))))
        self.max_overshoot = max(self.max_overshoot, float(np.max(np.maximum(0.0, p - s))))

    def finalize(self) -> dict[str, float | int]:
        """Return exact violation counts, fractions, and maximum over/undershoot."""
        if self.n_valid == 0:
            return {
                "n_valid": 0,
                "frac_below_zero": float("nan"),
                "frac_above_sat": float("nan"),
                "frac_total_violation": float("nan"),
                "max_undershoot": float("nan"),
                "max_overshoot": float("nan"),
            }
        return {
            "n_valid": self.n_valid,
            "frac_below_zero": float(self.n_below / self.n_valid),
            "frac_above_sat": float(self.n_above / self.n_valid),
            "frac_total_violation": float(self.n_viol / self.n_valid),
            "max_undershoot": float(self.max_undershoot),
            "max_overshoot": float(self.max_overshoot),
        }


def atomic_write_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Atomically write a pandas DataFrame to Parquet via `<name>.tmp` + `os.replace`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    df.to_parquet(tmp_path, index=False, compression="zstd")
    os.replace(tmp_path, out_path)
    return out_path


_ENRICHED_OBS_CACHE: dict[tuple[Any, ...], pd.DataFrame] = {}


def load_enriched_ground_obs(compiled_dir: str | Path, downscale_dir: str | Path) -> pd.DataFrame:
    """Load `ground_station_obs.parquet` and attach `obs`, `smap`, `clay_0_5`, and `lst_imputed_mask` (mtime-cached)."""
    cdir = Path(compiled_dir)
    ddir = Path(downscale_dir)

    obs_path = ddir / "ground_station_obs.parquet"
    if not obs_path.exists():
        raise FileNotFoundError(f"Ground station observations parquet not found: {obs_path}")

    fp16_dat = ddir / "v2_raw_fp16.dat"
    mrms_dat_p = ddir / "extra_features" / "mrms_precip" / "mrms_precip_1km.dat"
    cache_key = (
        str(cdir.resolve()),
        str(ddir.resolve()),
        int(obs_path.stat().st_mtime_ns),
        int(obs_path.stat().st_size),
        int(fp16_dat.stat().st_mtime_ns) if fp16_dat.exists() else 0,
        int(mrms_dat_p.stat().st_mtime_ns) if mrms_dat_p.exists() else 0,
    )
    cached_df = _ENRICHED_OBS_CACHE.get(cache_key)
    if cached_df is not None:
        return cached_df.copy()

    df = pd.read_parquet(obs_path)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    if "soil_moisture" in df.columns and "obs" not in df.columns:
        df = df.rename(columns={"soil_moisture": "obs"})
    df["obs"] = df["obs"].astype(np.float32)

    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)

    n_days = int(base_meta["n_days"])
    h, w = map(int, base_meta["grid_shape"])
    dyn_names = list(base_meta["dynamic_base_names"])
    sm_idx = dyn_names.index("sm_surface")

    t_idx = df["time_idx"].to_numpy(dtype=np.int64)
    rows = df["row"].to_numpy(dtype=np.int64)
    cols = df["col"].to_numpy(dtype=np.int64)

    fp16_dat = ddir / "v2_raw_fp16.dat"
    fp16_meta_p = ddir / "v2_raw_fp16_meta.json"
    if fp16_dat.exists() and fp16_meta_p.exists() and fp16_dat.stat().st_size > 0:
        with fp16_meta_p.open("r", encoding="utf-8") as f:
            fp16_meta = json.load(f)
        sp_names = list(fp16_meta["spatial_channels"])
        sp_offsets = [float(x) for x in fp16_meta.get("offsets", [0.0] * len(sp_names))]
        fp16_mm = np.memmap(
            fp16_dat,
            dtype=np.float16,
            mode="r",
            shape=(n_days, len(sp_names), h, w),
        )
        try:
            sm_i = sp_names.index("sm_surface")
            smap_vals = np.asarray(fp16_mm[t_idx, sm_i, rows, cols], dtype=np.float32) + sp_offsets[sm_i]
            if "prcp" in sp_names and "daymet_prcp" not in df.columns:
                p_i = sp_names.index("prcp")
                df["daymet_prcp"] = np.asarray(fp16_mm[t_idx, p_i, rows, cols], dtype=np.float32) + sp_offsets[p_i]
            if "days_since_rain" in sp_names and "days_since_rain" not in df.columns:
                dsr_i = sp_names.index("days_since_rain")
                df["days_since_rain"] = np.asarray(fp16_mm[t_idx, dsr_i, rows, cols], dtype=np.float32) + sp_offsets[dsr_i]
            if "lst_imputed_mask" in sp_names and "lst_imputed_mask" not in df.columns:
                imp_i = sp_names.index("lst_imputed_mask")
                df["lst_imputed_mask"] = np.asarray(fp16_mm[t_idx, imp_i, rows, cols], dtype=np.float32) + sp_offsets[imp_i]
        finally:
            del fp16_mm
    else:
        dyn_mm = np.memmap(
            cdir / "dynamic_base.dat",
            dtype=np.float32,
            mode="r",
            shape=(n_days, len(dyn_names), h, w),
        )
        try:
            smap_vals = np.asarray(dyn_mm[t_idx, sm_idx, rows, cols], dtype=np.float32)
            if "prcp" in dyn_names and "daymet_prcp" not in df.columns:
                df["daymet_prcp"] = np.asarray(dyn_mm[t_idx, dyn_names.index("prcp"), rows, cols], dtype=np.float32)
            if "days_since_rain" in dyn_names and "days_since_rain" not in df.columns:
                df["days_since_rain"] = np.asarray(
                    dyn_mm[t_idx, dyn_names.index("days_since_rain"), rows, cols], dtype=np.float32
                )
        finally:
            del dyn_mm

    if not np.isfinite(smap_vals).all():
        n_bad = int((~np.isfinite(smap_vals)).sum())
        raise ValueError(f"Found {n_bad} non-finite SMAP L4 values at ground station locations.")
    df["smap"] = smap_vals

    static_names = list(base_meta.get("static_names", []))
    static_path = cdir / "static_1km.npy"
    if "clay_0_5" in static_names and static_path.exists() and "clay_0_5" not in df.columns:
        static_arr = np.load(static_path)
        clay_map = static_arr[static_names.index("clay_0_5")]
        df["clay_0_5"] = clay_map[rows, cols].astype(np.float32)

    lst_names = list(base_meta.get("lst_recon_4a_names", []))
    lst_path = cdir / "lst_recon_4a.dat"
    if "lst_imputed_mask" in lst_names and lst_path.exists() and "lst_imputed_mask" not in df.columns:
        lst_mm = np.memmap(
            lst_path,
            dtype=np.float32,
            mode="r",
            shape=(n_days, len(lst_names), h, w),
        )
        try:
            imp_idx = lst_names.index("lst_imputed_mask")
            df["lst_imputed_mask"] = np.asarray(lst_mm[t_idx, imp_idx, rows, cols], dtype=np.float32)
        finally:
            del lst_mm

    mrms_dir = ddir / "extra_features" / "mrms_precip"
    mrms_meta_p = mrms_dir / "mrms_meta.json"
    mrms_dat_p = mrms_dir / "mrms_precip_1km.dat"
    if mrms_meta_p.exists() and mrms_dat_p.exists():
        with mrms_meta_p.open("r", encoding="utf-8") as f:
            mrms_meta = json.load(f)
        m_names = list(mrms_meta.get("channel_names", []))
        m_days = int(mrms_meta.get("n_days", n_days))
        m_h, m_w = map(int, mrms_meta.get("grid_shape", [h, w]))
        if m_days == n_days and (m_h, m_w) == (h, w) and m_names:
            mrms_mm = np.memmap(
                mrms_dat_p,
                dtype=np.float16,
                mode="r",
                shape=(m_days, len(m_names), m_h, m_w),
            )
            try:
                for col_name in ("mrms_prcp_6h", "mrms_prcp_24h", "mrms_prcp_72h", "mrms_valid_24h"):
                    if col_name in m_names and col_name not in df.columns:
                        c_i = m_names.index(col_name)
                        df[col_name] = np.asarray(mrms_mm[t_idx, c_i, rows, cols], dtype=np.float32)
            finally:
                del mrms_mm

    _ENRICHED_OBS_CACHE[cache_key] = df
    return df.copy()


def evaluate_raw_smap_baseline(
    exp_cfg: ExperimentConfig,
    overwrite: bool = False,
    chunk_t: int = 64,
) -> dict[str, Any]:
    """Evaluate bilinearly resampled 9 km SMAP L4 baseline across all 5 outer spatial folds."""
    baselines_dir = exp_cfg.data.baselines_dir
    metrics_path = baselines_dir / "smap_raw_5fold_metrics.json"
    preds_path = baselines_dir / "smap_raw_station_preds.parquet"

    if not overwrite and metrics_path.exists() and preds_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            report = json.load(f)
        ov = report.get("overall", {})
        print(
            f"[SKIP] Existing raw SMAP baseline -> {metrics_path} | "
            f"n={ov.get('n', 0):,} | ubRMSE={ov.get('ubrmse', float('nan')):.4f} | "
            f"Bias={ov.get('bias', float('nan')):+.4f} | R={ov.get('r', float('nan')):.4f}"
        )
        return report

    cdir = exp_cfg.data.compiled_dir
    ddir = exp_cfg.data.downscale_dir

    df = load_enriched_ground_obs(cdir, ddir)
    df["pred"] = df["smap"].astype(np.float32)

    report = evaluate_predictions_table(df, pred_col="pred", obs_col="obs", coarse_col="smap")

    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    n_days = int(base_meta["n_days"])
    h, w = map(int, base_meta["grid_shape"])
    dyn_names = list(base_meta["dynamic_base_names"])
    static_names = list(base_meta["static_names"])
    sm_idx = dyn_names.index("sm_surface")
    theta_sat_idx = static_names.index("theta_sat")

    valid_mask = np.load(ddir / "valid_land_mask.npy").astype(bool)
    static_arr = np.load(cdir / "static_1km.npy").astype(np.float32)
    theta_sat = static_arr[theta_sat_idx]

    n_chunks = int(math.ceil(n_days / max(1, chunk_t)))
    acc_9km = Streaming9kmAccumulator(
        block_size=exp_cfg.data.block_size_9km,
        min_valid_frac=exp_cfg.data.min_valid_frac_9km,
    )
    acc_por = StreamingPorosityAccumulator()

    dyn_mm = np.memmap(
        cdir / "dynamic_base.dat",
        dtype=np.float32,
        mode="r",
        shape=(n_days, len(dyn_names), h, w),
    )
    try:
        with FileProgressLogger(
            "eval-smap-baseline",
            total=n_chunks,
            log_path=exp_cfg.runtime.progress_log_path,
        ) as prog:
            for c_idx, t0 in enumerate(range(0, n_days, max(1, chunk_t)), start=1):
                t1 = min(n_days, t0 + max(1, chunk_t))
                sm_chunk = np.asarray(dyn_mm[t0:t1, sm_idx, :, :], dtype=np.float32)
                acc_9km.update(sm_chunk, sm_chunk, valid_mask)
                acc_por.update(sm_chunk, theta_sat, valid_mask)
                prog.step(c_idx, note=f"days {t0}..{t1 - 1}")
    finally:
        del dyn_mm

    report["consistency_9km"] = acc_9km.finalize()
    report["porosity_violations"] = acc_por.finalize()
    report["provenance"] = {
        "baseline": "smap_l4_raw_9km",
        "config_name": exp_cfg.name,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    atomic_write_parquet(df, preds_path)
    _atomic_write_json(metrics_path, report)

    ov = report["overall"]
    por = report["porosity_violations"]
    print(
        f"Raw SMAP L4 baseline -> n={ov['n']:,} | "
        f"ubRMSE={ov['ubrmse']:.4f} | RMSE={ov['rmse']:.4f} | "
        f"Bias={ov['bias']:+.4f} | R={ov['r']:.4f} | "
        f"9km R2={report['consistency_9km']['r2_9km']:.4f} | "
        f"porosity_viol={por['frac_total_violation']:.5f}"
    )
    return report
