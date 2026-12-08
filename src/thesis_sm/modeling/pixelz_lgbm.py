"""Reproducible zero-fingerprint Pixel-Z LightGBM baselines (1-day and 14-day causal) on 5-fold spatial CV."""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from thesis_sm.eval.baselines import atomic_write_parquet, load_enriched_ground_obs
from thesis_sm.eval.diagnostics import _atomic_write_json, evaluate_predictions_table
from thesis_sm.modeling.config import ExperimentConfig
from thesis_sm.modeling.pixel_climatology import (
    PIXEL_Z_CHANNELS,
    default_pixel_clim_path,
    load_pixel_climatology,
)
from thesis_sm.modeling.runtime import FileProgressLogger

FORCING_CHANNELS: tuple[str, ...] = (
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
    "sin_doy",
    "cos_doy",
    "lst_imputed_mask",
)
FORCING_LOG1P_SET: frozenset[str] = frozenset(
    {"prcp", "prcp_lag1", "API_7d", "API_14d", "API_30d", "days_since_rain"}
)


def _causal_roll_mean(arr2d: np.ndarray, win: int) -> np.ndarray:
    cs = np.cumsum(
        np.vstack([np.zeros((1, arr2d.shape[1]), dtype=np.float64), arr2d.astype(np.float64)]),
        axis=0,
    )
    idx = np.arange(arr2d.shape[0])
    lo = np.maximum(0, idx - int(win) + 1)
    return ((cs[idx + 1] - cs[lo]) / (idx + 1 - lo)[:, None]).astype(np.float32)


def _extract_station_pixel_series(
    compiled_dir: Path,
    downscale_dir: Path,
    df_obs: pd.DataFrame,
    clim: dict[str, Any],
    log_path: Path,
    extra_feature_dir: Path | None = None,
    extra_feature_channels: tuple[str, ...] = (),
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], pd.DataFrame]:
    """Extract 1-day (25f) and 14-day causal (50f) zero-fingerprint feature matrices at station pixels."""
    with (compiled_dir / "metadata.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    n_days = int(base_meta["n_days"])
    h, w = map(int, base_meta["grid_shape"])
    dyn_base = list(base_meta["dynamic_base_names"])
    lst_base = list(base_meta["lst_recon_4a_names"])

    st_coords = df_obs[["row", "col"]].drop_duplicates().reset_index(drop=True)
    st_coords["pix_id"] = np.arange(len(st_coords), dtype=np.int32)
    df_indexed = df_obs.merge(st_coords, on=["row", "col"], how="left")
    rr = st_coords["row"].to_numpy(dtype=np.int32)
    cc = st_coords["col"].to_numpy(dtype=np.int32)
    n_pix = len(st_coords)

    needed_dyn = sorted(set(c for c in PIXEL_Z_CHANNELS if c in dyn_base) | set(c for c in FORCING_CHANNELS if c in dyn_base))
    needed_lst = sorted(set(c for c in PIXEL_Z_CHANNELS if c in lst_base) | set(c for c in FORCING_CHANNELS if c in lst_base))
    dyn_idx = [dyn_base.index(c) for c in needed_dyn]
    lst_idx = [lst_base.index(c) for c in needed_lst]
    dyn_pos = {c: i for i, c in enumerate(needed_dyn)}
    lst_pos = {c: i for i, c in enumerate(needed_lst)}

    D_pix = np.empty((n_days, n_pix, len(needed_dyn)), dtype=np.float32)
    L_pix = np.empty((n_days, n_pix, len(needed_lst)), dtype=np.float32)

    dyn_mm = np.memmap(compiled_dir / "dynamic_base.dat", dtype=np.float32, mode="r", shape=(n_days, len(dyn_base), h, w))
    lst_mm = np.memmap(compiled_dir / "lst_recon_4a.dat", dtype=np.float32, mode="r", shape=(n_days, len(lst_base), h, w))

    chunk_t = 256
    n_chunks = int(np.ceil(n_days / chunk_t))
    try:
        with FileProgressLogger("pixelz-lgbm-extract", total=n_chunks, log_path=log_path) as prog:
            for c_i, s in enumerate(range(0, n_days, chunk_t), start=1):
                e = min(n_days, s + chunk_t)
                D_pix[s:e] = np.asarray(dyn_mm[s:e])[:, dyn_idx][:, :, rr, cc].transpose(0, 2, 1)
                L_pix[s:e] = np.asarray(lst_mm[s:e])[:, lst_idx][:, :, rr, cc].transpose(0, 2, 1)
                prog.step(c_i, note=f"days {s}..{e - 1}")
    finally:
        del dyn_mm, lst_mm

    D_pix = np.nan_to_num(D_pix, nan=0.0)
    L_pix = np.nan_to_num(L_pix, nan=0.0)

    clim_names = list(clim["channel_names"])
    clim_log1p = set(clim.get("log1p_channels", ()))
    clim_mean = clim["mean"][:, rr, cc]  # (10, n_pix)
    clim_std = np.maximum(clim["std"][:, rr, cc], 1e-5)

    t_arr = df_indexed["time_idx"].to_numpy(dtype=np.int32)
    p_arr = df_indexed["pix_id"].to_numpy(dtype=np.int32)

    z_series: dict[str, np.ndarray] = {}
    feats_1d: list[np.ndarray] = []
    names_1d: list[str] = []

    for c_i, cname in enumerate(PIXEL_Z_CHANNELS):
        if cname in dyn_pos:
            raw = D_pix[:, :, dyn_pos[cname]]
        else:
            raw = L_pix[:, :, lst_pos[cname]]
        if cname in clim_log1p:
            raw = np.log1p(np.clip(raw, 0.0, None))
        z = ((raw - clim_mean[c_i][None, :]) / clim_std[c_i][None, :]).astype(np.float32)
        z_series[cname] = z
        feats_1d.append(z[t_arr, p_arr])
        names_1d.append(f"{cname}_z")

    prcp_series = np.log1p(np.clip(D_pix[:, :, dyn_pos["prcp"]], 0.0, None)).astype(np.float32)
    for cname in FORCING_CHANNELS:
        raw = D_pix[:, :, dyn_pos[cname]] if cname in dyn_pos else L_pix[:, :, lst_pos[cname]]
        if cname in FORCING_LOG1P_SET:
            val = np.log1p(np.clip(raw, 0.0, None))
        else:
            val = raw
        feats_1d.append(val[t_arr, p_arr].astype(np.float32))
        names_1d.append(cname)

    if extra_feature_channels:
        if extra_feature_dir is None:
            raise ValueError("extra_feature_dir must be set when extra_feature_channels is non-empty")
        meta_cand = extra_feature_dir / "mrms_meta.json"
        if not meta_cand.exists():
            meta_cand = extra_feature_dir / "meta.json"
        with meta_cand.open("r", encoding="utf-8") as f:
            extra_meta = json.load(f)
        extra_all = list(extra_meta["channel_names"])
        extra_log1p = set(extra_meta.get("log1p_channels", []))
        dat_name = str(extra_meta.get("dat_file", "mrms_precip_1km.dat"))
        extra_mm = np.memmap(
            extra_feature_dir / dat_name,
            dtype=np.float16,
            mode="r",
            shape=(n_days, len(extra_all), h, w),
        )
        try:
            for cname in extra_feature_channels:
                e_idx = extra_all.index(cname)
                raw_st = np.asarray(extra_mm[t_arr, e_idx, rr[p_arr], cc[p_arr]], dtype=np.float32)
                if cname in extra_log1p:
                    raw_st = np.where(np.isfinite(raw_st), np.log1p(np.clip(raw_st, 0.0, None)), 0.0)
                else:
                    raw_st = np.nan_to_num(raw_st, nan=0.0)
                feats_1d.append(raw_st.astype(np.float32))
                names_1d.append(cname)
        finally:
            del extra_mm

    # Causal 14-day features
    feats_14d: list[np.ndarray] = list(feats_1d)
    names_14d: list[str] = list(names_1d)

    sm_z = z_series["sm_surface"]
    for lag in (1, 2, 3, 7, 14):
        sh = np.vstack([np.repeat(sm_z[:1], lag, axis=0), sm_z[:-lag]])
        feats_14d.append(sh[t_arr, p_arr])
        names_14d.append(f"sm_surface_z_lag{lag}")
        feats_14d.append((sm_z - sh)[t_arr, p_arr])
        names_14d.append(f"dsm_z_{lag}d")

    for w_len in (7, 30, 90):
        rm = _causal_roll_mean(sm_z, w_len)
        feats_14d.append(rm[t_arr, p_arr])
        names_14d.append(f"sm_surface_z_rm{w_len}")
        feats_14d.append((sm_z - rm)[t_arr, p_arr])
        names_14d.append(f"sm_surface_z_anom{w_len}")

    for cname in ("LST_Day", "DTR", "VPD"):
        arr_z = z_series[cname]
        for w_len in (7, 30):
            rm = _causal_roll_mean(arr_z, w_len)
            feats_14d.append(rm[t_arr, p_arr])
            names_14d.append(f"{cname}_z_rm{w_len}")

    for w_len in (3, 7, 14):
        rm_p = _causal_roll_mean(prcp_series, w_len)
        feats_14d.append(rm_p[t_arr, p_arr])
        names_14d.append(f"prcp_log1p_rm{w_len}")

    X_1d = np.column_stack(feats_1d).astype(np.float32)
    X_14d = np.column_stack(feats_14d).astype(np.float32)
    return X_1d, X_14d, names_1d, names_14d, df_indexed


def _fit_5fold_lgbm(
    X: np.ndarray,
    feat_names: list[str],
    df_obs: pd.DataFrame,
    n_folds: int,
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, dict[str, float]]:
    y = df_obs["obs"].to_numpy(dtype=np.float64)
    folds = df_obs["fold"].to_numpy(dtype=np.int32)
    oof = np.full(len(df_obs), np.nan, dtype=np.float32)
    gain_acc = np.zeros(X.shape[1], dtype=np.float64)

    for k in range(n_folds):
        tr = folds != k
        va = folds == k
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=450,
            learning_rate=0.03,
            max_depth=5,
            num_leaves=20,
            min_child_samples=300,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=20.0,
            random_state=int(seed) + k,
            n_jobs=int(n_jobs),
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(X[tr], y[tr])
        oof[va] = model.predict(X[va]).astype(np.float32)
        gain_acc += model.booster_.feature_importance(importance_type="gain") / float(n_folds)

    importances = {n: float(v) for n, v in sorted(zip(feat_names, gain_acc), key=lambda kv: kv[1], reverse=True)}
    return oof, importances


def run_pixelz_lgbm_baseline(
    exp_cfg: ExperimentConfig,
    overwrite: bool = False,
    n_jobs: int = 4,
    extra_feature_dir: str | Path | None = None,
    extra_feature_channels: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Train and evaluate 1-day and 14-day causal Pixel-Z LightGBM baselines across 5-fold spatial CV."""
    eff_extra_dir = Path(extra_feature_dir) if extra_feature_dir is not None else exp_cfg.v2.extra_feature_dir
    eff_extra_ch = tuple(extra_feature_channels) if extra_feature_channels else exp_cfg.v2.extra_feature_channels
    bdir = exp_cfg.data.outputs_dir / "pixelz_lgbm" if eff_extra_ch else exp_cfg.data.baselines_dir
    bdir.mkdir(parents=True, exist_ok=True)
    m1_path = bdir / "pixelz_lgbm_1d_5fold_metrics.json"
    p1_path = bdir / "pixelz_lgbm_1d_station_preds.parquet"
    m14_path = bdir / "pixelz_lgbm_14d_5fold_metrics.json"
    p14_path = bdir / "pixelz_lgbm_14d_station_preds.parquet"

    if not overwrite and m1_path.exists() and m14_path.exists() and p1_path.exists() and p14_path.exists():
        with m1_path.open("r", encoding="utf-8") as f:
            r1 = json.load(f)
        with m14_path.open("r", encoding="utf-8") as f:
            r14 = json.load(f)
        print(f"[SKIP] Existing Pixel-Z LGBM baselines -> {m1_path}, {m14_path}", flush=True)
        return {"1d": r1, "14d": r14}

    t0 = time.monotonic()
    cdir = exp_cfg.data.compiled_dir
    ddir = exp_cfg.data.downscale_dir
    clim = load_pixel_climatology(default_pixel_clim_path(ddir))
    df_obs = load_enriched_ground_obs(cdir, ddir)

    X_1d, X_14d, names_1d, names_14d, df_idx = _extract_station_pixel_series(
        cdir,
        ddir,
        df_obs,
        clim,
        log_path=exp_cfg.runtime.progress_log_path,
        extra_feature_dir=eff_extra_dir,
        extra_feature_channels=eff_extra_ch,
    )

    results: dict[str, Any] = {}
    for tag, X_mat, fnames, m_path, p_path in (
        ("1d", X_1d, names_1d, m1_path, p1_path),
        ("14d", X_14d, names_14d, m14_path, p14_path),
    ):
        oof, imps = _fit_5fold_lgbm(
            X_mat,
            fnames,
            df_idx,
            n_folds=exp_cfg.data.n_folds,
            seed=exp_cfg.runtime.seed,
            n_jobs=n_jobs,
        )
        df_out = df_obs.copy()
        df_out["pred"] = oof
        rep = evaluate_predictions_table(df_out, pred_col="pred", obs_col="obs", coarse_col="smap")
        rep["top_feature_gain"] = dict(list(imps.items())[:20])
        rep["provenance"] = {
            "baseline": f"pixelz_lgbm_{tag}",
            "n_features": len(fnames),
            "feature_names": fnames,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "wall_time_s": round(time.monotonic() - t0, 2),
        }
        atomic_write_parquet(df_out, p_path)
        _atomic_write_json(m_path, rep)
        ov = rep["overall"]
        st_ns = rep.get("station_summary", {}).get("non_soilscape", {})
        print(
            f"Pixel-Z LGBM ({tag:3s}, {len(fnames)}f) -> Pool R2={ov['r2']:+.4f} R={ov['r']:.4f} ubRMSE={ov['ubrmse']:.4f} | "
            f"StMed_r={st_ns.get('median_r', float('nan')):.4f} (r2={st_ns.get('median_r_sq', float('nan')):.4f}) "
            f"StAnomR2={st_ns.get('median_r2_anom', float('nan')):.4f} StUb={st_ns.get('mean_ubrmse', float('nan')):.4f}",
            flush=True,
        )
        results[tag] = rep

    return results
