"""EXP-05A: Decomposed Anomaly LightGBM Hybrid (causal 3d..90d EWM memory + full-map pixel climatology)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from thesis_sm.eval.blend_screen import GRID, pixel_bootstrap_delta, ubrmse, within_ubrmse
from thesis_sm.modeling.train_v2 import compute_error_decomposition


EWM_SPANS: tuple[int, ...] = (3, 7, 14, 30, 60, 90)
DEFAULT_EWM_COLS: tuple[str, ...] = (
    "smap",
    "prcp",
    "VPD",
    "LST_Day",
    "DTR",
    "NDVI_smooth",
    "mrms_prcp_24h",
    "s1_vv_anom",
    "s1_vh_anom",
    "optram_str",
    "ndmi",
    "sm_rootzone",
    "era5_swvl1",
    "smap_et_flux",
)
MASK_OR_NON_ANOM_COLS: frozenset[str] = frozenset(
    {
        "sin_doy",
        "cos_doy",
        "lst_imputed_mask",
        "mrms_valid_6h",
        "mrms_valid_24h",
        "mrms_valid_72h",
        "s1_days_since",
        "s1_valid_today",
        "swir_valid",
        "days_since_rain",
    }
)


def _extract_memmap_points(
    dat_path: Path,
    n_days: int,
    n_ch: int,
    h: int,
    w: int,
    dtype: Any,
    t_idx: np.ndarray,
    r_idx: np.ndarray,
    c_idx: np.ndarray,
    offsets: Sequence[float] | None = None,
) -> np.ndarray:
    """Sequentially scan a (T, C, H, W) memmap day-by-day to extract point samples without random I/O."""
    mm = np.memmap(dat_path, dtype=dtype, mode="r", shape=(n_days, n_ch, h, w))
    out = np.full((len(t_idx), n_ch), np.nan, dtype=np.float32)
    order = np.argsort(t_idx, kind="mergesort")
    t_sorted = t_idx[order]
    r_sorted = r_idx[order]
    c_sorted = c_idx[order]
    uniq_t, starts, counts = np.unique(t_sorted, return_index=True, return_counts=True)
    off = np.asarray(offsets, dtype=np.float32) if offsets is not None else None
    for t_val, st, cnt in zip(uniq_t, starts, counts):
        t_i = int(t_val)
        if t_i < 0 or t_i >= n_days:
            continue
        sl = slice(int(st), int(st + cnt))
        slab = mm[t_i]  # (C, H, W)
        vals = slab[:, r_sorted[sl], c_sorted[sl]].T.astype(np.float32, copy=False)
        if off is not None:
            vals = vals + off[None, :]
        out[order[sl]] = vals
    return out


def filter_dead_stations(
    df: pd.DataFrame,
    dead_stations: dict[str, Sequence[str]] | None,
) -> pd.DataFrame:
    """Remove configured `(network, station_id)` dead probes from `df`."""
    if not dead_stations or df.empty or "network" not in df.columns or "station_id" not in df.columns:
        return df
    dead_pairs = {
        (str(net).strip(), str(sid).strip())
        for net, sids in dead_stations.items()
        for sid in (sids or ())
    }
    if not dead_pairs:
        return df
    nets = df["network"].fillna("").astype(str).str.strip()
    sids = df["station_id"].fillna("").astype(str).str.strip()
    keep = np.array([(n, s) not in dead_pairs for n, s in zip(nets, sids)], dtype=bool)
    if bool(np.all(keep)):
        return df
    return df.loc[keep].reset_index(drop=True)


def extract_compiled_station_features(
    df: pd.DataFrame,
    downscale_dir: str | Path,
) -> tuple[pd.DataFrame, list[str]]:
    """Extract base dynamic + MRMS + S1 SAR + SWIR/flux features at `(time_idx, row, col)`."""
    ddir = Path(downscale_dir)
    if not ddir.is_dir():
        return df, []

    t_idx = df["time_idx"].to_numpy(np.int64)
    r_idx = df["row"].to_numpy(np.int64)
    c_idx = df["col"].to_numpy(np.int64)
    new_cols: dict[str, np.ndarray] = {}
    compiled_cols: list[str] = []

    def _record(name: str) -> None:
        if (name in df.columns or name in new_cols) and name not in compiled_cols:
            compiled_cols.append(name)

    # 1. Base v2_raw_fp16 dynamic channels + sin_doy/cos_doy
    raw_meta_p = ddir / "v2_raw_fp16_meta.json"
    raw_dat_p = ddir / "v2_raw_fp16.dat"
    if raw_meta_p.exists():
        meta = json.loads(raw_meta_p.read_text(encoding="utf-8"))
        ch_names = list(meta["spatial_channels"])
        missing_ch = [c for c in ch_names if c not in df.columns and c not in new_cols]
        if missing_ch and raw_dat_p.exists():
            h, w = int(meta["grid_shape"][0]), int(meta["grid_shape"][1])
            vals = _extract_memmap_points(
                raw_dat_p,
                int(meta["n_days"]),
                len(ch_names),
                h,
                w,
                np.dtype(meta.get("dtype", "float16")),
                t_idx,
                r_idx,
                c_idx,
                offsets=meta.get("offsets"),
            )
            for j, name in enumerate(ch_names):
                if name not in df.columns and name not in new_cols:
                    new_cols[name] = vals[:, j]
        for name in ch_names:
            _record(name)

        doy_names = list(meta.get("doy_channels", ["sin_doy", "cos_doy"]))
        missing_doy = [c for c in doy_names if c not in df.columns and c not in new_cols]
        doy_p = ddir / "v2_raw_fp16_doy.npy"
        if missing_doy and doy_p.exists():
            doy_arr = np.load(doy_p)  # (T, 2)
            for j, name in enumerate(doy_names):
                if name not in df.columns and name not in new_cols and j < doy_arr.shape[1]:
                    new_cols[name] = doy_arr[np.clip(t_idx, 0, len(doy_arr) - 1), j].astype(np.float32)
        for name in doy_names:
            _record(name)

    # 2. Dynamic sidecars (MRMS, S1 SAR, SWIR + Fluxes)
    ef_dir = ddir / "extra_features"
    sidecar_specs = [
        (ef_dir / "mrms_precip", "mrms_meta.json"),
        (ef_dir / "s1_sar", "meta.json"),
        (ef_dir / "swir_flux", "meta.json"),
    ]
    for sdir, meta_name in sidecar_specs:
        mp = sdir / meta_name
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        ch_names = list(meta["channel_names"])
        missing_ch = [c for c in ch_names if c not in df.columns and c not in new_cols]
        dat_p = sdir / str(meta["dat_file"])
        if missing_ch and dat_p.exists():
            h, w = int(meta["grid_shape"][0]), int(meta["grid_shape"][1])
            vals = _extract_memmap_points(
                dat_p,
                int(meta["n_days"]),
                len(ch_names),
                h,
                w,
                np.dtype(meta.get("dtype", "float16")),
                t_idx,
                r_idx,
                c_idx,
            )
            for j, name in enumerate(ch_names):
                if name not in df.columns and name not in new_cols:
                    new_cols[name] = vals[:, j]
        for name in ch_names:
            _record(name)

    if not new_cols:
        return df, compiled_cols
    feat_df = pd.DataFrame(new_cols, index=df.index)
    return pd.concat([df, feat_df], axis=1), compiled_cols


def compute_causal_ewm_features(df: pd.DataFrame, feature_cols: Sequence[str], spans: Sequence[int] = EWM_SPANS) -> pd.DataFrame:
    """Compute strictly causal per-station EWM means over `spans` days (sorted by `time_idx`)."""
    out = df.sort_values(["network", "station_id", "time_idx"]).copy()
    grp = out.groupby(["network", "station_id"], sort=False)
    for col in feature_cols:
        if col not in out.columns:
            continue
        for sp in spans:
            out[f"{col}_ewm{sp}"] = grp[col].transform(lambda s, h=sp: s.ewm(span=h, min_periods=1).mean())
    return out


def compute_full_map_train_climatology(
    df_full_map_preds: pd.DataFrame,
    train_mask_col: str | None = None,
    train_time_indices: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Compute per-pixel climatology `mu_hat_unet(pixel)` strictly from training-date full-map predictions."""
    df = df_full_map_preds
    if train_mask_col is not None and train_mask_col in df.columns:
        df = df[df[train_mask_col].astype(bool)]
    elif train_time_indices is not None:
        df = df[df["time_idx"].isin(set(int(t) for t in train_time_indices))]
    pred_col = "pred_cal" if "pred_cal" in df.columns else "pred"
    clim = df.groupby(["row", "col"], as_index=False)[pred_col].mean().rename(columns={pred_col: "mu_unet_pixel"})
    return clim


def run_exp05a_anomaly_hybrid(
    preds_dir: str | Path,
    features_df: pd.DataFrame | None = None,
    feature_cols: Sequence[str] = ("smap",),
    full_map_preds: pd.DataFrame | None = None,
    full_map_mu: dict[int, np.ndarray] | None = None,
    downscale_dir: str | Path | None = None,
    out_dir: str | Path = Path("Outputs/Step4B/exp05a"),
    n_folds: int = 5,
    n_jobs: int = 4,
    seed: int = 42,
    progress_log_path: str | Path = Path("/tmp/thesis_sm_progress.log"),
    features_dir: str | Path | None = None,
    region_config: str | Path | None = None,
    dead_stations: dict[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Train 5-fold anomaly LightGBM and score nested-CV `mu_hat_unet + (1-w)*a_unet + w*a_lgbm`."""
    pdir = Path(preds_dir)
    if not (pdir / "preds_fold_0.parquet").exists() and (pdir / "cv5" / "preds_fold_0.parquet").exists():
        pdir = pdir / "cv5"
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    plog = Path(progress_log_path)

    def _log(msg: str, mode: str = "a") -> None:
        try:
            with plog.open(mode, encoding="utf-8") as fh:
                fh.write(msg + "\n")
                fh.flush()
        except OSError:
            pass

    _log(f"=== EXP-05A Decomposed Anomaly Hybrid (preds_dir={pdir}, downscale_dir={downscale_dir}) ===", mode="w")

    fold_dfs = [pd.read_parquet(pdir / f"preds_fold_{k}.parquet") for k in range(n_folds)]
    non_empty_folds = [d for d in fold_dfs if not d.empty]
    df_champ = pd.concat(non_empty_folds if non_empty_folds else fold_dfs, ignore_index=True)

    eff_dead = dead_stations
    if eff_dead is None and region_config is not None:
        from thesis_sm.config import load_config

        eff_dead = load_config(region_config).ground.dead_stations
    n_raw_rows = len(df_champ)
    df_champ = filter_dead_stations(df_champ, eff_dead)
    dead_dropped = int(n_raw_rows - len(df_champ))
    if dead_dropped > 0:
        _log(f"[qc] Filtered {dead_dropped} dead_stations rows from {n_raw_rows} total rows.")

    if features_df is not None:
        key_cols = ["time_idx", "network", "station_id"]
        extra_cols = [c for c in features_df.columns if c not in df_champ.columns or c in key_cols]
        df = df_champ.merge(features_df[extra_cols], on=key_cols, how="inner")
    else:
        df = df_champ

    if features_dir is not None and str(features_dir).strip():
        fdir = Path(features_dir)
        f_dfs = [pd.read_parquet(fdir / f"preds_fold_{k}.parquet") for k in range(n_folds) if (fdir / f"preds_fold_{k}.parquet").exists()]
        f_non_empty = [d for d in f_dfs if not d.empty]
        if f_non_empty:
            fdf = pd.concat(f_non_empty, ignore_index=True)
            skip_cols = {
                "pred", "pred_cal", "pred_phys", "a_unet", "a_lgbm", "mu_unet_pixel",
                "sta", "pix", "obs", "soil_temp_c", "minutes_from_target",
                "fold", "network", "station_id", "sensor", "date",
            }
            ewm_sufs = tuple(f"_ewm{sp}" for sp in EWM_SPANS)
            extra_raw_cols = [
                c for c in fdf.columns
                if c not in df.columns and c not in skip_cols and not c.endswith("_pxanom") and not c.endswith(ewm_sufs)
            ]
            if extra_raw_cols:
                f_merge = fdf[["time_idx", "row", "col"] + extra_raw_cols].drop_duplicates(subset=["time_idx", "row", "col"])
                df = df.merge(f_merge, on=["time_idx", "row", "col"], how="left", validate="many_to_one")
                _log(f"[features_dir] Merged {len(extra_raw_cols)} pre-extracted raw channels from {fdir}.")

    extracted_cols: list[str] = []
    if downscale_dir is not None and str(downscale_dir).strip():
        _log("[extract] Reading compiled dynamic + sidecar features at station pixels...")
        df, extracted_cols = extract_compiled_station_features(df, downscale_dir)
        _log(f"[extract] Extracted {len(extracted_cols)} compiled channels.")

    base_feats = list(dict.fromkeys([c for c in feature_cols if c in df.columns] + extracted_cols))
    ewm_targets = [c for c in DEFAULT_EWM_COLS if c in df.columns]
    if not ewm_targets:
        ewm_targets = [c for c in base_feats if c not in MASK_OR_NON_ANOM_COLS]

    _log(f"[features] Computing causal EWM ({EWM_SPANS}) on {len(ewm_targets)} drivers + unsupervised pixel anomalies...")
    df = compute_causal_ewm_features(df, ewm_targets, spans=EWM_SPANS)
    ewm_cols = [f"{c}_ewm{sp}" for c in ewm_targets for sp in EWM_SPANS if f"{c}_ewm{sp}" in df.columns]

    # Unsupervised within-pixel anomaly features (zero obs used; aligns X with within-pixel anomaly target)
    anom_cols_data: dict[str, np.ndarray] = {}
    pix_grp = df.groupby(["row", "col"], sort=False)
    for col in base_feats:
        if col in MASK_OR_NON_ANOM_COLS:
            continue
        pix_mean = pix_grp[col].transform("mean").to_numpy(np.float32)
        anom_cols_data[f"{col}_pxanom"] = df[col].to_numpy(np.float32) - pix_mean
    if anom_cols_data:
        df = pd.concat([df, pd.DataFrame(anom_cols_data, index=df.index)], axis=1)

    x_cols = list(dict.fromkeys(base_feats + list(anom_cols_data.keys()) + ewm_cols))

    df["sta"] = df["network"].astype(str) + ":" + df["station_id"].astype(str)
    df["pix"] = df["row"].astype(str) + "_" + df["col"].astype(str)

    pred_col = "pred_cal" if "pred_cal" in df.columns else "pred"
    fold_arr = df["fold"].to_numpy(np.int64)
    y_obs = df["obs"].to_numpy(np.float64)
    u_pred = df[pred_col].to_numpy(np.float64)

    # Fold-strict per-pixel U-Net climatology mu_hat_unet(pixel) (zero obs used)
    mu_unet = np.empty(len(df), dtype=np.float64)
    a_lgbm = np.zeros(len(df), dtype=np.float64)
    X_mat = df[x_cols].to_numpy(dtype=np.float32)
    importances = np.zeros(len(x_cols), dtype=np.float64)

    for k in range(n_folds):
        tr = fold_arr != k
        te = fold_arr == k
        n_te = int(te.sum())

        if n_te > 0:
            if full_map_mu is not None and int(k) in full_map_mu:
                mu_grid = np.asarray(full_map_mu[int(k)], dtype=np.float64)
                r_te = df.loc[te, "row"].to_numpy(np.int64)
                c_te = df.loc[te, "col"].to_numpy(np.int64)
                mu_raw = mu_grid[r_te, c_te]
                tr_fallback = float(np.mean(u_pred[tr]))
                mu_te_pix = np.where(np.isfinite(mu_raw), mu_raw, tr_fallback)
            elif full_map_preds is not None:
                tr_days = df.loc[tr, "time_idx"].unique().tolist()
                clim_df = compute_full_map_train_climatology(full_map_preds, train_time_indices=tr_days)
                merged_te = df.loc[te, ["row", "col"]].merge(clim_df, on=["row", "col"], how="left")
                mu_te_pix = merged_te["mu_unet_pixel"].fillna(float(np.mean(u_pred[tr]))).to_numpy(np.float64)
            else:
                # Per-pixel temporal mean of the fold-k U-Net's own predictions (uses zero obs labels;
                # preserves U-Net spatial mean between_std exactly on unseen spatial CV blocks)
                mu_te_pix = df.loc[te].groupby(["row", "col"])[pred_col].transform("mean").to_numpy(np.float64)
            mu_unet[te] = mu_te_pix

        # Train LightGBM on within-pixel observation anomaly strictly in training folds
        tr_obs_pix = df.loc[tr].groupby(["row", "col"])["obs"].transform("mean").to_numpy(np.float64)
        y_anom_tr = y_obs[tr] - tr_obs_pix
        fin_tr = np.isfinite(y_anom_tr)
        reg = lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            n_jobs=n_jobs,
            random_state=seed + k,
            verbose=-1,
        )
        reg.fit(X_mat[tr][fin_tr], y_anom_tr[fin_tr])
        reg.booster_.save_model(str(odir / f"lgbm_fold_{k}.txt"))
        importances += np.asarray(reg.feature_importances_, dtype=np.float64) / float(n_folds)
        if n_te > 0:
            raw_anom_te = reg.predict(X_mat[te]).astype(np.float64)
            # Center a_lgbm per pixel (zero obs used) so LGBM contributes pure zero-mean temporal anomaly
            te_pix_keys = df.loc[te, "pix"].to_numpy()
            a_lgbm[te] = raw_anom_te - pd.Series(raw_anom_te).groupby(te_pix_keys).transform("mean").to_numpy(np.float64)
            a_std = float(np.std(a_lgbm[te]))
        else:
            a_std = 0.0
        _log(f"[fold {k + 1}/{n_folds}] done | te_rows={n_te} a_lgbm_std={a_std:.4f}")

    del X_mat
    a_unet = u_pred - mu_unet
    y_hybrid = np.empty(len(df), dtype=np.float64)
    chosen_w: dict[int, float] = {}
    fold_deltas: dict[int, dict[str, float]] = {}
    for k in range(n_folds):
        tr = fold_arr != k
        te = fold_arr == k
        best_w = min(
            GRID,
            key=lambda w: ubrmse((mu_unet[tr] + (1.0 - w) * a_unet[tr] + w * a_lgbm[tr]) - y_obs[tr]),
        )
        chosen_w[int(k)] = float(best_w)
        if int(te.sum()) > 0:
            y_hybrid[te] = mu_unet[te] + (1.0 - best_w) * a_unet[te] + best_w * a_lgbm[te]
            u_f = ubrmse(u_pred[te] - y_obs[te])
            h_f = ubrmse(y_hybrid[te] - y_obs[te])
        else:
            u_f = float("nan")
            h_f = float("nan")
        fold_deltas[int(k)] = {
            "champ_ubrmse": u_f,
            "hybrid_ubrmse": h_f,
            "delta_ubrmse": h_f - u_f,
            "weight": float(best_w),
        }

    df["pred_cal"] = y_hybrid
    df["a_unet"] = a_unet
    df["a_lgbm"] = a_lgbm
    df["mu_unet_pixel"] = mu_unet
    df_out = df
    for k in range(n_folds):
        df_out[df_out["fold"] == k].to_parquet(odir / f"preds_fold_{k}.parquet", index=False)

    e_hyb = y_hybrid - y_obs
    e_ref = u_pred - y_obs
    decomp = compute_error_decomposition(df_out, ref_df=df_champ)
    top_idx = np.argsort(importances)[::-1][:15]
    top_features = [(x_cols[int(i)], float(importances[int(i)])) for i in top_idx]
    report: dict[str, Any] = {
        "preds_dir": str(pdir),
        "n_rows": int(len(df_out)),
        "dead_stations_dropped_rows": int(dead_dropped),
        "n_features": int(len(x_cols)),
        "feature_cols": x_cols,
        "champ_ubrmse": ubrmse(e_ref),
        "hybrid_ubrmse": ubrmse(e_hyb),
        "champ_within_ubrmse": within_ubrmse(e_ref, df_out["sta"].to_numpy()),
        "within_ubrmse": within_ubrmse(e_hyb, df_out["sta"].to_numpy()),
        "delta_ubrmse": ubrmse(e_hyb) - ubrmse(e_ref),
        "delta_ubrmse_ci95": pixel_bootstrap_delta(df_out, e_hyb, e_ref, n_boot=1000, seed=seed),
        "chosen_weights": chosen_w,
        "fold_deltas": fold_deltas,
        "error_decomposition": decomp,
        "top_features": top_features,
    }
    tmp = odir / ".exp05a_report.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, odir / "exp05a_report.json")
    _log(
        f"[DONE] champ={report['champ_ubrmse']:.5f} hybrid={report['hybrid_ubrmse']:.5f} "
        f"delta={report['delta_ubrmse']:+.5f} CI95={report['delta_ubrmse_ci95']}"
    )
    return report
