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
    out_dir: str | Path = Path("Outputs/Step4B/exp05a"),
    n_folds: int = 5,
    n_jobs: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 5-fold anomaly LightGBM and score nested-CV `mu_hat_unet + (1-w)*a_unet + w*a_lgbm`."""
    pdir = Path(preds_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    df_champ = pd.concat([pd.read_parquet(pdir / f"preds_fold_{k}.parquet") for k in range(n_folds)], ignore_index=True)
    if features_df is not None:
        key_cols = ["time_idx", "network", "station_id"]
        extra_cols = [c for c in features_df.columns if c not in df_champ.columns or c in key_cols]
        df = df_champ.merge(features_df[extra_cols], on=key_cols, how="inner")
    else:
        df = df_champ

    df = compute_causal_ewm_features(df, feature_cols, spans=EWM_SPANS)
    ewm_cols = [f"{c}_ewm{sp}" for c in feature_cols for sp in EWM_SPANS if f"{c}_ewm{sp}" in df.columns]
    x_cols = list(dict.fromkeys([c for c in feature_cols if c in df.columns] + ewm_cols))

    df["sta"] = df["network"].astype(str) + ":" + df["station_id"].astype(str)
    df["pix"] = df["row"].astype(str) + "_" + df["col"].astype(str)

    pred_col = "pred_cal" if "pred_cal" in df.columns else "pred"
    fold_arr = df["fold"].to_numpy(np.int64)
    y_obs = df["obs"].to_numpy(np.float64)
    u_pred = df[pred_col].to_numpy(np.float64)

    # Fold-strict full-map pixel climatology mu_hat_unet(pixel)
    mu_unet = np.empty(len(df), dtype=np.float64)
    a_lgbm = np.zeros(len(df), dtype=np.float64)
    X_mat = df[x_cols].to_numpy(dtype=np.float32)

    for k in range(n_folds):
        tr = fold_arr != k
        te = fold_arr == k

        if full_map_preds is not None:
            tr_days = df.loc[tr, "time_idx"].unique().tolist()
            clim_df = compute_full_map_train_climatology(full_map_preds, train_time_indices=tr_days)
            merged_tr = df.loc[tr, ["row", "col"]].merge(clim_df, on=["row", "col"], how="left")
            merged_te = df.loc[te, ["row", "col"]].merge(clim_df, on=["row", "col"], how="left")
            mu_tr_pix = merged_tr["mu_unet_pixel"].fillna(float(np.mean(u_pred[tr]))).to_numpy(np.float64)
            mu_te_pix = merged_te["mu_unet_pixel"].fillna(float(np.mean(u_pred[tr]))).to_numpy(np.float64)
        else:
            # Fallback to outer-training-fold pixel mean of U-Net predictions
            tr_pix_means = df.loc[tr].groupby(["row", "col"])[pred_col].mean()
            global_mu = float(np.mean(u_pred[tr]))
            mu_tr_pix = (
                df.loc[tr, ["row", "col"]]
                .merge(tr_pix_means.rename("mu"), on=["row", "col"], how="left")["mu"]
                .fillna(global_mu)
                .to_numpy(np.float64)
            )
            mu_te_pix = (
                df.loc[te, ["row", "col"]]
                .merge(tr_pix_means.rename("mu"), on=["row", "col"], how="left")["mu"]
                .fillna(global_mu)
                .to_numpy(np.float64)
            )
        mu_unet[te] = mu_te_pix

        # Train LightGBM on within-pixel observation anomaly strictly in training folds
        tr_obs_pix = df.loc[tr].groupby(["row", "col"])["obs"].transform("mean").to_numpy(np.float64)
        y_anom_tr = y_obs[tr] - tr_obs_pix
        fin_tr = np.isfinite(y_anom_tr)
        reg = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=n_jobs,
            random_state=seed + k,
            verbose=-1,
        )
        reg.fit(X_mat[tr][fin_tr], y_anom_tr[fin_tr])
        raw_anom_te = reg.predict(X_mat[te]).astype(np.float64)
        a_lgbm[te] = raw_anom_te - float(np.mean(raw_anom_te))

    a_unet = u_pred - mu_unet
    y_hybrid = np.empty(len(df), dtype=np.float64)
    chosen_w: dict[int, float] = {}
    for k in range(n_folds):
        tr = fold_arr != k
        te = fold_arr == k
        best_w = min(
            GRID,
            key=lambda w: ubrmse((mu_unet[tr] + (1.0 - w) * a_unet[tr] + w * a_lgbm[tr]) - y_obs[tr]),
        )
        chosen_w[int(k)] = float(best_w)
        y_hybrid[te] = mu_unet[te] + (1.0 - best_w) * a_unet[te] + best_w * a_lgbm[te]

    df_out = df.copy()
    df_out["pred_cal"] = y_hybrid
    df_out["a_unet"] = a_unet
    df_out["a_lgbm"] = a_lgbm
    df_out["mu_unet_pixel"] = mu_unet
    for k in range(n_folds):
        df_out[df_out["fold"] == k].to_parquet(odir / f"preds_fold_{k}.parquet", index=False)

    e_hyb = y_hybrid - y_obs
    e_ref = u_pred - y_obs
    decomp = compute_error_decomposition(df_out, ref_df=df_champ)
    report: dict[str, Any] = {
        "n_rows": int(len(df_out)),
        "champ_ubrmse": ubrmse(e_ref),
        "hybrid_ubrmse": ubrmse(e_hyb),
        "within_ubrmse": within_ubrmse(e_hyb, df_out["sta"].to_numpy()),
        "delta_ubrmse": ubrmse(e_hyb) - ubrmse(e_ref),
        "delta_ubrmse_ci95": pixel_bootstrap_delta(df_out, e_hyb, e_ref, n_boot=1000, seed=seed),
        "chosen_weights": chosen_w,
        "error_decomposition": decomp,
    }
    tmp = odir / ".exp05a_report.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, odir / "exp05a_report.json")
    return report
