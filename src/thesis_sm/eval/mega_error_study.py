"""Comprehensive error analysis study & OOF headroom engine for MegaSMNet (P5) + EXP-05A."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV

from thesis_sm.eval.final_viz import apply_pub_style
from thesis_sm.modeling.sensor_groups import _parse_obs_group_tuple, get_group_names


def _log_progress(plog: Path, msg: str, mode: str = "a") -> None:
    try:
        with plog.open(mode, encoding="utf-8") as fh:
            fh.write(msg + "\n")
            fh.flush()
    except OSError:
        pass


def _read_parquet_safe(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if df.empty:
        return df
    for col in ("network", "station_id", "sensor", "date"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    if "pred_cal" not in df.columns and "pred" in df.columns:
        df["pred_cal"] = df["pred"]
    return df


def load_region_mega_predictions(
    p5_dir: str | Path,
    hyb_dir: str | Path,
    compiled_dir: str | Path | None = None,
    n_folds: int = 5,
) -> pd.DataFrame:
    """Load 5-fold P5 and EXP-05A predictions, merge by composite key, and attach static_1km & SPCA."""
    p5_path = Path(p5_dir)
    if not (p5_path / "preds_fold_0.parquet").exists() and (p5_path / "cv5" / "preds_fold_0.parquet").exists():
        p5_path = p5_path / "cv5"
    hyb_path = Path(hyb_dir)

    hyb_dfs = [_read_parquet_safe(hyb_path / f"preds_fold_{k}.parquet") for k in range(n_folds)]
    hyb_non_empty = [d for d in hyb_dfs if not d.empty]
    if not hyb_non_empty:
        raise ValueError(f"No non-empty preds_fold_*.parquet found in {hyb_path}")
    df = pd.concat(hyb_non_empty, ignore_index=True)

    p5_dfs = [_read_parquet_safe(p5_path / f"preds_fold_{k}.parquet") for k in range(n_folds)]
    p5_non_empty = [d for d in p5_dfs if not d.empty]
    if p5_non_empty:
        p5 = pd.concat(p5_non_empty, ignore_index=True)
        merge_keys = ["fold", "network", "station_id", "sensor", "time_idx", "row", "col"]
        p5_keep = merge_keys + [c for c in ("pred_cal", "pred_phys") if c in p5.columns]
        p5 = p5[p5_keep].rename(columns={"pred_cal": "p5_cal", "pred_phys": "p5_phys"})
        df = df.merge(p5, on=merge_keys, how="left")

    gnames = get_group_names("sensor_family_v2")
    df["spca_group"] = [
        "+".join(gnames[i] for i in _parse_obs_group_tuple(n, s, "sensor_family_v2"))
        for n, s in zip(df["network"], df["sensor"])
    ]

    if compiled_dir is not None:
        cdir = Path(compiled_dir)
        meta_p = cdir / "metadata.json"
        stat_p = cdir / "static_1km.npy"
        if meta_p.exists() and stat_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            static_names = list(meta.get("static_names", []))
            static_arr = np.load(stat_p)
            r_idx = df["row"].to_numpy(np.int64)
            c_idx = df["col"].to_numpy(np.int64)
            for idx, sname in enumerate(static_names):
                if idx < static_arr.shape[0] and sname not in df.columns:
                    df[sname] = static_arr[idx, r_idx, c_idx].astype(np.float32)

    return df


def compute_orthogonal_error_decomposition(
    df: pd.DataFrame,
    pred_col: str,
    obs_col: str = "obs",
) -> dict[str, float]:
    """Compute exact orthogonal MSE decomposition: MSE = bias^2 + between_std^2 + within_ubrmse^2."""
    sub = df[np.isfinite(df[pred_col]) & np.isfinite(df[obs_col])].copy()
    n = int(len(sub))
    if n == 0:
        return {"n": 0}
    y = sub[obs_col].to_numpy(np.float64)
    p = sub[pred_col].to_numpy(np.float64)
    e = p - y
    mse = float(np.mean(e ** 2))
    rmse = float(np.sqrt(mse))
    bias = float(np.mean(e))
    ub_mse = max(0.0, mse - bias ** 2)
    ubrmse = float(np.sqrt(ub_mse))

    g = sub.groupby(["network", "station_id"], sort=False)
    st_b = g[pred_col].mean() - g[obs_col].mean()
    st_w = g[obs_col].count()
    between_mse = float(np.sum(st_w * (st_b - bias) ** 2) / n)
    within_mse = float(max(0.0, ub_mse - between_mse))
    between_std = float(np.sqrt(between_mse))
    within_ubrmse = float(np.sqrt(within_mse))

    r = float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 1e-9 and np.std(p) > 1e-9 else float("nan")
    r2 = float(1.0 - np.sum(e ** 2) / np.sum((y - np.mean(y)) ** 2))

    # Per-station medians
    st_r2_list: list[float] = []
    st_ub_list: list[float] = []
    st_w_list: list[float] = []
    dnh_fail = 0
    has_smap = "smap" in sub.columns
    for _, sg in g:
        sy = sg[obs_col].to_numpy(np.float64)
        sp = sg[pred_col].to_numpy(np.float64)
        se = sp - sy
        st_ub_list.append(float(np.std(se)))
        st_w_list.append(float(np.std((sp - np.mean(sp)) - (sy - np.mean(sy)))))
        if len(sy) > 5 and np.std(sy) > 1e-6 and np.std(sp) > 1e-6:
            sr = float(np.corrcoef(sy, sp)[0, 1])
            st_r2_list.append(sr ** 2)
        if has_smap:
            sm = sg["smap"].to_numpy(np.float64)
            if np.all(np.isfinite(sm)) and np.sum(se ** 2) > np.sum((sm - sy) ** 2):
                dnh_fail += 1

    return {
        "n": n,
        "n_stations": int(len(st_b)),
        "rmse": rmse,
        "bias": bias,
        "ubrmse": ubrmse,
        "within_ubrmse": within_ubrmse,
        "between_std": between_std,
        "within_mse_share": float(within_mse / ub_mse) if ub_mse > 0 else 0.0,
        "between_mse_share": float(between_mse / ub_mse) if ub_mse > 0 else 0.0,
        "r": r,
        "r2": r2,
        "st_med_r2": float(np.nanmedian(st_r2_list)) if st_r2_list else float("nan"),
        "st_med_ubrmse": float(np.nanmedian(st_ub_list)) if st_ub_list else float("nan"),
        "st_med_within_rmse": float(np.nanmedian(st_w_list)) if st_w_list else float("nan"),
        "do_no_harm_fail": int(dnh_fail),
    }


def compute_subpixel_representativeness_floor(
    df: pd.DataFrame,
    min_stations_per_pixel_day: int = 2,
) -> dict[str, Any]:
    """Unbiased DoF estimator of within-1km-pixel sub-grid soil moisture spread."""
    cnt = df.groupby(["row", "col", "time_idx"])["station_id"].transform("nunique")
    co = df[cnt >= min_stations_per_pixel_day].copy()
    if co.empty:
        return {"n_pixels": 0, "n_obs": 0, "sigma_sub_total": float("nan"), "sigma_sub_temporal": float("nan")}

    px_mean = co.groupby(["row", "col", "time_idx"])["obs"].transform("mean")
    sub_diff = (co["obs"] - px_mean).to_numpy(np.float64)
    n_groups = int(co.groupby(["row", "col", "time_idx"]).ngroups)
    dof_total = max(1, len(co) - n_groups)
    sigma_sub_total = float(np.sqrt(np.sum(sub_diff ** 2) / dof_total))

    co["sub_res"] = co["obs"] - px_mean
    st_off = co.groupby(["row", "col", "station_id"])["sub_res"].transform("mean")
    n_st_in_px = int(co.groupby(["row", "col"])["station_id"].nunique().sum() - co.groupby(["row", "col"]).ngroups)
    dof_temp = max(1, dof_total - n_st_in_px)
    sigma_sub_temporal = float(np.sqrt(np.sum((co["sub_res"] - st_off) ** 2) / dof_temp))

    return {
        "n_pixels": int(co.groupby(["row", "col"]).ngroups),
        "n_stations": int(co["station_id"].nunique()),
        "n_obs": int(len(co)),
        "n_pixel_days": n_groups,
        "sigma_sub_total": sigma_sub_total,
        "sigma_sub_temporal": sigma_sub_temporal,
    }


def compute_cvs_spatial_mean_metrics(
    df: pd.DataFrame,
    min_probes_per_day: int = 10,
    pred_cols: Sequence[str] = ("smap", "pred_cal", "pred_phys"),
) -> dict[str, dict[str, float]]:
    """Compute NASA SMAP Core Validation Site (CVS) daily spatial-average skill."""
    agg_dict: dict[str, Any] = {"n": ("obs", "count"), "obs": ("obs", "mean")}
    for c in pred_cols:
        if c in df.columns:
            agg_dict[c] = (c, "mean")
    daily = df.groupby("time_idx", as_index=False).agg(**agg_dict)
    daily = daily[daily["n"] >= min_probes_per_day]
    out: dict[str, dict[str, float]] = {}
    if daily.empty:
        return out
    y = daily["obs"].to_numpy(np.float64)
    for c in pred_cols:
        if c not in daily.columns:
            continue
        p = daily[c].to_numpy(np.float64)
        m = np.isfinite(y) & np.isfinite(p)
        if m.sum() < 5:
            continue
        e = p[m] - y[m]
        out[c] = {
            "n_days": int(m.sum()),
            "ubrmse": float(np.std(e)),
            "bias": float(np.mean(e)),
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "r": float(np.corrcoef(y[m], p[m])[0, 1]),
            "r2": float(1.0 - np.sum(e ** 2) / np.sum((y[m] - np.mean(y[m])) ** 2)),
        }
    return out


def audit_stations_and_promotion_gates(
    df: pd.DataFrame,
    gate_report_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build per-station forensics table, SSE concentration, and Gate 3/5 root-cause metrics."""
    rows: list[dict[str, Any]] = []
    has_theta = "theta_sat" in df.columns
    has_p5 = "p5_cal" in df.columns

    for (net, sid, fold, r, c, grp), g in df.groupby(
        ["network", "station_id", "fold", "row", "col", "spca_group"], sort=False
    ):
        y = g["obs"].to_numpy(np.float64)
        p = g["pred_cal"].to_numpy(np.float64)
        sm = g["smap"].to_numpy(np.float64)
        e = p - y
        es = sm - y
        r_hyb = float(np.corrcoef(y, p)[0, 1]) if len(y) > 5 and np.std(y) > 1e-6 and np.std(p) > 1e-6 else float("nan")
        por_viol = float(np.mean(y > g["theta_sat"].to_numpy(np.float64) + 0.05)) if has_theta else 0.0
        bias_hyb = float(np.mean(e))
        ub_hyb = float(np.std(e))
        sse_hyb = float(np.sum(e ** 2))
        sse_smap = float(np.sum(es ** 2))
        dnh_fail = bool(sse_hyb > sse_smap)

        if np.isfinite(r_hyb) and r_hyb < 0.0:
            cat = "corrupt_inverted_probe"
        elif por_viol > 0.15 or float(np.max(y)) >= 0.68:
            cat = "porosity_ceiling_outlier"
        elif dnh_fail and np.isfinite(r_hyb) and r_hyb >= 0.70 and abs(bias_hyb) > 0.06:
            cat = "high_skill_offset_dnh"
        elif np.isfinite(r_hyb) and r_hyb < 0.40:
            cat = "low_temporal_skill"
        else:
            cat = "healthy"

        rec: dict[str, Any] = {
            "network": net,
            "station_id": sid,
            "fold": int(fold),
            "row": int(r),
            "col": int(c),
            "spca_group": grp,
            "n": int(len(y)),
            "obs_mean": float(np.mean(y)),
            "obs_std": float(np.std(y)),
            "obs_max": float(np.max(y)),
            "bias_hyb": bias_hyb,
            "ub_hyb": ub_hyb,
            "rmse_hyb": float(np.sqrt(np.mean(e ** 2))),
            "sse_hyb": sse_hyb,
            "sse_smap": sse_smap,
            "ub_smap": float(np.std(es)),
            "r_hyb": r_hyb,
            "porosity_viol_rate": por_viol,
            "dnh_fail": dnh_fail,
            "category": cat,
        }
        if has_p5:
            p5c = g["p5_cal"].to_numpy(np.float64)
            rec["ub_p5"] = float(np.std(p5c - y))
            rec["bias_p5"] = float(np.mean(p5c - y))
        rows.append(rec)

    st = pd.DataFrame(rows).sort_values("sse_hyb", ascending=False).reset_index(drop=True)
    tot_sse = float(st["sse_hyb"].sum())
    st["sse_share_pct"] = 100.0 * st["sse_hyb"] / tot_sse if tot_sse > 0 else 0.0

    se_rows = np.sort(((df["pred_cal"] - df["obs"]) ** 2).to_numpy(np.float64))[::-1]
    row_tot = float(se_rows.sum())

    summary: dict[str, Any] = {
        "n_stations": int(len(st)),
        "dnh_fail_count": int(st["dnh_fail"].sum()),
        "station_sse_concentration": {
            f"top_{k}": float(st.head(k)["sse_hyb"].sum() / tot_sse) for k in (5, 10, 20, 30, 50)
        },
        "row_sse_concentration": {
            f"top_{pct}pct": float(se_rows[: max(1, int(len(se_rows) * pct / 100))].sum() / row_tot)
            for pct in (1, 5, 10, 20)
        },
        "category_counts": st["category"].value_counts().to_dict(),
    }

    if gate_report_path is not None and Path(gate_report_path).exists():
        summary["gate_report"] = json.loads(Path(gate_report_path).read_text(encoding="utf-8"))

    return st, summary


def evaluate_static_bias_observability(
    df: pd.DataFrame,
    compiled_dir: str | Path,
    n_permutations: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Leave-fold-out predictability of station bias across all stations using static + clim + network."""
    cdir = Path(compiled_dir)
    meta = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))
    static_names = list(meta["static_names"])
    static_arr = np.load(cdir / "static_1km.npy")
    clim_npz = np.load(cdir / "downscale" / "pixel_clim_stats.npz")
    clim_names = [f"clim_{c}" for c in clim_npz["channel_names"]]

    st = df.groupby(["network", "station_id", "fold", "row", "col"], as_index=False).agg(
        n=("obs", "count"),
        obs_mean=("obs", "mean"),
        hyb_mean=("pred_cal", "mean"),
        within_ubrmse=("pred_cal", lambda s: float(np.std((s - s.mean()) - (df.loc[s.index, "obs"] - df.loc[s.index, "obs"].mean())))),
    )
    st["bias_hyb"] = st["hyb_mean"] - st["obs_mean"]
    st = st[st["n"] >= 100].reset_index(drop=True)

    r_idx = st["row"].to_numpy(np.int64)
    c_idx = st["col"].to_numpy(np.int64)
    X_st = static_arr[:, r_idx, c_idx].T.astype(np.float64)
    X_cl = clim_npz["mean"][:, r_idx, c_idx].T.astype(np.float64)
    net_oh = pd.get_dummies(st["network"], dtype=float)
    X_all = np.nan_to_num(np.hstack([X_st, X_cl, net_oh.to_numpy()]), nan=0.0)
    feat_names = static_names + clim_names + [f"net_{c}" for c in net_oh.columns]

    folds = st["fold"].to_numpy(np.int64)
    w = st["n"].to_numpy(np.float64)
    y_b = st["bias_hyb"].to_numpy(np.float64)

    oof_ridge = np.zeros(len(st), dtype=np.float64)
    oof_et = np.zeros(len(st), dtype=np.float64)
    for k in sorted(np.unique(folds)):
        tr = folds != k
        te = folds == k
        xm = X_all[tr].mean(axis=0)
        xs = X_all[tr].std(axis=0) + 1e-6
        reg = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit((X_all[tr] - xm) / xs, y_b[tr], sample_weight=w[tr])
        oof_ridge[te] = reg.predict((X_all[te] - xm) / xs)
        et = ExtraTreesRegressor(n_estimators=200, max_depth=6, min_samples_leaf=5, random_state=seed + int(k))
        et.fit(X_all[tr], y_b[tr], sample_weight=w[tr])
        oof_et[te] = et.predict(X_all[te])

    base_wmse = float(np.sum(w * (y_b - np.average(y_b, weights=w)) ** 2) / np.sum(w))
    r2_ridge = float(1.0 - (np.sum(w * (y_b - oof_ridge) ** 2) / np.sum(w)) / base_wmse)
    r2_et = float(1.0 - (np.sum(w * (y_b - oof_et) ** 2) / np.sum(w)) / base_wmse)

    # Spearman BH-FDR for static features vs bias_hyb
    spear_rows: list[dict[str, Any]] = []
    for j, fname in enumerate(static_names):
        sr, pv = spearmanr(X_st[:, j], y_b, nan_policy="omit")
        spear_rows.append({"feature": fname, "spearman_r": float(sr), "p_value": float(pv)})
    sp_df = pd.DataFrame(spear_rows).sort_values("p_value").reset_index(drop=True)
    m_tests = len(sp_df)
    sp_df["q_value"] = np.minimum(1.0, sp_df["p_value"] * m_tests / (np.arange(1, m_tests + 1)))
    sp_df["passes_fdr_05"] = sp_df["q_value"] < 0.05

    return {
        "n_stations_ge100": int(len(st)),
        "between_std": float(np.sqrt(base_wmse)),
        "oof_r2_ridge": r2_ridge,
        "oof_r2_extratrees": r2_et,
        "oof_ridge_pred": oof_ridge.tolist(),
        "bias_hyb": y_b.tolist(),
        "spearman_static_vs_bias": sp_df.to_dict(orient="records"),
        "feature_count": len(feat_names),
    }


def evaluate_regimes_calibration_and_acf(df: pd.DataFrame) -> dict[str, Any]:
    """Compute hydrological/modality regime errors, true calibration curves, and residual ACF."""
    work = df.copy()
    work["obs_anom"] = work["obs"] - work.groupby(["network", "station_id"])["obs"].transform("mean")
    work["smap_anom"] = work["smap"] - work.groupby(["network", "station_id"])["smap"].transform("mean")
    work["p5_anom"] = work["p5_cal"] - work.groupby(["network", "station_id"])["p5_cal"].transform("mean")
    work["hyb_anom"] = work["pred_cal"] - work.groupby(["network", "station_id"])["pred_cal"].transform("mean")

    regimes = {
        "Heavy Storm (MRMS 24h >= 15mm)": work["mrms_prcp_24h"] >= 15.0,
        "Clock Mismatch (MRMS>=10, Daymet<2)": (work["mrms_prcp_24h"] >= 10.0) & (work["daymet_prcp"] < 2.0),
        "Daymet>>MRMS (Daymet>=15, MRMS<2)": (work["daymet_prcp"] >= 15.0) & (work["mrms_prcp_24h"] < 2.0),
        "Early Drydown (1-3d post-rain)": (work["days_since_rain"] >= 1) & (work["days_since_rain"] <= 3),
        "Extended Drydown (>14d no rain)": work["days_since_rain"] > 14,
        "Cloud-Imputed LST (Step 4A)": work["lst_imputed_mask"] > 0.5,
        "Clear-Sky MODIS LST": work["lst_imputed_mask"] <= 0.5,
        "S1 SAR Overpass Today": work["s1_valid_today"] > 0.5,
        "S1 SAR Stale (>7 days)": work["s1_days_since"] > 7.0,
        "SMAP 2019 Outage Window": (work["date"] >= "2019-06-19") & (work["date"] <= "2019-07-23"),
        "Extreme Dry Obs (<0.08)": work["obs"] < 0.08,
        "Extreme Wet Obs (>0.38)": work["obs"] > 0.38,
    }
    reg_rows: list[dict[str, Any]] = []
    for name, mask in regimes.items():
        sub = work[mask]
        if sub.empty:
            continue
        reg_rows.append(
            {
                "regime": name,
                "n": int(len(sub)),
                "pct": float(100.0 * len(sub) / len(work)),
                "within_smap": float(np.sqrt(np.mean((sub["smap_anom"] - sub["obs_anom"]) ** 2))),
                "within_p5": float(np.sqrt(np.mean((sub["p5_anom"] - sub["obs_anom"]) ** 2))),
                "within_hyb": float(np.sqrt(np.mean((sub["hyb_anom"] - sub["obs_anom"]) ** 2))),
                "bias_hyb": float(np.mean(sub["pred_cal"] - sub["obs"])),
            }
        )

    # True calibration E[obs | pred] vs naive E[pred | obs]
    y = work["obs"].to_numpy(np.float64)
    p = work["pred_cal"].to_numpy(np.float64)
    ya = work["obs_anom"].to_numpy(np.float64)
    pa = work["hyb_anom"].to_numpy(np.float64)
    slope_y_on_p = float(np.cov(p, y)[0, 1] / np.var(p))
    slope_ya_on_pa = float(np.cov(pa, ya)[0, 1] / np.var(pa))
    spread_ratio = float(np.std(p) / np.std(y))

    q_bins = np.linspace(0.02, 0.48, 12)
    calib_by_pred: list[dict[str, float]] = []
    calib_by_obs: list[dict[str, float]] = []
    for lo, hi in zip(q_bins[:-1], q_bins[1:]):
        mp = (p >= lo) & (p < hi)
        if mp.sum() >= 50:
            calib_by_pred.append({"bin_mid": float(np.mean(p[mp])), "target_mean": float(np.mean(y[mp])), "n": int(mp.sum())})
        mo = (y >= lo) & (y < hi)
        if mo.sum() >= 50:
            calib_by_obs.append({"bin_mid": float(np.mean(y[mo])), "pred_mean": float(np.mean(p[mo])), "n": int(mo.sum())})

    # Residual ACF
    ws = work.sort_values(["network", "station_id", "sensor", "time_idx"]).copy()
    ws["ew"] = ws["hyb_anom"] - ws["obs_anom"]
    acf_rows: list[dict[str, Any]] = []
    for lag in (1, 2, 3, 5, 7, 14, 21, 30, 60, 90):
        same = (
            (ws["network"] == ws["network"].shift(lag))
            & (ws["station_id"] == ws["station_id"].shift(lag))
            & (ws["sensor"] == ws["sensor"].shift(lag))
            & ((ws["time_idx"] - ws["time_idx"].shift(lag)) == lag)
        )
        r_acf = float(np.corrcoef(ws.loc[same, "ew"], ws["ew"].shift(lag)[same])[0, 1]) if same.sum() > 20 else float("nan")
        acf_rows.append({"lag_days": int(lag), "acf": r_acf, "n_pairs": int(same.sum())})

    # Monthly & yearly stats
    work["month"] = pd.to_datetime(work["date"]).dt.month
    work["year"] = pd.to_datetime(work["date"]).dt.year
    monthly = (
        work.groupby("month", as_index=False)
        .agg(
            n=("obs", "count"),
            ubrmse=("pred_cal", lambda s: float(np.std(s - work.loc[s.index, "obs"]))),
            within_rmse=("hyb_anom", lambda s: float(np.sqrt(np.mean((s - work.loc[s.index, "obs_anom"]) ** 2)))),
            bias=("pred_cal", lambda s: float(np.mean(s - work.loc[s.index, "obs"]))),
        )
        .to_dict(orient="records")
    )
    yearly = (
        work.groupby("year", as_index=False)
        .agg(
            n=("obs", "count"),
            ubrmse=("pred_cal", lambda s: float(np.std(s - work.loc[s.index, "obs"]))),
            bias=("pred_cal", lambda s: float(np.mean(s - work.loc[s.index, "obs"]))),
        )
        .to_dict(orient="records")
    )

    return {
        "regimes": reg_rows,
        "calibration": {
            "slope_obs_on_pred": slope_y_on_p,
            "slope_anom_obs_on_pred": slope_ya_on_pa,
            "spread_ratio_std_p_over_y": spread_ratio,
            "by_pred": calib_by_pred,
            "by_obs": calib_by_obs,
        },
        "acf": acf_rows,
        "monthly": monthly,
        "yearly": yearly,
    }


def summarize_training_and_architecture_bottlenecks(
    rclone_meta_dir: str | Path,
    ok_ckpt_dir: str | Path,
    interp_dir: str | Path,
    exp05a_report_path: str | Path,
) -> dict[str, Any]:
    """Summarize P5 learning curves, Step 4A LST stats, MegaSMNet internals, and EXP-05A feature drops."""
    rmeta = Path(rclone_meta_dir)
    curves: dict[str, list[dict[str, Any]]] = {}
    for region, cdir in [
        ("Full_Upper", rmeta / "Full_Upper_ckpts"),
        ("TxSON", rmeta / "TxSON_ckpts"),
        ("Oklahoma", Path(ok_ckpt_dir)),
    ]:
        fold_recs: list[dict[str, Any]] = []
        for k in range(5):
            fp = cdir / f"cv5_fold_{k}" / "fold_summary.json"
            if not fp.exists():
                continue
            d = json.loads(fp.read_text(encoding="utf-8"))
            hist = d.get("history", [])
            val_curve = [float(h.get("val_ubrmse", np.nan)) for h in hist]
            fold_recs.append(
                {
                    "fold": k,
                    "best_epoch": d.get("best_epoch"),
                    "wall_time_s": d.get("wall_time_s"),
                    "val_ubrmse_curve": val_curve,
                }
            )
        curves[region] = fold_recs

    step4a: dict[str, list[dict[str, Any]]] = {}
    for region, sdir in [("Full_Upper", rmeta / "Full_Upper_step4a"), ("TxSON", rmeta / "TxSON_step4a")]:
        recs: list[dict[str, Any]] = []
        for fp in sorted(sdir.glob("res_stats_fold_*.json")):
            recs.append(json.loads(fp.read_text(encoding="utf-8")))
        step4a[region] = recs

    idir = Path(interp_dir)
    internals = json.loads((idir / "mega" / "mega_internals.json").read_text(encoding="utf-8")) if (idir / "mega" / "mega_internals.json").exists() else {}
    ablation = pd.read_csv(idir / "mega" / "mega_modality_ablation.csv").to_dict(orient="records") if (idir / "mega" / "mega_modality_ablation.csv").exists() else []
    exp05a_shap = json.loads((idir / "exp05a" / "exp05a_shap_summary.json").read_text(encoding="utf-8")) if (idir / "exp05a" / "exp05a_shap_summary.json").exists() else {}
    exp05a_rep = json.loads(Path(exp05a_report_path).read_text(encoding="utf-8")) if Path(exp05a_report_path).exists() else {}

    fcols = set(exp05a_rep.get("feature_cols", []))
    omitted_in_exp05a = [c for c in ("mrms_prcp_6h", "mrms_prcp_24h", "mrms_prcp_72h", "days_since_rain", "clay_0_5", "a_unet") if c not in fcols]

    return {
        "training_curves": curves,
        "step4a_lst": step4a,
        "mega_internals": internals,
        "mega_ablation": ablation,
        "exp05a_shap": exp05a_shap,
        "omitted_in_exp05a": omitted_in_exp05a,
    }


def run_oof_headroom_experiments(
    df: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
    plog: Path | None = None,
) -> pd.DataFrame:
    """Measure exact 5-fold OOF headroom for QC hygiene, restored MRMS/static features, blend w, and variance stretching."""
    base_pred = df["pred_cal"].to_numpy(np.float64)
    p5_pred = df["p5_cal"].to_numpy(np.float64)
    y_obs = df["obs"].to_numpy(np.float64)
    folds = df["fold"].to_numpy(np.int64)

    def _score_row(name: str, sub_mask: np.ndarray, pred_arr: np.ndarray, ref_arr: np.ndarray) -> dict[str, Any]:
        sub = df.loc[sub_mask, ["network", "station_id", "row", "col"]].copy()
        sub["pix"] = sub["row"].astype(str) + "_" + sub["col"].astype(str)
        sub["obs"] = df.loc[sub_mask, "obs"].to_numpy(np.float64)
        sub["cand"] = np.asarray(pred_arr[sub_mask], dtype=np.float64)
        sub["ref"] = np.asarray(ref_arr[sub_mask], dtype=np.float64)
        dec_c = compute_orthogonal_error_decomposition(sub, "cand")
        dec_r = compute_orthogonal_error_decomposition(sub, "ref")
        _, idx = np.unique(sub["pix"].to_numpy(str), return_inverse=True)
        idx = np.asarray(idx, dtype=np.int64).ravel()
        n_pix = int(idx.max()) + 1
        ec = sub["cand"].to_numpy(np.float64) - sub["obs"].to_numpy(np.float64)
        er = sub["ref"].to_numpy(np.float64) - sub["obs"].to_numpy(np.float64)
        cnt = np.bincount(idx, minlength=n_pix).astype(np.float64)
        sc1, sc2 = np.bincount(idx, weights=ec, minlength=n_pix), np.bincount(idx, weights=ec * ec, minlength=n_pix)
        sr1, sr2 = np.bincount(idx, weights=er, minlength=n_pix), np.bincount(idx, weights=er * er, minlength=n_pix)
        rng = np.random.default_rng(seed)
        deltas = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            pick = rng.integers(0, n_pix, size=n_pix)
            w_tot = cnt[pick].sum()
            uc = np.sqrt(max(0.0, sc2[pick].sum() / w_tot - (sc1[pick].sum() / w_tot) ** 2))
            ur = np.sqrt(max(0.0, sr2[pick].sum() / w_tot - (sr1[pick].sum() / w_tot) ** 2))
            deltas[b] = uc - ur
        ci_lo, ci_hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
        return {
            "experiment": name,
            "n": dec_c["n"],
            "cal_ubrmse": dec_c["ubrmse"],
            "within_ubrmse": dec_c["within_ubrmse"],
            "between_std": dec_c["between_std"],
            "delta_ubrmse_vs_h0": float(dec_c["ubrmse"] - dec_r["ubrmse"]),
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
        }

    results: list[dict[str, Any]] = []
    all_mask = np.ones(len(df), dtype=bool)
    results.append(_score_row("H0: Locked EXP-05A + P5", all_mask, base_pred, base_pred))
    results.append(_score_row("P5 Neural-Only (cal)", all_mask, p5_pred, base_pred))

    # H1: QC hygiene
    no_tyro = ~((df["network"] == "ARM") & (df["station_id"] == "Tyro")).to_numpy()
    results.append(_score_row("H1a: Exclude ARM:Tyro (inverted)", no_tyro, base_pred, base_pred))
    no_tyro_92 = no_tyro & (~((df["network"] == "WTM") & (df["station_id"] == "92")).to_numpy())
    results.append(_score_row("H1b: Exclude ARM:Tyro + WTM:92", no_tyro_92, base_pred, base_pred))

    # H2: Tier-1 EXP-05A (restored MRMS + dead_stations) if available, else fast 23-feat LGBM
    t1_dir = Path("Outputs/Step4B/Full_Upper_exp05a_p5_tier1")
    if (t1_dir / "preds_fold_0.parquet").exists():
        if plog:
            _log_progress(plog, "  [H2] Scoring actual Tier-1 170-feat EXP-05A predictions vs clean H1a...")
        t1_df = pd.concat(
            [pd.read_parquet(t1_dir / f"preds_fold_{k}.parquet", columns=["fold", "network", "station_id", "sensor", "time_idx", "row", "col", "pred_cal"]) for k in range(5)],
            ignore_index=True,
        ).rename(columns={"pred_cal": "t1_cal"})
        m_df = df.loc[no_tyro, ["fold", "network", "station_id", "sensor", "time_idx", "row", "col"]].merge(
            t1_df, on=["fold", "network", "station_id", "sensor", "time_idx", "row", "col"], how="left"
        )
        t1_arr = np.zeros(len(df), dtype=np.float64)
        t1_arr[no_tyro] = m_df["t1_cal"].to_numpy(np.float64)
        results.append(_score_row("H2: Tier-1 170-feat EXP-05A (no Tyro)", no_tyro, t1_arr, base_pred))
    else:
        if plog:
            _log_progress(plog, "  [H2] Training 5-fold OOF LGBM with restored MRMS 6h/24h/72h + static_1km + a_unet...")
        cand_cols = [
            c for c in (
                "smap", "a_unet", "mrms_prcp_6h", "mrms_prcp_24h", "mrms_prcp_72h",
                "days_since_rain", "daymet_prcp", "VPD", "LST_Day", "DTR", "NDVI_smooth",
                "sm_rootzone", "era5_swvl1", "era5_swvl2", "s1_vv_anom", "s1_vh_anom", "optram_str",
                "clay_0_5", "sand_0_5", "ksat_0_5", "theta_sat", "twi_1km", "dem_1km",
            )
            if c in df.columns
        ]
        X_h2 = df[cand_cols].to_numpy(dtype=np.float32)
        oof_a_h2 = np.zeros(len(df), dtype=np.float64)
        for k in range(5):
            tr = folds != k
            te = folds == k
            tr_obs_pix = df.loc[tr].groupby(["row", "col"])["obs"].transform("mean").to_numpy(np.float64)
            y_tr = y_obs[tr] - tr_obs_pix
            fin = np.isfinite(y_tr)
            reg = lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.05, num_leaves=31,
                min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                n_jobs=6, random_state=seed + k, verbose=-1,
            )
            reg.fit(X_h2[tr][fin], y_tr[fin])
            oof_a_h2[te] = reg.predict(X_h2[te])
        h2_pred = mu_unet + 0.25 * a_unet + 0.75 * oof_a_h2
        results.append(_score_row("H2: Restore MRMS+Static+a_unet LGBM", all_mask, h2_pred, base_pred))

    # H3: Blend weight sweep
    mu_unet = df["mu_unet_pixel"].to_numpy(np.float64)
    a_unet = df["a_unet"].to_numpy(np.float64)
    a_lgbm = df["a_lgbm"].to_numpy(np.float64)
    for w_lgbm in (0.25, 0.50, 0.60):
        pw = mu_unet + (1.0 - w_lgbm) * a_unet + w_lgbm * a_lgbm
        results.append(_score_row(f"H3: Blend w_lgbm={w_lgbm:.2f}", all_mask, pw, base_pred))

    # H4: Negative control — OOF variance inflation / linear stretching
    oof_stretch = np.zeros(len(df), dtype=np.float64)
    for k in range(5):
        tr = folds != k
        te = folds == k
        p_tr = base_pred[tr]
        y_tr = y_obs[tr]
        ratio = float(np.std(y_tr) / max(1e-6, np.std(p_tr)))
        mu_tr = float(np.mean(p_tr))
        oof_stretch[te] = mu_tr + ratio * (base_pred[te] - mu_tr)
    results.append(_score_row("H4: OOF Variance Stretching (Neg Ctrl)", all_mask, oof_stretch, base_pred))

    return pd.DataFrame(results)


def plot_mega_error_study_suite(bundle: dict[str, Any], out_dir: str | Path) -> dict[str, Path]:
    """Generate 10 publication-grade PNG figures for the Mega Model error analysis."""
    apply_pub_style()
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    def _save_fig(fig: plt.Figure, name: str) -> None:
        p = fig_dir / name
        fig.savefig(p, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved[name] = p

    # 1. Multi-region ladder + floors + CVS
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    reg_df = pd.DataFrame(bundle["multiregion_summary"])
    x = np.arange(len(reg_df))
    w = 0.25
    axes[0].bar(x - w, reg_df["smap_ubrmse"], w, label="Raw SMAP 9km", color="#9CA3AF")
    axes[0].bar(x, reg_df["p5_ubrmse"], w, label="P5 MegaSMNet (cal)", color="#2563EB")
    axes[0].bar(x + w, reg_df["hyb_ubrmse"], w, label="EXP-05A Hybrid (cal)", color="#059669")
    for idx, row in reg_df.iterrows():
        if np.isfinite(row.get("subpixel_total_floor", np.nan)):
            axes[0].plot([idx - 0.38, idx + 0.38], [row["subpixel_total_floor"]] * 2, "r--", lw=1.8, label="1km Sub-Pixel Floor" if idx == 0 else "")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(reg_df["region"])
    axes[0].set_ylabel("ubRMSE (m³/m³)")
    axes[0].set_title("Multi-Region 5-Fold ubRMSE vs 1 km Sub-Pixel Floor")
    axes[0].legend(frameon=False, fontsize=8)

    cvs = bundle["cvs_summary"]
    cvs_labels = ["TxSON 36km CVS\n(Raw SMAP)", "TxSON 36km CVS\n(Mega+EXP05A)", "SOILSCAPE 1km CVS\n(Raw SMAP)", "SOILSCAPE 1km CVS\n(Mega+EXP05A)"]
    cvs_vals = [
        cvs["txson"].get("smap", {}).get("ubrmse", np.nan),
        cvs["txson"].get("pred_cal", {}).get("ubrmse", np.nan),
        cvs["soilscape"].get("smap", {}).get("ubrmse", np.nan),
        cvs["soilscape"].get("pred_cal", {}).get("ubrmse", np.nan),
    ]
    axes[1].bar(np.arange(4), cvs_vals, color=["#9CA3AF", "#059669", "#9CA3AF", "#059669"])
    axes[1].axhline(0.040, color="#DC2626", ls="--", lw=1.8, label="NASA SMAP Mission Target (0.040)")
    axes[1].set_xticks(np.arange(4))
    axes[1].set_xticklabels(cvs_labels, fontsize=8)
    axes[1].set_ylabel("Spatial-Mean ubRMSE (m³/m³)")
    axes[1].set_title("Core Validation Site (CVS) Spatial-Mean Skill")
    axes[1].legend(frameon=False, fontsize=8)
    _save_fig(fig, "err_01_multiregion_ladder_and_floors.png")

    # 2. Orthogonal MSE decomposition & 301-station static bias observability
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    dec = bundle["decomposition_full_upper"]
    models = ["smap", "p5_phys", "p5_cal", "hyb_cal"]
    lbls = ["Raw SMAP", "P5 (phys)", "P5 (cal)", "EXP-05A (cal)"]
    b2 = [dec[m]["bias"] ** 2 for m in models]
    bet2 = [dec[m]["between_std"] ** 2 for m in models]
    wit2 = [dec[m]["within_ubrmse"] ** 2 for m in models]
    xm = np.arange(len(models))
    axes[0].bar(xm, wit2, label="Within-Station MSE", color="#2563EB")
    axes[0].bar(xm, bet2, bottom=wit2, label="Between-Station MSE", color="#F59E0B")
    axes[0].bar(xm, b2, bottom=np.array(wit2) + np.array(bet2), label="Global Bias²", color="#DC2626")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(lbls)
    axes[0].set_ylabel("MSE (m³/m³)²")
    axes[0].set_title("Orthogonal MSE Budget (Full_Upper, N=732,969)")
    axes[0].legend(frameon=False, fontsize=8)

    obs_b = bundle["static_observability"]
    axes[1].scatter(obs_b["bias_hyb"], obs_b["oof_ridge_pred"], alpha=0.55, s=22, color="#1D4ED8")
    axes[1].axhline(0, color="gray", lw=0.8, ls="--")
    axes[1].axvline(0, color="gray", lw=0.8, ls="--")
    axes[1].set_xlabel("True Station Bias (m³/m³)")
    axes[1].set_ylabel("OOF Predicted Bias (Ridge)")
    axes[1].set_title(f"301-Station OOF Bias Predictability\nRidge R²={obs_b['oof_r2_ridge']:+.3f} | ExtraTrees R²={obs_b['oof_r2_extratrees']:+.3f}")
    _save_fig(fig, "err_02_mse_decomposition_and_static_observability.png")

    # 3. Station SSE Pareto & QC forensics
    st = bundle["station_table"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    cum_sse = np.cumsum(st["sse_hyb"].to_numpy()) / st["sse_hyb"].sum() * 100.0
    axes[0].plot(np.arange(1, len(st) + 1) / len(st) * 100.0, cum_sse, lw=2.2, color="#1E40AF")
    axes[0].plot([0, 100], [0, 100], "k--", lw=1, alpha=0.5)
    axes[0].set_xlabel("% of Stations (ranked by SSE)")
    axes[0].set_ylabel("Cumulative % of Total SSE")
    axes[0].set_title("Station SSE Concentration (Top 20 = 27.5% SSE)")

    cat_colors = {"healthy": "#64748B", "high_skill_offset_dnh": "#F59E0B", "low_temporal_skill": "#8B5CF6", "porosity_ceiling_outlier": "#EF4444", "corrupt_inverted_probe": "#DC2626"}
    for cat, g in st.groupby("category"):
        axes[1].scatter(g["bias_hyb"].abs(), g["ub_hyb"], s=26, alpha=0.75, label=f"{cat} ({len(g)})", color=cat_colors.get(cat, "#333333"))
    axes[1].set_xlabel("|Station Bias| (m³/m³)")
    axes[1].set_ylabel("Station Within ubRMSE (m³/m³)")
    axes[1].set_title("Station Error Quadrant & Outlier Forensics")
    axes[1].legend(frameon=False, fontsize=7.5)
    _save_fig(fig, "err_03_station_sse_pareto_and_qc_forensics.png")

    # 4. Network & SPCA calibration
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    net_df = pd.DataFrame(bundle["network_summary"])
    xn = np.arange(len(net_df))
    ax.bar(xn - 0.18, net_df["p5_ubrmse"], 0.36, label="P5 MegaSMNet (cal)", color="#3B82F6")
    ax.bar(xn + 0.18, net_df["hyb_ubrmse"], 0.36, label="EXP-05A Hybrid (cal)", color="#10B981")
    ax.set_xticks(xn)
    ax.set_xticklabels(net_df["network"], rotation=20)
    ax.set_ylabel("ubRMSE (m³/m³)")
    ax.set_title("7-Network Non-Regression Audit (Note ARM:Tyro Impact)")
    ax.legend(frameon=False)
    _save_fig(fig, "err_04_network_and_spca_calibration.png")

    # 5. Hydrological & modality regimes
    reg_tab = pd.DataFrame(bundle["regimes_calib_acf"]["regimes"])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    yr = np.arange(len(reg_tab))
    ax.barh(yr - 0.2, reg_tab["within_smap"], 0.25, label="Raw SMAP", color="#9CA3AF")
    ax.barh(yr, reg_tab["within_p5"], 0.25, label="P5 Neural", color="#2563EB")
    ax.barh(yr + 0.2, reg_tab["within_hyb"], 0.25, label="EXP-05A Hybrid", color="#059669")
    ax.set_yticks(yr)
    ax.set_yticklabels(reg_tab["regime"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Within-Station Anomaly RMSE (m³/m³)")
    ax.set_title("Dynamic Error Across Hydrological & Missing-Modality Regimes")
    ax.legend(frameon=False)
    _save_fig(fig, "err_05_hydrological_and_modality_regimes.png")

    # 6. Calibration illusion vs reliability
    cal = bundle["regimes_calib_acf"]["calibration"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    bo = pd.DataFrame(cal["by_obs"])
    bp = pd.DataFrame(cal["by_pred"])
    axes[0].plot(bo["bin_mid"], bo["pred_mean"], "o-", color="#DC2626", label="E[pred | obs]")
    axes[0].plot([0, 0.5], [0, 0.5], "k--", lw=1)
    axes[0].set_xlabel("Observed Soil Moisture (m³/m³)")
    axes[0].set_ylabel("Mean Prediction (m³/m³)")
    axes[0].set_title("Conditioned on Obs (Apparent Compression)")

    axes[1].plot(bp["bin_mid"], bp["target_mean"], "o-", color="#059669", label=f"E[obs | pred] (slope={cal['slope_obs_on_pred']:.3f})")
    axes[1].plot([0, 0.5], [0, 0.5], "k--", lw=1)
    axes[1].set_xlabel("Predicted Soil Moisture (m³/m³)")
    axes[1].set_ylabel("Mean Observation (m³/m³)")
    axes[1].set_title("True Inference Reliability: E[obs | pred]")
    axes[1].legend(frameon=False)
    _save_fig(fig, "err_06_calibration_illusion_vs_reliability.png")

    # 7. Residual ACF & seasonal/interannual
    acf_df = pd.DataFrame(bundle["regimes_calib_acf"]["acf"])
    yr_df = pd.DataFrame(bundle["regimes_calib_acf"]["yearly"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].plot(acf_df["lag_days"], acf_df["acf"], "o-", color="#1D4ED8", lw=2)
    axes[0].axhline(0, color="gray", ls="--", lw=0.8)
    axes[0].set_xlabel("Lag (days)")
    axes[0].set_ylabel("Within-Station Residual Autocorrelation")
    axes[0].set_title("Residual Persistence (ACF(1d)=0.910, ACF(30d)=0.356)")

    axes[1].plot(yr_df["year"], yr_df["ubrmse"], "o-", color="#059669", label="ubRMSE")
    axes[1].plot(yr_df["year"], yr_df["bias"], "s--", color="#F59E0B", label="Bias")
    axes[1].axhline(0, color="gray", ls="--", lw=0.8)
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("m³/m³")
    axes[1].set_title("Interannual Error & Bias Drift (2015–2025)")
    axes[1].legend(frameon=False)
    _save_fig(fig, "err_07_residual_acf_and_seasonal_interannual.png")

    # 8. Training curves & stem bottleneck
    tc = bundle["training_and_arch"]["training_curves"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for reg_name, col in [("Full_Upper", "#2563EB"), ("Oklahoma", "#059669"), ("TxSON", "#D97706")]:
        folds_c = tc.get(reg_name, [])
        if folds_c and folds_c[0]["val_ubrmse_curve"]:
            min_len = min(len(f["val_ubrmse_curve"]) for f in folds_c)
            mean_c = np.nanmean([f["val_ubrmse_curve"][:min_len] for f in folds_c], axis=0)
            axes[0].plot(np.arange(1, min_len + 1), mean_c, lw=2, label=reg_name, color=col)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean 5-Fold Val ubRMSE (m³/m³)")
    axes[0].set_title("MegaSMNet (P5) 5-Fold Validation Convergence")
    axes[0].legend(frameon=False)

    ab_df = pd.DataFrame(bundle["training_and_arch"]["mega_ablation"])
    if not ab_df.empty:
        ab_g = ab_df.groupby("ablation", as_index=False)["delta_ubrmse"].mean().sort_values("delta_ubrmse")
        axes[1].barh(ab_g["ablation"], ab_g["delta_ubrmse"], color="#3B82F6")
        axes[1].axvline(0, color="k", lw=0.8)
        axes[1].set_xlabel("Mean ΔubRMSE on Ablation (m³/m³)")
        axes[1].set_title("MegaSMNet Modality Ablation (Dormant 1×1 Stems)")
    _save_fig(fig, "err_08_training_curves_and_stem_bottleneck.png")

    # 9. Gate 3 & Gate 4 mass-balance tradeoff
    h_df = bundle["oof_headroom"]
    w_rows = h_df[h_df["experiment"].str.startswith("H3:") | h_df["experiment"].str.startswith("H0:") | h_df["experiment"].str.startswith("P5")]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(w_rows["experiment"], w_rows["cal_ubrmse"], "o-", color="#059669", lw=2)
    ax.set_ylabel("Full_Upper cal_ubRMSE (m³/m³)")
    ax.set_title("Blend Weight Tradeoff: Station Skill vs 9 km Mass Consistency")
    ax.tick_params(axis="x", rotation=20)
    _save_fig(fig, "err_09_gate3_gate4_mass_balance_tradeoff.png")

    # 10. OOF headroom forest plot
    fig, ax = plt.subplots(figsize=(10, 5.0))
    yh = np.arange(len(h_df))
    ax.errorbar(
        h_df["delta_ubrmse_vs_h0"], yh,
        xerr=[h_df["delta_ubrmse_vs_h0"] - h_df["ci95_lo"], h_df["ci95_hi"] - h_df["delta_ubrmse_vs_h0"]],
        fmt="o", color="#1D4ED8", ecolor="#93C5FD", elinewidth=2.5, capsize=4,
    )
    ax.axvline(0, color="#DC2626", ls="--", lw=1.2)
    ax.set_yticks(yh)
    ax.set_yticklabels(h_df["experiment"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Δcal_ubRMSE vs Locked EXP-05A + P5 (95% Pixel-Cluster CI)")
    ax.set_title("Measured 5-Fold Out-of-Fold Headroom Experiments (H0–H4)")
    _save_fig(fig, "err_10_oof_headroom_and_roadmap.png")

    return saved


def run_mega_error_study(
    out_dir: str | Path = Path("Outputs/Step4B/Full_Upper_error_study"),
    rclone_meta_dir: str | Path = Path("Outputs/Step4B/Full_Upper_error_study/rclone_meta"),
    n_boot: int = 1000,
    plot: bool = True,
    progress_log_path: str | Path = Path("/tmp/thesis_sm_progress.log"),
) -> dict[str, Any]:
    """Run the full multi-region Mega Model error analysis study and save all tables/figures."""
    t0 = time.perf_counter()
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    plog = Path(progress_log_path)
    _log_progress(plog, "=== Mega Model Error Analysis Study ===", mode="w")

    _log_progress(plog, "[1/7 | 14%] Loading Full_Upper, Oklahoma, and TxSON predictions...")
    df_fu = load_region_mega_predictions(
        "Outputs/Step4B/Full_Upper/P5_mega48_mrms_sar_swir_reg",
        "Outputs/Step4B/Full_Upper_exp05a_p5",
        compiled_dir="Data/Full_Upper/Compiled",
    )
    df_ok = load_region_mega_predictions(
        "Outputs/Step4B/colab_mega/P5_mega48_mrms_sar_swir_reg",
        "Outputs/Step4B/exp05a_p5",
        compiled_dir="Data/Oklahoma/Compiled",
    )
    df_tx = load_region_mega_predictions(
        "Outputs/Step4B/TxSON/P5_mega48_mrms_sar_swir_reg",
        "Outputs/Step4B/TxSON_exp05a_p5",
        compiled_dir="Data/TxSON/Compiled",
    )

    _log_progress(plog, "[2/7 | 28%] Computing orthogonal MSE decompositions & sub-pixel floors...")
    decomp_fu = {
        "smap": compute_orthogonal_error_decomposition(df_fu, "smap"),
        "p5_phys": compute_orthogonal_error_decomposition(df_fu, "p5_phys"),
        "p5_cal": compute_orthogonal_error_decomposition(df_fu, "p5_cal"),
        "hyb_cal": compute_orthogonal_error_decomposition(df_fu, "pred_cal"),
    }
    multiregion_summary = []
    for rname, rdf in [("Full_Upper", df_fu), ("Oklahoma", df_ok), ("TxSON", df_tx)]:
        d_s = compute_orthogonal_error_decomposition(rdf, "smap")
        d_p = compute_orthogonal_error_decomposition(rdf, "p5_cal")
        d_h = compute_orthogonal_error_decomposition(rdf, "pred_cal")
        fl = compute_subpixel_representativeness_floor(rdf)
        multiregion_summary.append(
            {
                "region": rname,
                "n_obs": d_h["n"],
                "n_stations": d_h["n_stations"],
                "smap_ubrmse": d_s["ubrmse"],
                "p5_ubrmse": d_p["ubrmse"],
                "hyb_ubrmse": d_h["ubrmse"],
                "hyb_within": d_h["within_ubrmse"],
                "hyb_between": d_h["between_std"],
                "hyb_r2": d_h["r2"],
                "subpixel_total_floor": fl["sigma_sub_total"],
                "subpixel_temporal_floor": fl["sigma_sub_temporal"],
            }
        )

    cvs_summary = {
        "txson": compute_cvs_spatial_mean_metrics(df_tx, min_probes_per_day=10),
        "soilscape": compute_cvs_spatial_mean_metrics(df_fu[df_fu["network"] == "SOILSCAPE"], min_probes_per_day=5),
    }

    _log_progress(plog, "[3/7 | 42%] Auditing 301 stations & promotion gates...")
    st_table, st_summary = audit_stations_and_promotion_gates(
        df_fu, gate_report_path="Outputs/Step4B/Full_Upper_exp05a_p5/full_promotion_gate_report.json"
    )
    st_table.to_csv(odir / "station_forensics_full_upper.csv", index=False)

    net_summary = []
    for net, g in df_fu.groupby("network"):
        net_summary.append(
            {
                "network": net,
                "n_obs": int(len(g)),
                "n_stations": int(g["station_id"].nunique()),
                "p5_ubrmse": float(np.std(g["p5_cal"] - g["obs"])),
                "hyb_ubrmse": float(np.std(g["pred_cal"] - g["obs"])),
                "hyb_bias": float(np.mean(g["pred_cal"] - g["obs"])),
            }
        )

    _log_progress(plog, "[4/7 | 57%] Evaluating 301-station static bias observability...")
    static_obs = evaluate_static_bias_observability(df_fu, "Data/Full_Upper/Compiled")
    pd.DataFrame(static_obs["spearman_static_vs_bias"]).to_csv(odir / "static_observability_301st.csv", index=False)

    _log_progress(plog, "[5/7 | 71%] Evaluating hydrological regimes, calibration & residual ACF...")
    regimes_calib_acf = evaluate_regimes_calibration_and_acf(df_fu)
    pd.DataFrame(regimes_calib_acf["regimes"]).to_csv(odir / "regime_breakdown_full_upper.csv", index=False)

    training_and_arch = summarize_training_and_architecture_bottlenecks(
        rclone_meta_dir=rclone_meta_dir,
        ok_ckpt_dir="Checkpoints/P5_mega48_mrms_sar_swir_reg",
        interp_dir="Outputs/Step4B/Full_Upper_interpretability",
        exp05a_report_path="Outputs/Step4B/Full_Upper_exp05a_p5/exp05a_report.json",
    )

    _log_progress(plog, "[6/7 | 85%] Running 5-fold OOF headroom experiments (H0-H4)...")
    oof_headroom = run_oof_headroom_experiments(df_fu, n_boot=n_boot, plog=plog)
    oof_headroom.to_csv(odir / "oof_headroom_experiments.csv", index=False)

    bundle: dict[str, Any] = {
        "multiregion_summary": multiregion_summary,
        "cvs_summary": cvs_summary,
        "decomposition_full_upper": decomp_fu,
        "station_summary": st_summary,
        "station_table": st_table,
        "network_summary": net_summary,
        "static_observability": static_obs,
        "regimes_calib_acf": regimes_calib_acf,
        "training_and_arch": training_and_arch,
        "oof_headroom": oof_headroom,
    }

    figures: dict[str, str] = {}
    if plot:
        _log_progress(plog, "[7/7 | 95%] Generating 10 publication figures...")
        figs = plot_mega_error_study_suite(bundle, odir)
        figures = {k: str(v) for k, v in figs.items()}

    json_summary = {
        "multiregion_summary": multiregion_summary,
        "cvs_summary": cvs_summary,
        "decomposition_full_upper": decomp_fu,
        "station_summary": st_summary,
        "network_summary": net_summary,
        "static_observability": {k: v for k, v in static_obs.items() if k not in ("oof_ridge_pred", "bias_hyb")},
        "regimes_calib_acf": regimes_calib_acf,
        "omitted_in_exp05a": training_and_arch["omitted_in_exp05a"],
        "oof_headroom": oof_headroom.to_dict(orient="records"),
        "figures": figures,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (odir / "mega_error_study_summary.json").write_text(json.dumps(json_summary, indent=2), encoding="utf-8")
    _log_progress(plog, f"DONE Mega Model Error Analysis Study in {json_summary['elapsed_sec']:.1f}s -> {odir}")
    return json_summary
