"""Native exact TreeSHAP interpretability for EXP-05A anomaly-stacking LightGBM."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd


def classify_feature_family(name: str) -> str:
    """Map an EXP-05A or MegaSMNet feature name to a physical thesis modality."""
    lo = str(name).lower()
    if lo.endswith("_z"):
        lo = lo[:-2]
    for suffix in ("_pxanom", "_ewm3", "_ewm7", "_ewm14", "_ewm30", "_ewm60", "_ewm90"):
        if lo.endswith(suffix):
            lo = lo[: -len(suffix)]
            break

    if lo in ("smap", "sm_surface", "dsmap_1d"):
        return "SMAP L4"
    if "mrms" in lo:
        return "MRMS Precip"
    if lo.startswith("s1_"):
        return "Sentinel-1 SAR"
    if any(k in lo for k in ("optram", "ndmi", "nmdi", "swir")):
        return "SWIR Optical"
    if lo in ("prcp", "prcp_lag1", "api_7d", "api_14d", "api_30d", "apei", "days_since_rain"):
        return "Daymet Precip/API"
    if lo in ("vpd", "vpd_3d_mean", "srad", "tmax"):
        return "Daymet Meteo"
    if lo in ("lst_day", "lst_night", "dtr", "lst_imputed_mask"):
        return "MODIS LST/DTR"
    if lo in ("ndvi_smooth", "evi_smooth"):
        return "Optical Veg (NDVI/EVI)"
    if any(k in lo for k in ("era5", "sm_rootzone", "sm_profile", "smap_et_flux", "smap_lai", "soil_temp_l1", "lh_flux", "sh_flux")):
        return "ERA5/SMAP Fluxes"
    if lo in ("sin_doy", "cos_doy"):
        return "Season (DOY)"
    if any(k in lo for k in ("dem", "slope", "twi", "sand", "clay", "bd_0_5", "ksat", "theta_sat", "water_mask")):
        return "Static Soil/Topo"
    return "Other"


def classify_repr_type(name: str) -> str:
    """Classify feature temporal/spatial representation: raw, pxanom, or ewm_Xd."""
    lo = str(name).lower()
    for span in (3, 7, 14, 30, 60, 90):
        if lo.endswith(f"_ewm{span}"):
            return f"ewm_{span}d"
    if lo.endswith("_pxanom"):
        return "pxanom"
    return "raw"


def _log_progress(plog: Path, msg: str, mode: str = "a") -> None:
    try:
        with plog.open(mode, encoding="utf-8") as fh:
            fh.write(msg + "\n")
            fh.flush()
    except OSError:
        pass


def _season_series(dates: pd.Series) -> pd.Series:
    months = pd.to_datetime(dates).dt.month
    out = np.full(len(months), "SON", dtype=object)
    m_arr = months.to_numpy()
    out[np.isin(m_arr, (12, 1, 2))] = "DJF"
    out[np.isin(m_arr, (3, 4, 5))] = "MAM"
    out[np.isin(m_arr, (6, 7, 8))] = "JJA"
    return pd.Series(out, index=dates.index)


def _tercile_labels(vals: np.ndarray, labels: tuple[str, str, str]) -> np.ndarray:
    out = np.full(len(vals), "Unknown", dtype=object)
    fin = np.isfinite(vals)
    if fin.sum() < 10:
        return out
    q33, q67 = np.nanpercentile(vals[fin], [33.333, 66.667])
    if q33 >= q67:
        out[fin] = labels[1]
        return out
    out[fin & (vals <= q33)] = labels[0]
    out[fin & (vals > q33) & (vals <= q67)] = labels[1]
    out[fin & (vals > q67)] = labels[2]
    return out


def _rain_state_labels(df: pd.DataFrame) -> np.ndarray:
    out = np.full(len(df), "Transition", dtype=object)
    if "mrms_prcp_24h" in df.columns:
        prcp = df["mrms_prcp_24h"].to_numpy(np.float64)
        if "daymet_prcp" in df.columns:
            prcp = np.where(np.isfinite(prcp), prcp, df["daymet_prcp"].to_numpy(np.float64))
    elif "daymet_prcp" in df.columns:
        prcp = df["daymet_prcp"].to_numpy(np.float64)
    elif "prcp" in df.columns:
        prcp = df["prcp"].to_numpy(np.float64)
    else:
        prcp = np.zeros(len(df), dtype=np.float64)

    dsr = df["days_since_rain"].to_numpy(np.float64) if "days_since_rain" in df.columns else np.full(len(df), np.nan)
    is_rain = np.isfinite(prcp) & (prcp >= 2.0)
    is_dry = (~is_rain) & np.isfinite(dsr) & (dsr >= 7.0)
    out[is_rain] = "Rain (>=2mm)"
    out[is_dry] = "Drydown (>=7d)"
    return out


def run_exp05a_interpretability(
    exp05a_dir: str | Path,
    out_dir: str | Path,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    max_rows_per_fold: int | None = None,
    beeswarm_n: int = 10000,
    seed: int = 42,
    n_jobs: int = -1,
    progress_log_path: str | Path = Path("/tmp/thesis_sm_progress.log"),
    verbose: bool = True,
) -> dict[str, Any]:
    """Compute exact 5-fold OOF TreeSHAP attributions for EXP-05A LightGBM."""
    t0 = time.perf_counter()
    edir = Path(exp05a_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    plog = Path(progress_log_path)

    report = json.loads((edir / "exp05a_report.json").read_text(encoding="utf-8"))
    feature_cols: list[str] = list(report["feature_cols"])
    chosen_weights: dict[int, float] = {int(k): float(v) for k, v in report["chosen_weights"].items()}
    n_feat = len(feature_cols)
    fold_list = [int(f) for f in folds]

    families = [classify_feature_family(c) for c in feature_cols]
    repr_types = [classify_repr_type(c) for c in feature_cols]
    uniq_families = sorted(set(families))
    uniq_reprs = sorted(set(repr_types))
    fam_to_idx = {fam: [i for i, f in enumerate(families) if f == fam] for fam in uniq_families}
    rep_to_idx = {rep: [i for i, r in enumerate(repr_types) if r == rep] for rep in uniq_reprs}

    _log_progress(
        plog,
        f"=== EXP-05A TreeSHAP START | dir={edir} | folds={fold_list} | n_features={n_feat} ===",
        mode="w",
    )
    if verbose:
        print(f"EXP-05A TreeSHAP: {len(fold_list)} folds, {n_feat} features -> {odir}", flush=True)

    # Streaming accumulators across all folds
    total_rows = 0
    sum_abs_raw = np.zeros(n_feat, dtype=np.float64)
    sum_abs_cen = np.zeros(n_feat, dtype=np.float64)
    sum_abs_hyb = np.zeros(n_feat, dtype=np.float64)
    sum_sgn_hyb = np.zeros(n_feat, dtype=np.float64)
    sum_sq_hyb = np.zeros(n_feat, dtype=np.float64)
    # For Pearson corr(X, shap_hyb)
    cnt_x = np.zeros(n_feat, dtype=np.float64)
    sum_x = np.zeros(n_feat, dtype=np.float64)
    sum_x2 = np.zeros(n_feat, dtype=np.float64)
    sum_xs = np.zeros(n_feat, dtype=np.float64)
    sum_s_fin = np.zeros(n_feat, dtype=np.float64)
    sum_s2_fin = np.zeros(n_feat, dtype=np.float64)

    gain_acc = np.zeros(n_feat, dtype=np.float64)
    split_acc = np.zeros(n_feat, dtype=np.float64)
    fold_feat_abs = np.zeros((len(fold_list), n_feat), dtype=np.float64)

    family_fold_rows: list[dict[str, Any]] = []
    repr_sum_coalition = {r: 0.0 for r in uniq_reprs}
    repr_sum_feat_abs = {r: 0.0 for r in uniq_reprs}

    # Regime accumulators: (dim, regime_val, family) -> [sum_coalition_abs, n_rows]
    regime_acc: dict[tuple[str, str, str], list[float]] = {}
    max_add_err = 0.0
    rng = np.random.default_rng(seed)
    per_fold_bee = max(1, int(beeswarm_n) // max(1, len(fold_list)))
    bee_chunks: list[pd.DataFrame] = []

    for f_pos, k in enumerate(fold_list):
        t_f0 = time.perf_counter()
        booster = lgb.Booster(model_file=str(edir / f"lgbm_fold_{k}.txt"))
        if booster.num_feature() != n_feat:
            raise ValueError(f"Fold {k} booster has {booster.num_feature()} features, expected {n_feat}")

        df_k = pd.read_parquet(edir / f"preds_fold_{k}.parquet")
        missing = [c for c in feature_cols if c not in df_k.columns]
        if missing:
            raise KeyError(f"Fold {k} parquet missing {len(missing)} features, e.g. {missing[:5]}")

        if max_rows_per_fold is not None and len(df_k) > int(max_rows_per_fold):
            idx_sub = np.sort(rng.choice(len(df_k), size=int(max_rows_per_fold), replace=False))
            df_k = df_k.iloc[idx_sub].reset_index(drop=True)

        n_k = len(df_k)
        X_k = df_k[feature_cols].to_numpy(dtype=np.float32)
        contrib = booster.predict(X_k, pred_contrib=True, num_threads=n_jobs)
        raw_pred = booster.predict(X_k, num_threads=n_jobs)
        add_err = float(np.max(np.abs(contrib.sum(axis=1) - raw_pred)))
        max_add_err = max(max_add_err, add_err)
        if add_err > 1e-3:
            raise RuntimeError(f"Fold {k} TreeSHAP additivity check failed: max_err={add_err:.6e}")

        shap_raw = contrib[:, :n_feat].astype(np.float64, copy=False)
        pix_keys = df_k["row"].astype(str) + "_" + df_k["col"].astype(str)
        pix_means = pd.DataFrame(shap_raw).groupby(pix_keys.to_numpy(), sort=False).transform("mean").to_numpy(np.float64)
        shap_cen = shap_raw - pix_means
        w_k = chosen_weights.get(k, 0.75)
        shap_hyb = w_k * shap_cen

        total_rows += n_k
        abs_raw_k = np.abs(shap_raw).sum(axis=0)
        abs_cen_k = np.abs(shap_cen).sum(axis=0)
        abs_hyb_k = np.abs(shap_hyb).sum(axis=0)
        sum_abs_raw += abs_raw_k
        sum_abs_cen += abs_cen_k
        sum_abs_hyb += abs_hyb_k
        sum_sgn_hyb += shap_hyb.sum(axis=0)
        sum_sq_hyb += (shap_hyb * shap_hyb).sum(axis=0)
        fold_feat_abs[f_pos] = abs_hyb_k / max(1, n_k)

        fin_m = np.isfinite(X_k)
        X_clean = np.where(fin_m, X_k.astype(np.float64), 0.0)
        s_clean = np.where(fin_m, shap_hyb, 0.0)
        cnt_x += fin_m.sum(axis=0)
        sum_x += X_clean.sum(axis=0)
        sum_x2 += (X_clean * X_clean).sum(axis=0)
        sum_xs += (X_clean * s_clean).sum(axis=0)
        sum_s_fin += s_clean.sum(axis=0)
        sum_s2_fin += (s_clean * s_clean).sum(axis=0)

        gain_acc += np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64) / len(fold_list)
        split_acc += np.asarray(booster.feature_importance(importance_type="split"), dtype=np.float64) / len(fold_list)

        # Family coalition & sum-of-abs
        fam_coal_mat = np.zeros((n_k, len(uniq_families)), dtype=np.float64)
        fam_sum_abs = np.zeros(len(uniq_families), dtype=np.float64)
        for fi, fam in enumerate(uniq_families):
            cols_idx = fam_to_idx[fam]
            fam_coal_mat[:, fi] = shap_hyb[:, cols_idx].sum(axis=1)
            fam_sum_abs[fi] = float(abs_hyb_k[cols_idx].sum())
        fam_coal_abs = np.abs(fam_coal_mat).sum(axis=0)
        tot_coal = float(fam_coal_abs.sum()) + 1e-12
        for fi, fam in enumerate(uniq_families):
            family_fold_rows.append(
                {
                    "fold": k,
                    "family": fam,
                    "n_rows": n_k,
                    "coalition_mean_abs": float(fam_coal_abs[fi] / n_k),
                    "coalition_share_pct": float(100.0 * fam_coal_abs[fi] / tot_coal),
                    "sum_feature_mean_abs": float(fam_sum_abs[fi] / n_k),
                }
            )

        for rep in uniq_reprs:
            cols_idx = rep_to_idx[rep]
            repr_sum_coalition[rep] += float(np.abs(shap_hyb[:, cols_idx].sum(axis=1)).sum())
            repr_sum_feat_abs[rep] += float(abs_hyb_k[cols_idx].sum())

        # Regime stratification
        obs_arr = df_k["obs"].to_numpy(np.float64) if "obs" in df_k.columns else np.full(n_k, np.nan)
        clay_arr = df_k["clay_0_5"].to_numpy(np.float64) if "clay_0_5" in df_k.columns else np.full(n_k, np.nan)
        regimes: dict[str, np.ndarray] = {
            "season": _season_series(df_k["date"]).to_numpy() if "date" in df_k.columns else np.full(n_k, "Unknown"),
            "wetness": _tercile_labels(obs_arr, ("Dry", "Normal", "Wet")),
            "rain_state": _rain_state_labels(df_k),
            "clay_tercile": _tercile_labels(clay_arr, ("Low Clay", "Mid Clay", "High Clay")),
            "network": df_k["network"].astype(str).to_numpy() if "network" in df_k.columns else np.full(n_k, "Unknown"),
        }
        for dim_name, labels_arr in regimes.items():
            for reg_val in np.unique(labels_arr):
                mask = labels_arr == reg_val
                cnt_r = int(mask.sum())
                if cnt_r == 0:
                    continue
                coal_sums = np.abs(fam_coal_mat[mask]).sum(axis=0)
                for fi, fam in enumerate(uniq_families):
                    key = (dim_name, str(reg_val), fam)
                    if key not in regime_acc:
                        regime_acc[key] = [0.0, 0.0]
                    regime_acc[key][0] += float(coal_sums[fi])
                    regime_acc[key][1] += float(cnt_r)

        # Subsample for beeswarm/dependence
        take_n = min(per_fold_bee, n_k)
        b_idx = np.sort(rng.choice(n_k, size=take_n, replace=False))
        meta_cols = [c for c in ("date", "fold", "network", "obs", "pred_cal", "clay_0_5", "mrms_prcp_24h") if c in df_k.columns]
        b_df = df_k.iloc[b_idx][meta_cols].reset_index(drop=True)
        b_df.attrs["shap_hyb"] = shap_hyb[b_idx]
        b_df.attrs["X_sub"] = X_k[b_idx]
        bee_chunks.append(b_df)

        dt_f = time.perf_counter() - t_f0
        rate = n_k / max(dt_f, 1e-6)
        pct = 100.0 * (f_pos + 1) / len(fold_list)
        _log_progress(
            plog,
            f"[{f_pos + 1}/{len(fold_list)} | {pct:5.1f}%] fold={k} rows={n_k:,} | "
            f"{rate:,.0f} rows/s | max_add_err={add_err:.2e} | {dt_f:.1f}s",
        )

    # Finalize global per-feature table
    denom = max(1, total_rows)
    mean_abs_raw = sum_abs_raw / denom
    mean_abs_cen = sum_abs_cen / denom
    mean_abs_hyb = sum_abs_hyb / denom
    mean_sgn_hyb = sum_sgn_hyb / denom
    var_hyb = np.maximum(0.0, sum_sq_hyb / denom - mean_sgn_hyb * mean_sgn_hyb)
    std_hyb = np.sqrt(var_hyb)
    fold_std = fold_feat_abs.std(axis=0)

    # Pearson corr(X, shap_hyb)
    mx = np.where(cnt_x > 1, sum_x / np.maximum(cnt_x, 1.0), 0.0)
    ms = np.where(cnt_x > 1, sum_s_fin / np.maximum(cnt_x, 1.0), 0.0)
    vx = np.maximum(0.0, sum_x2 - cnt_x * mx * mx)
    vs = np.maximum(0.0, sum_s2_fin - cnt_x * ms * ms)
    cov = sum_xs - cnt_x * mx * ms
    den_c = np.sqrt(vx * vs)
    corr = np.where((cnt_x > 2) & (den_c > 1e-12), cov / np.maximum(den_c, 1e-12), 0.0)

    feat_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "family": families,
            "repr_type": repr_types,
            "mean_abs_shap_hybrid": mean_abs_hyb,
            "mean_abs_shap_centered": mean_abs_cen,
            "mean_abs_shap_raw": mean_abs_raw,
            "mean_signed_shap_hybrid": mean_sgn_hyb,
            "std_shap_hybrid": std_hyb,
            "fold_std_abs_shap": fold_std,
            "shap_x_corr": corr,
            "lgbm_gain": gain_acc,
            "lgbm_split": split_acc,
        }
    ).sort_values("mean_abs_shap_hybrid", ascending=False, ignore_index=True)
    feat_df["rank"] = np.arange(1, len(feat_df) + 1)
    feat_df.to_csv(odir / "feature_shap_global.csv", index=False)

    # Save family & repr tables
    fam_fold_df = pd.DataFrame(family_fold_rows)
    fam_fold_df.to_csv(odir / "family_shap_by_fold.csv", index=False)

    tot_rep_coal = sum(repr_sum_coalition.values()) + 1e-12
    repr_df = pd.DataFrame(
        [
            {
                "repr_type": rep,
                "n_features": len(rep_to_idx[rep]),
                "coalition_mean_abs": repr_sum_coalition[rep] / denom,
                "coalition_share_pct": 100.0 * repr_sum_coalition[rep] / tot_rep_coal,
                "sum_feature_mean_abs": repr_sum_feat_abs[rep] / denom,
            }
            for rep in uniq_reprs
        ]
    ).sort_values("coalition_mean_abs", ascending=False, ignore_index=True)
    repr_df.to_csv(odir / "repr_type_shap.csv", index=False)

    reg_rows: list[dict[str, Any]] = []
    for (dim_name, reg_val, fam), (s_abs, n_r) in regime_acc.items():
        reg_rows.append(
            {
                "dimension": dim_name,
                "regime": reg_val,
                "family": fam,
                "n_rows": int(n_r),
                "coalition_mean_abs": float(s_abs / max(1.0, n_r)),
            }
        )
    reg_df = pd.DataFrame(reg_rows)
    if not reg_df.empty:
        grp_tot = reg_df.groupby(["dimension", "regime"])["coalition_mean_abs"].transform("sum").clip(lower=1e-12)
        reg_df["coalition_share_pct"] = 100.0 * reg_df["coalition_mean_abs"] / grp_tot
    reg_df.to_csv(odir / "family_shap_by_regime.csv", index=False)

    # Save beeswarm sample with top 30 features
    top30_cols = feat_df["feature"].head(30).tolist()
    top30_idx = [feature_cols.index(c) for c in top30_cols]
    bee_out_parts: list[pd.DataFrame] = []
    for b_df in bee_chunks:
        s_sub = b_df.attrs["shap_hyb"]
        x_sub = b_df.attrs["X_sub"]
        extra_cols: dict[str, np.ndarray] = {}
        for c_name, j in zip(top30_cols, top30_idx):
            extra_cols[f"x__{c_name}"] = x_sub[:, j]
            extra_cols[f"shap__{c_name}"] = s_sub[:, j]
        bee_out_parts.append(pd.concat([b_df, pd.DataFrame(extra_cols)], axis=1))
    pd.concat(bee_out_parts, ignore_index=True).to_parquet(odir / "beeswarm_sample.parquet", index=False)

    fam_agg = (
        fam_fold_df.groupby("family", as_index=False)
        .agg(
            coalition_mean_abs=("coalition_mean_abs", "mean"),
            coalition_share_pct=("coalition_share_pct", "mean"),
            coalition_share_std=("coalition_share_pct", "std"),
        )
        .sort_values("coalition_mean_abs", ascending=False, ignore_index=True)
    )
    elapsed = time.perf_counter() - t0
    summary = {
        "exp05a_dir": str(edir),
        "out_dir": str(odir),
        "folds": fold_list,
        "total_rows": int(total_rows),
        "n_features": int(n_feat),
        "max_abs_additivity_err": float(max_add_err),
        "chosen_weights": chosen_weights,
        "top_10_features": feat_df[["rank", "feature", "family", "repr_type", "mean_abs_shap_hybrid", "shap_x_corr"]].head(10).to_dict(orient="records"),
        "family_ranking": fam_agg.to_dict(orient="records"),
        "repr_ranking": repr_df.to_dict(orient="records"),
        "elapsed_sec": float(elapsed),
    }
    (odir / "exp05a_shap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _log_progress(plog, f"DONE EXP-05A TreeSHAP | rows={total_rows:,} | max_add_err={max_add_err:.2e} | {elapsed:.1f}s")
    return summary
