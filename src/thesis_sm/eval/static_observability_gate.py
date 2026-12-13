"""EXP-06-0: Static Observability Gate (leave-fold-out ExtraTrees + Spearman BH-FDR)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted FDR q-values in original order."""
    p = np.asarray(p_values, dtype=np.float64)
    n = p.size
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    out = np.empty_like(q_ranked)
    out[order] = q_ranked
    return out


def _compute_station_targets(df_preds: pd.DataFrame) -> pd.DataFrame:
    """Compute per-station bias, within-station NRMSE, and do-no-harm MSE gap."""
    df = df_preds.copy()
    if "sta" not in df.columns:
        df["sta"] = df["network"].astype(str) + ":" + df["station_id"].astype(str)
    df["err"] = df["pred_cal"] - df["obs"]
    df["sq_pred"] = df["err"] ** 2
    df["sq_smap"] = (df["smap"] - df["obs"]) ** 2
    df["err_within"] = df["err"] - df.groupby("sta")["err"].transform("mean")
    df["sq_within"] = df["err_within"] ** 2

    grp = df.groupby("sta", as_index=False).agg(
        fold=("fold", "first"),
        row=("row", "first"),
        col=("col", "first"),
        obs_std=("obs", "std"),
        station_bias=("err", "mean"),
        mse_within=("sq_within", "mean"),
        mse_pred=("sq_pred", "mean"),
        mse_smap=("sq_smap", "mean"),
    )
    grp["nrmse_within"] = np.sqrt(grp["mse_within"]) / np.maximum(grp["obs_std"].fillna(0.05), 1e-4)
    grp["do_no_harm_gap"] = grp["mse_pred"] - grp["mse_smap"]
    return grp


def run_static_observability_gate(
    preds_dir: str | Path,
    candidate_rasters: dict[str, np.ndarray],
    out_path: str | Path = Path("Outputs/Step4B/diagnostics/exp06_0_static_gate.json"),
    fdr_alpha: float = 0.05,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run EXP-06-0 static observability gate across 3 per-station error targets."""
    pdir = Path(preds_dir)
    parquets = sorted(pdir.glob("preds_fold_*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No preds_fold_*.parquet found in {pdir}")
    df_preds = pd.concat([pd.read_parquet(p) for p in parquets], ignore_index=True)
    df_sta = _compute_station_targets(df_preds)

    rows = df_sta["row"].to_numpy(np.int64)
    cols = df_sta["col"].to_numpy(np.int64)
    feat_names = list(candidate_rasters.keys())
    X = np.column_stack([np.asarray(candidate_rasters[k], dtype=np.float64)[rows, cols] for k in feat_names])
    # Impute rare NaNs at station coordinates with training-median safely per column
    for j in range(X.shape[1]):
        fin = np.isfinite(X[:, j])
        med = float(np.median(X[fin, j])) if np.any(fin) else 0.0
        X[~fin, j] = med

    targets = ("station_bias", "nrmse_within", "do_no_harm_gap")
    folds = df_sta["fold"].to_numpy(np.int64)

    spearman_records: list[dict[str, Any]] = []
    et_r2: dict[str, float] = {}
    for t_name in targets:
        y = df_sta[t_name].to_numpy(np.float64)
        # Leave-fold-out ExtraTrees R2
        oof = np.full_like(y, np.nan)
        for k in range(int(n_folds)):
            tr = (folds != k) & np.isfinite(y)
            te = (folds == k) & np.isfinite(y)
            if np.sum(tr) >= 5 and np.sum(te) >= 1:
                reg = ExtraTreesRegressor(n_estimators=100, random_state=seed + k, n_jobs=1)
                reg.fit(X[tr], y[tr])
                oof[te] = reg.predict(X[te])
        valid_oof = np.isfinite(oof) & np.isfinite(y)
        if np.sum(valid_oof) >= 3 and np.var(y[valid_oof]) > 1e-12:
            ss_res = float(np.sum((y[valid_oof] - oof[valid_oof]) ** 2))
            ss_tot = float(np.sum((y[valid_oof] - np.mean(y[valid_oof])) ** 2))
            et_r2[t_name] = 1.0 - ss_res / max(ss_tot, 1e-12)
        else:
            et_r2[t_name] = 0.0

        for j, fname in enumerate(feat_names):
            res = spearmanr(X[:, j], y, nan_policy="omit")
            rho = float(res.statistic) if np.isfinite(res.statistic) else 0.0
            pval = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
            spearman_records.append(
                {
                    "feature": fname,
                    "target": t_name,
                    "spearman_r": rho,
                    "p_value": pval,
                }
            )

    q_vals = benjamini_hochberg([r["p_value"] for r in spearman_records])
    passing: set[str] = set()
    for rec, qv in zip(spearman_records, q_vals):
        rec["q_value"] = float(qv)
        rec["passes_fdr"] = bool(qv < fdr_alpha)
        if rec["passes_fdr"]:
            passing.add(rec["feature"])

    report: dict[str, Any] = {
        "n_stations": int(len(df_sta)),
        "fdr_alpha": float(fdr_alpha),
        "extratrees_oof_r2": et_r2,
        "passing_channels": sorted(passing),
        "feature_tests": spearman_records,
    }
    _atomic_write_json(Path(out_path), report)
    return report
