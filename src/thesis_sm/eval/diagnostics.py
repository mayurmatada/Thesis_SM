"""Stratified Step 4B evaluation diagnostics, promotion-gate checks, and run manifests."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from thesis_sm.eval.metrics import (
    compute_core_metrics,
    compute_psd1,
    compute_psd2,
)

SMAP_OUTAGE_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2019-06-19", "2019-07-23"),
    ("2022-08-06", "2022-09-20"),
)

UNTOUCHED_FOLDS_EXP00: tuple[int, ...] = (0, 2, 3, 4)
PRIMARY_NETWORKS: tuple[str, ...] = ("Mesonet", "ARM", "USCRN", "SOILSCAPE")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _to_pandas(df: Any) -> pd.DataFrame:
    if isinstance(df, pd.DataFrame):
        return df.copy()
    if hasattr(df, "to_pandas"):
        return df.to_pandas()
    return pd.DataFrame(df)


def tag_smap_outage(dates: Sequence[Any] | pd.Series) -> np.ndarray:
    """Return boolean mask `True` for dates inside SMAP brightness-temperature outage windows."""
    d_ser = pd.to_datetime(pd.Series(dates)).dt.strftime("%Y-%m-%d")
    outage = np.zeros(len(d_ser), dtype=bool)
    vals = d_ser.to_numpy()
    for start_s, end_s in SMAP_OUTAGE_WINDOWS:
        outage |= (vals >= start_s) & (vals <= end_s)
    return outage


def tag_season(dates: Sequence[Any] | pd.Series) -> np.ndarray:
    """Return `'winter'` for DJF (months 12, 1, 2) and `'warm'` otherwise."""
    months = pd.to_datetime(pd.Series(dates)).dt.month.to_numpy()
    return np.where(np.isin(months, [12, 1, 2]), "winter", "warm")


def tag_rain_regime(df: pd.DataFrame) -> np.ndarray:
    """Classify rows into event-aligned rain / dry-down regimes using MRMS (or Daymet fallback)."""
    n = len(df)
    out = np.full(n, "unknown", dtype=object)
    has_mrms = all(c in df.columns for c in ("mrms_prcp_6h", "mrms_prcp_24h", "mrms_prcp_72h"))
    if has_mrms:
        p6 = df["mrms_prcp_6h"].to_numpy(dtype=np.float64)
        p24 = df["mrms_prcp_24h"].to_numpy(dtype=np.float64)
        p72 = df["mrms_prcp_72h"].to_numpy(dtype=np.float64)
        fin = np.isfinite(p6) & np.isfinite(p24) & np.isfinite(p72)
        m_act = fin & (p6 >= 1.0)
        m_rec = fin & (~m_act) & (p24 >= 2.0)
        m_ear = fin & (~m_act) & (~m_rec) & (p72 >= 2.0)
        m_dry = fin & (~m_act) & (~m_rec) & (~m_ear)
        out[m_act] = "active_rain_6h"
        out[m_rec] = "recent_rain_24h"
        out[m_ear] = "early_drydown_72h"
        out[m_dry] = "extended_dry"
        return out

    if "days_since_rain" in df.columns:
        dsr = df["days_since_rain"].to_numpy(dtype=np.float64)
        fin = np.isfinite(dsr)
        out[fin & (dsr < 0.5)] = "recent_rain_24h"
        out[fin & (dsr >= 0.5) & (dsr <= 3.0)] = "early_drydown_72h"
        out[fin & (dsr > 3.0)] = "extended_dry"
    return out


def tag_clay_bins(
    clay_pct: Sequence[float] | np.ndarray | pd.Series,
    edges: tuple[float, float] = (15.0, 22.0),
) -> np.ndarray:
    """Classify POLARIS clay percentage into low/mid/high texture bins."""
    arr = np.asarray(clay_pct, dtype=np.float64)
    lo, hi = float(edges[0]), float(edges[1])
    out = np.full(arr.shape, "unknown", dtype=object)
    fin = np.isfinite(arr)
    out[fin & (arr < lo)] = f"low (<{lo:g}%)"
    out[fin & (arr >= lo) & (arr < hi)] = f"mid ({lo:g}-{hi:g}%)"
    out[fin & (arr >= hi)] = f"high (>={hi:g}%)"
    return out


def _aggregate_fold_stats(by_fold: dict[str, dict[str, Any]], fold_ids: Sequence[int]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for metric in ("ubrmse", "rmse", "bias", "r", "r_sq", "r2", "mae"):
        vals = [
            float(by_fold[f"fold_{k}"][metric])
            for k in fold_ids
            if f"fold_{k}" in by_fold and metric in by_fold[f"fold_{k}"] and np.isfinite(by_fold[f"fold_{k}"][metric])
        ]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            stats[metric] = {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=0)), "n_folds": len(vals)}
        else:
            stats[metric] = {"mean": float("nan"), "std": float("nan"), "n_folds": 0}
    return stats


def _summarize_station_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_stations": 0}
    out: dict[str, Any] = {"n_stations": len(rows)}
    for metric in ("ubrmse", "rmse", "bias", "r", "r_sq", "r2_anom"):
        vals = np.array([float(row[metric]) for row in rows if metric in row and np.isfinite(row[metric])], dtype=np.float64)
        if vals.size > 0:
            out[f"mean_{metric}"] = float(np.mean(vals))
            out[f"median_{metric}"] = float(np.median(vals))
        else:
            out[f"mean_{metric}"] = float("nan")
            out[f"median_{metric}"] = float("nan")
    return out


def evaluate_predictions_table(
    df: Any,
    pred_col: str = "pred",
    obs_col: str = "obs",
    coarse_col: str = "smap",
    untouched_folds: Sequence[int] = UNTOUCHED_FOLDS_EXP00,
    fast_eval: bool = False,
) -> dict[str, Any]:
    """Compute complete Step 4B core, fold, network, PSD1/PSD2, and stratified breakdowns."""
    pdf = _to_pandas(df)
    if pdf.empty:
        return {"overall": compute_core_metrics(np.empty(0), np.empty(0)), "by_fold": {}, "by_network": {}}

    pred = pdf[pred_col].to_numpy(dtype=np.float64)
    obs = pdf[obs_col].to_numpy(dtype=np.float64)
    report: dict[str, Any] = {
        "overall": compute_core_metrics(pred, obs),
    }

    if (not fast_eval) and "fold" in pdf.columns:
        by_fold: dict[str, dict[str, Any]] = {}
        fold_vals = sorted(int(v) for v in pdf["fold"].dropna().unique())
        for f in fold_vals:
            m = pdf["fold"].to_numpy() == f
            by_fold[f"fold_{f}"] = compute_core_metrics(pred[m], obs[m])
        report["by_fold"] = by_fold
        report["fold_mean_std"] = _aggregate_fold_stats(by_fold, fold_vals)
        report["untouched_4fold_mean_std"] = _aggregate_fold_stats(by_fold, untouched_folds)

    if (not fast_eval) and "network" in pdf.columns:
        by_network: dict[str, dict[str, Any]] = {}
        for net, grp in pdf.groupby("network", sort=True):
            by_network[str(net)] = compute_core_metrics(grp[pred_col].to_numpy(), grp[obs_col].to_numpy())
        report["by_network"] = by_network

    if "station_id" in pdf.columns:
        by_station: list[dict[str, Any]] = []
        grp_cols = ["network", "station_id"] if "network" in pdf.columns else ["station_id"]
        for key, grp in pdf.groupby(grp_cols, sort=True):
            p_st = grp[pred_col].to_numpy(dtype=np.float64)
            y_st = grp[obs_col].to_numpy(dtype=np.float64)
            ok_st = np.isfinite(p_st) & np.isfinite(y_st)
            st_core = compute_core_metrics(p_st, y_st)
            if int(ok_st.sum()) >= 2:
                pa = p_st[ok_st] - np.mean(p_st[ok_st])
                ya = y_st[ok_st] - np.mean(y_st[ok_st])
                sst_a = float(np.sum(ya * ya))
                sse_a = float(np.sum((pa - ya) * (pa - ya)))
                r2_anom = float(1.0 - sse_a / sst_a) if sst_a > 1e-12 else (1.0 if sse_a <= 1e-12 else float("nan"))
            else:
                r2_anom = float("nan")
            entry: dict[str, Any] = {
                "station_id": str(key[1] if isinstance(key, tuple) else key),
                "fold": int(grp["fold"].iloc[0]) if "fold" in grp.columns else -1,
                **st_core,
                "r2_anom": r2_anom,
            }
            if isinstance(key, tuple):
                entry["network"] = str(key[0])
            by_station.append(entry)
        report["by_station"] = by_station

        eligible_st = [row for row in by_station if int(row.get("n", 0)) >= 20]
        non_soilscape = [row for row in eligible_st if row.get("network") != "SOILSCAPE"]
        st_by_net: dict[str, Any] = {}
        if "network" in pdf.columns:
            for net_name in sorted({str(r.get("network")) for r in eligible_st if r.get("network") is not None}):
                st_by_net[net_name] = _summarize_station_rows([r for r in eligible_st if r.get("network") == net_name])
        report["station_summary"] = {
            "overall": _summarize_station_rows(eligible_st),
            "non_soilscape": _summarize_station_rows(non_soilscape),
            "by_network": st_by_net,
        }

    if fast_eval:
        return report

    report["psd1"] = compute_psd1(pdf, pred_col=pred_col, obs_col=obs_col, coarse_col=coarse_col)
    report["psd2"] = compute_psd2(pdf, pred_col=pred_col, obs_col=obs_col, coarse_col=coarse_col)

    if "date" in pdf.columns:
        outage_mask = tag_smap_outage(pdf["date"])
        report["by_smap_outage"] = {
            "outage": compute_core_metrics(pred[outage_mask], obs[outage_mask]),
            "nominal": compute_core_metrics(pred[~outage_mask], obs[~outage_mask]),
        }

        seasons = tag_season(pdf["date"])
        report["by_season"] = {
            "winter": compute_core_metrics(pred[seasons == "winter"], obs[seasons == "winter"]),
            "warm": compute_core_metrics(pred[seasons == "warm"], obs[seasons == "warm"]),
        }

        years = pd.to_datetime(pdf["date"]).dt.year.to_numpy()
        report["by_year"] = {
            str(int(yr)): compute_core_metrics(pred[years == yr], obs[years == yr])
            for yr in sorted(np.unique(years))
        }

    if "clay_0_5" in pdf.columns:
        cbins = tag_clay_bins(pdf["clay_0_5"].to_numpy())
        report["by_clay_bin"] = {
            str(b): compute_core_metrics(pred[cbins == b], obs[cbins == b])
            for b in sorted(np.unique(cbins))
            if b != "unknown"
        }

    if "lst_imputed_mask" in pdf.columns:
        imp = pdf["lst_imputed_mask"].to_numpy(dtype=np.float64) > 0.5
        lst_strat: dict[str, Any] = {
            "clear_sky_0": compute_core_metrics(pred[~imp], obs[~imp]),
            "imputed_1": compute_core_metrics(pred[imp], obs[imp]),
        }
        if "fold" in pdf.columns:
            per_fold_imp: dict[str, dict[str, Any]] = {}
            for f in sorted(int(v) for v in pdf["fold"].dropna().unique()):
                fm = pdf["fold"].to_numpy() == f
                per_fold_imp[f"fold_{f}"] = {
                    "clear_sky_0": compute_core_metrics(pred[fm & (~imp)], obs[fm & (~imp)]),
                    "imputed_1": compute_core_metrics(pred[fm & imp], obs[fm & imp]),
                }
            lst_strat["by_fold"] = per_fold_imp
        report["by_lst_imputed"] = lst_strat

    if any(c in pdf.columns for c in ("mrms_prcp_24h", "days_since_rain")):
        regimes = tag_rain_regime(pdf)
        by_regime: dict[str, Any] = {}
        for rname in ("active_rain_6h", "recent_rain_24h", "early_drydown_72h", "extended_dry"):
            rm = regimes == rname
            if np.any(rm):
                by_regime[rname] = compute_core_metrics(pred[rm], obs[rm])
        if by_regime:
            report["by_rain_regime"] = by_regime

    if "mrms_prcp_24h" in pdf.columns:
        p24 = pdf["mrms_prcp_24h"].to_numpy(dtype=np.float64)
        fin24 = np.isfinite(p24)
        if np.any(fin24):
            heavy = fin24 & (p24 >= 10.0)
            non_heavy = fin24 & (p24 < 10.0)
            report["by_heavy_rain"] = {
                "heavy_24h_ge_10mm": compute_core_metrics(pred[heavy], obs[heavy]),
                "non_heavy_24h_lt_10mm": compute_core_metrics(pred[non_heavy], obs[non_heavy]),
            }
        if "date" in pdf.columns:
            d_str = pd.to_datetime(pdf["date"]).dt.strftime("%Y-%m-%d").to_numpy()
            m_v11 = d_str < "2020-10-15"
            m_v12 = d_str >= "2020-10-15"
            report["by_mrms_era"] = {
                "v11_2015_2020": compute_core_metrics(pred[m_v11], obs[m_v11]),
                "v12_2020_2025": compute_core_metrics(pred[m_v12], obs[m_v12]),
            }

    return report


def check_promotion_gate(
    candidate_report: dict[str, Any],
    reference_report: dict[str, Any],
    min_abs_ubrmse_gain: float = 0.0015,
    min_rel_ubrmse_gain: float = 0.03,
    min_folds_improved: int = 4,
    max_abs_bias_regression: float = 0.003,
    max_r2_9km_regression: float = 0.01,
) -> dict[str, Any]:
    """Evaluate locked candidate promotion gate against EXP-00 reference metrics."""
    cand_folds = candidate_report.get("by_fold", {})
    ref_folds = reference_report.get("by_fold", {})
    common_folds = sorted(set(cand_folds.keys()) & set(ref_folds.keys()))

    screen_f0 = (
        "fold_0" in common_folds
        and float(cand_folds["fold_0"]["ubrmse"]) < float(ref_folds["fold_0"]["ubrmse"])
    )
    screen_f1 = (
        "fold_1" in common_folds
        and float(cand_folds["fold_1"]["ubrmse"]) < float(ref_folds["fold_1"]["ubrmse"])
    )
    folds_improved = [
        f for f in common_folds if float(cand_folds[f]["ubrmse"]) < float(ref_folds[f]["ubrmse"])
    ]

    cand_mean_ub = float(candidate_report.get("fold_mean_std", {}).get("ubrmse", {}).get("mean", float("nan")))
    ref_mean_ub = float(reference_report.get("fold_mean_std", {}).get("ubrmse", {}).get("mean", float("nan")))
    if not np.isfinite(cand_mean_ub):
        cand_mean_ub = float(candidate_report.get("overall", {}).get("ubrmse", float("nan")))
    if not np.isfinite(ref_mean_ub):
        ref_mean_ub = float(reference_report.get("overall", {}).get("ubrmse", float("nan")))

    abs_gain = ref_mean_ub - cand_mean_ub
    rel_gain = (abs_gain / ref_mean_ub) if (np.isfinite(ref_mean_ub) and ref_mean_ub > 0.0) else float("nan")
    gain_ok = bool(
        np.isfinite(abs_gain)
        and (abs_gain >= min_abs_ubrmse_gain or (np.isfinite(rel_gain) and rel_gain >= min_rel_ubrmse_gain))
    )
    folds_ok = len(folds_improved) >= min_folds_improved

    cand_bias = abs(float(candidate_report.get("overall", {}).get("bias", float("nan"))))
    ref_bias = abs(float(reference_report.get("overall", {}).get("bias", float("nan"))))
    bias_delta = cand_bias - ref_bias
    bias_ok = bool(np.isfinite(bias_delta) and bias_delta <= max_abs_bias_regression)

    cand_r2_9 = candidate_report.get("consistency_9km", {}).get("r2_9km")
    ref_r2_9 = reference_report.get("consistency_9km", {}).get("r2_9km")
    if cand_r2_9 is not None and ref_r2_9 is not None and np.isfinite(cand_r2_9) and np.isfinite(ref_r2_9):
        r2_9_drop = float(ref_r2_9) - float(cand_r2_9)
        r2_9_ok = r2_9_drop <= max_r2_9km_regression
    else:
        r2_9_drop = 0.0
        r2_9_ok = True

    cand_nets = candidate_report.get("by_network", {})
    ref_nets = reference_report.get("by_network", {})
    net_regressions: dict[str, float] = {}
    for net in sorted(set(cand_nets.keys()) | set(ref_nets.keys())):
        if net in cand_nets and net in ref_nets:
            delta = float(cand_nets[net]["ubrmse"]) - float(ref_nets[net]["ubrmse"])
            if delta > 0.0:
                net_regressions[net] = delta
    networks_ok = len(net_regressions) == 0

    passed = bool(screen_f0 and screen_f1 and gain_ok and folds_ok and bias_ok and r2_9_ok and networks_ok)
    return {
        "passed": passed,
        "screen_fold0_1_passed": bool(screen_f0 and screen_f1),
        "abs_ubrmse_gain": float(abs_gain),
        "rel_ubrmse_gain": float(rel_gain),
        "gain_threshold_passed": gain_ok,
        "folds_improved": folds_improved,
        "folds_improved_count": len(folds_improved),
        "folds_threshold_passed": folds_ok,
        "abs_bias_delta": float(bias_delta),
        "bias_passed": bias_ok,
        "r2_9km_drop": float(r2_9_drop),
        "r2_9km_passed": r2_9_ok,
        "network_ubrmse_regressions": net_regressions,
        "networks_passed": networks_ok,
    }


def _git_commit_hash(repo_root: Path | None = None) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root or Path.cwd()),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return None


def build_run_manifest(
    config_dict: dict[str, Any],
    param_count: int,
    peak_vram_gb: float,
    wall_time_s_by_fold: dict[str, float],
    seed: int,
    feature_names: Sequence[str],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create reproducible provenance manifest for a Step 4B run."""
    manifest: dict[str, Any] = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": _git_commit_hash(),
        "seed": int(seed),
        "param_count": int(param_count),
        "peak_vram_gb": float(round(peak_vram_gb, 3)),
        "wall_time_s_by_fold": {str(k): float(round(v, 2)) for k, v in wall_time_s_by_fold.items()},
        "n_features": len(feature_names),
        "feature_names": list(feature_names),
        "config": config_dict,
    }
    if extra:
        manifest.update(extra)
    return manifest


def run_eval_4b(
    run_dir: str | Path,
    config_path: str | Path | None = None,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Load fold prediction parquets in `run_dir`, compute full diagnostics, and save `eval_report.json`."""
    rdir = Path(run_dir)
    if not rdir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {rdir}")

    fold_files = sorted(rdir.glob("preds_fold_*.parquet"))
    single_file = rdir / "station_preds.parquet"
    if fold_files:
        df = pd.concat([pd.read_parquet(p) for p in fold_files], ignore_index=True)
    elif single_file.exists():
        df = pd.read_parquet(single_file)
    else:
        raise FileNotFoundError(f"No preds_fold_*.parquet or station_preds.parquet found in {rdir}")

    # Optionally enrich with clay_0_5 and lst_imputed_mask if coordinates & config are provided
    if config_path is not None and {"row", "col"}.issubset(df.columns):
        from thesis_sm.modeling.config import load_experiment_config

        exp_cfg = load_experiment_config(config_path)
        compiled_dir = exp_cfg.data.compiled_dir
        if "clay_0_5" not in df.columns and (compiled_dir / "metadata.json").exists() and (compiled_dir / "static_1km.npy").exists():
            with (compiled_dir / "metadata.json").open("r", encoding="utf-8") as f:
                meta = json.load(f)
            static_names = list(meta["static_names"])
            if "clay_0_5" in static_names:
                static_arr = np.load(compiled_dir / "static_1km.npy")
                clay_map = static_arr[static_names.index("clay_0_5")]
                df["clay_0_5"] = clay_map[df["row"].to_numpy(dtype=np.int64), df["col"].to_numpy(dtype=np.int64)]

        if (
            "lst_imputed_mask" not in df.columns
            and "time_idx" in df.columns
            and (compiled_dir / "metadata.json").exists()
            and (compiled_dir / "lst_recon_4a.dat").exists()
        ):
            with (compiled_dir / "metadata.json").open("r", encoding="utf-8") as f:
                meta = json.load(f)
            lst_names = list(meta["lst_recon_4a_names"])
            if "lst_imputed_mask" in lst_names:
                t_len = int(meta["n_days"])
                h, w = map(int, meta["grid_shape"])
                lst_mm = np.memmap(compiled_dir / "lst_recon_4a.dat", dtype=np.float32, mode="r", shape=(t_len, len(lst_names), h, w))
                imp_idx = lst_names.index("lst_imputed_mask")
                df["lst_imputed_mask"] = lst_mm[
                    df["time_idx"].to_numpy(dtype=np.int64),
                    imp_idx,
                    df["row"].to_numpy(dtype=np.int64),
                    df["col"].to_numpy(dtype=np.int64),
                ]
                del lst_mm

    report = evaluate_predictions_table(df)
    base_snapshot = {k: v for k, v in report.items()}
    if "pred_phys" in df.columns:
        report["report_phys"] = (
            dict(base_snapshot)
            if ("pred" in df.columns and np.allclose(df["pred"].fillna(-999.0), df["pred_phys"].fillna(-999.0)))
            else evaluate_predictions_table(df, pred_col="pred_phys")
        )
    if "pred_cal" in df.columns:
        report["report_cal"] = (
            dict(base_snapshot)
            if ("pred" in df.columns and np.allclose(df["pred"].fillna(-999.0), df["pred_cal"].fillna(-999.0)))
            else evaluate_predictions_table(df, pred_col="pred_cal")
        )

    summary_file = rdir / "summary_9km_and_porosity.json"
    if summary_file.exists():
        with summary_file.open("r", encoding="utf-8") as f:
            extra = json.load(f)
        report.update(extra)

    out_path = Path(output_json) if output_json is not None else (rdir / "eval_report.json")
    _atomic_write_json(out_path, report)
    ov = report.get("overall", {})
    st_ov = report.get("station_summary", {}).get("non_soilscape", {}) or report.get("station_summary", {}).get("overall", {})
    st_str = (
        f" | StMed_r={st_ov.get('median_r', float('nan')):.4f}"
        f" (StMed_r2={st_ov.get('median_r_sq', float('nan')):.4f})"
        if st_ov
        else ""
    )
    print(
        f"Evaluated {rdir} -> n={ov.get('n', 0):,} | "
        f"ubRMSE={ov.get('ubrmse', float('nan')):.4f} | "
        f"RMSE={ov.get('rmse', float('nan')):.4f} | "
        f"Bias={ov.get('bias', float('nan')):+.4f} | "
        f"R={ov.get('r', float('nan')):.4f} | "
        f"R2={ov.get('r2', float('nan')):+.4f}"
        f"{st_str}"
    )
    if "report_phys" in report and "report_cal" in report:
        ov_p = report["report_phys"].get("overall", {})
        st_p = (
            report["report_phys"].get("station_summary", {}).get("non_soilscape", {})
            or report["report_phys"].get("station_summary", {}).get("overall", {})
        )
        st_p_str = (
            f" | StMed_r={st_p.get('median_r', float('nan')):.4f}"
            f" (StMed_r2={st_p.get('median_r_sq', float('nan')):.4f})"
            if st_p
            else ""
        )
        print(
            f"  [theta_phys] n={ov_p.get('n', 0):,} | "
            f"ubRMSE={ov_p.get('ubrmse', float('nan')):.4f} | "
            f"RMSE={ov_p.get('rmse', float('nan')):.4f} | "
            f"Bias={ov_p.get('bias', float('nan')):+.4f} | "
            f"R={ov_p.get('r', float('nan')):.4f} | "
            f"R2={ov_p.get('r2', float('nan')):+.4f}"
            f"{st_p_str}"
        )
    return report


def _summarize_model_entry(label: str, rep: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    ov = rep.get("overall", {})
    st_ns = rep.get("station_summary", {}).get("non_soilscape", {}) or {}
    fms = rep.get("fold_mean_std", {}) or {}
    u4 = rep.get("untouched_4fold_mean_std", {}) or {}
    entry: dict[str, Any] = {
        "label": label,
        "n": int(ov.get("n", 0)),
        "ubrmse": float(ov.get("ubrmse", float("nan"))),
        "rmse": float(ov.get("rmse", float("nan"))),
        "bias": float(ov.get("bias", float("nan"))),
        "r": float(ov.get("r", float("nan"))),
        "r_sq": float(ov.get("r_sq", float("nan"))),
        "r2": float(ov.get("r2", float("nan"))),
        "mae": float(ov.get("mae", float("nan"))),
        "st_med_r": float(st_ns.get("median_r", float("nan"))),
        "st_med_r2": float(st_ns.get("median_r_sq", float("nan"))),
        "st_mean_ubrmse": float(st_ns.get("mean_ubrmse", float("nan"))),
        "fold_ubrmse_mean": float(fms.get("ubrmse", {}).get("mean", float("nan"))),
        "fold_ubrmse_std": float(fms.get("ubrmse", {}).get("std", float("nan"))),
        "untouched_4fold_ubrmse_mean": float(u4.get("ubrmse", {}).get("mean", float("nan"))),
        "untouched_4fold_ubrmse_std": float(u4.get("ubrmse", {}).get("std", float("nan"))),
        "fold_mean_std": fms,
        "untouched_4fold_mean_std": u4,
        "station_summary": rep.get("station_summary", {}),
        "by_fold": rep.get("by_fold", {}),
        "by_network": rep.get("by_network", {}),
        "psd1": rep.get("psd1", {}),
        "psd2": rep.get("psd2", {}),
        "by_smap_outage": rep.get("by_smap_outage", {}),
        "by_season": rep.get("by_season", {}),
        "by_year": rep.get("by_year", {}),
        "by_clay_bin": rep.get("by_clay_bin", {}),
        "by_lst_imputed": rep.get("by_lst_imputed", {}),
    }
    if extra:
        entry.update(extra)
    return entry


def classify_annual_hydro_regimes(annual_stats: dict[str, dict[str, float]]) -> dict[str, dict[str, Any]]:
    """Tag calendar years with deterministic hydrological wetness/drought regimes."""
    if not annual_stats:
        return {}
    years = sorted(annual_stats.keys())
    sm_vals = np.array([float(annual_stats[y]["mean_sm"]) for y in years], dtype=np.float64)
    pr_vals = np.array([float(annual_stats[y]["prcp_per_day"]) for y in years], dtype=np.float64)

    sm_std = float(np.std(sm_vals, ddof=0))
    pr_std = float(np.std(pr_vals, ddof=0))
    sm_med = float(np.median(sm_vals))
    z_sm = (sm_vals - float(np.mean(sm_vals))) / sm_std if sm_std > 1e-12 else np.zeros_like(sm_vals)
    z_pr = (pr_vals - float(np.mean(pr_vals))) / pr_std if pr_std > 1e-12 else np.zeros_like(pr_vals)

    out: dict[str, dict[str, Any]] = {}
    for idx, yr in enumerate(years):
        st = annual_stats[yr]
        days = int(st.get("days", 365))
        h_idx = float(0.5 * (z_sm[idx] + z_pr[idx]))
        if h_idx >= 0.65 or (float(z_pr[idx]) >= 1.0 and float(sm_vals[idx]) >= sm_med):
            regime = "Wet / Pluvial"
        elif h_idx <= -0.65 or float(z_sm[idx]) <= -0.80:
            regime = "Dry / Drought"
        elif h_idx <= -0.30:
            regime = "Dry-Normal"
        elif h_idx >= 0.30:
            regime = "Moist-Normal"
        else:
            regime = "Normal"
        if days < 330:
            regime = f"{regime} (partial yr)"
        out[yr] = {
            "days": days,
            "mean_sm": float(round(float(st["mean_sm"]), 5)),
            "total_prcp_mm": float(round(float(st["total_prcp_mm"]), 2)),
            "prcp_per_day": float(round(float(st["prcp_per_day"]), 4)),
            "hydro_index": float(round(h_idx, 3)),
            "regime": regime,
        }
    return out


def compute_annual_hydro_regimes(
    compiled_dir: str | Path,
    downscale_dir: str | Path,
) -> dict[str, dict[str, Any]]:
    """Compute per-year SMAP L4 wetness, Daymet precipitation, and regime tags from compiled memmaps."""
    cdir = Path(compiled_dir)
    ddir = Path(downscale_dir)
    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    dyn_names = list(meta["dynamic_base_names"])
    t_len = int(meta["n_days"])
    h, w = map(int, meta["grid_shape"])
    dates = pd.to_datetime(meta["dates"])
    years_arr = dates.year.to_numpy(dtype=np.int32)
    valid_mask = np.load(ddir / "valid_land_mask.npy").astype(bool)

    i_sm = dyn_names.index("sm_surface")
    i_pr = dyn_names.index("prcp")
    dyn_mm = np.memmap(cdir / "dynamic_base.dat", dtype=np.float32, mode="r", shape=(t_len, len(dyn_names), h, w))
    sm_daily = np.empty(t_len, dtype=np.float64)
    pr_daily = np.empty(t_len, dtype=np.float64)
    try:
        for t0 in range(0, t_len, 128):
            t1 = min(t_len, t0 + 128)
            sm_blk = np.asarray(dyn_mm[t0:t1, i_sm], dtype=np.float32)[:, valid_mask]
            pr_blk = np.asarray(dyn_mm[t0:t1, i_pr], dtype=np.float32)[:, valid_mask]
            sm_daily[t0:t1] = np.nanmean(sm_blk, axis=1)
            pr_daily[t0:t1] = np.nanmean(pr_blk, axis=1)
    finally:
        del dyn_mm

    annual_stats: dict[str, dict[str, float]] = {}
    for yr in sorted(int(y) for y in np.unique(years_arr)):
        m = years_arr == yr
        days = int(m.sum())
        total_prcp = float(np.sum(pr_daily[m]))
        annual_stats[str(yr)] = {
            "days": days,
            "mean_sm": float(np.mean(sm_daily[m])),
            "total_prcp_mm": total_prcp,
            "prcp_per_day": total_prcp / max(1, days),
        }
    return classify_annual_hydro_regimes(annual_stats)


def _extract_ablation_summaries(v2_root_dir: Path) -> list[dict[str, Any]]:
    cand_paths = sorted((v2_root_dir / "local_unet").glob("summary_inner_val_fold_0_S*.json"))
    hydro_p = v2_root_dir / "hydro_st" / "summary_inner_val_fold_0_S2_base.json"
    if hydro_p.exists():
        cand_paths.append(hydro_p)

    rows: list[dict[str, Any]] = []
    for p in cand_paths:
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        fm = d.get("final_metrics", {})
        tag = p.stem.replace("summary_inner_val_fold_0_", "")
        row: dict[str, Any] = {
            "tag": tag,
            "arch": d.get("arch", ""),
            "param_count": int(d.get("param_count", 0)),
            "peak_vram_gb": float(d.get("peak_vram_gb", float("nan"))),
            "wall_time_s": float(d.get("wall_time_s", float("nan"))),
            "best_epoch": int(d.get("best_epoch", -1)),
            "phys": {
                "ubrmse": float(fm.get("ubrmse", float("nan"))),
                "rmse": float(fm.get("rmse", float("nan"))),
                "bias": float(fm.get("bias", float("nan"))),
                "r": float(fm.get("r", float("nan"))),
                "r2": float(fm.get("r2", float("nan"))),
                "st_med_r2": float(fm.get("st_med_r2", float("nan"))),
                "st_mean_ubrmse": float(fm.get("st_mean_ubrmse", float("nan"))),
            },
            "pearson_r_9km": float(fm.get("pearson_r_9km", float("nan"))),
            "r2_9km": float(fm.get("r2_9km", float("nan"))),
            "rmse_9km": float(fm.get("rmse_9km", float("nan"))),
            "porosity_viol": float(fm.get("porosity_viol", float("nan"))),
            "bullseye_jump_mean": float(d.get("bullseye_jump_mean", float("nan"))),
        }
        if "cal_ubrmse" in fm:
            row["cal"] = {
                "ubrmse": float(fm.get("cal_ubrmse", float("nan"))),
                "rmse": float(fm.get("cal_rmse", float("nan"))),
                "bias": float(fm.get("cal_bias", float("nan"))),
                "r": float(fm.get("cal_r", float("nan"))),
                "r2": float(fm.get("cal_r2", float("nan"))),
                "st_med_r2": float(fm.get("cal_st_med_r2", float("nan"))),
                "st_mean_ubrmse": float(fm.get("cal_st_mean_ubrmse", float("nan"))),
            }
        if "spca_params" in d:
            row["spca_params"] = d["spca_params"]
        rows.append(row)

    rows.sort(key=lambda r: r["tag"])
    return rows


def _fmt_mean_std(block: dict[str, Any], metric: str, signed: bool = False) -> str:
    m = block.get(metric, {})
    mean_v = float(m.get("mean", float("nan")))
    std_v = float(m.get("std", float("nan")))
    if not np.isfinite(mean_v):
        return "n/a"
    fmt = f"{mean_v:+.4f}" if signed else f"{mean_v:.4f}"
    return f"{fmt} ± {std_v:.4f}"


def build_v2_comparison_report(
    v2_run_dir: str | Path,
    out_json: str | Path,
    out_md: str | Path | None = None,
    baselines_dir: str | Path = Path("Outputs/Step4B/baselines"),
    v2_baselines_dir: str | Path = Path("Outputs/Step4B/exp00_v2/baselines"),
    legacy_exp00_dir: str | Path = Path("Outputs/Step4B/exp00"),
    v2_root_dir: str | Path = Path("Outputs/Step4B/exp00_v2"),
    compiled_dir: str | Path | None = Path("Data/Oklahoma/Compiled"),
    downscale_dir: str | Path | None = Path("Data/Oklahoma/Compiled/downscale"),
) -> dict[str, Any]:
    """Build unified 5-fold comparison JSON & Markdown across Raw SMAP, Legacy v1, Pixel-Z LGBM, and EXP-00 v2."""
    rdir = Path(v2_run_dir)
    bdir = Path(baselines_dir)
    vbdir = Path(v2_baselines_dir)
    leg_dir = Path(legacy_exp00_dir)
    v2_dir = Path(v2_root_dir)

    eval_path = rdir / "eval_report.json"
    if not eval_path.exists():
        run_eval_4b(run_dir=rdir, config_path=None)
    with eval_path.open("r", encoding="utf-8") as f:
        v2_rep = json.load(f)

    models: dict[str, Any] = {}

    smap_clean_path = bdir / "smap_raw_v2_clean_5fold_metrics.json"
    if smap_clean_path.exists():
        with smap_clean_path.open("r", encoding="utf-8") as f:
            smap_rep = json.load(f)
        models["raw_smap_l4_clean"] = _summarize_model_entry("Raw SMAP L4 (clean)", smap_rep)

    for key_name, label, parquet_p, metrics_p in (
        (
            "legacy_stage1_lgbm_clean",
            "Legacy Stage 1 LGBM (clean parity)",
            bdir / "stage1_lgbm_station_preds.parquet",
            bdir / "stage1_lgbm_5fold_metrics.json",
        ),
        (
            "legacy_stage1_unet_clean",
            "Legacy EXP-00 v1 Stage 1 U-Net (clean parity)",
            leg_dir / "stage1_unet_station_preds.parquet",
            leg_dir / "stage1_unet_5fold_metrics.json",
        ),
    ):
        if parquet_p.exists():
            df_leg = pd.read_parquet(parquet_p)
            if {"network", "station_id"}.issubset(df_leg.columns):
                df_leg_clean = df_leg[~((df_leg["network"] == "ARM") & (df_leg["station_id"] == "Tyro"))].reset_index(drop=True)
            else:
                df_leg_clean = df_leg
            rep_leg_clean = evaluate_predictions_table(df_leg_clean)
            legacy_extra: dict[str, Any] = {}
            if metrics_p.exists():
                with metrics_p.open("r", encoding="utf-8") as f:
                    leg_raw = json.load(f)
                legacy_extra["legacy_pre_tyro_exclusion"] = leg_raw.get("overall", {})
            models[key_name] = _summarize_model_entry(label, rep_leg_clean, extra=legacy_extra)

    for key_name, label, fname in (
        ("pixelz_lgbm_1d", "Pixel-Z LGBM (1d, 25f)", "pixelz_lgbm_1d_5fold_metrics.json"),
        ("pixelz_lgbm_14d", "Pixel-Z LGBM (14d, 50f)", "pixelz_lgbm_14d_5fold_metrics.json"),
    ):
        p = vbdir / fname
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                rep_pz = json.load(f)
            models[key_name] = _summarize_model_entry(label, rep_pz)

    c9 = dict(v2_rep.get("consistency_9km", {}))
    if c9 and "bias_9km" not in c9 and isinstance(c9.get("by_fold"), dict):
        b_vals = [float(v["bias_9km"]) for v in c9["by_fold"].values() if isinstance(v, dict) and "bias_9km" in v]
        if b_vals:
            c9["bias_9km"] = float(np.mean(b_vals))

    por = v2_rep.get("porosity_violations", {})
    v2_extra = {
        "consistency_9km": c9,
        "porosity_violations": por,
        "bullseye_jump_mean": v2_rep.get("bullseye_jump_mean"),
        "bullseye_jump_by_fold": v2_rep.get("bullseye_jump_by_fold", {}),
        "spca_params_by_fold": v2_rep.get("spca_params_by_fold", {}),
    }
    if "report_phys" in v2_rep:
        models["exp00_v2_theta_phys"] = _summarize_model_entry("EXP-00 v2 (theta_phys)", v2_rep["report_phys"], extra=v2_extra)
    else:
        models["exp00_v2_theta_phys"] = _summarize_model_entry("EXP-00 v2 (theta_phys)", v2_rep, extra=v2_extra)
    if "report_cal" in v2_rep:
        models["exp00_v2_pred_cal"] = _summarize_model_entry("EXP-00 v2 (pred_cal, SPCA)", v2_rep["report_cal"], extra=v2_extra)

    legacy_stage2_audit: dict[str, Any] = {}
    sweep_p = leg_dir / "stage2_inner_sweep.json"
    if sweep_p.exists():
        with sweep_p.open("r", encoding="utf-8") as f:
            sw = json.load(f)
        legacy_stage2_audit["inner_sweep_selected"] = sw.get("selected", {})
    ref_p = leg_dir / "_bench_fixes" / "refine_results.json"
    if ref_p.exists():
        with ref_p.open("r", encoding="utf-8") as f:
            ref_list = json.load(f)
        if isinstance(ref_list, list) and ref_list:
            best_ref = min(ref_list, key=lambda x: float(x.get("val_ubrmse", float("inf"))))
            legacy_stage2_audit["best_refine_run"] = best_ref

    ablations_inner_val = _extract_ablation_summaries(v2_dir)

    annual_hydro_regimes: dict[str, dict[str, Any]] = {}
    if compiled_dir is not None and downscale_dir is not None:
        c_p = Path(compiled_dir)
        d_p = Path(downscale_dir)
        if (c_p / "dynamic_base.dat").exists() and (c_p / "metadata.json").exists() and (d_p / "valid_land_mask.npy").exists():
            annual_hydro_regimes = compute_annual_hydro_regimes(c_p, d_p)

    provenance: dict[str, Any] = {}
    manifest_p = rdir / "run_manifest.json"
    if manifest_p.exists():
        with manifest_p.open("r", encoding="utf-8") as f:
            man = json.load(f)
        wall_by_fold = man.get("wall_time_s_by_fold", {})
        provenance = {
            "manifest_path": manifest_p.as_posix(),
            "created_utc": man.get("created_utc"),
            "git_commit": man.get("git_commit"),
            "seed": man.get("seed"),
            "param_count": man.get("param_count"),
            "peak_vram_gb": man.get("peak_vram_gb"),
            "wall_time_s_by_fold": wall_by_fold,
            "total_wall_time_s": float(round(sum(float(v) for v in wall_by_fold.values()), 2)) if wall_by_fold else 0.0,
            "n_features": man.get("n_features"),
            "feature_names": man.get("feature_names", []),
            "config_name": man.get("config", {}).get("name"),
            "arch": man.get("config", {}).get("v2", {}).get("arch"),
            "mode": man.get("mode"),
            "tag": man.get("tag"),
            "spca_params_by_fold": man.get("spca_params_by_fold", {}),
        }

    # Gate B sign-off diagnostics
    smap_m = models.get("raw_smap_l4_clean", {})
    pz14_m = models.get("pixelz_lgbm_14d", {})
    cal_m = models.get("exp00_v2_pred_cal", models.get("exp00_v2_theta_phys", {}))
    phys_m = models.get("exp00_v2_theta_phys", {})
    r9_ok = bool(c9 and np.isfinite(c9.get("pearson_r_9km", float("nan"))) and float(c9["pearson_r_9km"]) >= 0.80)
    por_ok = bool(por and np.isfinite(por.get("frac_total_violation", float("nan"))) and float(por["frac_total_violation"]) == 0.0)
    bull_v = v2_rep.get("bullseye_jump_mean")
    bull_ok = bool(bull_v is not None and np.isfinite(bull_v) and float(bull_v) < 0.005)
    beats_smap_ub = bool(cal_m and smap_m and cal_m["ubrmse"] < smap_m["ubrmse"])
    beats_pz14_ub = bool(cal_m and pz14_m and cal_m["ubrmse"] < pz14_m["ubrmse"])
    beats_pz14_r = bool(cal_m and pz14_m and cal_m["r"] > pz14_m["r"])
    beats_pz14_r2 = bool(cal_m and pz14_m and cal_m["r2"] > pz14_m["r2"])
    gate_b_signoff = {
        "gate_b_passed": bool(beats_smap_ub and beats_pz14_ub and beats_pz14_r and beats_pz14_r2 and r9_ok and por_ok and bull_ok),
        "beats_raw_smap_ubrmse": beats_smap_ub,
        "beats_pixelz_lgbm_14d_ubrmse": beats_pz14_ub,
        "beats_pixelz_lgbm_14d_r": beats_pz14_r,
        "beats_pixelz_lgbm_14d_r2": beats_pz14_r2,
        "st_med_r2_vs_raw_smap": (
            float(cal_m["st_med_r2"] - smap_m["st_med_r2"]) if (cal_m and smap_m) else float("nan")
        ),
        "st_med_r2_vs_pixelz_14d": (
            float(cal_m["st_med_r2"] - pz14_m["st_med_r2"]) if (cal_m and pz14_m) else float("nan")
        ),
        "pearson_r_9km_ge_0p80": r9_ok,
        "zero_porosity_violations": por_ok,
        "bullseye_jump_lt_0p005": bull_ok,
        "phys_vs_smap_ubrmse_gain": (
            float(smap_m["ubrmse"] - phys_m["ubrmse"]) if (smap_m and phys_m) else float("nan")
        ),
        "cal_vs_smap_ubrmse_gain": (
            float(smap_m["ubrmse"] - cal_m["ubrmse"]) if (smap_m and cal_m) else float("nan")
        ),
        "cal_vs_pz14_ubrmse_gain": (
            float(pz14_m["ubrmse"] - cal_m["ubrmse"]) if (pz14_m and cal_m) else float("nan")
        ),
    }

    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "v2_run_dir": str(rdir),
        "models": models,
        "ablations_inner_val": ablations_inner_val,
        "legacy_stage2_audit": legacy_stage2_audit,
        "annual_hydro_regimes": annual_hydro_regimes,
        "provenance": provenance,
        "gate_b_signoff": gate_b_signoff,
    }
    out_j = Path(out_json)
    _atomic_write_json(out_j, payload)

    out_m = Path(out_md) if out_md is not None else out_j.with_suffix(".md")
    model_order = [
        "raw_smap_l4_clean",
        "legacy_stage1_lgbm_clean",
        "legacy_stage1_unet_clean",
        "pixelz_lgbm_1d",
        "pixelz_lgbm_14d",
        "exp00_v2_theta_phys",
        "exp00_v2_pred_cal",
    ]
    lines: list[str] = [
        "# EXP-00 v2 5-Fold Spatial Cross-Validation Comparison & Phase 5 Diagnostics",
        "",
        f"Generated: `{payload['created_utc']}` | Run dir: `{rdir.as_posix()}`",
        "",
        "## 1. Overall 5-Fold Parity Table (`n = 135,771`, excluding `ARM:Tyro`)",
        "",
        "| Model | n | ubRMSE | RMSE | Bias | R | r² | R² | StMed R² | StMean ubRMSE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_key in model_order:
        if m_key not in models:
            continue
        m = models[m_key]
        lines.append(
            f"| {m['label']} | {m['n']:,} | {m['ubrmse']:.4f} | {m['rmse']:.4f} | "
            f"{m['bias']:+.4f} | {m['r']:.4f} | {m['r_sq']:.4f} | {m['r2']:+.4f} | "
            f"{m['st_med_r2']:.4f} | {m['st_mean_ubrmse']:.4f} |"
        )

    for leg_k in ("legacy_stage1_lgbm_clean", "legacy_stage1_unet_clean"):
        if leg_k in models and "legacy_pre_tyro_exclusion" in models[leg_k]:
            leg = models[leg_k]["legacy_pre_tyro_exclusion"]
            lines.append(
                f"\n> Note: `{models[leg_k]['label']}` pre-exclusion (`n={leg.get('n', 0):,}` including `ARM:Tyro`): "
                f"`ubRMSE={leg.get('ubrmse', float('nan')):.4f}`, `R={leg.get('r', float('nan')):.4f}`."
            )

    lines.extend(
        [
            "",
            "## 2. 5-Fold Mean ± Std & Untouched 4-Fold `{0, 2, 3, 4}` Mean ± Std",
            "",
            "| Model | Scope | ubRMSE | RMSE | Bias | R | r² | R² |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m_key in model_order:
        if m_key not in models:
            continue
        m = models[m_key]
        for scope_lbl, blk in (
            ("5-fold (0..4)", m.get("fold_mean_std", {})),
            ("Untouched 4-fold (0,2,3,4)", m.get("untouched_4fold_mean_std", {})),
        ):
            if blk:
                lines.append(
                    f"| {m['label']} | {scope_lbl} | {_fmt_mean_std(blk, 'ubrmse')} | "
                    f"{_fmt_mean_std(blk, 'rmse')} | {_fmt_mean_std(blk, 'bias', signed=True)} | "
                    f"{_fmt_mean_std(blk, 'r')} | {_fmt_mean_std(blk, 'r_sq')} | "
                    f"{_fmt_mean_std(blk, 'r2', signed=True)} |"
                )

    lines.extend(
        [
            "",
            "### Per-Fold `ubRMSE` / `R` / `Bias` Breakdown",
            "",
            "| Fold | Raw SMAP (ubRMSE / R) | Pixel-Z LGBM 14d (ubRMSE / R) | EXP-00 v2 `theta_phys` (ubRMSE / R / Bias) | EXP-00 v2 `pred_cal` (ubRMSE / R / Bias) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for k in range(5):
        fk = f"fold_{k}"
        s_f = models.get("raw_smap_l4_clean", {}).get("by_fold", {}).get(fk, {})
        p_f = models.get("pixelz_lgbm_14d", {}).get("by_fold", {}).get(fk, {})
        ph_f = models.get("exp00_v2_theta_phys", {}).get("by_fold", {}).get(fk, {})
        ca_f = models.get("exp00_v2_pred_cal", {}).get("by_fold", {}).get(fk, {})
        lines.append(
            f"| {fk} | {s_f.get('ubrmse', float('nan')):.4f} / {s_f.get('r', float('nan')):.4f} | "
            f"{p_f.get('ubrmse', float('nan')):.4f} / {p_f.get('r', float('nan')):.4f} | "
            f"{ph_f.get('ubrmse', float('nan')):.4f} / {ph_f.get('r', float('nan')):.4f} / {ph_f.get('bias', float('nan')):+.4f} | "
            f"{ca_f.get('ubrmse', float('nan')):.4f} / {ca_f.get('r', float('nan')):.4f} / {ca_f.get('bias', float('nan')):+.4f} |"
        )

    all_nets = sorted({net for m in models.values() if isinstance(m, dict) for net in m.get("by_network", {}).keys()})
    net_hdr = ", ".join(f"`{n}`" for n in all_nets)
    net_section_title = f"## 3. Per-Network Breakdown ({net_hdr})" if net_hdr else "## 3. Per-Network Breakdown"
    lines.extend(
        [
            "",
            net_section_title,
            "",
            "| Network | Model | n | ubRMSE | RMSE | Bias | R | R² |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for net in all_nets:
        for m_key in ("raw_smap_l4_clean", "pixelz_lgbm_1d", "pixelz_lgbm_14d", "exp00_v2_theta_phys", "exp00_v2_pred_cal"):
            m = models.get(m_key)
            if not m or net not in m.get("by_network", {}):
                continue
            nm = m["by_network"][net]
            lines.append(
                f"| {net} | {m['label']} | {nm['n']:,} | {nm['ubrmse']:.4f} | {nm['rmse']:.4f} | "
                f"{nm['bias']:+.4f} | {nm['r']:.4f} | {nm['r2']:+.4f} |"
            )

    spca_folds = v2_rep.get("spca_params_by_fold", {})
    if spca_folds:
        first_sp = next(iter(spca_folds.values()))
        if isinstance(first_sp, dict) and "groups" in first_sp:
            grp_names = list(first_sp["groups"].keys())
            mode_lbl = first_sp.get("spca_mode", "multigroup")
            header = "| Fold | " + " | ".join(f"{g} (scale / shift)" for g in grp_names) + " |"
            sep = "| :--- | " + " | ".join(":---:" for _ in grp_names) + " |"
            lines.extend(["", f"### Learned SPCA Parameters by Outer Fold (`{mode_lbl}`)", "", header, sep])
            for fk in sorted(spca_folds.keys()):
                grps = spca_folds[fk].get("groups", {})
                cells = []
                for g in grp_names:
                    gv = grps.get(g, {})
                    sc_v = float(gv.get("scale", 1.0))
                    sh_v = float(gv.get("shift", 0.0))
                    if gv.get("is_anchor", False):
                        tag_s = " [anchor]"
                    elif not gv.get("active", True):
                        tag_s = " [unseen->id]"
                    else:
                        tag_s = ""
                    cells.append(f"{sc_v:.4f} / {sh_v:+.4f}{tag_s}")
                lines.append(f"| {fk} | " + " | ".join(cells) + " |")
        else:
            lines.extend(["", "### Learned SPCA Parameters by Outer Fold (`Mesonet CSI-229L`)", "", "| Fold | scale_mp | shift_mp |", "| :--- | ---: | ---: |"])
            for fk in sorted(spca_folds.keys()):
                sp = spca_folds[fk]
                lines.append(f"| {fk} | {sp['scale_mp']:.4f} | {sp['shift_mp']:+.4f} |")

    lines.extend(
        [
            "",
            "## 4. Added-Value (`PSD1` / `PSD2`) & 9 km Physics Diagnostics",
            "",
            "| Model | PSD1 mean | PSD1 median | PSD1 > 0 (%) | PSD2 mean R_down | PSD2 delta_R | PSD2 improved (%) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m_key in model_order:
        if m_key not in models:
            continue
        m = models[m_key]
        p1 = m.get("psd1", {})
        p2 = m.get("psd2", {})
        lines.append(
            f"| {m['label']} | {p1.get('mean', float('nan')):+.4f} | {p1.get('median', float('nan')):+.4f} | "
            f"{p1.get('frac_positive', float('nan')) * 100.0:.1f}% | {p2.get('mean_r_down', float('nan')):.4f} | "
            f"{p2.get('mean_delta_r', float('nan')):+.4f} | {p2.get('frac_improved', float('nan')) * 100.0:.1f}% |"
        )

    if c9:
        lines.extend(
            [
                "",
                "### 9 km Re-Aggregation, Porosity & Bullseye Checks (`EXP-00 v2 theta_phys`)",
                "",
                f"- **9 km consistency overall:** `pearson_r_9km = {c9.get('pearson_r_9km', float('nan')):.4f}`, "
                f"`R2_9km = {c9.get('r2_9km', float('nan')):+.4f}`, "
                f"`rmse_9km = {c9.get('rmse_9km', float('nan')):.4f}`, "
                f"`bias_9km = {c9.get('bias_9km', float('nan')):+.4f}`",
                f"- **Porosity violations (`[0, theta_sat]`):** `max_frac = {por.get('frac_total_violation', float('nan')):.6f}`",
                f"- **Bullseye jump mean:** `{v2_rep.get('bullseye_jump_mean', float('nan')):.6f}`",
            ]
        )
        if isinstance(c9.get("by_fold"), dict) and c9["by_fold"]:
            lines.extend(["", "| Fold | 9 km Blocks | pearson_r_9km | R2_9km | rmse_9km | bias_9km |", "| :--- | ---: | ---: | ---: | ---: | ---: |"])
            for fk in sorted(c9["by_fold"].keys()):
                f9 = c9["by_fold"][fk]
                lines.append(
                    f"| {fk} | {int(f9.get('n_blocks', 0)):,} | {f9.get('pearson_r_9km', float('nan')):.4f} | "
                    f"{f9.get('r2_9km', float('nan')):+.4f} | {f9.get('rmse_9km', float('nan')):.4f} | "
                    f"{f9.get('bias_9km', float('nan')):+.4f} |"
                )

    lines.extend(["", "## 5. Stratified Error Breakdowns"])
    strat_models = [k for k in ("raw_smap_l4_clean", "pixelz_lgbm_14d", "exp00_v2_theta_phys", "exp00_v2_pred_cal") if k in models]

    def _append_strat_table(title: str, field: str, keys_order: list[str] | None = None) -> None:
        all_keys: list[str] = []
        if keys_order is not None:
            all_keys = [k for k in keys_order if any(k in models[mk].get(field, {}) for mk in strat_models)]
        else:
            seen: set[str] = set()
            for mk in strat_models:
                for k in models[mk].get(field, {}).keys():
                    if k != "by_fold" and k not in seen:
                        seen.add(k)
                        all_keys.append(k)
            all_keys.sort()
        if not all_keys:
            return
        lines.extend(["", f"### {title}", "", "| Stratum | Model | n | ubRMSE | RMSE | Bias | R |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |"])
        for sk in all_keys:
            for mk in strat_models:
                bm = models[mk].get(field, {}).get(sk)
                if not isinstance(bm, dict) or "n" not in bm:
                    continue
                lines.append(
                    f"| {sk} | {models[mk]['label']} | {bm['n']:,} | {bm['ubrmse']:.4f} | "
                    f"{bm['rmse']:.4f} | {bm['bias']:+.4f} | {bm['r']:.4f} |"
                )

    _append_strat_table("SMAP Outage Windows (`2019-06-19..07-23`, `2022-08-06..09-20`) vs. Nominal", "by_smap_outage", ["outage", "nominal"])
    _append_strat_table("POLARIS `clay_0_5` Texture Bins", "by_clay_bin", ["low (<15%)", "mid (15-22%)", "high (>=22%)"])
    _append_strat_table("Step 4A LST Quality (`clear_sky_0` vs `imputed_1`)", "by_lst_imputed", ["clear_sky_0", "imputed_1"])

    # Per-fold LST imputed breakdown for EXP-00 v2
    v2_lst_folds = models.get("exp00_v2_pred_cal", models.get("exp00_v2_theta_phys", {})).get("by_lst_imputed", {}).get("by_fold", {})
    if v2_lst_folds:
        lines.extend(
            [
                "",
                "#### Step 4A Clear-Sky vs. Cloud-Filled Per-Fold Breakdown (`EXP-00 v2`)",
                "",
                "| Fold | Clear-Sky (`0`) n | Clear-Sky ubRMSE / R | Imputed (`1`) n | Imputed ubRMSE / R |",
                "| :--- | ---: | :---: | ---: | :---: |",
            ]
        )
        for fk in sorted(v2_lst_folds.keys()):
            c0 = v2_lst_folds[fk].get("clear_sky_0", {})
            c1 = v2_lst_folds[fk].get("imputed_1", {})
            lines.append(
                f"| {fk} | {c0.get('n', 0):,} | {c0.get('ubrmse', float('nan')):.4f} / {c0.get('r', float('nan')):.4f} | "
                f"{c1.get('n', 0):,} | {c1.get('ubrmse', float('nan')):.4f} / {c1.get('r', float('nan')):.4f} |"
            )

    _append_strat_table("Seasonal Breakdown (Winter DJF vs. Warm)", "by_season", ["winter", "warm"])

    # Annual breakdown with hydrological regime tags
    yr_keys = sorted({y for mk in strat_models for y in models[mk].get("by_year", {}).keys()})
    if yr_keys:
        lines.extend(
            [
                "",
                "### Annual Breakdown (`2015–2025`) with Hydrological Regimes",
                "",
                "| Year | Regime | Mean SMAP | Total Prcp (mm) | Raw SMAP (ubRMSE / R) | Pixel-Z 14d (ubRMSE / R) | EXP-00 v2 `theta_phys` (ubRMSE / R) | EXP-00 v2 `pred_cal` (ubRMSE / Bias / R) |",
                "| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for yr in yr_keys:
            hr = annual_hydro_regimes.get(yr, {})
            reg_s = hr.get("regime", "n/a")
            msm = hr.get("mean_sm", float("nan"))
            tpr = hr.get("total_prcp_mm", float("nan"))
            y_s = models.get("raw_smap_l4_clean", {}).get("by_year", {}).get(yr, {})
            y_p = models.get("pixelz_lgbm_14d", {}).get("by_year", {}).get(yr, {})
            y_ph = models.get("exp00_v2_theta_phys", {}).get("by_year", {}).get(yr, {})
            y_ca = models.get("exp00_v2_pred_cal", {}).get("by_year", {}).get(yr, {})
            lines.append(
                f"| {yr} | {reg_s} | {msm:.3f} | {tpr:.0f} | "
                f"{y_s.get('ubrmse', float('nan')):.4f} / {y_s.get('r', float('nan')):.4f} | "
                f"{y_p.get('ubrmse', float('nan')):.4f} / {y_p.get('r', float('nan')):.4f} | "
                f"{y_ph.get('ubrmse', float('nan')):.4f} / {y_ph.get('r', float('nan')):.4f} | "
                f"{y_ca.get('ubrmse', float('nan')):.4f} / {y_ca.get('bias', float('nan')):+.4f} / {y_ca.get('r', float('nan')):.4f} |"
            )

    if ablations_inner_val or legacy_stage2_audit:
        lines.extend(["", "## 6. Fold-0 `inner_val` Ablation Screen (`S1–S6`) & Audited Legacy `EXP-00 v1`"])
        if ablations_inner_val:
            lines.extend(
                [
                    "",
                    "| Run | Arch | Params | VRAM (GB) | phys ubRMSE / R / R² | cal ubRMSE / R / R² | 9km r / R²_9km |",
                    "| :--- | :--- | ---: | ---: | :---: | :---: | :---: |",
                ]
            )
            for ab in ablations_inner_val:
                ph = ab["phys"]
                ca = ab.get("cal")
                ca_str = f"{ca['ubrmse']:.4f} / {ca['r']:.4f} / {ca['r2']:+.3f}" if ca else "—"
                lines.append(
                    f"| `{ab['tag']}` | `{ab['arch']}` | {ab['param_count']:,} | {ab['peak_vram_gb']:.2f} | "
                    f"{ph['ubrmse']:.4f} / {ph['r']:.4f} / {ph['r2']:+.3f} | {ca_str} | "
                    f"{ab['pearson_r_9km']:.4f} / {ab['r2_9km']:+.3f} |"
                )
        if legacy_stage2_audit.get("inner_sweep_selected"):
            sel = legacy_stage2_audit["inner_sweep_selected"]
            vm = sel.get("best_val_metrics", {})
            lines.append(
                f"\n- **Audited Legacy `EXP-00 v1` Stage 2 Fold-1 ceiling:** `ubRMSE={vm.get('ubrmse', float('nan')):.4f}`, "
                f"`R={vm.get('r', float('nan')):.4f}`, `R2_9km={vm.get('r2_9km', float('nan')):.4f}` (superseded by `v2`)."
            )

    if provenance or gate_b_signoff:
        lines.extend(["", "## 7. Provenance & Gate B Sign-Off"])
        if provenance:
            lines.extend(
                [
                    "",
                    f"- **Manifest:** `{provenance.get('manifest_path')}` | **Git commit:** `{provenance.get('git_commit')}` | **Seed:** `{provenance.get('seed')}`",
                    f"- **Model:** `{provenance.get('arch')}` (`{provenance.get('param_count', 0):,}` params) | **Features:** `{provenance.get('n_features')}`",
                    f"- **Peak VRAM:** `{provenance.get('peak_vram_gb', float('nan')):.3f} GB` | **Total 5-fold wall time:** `{provenance.get('total_wall_time_s', 0.0):.1f} s`",
                ]
            )
        lines.extend(
            [
                "",
                f"- **Gate B Passed:** `{gate_b_signoff['gate_b_passed']}` "
                f"(ubRMSE gain vs Raw SMAP: `{gate_b_signoff['cal_vs_smap_ubrmse_gain']:+.4f}`, "
                f"vs Pixel-Z LGBM 14d: `{gate_b_signoff['cal_vs_pz14_ubrmse_gain']:+.4f}`)",
                f"- **Physics & Consistency:** `pearson_r_9km >= 0.80` -> `{gate_b_signoff['pearson_r_9km_ge_0p80']}`, "
                f"`porosity_viol == 0` -> `{gate_b_signoff['zero_porosity_violations']}`, "
                f"`bullseye_jump < 0.005` -> `{gate_b_signoff['bullseye_jump_lt_0p005']}`",
            ]
        )

    out_m.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = out_m.with_name(out_m.name + ".tmp")
    tmp_m.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp_m, out_m)
    return payload


def export_v2_diagnostic_maps(
    exp_cfg: Any,
    checkpoints_dir: str | Path,
    out_npz: str | Path,
    tag: str = "_film_spca",
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Generate 4-regime (Dry P10, Median P50, Wet P95, Peak Storm) 1 km diagnostic maps across 5 folds."""
    from copy import deepcopy

    import torch

    from thesis_sm.eval.metrics import compute_porosity_violations
    from thesis_sm.modeling.dataset import PixelZGPUInputPreprocessor, PixelZTemporalDataset
    from thesis_sm.modeling.runtime import EMA, amp_autocast, bootstrap_environment, get_device, load_checkpoint
    from thesis_sm.modeling.train_v2 import _model_forward_pair, build_v2_model

    bootstrap_environment()
    dev = get_device(device)
    cdir = Path(exp_cfg.data.compiled_dir)
    ddir = Path(exp_cfg.data.downscale_dir)
    ckpt_root = Path(checkpoints_dir)

    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    t_len = int(meta["n_days"])
    h, w = map(int, meta["grid_shape"])
    dates = list(meta["dates"])
    dyn_names = list(meta["dynamic_base_names"])
    static_names = list(meta["static_names"])
    i_sm = dyn_names.index("sm_surface")
    i_pr = dyn_names.index("prcp")

    valid_mask = np.load(ddir / "valid_land_mask.npy").astype(bool)
    spatial_folds = np.load(cdir / "spatial_folds.npy").astype(np.int8)
    static_arr = np.load(cdir / "static_1km.npy").astype(np.float32)
    theta_sat = np.where(valid_mask, static_arr[static_names.index("theta_sat")], np.nan).astype(np.float32)

    dyn_mm = np.memmap(cdir / "dynamic_base.dat", dtype=np.float32, mode="r", shape=(t_len, len(dyn_names), h, w))
    daily_sm = np.empty(t_len, dtype=np.float64)
    daily_prcp = np.empty(t_len, dtype=np.float64)
    try:
        for t0 in range(0, t_len, 128):
            t1 = min(t_len, t0 + 128)
            daily_sm[t0:t1] = np.nanmean(np.asarray(dyn_mm[t0:t1, i_sm], dtype=np.float32)[:, valid_mask], axis=1)
            daily_prcp[t0:t1] = np.nanmean(np.asarray(dyn_mm[t0:t1, i_pr], dtype=np.float32)[:, valid_mask], axis=1)

        order_sm = np.argsort(daily_sm)
        t_dry = int(order_sm[int(round(0.10 * (t_len - 1)))])
        t_med = int(order_sm[int(round(0.50 * (t_len - 1)))])
        t_wet = int(order_sm[int(round(0.95 * (t_len - 1)))])
        t_storm = int(np.argmax(daily_prcp))
        day_indices = np.array([t_dry, t_med, t_wet, t_storm], dtype=np.int32)
        regime_names = np.array(["dry_p10", "median_p50", "wet_p95", "peak_storm"])
        sel_dates = np.array([dates[int(t)] for t in day_indices])

        smap_maps = np.stack([np.where(valid_mask, np.asarray(dyn_mm[int(t), i_sm], dtype=np.float32), np.nan) for t in day_indices], axis=0)
        prcp_maps = np.stack([np.where(valid_mask, np.asarray(dyn_mm[int(t), i_pr], dtype=np.float32), np.nan) for t in day_indices], axis=0)
    finally:
        del dyn_mm

    n_folds = int(exp_cfg.data.n_folds)
    fold_dirs = [(k, ckpt_root / f"cv5_fold_{k}{tag}" / "best.pt") for k in range(n_folds)]
    existing_folds = [(k, p) for k, p in fold_dirs if p.exists()]
    if not existing_folds:
        raise FileNotFoundError(f"No cv5_fold_*{tag}/best.pt checkpoints found under {ckpt_root}")

    use_amp = bool(exp_cfg.runtime.use_amp and dev.type == "cuda")
    pred_folds = np.full((len(existing_folds), len(day_indices), h, w), np.nan, dtype=np.float32)

    for idx_f, (k, ckpt_p) in enumerate(existing_folds):
        ckpt = load_checkpoint(ckpt_p, map_location="cpu")
        cfg_k = deepcopy(exp_cfg)
        ckpt_v2 = (ckpt.get("config") or {}).get("v2") or {}
        for attr in (
            "arch", "in_channels", "seq_len", "hidden_channels", "unet_channels",
            "temporal_dilations", "norm_groups", "pad_multiple", "temporal_dropout",
            "spatial_dropout", "use_static_film", "use_spca", "spca_mode", "static_noise_std", "static_dropout",
            "film_mode", "use_climate_prior", "prior_noise_std", "porosity_head_mode", "head_temperature",
            "extra_feature_dir", "extra_feature_channels",
        ):
            if attr in ckpt_v2:
                val = ckpt_v2[attr]
                if attr in ("unet_channels", "temporal_dilations"):
                    val = tuple(int(v) for v in val)
                elif attr == "extra_feature_channels":
                    val = tuple(str(v) for v in val)
                elif attr == "extra_feature_dir" and val is not None:
                    val = Path(val)
                setattr(cfg_k.v2, attr, val)

        eff_seq = 1 if cfg_k.v2.arch == "local_res_attn_unet" else int(cfg_k.v2.seq_len)
        use_cl = bool(cfg_k.runtime.use_channels_last and dev.type == "cuda" and eff_seq == 1)
        ds = PixelZTemporalDataset(
            compiled_dir=cdir,
            downscale_dir=ddir,
            val_fold=k,
            allowed_folds=(k,),
            seq_len=eff_seq,
            patch_size=cfg_k.v2.patch_size,
            slab_days=cfg_k.v2.slab_days,
            year_stratified=False,
            extra_feature_dir=cfg_k.v2.extra_feature_dir,
            extra_feature_channels=cfg_k.v2.extra_feature_channels,
        )
        preproc = PixelZGPUInputPreprocessor(ds, device=dev, channels_last=use_cl)
        model = build_v2_model(cfg_k, device=dev)
        if use_cl:
            model = model.to(memory_format=torch.channels_last)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        ema = EMA(model, decay=cfg_k.v2.ema_decay)
        if ckpt.get("ema_state_dict"):
            ema.load_state_dict(ckpt["ema_state_dict"])

        day_to_pos = {int(t): i for i, t in enumerate(day_indices.tolist())}
        with torch.inference_mode():
            with ema.average_parameters(model):
                for batch in ds.iter_full_grid_batches(
                    day_indices, batch_size=len(day_indices), pin_memory=(dev.type == "cuda")
                ):
                    gb = preproc.transform_full_grid_batch(batch["raw_seq"], day_idx=batch["day_idx"])
                    with amp_autocast(dev, enabled=use_amp):
                        p_phys, _ = _model_forward_pair(
                            model,
                            gb["x_seq"],
                            gb["theta_sat"],
                            gb["x_static"],
                            cfg_k.v2.use_static_film,
                            x_prior=gb.get("x_prior"),
                            use_climate_prior=cfg_k.v2.use_climate_prior,
                        )
                    arr = p_phys[:, 0].float().cpu().numpy()
                    arr[:, ~valid_mask] = np.nan
                    for b_i, d_val in enumerate(batch["day_idx"].tolist()):
                        pos = day_to_pos[int(d_val)]
                        pred_folds[idx_f, pos] = arr[b_i].astype(np.float32)

    pred_mean = np.mean(pred_folds, axis=0).astype(np.float32)
    pred_std = np.std(pred_folds, axis=0, ddof=0).astype(np.float32)
    delta_mean = (pred_mean - smap_maps).astype(np.float32)

    por = compute_porosity_violations(pred_mean, theta_sat, valid_mask)
    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.name + ".tmp")
    tmp_p.unlink(missing_ok=True)
    with tmp_p.open("wb") as f:
        np.savez_compressed(
            f,
            pred_phys_folds=pred_folds,
            pred_phys_mean=pred_mean,
            pred_phys_std=pred_std,
            delta_mean=delta_mean,
            smap_maps=smap_maps.astype(np.float32),
            prcp_maps=prcp_maps.astype(np.float32),
            theta_sat=theta_sat,
            valid_land_mask=valid_mask,
            spatial_folds=spatial_folds,
            regime_names=regime_names,
            day_indices=day_indices,
            dates=sel_dates,
            domain_mean_smap=np.array([daily_sm[int(t)] for t in day_indices], dtype=np.float32),
            domain_mean_prcp=np.array([daily_prcp[int(t)] for t in day_indices], dtype=np.float32),
        )
    os.replace(tmp_p, out_p)

    meta_out = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "npz_path": out_p.as_posix(),
        "n_folds_loaded": len(existing_folds),
        "fold_ids": [k for k, _ in existing_folds],
        "regimes": [
            {
                "regime": str(regime_names[i]),
                "day_idx": int(day_indices[i]),
                "date": str(sel_dates[i]),
                "domain_mean_smap": float(round(daily_sm[int(day_indices[i])], 5)),
                "domain_mean_prcp": float(round(daily_prcp[int(day_indices[i])], 3)),
                "domain_mean_pred_phys": float(round(float(np.nanmean(pred_mean[i][valid_mask])), 5)),
                "mean_interfold_std": float(round(float(np.nanmean(pred_std[i][valid_mask])), 5)),
            }
            for i in range(len(day_indices))
        ],
        "porosity_violations_mean_map": por,
    }
    meta_p = out_p.with_name(out_p.stem + "_meta.json")
    _atomic_write_json(meta_p, meta_out)
    return meta_out


def _load_eval_report_from_run_dir(run_dir: Path) -> dict[str, Any] | None:
    rep_p = run_dir / "eval_report.json"
    if rep_p.exists():
        with rep_p.open("r", encoding="utf-8") as f:
            rep = json.load(f)
    else:
        parq_files = sorted(run_dir.glob("preds_fold_*.parquet"))
        if not parq_files:
            return None
        dfs = [pd.read_parquet(p) for p in parq_files]
        df_all = pd.concat(dfs, ignore_index=True)
        pred_col = "pred_cal" if "pred_cal" in df_all.columns else ("pred" if "pred" in df_all.columns else "theta_phys")
        rep = evaluate_predictions_table(df_all, pred_col=pred_col, obs_col="obs", coarse_col="smap")

    # Attach 9km consistency if available in summary_9km_and_porosity.json
    s9_p = run_dir / "summary_9km_and_porosity.json"
    if "consistency_9km" not in rep and s9_p.exists():
        with s9_p.open("r", encoding="utf-8") as f:
            s9 = json.load(f)
        if "r2_9km" in s9:
            rep["consistency_9km"] = s9
    return rep


def build_exp01_ablation_report(
    ref_dir: str | Path,
    exp01_dir: str | Path,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compare all EXP-01 variants against the locked EXP-00 v2 reference (`cv5_film_spca_sfam`)."""
    ref_p = Path(ref_dir)
    e01_p = Path(exp01_dir)
    out_p = Path(out_dir) if out_dir is not None else e01_p
    out_p.mkdir(parents=True, exist_ok=True)

    ref_rep = _load_eval_report_from_run_dir(ref_p)
    if ref_rep is None:
        raise FileNotFoundError(f"Reference eval_report.json or preds_fold_*.parquet not found in {ref_p}")

    # Support nested cv5* dirs (e.g. exp01/mrms_6h/cv5_film_spca_sfam) or direct variant dirs
    cand_dirs: list[tuple[str, Path]] = []
    if e01_p.exists():
        for sub in sorted(e01_p.iterdir()):
            if not sub.is_dir():
                continue
            if (sub / "eval_report.json").exists() or list(sub.glob("preds_fold_*.parquet")):
                cand_dirs.append((sub.name, sub))
            else:
                for nested in sorted(sub.iterdir()):
                    if nested.is_dir() and (
                        (nested / "eval_report.json").exists() or list(nested.glob("preds_fold_*.parquet"))
                    ):
                        cand_dirs.append((f"{sub.name}/{nested.name}", nested))

    variants: dict[str, Any] = {}
    for label, cdir in cand_dirs:
        cand_rep = _load_eval_report_from_run_dir(cdir)
        if cand_rep is None:
            continue
        gate = check_promotion_gate(cand_rep, ref_rep)
        ov = cand_rep.get("overall", {})
        st_ns = cand_rep.get("station_summary", {}).get("non_soilscape", {})
        variants[label] = {
            "run_dir": str(cdir),
            "overall": ov,
            "station_non_soilscape": st_ns,
            "by_rain_regime": cand_rep.get("by_rain_regime", {}),
            "by_heavy_rain": cand_rep.get("by_heavy_rain", {}),
            "by_mrms_era": cand_rep.get("by_mrms_era", {}),
            "promotion_gate": gate,
        }

    ref_ov = ref_rep.get("overall", {})
    ref_st = ref_rep.get("station_summary", {}).get("non_soilscape", {})
    report = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reference_dir": str(ref_p),
        "reference_overall": ref_ov,
        "reference_station_non_soilscape": ref_st,
        "variants": variants,
    }
    _atomic_write_json(out_p / "exp01_ablation_report.json", report)

    lines = [
        "# EXP-01 Ablation & Promotion Gate Report",
        "",
        f"- **Reference (`cv5_film_spca_sfam`):** ubRMSE={ref_ov.get('ubrmse', float('nan')):.4f}, "
        f"RMSE={ref_ov.get('rmse', float('nan')):.4f}, Bias={ref_ov.get('bias', float('nan')):+.4f}, "
        f"R={ref_ov.get('r', float('nan')):.4f}, R²={ref_ov.get('r2', float('nan')):+.4f}, "
        f"StMed R²={ref_st.get('median_r_sq', float('nan')):.4f}",
        "",
        "| Variant | ubRMSE | ΔubRMSE | RMSE | Bias | R | R² | StMed R² | Folds Improved | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, v in variants.items():
        ov = v["overall"]
        st = v["station_non_soilscape"]
        g = v["promotion_gate"]
        lines.append(
            f"| {label} | {ov.get('ubrmse', float('nan')):.4f} | "
            f"{g.get('abs_ubrmse_gain', float('nan')):+.4f} | "
            f"{ov.get('rmse', float('nan')):.4f} | "
            f"{ov.get('bias', float('nan')):+.4f} | "
            f"{ov.get('r', float('nan')):.4f} | "
            f"{ov.get('r2', float('nan')):+.4f} | "
            f"{st.get('median_r_sq', float('nan')):.4f} | "
            f"{g.get('folds_improved_count', 0)}/5 | "
            f"{'PASS' if g.get('passed') else 'FAIL'} |"
        )
    md_tmp = out_p / "exp01_ablation_report.md.tmp"
    md_tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(md_tmp, out_p / "exp01_ablation_report.md")
    return report


def _collect_fold_wall_times(run_dir: Path, folds: list[str]) -> dict[str, float]:
    """Read `wall_time_s` from `summary_cv5_fold_*.json` in `run_dir` for the given fold keys."""
    times: dict[str, float] = {}
    for fk in folds:
        idx = fk.split("_")[-1]
        matches = sorted(run_dir.glob(f"summary_cv5_fold_{idx}*.json"))
        if not matches:
            continue
        try:
            data = json.loads(matches[0].read_text(encoding="utf-8"))
        except Exception:
            continue
        wt = data.get("wall_time_s")
        if isinstance(wt, (int, float)):
            times[fk] = float(wt)
    return times


def build_exp02_ablation_report(
    ref_dir: str | Path,
    exp02_dir: str | Path,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compare EXP-02 temporal-TCN variants (complete or early-terminated) against locked `cv5_film_spca_sfam`."""
    ref_p = Path(ref_dir)
    e02_p = Path(exp02_dir)
    out_p = Path(out_dir) if out_dir is not None else e02_p
    out_p.mkdir(parents=True, exist_ok=True)

    ref_rep = _load_eval_report_from_run_dir(ref_p)
    if ref_rep is None:
        raise FileNotFoundError(f"Reference eval_report.json or preds_fold_*.parquet not found in {ref_p}")

    cand_dirs: list[tuple[str, Path]] = []
    if e02_p.exists():
        for sub in sorted(e02_p.iterdir()):
            if not sub.is_dir() or sub.name.startswith("_"):
                continue
            if (sub / "eval_report.json").exists() or list(sub.glob("preds_fold_*.parquet")):
                cand_dirs.append((sub.name, sub))
            else:
                for nested in sorted(sub.iterdir()):
                    if nested.is_dir() and not nested.name.startswith("_") and (
                        (nested / "eval_report.json").exists() or list(nested.glob("preds_fold_*.parquet"))
                    ):
                        cand_dirs.append((f"{sub.name}/{nested.name}", nested))

    ref_folds = ref_rep.get("by_fold", {})
    variants: dict[str, Any] = {}
    for label, cdir in cand_dirs:
        cand_rep = _load_eval_report_from_run_dir(cdir)
        if cand_rep is None:
            continue
        gate = check_promotion_gate(cand_rep, ref_rep)
        ov = cand_rep.get("overall", {})
        st_ns = cand_rep.get("station_summary", {}).get("non_soilscape", {})
        completed_folds = sorted(cand_rep.get("by_fold", {}).keys())
        n_done = len(completed_folds)

        cand_times = _collect_fold_wall_times(cdir, completed_folds)
        ref_times = _collect_fold_wall_times(ref_p, completed_folds)
        wall_total = sum(cand_times.values()) if cand_times else None
        ref_wall_matched = sum(ref_times.values()) if ref_times else None

        if n_done < 5:
            status = f"TERMINATED_EARLY ({n_done}/5 folds)"
            matched_ref_folds = [ref_folds[f] for f in completed_folds if f in ref_folds]
            if len(matched_ref_folds) == 1:
                matched_ref_ov = dict(matched_ref_folds[0])
            elif matched_ref_folds:
                matched_ref_ov = {
                    k: float(np.mean([float(m[k]) for m in matched_ref_folds if k in m]))
                    for k in ("ubrmse", "rmse", "bias", "r", "r2")
                }
            else:
                matched_ref_ov = dict(ref_rep.get("overall", {}))
            matched_gain = (
                float(matched_ref_ov["ubrmse"]) - float(ov["ubrmse"])
                if ("ubrmse" in matched_ref_ov and "ubrmse" in ov)
                else float("nan")
            )
            gate = dict(gate)
            gate["passed"] = False
            gate["terminated_early"] = True
        else:
            status = "COMPLETE (5/5 folds)"
            matched_ref_ov = dict(ref_rep.get("overall", {}))
            matched_gain = float(gate.get("abs_ubrmse_gain", float("nan")))

        variants[label] = {
            "run_dir": str(cdir),
            "status": status,
            "completed_folds": completed_folds,
            "n_folds_completed": n_done,
            "wall_time_s_total": wall_total,
            "ref_wall_time_s_matched": ref_wall_matched,
            "matched_ref_overall": matched_ref_ov,
            "matched_abs_ubrmse_gain": matched_gain,
            "overall": ov,
            "station_non_soilscape": st_ns,
            "by_rain_regime": cand_rep.get("by_rain_regime", {}),
            "by_heavy_rain": cand_rep.get("by_heavy_rain", {}),
            "promotion_gate": gate,
        }

    ref_ov = ref_rep.get("overall", {})
    ref_st = ref_rep.get("station_summary", {}).get("non_soilscape", {})
    report = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reference_dir": str(ref_p),
        "reference_overall": ref_ov,
        "reference_station_non_soilscape": ref_st,
        "variants": variants,
    }
    _atomic_write_json(out_p / "exp02_ablation_report.json", report)

    lines = [
        "# EXP-02 Ablation & Promotion Gate Report",
        "",
        f"- **Reference (`cv5_film_spca_sfam`, 5-fold):** ubRMSE={ref_ov.get('ubrmse', float('nan')):.4f}, "
        f"RMSE={ref_ov.get('rmse', float('nan')):.4f}, Bias={ref_ov.get('bias', float('nan')):+.4f}, "
        f"R={ref_ov.get('r', float('nan')):.4f}, R²={ref_ov.get('r2', float('nan')):+.4f}, "
        f"StMed R²={ref_st.get('median_r_sq', float('nan')):.4f}",
        "",
        "| Variant | Folds | ubRMSE | ΔubRMSE (matched) | RMSE | Bias | R | R² | StMed R² | Wall (s) | Status / Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, v in variants.items():
        ov = v["overall"]
        st = v["station_non_soilscape"]
        g = v["promotion_gate"]
        wt = v.get("wall_time_s_total")
        wt_str = f"{wt:.1f}s" if isinstance(wt, (int, float)) else "—"
        gate_str = f"{v['status']} (FAIL)" if v["n_folds_completed"] < 5 else ("PASS" if g.get("passed") else "FAIL")
        lines.append(
            f"| {label} | {v['n_folds_completed']}/5 | {ov.get('ubrmse', float('nan')):.4f} | "
            f"{v.get('matched_abs_ubrmse_gain', float('nan')):+.4f} | "
            f"{ov.get('rmse', float('nan')):.4f} | "
            f"{ov.get('bias', float('nan')):+.4f} | "
            f"{ov.get('r', float('nan')):.4f} | "
            f"{ov.get('r2', float('nan')):+.4f} | "
            f"{st.get('median_r_sq', float('nan')):.4f} | "
            f"{wt_str} | {gate_str} |"
        )
    md_tmp = out_p / "exp02_ablation_report.md.tmp"
    md_tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(md_tmp, out_p / "exp02_ablation_report.md")
    return report
