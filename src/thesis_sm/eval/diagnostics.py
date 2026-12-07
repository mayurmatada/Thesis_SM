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
    for net in PRIMARY_NETWORKS:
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


def build_v2_comparison_report(
    v2_run_dir: str | Path,
    out_json: str | Path,
    out_md: str | Path | None = None,
    baselines_dir: str | Path = Path("Outputs/Step4B/baselines"),
    v2_baselines_dir: str | Path = Path("Outputs/Step4B/exp00_v2/baselines"),
) -> dict[str, Any]:
    """Build unified 5-fold comparison JSON & Markdown across Raw SMAP, Legacy LGBM, Pixel-Z LGBM, and EXP-00 v2."""
    rdir = Path(v2_run_dir)
    bdir = Path(baselines_dir)
    vbdir = Path(v2_baselines_dir)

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

    lgbm_preds_path = bdir / "stage1_lgbm_station_preds.parquet"
    lgbm_legacy_metrics_path = bdir / "stage1_lgbm_5fold_metrics.json"
    if lgbm_preds_path.exists():
        df_lg = pd.read_parquet(lgbm_preds_path)
        if {"network", "station_id"}.issubset(df_lg.columns):
            df_lg_clean = df_lg[~((df_lg["network"] == "ARM") & (df_lg["station_id"] == "Tyro"))].reset_index(drop=True)
        else:
            df_lg_clean = df_lg
        rep_lg_clean = evaluate_predictions_table(df_lg_clean)
        legacy_extra: dict[str, Any] = {}
        if lgbm_legacy_metrics_path.exists():
            with lgbm_legacy_metrics_path.open("r", encoding="utf-8") as f:
                leg_raw = json.load(f)
            legacy_extra["legacy_pre_tyro_exclusion"] = leg_raw.get("overall", {})
        models["legacy_stage1_lgbm_clean"] = _summarize_model_entry(
            "Legacy Stage 1 LGBM (clean parity)", rep_lg_clean, extra=legacy_extra
        )

    for key_name, label, fname in (
        ("pixelz_lgbm_1d", "Pixel-Z LGBM (1d, 25f)", "pixelz_lgbm_1d_5fold_metrics.json"),
        ("pixelz_lgbm_14d", "Pixel-Z LGBM (14d, 50f)", "pixelz_lgbm_14d_5fold_metrics.json"),
    ):
        p = vbdir / fname
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                rep_pz = json.load(f)
            models[key_name] = _summarize_model_entry(label, rep_pz)

    c9 = v2_rep.get("consistency_9km", {})
    por = v2_rep.get("porosity_violations", {})
    v2_extra = {
        "consistency_9km": c9,
        "porosity_violations": por,
        "bullseye_jump_mean": v2_rep.get("bullseye_jump_mean"),
        "spca_params_by_fold": v2_rep.get("spca_params_by_fold", {}),
    }
    if "report_phys" in v2_rep:
        models["exp00_v2_theta_phys"] = _summarize_model_entry("EXP-00 v2 (theta_phys)", v2_rep["report_phys"], extra=v2_extra)
    else:
        models["exp00_v2_theta_phys"] = _summarize_model_entry("EXP-00 v2 (theta_phys)", v2_rep, extra=v2_extra)
    if "report_cal" in v2_rep:
        models["exp00_v2_pred_cal"] = _summarize_model_entry("EXP-00 v2 (pred_cal, SPCA)", v2_rep["report_cal"], extra=v2_extra)

    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "v2_run_dir": str(rdir),
        "models": models,
    }
    out_j = Path(out_json)
    _atomic_write_json(out_j, payload)

    out_m = Path(out_md) if out_md is not None else out_j.with_suffix(".md")
    lines: list[str] = [
        "# EXP-00 v2 5-Fold Spatial Cross-Validation Comparison",
        "",
        f"Generated: `{payload['created_utc']}` | Run dir: `{rdir.as_posix()}`",
        "",
        "## Overall 5-Fold Parity Table (`n = 135,771`, excluding `ARM:Tyro`)",
        "",
        "| Model | n | ubRMSE | RMSE | Bias | R | R² | StMed R² | StMean ubRMSE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_key in (
        "raw_smap_l4_clean",
        "legacy_stage1_lgbm_clean",
        "pixelz_lgbm_1d",
        "pixelz_lgbm_14d",
        "exp00_v2_theta_phys",
        "exp00_v2_pred_cal",
    ):
        if m_key not in models:
            continue
        m = models[m_key]
        lines.append(
            f"| {m['label']} | {m['n']:,} | {m['ubrmse']:.4f} | {m['rmse']:.4f} | "
            f"{m['bias']:+.4f} | {m['r']:.4f} | {m['r2']:+.4f} | "
            f"{m['st_med_r2']:.4f} | {m['st_mean_ubrmse']:.4f} |"
        )

    if "legacy_stage1_lgbm_clean" in models and "legacy_pre_tyro_exclusion" in models["legacy_stage1_lgbm_clean"]:
        leg = models["legacy_stage1_lgbm_clean"]["legacy_pre_tyro_exclusion"]
        lines.extend(
            [
                "",
                f"> Note: Legacy Stage 1 LGBM pre-exclusion (`n={leg.get('n', 0):,}` including `ARM:Tyro`): "
                f"`ubRMSE={leg.get('ubrmse', float('nan')):.4f}`, `R={leg.get('r', float('nan')):.4f}`.",
            ]
        )

    if c9:
        lines.extend(
            [
                "",
                "## Physics & Consistency Checks (`EXP-00 v2`)",
                "",
                f"- **9 km consistency (`theta_phys` vs `sm_surface`):** `pearson_r_9km = {c9.get('pearson_r_9km', float('nan')):.4f}`, "
                f"`R2_9km = {c9.get('r2_9km', float('nan')):+.4f}`, `rmse_9km = {c9.get('rmse_9km', float('nan')):.4f}`",
                f"- **Porosity violations:** `max_frac = {por.get('frac_total_violation', float('nan')):.6f}`",
                f"- **Bullseye jump mean:** `{v2_rep.get('bullseye_jump_mean', float('nan')):.6f}`",
            ]
        )

    spca_folds = v2_rep.get("spca_params_by_fold", {})
    if spca_folds:
        lines.extend(["", "## Learned SPCA Parameters by Outer Fold", "", "| Fold | scale_mp | shift_mp |", "| :--- | ---: | ---: |"])
        for fk in sorted(spca_folds.keys()):
            sp = spca_folds[fk]
            lines.append(f"| {fk} | {sp['scale_mp']:.4f} | {sp['shift_mp']:+.4f} |")

    out_m.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = out_m.with_name(out_m.name + ".tmp")
    tmp_m.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp_m, out_m)
    return payload
