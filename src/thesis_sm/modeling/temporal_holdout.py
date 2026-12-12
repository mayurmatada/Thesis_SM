"""Single train-2015–2024 / test-2025 evaluation for the locked EXP-00 v2 champion."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from thesis_sm.eval.diagnostics import _atomic_write_json, evaluate_predictions_table
from thesis_sm.modeling.config import ExperimentConfig
from thesis_sm.modeling.pixel_climatology import build_pixel_climatology
from thesis_sm.modeling.pixelz_lgbm import FORCING_CHANNELS
from thesis_sm.modeling.runtime import FileProgressLogger, MLflowRunLogger, ensure_mlflow_ui_running
from thesis_sm.io_utils import apply_skew_transform


FEATURE_TEMPORAL_SUPPORT = (
    "Retrospective inputs retained: centered NDVI smoothing, MCD43A4 temporal compositing, and "
    "symmetric Step 4A LST reconstruction. This is interannual generalization, not a causal/real-time forecast test."
)
RUN_DIR_NAME = "temporal_holdout_train_2015_2024_test_2025"


def temporal_time_indices(
    date_values: Sequence[str],
    exp_cfg: ExperimentConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact train/test indices and reject compiled dates outside the configured ranges."""
    split = exp_cfg.temporal_holdout
    train_start = dt.date.fromisoformat(split.train_start_date)
    train_end = dt.date.fromisoformat(split.train_end_date)
    test_start = dt.date.fromisoformat(split.test_start_date)
    test_end = dt.date.fromisoformat(split.test_end_date)

    parsed = [dt.date.fromisoformat(str(value)[:10]) for value in date_values]
    if any(right <= left for left, right in zip(parsed, parsed[1:])):
        raise ValueError("Compiled dates must be strictly increasing and unique")

    train = np.asarray([i for i, d in enumerate(parsed) if train_start <= d <= train_end], dtype=np.int64)
    test = np.asarray([i for i, d in enumerate(parsed) if test_start <= d <= test_end], dtype=np.int64)
    assigned = set(train.tolist()) | set(test.tolist())
    outside = [str(date_values[i]) for i in range(len(parsed)) if i not in assigned]
    if outside:
        raise ValueError(
            f"{len(outside)} compiled dates fall outside the configured temporal split; "
            f"first unassigned date: {outside[0]}"
        )
    if train.size == 0 or test.size == 0:
        raise ValueError("Configured temporal train and test ranges must both contain compiled dates")
    return train, test


def _channel_stats(
    values: np.ndarray,
    name: str,
    log1p_set: set[str],
    log_static_set: set[str],
) -> dict[str, float]:
    transformed = apply_skew_transform(values, name, log1p_set, log_static_set)
    finite = transformed[np.isfinite(transformed)].astype(np.float64, copy=False)
    if finite.size == 0:
        return {"mean": 0.0, "std": 1.0}
    mean = float(np.mean(finite, dtype=np.float64))
    std = float(np.std(finite, dtype=np.float64))
    return {"mean": mean, "std": max(std, 1e-6)}


def build_temporal_scalers(
    compiled_dir: str | Path,
    downscale_dir: str | Path,
    train_time_indices: Sequence[int],
    out_path: str | Path,
    chunk_days: int = 32,
    log_path: str | Path = Path("/tmp/thesis_sm_progress.log"),
    overwrite: bool = False,
) -> Path:
    """Fit spatially pooled input scalers using training dates only."""
    cdir = Path(compiled_dir)
    ddir = Path(downscale_dir)
    target_path = Path(out_path)
    index_arr = np.asarray(train_time_indices, dtype=np.int64)
    if index_arr.ndim != 1 or index_arr.size == 0 or np.unique(index_arr).size != index_arr.size:
        raise ValueError("train_time_indices must be a non-empty one-dimensional sequence without duplicates")
    if chunk_days < 1:
        raise ValueError("chunk_days must be >= 1")

    meta = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))
    ds_meta = json.loads((ddir / "metadata.json").read_text(encoding="utf-8"))
    n_days = int(meta["n_days"])
    h, w = map(int, meta["grid_shape"])
    if np.any(index_arr < 0) or np.any(index_arr >= n_days):
        raise ValueError(f"train_time_indices must be within [0, {n_days})")
    valid_mask = np.load(ddir / "valid_land_mask.npy").astype(bool)
    dynamic_names = list(meta["dynamic_base_names"])
    lst_names = list(meta["lst_recon_4a_names"])
    static_names = list(meta["static_names"])
    static_channels = list(ds_meta["static_channels"])
    log1p_set = set(ds_meta.get("log1p_channels", []))
    log_static_set = set(ds_meta.get("log_static_channels", []))
    dyn_pos = {name: i for i, name in enumerate(dynamic_names)}
    lst_pos = {name: i for i, name in enumerate(lst_names)}

    for name in FORCING_CHANNELS:
        if name != "lst_imputed_mask" and name not in dyn_pos and name not in lst_pos:
            raise KeyError(f"Temporal scaler source channel is missing: {name}")
    missing_static = [name for name in static_channels if name not in static_names]
    if missing_static:
        raise KeyError(f"Static scaler source channels are missing: {missing_static}")

    metadata_path = target_path.with_name(target_path.stem + "_metadata.json")
    requested_meta = {
        "train_time_indices": index_arr.tolist(),
        "chunk_days": int(chunk_days),
    }
    if not overwrite and target_path.exists():
        if not metadata_path.exists():
            raise ValueError(f"Temporal scaler metadata is missing beside {target_path}; set overwrite=True to rebuild")
        existing_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing_meta != requested_meta:
            raise ValueError(f"Existing temporal scalers do not match the requested train dates: {target_path}")
        return target_path

    dyn_mm = np.memmap(
        cdir / "dynamic_base.dat",
        dtype=np.float32,
        mode="r",
        shape=(n_days, len(dynamic_names), h, w),
    )
    lst_mm = np.memmap(
        cdir / "lst_recon_4a.dat",
        dtype=np.float32,
        mode="r",
        shape=(n_days, len(lst_names), h, w),
    )
    n_chunks = int(math.ceil(index_arr.size / chunk_days))
    totals: dict[str, list[float]] = {
        name: [0.0, 0.0, 0.0] for name in FORCING_CHANNELS if name != "lst_imputed_mask"
    }
    with FileProgressLogger("temporal-holdout-scalers", n_chunks + 1, log_path=log_path) as progress:
        for step, i0 in enumerate(range(0, index_arr.size, chunk_days), start=1):
            days = index_arr[i0 : i0 + chunk_days]
            dyn_chunk = np.asarray(dyn_mm[days], dtype=np.float32)
            lst_chunk = np.asarray(lst_mm[days], dtype=np.float32)
            for name in totals:
                if name in dyn_pos:
                    values = dyn_chunk[:, dyn_pos[name], :, :][:, valid_mask]
                else:
                    values = lst_chunk[:, lst_pos[name], :, :][:, valid_mask]
                values = apply_skew_transform(values, name, log1p_set, log_static_set)
                finite = values[np.isfinite(values)].astype(np.float64, copy=False)
                if finite.size:
                    state = totals[name]
                    state[0] += float(finite.size)
                    state[1] += float(np.sum(finite, dtype=np.float64))
                    state[2] += float(np.dot(finite, finite))
            progress.step(step, note=f"training date indices {int(days[0])}..{int(days[-1])}")
        del dyn_mm, lst_mm

        fitted: dict[str, dict[str, float]] = {}
        for name, (count, value_sum, square_sum) in totals.items():
            if count == 0:
                fitted[name] = {"mean": 0.0, "std": 1.0}
            else:
                mean = value_sum / count
                variance = max(square_sum / count - mean * mean, 1e-12)
                fitted[name] = {"mean": mean, "std": max(math.sqrt(variance), 1e-6)}
        fitted["lst_imputed_mask"] = {"mean": 0.0, "std": 1.0}

        static_arr = np.load(cdir / "static_1km.npy", mmap_mode="r")
        for name in static_channels:
            channel = np.asarray(static_arr[static_names.index(name), valid_mask], dtype=np.float32)
            fitted[name] = _channel_stats(channel, name, log1p_set, log_static_set)
        del static_arr
        progress.step(n_chunks + 1, note="fitted static channels")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_name(target_path.name + ".tmp")
    temp_path.write_text(
        json.dumps({f"fold_{fold}": fitted for fold in range(int(ds_meta.get("n_folds", 5)))}, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temp_path, target_path)
    _atomic_write_json(metadata_path, requested_meta)
    return target_path


def _write_markdown(report: dict[str, Any], out_path: Path) -> None:
    phys = report["pooled_phys"]["overall"]
    cal = report["pooled_cal"]["overall"]
    phys_station = report["pooled_phys"]["station_summary"]["non_soilscape"]
    cal_station = report["pooled_cal"]["station_summary"]["non_soilscape"]
    consistency = report.get("consistency_9km", {})
    lines = [
        "# EXP-00 v2 Temporal Holdout",
        "",
        "- Champion: `cv5_film_spca_sfam`",
        f"- Training dates: {report['train_period']['start']} through {report['train_period']['end']}",
        f"- Test dates: {report['test_period']['start']} through {report['test_period']['end']}",
        "",
        "## Pooled held-out observations",
        "",
        "| Prediction | N | ubRMSE | RMSE | Bias | R | R² |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Physical | {phys['n']} | {phys['ubrmse']:.5f} | {phys['rmse']:.5f} | {phys['bias']:+.5f} | {phys['r']:.4f} | {phys['r2']:.4f} |",
        f"| Sensor-calibrated | {cal['n']} | {cal['ubrmse']:.5f} | {cal['rmse']:.5f} | {cal['bias']:+.5f} | {cal['r']:.4f} | {cal['r2']:.4f} |",
        "",
        "## Median station metrics (34 non-SOILSCAPE stations)",
        "",
        "| Prediction | ubRMSE | RMSE | Bias | R | R² | Anomaly R² |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Physical | {phys_station['median_ubrmse']:.5f} | {phys_station['median_rmse']:.5f} | {phys_station['median_bias']:+.5f} | {phys_station['median_r']:.4f} | {phys_station['median_r_sq']:.4f} | {phys_station['median_r2_anom']:.4f} |",
        f"| Sensor-calibrated | {cal_station['median_ubrmse']:.5f} | {cal_station['median_rmse']:.5f} | {cal_station['median_bias']:+.5f} | {cal_station['median_r']:.4f} | {cal_station['median_r_sq']:.4f} | {cal_station['median_r2_anom']:.4f} |",
        "",
        "## 9-km consistency",
        "",
        f"- Pearson R: {consistency.get('pearson_r_9km', float('nan')):.4f}",
        f"- RMSE: {consistency.get('rmse_9km', float('nan')):.5f}",
        "",
        f"Test-year calibrated ubRMSE: **{cal['ubrmse']:.5f} m³/m³**.",
        "",
        FEATURE_TEMPORAL_SUPPORT,
        "",
        "Predictions: `Outputs/Step4B/exp00_v2/temporal_holdout_sfam/temporal_holdout_train_2015_2024_test_2025/preds_temporal_holdout.parquet`",
        "",
    ]
    temp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    temp_path.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temp_path, out_path)


def _log_aggregate_metrics(
    exp_cfg: ExperimentConfig,
    report: dict[str, Any],
    report_path: Path,
    markdown_path: Path,
    mlflow_port: int,
) -> None:
    phys = report["pooled_phys"]["overall"]
    cal = report["pooled_cal"]["overall"]
    phys_station = report["pooled_phys"]["station_summary"]["non_soilscape"]
    cal_station = report["pooled_cal"]["station_summary"]["non_soilscape"]
    metrics = {
        "test/phys_ubrmse": float(phys["ubrmse"]),
        "test/phys_rmse": float(phys["rmse"]),
        "test/phys_bias": float(phys["bias"]),
        "test/phys_r2": float(phys["r2"]),
        "test/cal_ubrmse": float(cal["ubrmse"]),
        "test/cal_rmse": float(cal["rmse"]),
        "test/cal_bias": float(cal["bias"]),
        "test/cal_r2": float(cal["r2"]),
        "test/phys_station_median_r2": float(phys_station["median_r_sq"]),
        "test/phys_station_median_anomaly_r2": float(phys_station["median_r2_anom"]),
        "test/cal_station_median_r2": float(cal_station["median_r_sq"]),
        "test/cal_station_median_anomaly_r2": float(cal_station["median_r2_anom"]),
    }
    with MLflowRunLogger(
        tracking_db=exp_cfg.data.mlflow_db,
        experiment_name=exp_cfg.runtime.mlflow_experiment,
        run_name="temporal_holdout_train_2015_2024_test_2025_aggregate",
        progress_log_path=exp_cfg.runtime.progress_log_path,
        port=mlflow_port,
    ) as mlog:
        mlog.log_params(
            {
                "mode": "temporal_holdout_aggregate",
                "train_start_date": exp_cfg.temporal_holdout.train_start_date,
                "train_end_date": exp_cfg.temporal_holdout.train_end_date,
                "test_start_date": exp_cfg.temporal_holdout.test_start_date,
                "test_end_date": exp_cfg.temporal_holdout.test_end_date,
                "test_observations": int(cal["n"]),
            }
        )
        mlog.log_metrics(metrics)
        mlog.log_artifact(report_path)
        mlog.log_artifact(markdown_path)


def run_temporal_holdout(
    exp_cfg: ExperimentConfig,
    smoke_test: bool = False,
    resume: bool = False,
    overwrite: bool = False,
    overwrite_preprocessing: bool = False,
    show_progress: bool = True,
    launch_mlflow_ui: bool = True,
    mlflow_port: int = 5000,
) -> dict[str, Any]:
    """Train the locked champion on the configured training years and test on the held-out period."""
    from thesis_sm.modeling.train_v2 import train_v2_fold

    compiled_dir = exp_cfg.data.compiled_dir
    downscale_dir = exp_cfg.data.downscale_dir
    run_dir = exp_cfg.data.outputs_dir / RUN_DIR_NAME
    checkpoint_dir = exp_cfg.data.checkpoints_dir / RUN_DIR_NAME
    run_dir.mkdir(parents=True, exist_ok=True)

    if launch_mlflow_ui:
        ui = ensure_mlflow_ui_running(exp_cfg.data.mlflow_db, port=mlflow_port)
        if ui["status"] in ("started", "already_running"):
            print(f"MLflow UI: {ui['url']} ({ui['status']})", flush=True)
        else:
            print(f"MLflow UI unavailable ({ui['status']}); run `{ui['command']}` manually", flush=True)

    with (compiled_dir / "metadata.json").open("r", encoding="utf-8") as file:
        compiled_meta = json.load(file)
    train_indices, test_indices = temporal_time_indices(compiled_meta["dates"], exp_cfg)
    scaler_path = run_dir / "temporal_scalers.json"
    pixel_clim_path = run_dir / "pixel_clim_train_2015_2024.npz"
    build_temporal_scalers(
        compiled_dir=compiled_dir,
        downscale_dir=downscale_dir,
        train_time_indices=train_indices,
        out_path=scaler_path,
        chunk_days=exp_cfg.temporal_holdout.preprocessing_chunk_days,
        log_path=exp_cfg.runtime.progress_log_path,
        overwrite=overwrite_preprocessing,
    )
    build_pixel_climatology(
        compiled_dir=compiled_dir,
        downscale_dir=downscale_dir,
        out_path=pixel_clim_path,
        chunk_t=exp_cfg.temporal_holdout.preprocessing_chunk_days,
        overwrite=overwrite_preprocessing,
        log_path=exp_cfg.runtime.progress_log_path,
        time_indices=train_indices,
    )

    summary = train_v2_fold(
        exp_cfg,
        fold=0,
        mode="temporal_holdout",
        ckpt_dir=checkpoint_dir,
        out_dir=run_dir,
        smoke_test=smoke_test,
        resume=resume,
        overwrite=overwrite,
        enable_mlflow=True,
        show_progress=show_progress,
        mlflow_port=mlflow_port,
        train_time_indices=train_indices,
        eval_time_indices=test_indices,
        scalers_path=scaler_path,
        pixel_clim_path=pixel_clim_path,
    )

    pred_path = Path(summary["preds_path"])
    predictions = pd.read_parquet(pred_path)
    report_phys = evaluate_predictions_table(predictions, pred_col="pred_phys")
    report_cal = evaluate_predictions_table(predictions, pred_col="pred_cal")
    report: dict[str, Any] = {
        "protocol": "single-year temporal holdout",
        "train_period": {
            "start": exp_cfg.temporal_holdout.train_start_date,
            "end": exp_cfg.temporal_holdout.train_end_date,
        },
        "test_period": {
            "start": exp_cfg.temporal_holdout.test_start_date,
            "end": exp_cfg.temporal_holdout.test_end_date,
        },
        "test_year": dt.date.fromisoformat(exp_cfg.temporal_holdout.test_start_date).year,
        "feature_temporal_support": FEATURE_TEMPORAL_SUPPORT,
        "pooled_phys": report_phys,
        "pooled_cal": report_cal,
        "station_summary": report_cal.get("station_summary", {}),
        "consistency_9km": summary.get("final_metrics", {}).get("consistency_9km", {}),
        "run_summary": summary,
    }
    report_path = run_dir / "temporal_holdout_report.json"
    markdown_path = run_dir / "temporal_holdout_report.md"
    _atomic_write_json(report_path, report)
    _write_markdown(report, markdown_path)
    _atomic_write_json(
        run_dir / "run_manifest.json",
        {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "seed": exp_cfg.runtime.seed,
            "param_count": summary.get("param_count"),
            "peak_vram_gb": summary.get("peak_vram_gb"),
            "wall_time_s_by_fold": {str(report["test_year"]): summary.get("wall_time_s")},
            "n_features": len(predictions.columns),
            "feature_names": [str(column) for column in predictions.columns if column.endswith("_z") or column in FORCING_CHANNELS],
            "config": exp_cfg.to_dict(),
            "mode": "temporal_holdout",
            "train_period": report["train_period"],
            "test_period": report["test_period"],
            "run_dir": run_dir.as_posix(),
            "report_path": report_path.as_posix(),
            "markdown_report_path": markdown_path.as_posix(),
            "predictions_path": pred_path.as_posix(),
        },
    )
    _log_aggregate_metrics(exp_cfg, report, report_path, markdown_path, mlflow_port)
    print(
        f"Temporal holdout complete: n={report_cal['overall']['n']:,} "
        f"cal_ubRMSE={report_cal['overall']['ubrmse']:.5f} "
        f"station_median_R2={report_cal['station_summary']['non_soilscape']['median_r_sq']:.4f}",
        flush=True,
    )
    print(f"Report: {report_path}", flush=True)
    return report
