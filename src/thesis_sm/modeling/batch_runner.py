"""Automated Colab/local batch runner with two-stage Fold 0+1 gate, resume, and Drive sync."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd
import yaml

from thesis_sm.modeling.config import (
    ExperimentConfig,
    ExtraSidecarConfig,
    apply_region_config_to_experiment,
    load_experiment_config,
)
from thesis_sm.modeling.runtime import flush_drive_sync, sync_artifacts_to_drive
from thesis_sm.modeling.train_v2 import compute_error_decomposition, train_v2_fold


DEFAULT_CHAMPION_FOLD_UBRMSE: dict[int, float] = {
    0: 0.06829,
    1: 0.06829,
    2: 0.06829,
    3: 0.06829,
    4: 0.06829,
}


def _extract_fold_ubrmse(summary: dict[str, Any]) -> float:
    fm = summary.get("final_metrics", {})
    if "cal_ubrmse" in fm:
        return float(fm["cal_ubrmse"])
    if "ubrmse" in fm:
        return float(fm["ubrmse"])
    ed = summary.get("error_decomposition", {})
    return float(ed.get("cal_ubrmse", float("inf")))


def _apply_experiment_overrides(base_cfg: ExperimentConfig, exp_spec: dict[str, Any]) -> ExperimentConfig:
    cfg = copy.deepcopy(base_cfg)
    exp_id = str(exp_spec["id"])
    cfg.name = exp_id
    if "description" in exp_spec:
        cfg.description = str(exp_spec["description"])

    out_root = Path(exp_spec.get("outputs_root", "Outputs/Step4B/colab_mega"))
    ckpt_root = Path(exp_spec.get("checkpoints_root", "Checkpoints/Step4B/colab_mega"))
    cfg.data.outputs_dir = out_root / exp_id
    cfg.data.checkpoints_dir = ckpt_root / exp_id

    v2_ov = exp_spec.get("v2", {}) or {}
    gate_path_val = v2_ov.get("extra_static_gate_path")
    for k, v in v2_ov.items():
        if k == "extra_static_gate_path":
            continue
        elif k == "extra_sidecars":
            cfg.v2.extra_sidecars = tuple(
                sc if isinstance(sc, ExtraSidecarConfig) else ExtraSidecarConfig(**sc)
                for sc in v
            )
        elif k == "extra_static_path":
            cfg.v2.extra_static_path = Path(v) if v is not None else None
        elif k == "extra_static_channels":
            cfg.v2.extra_static_channels = tuple(str(c) for c in v)
        elif k == "unet_channels":
            cfg.v2.unet_channels = tuple(int(c) for c in v)
        elif hasattr(cfg.v2, k):
            setattr(cfg.v2, k, v)

    if cfg.v2.extra_static_path is not None and (not cfg.v2.extra_static_channels) and gate_path_val:
        est_p = Path(cfg.v2.extra_static_path)
        gate_candidates = [Path(gate_path_val), est_p.parent / "static_gate.json"]
        loaded_ch: tuple[str, ...] = ()
        if est_p.exists():
            for gp in gate_candidates:
                if gp.exists():
                    g_data = json.loads(gp.read_text(encoding="utf-8"))
                    loaded_ch = tuple(str(c) for c in g_data.get("passing_channels", []))
                    break
        if loaded_ch and est_p.exists():
            cfg.v2.extra_static_channels = loaded_ch
        else:
            cfg.v2.extra_static_path = None
            cfg.v2.extra_static_channels = ()

    rt_ov = exp_spec.get("runtime", {}) or {}
    for k, v in rt_ov.items():
        if k == "drive_sync_dir":
            cfg.runtime.drive_sync_dir = Path(v) if v is not None else None
        elif k == "tensorboard_dir":
            cfg.runtime.tensorboard_dir = Path(v) if v is not None else None
        elif hasattr(cfg.runtime, k):
            setattr(cfg.runtime, k, v)
    return cfg


def passes_screen_gate(
    fold0_summary: dict[str, Any],
    fold1_summary: dict[str, Any],
    champion_fold_ubrmse: dict[int, float] = DEFAULT_CHAMPION_FOLD_UBRMSE,
    tolerance: float = 0.0,
) -> bool:
    """Return True iff both Fold 0 and Fold 1 beat the locked champion within `tolerance`."""
    u0 = _extract_fold_ubrmse(fold0_summary)
    u1 = _extract_fold_ubrmse(fold1_summary)
    c0 = float(champion_fold_ubrmse.get(0, 0.06829))
    c1 = float(champion_fold_ubrmse.get(1, 0.06829))
    return (u0 < c0 + tolerance) and (u1 < c1 + tolerance)


def write_mega_leaderboard(rows: Sequence[dict[str, Any]], out_path: Path) -> Path:
    """Write Markdown leaderboard with §5 error-decomposition columns."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "| Experiment | Arch | cal_ubRMSE | within_ubRMSE | between_std | Bias | R²_9km | Do-No-Harm | Status |\n"
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |\n"
    )
    lines = [header]
    for r in rows:
        def _fmt(v: Any, fmt: str = ".5f") -> str:
            if v is None:
                return "—"
            try:
                return format(float(v), fmt)
            except (TypeError, ValueError):
                return str(v)

        dnh = (
            f"{r['do_no_harm_stations']}/{r['total_stations']}"
            if r.get("do_no_harm_stations") is not None and r.get("total_stations") is not None
            else "—"
        )
        lines.append(
            f"| {r['id']} | {r.get('arch', '—')} | {_fmt(r.get('cal_ubrmse'))} | "
            f"{_fmt(r.get('within_ubrmse'))} | {_fmt(r.get('between_std'))} | "
            f"{_fmt(r.get('bias'), '+.4f')} | {_fmt(r.get('r2_9km'), '.4f')} | {dnh} | {r['status']} |\n"
        )
    tmp = out_path.with_name(f".{out_path.name}.tmp")
    tmp.write_text("".join(lines), encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path


def run_batch_queue(
    sweep_yaml: str | Path,
    hardware: str = "auto",
    drive_sync_dir: str | Path | None = None,
    enable_mlflow: bool = False,
    smoke_test: bool = False,
    fold_runner: Callable[..., dict[str, Any]] = train_v2_fold,
    tensorboard_dir: str | Path | None = None,
    disable_tensorboard: bool = False,
    force_compile: bool | None = None,
    region_config: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Execute a YAML sweep queue with Fold 0+1 screening, resume, and post-fold Drive sync."""
    sweep_path = Path(sweep_yaml)
    raw = yaml.safe_load(sweep_path.read_text(encoding="utf-8")) or {}
    base_cfg_path = Path(raw.get("base_config", "configs/exp00_v2_local_unet.yaml"))
    base_cfg = load_experiment_config(base_cfg_path)
    champ_ub = {int(k): float(v) for k, v in (raw.get("champion_fold_ubrmse") or DEFAULT_CHAMPION_FOLD_UBRMSE).items()}
    leaderboard_path = Path(raw.get("leaderboard_path", "Outputs/Step4B/colab_mega_leaderboard.md"))
    sync_root = Path(drive_sync_dir) if drive_sync_dir is not None else None
    default_v2 = dict(raw.get("default_v2") or {})
    default_rt = dict(raw.get("default_runtime") or {})
    if disable_tensorboard:
        resolved_tb_dir: Path | None = None
    elif tensorboard_dir is not None:
        resolved_tb_dir = Path(tensorboard_dir)
    elif raw.get("tensorboard_dir"):
        resolved_tb_dir = Path(raw["tensorboard_dir"])
    else:
        resolved_tb_dir = None

    results: list[dict[str, Any]] = []
    try:
        for exp_spec in raw.get("experiments", []):
            merged_spec = dict(exp_spec)
            if default_v2:
                merged_v2 = dict(default_v2)
                merged_v2.update(exp_spec.get("v2") or {})
                merged_spec["v2"] = merged_v2
            if default_rt:
                merged_rt = dict(default_rt)
                merged_rt.update(exp_spec.get("runtime") or {})
                merged_spec["runtime"] = merged_rt
            exp_cfg = _apply_experiment_overrides(base_cfg, merged_spec)
            if region_config is not None:
                apply_region_config_to_experiment(exp_cfg, region_config)
            exp_cfg.runtime.hardware_profile = hardware
            if sync_root is not None:
                exp_cfg.runtime.drive_sync_dir = sync_root
            if disable_tensorboard:
                exp_cfg.runtime.tensorboard_dir = None
            elif resolved_tb_dir is not None and exp_cfg.runtime.tensorboard_dir is None:
                exp_cfg.runtime.tensorboard_dir = resolved_tb_dir
            if force_compile is not None:
                exp_cfg.runtime.force_compile = bool(force_compile)
            always_full = bool(exp_spec.get("always_run_full", False))
            screen_only = bool(exp_spec.get("screen_only", False))

            fold_summaries: dict[int, dict[str, Any]] = {}
            for f_idx in (0, 1):
                fold_summaries[f_idx] = fold_runner(
                    exp_cfg=exp_cfg,
                    fold=f_idx,
                    mode="cv5",
                    smoke_test=smoke_test,
                    resume=True,
                    overwrite=False,
                    enable_mlflow=enable_mlflow,
                )

            passed_screen = passes_screen_gate(fold_summaries[0], fold_summaries[1], champion_fold_ubrmse=champ_ub)
            if not screen_only and (always_full or passed_screen):
                for f_idx in (2, 3, 4):
                    fold_summaries[f_idx] = fold_runner(
                        exp_cfg=exp_cfg,
                        fold=f_idx,
                        mode="cv5",
                        smoke_test=smoke_test,
                        resume=True,
                        overwrite=False,
                        enable_mlflow=enable_mlflow,
                    )
                status = "full_5fold"
            else:
                status = "screen_only" if screen_only else "pruned_at_screen"

            # Aggregate pooled metrics & §5 error decomposition from completed fold parquets if present
            pred_dfs = []
            for s in fold_summaries.values():
                p_path = s.get("preds_path")
                if p_path and Path(p_path).exists():
                    pred_dfs.append(pd.read_parquet(p_path))
            if pred_dfs:
                df_all = pd.concat(pred_dfs, ignore_index=True)
                decomp = compute_error_decomposition(df_all)
            else:
                decomp = {}

            def _finite_mean(vals: list[float]) -> float:
                import math
                fin = [v for v in vals if math.isfinite(v)]
                return float(sum(fin) / len(fin)) if fin else float("nan")

            fm_list = [s.get("final_metrics", {}) for s in fold_summaries.values()]
            mean_bias = _finite_mean([float(m.get("cal_bias", m.get("bias", float("nan")))) for m in fm_list])
            mean_r2_9k = _finite_mean([float(m.get("r2_9km", float("nan"))) for m in fm_list])
            mean_ub = _finite_mean([float(_extract_fold_ubrmse(s)) for s in fold_summaries.values()])

            row = {
                "id": exp_cfg.name,
                "arch": exp_cfg.v2.arch,
                "cal_ubrmse": decomp.get("cal_ubrmse", mean_ub),
                "within_ubrmse": decomp.get("within_ubrmse"),
                "between_std": decomp.get("between_std"),
                "bias": mean_bias,
                "r2_9km": mean_r2_9k,
                "do_no_harm_stations": decomp.get("do_no_harm_stations"),
                "total_stations": decomp.get("total_stations"),
                "status": status,
            }
            results.append(row)
            write_mega_leaderboard(results, leaderboard_path)
            if sync_root is not None:
                sync_artifacts_to_drive([leaderboard_path], sync_root)
    finally:
        flush_drive_sync()

    return results
