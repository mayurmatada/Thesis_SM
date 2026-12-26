"""End-to-end trainer and evaluator for EXP-00 v2 (LocalResAttnUNet and HydroSTNet)."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from thesis_sm.eval.baselines import (
    Streaming9kmAccumulator,
    StreamingPorosityAccumulator,
    atomic_write_parquet,
    load_enriched_ground_obs,
)
from thesis_sm.eval.diagnostics import _atomic_write_json, build_run_manifest, evaluate_predictions_table, run_eval_4b
from thesis_sm.eval.gpu_accumulators import GPU9kmAccumulator, GPUPorosityAccumulator
from thesis_sm.eval.metrics import compute_core_metrics, compute_pixel_day_average_metrics
from thesis_sm.modeling.config import ExperimentConfig
from thesis_sm.modeling.dataset import PixelZGPUInputPreprocessor, PixelZTemporalDataset, is_matric_sensor
from thesis_sm.modeling.losses import EndToEndDownscaleLoss, StationRunningBiasTracker
from thesis_sm.modeling.sensor_groups import compute_obs_weight_matrix
from thesis_sm.modeling.runtime import (
    EMA,
    MLflowRunLogger,
    TensorBoardRunLogger,
    amp_autocast,
    bootstrap_environment,
    build_adamw,
    detect_hardware_profile,
    enqueue_fold_drive_sync,
    flush_drive_sync,
    get_available_ram_gb,
    get_device,
    load_checkpoint,
    maybe_compile_model,
    peak_vram_gb,
    restore_fold_from_drive,
    save_checkpoint_atomic,
    save_on_interrupt,
    scale_ema_decay_for_batch,
    scale_lr_for_batch,
    seed_everything,
    sync_fold_to_drive,
    unwrap_model,
)
from thesis_sm.modeling.train_stage1 import _cpu_state_dict, _device_label, _format_duration
from thesis_sm.modeling.train_stage2 import (
    _build_day_station_index,
    _gather_station_preds,
    compute_warmup_cosine_lr,
    resolve_stage2_folds,
)
from thesis_sm.models import build_model
from thesis_sm.models.local_unet import MultiGroupSensorAdapter, SensorPhysicsAdapter


def scale_eval_batch_size_for_grid(eval_batch_size: int, grid_shape: tuple[int, int] | None) -> int:
    """Scale full-grid eval batch size down by spatial area ratio on grids larger than Oklahoma (167x278)."""
    bs = max(1, int(eval_batch_size))
    if grid_shape is None:
        return bs
    area_ratio = (int(grid_shape[0]) * int(grid_shape[1])) / float(167 * 278)
    if area_ratio <= 1.25:
        return bs
    return max(2, int(bs / area_ratio))


def compute_error_decomposition(
    df_preds: pd.DataFrame,
    ref_df: pd.DataFrame | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute mandatory §5 between/within-station MSE split, pixel-cluster CI, and do-no-harm count."""
    if df_preds.empty:
        return {}
    pred_col = "pred_cal" if "pred_cal" in df_preds.columns else "pred"
    df = df_preds.copy()
    if "sta" not in df.columns:
        df["sta"] = df["network"].astype(str) + ":" + df["station_id"].astype(str)
    e = (df[pred_col] - df["obs"]).to_numpy(dtype=np.float64)
    fin = np.isfinite(e)
    df = df[fin].reset_index(drop=True)
    e = e[fin]
    if e.size == 0:
        return {}

    sta_mean_err = df.assign(e=e).groupby("sta")["e"].transform("mean").to_numpy(dtype=np.float64)
    e_within = e - sta_mean_err
    total_ubmse = float(np.mean((e - np.mean(e)) ** 2))
    within_ubmse = float(np.mean(e_within ** 2))
    between_ubmse = max(0.0, total_ubmse - within_ubmse)

    out: dict[str, Any] = {
        "cal_ubrmse": float(np.sqrt(total_ubmse)),
        "within_ubrmse": float(np.sqrt(within_ubmse)),
        "between_std": float(np.sqrt(between_ubmse)),
        "between_mse_share": float(between_ubmse / max(total_ubmse, 1e-12)),
        "within_mse_share": float(within_ubmse / max(total_ubmse, 1e-12)),
    }

    if "smap" in df.columns:
        st_mse = (
            df.assign(eu=e ** 2, es=(df["smap"].to_numpy(np.float64) - df["obs"].to_numpy(np.float64)) ** 2)
            .groupby("sta")[["eu", "es"]]
            .mean()
        )
        out["do_no_harm_stations"] = int((st_mse["eu"] > st_mse["es"]).sum())
        out["total_stations"] = int(len(st_mse))

    if ref_df is not None and not ref_df.empty:
        ref_col = "pred_cal" if "pred_cal" in ref_df.columns else "pred"
        key_cols = ["time_idx", "network", "station_id"]
        merged = df.merge(ref_df[key_cols + [ref_col]].rename(columns={ref_col: "ref_pred"}), on=key_cols, how="inner")
        if not merged.empty:
            e_new = (merged[pred_col] - merged["obs"]).to_numpy(np.float64)
            e_ref = (merged["ref_pred"] - merged["obs"]).to_numpy(np.float64)
            # SOILSCAPE counted as 1 cluster; other networks clustered by pixel (row_col)
            clusters = np.where(
                merged["network"].astype(str).str.upper() == "SOILSCAPE",
                "SOILSCAPE_CLUSTER",
                merged["row"].astype(str) + "_" + merged["col"].astype(str),
            )
            _, c_idx = np.unique(clusters, return_inverse=True)
            n_c = int(c_idx.max()) + 1
            n_new = np.bincount(c_idx, minlength=n_c)
            s1_new, s2_new = np.bincount(c_idx, e_new, n_c), np.bincount(c_idx, e_new * e_new, n_c)
            s1_ref, s2_ref = np.bincount(c_idx, e_ref, n_c), np.bincount(c_idx, e_ref * e_ref, n_c)
            rng = np.random.default_rng(seed)
            draws: list[float] = []
            for _ in range(int(n_boot)):
                w = np.bincount(rng.integers(0, n_c, n_c), minlength=n_c)
                tot_n = max(1, int((w * n_new).sum()))
                m_n = (w * s1_new).sum() / tot_n
                m_r = (w * s1_ref).sum() / tot_n
                ub_n = np.sqrt(max((w * s2_new).sum() / tot_n - m_n * m_n, 0.0))
                ub_r = np.sqrt(max((w * s2_ref).sum() / tot_n - m_r * m_r, 0.0))
                draws.append(float(ub_n - ub_r))
            out["delta_ubrmse_ci95"] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    return out


def build_v2_model(
    exp_cfg: ExperimentConfig,
    device: torch.device,
    in_channels: int | None = None,
    dataset: PixelZTemporalDataset | None = None,
) -> nn.Module:
    """Instantiate `local_res_attn_unet`, `local_res_attn_unet_tcn`, `hydro_st_net`, or `mega_sm_net` from `exp_cfg.v2`."""
    v2 = exp_cfg.v2
    arch = str(v2.arch).strip()
    n_in = int(in_channels) if in_channels is not None else int(v2.in_channels)
    n_static = int(getattr(dataset, "n_static_channels", 8)) if dataset is not None else (8 + len(v2.extra_static_channels))
    if arch == "mega_sm_net":
        mod_slices = getattr(dataset, "modality_slices", None) if dataset is not None else None
        mod_names = getattr(dataset, "modality_channel_names", None) if dataset is not None else None
        drop_probs = {
            sc.modality_group: float(sc.modality_dropout_prob)
            for sc in v2.extra_sidecars
            if sc.modality_dropout_prob > 0.0
        }
        model = build_model(
            arch,
            in_channels=n_in,
            base_channels=25,
            out_channels=1,
            channels=v2.unet_channels,
            norm_groups=v2.norm_groups,
            decoder_dropout=v2.spatial_dropout,
            pad_multiple=v2.pad_multiple,
            static_channels=n_static,
            use_static_film=v2.use_static_film,
            use_spca=v2.use_spca,
            spca_mode=v2.spca_mode,
            static_noise_std=v2.static_noise_std,
            static_dropout=v2.static_dropout,
            film_mode=v2.film_mode,
            use_climate_prior=v2.use_climate_prior,
            prior_channels=5,
            prior_noise_std=v2.prior_noise_std,
            porosity_head_mode=v2.porosity_head_mode,
            head_temperature=v2.head_temperature,
            modality_slices=mod_slices,
            modality_channel_names=mod_names,
            modality_dropout_probs=drop_probs or None,
            default_modality_dropout=float(v2.modality_dropout_prob or 0.20),
        )
    elif arch == "local_res_attn_unet":
        model = build_model(
            arch,
            in_channels=n_in,
            out_channels=1,
            channels=v2.unet_channels,
            norm_groups=v2.norm_groups,
            decoder_dropout=v2.spatial_dropout,
            pad_multiple=v2.pad_multiple,
            static_channels=8,
            use_static_film=v2.use_static_film,
            use_spca=v2.use_spca,
            spca_mode=v2.spca_mode,
            static_noise_std=v2.static_noise_std,
            static_dropout=v2.static_dropout,
            film_mode=v2.film_mode,
            use_climate_prior=v2.use_climate_prior,
            prior_channels=5,
            prior_noise_std=v2.prior_noise_std,
            porosity_head_mode=v2.porosity_head_mode,
            head_temperature=v2.head_temperature,
        )
    elif arch == "local_res_attn_unet_tcn":
        if (
            v2.film_mode != "pre_norm"
            or v2.use_climate_prior
            or v2.porosity_head_mode != "sigmoid"
        ):
            raise ValueError(
                "EXP-04 options (film_mode, use_climate_prior, porosity_head_mode) are only "
                "supported for arch='local_res_attn_unet'"
            )
        model = build_model(
            arch,
            in_channels=n_in,
            out_channels=1,
            channels=v2.unet_channels,
            temporal_channels=v2.temporal_channels,
            temporal_dilations=v2.temporal_dilations,
            temporal_fusion=v2.temporal_fusion,
            temporal_channel_set=v2.temporal_channel_set,
            norm_groups=v2.norm_groups,
            temporal_dropout=v2.temporal_dropout,
            decoder_dropout=v2.spatial_dropout,
            pad_multiple=v2.pad_multiple,
            static_channels=8,
            use_static_film=v2.use_static_film,
            use_spca=v2.use_spca,
            spca_mode=v2.spca_mode,
            static_noise_std=v2.static_noise_std,
            static_dropout=v2.static_dropout,
        )
    elif arch == "hydro_st_net":
        model = build_model(
            arch,
            in_channels=n_in,
            out_channels=1,
            hidden_channels=v2.hidden_channels,
            temporal_dilations=v2.temporal_dilations,
            norm_groups=v2.norm_groups,
            temporal_dropout=v2.temporal_dropout,
            spatial_dropout=v2.spatial_dropout,
            static_channels=8,
            use_static_film=v2.use_static_film,
            use_spca=v2.use_spca,
            spca_mode=v2.spca_mode,
            static_noise_std=v2.static_noise_std,
            static_dropout=v2.static_dropout,
            film_mode=v2.film_mode,
            use_climate_prior=v2.use_climate_prior,
            prior_channels=5,
            prior_noise_std=v2.prior_noise_std,
            porosity_head_mode=v2.porosity_head_mode,
            head_temperature=v2.head_temperature,
        )
    else:
        raise ValueError(
            f"Unsupported v2 model arch {arch!r}; expected 'local_res_attn_unet', "
            "'local_res_attn_unet_tcn', or 'hydro_st_net'"
        )
    return model.to(device=device)


def build_v2_param_groups(model: nn.Module, exp_cfg: ExperimentConfig) -> list[dict[str, Any]]:
    """Separate standard weights, Static-FiLM/prior weights (with `static_lr_scale`), and no-decay params."""
    v2 = exp_cfg.v2
    film_lr_scale = float(v2.static_lr_scale)
    decay_std: list[nn.Parameter] = []
    decay_film: list[nn.Parameter] = []
    decay_prior: list[nn.Parameter] = []
    no_decay_film: list[nn.Parameter] = []
    no_decay_std: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "static_film" in name or "cdl" in name:
            if name.endswith(".bias") or "norm" in name or p.ndim < 2:
                no_decay_film.append(p)
            else:
                decay_film.append(p)
        elif "climate_prior" in name:
            if name.endswith(".bias") or p.ndim < 2:
                no_decay_film.append(p)
            else:
                decay_prior.append(p)
        elif "spca" in name or name.endswith(".gate") or name.endswith(".tau_param") or name.endswith(".bias") or "norm" in name or p.ndim < 2:
            no_decay_std.append(p)
        else:
            decay_std.append(p)

    groups: list[dict[str, Any]] = []
    if decay_std:
        groups.append({"params": decay_std, "lr": float(v2.lr), "lr_scale": 1.0, "weight_decay": float(v2.weight_decay)})
    if decay_film:
        groups.append({"params": decay_film, "lr": float(v2.lr) * film_lr_scale, "lr_scale": film_lr_scale, "weight_decay": float(v2.static_weight_decay)})
    if decay_prior:
        groups.append({"params": decay_prior, "lr": float(v2.lr) * film_lr_scale, "lr_scale": film_lr_scale, "weight_decay": float(v2.prior_weight_decay)})
    if no_decay_film:
        groups.append({"params": no_decay_film, "lr": float(v2.lr) * film_lr_scale, "lr_scale": film_lr_scale, "weight_decay": 0.0})
    if no_decay_std:
        groups.append({"params": no_decay_std, "lr": float(v2.lr), "lr_scale": 1.0, "weight_decay": 0.0})
    return groups


def _model_forward_pair(
    model: nn.Module,
    x_seq: torch.Tensor,
    theta_sat: torch.Tensor,
    x_static: torch.Tensor | None,
    use_static_film: bool,
    x_prior: torch.Tensor | None = None,
    use_climate_prior: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs = x_static if use_static_film else None
    if use_climate_prior and x_prior is not None:
        out = model(x_seq, theta_sat=theta_sat, x_static=xs, x_prior=x_prior, return_phys_and_mp=True)
    else:
        out = model(x_seq, theta_sat=theta_sat, x_static=xs, return_phys_and_mp=True)
    assert isinstance(out, tuple) and len(out) == 2
    return out[0], out[1]


def _build_day_lookup_tensors(
    lookup: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    return {
        int(t): (
            torch.as_tensor(rr, dtype=torch.int64, device=device),
            torch.as_tensor(cc, dtype=torch.int64, device=device),
            torch.as_tensor(vals, dtype=torch.float32, device=device),
        )
        for t, (rr, cc, vals) in lookup.items()
    }


def _build_day_slot_lookup_tensors(
    lookup: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    return {
        int(t): (
            torch.as_tensor(rr, dtype=torch.int64, device=device),
            torch.as_tensor(cc, dtype=torch.int64, device=device),
            torch.as_tensor(vals, dtype=torch.float32, device=device),
            torch.as_tensor(np.array(pids, copy=True), dtype=torch.int64, device=device),
        )
        for t, (_, rr, cc, vals, pids) in lookup.items()
    }


@torch.inference_mode()
def compute_exact_v2_bias(
    model: nn.Module,
    ds: PixelZTemporalDataset,
    preproc: PixelZGPUInputPreprocessor,
    days: np.ndarray,
    exp_cfg: ExperimentConfig,
    device: torch.device,
    use_amp: bool,
    bias_maps: tuple[
        dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ]
    | None = None,
    pad_eval_bs: int = 0,
    bias_slot_map: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    amp_dtype: str = "fp16",
    eval_batch_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact epoch-start per-station-pixel residual bias across training days."""
    h, w = ds.grid_shape
    v2 = exp_cfg.v2
    ev_bs = int(eval_batch_size or v2.eval_batch_size)
    is_multigroup = bool(v2.use_spca and v2.spca_mode != "binary")
    buf_shape: tuple[int, ...] = (ds.num_profiles, h, w) if is_multigroup else (h, w)
    sum_err = torch.zeros(buf_shape, dtype=torch.float64, device=device)
    cnt = torch.zeros(buf_shape, dtype=torch.float64, device=device)
    if len(days) == 0:
        return sum_err.float().cpu(), cnt.float().cpu()

    if is_multigroup:
        slot_map = _build_day_slot_lookup_tensors(ds.day_obs_slots, device) if bias_slot_map is None else bias_slot_map
        spca_mod = unwrap_model(model).spca
        assert isinstance(spca_mod, MultiGroupSensorAdapter)
        scales, shifts = spca_mod.get_group_params()
        w_mat = preproc.profile_weights.to(device=device, dtype=torch.float32)
        prof_scales = w_mat @ scales.float()
        prof_shifts = w_mat @ shifts.float()
        map_all, map_diel, map_mat = {}, {}, {}
    else:
        slot_map = {}
        prof_scales = None
        prof_shifts = None
        if bias_maps is None:
            map_all = _build_day_lookup_tensors(ds.day_obs_all, device) if not v2.use_spca else {}
            map_diel = _build_day_lookup_tensors(ds.day_obs_diel, device) if v2.use_spca else {}
            map_mat = _build_day_lookup_tensors(ds.day_obs_mat, device) if v2.use_spca else {}
        else:
            map_all, map_diel, map_mat = bias_maps

    was_training = model.training
    model.eval()
    try:
        for batch in ds.iter_full_grid_batches(
            days, batch_size=ev_bs, pin_memory=(device.type == "cuda")
        ):
            d_list = batch["day_idx"].tolist()
            raw_seq = batch["raw_seq"]
            day_idx_t = batch["day_idx"]
            cur_b = len(d_list)
            if pad_eval_bs > cur_b:
                pad_n = pad_eval_bs - cur_b
                raw_seq = torch.cat([raw_seq, raw_seq[:1].expand(pad_n, -1, -1, -1, -1)], dim=0)
                day_idx_t = torch.cat([day_idx_t, day_idx_t[:1].expand(pad_n)], dim=0)
            gb = preproc.transform_full_grid_batch(raw_seq, day_idx=day_idx_t)
            with amp_autocast(device, enabled=use_amp, dtype=amp_dtype):
                p_phys, p_mp = _model_forward_pair(
                    unwrap_model(model),
                    gb["x_seq"],
                    gb["theta_sat"],
                    gb["x_static"],
                    v2.use_static_film,
                    x_prior=gb.get("x_prior"),
                    use_climate_prior=v2.use_climate_prior,
                )
            p_phys = p_phys[:cur_b]
            p_mp = p_mp[:cur_b]
            for b_i, t_val in enumerate(d_list):
                t_i = int(t_val)
                if is_multigroup:
                    assert prof_scales is not None and prof_shifts is not None
                    item_s = slot_map.get(t_i)
                    if item_s is not None:
                        rr_s, cc_s, y_s, prof_s = item_s
                        p_raw = p_phys[b_i, 0, rr_s, cc_s].float()
                        p_cal = p_raw * prof_scales[prof_s] + prof_shifts[prof_s]
                        sat_s = preproc.theta_sat[0, 0, rr_s, cc_s].float().clamp(min=2e-4)
                        p_cal = torch.minimum(torch.maximum(p_cal, torch.full_like(p_cal, 1e-4)), sat_s - 1e-4)
                        err_s = p_cal - y_s
                        sum_err.index_put_((prof_s, rr_s, cc_s), err_s.to(torch.float64), accumulate=True)
                        cnt.index_put_((prof_s, rr_s, cc_s), torch.ones_like(err_s, dtype=torch.float64), accumulate=True)
                elif v2.use_spca:
                    item_d = map_diel.get(t_i)
                    if item_d is not None:
                        rr_d, cc_d, y_d = item_d
                        err_d = p_phys[b_i, 0, rr_d, cc_d].float() - y_d
                        sum_err.index_put_((rr_d, cc_d), err_d.to(torch.float64), accumulate=True)
                        cnt.index_put_((rr_d, cc_d), torch.ones_like(err_d, dtype=torch.float64), accumulate=True)
                    item_m = map_mat.get(t_i)
                    if item_m is not None:
                        rr_m, cc_m, y_m = item_m
                        err_m = p_mp[b_i, 0, rr_m, cc_m].float() - y_m
                        sum_err.index_put_((rr_m, cc_m), err_m.to(torch.float64), accumulate=True)
                        cnt.index_put_((rr_m, cc_m), torch.ones_like(err_m, dtype=torch.float64), accumulate=True)
                else:
                    item_a = map_all.get(t_i)
                    if item_a is not None:
                        rr_a, cc_a, y_a = item_a
                        err_a = p_phys[b_i, 0, rr_a, cc_a].float() - y_a
                        sum_err.index_put_((rr_a, cc_a), err_a.to(torch.float64), accumulate=True)
                        cnt.index_put_((rr_a, cc_a), torch.ones_like(err_a, dtype=torch.float64), accumulate=True)
    finally:
        model.train(was_training)

    return sum_err.float().cpu(), cnt.float().cpu()


@torch.inference_mode()
def evaluate_v2_split(
    model: nn.Module,
    ema: EMA | None,
    ds: PixelZTemporalDataset,
    preproc: PixelZGPUInputPreprocessor,
    eval_df: pd.DataFrame,
    eval_days: np.ndarray,
    exp_cfg: ExperimentConfig,
    device: torch.device,
    use_amp: bool,
    show_progress: bool = True,
    desc: str = "eval",
    compute_9km_and_porosity: bool = True,
    return_preds_df: bool = False,
    fast_eval: bool = False,
    pad_eval_bs: int = 0,
    amp_dtype: str = "fp16",
    eval_batch_size: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Evaluate model (with EMA weights if provided) over `eval_days` and `eval_df`."""
    v2 = exp_cfg.v2
    ev_bs = int(eval_batch_size or v2.eval_batch_size)
    was_training = model.training
    model.eval()

    day_map = _build_day_station_index(eval_df, device=device)
    phys_parts: list[torch.Tensor] = []
    mp_parts: list[torch.Tensor] = []
    pos_parts: list[np.ndarray] = []

    acc_9km = (
        GPU9kmAccumulator(
            ds.valid_land_mask,
            block_size=exp_cfg.data.block_size_9km,
            min_valid_frac=exp_cfg.data.min_valid_frac_9km,
            device=device,
        )
        if compute_9km_and_porosity
        else None
    )
    acc_por = (
        GPUPorosityAccumulator(ds.theta_sat, ds.valid_land_mask, device=device)
        if compute_9km_and_porosity
        else None
    )

    unique_days = np.sort(np.unique(np.asarray(eval_days, dtype=np.int32)))
    n_batches = max(1, int(math.ceil(len(unique_days) / max(1, ev_bs))))
    use_bar = bool(show_progress and sys.stderr.isatty())
    is_multigroup = bool(v2.use_spca and v2.spca_mode != "binary")
    scales_np: np.ndarray | None = None
    shifts_np: np.ndarray | None = None

    ctx = ema.average_parameters(model) if ema is not None else torch.no_grad()
    try:
        with ctx:
            if is_multigroup:
                spca_mod = unwrap_model(model).spca
                assert isinstance(spca_mod, MultiGroupSensorAdapter)
                sc_t, sh_t = spca_mod.get_group_params()
                scales_np = sc_t.detach().cpu().numpy().astype(np.float32)
                shifts_np = sh_t.detach().cpu().numpy().astype(np.float32)
            with tqdm(
                total=n_batches,
                desc=desc,
                file=sys.stderr,
                leave=False,
                dynamic_ncols=True,
                disable=not use_bar,
            ) as pbar:
                for batch in ds.iter_full_grid_batches(
                    unique_days, batch_size=ev_bs, pin_memory=(device.type == "cuda")
                ):
                    d_list = [int(d) for d in batch["day_idx"].tolist()]
                    raw_seq = batch["raw_seq"]
                    day_idx_t = batch["day_idx"]
                    cur_b = len(d_list)
                    if pad_eval_bs > cur_b:
                        pad_n = pad_eval_bs - cur_b
                        raw_seq = torch.cat([raw_seq, raw_seq[:1].expand(pad_n, -1, -1, -1, -1)], dim=0)
                        day_idx_t = torch.cat([day_idx_t, day_idx_t[:1].expand(pad_n)], dim=0)
                    gb = preproc.transform_full_grid_batch(raw_seq, day_idx=day_idx_t)
                    with amp_autocast(device, enabled=use_amp, dtype=amp_dtype):
                        p_phys, p_mp = _model_forward_pair(
                            unwrap_model(model),
                            gb["x_seq"],
                            gb["theta_sat"],
                            gb["x_static"],
                            v2.use_static_film,
                            x_prior=gb.get("x_prior"),
                            use_climate_prior=v2.use_climate_prior,
                        )
                    p_phys = p_phys[:cur_b]
                    p_mp = p_mp[:cur_b]
                    if acc_9km is not None and acc_por is not None:
                        acc_9km.update(p_phys, gb["sm_surface"][:cur_b], assume_finite=True)
                        acc_por.update(p_phys, assume_finite=True)
                    _gather_station_preds(p_phys, d_list, day_map, phys_parts, pos_parts)
                    if v2.use_spca and (not is_multigroup):
                        for b_i, d_t in enumerate(d_list):
                            item = day_map.get(int(d_t))
                            if item is None:
                                continue
                            rr_t, cc_t, _ = item
                            mp_parts.append(p_mp[b_i, 0, rr_t, cc_t].float())
                    pbar.update(1)
    finally:
        model.train(was_training)

    df_out = eval_df.copy()
    if not df_out.empty and phys_parts:
        all_phys = torch.cat(phys_parts, dim=0).cpu().numpy()
        all_pos = np.concatenate(pos_parts, axis=0)
        phys_arr = np.full(len(df_out), np.nan, dtype=np.float32)
        phys_arr[all_pos] = all_phys
        df_out["pred_phys"] = phys_arr
        if is_multigroup and scales_np is not None and shifts_np is not None:
            nets = df_out["network"] if "network" in df_out.columns else [""] * len(df_out)
            w_obs = compute_obs_weight_matrix(nets, df_out["sensor"], v2.spca_mode)
            eff_sc = w_obs @ scales_np
            eff_sh = w_obs @ shifts_np
            cal_raw = phys_arr * eff_sc + eff_sh
            sat_obs = ds.theta_sat[
                df_out["row"].to_numpy(dtype=np.int64),
                df_out["col"].to_numpy(dtype=np.int64),
            ].astype(np.float32)
            sat_hi = np.maximum(2e-4, sat_obs) - 1e-4
            cal_clamped = np.clip(cal_raw, 1e-4, sat_hi).astype(np.float32)
            df_out["pred_cal"] = np.where(np.isfinite(phys_arr), cal_clamped, np.nan).astype(np.float32)
            df_out["pred"] = df_out["pred_cal"]
        elif v2.use_spca and mp_parts:
            all_mp = torch.cat(mp_parts, dim=0).cpu().numpy()
            mp_arr = np.full(len(df_out), np.nan, dtype=np.float32)
            mp_arr[all_pos] = all_mp
            is_mat = is_matric_sensor(df_out["sensor"])
            df_out["pred_cal"] = np.where(is_mat, mp_arr, phys_arr).astype(np.float32)
            df_out["pred"] = df_out["pred_cal"]
        else:
            df_out["pred"] = phys_arr
    else:
        df_out["pred_phys"] = np.nan
        df_out["pred"] = np.nan

    rep_phys = evaluate_predictions_table(
        df_out, pred_col="pred_phys", obs_col="obs", coarse_col="smap", fast_eval=fast_eval
    )
    ov = rep_phys["overall"]
    st_ns = rep_phys.get("station_summary", {}).get("non_soilscape", {})
    metrics: dict[str, Any] = {
        **ov,
        "st_med_r": float(st_ns.get("median_r", float("nan"))),
        "st_med_r2": float(st_ns.get("median_r_sq", float("nan"))),
        "st_med_r2_anom": float(st_ns.get("median_r2_anom", float("nan"))),
        "st_mean_ubrmse": float(st_ns.get("mean_ubrmse", float("nan"))),
        "report_phys": rep_phys,
    }

    if v2.use_spca and "pred_cal" in df_out.columns:
        rep_cal = evaluate_predictions_table(
            df_out, pred_col="pred_cal", obs_col="obs", coarse_col="smap", fast_eval=fast_eval
        )
        ov_c = rep_cal["overall"]
        st_c = rep_cal.get("station_summary", {}).get("non_soilscape", {})
        metrics.update(
            {
                "cal_ubrmse": float(ov_c["ubrmse"]),
                "cal_rmse": float(ov_c["rmse"]),
                "cal_bias": float(ov_c["bias"]),
                "cal_r": float(ov_c["r"]),
                "cal_r2": float(ov_c["r2"]),
                "cal_st_med_r": float(st_c.get("median_r", float("nan"))),
                "cal_st_med_r2": float(st_c.get("median_r_sq", float("nan"))),
                "cal_st_mean_ubrmse": float(st_c.get("mean_ubrmse", float("nan"))),
                "report_cal": rep_cal,
            }
        )
        if is_multigroup:
            pixel_day_avg = compute_pixel_day_average_metrics(
                df_out,
                pred_col="pred_cal",
                obs_col="obs",
                spca_mode=v2.spca_mode,
            )
            metrics.update(
                {
                    f"pixel_day_avg_{key}": value
                    for key, value in pixel_day_avg.items()
                }
            )
            metrics["report_pixel_day_avg"] = pixel_day_avg

    if acc_9km is not None and acc_por is not None:
        c9 = acc_9km.finalize()
        por = acc_por.finalize()
        metrics["r2_9km"] = float(c9["r2_9km"])
        metrics["pearson_r_9km"] = float(c9["pearson_r_9km"])
        metrics["rmse_9km"] = float(c9["rmse_9km"])
        metrics["porosity_viol"] = float(por["frac_total_violation"])
        metrics["consistency_9km"] = c9
        metrics["porosity_violations"] = por

    return metrics, (df_out if return_preds_df else None)


@torch.inference_mode()
def generate_v2_sanity_maps(
    model: nn.Module,
    ema: EMA | None,
    ds: PixelZTemporalDataset,
    preproc: PixelZGPUInputPreprocessor,
    eval_df: pd.DataFrame,
    exp_cfg: ExperimentConfig,
    device: torch.device,
    use_amp: bool,
    out_png: Path,
    amp_dtype: str = "fp16",
) -> dict[str, Any]:
    """Render Dry/Median/Wet 1 km prediction + residual maps and quantify station bullseye jumps."""
    v2 = exp_cfg.v2
    h, w = ds.grid_shape
    land = ds.valid_land_mask

    # Pick P10, P50, P95 domain-mean SMAP days from eval_df (or across all days if empty)
    if not eval_df.empty:
        day_smap = eval_df.groupby("time_idx")["smap"].mean().sort_values()
        t_dry = int(day_smap.index[int(0.10 * (len(day_smap) - 1))])
        t_med = int(day_smap.index[int(0.50 * (len(day_smap) - 1))])
        t_wet = int(day_smap.index[int(0.95 * (len(day_smap) - 1))])
    else:
        t_dry, t_med, t_wet = 100, 500, 1000
    picks = [("Dry (P10)", t_dry), ("Median (P50)", t_med), ("Wet (P95)", t_wet)]

    st_mask_2d = np.zeros((h, w), dtype=bool)
    if not eval_df.empty:
        st_rc = eval_df[["row", "col"]].drop_duplicates()
        st_mask_2d[st_rc["row"].to_numpy(np.int64), st_rc["col"].to_numpy(np.int64)] = True

    was_training = model.training
    model.eval()
    ctx = ema.average_parameters(model) if ema is not None else torch.no_grad()
    maps: list[tuple[str, int, str, np.ndarray, np.ndarray, np.ndarray]] = []
    bullseye_jumps: list[float] = []

    try:
        with ctx:
            for label, t_val in picks:
                for batch in ds.iter_full_grid_batches([t_val], batch_size=1):
                    gb = preproc.transform_full_grid_batch(batch["raw_seq"], day_idx=batch["day_idx"])
                    with amp_autocast(device, enabled=use_amp, dtype=amp_dtype):
                        p_phys, _ = _model_forward_pair(
                            unwrap_model(model),
                            gb["x_seq"],
                            gb["theta_sat"],
                            gb["x_static"],
                            v2.use_static_film,
                            x_prior=gb.get("x_prior"),
                            use_climate_prior=v2.use_climate_prior,
                        )
                    pred_2d = np.where(land, p_phys[0, 0].float().cpu().numpy(), np.nan)
                    smap_2d = np.where(land, gb["sm_surface"][0, 0].float().cpu().numpy(), np.nan)
                    delta_2d = pred_2d - smap_2d
                    maps.append((label, t_val, ds.dates[t_val], smap_2d, delta_2d, pred_2d))

                    # Bullseye check: |pred - mean(8-neighbors)| at station pixels vs interior background
                    if np.any(st_mask_2d):
                        pad = np.pad(pred_2d, 1, mode="edge")
                        nb_sum = np.zeros_like(pred_2d)
                        nb_cnt = np.zeros_like(pred_2d)
                        for dr in (-1, 0, 1):
                            for dc in (-1, 0, 1):
                                if dr == 0 and dc == 0:
                                    continue
                                sub = pad[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w]
                                ok = np.isfinite(sub)
                                nb_sum += np.where(ok, sub, 0.0)
                                nb_cnt += ok.astype(np.float32)
                        nb_mean = np.where(nb_cnt > 0, nb_sum / np.maximum(nb_cnt, 1.0), pred_2d)
                        jump = np.abs(pred_2d - nb_mean)
                        st_j = float(np.nanmean(jump[st_mask_2d]))
                        bg_j = float(np.nanmean(jump[land & (~st_mask_2d)]))
                        bullseye_jumps.append(max(0.0, st_j - bg_j))
    finally:
        model.train(was_training)

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), constrained_layout=True)
    for row_i, (label, t_val, d_str, smap_2d, delta_2d, pred_2d) in enumerate(maps):
        im0 = axes[row_i, 0].imshow(smap_2d, vmin=0.0, vmax=0.45, cmap="YlGnBu")
        axes[row_i, 0].set_title(f"{label} | {d_str}\nRaw SMAP L4 (mean={np.nanmean(smap_2d):.3f})")
        im1 = axes[row_i, 1].imshow(delta_2d, vmin=-0.12, vmax=0.12, cmap="RdBu")
        axes[row_i, 1].set_title(f"{v2.arch} (Pred - SMAP)\nmean={np.nanmean(delta_2d):+.3f}, std={np.nanstd(delta_2d):.3f}")
        im2 = axes[row_i, 2].imshow(pred_2d, vmin=0.0, vmax=0.45, cmap="YlGnBu")
        axes[row_i, 2].set_title(f"1 km Predicted Soil Moisture\nmean={np.nanmean(pred_2d):.3f}, std={np.nanstd(pred_2d):.3f}")
        for col_j in range(3):
            axes[row_i, col_j].set_xticks([])
            axes[row_i, col_j].set_yticks([])

    fig.colorbar(im0, ax=axes[:, 0], shrink=0.8, label="Soil Moisture (m³/m³)")
    fig.colorbar(im1, ax=axes[:, 1], shrink=0.8, label="Δθ vs SMAP (m³/m³)")
    fig.colorbar(im2, ax=axes[:, 2], shrink=0.8, label="Soil Moisture (m³/m³)")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = out_png.with_name(out_png.name + ".tmp.png")
    fig.savefig(tmp_png, dpi=110)
    plt.close(fig)
    os.replace(tmp_png, out_png)

    return {
        "sanity_map_png": str(out_png),
        "bullseye_jump_mean": float(np.mean(bullseye_jumps)) if bullseye_jumps else 0.0,
    }


def train_v2_fold(
    exp_cfg: ExperimentConfig,
    fold: int,
    mode: str = "inner_val",
    ckpt_dir: Path | None = None,
    out_dir: Path | None = None,
    smoke_test: bool = False,
    resume: bool = False,
    overwrite: bool = False,
    enable_mlflow: bool = True,
    show_progress: bool = True,
    mlflow_port: int = 5000,
    run_name_suffix: str = "",
    device: str | torch.device | None = None,
    train_time_indices: Sequence[int] | None = None,
    eval_time_indices: Sequence[int] | None = None,
    scalers_path: Path | None = None,
    pixel_clim_path: Path | None = None,
    tensorboard_dir: Path | None = None,
) -> dict[str, Any]:
    """Train and evaluate one EXP-00 v2 fold or a single temporal holdout."""
    bootstrap_environment()
    if mode not in ("inner_val", "cv5", "temporal_holdout"):
        raise ValueError(f"Unsupported v2 mode {mode!r}; expected 'inner_val', 'cv5', or 'temporal_holdout'")

    v2 = exp_cfg.v2
    rt = exp_cfg.runtime
    n_folds = int(exp_cfg.data.n_folds)
    if mode == "temporal_holdout":
        if train_time_indices is None or eval_time_indices is None or scalers_path is None or pixel_clim_path is None:
            raise ValueError(
                "temporal_holdout requires train_time_indices, eval_time_indices, scalers_path, and pixel_clim_path"
            )
        if len(train_time_indices) == 0 or len(eval_time_indices) == 0:
            raise ValueError("Temporal train and test date ranges must both contain at least one day")
        train_folds, val_fold, eval_fold = tuple(range(n_folds)), 0, 0
    else:
        train_folds, val_fold = resolve_stage2_folds(
            fold=fold,
            mode="inner_val" if mode == "inner_val" else "refit",
            n_folds=n_folds,
            inner_val_fold=v2.inner_val_fold if mode == "inner_val" else None,
        )
        eval_fold = int(val_fold) if mode == "inner_val" else int(fold)

    dev = get_device(device)
    fold_seed = int(rt.seed) + int(fold)
    seed_everything(fold_seed, deterministic=rt.deterministic)

    base_ckpt = (exp_cfg.data.checkpoints_dir / "_smoke") if smoke_test else exp_cfg.data.checkpoints_dir
    base_out = (exp_cfg.data.outputs_dir / "_smoke") if smoke_test else exp_cfg.data.outputs_dir
    cdir = Path(ckpt_dir) if ckpt_dir is not None else (base_ckpt / f"{mode}_fold_{fold}{run_name_suffix}")
    odir = Path(out_dir) if out_dir is not None else (base_out / f"cv5{run_name_suffix}" if mode == "cv5" else base_out)
    cdir.mkdir(parents=True, exist_ok=True)
    odir.mkdir(parents=True, exist_ok=True)

    last_ckpt_path = cdir / "last.pt"
    best_ckpt_path = cdir / "best.pt"
    summary_path = cdir / "fold_summary.json"
    if resume and (not overwrite) and (not smoke_test) and rt.drive_sync_dir is not None and not (best_ckpt_path.exists() and summary_path.exists()):
        flush_drive_sync()
        restore_fold_from_drive(exp_cfg.name, cdir, odir, rt.drive_sync_dir)
    if overwrite and not resume:
        for p_stale in (last_ckpt_path, best_ckpt_path, summary_path):
            p_stale.unlink(missing_ok=True)
    elif (not overwrite) and (not smoke_test) and best_ckpt_path.exists() and summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("completed", False):
            print(f"[SKIP] v2 ({mode}) fold {fold} already completed -> {best_ckpt_path}", flush=True)
            return existing

    epochs = min(2, int(v2.epochs)) if smoke_test else int(v2.epochs)
    effective_seq_len = 1 if v2.arch in ("local_res_attn_unet", "mega_sm_net") else int(v2.seq_len)

    # Estimate dataset bytes for RAM-residency decision
    fp16_cache_path = exp_cfg.data.downscale_dir / "v2_raw_fp16.dat"
    est_bytes = fp16_cache_path.stat().st_size if fp16_cache_path.exists() else 0
    for sc_cfg in v2.extra_sidecars:
        sc_dir = Path(sc_cfg.dir)
        for cand_name in ("meta.json", "mrms_meta.json"):
            if (sc_dir / cand_name).exists():
                dat_n = json.loads((sc_dir / cand_name).read_text(encoding="utf-8")).get("dat_file", "")
                if dat_n and (sc_dir / dat_n).exists():
                    est_bytes += (sc_dir / dat_n).stat().st_size
                break

    hw_override = str(getattr(rt, "hardware_profile", "auto")).strip().lower()
    if hw_override != "none":
        hw_prof = detect_hardware_profile(dataset_bytes=est_bytes, override=hw_override)
        resolved_ram_resident = hw_prof.ram_resident if rt.ram_resident is None else bool(rt.ram_resident)
        resolved_amp_dtype = hw_prof.amp_dtype if rt.amp_dtype == "auto" else str(rt.amp_dtype)
        use_amp = bool(rt.use_amp and hw_prof.use_amp and dev.type == "cuda")
        use_grad_scaler = bool(use_amp and resolved_amp_dtype == "fp16")
        eff_micro_bs = int(hw_prof.micro_batch_size) if hw_override != "auto" or rt.micro_batch_size == 16 else int(rt.micro_batch_size)
        if hw_override == "auto" and hw_prof.name in ("colab_l4", "colab_t4", "colab_a100_g4", "gpu_12gb"):
            eff_micro_bs = int(hw_prof.micro_batch_size)
        eff_eval_bs = int(hw_prof.eval_batch_size) if hw_prof.name in ("colab_l4", "colab_t4", "colab_a100_g4", "gpu_12gb") else int(v2.eval_batch_size)
        eff_accum = max(1, 16 // eff_micro_bs) if v2.keep_effective_batch_size else int(hw_prof.grad_accum_steps)
        if rt.force_compile is not None:
            eff_compile = bool(rt.force_compile and (not smoke_test) and dev.type == "cuda")
        else:
            eff_compile = bool(rt.use_compile and hw_prof.use_compile and (not smoke_test) and dev.type == "cuda")
        save_last_every = max(1, int(hw_prof.save_last_every_epochs))
        patch_buf_ep_ram = max(1, int(hw_prof.patch_buffer_epochs_ram))
        hw_name = hw_prof.name
    else:
        resolved_ram_resident = bool(rt.ram_resident) if rt.ram_resident is not None else False
        resolved_amp_dtype = "fp16" if rt.amp_dtype == "auto" else str(rt.amp_dtype)
        use_amp = bool(rt.use_amp and dev.type == "cuda")
        use_grad_scaler = bool(use_amp and resolved_amp_dtype == "fp16")
        eff_micro_bs = int(rt.micro_batch_size)
        eff_eval_bs = int(v2.eval_batch_size)
        eff_accum = int(rt.grad_accum_steps)
        if rt.force_compile is not None:
            eff_compile = bool(rt.force_compile and (not smoke_test) and dev.type == "cuda")
        else:
            eff_compile = bool(rt.use_compile and (not smoke_test) and dev.type == "cuda")
        save_last_every = 1
        patch_buf_ep_ram = 2
        hw_name = "custom"

    eff_bs = eff_micro_bs * eff_accum
    grid_shape: tuple[int, int] | None = None
    meta_path = Path(exp_cfg.data.compiled_dir) / "metadata.json"
    if meta_path.exists():
        try:
            gs = json.loads(meta_path.read_text(encoding="utf-8")).get("grid_shape")
            if isinstance(gs, (list, tuple)) and len(gs) == 2:
                grid_shape = (int(gs[0]), int(gs[1]))
        except Exception:
            grid_shape = None
    eff_eval_bs = scale_eval_batch_size_for_grid(eff_eval_bs, grid_shape)
    effective_lr = float(v2.lr) if v2.keep_effective_batch_size else scale_lr_for_batch(v2.lr, eff_bs, ref_batch_size=16)
    effective_ema_decay = (
        float(v2.ema_decay)
        if v2.keep_effective_batch_size
        else scale_ema_decay_for_batch(v2.ema_decay, eff_bs, ref_batch_size=16)
    )

    train_ds = PixelZTemporalDataset(
        compiled_dir=exp_cfg.data.compiled_dir,
        downscale_dir=exp_cfg.data.downscale_dir,
        val_fold=fold,
        allowed_folds=train_folds,
        seq_len=effective_seq_len,
        patch_size=v2.patch_size,
        slab_days=v2.slab_days,
        seed=fold_seed,
        year_stratified=v2.year_stratified_sampling,
        spca_mode=v2.spca_mode,
        extra_feature_dir=v2.extra_feature_dir,
        extra_feature_channels=v2.extra_feature_channels,
        extra_sidecars=v2.extra_sidecars,
        extra_static_path=v2.extra_static_path,
        extra_static_channels=v2.extra_static_channels,
        ram_resident=resolved_ram_resident,
        allowed_time_indices=train_time_indices,
        scalers_path=scalers_path,
        pixel_clim_path=pixel_clim_path,
    )
    eval_ds = PixelZTemporalDataset(
        compiled_dir=exp_cfg.data.compiled_dir,
        downscale_dir=exp_cfg.data.downscale_dir,
        val_fold=fold,
        allowed_folds=tuple(range(n_folds)) if mode == "temporal_holdout" else (eval_fold,),
        seq_len=effective_seq_len,
        patch_size=v2.patch_size,
        slab_days=v2.slab_days,
        seed=fold_seed,
        year_stratified=False,
        spca_mode=v2.spca_mode,
        extra_feature_dir=v2.extra_feature_dir,
        extra_feature_channels=v2.extra_feature_channels,
        extra_sidecars=v2.extra_sidecars,
        extra_static_path=v2.extra_static_path,
        extra_static_channels=v2.extra_static_channels,
        ram_resident=resolved_ram_resident,
        allowed_time_indices=eval_time_indices,
        scalers_path=scalers_path,
        pixel_clim_path=pixel_clim_path,
        shared_ram_source=train_ds,
    )
    df_all = load_enriched_ground_obs(exp_cfg.data.compiled_dir, exp_cfg.data.downscale_dir)
    eval_folds = tuple(range(n_folds)) if mode == "temporal_holdout" else (eval_fold,)
    eval_df = df_all[df_all["fold"].isin(eval_folds)].copy().reset_index(drop=True)
    if eval_time_indices is not None:
        eval_df = eval_df[eval_df["time_idx"].isin(eval_time_indices)].reset_index(drop=True)
    del df_all
    eval_days = np.sort(eval_df["time_idx"].unique().astype(np.int32))
    if smoke_test:
        eval_days = eval_days[: min(16, len(eval_days))]
        eval_df = eval_df[eval_df["time_idx"].isin(set(eval_days.tolist()))].reset_index(drop=True)

    use_cl = bool(rt.use_channels_last and dev.type == "cuda" and effective_seq_len == 1)
    use_compile = eff_compile
    pad_eval_bs = 0  # Full-grid eval & bias passes run eager via unwrap_model(model)

    max_train_days = 64 if smoke_test else None
    n_train_days = min(len(train_ds.active_days), max_train_days) if max_train_days else len(train_ds.active_days)
    preproc_tr = PixelZGPUInputPreprocessor(train_ds, device=dev, channels_last=use_cl, use_amp=use_amp)
    preproc_ev = PixelZGPUInputPreprocessor(eval_ds, device=dev, channels_last=use_cl, use_amp=use_amp)

    is_multigroup = bool(v2.use_spca and v2.spca_mode != "binary")
    model = build_v2_model(
        exp_cfg,
        device=dev,
        in_channels=train_ds.n_channels,
        dataset=train_ds,
    )
    if is_multigroup:
        spca_init = unwrap_model(model).spca
        assert isinstance(spca_init, MultiGroupSensorAdapter)
        spca_init.set_active_groups(train_ds.seen_group_mask)
    if use_cl:
        model = model.to(memory_format=torch.channels_last)
    param_count = int(sum(p.numel() for p in model.parameters()))
    param_groups = build_v2_param_groups(model, exp_cfg)
    if effective_lr != float(v2.lr) and float(v2.lr) > 0.0:
        lr_mult = effective_lr / float(v2.lr)
        for pg in param_groups:
            pg["lr"] = float(pg["lr"]) * lr_mult
    optimizer = build_adamw(param_groups, lr=effective_lr, weight_decay=v2.weight_decay, device=dev)
    ema = EMA(model, decay=effective_ema_decay)

    criterion = EndToEndDownscaleLoss(
        huber_delta=v2.huber_delta,
        huber_weight=v2.huber_weight,
        mse_weight=v2.mse_weight,
        lambda_station=v2.lambda_station,
        lambda_anom=v2.lambda_anom,
        lambda_9km_corr=v2.lambda_9km_corr,
        lambda_mass_raw=v2.lambda_mass_raw,
        lambda_tv=v2.lambda_tv,
        lambda_kge=v2.lambda_kge,
        tail_weight_alpha=v2.tail_weight_alpha,
        tail_dry_thresh=v2.tail_dry_thresh,
        tail_wet_thresh=v2.tail_wet_thresh,
        block_size=exp_cfg.data.block_size_9km,
        min_valid_frac_9km=exp_cfg.data.min_valid_frac_9km,
        pixel_day_average_slots=v2.pixel_day_average_loss,
    ).to(device=dev)
    bias_tracker = StationRunningBiasTracker(
        train_ds.grid_shape,
        momentum=v2.bias_ema_momentum,
        num_profiles=train_ds.num_profiles if is_multigroup else None,
    ).to(device=dev)

    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler) if use_grad_scaler else torch.amp.GradScaler("cpu", enabled=False)

    est_mbs = max(1, n_train_days // max(1, eff_micro_bs))
    est_steps_ep = max(1, int(math.ceil(est_mbs / max(1, eff_accum))))
    total_steps = max(1, epochs * est_steps_ep)
    warmup_steps = int(v2.warmup_epochs) * est_steps_ep

    print("=" * 72, flush=True)
    print(f"EXP-00 v2 ({exp_cfg.name}) | arch={v2.arch} | mode={mode} | fold={fold} (eval_fold={eval_fold}) | epochs={epochs}", flush=True)
    print(
        f"Device: {_device_label(dev)} | hw={hw_name} | AMP={use_amp}({resolved_amp_dtype}) | "
        f"ram_resident={resolved_ram_resident} | bs={eff_micro_bs}x{eff_accum}={eff_bs} | lr={effective_lr:.2e} | "
        f"ema={effective_ema_decay:.4f} | ch_last={use_cl} | compile={use_compile} | fp16_cache={train_ds.use_fp16_cache} | params={param_count:,}",
        flush=True,
    )
    print(f"Static-FiLM={v2.use_static_film} ({v2.film_mode}) | SPCA={v2.use_spca} ({v2.spca_mode}) | l_9km_corr={v2.lambda_9km_corr} | l_mass_raw={v2.lambda_mass_raw}", flush=True)
    if (
        v2.film_mode != "pre_norm"
        or v2.use_climate_prior
        or v2.porosity_head_mode != "sigmoid"
        or v2.lambda_kge > 0.0
        or v2.tail_weight_alpha > 0.0
    ):
        print(
            f"EXP-04: prior={v2.use_climate_prior} | head={v2.porosity_head_mode}(T={v2.head_temperature}) | "
            f"huber_w={v2.huber_weight} | mse_w={v2.mse_weight} | l_kge={v2.lambda_kge} | tail_alpha={v2.tail_weight_alpha}",
            flush=True,
        )
    if v2.extra_feature_channels:
        print(f"Extra channels ({len(v2.extra_feature_channels)}): {list(v2.extra_feature_channels)} | in_channels={train_ds.n_channels}", flush=True)
    if is_multigroup:
        act_g = [g for i, g in enumerate(train_ds.group_names) if i != 0 and bool(train_ds.seen_group_mask[i])]
        uns_g = [g for i, g in enumerate(train_ds.group_names) if i != 0 and not bool(train_ds.seen_group_mask[i])]
        print(f"SPCA groups: anchor={train_ds.group_names[0]} | active={act_g} | unseen={uns_g}", flush=True)
    if v2.pixel_day_average_loss:
        print(
            "Ground objective: mean stations per profile, then equal-profile mean per pixel-day "
            "(station and profile counts do not multiply pixel weight)",
            flush=True,
        )
    print(f"Train folds={list(train_folds)} ({n_train_days:,} active days) | Eval fold={eval_fold} ({len(eval_df):,} obs)", flush=True)
    print("=" * 72, flush=True)

    start_epoch = 0
    global_step = 0
    best_score = float("inf")
    best_feasible_score = float("inf")
    best_epoch = -1
    best_feasible_epoch = -1
    best_metrics: dict[str, Any] = {}
    best_feasible_metrics: dict[str, Any] = {}
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    resumed_run_id: str | None = None
    resumed_from_last = False
    acc_wall = 0.0

    if resume and last_ckpt_path.exists():
        ckpt = load_checkpoint(last_ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        ema.load_state_dict(ckpt["ema_state_dict"])
        ema.decay = float(effective_ema_decay)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_cl:
            for p, st in optimizer.state.items():
                if not isinstance(p, torch.Tensor) or p.ndim != 4:
                    continue
                target_fmt = (
                    torch.channels_last
                    if p.is_contiguous(memory_format=torch.channels_last)
                    else torch.contiguous_format
                )
                for sk, sv in list(st.items()):
                    if isinstance(sv, torch.Tensor) and sv.ndim == 4:
                        st[sk] = sv.contiguous(memory_format=target_fmt)
        if use_grad_scaler and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ckpt.get("bias_tracker_state_dict"):
            bias_tracker.load_state_dict(ckpt["bias_tracker_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + (1 if ckpt.get("epoch_completed", True) else 0)
        global_step = int(ckpt.get("global_step", 0))
        best_score = float(ckpt.get("best_score", float("inf")))
        best_feasible_score = float(ckpt.get("best_feasible_score", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", -1))
        best_feasible_epoch = int(ckpt.get("best_feasible_epoch", -1))
        best_metrics = dict(ckpt.get("best_metrics", {}))
        best_feasible_metrics = dict(ckpt.get("best_feasible_metrics", {}))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        history = list(ckpt.get("history", []))
        resumed_run_id = ckpt.get("mlflow_run_id")
        acc_wall = float(ckpt.get("accumulated_wall_s", 0.0))
        resumed_from_last = True
        print(
            f"[RESUME] v2 ({mode}) fold {fold} from {last_ckpt_path} -> "
            f"epoch {start_epoch}/{epochs} (global_step={global_step}, prev_wall={acc_wall:.1f}s)",
            flush=True,
        )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    if use_compile:
        t_comp0 = time.monotonic()
        print("[torch.compile] Compiling v2 model (pre-warming train patch shape; eval runs eager)...", flush=True)
        model = maybe_compile_model(model, enabled=True, smoke_test=smoke_test, mode="default")
        # Warm up compiled training kernels while full host RAM is free (before allocating fg_cache / patch_buf)
        h_g, w_g = train_ds.grid_shape
        p_w = min(v2.patch_size, h_g, w_g)
        c_in = int(train_ds.n_channels)
        n_st_ch = int(train_ds.static_norm.shape[0])
        tr_shape = (eff_micro_bs, c_in, p_w, p_w) if effective_seq_len == 1 else (eff_micro_bs, c_in, effective_seq_len, p_w, p_w)
        x_tr = torch.zeros(tr_shape, dtype=torch.float32, device=dev)
        sat_tr = torch.full((eff_micro_bs, 1, p_w, p_w), 0.45, dtype=torch.float32, device=dev)
        st_tr = torch.zeros((eff_micro_bs, n_st_ch, p_w, p_w), dtype=torch.float32, device=dev)
        pr_tr = torch.zeros((eff_micro_bs, 5, p_w, p_w), dtype=torch.float32, device=dev) if v2.use_climate_prior else None
        if use_cl:
            x_tr = x_tr.contiguous(memory_format=torch.channels_last)
            st_tr = st_tr.contiguous(memory_format=torch.channels_last)
            if pr_tr is not None:
                pr_tr = pr_tr.contiguous(memory_format=torch.channels_last)
        model.train()
        with amp_autocast(dev, enabled=use_amp, dtype=resolved_amp_dtype):
            p1, p2 = _model_forward_pair(
                model,
                x_tr,
                sat_tr,
                st_tr,
                v2.use_static_film,
                x_prior=pr_tr,
                use_climate_prior=v2.use_climate_prior,
            )
            (p1.mean() + 0.0 * p2.mean()).backward()
        model.zero_grad(set_to_none=True)
        del x_tr, sat_tr, st_tr, pr_tr, p1, p2
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        print(f"[torch.compile] Warmup complete in {time.monotonic() - t_comp0:.1f}s", flush=True)

    bias_maps = (
        (
            _build_day_lookup_tensors(train_ds.day_obs_all, dev) if not v2.use_spca else {},
            _build_day_lookup_tensors(train_ds.day_obs_diel, dev) if (v2.use_spca and not is_multigroup) else {},
            _build_day_lookup_tensors(train_ds.day_obs_mat, dev) if (v2.use_spca and not is_multigroup) else {},
        )
        if (v2.lambda_anom > 0.0 and not is_multigroup)
        else None
    )
    bias_slot_map = (
        _build_day_slot_lookup_tensors(train_ds.day_obs_slots, dev)
        if (v2.lambda_anom > 0.0 and is_multigroup)
        else None
    )

    run_name = f"{exp_cfg.name}_{mode}_fold{fold}{run_name_suffix}" + ("_smoke" if smoke_test else "")
    tb_root = Path(tensorboard_dir) if tensorboard_dir is not None else rt.tensorboard_dir
    tb_run_dir = (
        tb_root / exp_cfg.name / (f"{mode}_fold{fold}{run_name_suffix}" + ("_smoke" if smoke_test else ""))
        if tb_root is not None
        else None
    )
    run_t0 = time.monotonic()
    cur_epoch = min(start_epoch, max(0, epochs - 1))

    with (
        MLflowRunLogger(
            tracking_db=exp_cfg.data.mlflow_db,
            experiment_name=rt.mlflow_experiment,
            run_name=run_name,
            run_id=resumed_run_id,
            enabled=enable_mlflow,
            progress_log_path=rt.progress_log_path,
            port=mlflow_port,
        ) as mlog,
        TensorBoardRunLogger(
            log_dir=tb_run_dir,
            enabled=(tb_run_dir is not None),
            flush_secs=5,
        ) as tblog,
    ):
        if enable_mlflow:
            print(f"MLflow Run: {run_name} (run_id={mlog.run_id}) | URL: {mlog.run_url()}", flush=True)
            print(f"MLflow UI : {mlog.ui_command()}", flush=True)
        if tblog.active and tb_run_dir is not None:
            print(f"TensorBoard: {tb_run_dir}", flush=True)
            tblog.log_text(
                "run/config",
                (
                    f"exp={exp_cfg.name} arch={v2.arch} mode={mode} fold={fold} hw={hw_name} "
                    f"amp={resolved_amp_dtype} bs={eff_bs} lr={effective_lr:.2e} ema={effective_ema_decay:.4f} "
                    f"epochs={epochs} params={param_count:,}"
                ),
                step=0,
            )
            if resumed_from_last and history:
                for h_row in history:
                    h_ep = int(h_row.get("epoch", 0))
                    h_metrics = {
                        str(k): float(v)
                        for k, v in h_row.items()
                        if k != "epoch" and isinstance(v, (int, float))
                    }
                    tblog.log_metrics(h_metrics, step=h_ep, flush=False)
                if tblog._writer is not None:
                    tblog._writer.flush()
        if resumed_run_id is None:
            extra_ml_params: dict[str, Any] = {}
            if train_ds.extra_meta is not None:
                for k_m in ("cutoff_utc_hour", "native_resolution_km", "v12_switch_date"):
                    if k_m in train_ds.extra_meta:
                        extra_ml_params[f"mrms_{k_m}"] = train_ds.extra_meta[k_m]
            is_exp04 = (
                v2.film_mode != "pre_norm"
                or v2.use_climate_prior
                or v2.porosity_head_mode != "sigmoid"
                or v2.lambda_kge > 0.0
                or v2.tail_weight_alpha > 0.0
            )
            mlog.log_params(
                {
                    "track": "exp04" if is_exp04 else ("exp02" if v2.arch == "local_res_attn_unet_tcn" else ("exp01" if v2.extra_feature_channels else "exp00_v2")),
                    "mode": mode,
                    "fold": int(fold),
                    "eval_fold": int(eval_fold),
                    "train_folds": list(train_folds),
                    "in_channels": int(train_ds.n_channels),
                    "param_count": param_count,
                    "smoke_test": bool(smoke_test),
                    **extra_ml_params,
                    **exp_cfg.to_dict(),
                }
            )

        def _save_last(ep_i: int, ep_done: bool, comp: bool, es: bool = False) -> None:
            elapsed_now = acc_wall + (time.monotonic() - run_t0)
            save_checkpoint_atomic(
                {
                    "arch": v2.arch,
                    "mode": mode,
                    "fold": int(fold),
                    "epoch": int(ep_i),
                    "epoch_completed": bool(ep_done),
                    "completed": bool(comp),
                    "early_stopped": bool(es),
                    "global_step": int(global_step),
                    "best_score": float(best_score),
                    "best_feasible_score": float(best_feasible_score),
                    "best_epoch": int(best_epoch),
                    "best_feasible_epoch": int(best_feasible_epoch),
                    "best_metrics": best_metrics,
                    "best_feasible_metrics": best_feasible_metrics,
                    "epochs_no_improve": int(epochs_no_improve),
                    "history": history,
                    "mlflow_run_id": mlog.run_id,
                    "accumulated_wall_s": float(elapsed_now),
                    "model_state_dict": _cpu_state_dict(model),
                    "ema_state_dict": ema.state_dict(),
                    "bias_tracker_state_dict": bias_tracker.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if use_amp else {},
                    "config": exp_cfg.to_dict(),
                },
                last_ckpt_path,
            )

        def _on_interrupt() -> None:
            print(f"\n[Interrupt] Saving atomic last.pt at epoch {cur_epoch + 1}/{epochs}...", flush=True)
            _save_last(cur_epoch, ep_done=False, comp=False)
            if rt.drive_sync_dir is not None:
                flush_drive_sync()
                sync_fold_to_drive(
                    exp_cfg.name,
                    cdir,
                    odir,
                    None,
                    rt.drive_sync_dir,
                    tensorboard_run_dir=tb_run_dir,
                )

        use_bar = bool(show_progress and sys.stderr.isatty())

        # Pre-compute fast eval/bias day subsets and optional shared in-RAM full-grid cache (L=1 non-smoke)
        eval_days_fast_cached: np.ndarray | None = None
        eval_df_fast_cached: pd.DataFrame | None = None
        bias_days_pool_cached: np.ndarray | None = None
        fg_cache_map: dict[int, int] | None = None
        fg_cache_buf: np.ndarray | None = None

        if effective_seq_len == 1 and (not smoke_test) and start_epoch < epochs:
            if mode == "inner_val":
                eval_days_fast_cached = eval_days[::4]
                eval_df_fast_cached = eval_df[
                    eval_df["time_idx"].isin(set(eval_days_fast_cached.tolist()))
                ].reset_index(drop=True)
            if v2.lambda_anom > 0.0:
                tr_pool = train_ds.active_days[:max_train_days] if max_train_days else train_ds.active_days
                max_bias_d = 128
                if eval_days_fast_cached is not None:
                    shared_d = np.intersect1d(eval_days_fast_cached, tr_pool)
                    if len(shared_d) >= min(100, len(tr_pool)):
                        tr_pool = shared_d
                if len(tr_pool) > max_bias_d:
                    idx_sub = np.linspace(0, len(tr_pool) - 1, max_bias_d, dtype=int)
                    bias_days_pool_cached = tr_pool[idx_sub]
                else:
                    bias_days_pool_cached = tr_pool

            # Size shared full-grid cache and multi-epoch patch buffer dynamically against available host RAM
            avail_ram_gb = get_available_ram_gb()
            fg_target_days: np.ndarray | None = eval_days_fast_cached

            fg_used_gb = 0.0
            # Keep comfortable OS/allocator headroom (compile kernels are already pre-warmed above)
            headroom_gb = 1.4
            total_cache_budget_gb = max(0.50, avail_ram_gb - headroom_gb)
            fg_budget_gb = min(float(rt.full_grid_cache_ram_gb), max(0.0, total_cache_budget_gb - 0.85))
            if fg_target_days is not None and len(fg_target_days) > 0 and fg_budget_gb > 0.0:
                h_g, w_g = train_ds.grid_shape
                fg_dtype = np.float16 if train_ds.use_fp16_cache else np.float32
                fg_need_gb = (
                    len(fg_target_days) * train_ds.n_raw * h_g * w_g * np.dtype(fg_dtype).itemsize
                ) / (1024.0**3)
                if fg_need_gb <= fg_budget_gb:
                    fg_cache_buf = np.empty(
                        (len(fg_target_days), train_ds.n_raw, h_g, w_g), dtype=fg_dtype
                    )
                    fg_cache_map = {int(d): i for i, d in enumerate(fg_target_days.tolist())}
                    train_ds.attach_full_grid_cache(fg_cache_map, fg_cache_buf)
                    eval_ds.attach_full_grid_cache(fg_cache_map, fg_cache_buf)
                    fg_used_gb = fg_need_gb

            p_sz = min(train_ds.patch_size, train_ds.grid_shape[0], train_ds.grid_shape[1])
            elem_b = 2 if train_ds.use_fp16_cache else 4
            ep_bytes = max(1, n_train_days * train_ds.n_raw * p_sz * p_sz * elem_b)
            rem_epochs = max(1, epochs - start_epoch)
            if train_ds.ram_resident:
                # Source arrays are already RAM-resident: use a lightweight async double-buffer (k=2)
                # so Epoch 1 starts immediately without allocating 8-14 GiB of upfront patch copies.
                max_ep_blk: int | None = min(rem_epochs, patch_buf_ep_ram)
                patch_budget_gb = max(0.50, (max_ep_blk * ep_bytes) / (1024.0**3) + 0.05)
                k_blk_est = max_ep_blk
            else:
                max_ep_blk = None
                all_ep_gb = (rem_epochs * ep_bytes) / (1024.0**3)
                single_sweep_avail_gb = max(0.0, avail_ram_gb - 2.0 - fg_used_gb)
                if all_ep_gb <= single_sweep_avail_gb:
                    # All remaining epochs fit in a single sequential sweep with >= 2.0 GiB OS headroom
                    patch_budget_gb = max(float(rt.patch_buffer_ram_gb), all_ep_gb + 0.05)
                else:
                    # Account for ~1.5x peak RAM during background double-buffering of the next epoch block
                    patch_budget_gb = min(
                        float(rt.patch_buffer_ram_gb),
                        max(0.50, (total_cache_budget_gb - fg_used_gb) / 1.5),
                    )
                k_blk_est = max(1, min(rem_epochs, int((patch_budget_gb * (1024**3)) // ep_bytes)))
            ram_mode_lbl = "ram-stream" if train_ds.ram_resident else "disk-sweep"
            print(
                f"RAM Cache : avail={avail_ram_gb:.2f}G | "
                f"fg_cache={len(fg_cache_map) if fg_cache_map else 0}d ({fg_used_gb:.2f}G) | "
                f"patch_buf={patch_budget_gb:.2f}G (k={k_blk_est} ep/{ram_mode_lbl})",
                flush=True,
            )
            print(f"[Data] Prefetching first {k_blk_est} epochs of 32x32 patches into RAM...", flush=True)

            target_mode = "slots" if is_multigroup else ("binary" if v2.use_spca else "single")
            epoch_stream = train_ds.iter_buffered_train_patch_batches(
                epochs=range(start_epoch, epochs),
                batch_size=eff_micro_bs,
                max_days=max_train_days,
                drop_last=True,
                pin_memory=(dev.type == "cuda"),
                max_ram_gb=patch_budget_gb,
                capture_days_map=fg_cache_map,
                capture_buf=fg_cache_buf,
                target_mode=target_mode,
                max_epochs_per_block=max_ep_blk,
                async_batch_prep=True,
            )
        else:
            epoch_stream = (
                (
                    ep_i,
                    train_ds.iter_train_patch_batches(
                        epoch=ep_i,
                        batch_size=eff_micro_bs,
                        max_days=max_train_days,
                        drop_last=not smoke_test,
                        pin_memory=(dev.type == "cuda"),
                    ),
                )
                for ep_i in range(start_epoch, epochs)
            )

        h_g_b, w_g_b = train_ds.grid_shape
        hw_g_b = h_g_b * w_g_b
        n_bias_slots = (train_ds.num_profiles * hw_g_b) if is_multigroup else hw_g_b
        bias_sentinel = n_bias_slots
        if v2.lambda_anom > 0.0:
            ep_bias_sum = torch.zeros(n_bias_slots + 1, dtype=torch.float64, device=dev)
            ep_bias_cnt = torch.zeros(n_bias_slots + 1, dtype=torch.float64, device=dev)
            zero_f32_bias = torch.zeros((), dtype=torch.float32, device=dev)
        else:
            ep_bias_sum = None
            ep_bias_cnt = None
            zero_f32_bias = None

        with save_on_interrupt(_on_interrupt):
            for epoch, patch_iter in epoch_stream:
                cur_epoch = epoch
                ep_t0 = time.monotonic()

                if v2.lambda_anom > 0.0 and epoch == start_epoch and not bool(bias_tracker.initialized.any()):
                    max_init_bias_days = 100 if effective_seq_len > 1 else 128
                    if bias_days_pool_cached is not None:
                        bias_days_pool = bias_days_pool_cached
                    else:
                        bias_days_pool = train_ds.active_days[:max_train_days] if max_train_days else train_ds.active_days
                        if (not smoke_test) and len(bias_days_pool) > max_init_bias_days:
                            idx_sub = np.linspace(0, len(bias_days_pool) - 1, max_init_bias_days, dtype=int)
                            bias_days_pool = bias_days_pool[idx_sub]
                    if dev.type == "cuda" and effective_seq_len > 1:
                        torch.cuda.empty_cache()
                    sum_e, cnt_e = compute_exact_v2_bias(
                        model=model,
                        ds=train_ds,
                        preproc=preproc_tr,
                        days=bias_days_pool,
                        exp_cfg=exp_cfg,
                        device=dev,
                        use_amp=use_amp,
                        bias_maps=bias_maps,
                        pad_eval_bs=pad_eval_bs,
                        bias_slot_map=bias_slot_map,
                        amp_dtype=resolved_amp_dtype,
                        eval_batch_size=eff_eval_bs,
                    )
                    if dev.type == "cuda" and effective_seq_len > 1:
                        torch.cuda.empty_cache()
                    bias_tracker.set_epoch_biases(sum_e, cnt_e)

                if ep_bias_sum is not None and ep_bias_cnt is not None:
                    ep_bias_sum.zero_()
                    ep_bias_cnt.zero_()

                model.train()
                optimizer.zero_grad(set_to_none=True)
                lr_now = compute_warmup_cosine_lr(global_step, total_steps, warmup_steps, effective_lr, v2.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now * float(pg.get("lr_scale", 1.0))

                tr_tot = torch.zeros((), dtype=torch.float64, device=dev)
                tr_st = torch.zeros((), dtype=torch.float64, device=dev)
                tr_an = torch.zeros((), dtype=torch.float64, device=dev)
                tr_9k = torch.zeros((), dtype=torch.float64, device=dev)
                tr_mr = torch.zeros((), dtype=torch.float64, device=dev)
                tr_tv = torch.zeros((), dtype=torch.float64, device=dev)
                gn_sum = torch.zeros((), dtype=torch.float64, device=dev)
                gn_cnt = torch.zeros((), dtype=torch.int64, device=dev)
                finite_ok = torch.ones((), dtype=torch.bool, device=dev)
                zero_f64 = torch.zeros((), dtype=torch.float64, device=dev)
                one_i64 = torch.ones((), dtype=torch.int64, device=dev)
                zero_i64 = torch.zeros((), dtype=torch.int64, device=dev)
                mb_cnt = 0

                xform_gen = torch.Generator(device=dev)
                xform_gen.manual_seed(fold_seed + 40009 * epoch + 17)
                grad_accum = max(1, int(eff_accum))
                rb_map = bias_tracker.get_bias_map(dev) if v2.lambda_anom > 0.0 else None

                with tqdm(
                    total=est_mbs,
                    desc=f"Fold {fold} Ep {epoch + 1:02d}/{epochs:02d} [train]",
                    file=sys.stderr,
                    leave=False,
                    dynamic_ncols=True,
                    disable=not use_bar,
                ) as pbar:
                    for mb_idx, raw_batch in enumerate(patch_iter):
                        gb = preproc_tr.transform_train_patch_batch(
                            raw_batch,
                            running_bias=rb_map,
                            spatial_augment=v2.spatial_augment,
                            station_dropout_prob=v2.station_dropout_prob,
                            generator=xform_gen,
                        )
                        with amp_autocast(dev, enabled=use_amp, dtype=resolved_amp_dtype):
                            p_phys, p_mp = _model_forward_pair(
                                model,
                                gb["x_seq"],
                                gb["theta_sat"],
                                gb["x_static"],
                                v2.use_static_film,
                                x_prior=gb.get("x_prior"),
                                use_climate_prior=v2.use_climate_prior,
                            )
                            if is_multigroup:
                                spca_mod = unwrap_model(model).spca
                                assert isinstance(spca_mod, MultiGroupSensorAdapter)
                                p_slots = spca_mod.apply_profiles(
                                    p_phys,
                                    preproc_tr.profile_weights,
                                    gb["prof_slots"],
                                    theta_sat=gb["theta_sat"],
                                )
                            else:
                                p_slots = None
                            loss, parts = criterion(
                                p_phys,
                                p_mp,
                                gb.get("y_all"),
                                gb.get("mask_all"),
                                gb.get("y_diel"),
                                gb.get("mask_diel"),
                                gb.get("y_mat"),
                                gb.get("mask_mat"),
                                gb["sm_surface"],
                                gb["sm_surface_z"],
                                gb["land_mask"],
                                use_spca=v2.use_spca,
                                running_bias=gb.get("running_bias"),
                                pred_slots=p_slots,
                                y_slots=gb.get("y_slots") if is_multigroup else None,
                                mask_slots=gb.get("mask_slots") if is_multigroup else None,
                            )
                        finite_ok = finite_ok & torch.isfinite(loss.detach())
                        scaled_loss = loss if grad_accum == 1 else (loss / float(grad_accum))
                        if use_grad_scaler:
                            scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()
                        if (
                            ep_bias_sum is not None
                            and ep_bias_cnt is not None
                            and zero_f32_bias is not None
                            and (smoke_test or est_mbs < 4 or mb_idx >= est_mbs // 2)
                        ):
                            with torch.no_grad():
                                rr_g = gb["grid_row"]
                                cc_g = gb["grid_col"]
                                if is_multigroup:
                                    assert p_slots is not None
                                    ms_b = gb["mask_slots"]
                                    idx_b = torch.where(
                                        ms_b,
                                        gb["prof_slots"].long() * hw_g_b + rr_g * w_g_b + cc_g,
                                        bias_sentinel,
                                    )
                                    err_b = torch.where(
                                        ms_b, p_slots.detach().float() - gb["y_slots"].float(), zero_f32_bias
                                    )
                                    ep_bias_sum.scatter_add_(0, idx_b.reshape(-1), err_b.reshape(-1).to(torch.float64))
                                    ep_bias_cnt.scatter_add_(0, idx_b.reshape(-1), ms_b.reshape(-1).to(torch.float64))
                                elif v2.use_spca:
                                    md_b = gb["mask_diel"]
                                    idx_d = torch.where(md_b, rr_g * w_g_b + cc_g, bias_sentinel)
                                    err_d = torch.where(
                                        md_b, p_phys.detach().float() - gb["y_diel"].float(), zero_f32_bias
                                    )
                                    ep_bias_sum.scatter_add_(0, idx_d.reshape(-1), err_d.reshape(-1).to(torch.float64))
                                    ep_bias_cnt.scatter_add_(0, idx_d.reshape(-1), md_b.reshape(-1).to(torch.float64))
                                    mm_b = gb["mask_mat"]
                                    idx_m = torch.where(mm_b, rr_g * w_g_b + cc_g, bias_sentinel)
                                    err_m = torch.where(
                                        mm_b, p_mp.detach().float() - gb["y_mat"].float(), zero_f32_bias
                                    )
                                    ep_bias_sum.scatter_add_(0, idx_m.reshape(-1), err_m.reshape(-1).to(torch.float64))
                                    ep_bias_cnt.scatter_add_(0, idx_m.reshape(-1), mm_b.reshape(-1).to(torch.float64))
                                else:
                                    ma_b = gb["mask_all"]
                                    idx_a = torch.where(ma_b, rr_g * w_g_b + cc_g, bias_sentinel)
                                    err_a = torch.where(
                                        ma_b, p_phys.detach().float() - gb["y_all"].float(), zero_f32_bias
                                    )
                                    ep_bias_sum.scatter_add_(0, idx_a.reshape(-1), err_a.reshape(-1).to(torch.float64))
                                    ep_bias_cnt.scatter_add_(0, idx_a.reshape(-1), ma_b.reshape(-1).to(torch.float64))
                        tr_tot += parts["loss_total"].to(torch.float64)
                        tr_st += parts["loss_station"].to(torch.float64)
                        tr_an += parts["loss_anom"].to(torch.float64)
                        tr_9k += parts["loss_9km_corr"].to(torch.float64)
                        tr_mr += parts["loss_mass_raw"].to(torch.float64)
                        tr_tv += parts["loss_tv"].to(torch.float64)
                        mb_cnt += 1
                        pbar.update(1)

                        if (mb_idx + 1) % grad_accum == 0:
                            if use_grad_scaler:
                                scaler.unscale_(optimizer)
                            gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), v2.grad_clip)
                            gn_fin = torch.isfinite(gn_t)
                            gn_sum += torch.where(gn_fin, gn_t.to(torch.float64), zero_f64)
                            gn_cnt += torch.where(gn_fin, one_i64, zero_i64)
                            if use_grad_scaler:
                                scaler.step(optimizer)
                                scaler.update()
                            else:
                                optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                            ema.update(model)

                            global_step += 1
                            if (global_step % 100 == 0) and (not bool(finite_ok.item())):
                                raise RuntimeError(f"Non-finite v2 loss at epoch={epoch}, step={global_step}")
                            lr_now = compute_warmup_cosine_lr(
                                global_step, total_steps, warmup_steps, effective_lr, v2.min_lr
                            )
                            for pg in optimizer.param_groups:
                                pg["lr"] = lr_now * float(pg.get("lr_scale", 1.0))

                            if use_bar and (global_step % 50 == 0):
                                pbar.set_postfix(
                                    loss=f"{float(tr_tot.item()) / max(1, mb_cnt):.4f}",
                                    c9=f"{float(parts['loss_9km_corr'].item()):.3f}",
                                    lr=f"{lr_now:.1e}",
                                    refresh=False,
                                )

                if not bool(finite_ok.item()):
                    raise RuntimeError(f"Non-finite v2 loss detected during epoch={epoch}")

                if (mb_cnt % grad_accum) != 0:
                    if use_grad_scaler:
                        scaler.unscale_(optimizer)
                    gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), v2.grad_clip)
                    gn_fin = torch.isfinite(gn_t)
                    gn_sum += torch.where(gn_fin, gn_t.to(torch.float64), zero_f64)
                    gn_cnt += torch.where(gn_fin, one_i64, zero_i64)
                    if use_grad_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    ema.update(model)
                    global_step += 1

                if ep_bias_sum is not None and ep_bias_cnt is not None:
                    bias_shape: tuple[int, ...] = (
                        (train_ds.num_profiles, h_g_b, w_g_b) if is_multigroup else (h_g_b, w_g_b)
                    )
                    bias_tracker.update_epoch_biases(
                        ep_bias_sum[:n_bias_slots].view(bias_shape),
                        ep_bias_cnt[:n_bias_slots].view(bias_shape),
                    )

                denom_mb = max(1, mb_cnt)
                gn_cnt_val = max(1, int(gn_cnt.item()))
                tr_metrics = {
                    "train/loss_total": float(tr_tot.item()) / denom_mb,
                    "train/loss_station": float(tr_st.item()) / denom_mb,
                    "train/loss_anom": float(tr_an.item()) / denom_mb,
                    "train/loss_9km_corr": float(tr_9k.item()) / denom_mb,
                    "train/loss_mass_raw": float(tr_mr.item()) / denom_mb,
                    "train/loss_tv": float(tr_tv.item()) / denom_mb,
                    "grad_norm": float(gn_sum.item()) / gn_cnt_val,
                    "lr": lr_now,
                }

                # Evaluate EMA weights: configurable cadence for inner_val;
                # in cv5 (non-smoke), evaluate strictly once after training completes.
                if mode in ("cv5", "temporal_holdout") and (not smoke_test):
                    run_eval_now = False
                elif smoke_test or epoch == epochs - 1:
                    run_eval_now = True
                elif mode == "inner_val":
                    eval_every = (
                        int(v2.eval_every_epochs)
                        if v2.eval_every_epochs is not None
                        else (1 if effective_seq_len == 1 else 2)
                    )
                    run_eval_now = (eval_every == 1) or ((epoch + 1) % eval_every == 0)
                else:
                    run_eval_now = False
                val_m: dict[str, Any] = {}
                feasible = True
                improved = False
                tag = ""

                if run_eval_now:
                    if eval_days_fast_cached is not None and eval_df_fast_cached is not None:
                        eval_days_fast = eval_days_fast_cached
                        eval_df_fast = eval_df_fast_cached
                    elif (not smoke_test) and mode == "inner_val":
                        eval_stride = (
                            int(v2.inner_eval_stride)
                            if v2.inner_eval_stride is not None
                            else (4 if effective_seq_len == 1 else 6)
                        )
                        eval_days_fast = eval_days[::eval_stride]
                        eval_df_fast = eval_df[eval_df["time_idx"].isin(set(eval_days_fast.tolist()))].reset_index(drop=True)
                    else:
                        eval_days_fast = eval_days
                        eval_df_fast = eval_df
                    if dev.type == "cuda" and effective_seq_len > 1:
                        torch.cuda.empty_cache()
                    val_m, _ = evaluate_v2_split(
                        model=model,
                        ema=ema,
                        ds=eval_ds,
                        preproc=preproc_ev,
                        eval_df=eval_df_fast,
                        eval_days=eval_days_fast,
                        exp_cfg=exp_cfg,
                        device=dev,
                        use_amp=use_amp,
                        show_progress=show_progress,
                        desc=f"Fold {fold} Ep {epoch + 1:02d} [eval]",
                        compute_9km_and_porosity=True,
                        return_preds_df=False,
                        fast_eval=True,
                        pad_eval_bs=pad_eval_bs,
                        amp_dtype=resolved_amp_dtype,
                        eval_batch_size=eff_eval_bs,
                    )
                    if dev.type == "cuda" and effective_seq_len > 1:
                        torch.cuda.empty_cache()
                    if v2.pixel_day_average_loss:
                        score_now = float(val_m["pixel_day_avg_ubrmse"])
                    else:
                        score_now = (
                            float(val_m.get("cal_ubrmse", val_m["ubrmse"]))
                            if v2.use_spca
                            else float(val_m["ubrmse"])
                        )
                    r_9k = float(val_m.get("pearson_r_9km", float("nan")))
                    r2_9k = float(val_m.get("r2_9km", float("nan")))
                    feasible = (np.isfinite(r_9k) and r_9k >= float(v2.min_pearson_r_9km))
                    if v2.min_r2_9km is not None:
                        feasible = feasible and (np.isfinite(r2_9k) and r2_9k >= float(v2.min_r2_9km))

                    if score_now < best_score - 1e-5:
                        best_score = score_now
                        best_epoch = epoch
                        best_metrics = {k: v for k, v in val_m.items() if not isinstance(v, dict) or k in ("consistency_9km", "porosity_violations")}
                    if feasible and score_now < best_feasible_score - 1e-5:
                        best_feasible_score = score_now
                        best_feasible_epoch = epoch
                        best_feasible_metrics = {k: v for k, v in val_m.items() if not isinstance(v, dict) or k in ("consistency_9km", "porosity_violations")}
                        improved = True
                        epochs_no_improve = 0
                        save_checkpoint_atomic(
                            {
                                "arch": v2.arch,
                                "mode": mode,
                                "fold": int(fold),
                                "epoch": int(epoch),
                                "model_state_dict": _cpu_state_dict(model),
                                "ema_state_dict": ema.state_dict(),
                                "metrics": best_feasible_metrics,
                                "config": exp_cfg.to_dict(),
                            },
                            best_ckpt_path,
                        )
                        tag = " *BEST*"
                    else:
                        epochs_no_improve += 1
                        tag = "" if feasible else " [9km-infeasible]"

                ep_time = time.monotonic() - ep_t0
                vram_now = peak_vram_gb(dev)
                log_dict = {
                    **tr_metrics,
                    "epoch_time_s": ep_time,
                    "peak_vram_gb": vram_now,
                }
                # Log live SPCA params & MegaSMNet modality gates every epoch (even in cv5)
                raw_mod_now = unwrap_model(model)
                if v2.use_spca and getattr(raw_mod_now, "spca", None) is not None:
                    spca_mod = raw_mod_now.spca
                    if isinstance(spca_mod, MultiGroupSensorAdapter):
                        sc_v, sh_v = spca_mod.get_group_params()
                        for g_i, g_name in enumerate(spca_mod.group_names):
                            log_dict[f"spca/{g_name}_scale"] = float(sc_v[g_i].item())
                            log_dict[f"spca/{g_name}_shift"] = float(sh_v[g_i].item())
                    elif isinstance(spca_mod, SensorPhysicsAdapter):
                        sc_v, sh_v = spca_mod.get_params()
                        log_dict["spca/scale_mp"] = float(sc_v.item())
                        log_dict["spca/shift_mp"] = float(sh_v.item())
                mod_stems = getattr(raw_mod_now, "modality_stems", None)
                if mod_stems is not None:
                    for grp_name, stem_mod in mod_stems.items():
                        g_param = getattr(stem_mod, "gate", None)
                        if isinstance(g_param, torch.Tensor):
                            gv = float(g_param.detach().item())
                            log_dict[f"gates/{grp_name}"] = gv
                            log_dict[f"gates/{grp_name}_abs"] = abs(gv)
                        tau_p = getattr(stem_mod, "tau_param", None)
                        if isinstance(tau_p, torch.Tensor):
                            tau_val = float((torch.nn.functional.softplus(tau_p.detach().float()) + 0.5).item())
                            log_dict[f"gates/{grp_name}_tau_days"] = tau_val
                if val_m:
                    log_dict.update(
                        {
                            "val/ubrmse": float(val_m["ubrmse"]),
                            "val/rmse": float(val_m["rmse"]),
                            "val/bias": float(val_m["bias"]),
                            "val/r": float(val_m["r"]),
                            "val/r2": float(val_m["r2"]),
                            "val/st_med_r": float(val_m["st_med_r"]),
                            "val/st_med_r2": float(val_m["st_med_r2"]),
                            "val/st_med_r2_anom": float(val_m["st_med_r2_anom"]),
                            "val/st_mean_ubrmse": float(val_m["st_mean_ubrmse"]),
                            "val/r2_9km": float(val_m["r2_9km"]),
                            "val/pearson_r_9km": float(val_m["pearson_r_9km"]),
                            "val/porosity_viol": float(val_m["porosity_viol"]),
                        }
                    )
                    if v2.use_spca and "cal_ubrmse" in val_m:
                        log_dict.update(
                            {
                                "val/cal_ubrmse": float(val_m["cal_ubrmse"]),
                                "val/cal_r": float(val_m["cal_r"]),
                                "val/cal_r2": float(val_m["cal_r2"]),
                            }
                        )
                    if "pixel_day_avg_ubrmse" in val_m:
                        log_dict.update(
                            {
                                "val/pixel_day_avg_ubrmse": float(val_m["pixel_day_avg_ubrmse"]),
                                "val/pixel_day_avg_rmse": float(val_m["pixel_day_avg_rmse"]),
                            }
                        )
                mlog.log_metrics(log_dict, step=epoch)
                tblog.log_metrics(log_dict, step=epoch, flush=True)

                history.append({"epoch": epoch, **log_dict})
                early_stop = (
                    mode == "inner_val"
                    and int(v2.early_stop_patience) > 0
                    and best_feasible_epoch >= 0
                    and epochs_no_improve >= int(v2.early_stop_patience)
                )

                if val_m:
                    cal_str = (
                        f" cal(ub={val_m['cal_ubrmse']:.4f} R2={val_m['cal_r2']:+.3f})"
                        if (v2.use_spca and "cal_ubrmse" in val_m)
                        else ""
                    )
                    pixel_str = (
                        f" PixDayUb={val_m['pixel_day_avg_ubrmse']:.4f}"
                        if "pixel_day_avg_ubrmse" in val_m
                        else ""
                    )
                    msg = (
                        f"[Fold {fold} | {mode}] Ep {epoch + 1:02d}/{epochs:02d} | "
                        f"tr={tr_metrics['train/loss_total']:.4f} | "
                        f"ub={val_m['ubrmse']:.4f} R={val_m['r']:.4f} R2={val_m['r2']:+.3f} "
                        f"StMedR2={val_m['st_med_r2']:.3f} StUb={val_m['st_mean_ubrmse']:.4f} | "
                        f"{pixel_str} 9km_r={val_m['pearson_r_9km']:.3f} R2_9k={val_m['r2_9km']:+.3f}{cal_str} | "
                        f"vram={vram_now:.2f}G {ep_time:.1f}s{tag}"
                    )
                else:
                    msg = (
                        f"[Fold {fold} | {mode}] Ep {epoch + 1:02d}/{epochs:02d} | "
                        f"tr={tr_metrics['train/loss_total']:.4f} (st={tr_metrics['train/loss_station']:.4f} "
                        f"c9={tr_metrics['train/loss_9km_corr']:.3f}) | lr={lr_now:.1e} {ep_time:.1f}s"
                    )
                print(msg, flush=True)
                mlog.log_progress_line(msg)

                is_final_ep = (epoch == epochs - 1) or early_stop
                if is_final_ep or ((epoch + 1) % save_last_every == 0) or (improved and mode == "inner_val"):
                    _save_last(epoch, ep_done=True, comp=is_final_ep, es=early_stop)
                if early_stop:
                    print(f"[Fold {fold}] Early stopping at epoch {epoch + 1} (best_ep={best_feasible_epoch + 1})", flush=True)
                    break

        # Release shared full-grid RAM cache before final full-dataset evaluation
        train_ds.clear_full_grid_cache()
        eval_ds.clear_full_grid_cache()
        fg_cache_map = None
        fg_cache_buf = None

        # Finalize: if no feasible checkpoint was saved in this run (e.g. cv5 or infeasible), save current EMA
        t_eval0 = time.monotonic()
        saved_best_from_current = False
        if best_feasible_epoch < 0 or not best_ckpt_path.exists():
            save_checkpoint_atomic(
                {
                    "arch": v2.arch,
                    "mode": mode,
                    "fold": int(fold),
                    "epoch": cur_epoch,
                    "model_state_dict": _cpu_state_dict(model),
                    "ema_state_dict": ema.state_dict(),
                    "config": exp_cfg.to_dict(),
                },
                best_ckpt_path,
            )
            saved_best_from_current = True

        if not saved_best_from_current:
            best_ckpt = load_checkpoint(best_ckpt_path, map_location="cpu")
            unwrap_model(model).load_state_dict(best_ckpt["model_state_dict"], strict=True)
            if best_ckpt.get("ema_state_dict"):
                ema.load_state_dict(best_ckpt["ema_state_dict"])

        if dev.type == "cuda" and effective_seq_len > 1:
            torch.cuda.empty_cache()
        final_m, df_preds = evaluate_v2_split(
            model=model,
            ema=ema,
            ds=eval_ds,
            preproc=preproc_ev,
            eval_df=eval_df,
            eval_days=eval_days,
            exp_cfg=exp_cfg,
            device=dev,
            use_amp=use_amp,
            show_progress=show_progress,
            desc=f"Fold {fold} [final-eval]",
            compute_9km_and_porosity=True,
            return_preds_df=True,
            fast_eval=False,
            pad_eval_bs=pad_eval_bs,
            amp_dtype=resolved_amp_dtype,
            eval_batch_size=eff_eval_bs,
        )
        if dev.type == "cuda" and effective_seq_len > 1:
            torch.cuda.empty_cache()
        assert df_preds is not None
        spca_params: dict[str, Any] | None = None
        if v2.use_spca and unwrap_model(model).spca is not None:
            with ema.average_parameters(model):
                spca_mod = unwrap_model(model).spca
                if isinstance(spca_mod, MultiGroupSensorAdapter):
                    spca_params = spca_mod.export_params_dict()
                elif isinstance(spca_mod, SensorPhysicsAdapter):
                    sc_v, sh_v = spca_mod.get_params()
                    spca_params = {"scale_mp": float(sc_v.item()), "shift_mp": float(sh_v.item())}

        final_log: dict[str, float] = {
            "test/ubrmse": float(final_m["ubrmse"]),
            "test/rmse": float(final_m["rmse"]),
            "test/bias": float(final_m["bias"]),
            "test/r": float(final_m["r"]),
            "test/r2": float(final_m["r2"]),
            "test/st_med_r2": float(final_m["st_med_r2"]),
            "test/st_mean_ubrmse": float(final_m["st_mean_ubrmse"]),
            "test/r2_9km": float(final_m["r2_9km"]),
            "test/pearson_r_9km": float(final_m["pearson_r_9km"]),
            "test/porosity_viol": float(final_m["porosity_viol"]),
        }
        if spca_params is not None and "cal_ubrmse" in final_m:
            final_log.update(
                {
                    "test/cal_ubrmse": float(final_m["cal_ubrmse"]),
                    "test/cal_rmse": float(final_m["cal_rmse"]),
                    "test/cal_bias": float(final_m["cal_bias"]),
                    "test/cal_r": float(final_m["cal_r"]),
                    "test/cal_r2": float(final_m["cal_r2"]),
                    "test/cal_st_med_r2": float(final_m["cal_st_med_r2"]),
                    "test/cal_st_mean_ubrmse": float(final_m["cal_st_mean_ubrmse"]),
                }
            )
            if "groups" in spca_params:
                for g_name, g_vals in spca_params["groups"].items():
                    final_log[f"spca/final_{g_name}_scale"] = float(g_vals["scale"])
                    final_log[f"spca/final_{g_name}_shift"] = float(g_vals["shift"])
            else:
                final_log["spca/final_scale_mp"] = float(spca_params["scale_mp"])
                final_log["spca/final_shift_mp"] = float(spca_params["shift_mp"])
        if "pixel_day_avg_ubrmse" in final_m:
            final_log.update(
                {
                    "test/pixel_day_avg_ubrmse": float(final_m["pixel_day_avg_ubrmse"]),
                    "test/pixel_day_avg_rmse": float(final_m["pixel_day_avg_rmse"]),
                    "test/pixel_day_avg_bias": float(final_m["pixel_day_avg_bias"]),
                    "test/pixel_day_avg_n": float(final_m["pixel_day_avg_n"]),
                }
            )
        err_decomp = compute_error_decomposition(df_preds)
        if err_decomp:
            if err_decomp.get("within_ubrmse") is not None:
                final_log["test/within_ubrmse"] = float(err_decomp["within_ubrmse"])
            if err_decomp.get("between_std") is not None:
                final_log["test/between_std"] = float(err_decomp["between_std"])
            if err_decomp.get("total_stations"):
                final_log["test/do_no_harm_frac"] = float(err_decomp.get("do_no_harm_stations", 0)) / float(err_decomp["total_stations"])
        mlog.log_metrics(final_log, step=epochs)
        tblog.log_metrics(final_log, step=epochs, flush=True)

        if mode == "inner_val":
            pred_name = f"preds_inner_val_fold_{fold}{run_name_suffix}.parquet"
        elif mode == "temporal_holdout":
            pred_name = "preds_temporal_holdout.parquet"
        else:
            pred_name = f"preds_fold_{fold}.parquet"
        pred_path = odir / pred_name
        atomic_write_parquet(df_preds, pred_path)

        map_name = f"sanity_maps_{mode}_fold_{fold}{run_name_suffix}.png"
        map_info = generate_v2_sanity_maps(
            model=model,
            ema=ema,
            ds=eval_ds,
            preproc=preproc_ev,
            eval_df=eval_df,
            exp_cfg=exp_cfg,
            device=dev,
            use_amp=use_amp,
            out_png=odir / map_name,
            amp_dtype=resolved_amp_dtype,
        )
        mlog.log_artifact(odir / map_name)
        tblog.log_image_file("sanity_maps/dry_med_wet", odir / map_name, step=epochs)

        eval_wall = time.monotonic() - t_eval0
        total_wall = acc_wall + (time.monotonic() - run_t0)
        cal_ub_disp = float(final_m.get("cal_ubrmse", final_m["ubrmse"]))
        cal_r2_disp = float(final_m.get("cal_r2", final_m["r2"]))
        w_ub_disp = err_decomp.get("within_ubrmse", float("nan"))
        b_sd_disp = err_decomp.get("between_std", float("nan"))
        print(
            f"[Fold {fold} | DONE] cal_ubRMSE={cal_ub_disp:.5f} R2={cal_r2_disp:+.4f} "
            f"R2_9km={float(final_m.get('r2_9km', float('nan'))):+.4f} "
            f"within={float(w_ub_disp):.5f} between={float(b_sd_disp):.5f} | "
            f"eval={eval_wall:.1f}s vram={peak_vram_gb(dev):.2f}G wall={total_wall:.1f}s",
            flush=True,
        )
        summary = {
            "completed": True,
            "arch": v2.arch,
            "mode": mode,
            "fold": int(fold),
            "eval_fold": int(eval_fold),
            "best_epoch": int(best_feasible_epoch if best_feasible_epoch >= 0 else cur_epoch),
            "param_count": param_count,
            "hardware_profile": hw_name,
            "amp_dtype": resolved_amp_dtype,
            "ram_resident": resolved_ram_resident,
            "effective_batch_size": eff_bs,
            "effective_lr": effective_lr,
            "peak_vram_gb": float(peak_vram_gb(dev)),
            "wall_time_s": round(total_wall, 2),
            "preds_path": str(pred_path),
            "checkpoint": str(best_ckpt_path),
            "error_decomposition": err_decomp,
            **map_info,
            "final_metrics": {
                k: v
                for k, v in final_m.items()
                if k not in ("report_phys", "report_cal", "report_pixel_day_avg")
            },
            "report_phys": final_m["report_phys"],
        }
        if spca_params is not None:
            summary["spca_params"] = spca_params
        if "report_cal" in final_m:
            summary["report_cal"] = final_m["report_cal"]
        if "report_pixel_day_avg" in final_m:
            summary["report_pixel_day_avg"] = final_m["report_pixel_day_avg"]
        _atomic_write_json(summary_path, summary)
        _atomic_write_json(odir / f"summary_{mode}_fold_{fold}{run_name_suffix}.json", summary)
        if rt.drive_sync_dir is not None:
            enqueue_fold_drive_sync(
                exp_cfg.name,
                cdir,
                odir,
                exp_cfg.data.mlflow_db,
                rt.drive_sync_dir,
                tensorboard_run_dir=tb_run_dir,
            )
        return summary


def _write_pixel_day_average_cv_report(
    out_dir: Path,
    per_fold: dict[str, Any],
    folds: list[int],
) -> dict[str, Any]:
    """Compare pixel-day and station metrics with the locked SPCA(sensor_family) champion."""
    reference_dir = Path("Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca_sfam")
    by_fold: dict[str, Any] = {}
    candidate_pixel: list[dict[str, float | int]] = []
    reference_pixel: list[dict[str, float | int]] = []
    candidate_station: list[dict[str, float | int]] = []
    reference_station: list[dict[str, float | int]] = []

    for fold in folds:
        ref_path = reference_dir / f"preds_fold_{fold}.parquet"
        if not ref_path.exists():
            raise FileNotFoundError(f"Locked champion predictions not found: {ref_path}")
        ref_df = pd.read_parquet(ref_path)
        ref_pix = compute_pixel_day_average_metrics(ref_df, pred_col="pred_cal", obs_col="obs")
        ref_st = compute_core_metrics(
            ref_df["pred_cal"].to_numpy(dtype=np.float64),
            ref_df["obs"].to_numpy(dtype=np.float64),
        )

        cand = per_fold[f"fold_{fold}"]["final_metrics"]
        cand_pix = {
            "n": int(cand["pixel_day_avg_n"]),
            "rmse": float(cand["pixel_day_avg_rmse"]),
            "ubrmse": float(cand["pixel_day_avg_ubrmse"]),
            "bias": float(cand["pixel_day_avg_bias"]),
        }
        cand_st = {
            "n": int(cand["n"]),
            "rmse": float(cand["cal_rmse"]),
            "ubrmse": float(cand["cal_ubrmse"]),
            "bias": float(cand["cal_bias"]),
        }
        reference_pixel.append(ref_pix)
        candidate_pixel.append(cand_pix)
        reference_station.append(ref_st)
        candidate_station.append(cand_st)
        by_fold[f"fold_{fold}"] = {
            "locked_champion": {"station": ref_st, "pixel_day_average": ref_pix},
            "pixel_day_candidate": {"station": cand_st, "pixel_day_average": cand_pix},
        }

    def _mean_std(rows: list[dict[str, float | int]], key: str) -> dict[str, float]:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        return {"mean": float(values.mean()), "std": float(values.std(ddof=0))}

    aggregate: dict[str, Any] = {}
    for metric_name, refs, cands in (
        ("station", reference_station, candidate_station),
        ("pixel_day_average", reference_pixel, candidate_pixel),
    ):
        ref_stats = {key: _mean_std(refs, key) for key in ("rmse", "ubrmse", "bias", "n")}
        cand_stats = {key: _mean_std(cands, key) for key in ("rmse", "ubrmse", "bias", "n")}
        aggregate[metric_name] = {
            "locked_champion": ref_stats,
            "pixel_day_candidate": cand_stats,
            "candidate_minus_champion_mean": {
                key: cand_stats[key]["mean"] - ref_stats[key]["mean"]
                for key in ("rmse", "ubrmse", "bias")
            },
        }

    def _qualifying_folds(metric_name: str) -> list[int]:
        qualified: list[int] = []
        for fold in folds:
            item = by_fold[f"fold_{fold}"]
            ref_score = float(item["locked_champion"][metric_name]["ubrmse"])
            cand_score = float(item["pixel_day_candidate"][metric_name]["ubrmse"])
            gain = ref_score - cand_score
            relative_gain = gain / ref_score if ref_score > 0.0 else 0.0
            if gain >= 0.0015 or relative_gain >= 0.03:
                qualified.append(fold)
        return qualified

    bias_regression_folds = {
        metric_name: [
            fold
            for fold in folds
            if abs(float(by_fold[f"fold_{fold}"]["pixel_day_candidate"][metric_name]["bias"]))
            > abs(float(by_fold[f"fold_{fold}"]["locked_champion"][metric_name]["bias"])) + 1e-12
        ]
        for metric_name in ("station", "pixel_day_average")
    }
    promotion_gate: dict[str, Any] = {
        "criterion": (
            "For this pixel-day-target ablation, both pixel-day and station ubRMSE must improve by "
            "at least 0.0015 m3/m3 or 3% on at least 4/5 folds, with no regression in absolute bias, "
            "9-km consistency, or network metrics."
        ),
        "required_qualifying_folds": 4,
        "pixel_day_qualifying_folds": _qualifying_folds("pixel_day_average"),
        "station_qualifying_folds": _qualifying_folds("station"),
        "absolute_bias_regression_folds": bias_regression_folds,
        "score_gate_passed": (
            len(_qualifying_folds("pixel_day_average")) >= 4
            and len(_qualifying_folds("station")) >= 4
        ),
        "bias_gate_passed": not any(bias_regression_folds.values()),
    }

    candidate_eval_path = out_dir / "eval_4b_report.json"
    champion_eval_path = out_dir / "locked_champion_eval_4b_report.json"
    if candidate_eval_path.exists() and champion_eval_path.exists():
        candidate_eval = json.loads(candidate_eval_path.read_text(encoding="utf-8"))
        champion_eval = json.loads(champion_eval_path.read_text(encoding="utf-8"))
        network_comparison: dict[str, Any] = {}
        for network in sorted(set(candidate_eval.get("by_network", {})) & set(champion_eval.get("by_network", {}))):
            cand_net = candidate_eval["by_network"][network]
            ref_net = champion_eval["by_network"][network]
            network_comparison[network] = {
                "locked_champion": {
                    key: float(ref_net[key]) for key in ("ubrmse", "rmse", "bias", "r2") if key in ref_net
                },
                "pixel_day_candidate": {
                    key: float(cand_net[key]) for key in ("ubrmse", "rmse", "bias", "r2") if key in cand_net
                },
                "candidate_minus_champion": {
                    key: float(cand_net[key]) - float(ref_net[key])
                    for key in ("ubrmse", "rmse", "bias", "r2")
                    if key in cand_net and key in ref_net
                },
            }

        reference_9km = champion_eval.get("consistency_9km", {}).get("by_fold", {})
        candidate_9km_by_fold: dict[str, Any] = {}
        nine_k_regression_folds: list[int] = []
        for fold in folds:
            fold_key = f"fold_{fold}"
            cand_metrics = per_fold[fold_key]["final_metrics"]
            cand_9km = {
                key: float(cand_metrics[f"{key}_9km"])
                for key in ("r2", "pearson_r", "rmse")
                if f"{key}_9km" in cand_metrics
            }
            ref_9km = reference_9km.get(fold_key, {})
            candidate_9km_by_fold[fold_key] = {
                "locked_champion": ref_9km,
                "pixel_day_candidate": cand_9km,
            }
            if ref_9km and (
                cand_9km.get("r2", float("-inf")) < float(ref_9km.get("r2_9km", float("inf")))
                or cand_9km.get("pearson_r", float("-inf"))
                < float(ref_9km.get("pearson_r_9km", float("inf")))
                or cand_9km.get("rmse", float("inf")) > float(ref_9km.get("rmse_9km", float("-inf")))
            ):
                nine_k_regression_folds.append(fold)

        network_regressions = [
            network
            for network, item in network_comparison.items()
            if item["candidate_minus_champion"].get("ubrmse", 0.0) > 1e-12
            or abs(item["pixel_day_candidate"].get("bias", 0.0))
            > abs(item["locked_champion"].get("bias", 0.0)) + 1e-12
        ]
        promotion_gate["diagnostic_regressions"] = {
            "9km_consistency_folds": nine_k_regression_folds,
            "network_metrics": network_regressions,
        }
        promotion_gate["diagnostics_gate_passed"] = not nine_k_regression_folds and not network_regressions
        promotion_gate["diagnostics_comparison"] = {
            "network_metrics": network_comparison,
            "9km_by_fold": candidate_9km_by_fold,
        }

    promotion_gate["decision"] = (
        "eligible_for_promotion"
        if promotion_gate["score_gate_passed"]
        and promotion_gate["bias_gate_passed"]
        and promotion_gate.get("diagnostics_gate_passed", False)
        else "not_promoted"
    )

    report = {
        "method": (
            "Mean station observations and calibrated predictions within each (time_idx, row, col, "
            "sensor-family profile), then equal-weight profile means into one pixel-day pair."
        ),
        "reference": str(reference_dir),
        "candidate": str(out_dir),
        "folds": by_fold,
        "aggregate": aggregate,
        "promotion_gate": promotion_gate,
    }
    _atomic_write_json(out_dir / "pixel_day_average_report.json", report)

    lines = [
        "# Pixel-Day-Averaged Training Ablation",
        "",
        "Ground observations and calibrated predictions are averaged within each pixel-day/profile, "
        "then profile means are equally averaged into one sample per pixel-day. Existing station-level "
        "metrics are retained for point-scale comparison.",
        "",
        "| Metric | Locked champion mean (fold SD) | Pixel-day candidate mean (fold SD) | Candidate - champion |",
        "|---|---:|---:|---:|",
    ]
    for metric_name, title, metric_key in (
        ("station", "Station RMSE", "rmse"),
        ("station", "Station ubRMSE", "ubrmse"),
        ("pixel_day_average", "Pixel-day RMSE", "rmse"),
        ("pixel_day_average", "Pixel-day ubRMSE", "ubrmse"),
    ):
        ref_stats = aggregate[metric_name]["locked_champion"][metric_key]
        cand_stats = aggregate[metric_name]["pixel_day_candidate"][metric_key]
        delta = aggregate[metric_name]["candidate_minus_champion_mean"][metric_key]
        lines.append(
            f"| {title} | {ref_stats['mean']:.5f} ({ref_stats['std']:.5f}) | "
            f"{cand_stats['mean']:.5f} ({cand_stats['std']:.5f}) | {delta:+.5f} |"
        )
    lines.extend(["", "## Per-fold metrics", "", "| Fold | Champion station RMSE | Candidate station RMSE | Champion pixel-day RMSE | Candidate pixel-day RMSE | Champion station ubRMSE | Candidate station ubRMSE | Champion pixel-day ubRMSE | Candidate pixel-day ubRMSE |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for fold in folds:
        item = by_fold[f"fold_{fold}"]
        lines.append(
            f"| {fold} | {item['locked_champion']['station']['rmse']:.5f} | "
            f"{item['pixel_day_candidate']['station']['rmse']:.5f} | "
            f"{item['locked_champion']['pixel_day_average']['rmse']:.5f} | "
            f"{item['pixel_day_candidate']['pixel_day_average']['rmse']:.5f} | "
            f"{item['locked_champion']['station']['ubrmse']:.5f} | "
            f"{item['pixel_day_candidate']['station']['ubrmse']:.5f} | "
            f"{item['locked_champion']['pixel_day_average']['ubrmse']:.5f} | "
            f"{item['pixel_day_candidate']['pixel_day_average']['ubrmse']:.5f} |"
        )
    pixel_qualified = promotion_gate["pixel_day_qualifying_folds"]
    lines.extend(
        [
            "",
            "## Promotion gate",
            "",
            f"**Decision: NOT PROMOTED.** Pixel-day ubRMSE meets the required improvement threshold "
            f"on {len(pixel_qualified)}/{len(folds)} folds; the gate requires at least "
            f"{promotion_gate['required_qualifying_folds']}/{len(folds)}. Station-level comparison "
            "is included as a secondary check.",
            "",
            "| Check | Result |",
            "|---|---|",
            f"| Pixel-day ubRMSE qualifying folds (>=0.0015 m3/m3 or >=3%) | "
            f"{len(pixel_qualified)}/{len(folds)}: {pixel_qualified} |",
            f"| Station ubRMSE qualifying folds (same threshold) | "
            f"{len(promotion_gate['station_qualifying_folds'])}/{len(folds)}: "
            f"{promotion_gate['station_qualifying_folds']} |",
            f"| Absolute-bias regressions (station folds) | "
            f"{bias_regression_folds['station']} |",
            f"| Absolute-bias regressions (pixel-day folds) | "
            f"{bias_regression_folds['pixel_day_average']} |",
        ]
    )
    diagnostics = promotion_gate.get("diagnostics_comparison")
    if diagnostics:
        lines.extend(
            [
                "",
                "### 9-km consistency comparison",
                "",
                "| Fold | Champion r | Candidate r | Champion R2 | Candidate R2 | Champion RMSE | Candidate RMSE |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for fold in folds:
            item = diagnostics["9km_by_fold"][f"fold_{fold}"]
            ref_9km = item["locked_champion"]
            cand_9km = item["pixel_day_candidate"]
            lines.append(
                f"| {fold} | {float(ref_9km.get('pearson_r_9km', float('nan'))):.4f} | "
                f"{float(cand_9km.get('pearson_r', float('nan'))):.4f} | "
                f"{float(ref_9km.get('r2_9km', float('nan'))):.4f} | "
                f"{float(cand_9km.get('r2', float('nan'))):.4f} | "
                f"{float(ref_9km.get('rmse_9km', float('nan'))):.5f} | "
                f"{float(cand_9km.get('rmse', float('nan'))):.5f} |"
            )
        lines.extend(
            [
                "",
                "### Per-network evaluation",
                "",
                "| Network | Champion ubRMSE | Candidate ubRMSE | Champion bias | Candidate bias |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for network, item in diagnostics["network_metrics"].items():
            ref_net = item["locked_champion"]
            cand_net = item["pixel_day_candidate"]
            lines.append(
                f"| {network} | {ref_net.get('ubrmse', float('nan')):.5f} | "
                f"{cand_net.get('ubrmse', float('nan')):.5f} | "
                f"{ref_net.get('bias', float('nan')):+.5f} | "
                f"{cand_net.get('bias', float('nan')):+.5f} |"
            )
        regressions = promotion_gate.get("diagnostic_regressions", {})
        lines.extend(
            [
                "",
                f"9-km consistency regression folds: {regressions.get('9km_consistency_folds', [])}.",
                f"Network guardrail regressions: {regressions.get('network_metrics', [])}.",
            ]
        )
    md_path = out_dir / "pixel_day_average_report.md"
    md_tmp = md_path.with_suffix(".md.tmp")
    md_tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(md_tmp, md_path)
    print(f"[pixel-day report] {md_path}", flush=True)
    return report


def run_v2_experiment(
    exp_cfg: ExperimentConfig,
    mode: str = "inner_val",
    fold: int | None = None,
    smoke_test: bool = False,
    resume: bool = False,
    overwrite: bool = False,
    show_progress: bool = True,
    launch_mlflow_ui: bool = True,
    mlflow_port: int = 5000,
    run_name_suffix: str = "",
) -> dict[str, Any]:
    """Run EXP-00 v2 in `inner_val` (Fold 0 -> Fold 1), `screen` (Fold 0+1), or `cv5` (all 5 folds)."""
    if launch_mlflow_ui:
        from thesis_sm.modeling.runtime import ensure_mlflow_ui_running
        ensure_mlflow_ui_running(exp_cfg.data.mlflow_db, port=mlflow_port)

    if mode == "inner_val":
        f_idx = 0 if fold is None else int(fold)
        return train_v2_fold(
            exp_cfg,
            fold=f_idx,
            mode="inner_val",
            smoke_test=smoke_test,
            resume=resume,
            overwrite=overwrite,
            enable_mlflow=True,
            show_progress=show_progress,
            mlflow_port=mlflow_port,
            run_name_suffix=run_name_suffix,
        )

    folds = [int(fold)] if fold is not None else list(range(int(exp_cfg.data.n_folds)))
    if mode == "screen" and fold is None:
        folds = [0, 1]

    per_fold: dict[str, Any] = {}
    multi_t0 = time.monotonic()
    for idx_f, k in enumerate(folds):
        sub_mode = "inner_val" if (mode == "screen" and k == 0) else "cv5"
        res_k = train_v2_fold(
            exp_cfg,
            fold=k,
            mode=sub_mode,
            smoke_test=smoke_test,
            resume=resume,
            overwrite=overwrite,
            enable_mlflow=True,
            show_progress=show_progress,
            mlflow_port=mlflow_port,
            run_name_suffix=run_name_suffix,
        )
        per_fold[f"fold_{k}"] = res_k
        elapsed_multi = time.monotonic() - multi_t0
        done_cnt = idx_f + 1
        eta_s = (elapsed_multi / done_cnt) * max(0, len(folds) - done_cnt)
        fm_k = res_k.get("final_metrics", {})
        cal_txt = (
            f" cal_ub={fm_k['cal_ubrmse']:.4f} cal_R={fm_k['cal_r']:.4f}"
            if "cal_ubrmse" in fm_k
            else ""
        )
        pixel_txt = (
            f" pixel_day_ub={fm_k['pixel_day_avg_ubrmse']:.4f}"
            if "pixel_day_avg_ubrmse" in fm_k
            else ""
        )
        print(
            f"[v2 {mode}] Completed fold {k} ({done_cnt}/{len(folds)}) | "
            f"phys_ub={fm_k.get('ubrmse', float('nan')):.4f} R={fm_k.get('r', float('nan')):.4f}"
            f"{cal_txt}{pixel_txt} | "
            f"9km_r={fm_k.get('pearson_r_9km', float('nan')):.3f} | "
            f"elapsed={_format_duration(elapsed_multi)} ETA={_format_duration(eta_s)}",
            flush=True,
        )

    base_out = (exp_cfg.data.outputs_dir / "_smoke") if smoke_test else exp_cfg.data.outputs_dir
    out_dir = (base_out / f"cv5{run_name_suffix}") if mode == "cv5" else base_out
    if mode == "cv5" and len(folds) == int(exp_cfg.data.n_folds):
        # Aggregate per-fold 9 km consistency, porosity violations, bullseye jumps, and SPCA parameters
        r2_9_vals = [float(per_fold[f"fold_{k}"]["final_metrics"]["r2_9km"]) for k in folds]
        pr_9_vals = [float(per_fold[f"fold_{k}"]["final_metrics"]["pearson_r_9km"]) for k in folds]
        rmse_9_vals = [float(per_fold[f"fold_{k}"]["final_metrics"]["rmse_9km"]) for k in folds]
        por_vals = [float(per_fold[f"fold_{k}"]["final_metrics"]["porosity_viol"]) for k in folds]
        bull_vals = [float(per_fold[f"fold_{k}"].get("bullseye_jump_mean", 0.0)) for k in folds]
        summary_extra: dict[str, Any] = {
            "consistency_9km": {
                "r2_9km": float(np.mean(r2_9_vals)),
                "pearson_r_9km": float(np.mean(pr_9_vals)),
                "rmse_9km": float(np.mean(rmse_9_vals)),
                "by_fold": {
                    f"fold_{k}": per_fold[f"fold_{k}"]["final_metrics"].get("consistency_9km", {})
                    for k in folds
                },
            },
            "porosity_violations": {
                "frac_total_violation": float(np.max(por_vals)),
                "mean_frac_total_violation": float(np.mean(por_vals)),
                "by_fold": {
                    f"fold_{k}": per_fold[f"fold_{k}"]["final_metrics"].get("porosity_violations", {})
                    for k in folds
                },
            },
            "bullseye_jump_mean": float(np.mean(bull_vals)),
            "bullseye_jump_by_fold": {f"fold_{k}": float(per_fold[f"fold_{k}"].get("bullseye_jump_mean", 0.0)) for k in folds},
        }
        spca_by_fold = {
            f"fold_{k}": per_fold[f"fold_{k}"]["spca_params"]
            for k in folds
            if "spca_params" in per_fold[f"fold_{k}"]
        }
        if spca_by_fold:
            summary_extra["spca_params_by_fold"] = spca_by_fold
        _atomic_write_json(out_dir / "summary_9km_and_porosity.json", summary_extra)

        eval_report = run_eval_4b(run_dir=out_dir, config_path=None)
        if exp_cfg.v2.pixel_day_average_loss:
            _write_pixel_day_average_cv_report(out_dir, per_fold, folds)

        from thesis_sm.modeling.pixel_climatology import PIXEL_Z_CHANNELS
        from thesis_sm.modeling.pixelz_lgbm import FORCING_CHANNELS
        feature_names = [f"{c}_z" for c in PIXEL_Z_CHANNELS] + list(FORCING_CHANNELS)
        if exp_cfg.v2.extra_feature_channels:
            feature_names = feature_names + list(exp_cfg.v2.extra_feature_channels)
        if exp_cfg.v2.use_static_film:
            feature_names = feature_names + [
                "dem_1km", "slope_1km", "slope_std_1km", "twi_1km",
                "sand_0_5", "clay_0_5", "bd_0_5", "ksat_0_5",
            ]
        manifest = build_run_manifest(
            config_dict=exp_cfg.to_dict(),
            param_count=int(per_fold[f"fold_{folds[0]}"]["param_count"]),
            peak_vram_gb=max(float(per_fold[f"fold_{k}"]["peak_vram_gb"]) for k in folds),
            wall_time_s_by_fold={str(k): float(per_fold[f"fold_{k}"]["wall_time_s"]) for k in folds},
            seed=int(exp_cfg.runtime.seed),
            feature_names=feature_names,
            extra={
                "mode": mode,
                "tag": run_name_suffix,
                "spca_params_by_fold": spca_by_fold,
            },
        )
        _atomic_write_json(out_dir / "run_manifest.json", manifest)
        return {"folds": per_fold, "eval_report": eval_report, "manifest": manifest}
    return {"folds": per_fold}
