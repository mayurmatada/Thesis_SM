"""Phase 4: Stage 2 sparse ground fine-tuning (inner_val, inner_sweep, and 5-fold outer refit)."""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from thesis_sm.eval.baselines import atomic_write_parquet, load_enriched_ground_obs
from thesis_sm.eval.diagnostics import _atomic_write_json, build_run_manifest, evaluate_predictions_table
from thesis_sm.eval.gpu_accumulators import GPU9kmAccumulator, GPUPorosityAccumulator
from thesis_sm.eval.metrics import compute_core_metrics
from thesis_sm.modeling.config import ExperimentConfig
from thesis_sm.modeling.dataset import (
    DownscaleDataset,
    GPUInputPreprocessor,
    RawBatchStreamer,
    YearStratifiedDaySampler,
)
from thesis_sm.modeling.losses import Stage2CompositeLoss, StationRunningBiasTracker
from thesis_sm.modeling.runtime import (
    EMA,
    MLflowRunLogger,
    amp_autocast,
    bootstrap_environment,
    build_adamw,
    ensure_mlflow_ui_running,
    get_device,
    load_checkpoint,
    maybe_compile_model,
    peak_vram_gb,
    save_checkpoint_atomic,
    save_on_interrupt,
    seed_everything,
    sync_state_dict_inplace,
    unwrap_model,
)
from thesis_sm.modeling.spatial_ops import block_majority_fold
from thesis_sm.modeling.train_stage1 import (
    _cpu_state_dict,
    _device_label,
    _format_duration,
)
from thesis_sm.models import build_model


def resolve_stage2_folds(
    fold: int,
    mode: str,
    n_folds: int = 5,
    inner_val_fold: int | None = None,
) -> tuple[tuple[int, ...], int | None]:
    """Return `(train_folds, inner_val_fold_or_None)` keeping outer test `fold` strictly held out."""
    if mode not in ("inner_val", "inner_sweep", "refit"):
        raise ValueError(f"Unsupported Stage 2 mode {mode!r}; expected 'inner_val', 'inner_sweep', or 'refit'")
    nf = int(n_folds)
    k = int(fold)
    if not (0 <= k < nf):
        raise ValueError(f"fold must be in [0, {nf - 1}], got {k}")

    if mode == "refit":
        train_folds = tuple(f for f in range(nf) if f != k)
        return train_folds, None

    if nf < 3:
        raise ValueError(f"n_folds must be >= 3 for {mode}, got {nf}")
    if inner_val_fold is not None:
        val_f = int(inner_val_fold)
        if not (0 <= val_f < nf):
            raise ValueError(f"inner_val_fold must be in [0, {nf - 1}], got {val_f}")
        if val_f == k:
            raise ValueError(f"inner_val_fold ({val_f}) cannot equal outer test fold ({k})")
    else:
        val_f = (k + 1) % nf
    train_folds = tuple(f for f in range(nf) if f not in (k, val_f))
    return train_folds, val_f


def compute_cosine_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    min_lr: float,
) -> float:
    """Smooth cosine decay from `base_lr` to `min_lr` over `total_steps`."""
    s = max(0, int(step))
    t_tot = max(1, int(total_steps))
    progress = min(1.0, float(s) / float(t_tot))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr) + (float(base_lr) - float(min_lr)) * cosine


def compute_warmup_cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float,
    warmup_start_factor: float = 0.1,
) -> float:
    """Linear warmup from `base_lr * warmup_start_factor` followed by cosine decay to `min_lr`."""
    s = max(0, int(step))
    w = max(0, int(warmup_steps))
    t_tot = max(1, int(total_steps))
    if w > 0 and s < w:
        start_lr = float(base_lr) * float(warmup_start_factor)
        return start_lr + (float(base_lr) - start_lr) * (float(s) / float(w))
    decay_steps = max(1, t_tot - w)
    return compute_cosine_lr(s - w, decay_steps, base_lr, min_lr)


class Stage2LRScheduler:
    """Adaptive LR scheduler supporting cosine, warmup+cosine, and validation-plateau decay."""

    def __init__(
        self,
        mode: str,
        total_steps: int,
        warmup_steps: int,
        warmup_epochs: int,
        encoder_deep_lr: float,
        encoder_deep_min_lr: float,
        decoder_lr: float,
        decoder_min_lr: float,
        plateau_factor: float = 0.5,
        plateau_patience: int = 2,
        plateau_min_delta: float = 1e-4,
        plateau_cooldown: int = 0,
        is_refit: bool = False,
        warmup_start_factor: float = 0.1,
    ) -> None:
        raw_mode = str(mode).strip().lower()
        if raw_mode not in ("cosine", "warmup_cosine", "plateau"):
            raise ValueError(f"Unsupported Stage 2 lr_scheduler {mode!r}")
        self.requested_mode = raw_mode
        self.effective_mode = "warmup_cosine" if (is_refit and raw_mode == "plateau") else raw_mode
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.encoder_deep_lr = float(encoder_deep_lr)
        self.encoder_deep_min_lr = float(encoder_deep_min_lr)
        self.decoder_lr = float(decoder_lr)
        self.decoder_min_lr = float(decoder_min_lr)
        self.plateau_factor = float(plateau_factor)
        self.plateau_patience = int(plateau_patience)
        self.plateau_min_delta = float(plateau_min_delta)
        self.plateau_cooldown = int(plateau_cooldown)
        self.warmup_start_factor = float(warmup_start_factor)

        self.scale: float = 1.0
        self.best_metric: float = float("inf")
        self.seen_feasible: bool = False
        self.num_bad_epochs: int = 0
        self.cooldown_counter: int = 0
        self.num_reductions: int = 0

    def _compute_lrs(self, step: int) -> tuple[float, float]:
        s = max(0, int(step))
        if self.effective_mode in ("cosine", "warmup_cosine"):
            eff_warmup = 0 if (self.effective_mode == "cosine" and self.warmup_steps == 0) else self.warmup_steps
            deep_lr = compute_warmup_cosine_lr(
                s,
                self.total_steps,
                eff_warmup,
                self.encoder_deep_lr,
                self.encoder_deep_min_lr,
                warmup_start_factor=self.warmup_start_factor,
            )
            dec_lr = compute_warmup_cosine_lr(
                s,
                self.total_steps,
                eff_warmup,
                self.decoder_lr,
                self.decoder_min_lr,
                warmup_start_factor=self.warmup_start_factor,
            )
            return deep_lr, dec_lr

        if self.warmup_steps > 0 and s < self.warmup_steps:
            factor = self.warmup_start_factor + (1.0 - self.warmup_start_factor) * (
                float(s) / float(self.warmup_steps)
            )
            return self.encoder_deep_lr * factor, self.decoder_lr * factor

        deep_lr = max(self.encoder_deep_min_lr, self.encoder_deep_lr * self.scale)
        dec_lr = max(self.decoder_min_lr, self.decoder_lr * self.scale)
        return deep_lr, dec_lr

    def apply_step(self, optimizer: torch.optim.Optimizer, step: int) -> tuple[float, float]:
        deep_lr, dec_lr = self._compute_lrs(step)
        if len(optimizer.param_groups) >= 2:
            optimizer.param_groups[0]["lr"] = float(deep_lr)
            optimizer.param_groups[1]["lr"] = float(dec_lr)
        elif len(optimizer.param_groups) == 1:
            optimizer.param_groups[0]["lr"] = float(dec_lr)
        return float(deep_lr), float(dec_lr)

    def step_epoch(
        self,
        optimizer: torch.optim.Optimizer,
        val_metric: float,
        epoch: int,
        feasible: bool = True,
    ) -> bool:
        if self.effective_mode != "plateau" or not np.isfinite(val_metric):
            return False

        metric = float(val_metric)
        if feasible and not self.seen_feasible:
            self.seen_feasible = True
            self.best_metric = metric
            self.num_bad_epochs = 0
            return False
        if (feasible or not self.seen_feasible) and (metric < self.best_metric - self.plateau_min_delta):
            self.best_metric = metric
            self.num_bad_epochs = 0
            return False

        if int(epoch) + 1 <= self.warmup_epochs:
            return False

        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return False

        self.num_bad_epochs += 1
        if self.plateau_patience >= 1 and self.num_bad_epochs >= self.plateau_patience:
            has_deep = len(optimizer.param_groups) >= 2
            cur_deep = (
                max(self.encoder_deep_min_lr, self.encoder_deep_lr * self.scale)
                if has_deep
                else self.encoder_deep_min_lr
            )
            cur_dec = max(self.decoder_min_lr, self.decoder_lr * self.scale)
            can_reduce_deep = has_deep and (cur_deep > self.encoder_deep_min_lr + 1e-12)
            can_reduce_dec = cur_dec > self.decoder_min_lr + 1e-12
            if can_reduce_deep or can_reduce_dec:
                self.scale *= self.plateau_factor
                self.num_bad_epochs = 0
                self.cooldown_counter = self.plateau_cooldown
                self.num_reductions += 1
                self.apply_step(optimizer, max(self.warmup_steps, 1))
                return True
        return False

    def state_dict(self) -> dict[str, Any]:
        return {
            "requested_mode": self.requested_mode,
            "effective_mode": self.effective_mode,
            "scale": float(self.scale),
            "best_metric": float(self.best_metric),
            "seen_feasible": bool(self.seen_feasible),
            "num_bad_epochs": int(self.num_bad_epochs),
            "cooldown_counter": int(self.cooldown_counter),
            "num_reductions": int(self.num_reductions),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.scale = float(state.get("scale", 1.0))
        self.best_metric = float(state.get("best_metric", float("inf")))
        self.seen_feasible = bool(state.get("seen_feasible", False))
        self.num_bad_epochs = int(state.get("num_bad_epochs", 0))
        self.cooldown_counter = int(state.get("cooldown_counter", 0))
        self.num_reductions = int(state.get("num_reductions", 0))


def _set_stage2_optimizer_lrs(
    optimizer: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    encoder_deep_lr: float,
    encoder_deep_min_lr: float,
    decoder_lr: float,
    decoder_min_lr: float,
) -> tuple[float, float]:
    """Update deep-encoder and decoder param-group learning rates via cosine decay."""
    deep_lr_now = compute_cosine_lr(step, total_steps, encoder_deep_lr, encoder_deep_min_lr)
    dec_lr_now = compute_cosine_lr(step, total_steps, decoder_lr, decoder_min_lr)
    if len(optimizer.param_groups) >= 2:
        optimizer.param_groups[0]["lr"] = deep_lr_now
        optimizer.param_groups[1]["lr"] = dec_lr_now
    elif len(optimizer.param_groups) == 1:
        optimizer.param_groups[0]["lr"] = dec_lr_now
    return deep_lr_now, dec_lr_now


def _build_backbone(exp_cfg: ExperimentConfig, device: torch.device) -> nn.Module:
    m_cfg = exp_cfg.model
    model = build_model(
        m_cfg.arch,
        in_channels=m_cfg.in_channels,
        out_channels=m_cfg.out_channels,
        channels=m_cfg.channels,
        norm_groups=m_cfg.norm_groups,
        decoder_dropout=m_cfg.decoder_dropout,
        pad_multiple=m_cfg.pad_multiple,
        activation_checkpointing=m_cfg.activation_checkpointing,
    )
    if exp_cfg.runtime.use_channels_last:
        return model.to(device=device, memory_format=torch.channels_last)
    return model.to(device=device)


class Stage2ModelBundle:
    """Reusable compiled training + evaluation U-Net bundle that reloads weights in-place."""

    def __init__(
        self,
        exp_cfg: ExperimentConfig,
        device: torch.device,
        compile_enabled: bool = True,
        smoke_test: bool = False,
    ) -> None:
        self.exp_cfg = exp_cfg
        self.device = device
        self.compile_enabled = bool(exp_cfg.runtime.use_compile and compile_enabled)
        self.smoke_test = bool(smoke_test)
        self.compile_note_shown = False

        raw_train = _build_backbone(exp_cfg, device=device)
        self.raw_train_model = raw_train
        self.train_model = maybe_compile_model(
            raw_train,
            enabled=self.compile_enabled,
            smoke_test=self.smoke_test,
            mode="default",
        )

        raw_eval = _build_backbone(exp_cfg, device=device)
        raw_eval.eval()
        for p in raw_eval.parameters():
            p.requires_grad = False
        self.eval_model = maybe_compile_model(
            raw_eval,
            enabled=self.compile_enabled,
            smoke_test=self.smoke_test,
            mode="default",
        )
        self._raw_eval_model: nn.Module | None = None

    def get_raw_eval_model(self) -> nn.Module:
        """Lazily build & compile secondary eval model for fused raw-bias + EMA validation."""
        if self._raw_eval_model is None:
            raw_copy = _build_backbone(self.exp_cfg, device=self.device)
            raw_copy.eval()
            for p in raw_copy.parameters():
                p.requires_grad = False
            self._raw_eval_model = maybe_compile_model(
                raw_copy,
                enabled=self.compile_enabled,
                smoke_test=self.smoke_test,
                mode="default",
            )
        return self._raw_eval_model

    def load_weights_and_freeze(
        self,
        state_dict: dict[str, torch.Tensor],
        stage2_cfg: Any | None = None,
    ) -> tuple[list[dict[str, Any]], list[nn.Parameter]]:
        """Load weights into `train_model` in-place and configure Stage 2 frozen param groups."""
        self.raw_train_model.load_state_dict(state_dict, strict=True)
        s2_cfg = stage2_cfg if stage2_cfg is not None else self.exp_cfg.stage2_unet
        if bool(getattr(s2_cfg, "reset_head_to_zero", False)) and hasattr(self.raw_train_model, "head_conv"):
            with torch.no_grad():
                self.raw_train_model.head_conv.weight.zero_()
                if self.raw_train_model.head_conv.bias is not None:
                    self.raw_train_model.head_conv.bias.zero_()
        if hasattr(self.raw_train_model, "get_stage2_param_groups"):
            groups = self.raw_train_model.get_stage2_param_groups(
                freeze_encoder_levels=s2_cfg.freeze_encoder_levels,
                encoder_deep_lr=s2_cfg.encoder_deep_lr,
                decoder_lr=s2_cfg.decoder_lr,
                weight_decay=s2_cfg.weight_decay,
                freeze_bottleneck=s2_cfg.freeze_bottleneck,
                freeze_decoder_levels=s2_cfg.freeze_decoder_levels,
                decoder_dropout_override=s2_cfg.decoder_dropout_override,
            )
        else:
            all_p = [p for p in self.raw_train_model.parameters() if p.requires_grad]
            groups = [{"params": all_p, "lr": float(s2_cfg.decoder_lr), "weight_decay": float(s2_cfg.weight_decay)}]

        if hasattr(self.raw_train_model, "enc_blocks"):
            for lvl in s2_cfg.freeze_encoder_levels:
                for p in self.raw_train_model.enc_blocks[int(lvl)].parameters():
                    if p.requires_grad:
                        raise RuntimeError(f"Expected encoder level {lvl} to be frozen (requires_grad=False).")
        if s2_cfg.freeze_bottleneck and hasattr(self.raw_train_model, "bottleneck"):
            for p in self.raw_train_model.bottleneck.parameters():
                if p.requires_grad:
                    raise RuntimeError("Expected bottleneck to be frozen (requires_grad=False).")
        if hasattr(self.raw_train_model, "dec_blocks"):
            for lvl in s2_cfg.freeze_decoder_levels:
                idx = int(lvl)
                for mod in (
                    self.raw_train_model.up_blocks[idx],
                    self.raw_train_model.attn_gates[idx],
                    self.raw_train_model.dec_blocks[idx],
                ):
                    for p in mod.parameters():
                        if p.requires_grad:
                            raise RuntimeError(f"Expected decoder level {idx} to be frozen (requires_grad=False).")

        trainable_params = [p for g in groups for p in g["params"]]
        return groups, trainable_params


def apply_stage2_spatial_batch_transform(
    x: torch.Tensor,
    sm_surface: torch.Tensor,
    y_ground: torch.Tensor,
    station_mask: torch.Tensor,
    theta_sat: torch.Tensor,
    land_mask: torch.Tensor,
    running_bias: torch.Tensor | None = None,
    patch_size: int | None = None,
    spatial_augment: bool = False,
    station_dropout_prob: float = 0.0,
    generator: torch.Generator | None = None,
    use_channels_last: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Apply GPU random station-centered cropping, D4 spatial augmentation, and station dropout."""
    b_sz = int(x.shape[0])
    h, w = int(x.shape[-2]), int(x.shape[-1])
    sat_b = theta_sat.expand(b_sz, -1, -1, -1)
    land_b = land_mask.expand(b_sz, -1, -1, -1)

    rb_b: torch.Tensor | None = None
    if running_bias is not None:
        rb = running_bias
        if rb.ndim == 2:
            rb = rb.unsqueeze(0).unsqueeze(0)
        elif rb.ndim == 3:
            rb = rb.unsqueeze(1)
        rb_b = rb.expand(b_sz, -1, -1, -1)

    # 1. Random station-centered spatial crop
    if patch_size is not None:
        p = min(int(patch_size), h, w)
        if p < h or p < w:
            x_crops: list[torch.Tensor] = []
            sm_crops: list[torch.Tensor] = []
            y_crops: list[torch.Tensor] = []
            st_crops: list[torch.Tensor] = []
            sat_crops: list[torch.Tensor] = []
            land_crops: list[torch.Tensor] = []
            rb_crops: list[torch.Tensor] = []

            for b in range(b_sz):
                coords = torch.nonzero(station_mask[b, 0], as_tuple=False)
                if coords.shape[0] > 0:
                    pick = int(torch.randint(0, int(coords.shape[0]), (1,), generator=generator, device=x.device).item())
                    r_s = int(coords[pick, 0].item())
                    c_s = int(coords[pick, 1].item())
                else:
                    r_s = h // 2
                    c_s = w // 2
                r_lo = max(0, r_s - p + 1)
                r_hi = min(h - p, r_s)
                c_lo = max(0, c_s - p + 1)
                c_hi = min(w - p, c_s)
                r0 = r_lo if r_lo >= r_hi else int(torch.randint(r_lo, r_hi + 1, (1,), generator=generator, device=x.device).item())
                c0 = c_lo if c_lo >= c_hi else int(torch.randint(c_lo, c_hi + 1, (1,), generator=generator, device=x.device).item())

                x_crops.append(x[b, :, r0 : r0 + p, c0 : c0 + p])
                sm_crops.append(sm_surface[b, :, r0 : r0 + p, c0 : c0 + p])
                y_crops.append(y_ground[b, :, r0 : r0 + p, c0 : c0 + p])
                st_crops.append(station_mask[b, :, r0 : r0 + p, c0 : c0 + p])
                sat_crops.append(sat_b[b, :, r0 : r0 + p, c0 : c0 + p])
                land_crops.append(land_b[b, :, r0 : r0 + p, c0 : c0 + p])
                if rb_b is not None:
                    rb_crops.append(rb_b[b, :, r0 : r0 + p, c0 : c0 + p])

            x = torch.stack(x_crops, dim=0)
            sm_surface = torch.stack(sm_crops, dim=0)
            y_ground = torch.stack(y_crops, dim=0)
            station_mask = torch.stack(st_crops, dim=0)
            sat_b = torch.stack(sat_crops, dim=0)
            land_b = torch.stack(land_crops, dim=0)
            rb_b = torch.stack(rb_crops, dim=0) if rb_b is not None else None
            h, w = p, p

    # 2. Random D4 spatial augmentation (H/V flips + 90-deg rotations when square)
    if spatial_augment:
        is_square = h == w
        x_aug: list[torch.Tensor] = []
        sm_aug: list[torch.Tensor] = []
        y_aug: list[torch.Tensor] = []
        st_aug: list[torch.Tensor] = []
        sat_aug: list[torch.Tensor] = []
        land_aug: list[torch.Tensor] = []
        rb_aug: list[torch.Tensor] = []

        flips = torch.rand((b_sz, 2), generator=generator, device=x.device) < 0.5
        rots = (
            torch.randint(0, 4, (b_sz,), generator=generator, device=x.device)
            if is_square
            else torch.zeros((b_sz,), dtype=torch.int64, device=x.device)
        )
        for b in range(b_sz):
            dims: list[int] = []
            if bool(flips[b, 0].item()):
                dims.append(-2)
            if bool(flips[b, 1].item()):
                dims.append(-1)
            k_rot = int(rots[b].item())

            def _xform(t: torch.Tensor) -> torch.Tensor:
                out = torch.flip(t, dims) if dims else t
                if k_rot > 0:
                    out = torch.rot90(out, k_rot, dims=(-2, -1))
                return out

            x_aug.append(_xform(x[b]))
            sm_aug.append(_xform(sm_surface[b]))
            y_aug.append(_xform(y_ground[b]))
            st_aug.append(_xform(station_mask[b]))
            sat_aug.append(_xform(sat_b[b]))
            land_aug.append(_xform(land_b[b]))
            if rb_b is not None:
                rb_aug.append(_xform(rb_b[b]))

        x = torch.stack(x_aug, dim=0)
        sm_surface = torch.stack(sm_aug, dim=0)
        y_ground = torch.stack(y_aug, dim=0)
        station_mask = torch.stack(st_aug, dim=0)
        sat_b = torch.stack(sat_aug, dim=0)
        land_b = torch.stack(land_aug, dim=0)
        rb_b = torch.stack(rb_aug, dim=0) if rb_b is not None else None

    # 3. Random station pixel dropout (branch-free guard keeps >=1 active station if batch had any)
    drop_p = float(station_dropout_prob)
    if drop_p > 0.0:
        keep = torch.rand(station_mask.shape, generator=generator, device=station_mask.device) >= drop_p
        dropped = station_mask & keep
        station_mask = torch.where(dropped.any(), dropped, station_mask)

    if use_channels_last and x.ndim == 4:
        x = x.contiguous(memory_format=torch.channels_last)

    return x, sm_surface, y_ground, station_mask, sat_b, land_b, rb_b


def _select_active_days(
    active_days: np.ndarray,
    max_days_override: int | None,
    smoke_test: bool,
    smoke_cap: int,
) -> np.ndarray:
    if max_days_override is not None:
        cap = min(int(max_days_override), len(active_days))
    elif smoke_test:
        cap = min(int(smoke_cap), len(active_days))
    else:
        return active_days
    if cap <= 0 or len(active_days) == 0:
        return np.empty(0, dtype=np.int32)
    pick = np.linspace(0, len(active_days) - 1, cap, dtype=int)
    return active_days[pick].astype(np.int32)


def _stage1_best_ckpt_path(exp_cfg: ExperimentConfig, fold: int, smoke_test: bool = False) -> Path:
    base = exp_cfg.data.checkpoints_dir / "stage1" / f"fold_{int(fold)}" / "best.pt"
    if base.exists() or not smoke_test:
        return base
    smoke_alt = exp_cfg.data.checkpoints_dir / "stage1" / "_smoke" / f"fold_{int(fold)}" / "best.pt"
    return smoke_alt if smoke_alt.exists() else base


def _stage2_ckpt_base(exp_cfg: ExperimentConfig, smoke_test: bool) -> Path:
    base = exp_cfg.data.checkpoints_dir / "stage2"
    return (base / "_smoke") if smoke_test else base


def _stage2_out_base(exp_cfg: ExperimentConfig, smoke_test: bool) -> Path:
    return (exp_cfg.data.outputs_dir / "_smoke") if smoke_test else exp_cfg.data.outputs_dir


def _build_day_station_index(
    df_obs: pd.DataFrame,
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, np.ndarray]]:
    """Precompute per-day `(row_gpu, col_gpu, df_pos_np)` mappings for zero-copy GPU station gathers."""
    day_map: dict[int, tuple[torch.Tensor, torch.Tensor, np.ndarray]] = {}
    if df_obs.empty:
        return day_map
    rows_np = df_obs["row"].to_numpy(dtype=np.int64)
    cols_np = df_obs["col"].to_numpy(dtype=np.int64)
    for t_val, grp_idx in df_obs.groupby("time_idx", sort=False).groups.items():
        pos_np = np.asarray(list(grp_idx), dtype=np.int64)
        rr_t = torch.as_tensor(rows_np[pos_np], dtype=torch.int64, device=device)
        cc_t = torch.as_tensor(cols_np[pos_np], dtype=torch.int64, device=device)
        day_map[int(t_val)] = (rr_t, cc_t, pos_np)
    return day_map


def _gather_station_preds(
    pred_tensor: torch.Tensor,
    day_indices: Sequence[int],
    day_map: dict[int, tuple[torch.Tensor, torch.Tensor, np.ndarray]],
    pred_parts: list[torch.Tensor],
    pos_parts: list[np.ndarray],
) -> None:
    """Gather sparse station pixels on GPU without transferring full `(B, H, W)` grids to CPU."""
    p3 = pred_tensor.squeeze(1).float()
    for b_i, d_t in enumerate(day_indices):
        item = day_map.get(int(d_t))
        if item is None:
            continue
        rr_t, cc_t, pos_np = item
        pred_parts.append(p3[b_i, rr_t, cc_t])
        pos_parts.append(pos_np)


@torch.inference_mode()
def compute_exact_running_bias(
    eval_model: nn.Module,
    source_weights: dict[str, torch.Tensor],
    train_ds: DownscaleDataset,
    active_days: np.ndarray,
    preproc: GPUInputPreprocessor,
    streamer: RawBatchStreamer,
    device: torch.device,
    use_amp: bool,
    use_channels_last: bool,
    show_progress: bool = True,
    progress_desc: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact epoch-start per-station-pixel `(sum_err_hw, count_hw)` across `active_days`."""
    h, w = train_ds.grid_shape
    sum_err_hw = torch.zeros((h, w), dtype=torch.float64, device=device)
    count_hw = torch.zeros((h, w), dtype=torch.float64, device=device)
    if len(active_days) == 0:
        return sum_err_hw.float().cpu(), count_hw.float().cpu()

    sync_state_dict_inplace(source_weights, eval_model)
    eval_model.eval()
    sorted_days = np.sort(np.asarray(active_days, dtype=np.int32))
    pad_eval = bool(device.type == "cuda" and len(sorted_days) >= streamer.batch_size)
    zero_f32 = torch.zeros((), dtype=torch.float32, device=device)
    n_batches = max(1, int(math.ceil(len(sorted_days) / max(1, streamer.batch_size))))
    use_bar = bool(show_progress and sys.stderr.isatty())

    with tqdm(
        total=n_batches,
        desc=progress_desc or "bias-init",
        file=sys.stderr,
        leave=False,
        dynamic_ncols=True,
        disable=not use_bar,
    ) as pbar:
        for batch in streamer.iter_batches(sorted_days, drop_last=False, pad_to_batch_size=pad_eval):
            gb = preproc.transform(
                batch["dyn_raw"],
                batch["lst_raw"],
                batch["target_raw"],
                use_channels_last=use_channels_last,
            )
            with amp_autocast(device, enabled=use_amp):
                theta_hat = eval_model(gb["x"], sm_surface=gb["sm_surface"])
            actual_b = int(batch["actual_batch_size"])
            pred = theta_hat[:actual_b, 0].float()
            y_g = gb["y_ground"][:actual_b, 0].float()
            st_m = gb["station_mask"][:actual_b, 0]
            err = torch.where(st_m, pred - y_g, zero_f32)
            sum_err_hw += err.sum(dim=0, dtype=torch.float64)
            count_hw += st_m.sum(dim=0, dtype=torch.float64)
            pbar.update(1)

    return sum_err_hw.float().cpu(), count_hw.float().cpu()


@torch.inference_mode()
def evaluate_stage2_validation(
    ema_eval_model: nn.Module,
    ema_state: dict[str, torch.Tensor],
    val_ds: DownscaleDataset,
    val_df: pd.DataFrame,
    val_active_days: np.ndarray,
    val_preproc: GPUInputPreprocessor,
    streamer: RawBatchStreamer,
    heldout_block_mask: np.ndarray,
    device: torch.device,
    block_size: int,
    min_valid_frac: float,
    use_amp: bool,
    use_channels_last: bool,
    raw_eval_model: nn.Module | None = None,
    raw_state: dict[str, torch.Tensor] | None = None,
    train_preproc: GPUInputPreprocessor | None = None,
    train_active_days: np.ndarray | None = None,
    show_progress: bool = True,
    progress_desc: str | None = None,
) -> tuple[dict[str, Any], tuple[torch.Tensor, torch.Tensor] | None]:
    """Score EMA weights on inner validation fold and optionally compute next-epoch exact bias in one disk pass."""
    sync_state_dict_inplace(ema_state, ema_eval_model)
    ema_eval_model.eval()

    compute_next_bias = (
        raw_eval_model is not None
        and raw_state is not None
        and train_preproc is not None
        and train_active_days is not None
        and len(train_active_days) > 0
    )
    if compute_next_bias:
        assert raw_eval_model is not None and raw_state is not None
        sync_state_dict_inplace(raw_state, raw_eval_model)
        raw_eval_model.eval()

    val_day_set = {int(d) for d in np.asarray(val_active_days, dtype=np.int32).tolist()}
    if not val_df.empty:
        val_day_set.update(int(d) for d in val_df["time_idx"].unique().tolist())

    if compute_next_bias:
        assert train_active_days is not None
        train_day_set = {int(d) for d in np.asarray(train_active_days, dtype=np.int32).tolist()}
        eval_days = np.asarray(sorted(val_day_set | train_day_set), dtype=np.int32)
    else:
        train_day_set = set()
        eval_days = np.asarray(sorted(val_day_set), dtype=np.int32)

    acc_9km_all = GPU9kmAccumulator(
        val_ds.valid_land_mask,
        block_size=block_size,
        min_valid_frac=min_valid_frac,
        device=device,
    )
    acc_9km_heldout = GPU9kmAccumulator(
        val_ds.valid_land_mask,
        block_size=block_size,
        min_valid_frac=min_valid_frac,
        device=device,
        block_filter=heldout_block_mask,
    )
    acc_por = GPUPorosityAccumulator(val_ds.theta_sat, val_ds.valid_land_mask, device=device)

    day_map = _build_day_station_index(val_df, device=device)
    pred_parts: list[torch.Tensor] = []
    pos_parts: list[np.ndarray] = []

    h, w = val_ds.grid_shape
    next_sum_err = torch.zeros((h, w), dtype=torch.float64, device=device) if compute_next_bias else None
    next_cnt = torch.zeros((h, w), dtype=torch.float64, device=device) if compute_next_bias else None
    zero_f32 = torch.zeros((), dtype=torch.float32, device=device)

    pad_eval = bool(device.type == "cuda" and len(eval_days) >= streamer.batch_size)
    n_val_batches = max(1, int(math.ceil(len(eval_days) / max(1, streamer.batch_size))))
    use_bar = bool(show_progress and sys.stderr.isatty())
    with tqdm(
        total=n_val_batches,
        desc=progress_desc or "val",
        file=sys.stderr,
        leave=False,
        dynamic_ncols=True,
        disable=not use_bar,
    ) as pbar:
        for batch in streamer.iter_batches(eval_days, drop_last=False, pad_to_batch_size=pad_eval):
            actual_b = int(batch["actual_batch_size"])
            days_list = [int(d) for d in batch["day_idx"].tolist()[:actual_b]]
            val_pos = [i for i, d in enumerate(days_list) if d in val_day_set]
            tr_pos = [i for i, d in enumerate(days_list) if d in train_day_set]

            if not val_pos and not tr_pos:
                pbar.update(1)
                continue

            gb_val = val_preproc.transform(
                batch["dyn_raw"],
                batch["lst_raw"],
                batch["target_raw"] if tr_pos else None,
                use_channels_last=use_channels_last,
            )

            if val_pos:
                with amp_autocast(device, enabled=use_amp):
                    theta_ema = ema_eval_model(gb_val["x"], sm_surface=gb_val["sm_surface"])
                theta_ema_act = theta_ema[:actual_b]
                if len(val_pos) == actual_b:
                    p_val = theta_ema_act
                    s_val = gb_val["sm_surface"][:actual_b]
                else:
                    vp_t = torch.as_tensor(val_pos, dtype=torch.int64, device=device)
                    p_val = theta_ema_act[vp_t]
                    s_val = gb_val["sm_surface"][:actual_b][vp_t]
                acc_9km_all.update(p_val, s_val, assume_finite=True)
                acc_9km_heldout.update(p_val, s_val, assume_finite=True)
                acc_por.update(p_val, assume_finite=True)
                _gather_station_preds(theta_ema_act, days_list, day_map, pred_parts, pos_parts)

            if tr_pos and compute_next_bias:
                assert raw_eval_model is not None and train_preproc is not None
                assert next_sum_err is not None and next_cnt is not None
                with amp_autocast(device, enabled=use_amp):
                    theta_raw = raw_eval_model(gb_val["x"], sm_surface=gb_val["sm_surface"])
                t_raw_gpu = batch["target_raw"].to(device=device, non_blocking=(device.type == "cuda"))[:actual_b]
                st_mask = train_preproc.fold_mask & torch.isfinite(t_raw_gpu)
                y_clean = torch.where(st_mask, t_raw_gpu.float(), zero_f32)
                pred_tr = theta_raw[:actual_b, 0].float()
                y_tr = y_clean[:, 0]
                st_tr = st_mask[:, 0]
                if len(tr_pos) < actual_b:
                    tp_t = torch.as_tensor(tr_pos, dtype=torch.int64, device=device)
                    pred_tr = pred_tr[tp_t]
                    y_tr = y_tr[tp_t]
                    st_tr = st_tr[tp_t]
                err_tr = torch.where(st_tr, pred_tr - y_tr, zero_f32)
                next_sum_err += err_tr.sum(dim=0, dtype=torch.float64)
                next_cnt += st_tr.sum(dim=0, dtype=torch.float64)
            pbar.update(1)

    if val_df.empty:
        core = compute_core_metrics(np.empty(0), np.empty(0))
    else:
        preds_arr = np.full(len(val_df), np.nan, dtype=np.float32)
        if pred_parts:
            all_p = torch.cat(pred_parts, dim=0).cpu().numpy()
            all_pos = np.concatenate(pos_parts, axis=0)
            preds_arr[all_pos] = all_p
        core = compute_core_metrics(preds_arr, val_df["obs"].to_numpy(dtype=np.float64))

    c9_all = acc_9km_all.finalize()
    c9_held = acc_9km_heldout.finalize()
    por = acc_por.finalize()

    metrics_out = {
        **core,
        "r2_9km": float(c9_all["r2_9km"]),
        "rmse_9km": float(c9_all["rmse_9km"]),
        "r2_9km_heldout": float(c9_held["r2_9km"]),
        "porosity_viol": float(por["frac_total_violation"]),
        "consistency_9km": c9_all,
        "consistency_9km_heldout": c9_held,
        "porosity_violations": por,
    }
    next_bias_stats = (
        (next_sum_err.float().cpu(), next_cnt.float().cpu())
        if (compute_next_bias and next_sum_err is not None and next_cnt is not None)
        else None
    )
    return metrics_out, next_bias_stats


def train_stage2_unet_run(
    exp_cfg: ExperimentConfig,
    fold: int,
    mode: str,
    ckpt_dir: Path,
    bundle: Stage2ModelBundle | None = None,
    device: str | torch.device | None = None,
    lambda_mass_override: float | None = None,
    lambda_anom_override: float | None = None,
    epochs_override: int | None = None,
    max_days_override: int | None = None,
    smoke_test: bool = False,
    no_compile: bool = False,
    resume: bool = False,
    overwrite: bool = False,
    enable_mlflow: bool = True,
    show_progress: bool = True,
    mlflow_port: int = 5000,
    run_name_suffix: str = "",
    shared_train_ds: DownscaleDataset | None = None,
    shared_train_preproc: GPUInputPreprocessor | None = None,
    shared_train_streamer: RawBatchStreamer | None = None,
    shared_val_ds: DownscaleDataset | None = None,
    shared_val_preproc: GPUInputPreprocessor | None = None,
    shared_val_streamer: RawBatchStreamer | None = None,
    shared_val_df: pd.DataFrame | None = None,
    initial_epoch0_bias_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    save_final_ema_only: bool | None = None,
) -> dict[str, Any]:
    """Run a single Stage 2 fine-tuning job (`inner_val`, one sweep config, or `refit`)."""
    bootstrap_environment()
    n_folds = int(exp_cfg.data.n_folds)
    s2_cfg = exp_cfg.stage2_unet
    rt_cfg = exp_cfg.runtime
    train_folds, inner_val_fold = resolve_stage2_folds(
        fold=fold,
        mode=mode,
        n_folds=n_folds,
        inner_val_fold=s2_cfg.inner_val_fold if mode != "refit" else None,
    )

    dev = get_device(device)
    fold_seed = int(rt_cfg.seed) + int(fold)
    seed_everything(fold_seed, deterministic=rt_cfg.deterministic)

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = ckpt_dir / "last.pt"
    best_ckpt_path = ckpt_dir / "best.pt"
    final_ema_path = ckpt_dir / "final_ema.pt"
    summary_path = ckpt_dir / "fold_summary.json"
    is_refit = mode == "refit"
    if save_final_ema_only is None:
        save_final_ema_only = is_refit

    primary_ckpt = final_ema_path if is_refit else best_ckpt_path
    if not overwrite and not resume and primary_ckpt.exists() and summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("completed", False):
            print(f"[SKIP] Stage 2 ({mode}) fold {fold} already completed -> {primary_ckpt}", flush=True)
            return existing

    stage1_ckpt_path = _stage1_best_ckpt_path(exp_cfg, fold=fold, smoke_test=smoke_test)
    if not stage1_ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 1 checkpoint for fold {fold}: {stage1_ckpt_path}. "
            "Run `thesis-sm train-stage1-unet` first."
        )

    lambda_mass = float(s2_cfg.lambda_mass if lambda_mass_override is None else lambda_mass_override)
    lambda_anom = float(s2_cfg.lambda_anom if lambda_anom_override is None else lambda_anom_override)
    lambda_bnd = float(s2_cfg.lambda_bnd)
    if epochs_override is not None:
        epochs = int(epochs_override)
    elif smoke_test:
        epochs = min(2, int(s2_cfg.epochs))
    else:
        epochs = int(s2_cfg.epochs)

    if shared_train_ds is not None:
        train_ds = shared_train_ds
        print(
            f"[Fold {fold} | {mode}] Loading Stage 1 checkpoint ({stage1_ckpt_path.name})...",
            flush=True,
        )
    else:
        print(
            f"[Fold {fold} | {mode}] Loading datasets & Stage 1 checkpoint "
            f"(train_folds={list(train_folds)}, inner_val={inner_val_fold}, outer_test={fold})...",
            flush=True,
        )
        train_ds = DownscaleDataset(
            compiled_dir=exp_cfg.data.compiled_dir,
            downscale_dir=exp_cfg.data.downscale_dir,
            val_fold=fold,
            stage="stage2",
            allowed_folds=train_folds,
            smap_dropout_prob=0.0,
            seed=fold_seed,
        )

    all_active_train_days = train_ds.active_station_days()
    train_active_days = _select_active_days(all_active_train_days, max_days_override, smoke_test, smoke_cap=32)

    if len(train_active_days) == 0:
        raise RuntimeError(f"Zero active training station-days found for fold {fold}, train_folds={train_folds}")

    val_ds: DownscaleDataset | None = None
    val_active_days = np.empty(0, dtype=np.int32)
    val_df = pd.DataFrame()
    heldout_block_mask = np.zeros((1, 1), dtype=bool)
    if not is_refit:
        assert inner_val_fold is not None
        val_ds = (
            shared_val_ds
            if shared_val_ds is not None
            else DownscaleDataset(
                compiled_dir=exp_cfg.data.compiled_dir,
                downscale_dir=exp_cfg.data.downscale_dir,
                val_fold=fold,
                stage="stage2",
                allowed_folds=(inner_val_fold,),
                smap_dropout_prob=0.0,
                seed=fold_seed,
            )
        )
        all_val_active = val_ds.active_station_days()
        val_active_days = _select_active_days(all_val_active, max_days_override, smoke_test, smoke_cap=16)

        if shared_val_df is not None:
            val_df = shared_val_df
        else:
            df_obs = load_enriched_ground_obs(exp_cfg.data.compiled_dir, exp_cfg.data.downscale_dir)
            val_df = df_obs[df_obs["fold"] == int(inner_val_fold)].copy()
        val_day_set_filter = {int(d) for d in val_active_days.tolist()}
        val_df = val_df[val_df["time_idx"].isin(val_day_set_filter)].reset_index(drop=True)

        block_folds_2d = block_majority_fold(
            val_ds.spatial_folds,
            val_ds.valid_land_mask,
            block_size=exp_cfg.data.block_size_9km,
            min_valid_frac=exp_cfg.data.min_valid_frac_9km,
            n_folds=n_folds,
        )
        heldout_block_mask = block_folds_2d == int(inner_val_fold)

    active_bundle = (
        bundle
        if bundle is not None
        else Stage2ModelBundle(
            exp_cfg=exp_cfg,
            device=dev,
            compile_enabled=not no_compile,
            smoke_test=smoke_test,
        )
    )
    stage1_ckpt = load_checkpoint(stage1_ckpt_path, map_location="cpu")
    param_groups, trainable_params = active_bundle.load_weights_and_freeze(
        stage1_ckpt["model_state_dict"],
        stage2_cfg=s2_cfg,
    )
    train_model = active_bundle.train_model
    raw_model = active_bundle.raw_train_model
    eval_model = active_bundle.eval_model
    raw_eval_model = active_bundle.get_raw_eval_model() if (not is_refit and lambda_anom > 0.0) else None

    param_count = int(sum(p.numel() for p in raw_model.parameters()))
    trainable_param_count = int(sum(p.numel() for p in trainable_params))

    micro_bs = int(rt_cfg.micro_batch_size)
    grad_accum = int(rt_cfg.grad_accum_steps)
    eval_bs = max(micro_bs, 16) if dev.type == "cuda" else micro_bs
    save_every_steps = 1 if smoke_test else int(s2_cfg.save_every_steps)

    drop_last_train = len(train_active_days) >= micro_bs
    n_micro_batches = max(
        1,
        (len(train_active_days) // micro_bs) if drop_last_train else int(math.ceil(len(train_active_days) / micro_bs)),
    )
    n_epoch_samples = (n_micro_batches * micro_bs) if drop_last_train else len(train_active_days)
    steps_per_epoch = max(1, int(math.ceil(n_micro_batches / grad_accum)))
    total_steps = max(1, epochs * steps_per_epoch)

    print(
        f"[Fold {fold} | {mode}] Data ready: {len(train_active_days):,} active train days "
        f"(train_folds={list(train_folds)}, inner_val={inner_val_fold}, outer_test={fold}) | "
        f"micro_bs={micro_bs} x accum={grad_accum} | {steps_per_epoch} opt steps/ep | {epochs} epochs | "
        f"trainable={trainable_param_count:,}/{param_count:,} params | ckpt_dir={ckpt_dir}",
        flush=True,
    )

    train_preproc = shared_train_preproc if shared_train_preproc is not None else GPUInputPreprocessor(train_ds, device=dev)
    val_preproc = (
        shared_val_preproc
        if shared_val_preproc is not None
        else (GPUInputPreprocessor(val_ds, device=dev) if val_ds is not None else None)
    )
    theta_sat_gpu = torch.from_numpy(train_ds.theta_sat.copy()).view(1, 1, *train_ds.grid_shape).to(device=dev)
    land_mask_gpu = train_preproc.valid_land_mask

    ema = EMA(train_model, decay=s2_cfg.ema_decay)
    optimizer = build_adamw(
        param_groups,
        lr=s2_cfg.decoder_lr,
        weight_decay=s2_cfg.weight_decay,
        device=dev,
    )
    warmup_steps = int(s2_cfg.warmup_epochs) * steps_per_epoch
    lr_scheduler = Stage2LRScheduler(
        mode=s2_cfg.lr_scheduler,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        warmup_epochs=s2_cfg.warmup_epochs,
        encoder_deep_lr=s2_cfg.encoder_deep_lr,
        encoder_deep_min_lr=s2_cfg.encoder_deep_min_lr,
        decoder_lr=s2_cfg.decoder_lr,
        decoder_min_lr=s2_cfg.decoder_min_lr,
        plateau_factor=s2_cfg.plateau_factor,
        plateau_patience=s2_cfg.plateau_patience,
        plateau_min_delta=s2_cfg.plateau_min_delta,
        plateau_cooldown=s2_cfg.plateau_cooldown,
        is_refit=is_refit,
    )
    if is_refit and lr_scheduler.requested_mode == "plateau":
        print(
            f"[Fold {fold} | {mode}] Note: lr_scheduler='plateau' falls back to 'warmup_cosine' in refit mode.",
            flush=True,
        )
    criterion = Stage2CompositeLoss(
        huber_delta=s2_cfg.huber_delta,
        lambda_mass=lambda_mass,
        lambda_anom=lambda_anom,
        lambda_bnd=lambda_bnd,
        block_size=exp_cfg.data.block_size_9km,
        min_valid_frac_9km=exp_cfg.data.min_valid_frac_9km,
        lambda_station=s2_cfg.lambda_station,
        lambda_tv=s2_cfg.lambda_tv,
        lambda_delta=s2_cfg.lambda_delta,
    ).to(device=dev)
    bias_tracker = StationRunningBiasTracker(train_ds.grid_shape, momentum=s2_cfg.bias_ema_momentum).to(device=dev)

    use_amp = bool(rt_cfg.use_amp and dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else torch.amp.GradScaler("cpu", enabled=False)

    start_epoch = 0
    global_step = 0
    best_val_ubrmse = float("inf")
    best_feasible_ubrmse = float("inf")
    best_epoch = -1
    best_feasible_epoch = -1
    best_val_metrics: dict[str, Any] = {}
    best_feasible_metrics: dict[str, Any] = {}
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    resumed_run_id: str | None = None
    accumulated_wall_s = 0.0
    already_completed = False
    resumed_from_ckpt = False
    if resume and last_ckpt_path.exists():
        ckpt = load_checkpoint(last_ckpt_path, map_location="cpu")
        if int(ckpt.get("fold", -1)) != int(fold):
            raise ValueError(f"Checkpoint fold mismatch: expected {fold}, got {ckpt.get('fold')}")
        if str(ckpt.get("mode", "")) != str(mode):
            raise ValueError(f"Checkpoint mode mismatch: expected {mode}, got {ckpt.get('mode')}")

        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        ema.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_amp and "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"]:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if "bias_tracker_state_dict" in ckpt:
            bias_tracker.load_state_dict(ckpt["bias_tracker_state_dict"])
        if "lr_scheduler_state_dict" in ckpt and ckpt["lr_scheduler_state_dict"]:
            lr_scheduler.load_state_dict(ckpt["lr_scheduler_state_dict"])

        global_step = int(ckpt.get("global_step", 0))
        best_val_ubrmse = float(ckpt.get("best_val_ubrmse", float("inf")))
        best_feasible_ubrmse = float(ckpt.get("best_feasible_ubrmse", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", -1))
        best_feasible_epoch = int(ckpt.get("best_feasible_epoch", -1))
        best_val_metrics = dict(ckpt.get("best_val_metrics", {}))
        best_feasible_metrics = dict(ckpt.get("best_feasible_metrics", {}))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        history = list(ckpt.get("history", []))
        resumed_run_id = ckpt.get("mlflow_run_id")
        accumulated_wall_s = float(ckpt.get("accumulated_wall_s", 0.0))

        epoch_done = bool(ckpt.get("epoch_completed", True))
        start_epoch = int(ckpt.get("epoch", 0)) + (1 if epoch_done else 0)
        already_completed = bool(ckpt.get("early_stopped", False)) or (start_epoch >= epochs)
        resumed_from_ckpt = True

    if already_completed and summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        print(f"[RESUME-SKIP] Stage 2 ({mode}) fold {fold} already finished -> {primary_ckpt}", flush=True)
        return existing

    if resumed_from_ckpt:
        print(
            f"[Fold {fold} | {mode}] Resuming from last.pt -> epoch {start_epoch + 1}/{epochs} "
            f"(global_step={global_step})",
            flush=True,
        )

    sampler = (
        YearStratifiedDaySampler(
            dates=train_ds.dates,
            eligible_days=train_active_days,
            samples_per_epoch=len(train_active_days),
            seed=fold_seed,
        )
        if s2_cfg.year_stratified_sampling
        else None
    )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    run_name = f"{exp_cfg.name}_stage2_{mode}_fold{fold}{run_name_suffix}" + ("_smoke" if smoke_test else "")
    current_epoch = start_epoch
    run_start_t = time.monotonic()

    own_tr_streamer = shared_train_streamer is None
    own_eval_streamer = (shared_val_streamer is None) and ((val_ds is not None) or (lambda_anom > 0.0))
    tr_streamer = (
        shared_train_streamer
        if shared_train_streamer is not None
        else RawBatchStreamer(
            train_ds,
            batch_size=micro_bs,
            workers=rt_cfg.loader_threads,
            prefetch=rt_cfg.loader_prefetch,
            pin_memory=(dev.type == "cuda"),
        )
    )
    eval_streamer = (
        shared_val_streamer
        if shared_val_streamer is not None
        else RawBatchStreamer(
            train_ds if val_ds is None else val_ds,
            batch_size=eval_bs,
            workers=rt_cfg.loader_threads,
            prefetch=rt_cfg.loader_prefetch,
            pin_memory=(dev.type == "cuda"),
        )
    )
    if own_tr_streamer:
        tr_streamer.__enter__()
    if own_eval_streamer:
        eval_streamer.__enter__()

    try:
        with MLflowRunLogger(
            tracking_db=exp_cfg.data.mlflow_db,
            experiment_name=rt_cfg.mlflow_experiment,
            run_name=run_name,
            run_id=resumed_run_id,
            enabled=enable_mlflow,
            progress_log_path=rt_cfg.progress_log_path,
            port=mlflow_port,
        ) as mlog:
            if enable_mlflow:
                print(f"[Fold {fold} | {mode}] MLflow Run      : {run_name} (run_id={mlog.run_id})", flush=True)
                print(f"[Fold {fold} | {mode}] MLflow URL      : {mlog.run_url()}", flush=True)
                print(f"[Fold {fold} | {mode}] Start MLflow UI : {mlog.ui_command()}", flush=True)
            if active_bundle.compile_enabled and not active_bundle.smoke_test and not active_bundle.compile_note_shown:
                print(
                    f"[Fold {fold} | {mode}] Note: first batch triggers torch.compile kernel build (may pause ~30-60s)...",
                    flush=True,
                )
                active_bundle.compile_note_shown = True

            if resumed_run_id is None:
                mlog.log_params(
                    {
                        "stage": "stage2_unet",
                        "mode": mode,
                        "fold": int(fold),
                        "inner_val_fold": inner_val_fold if inner_val_fold is not None else -1,
                        "train_folds": list(train_folds),
                        "lambda_mass": lambda_mass,
                        "lambda_anom": lambda_anom,
                        "lambda_bnd": lambda_bnd,
                        "target_epochs": epochs,
                        "seed": fold_seed,
                        "smoke_test": bool(smoke_test),
                        "param_count": param_count,
                        "trainable_param_count": trainable_param_count,
                        "n_active_train_days": len(train_active_days),
                        **exp_cfg.to_dict(),
                    }
                )

            def _save_last(ep_idx: int, epoch_completed: bool, completed: bool, early_stopped: bool = False) -> None:
                elapsed_now = accumulated_wall_s + (time.monotonic() - run_start_t)
                payload = {
                    "stage": "stage2_unet",
                    "mode": mode,
                    "arch": exp_cfg.model.arch,
                    "fold": int(fold),
                    "inner_val_fold": inner_val_fold,
                    "train_folds": list(train_folds),
                    "epoch": int(ep_idx),
                    "epoch_completed": bool(epoch_completed),
                    "completed": bool(completed),
                    "early_stopped": bool(early_stopped),
                    "global_step": int(global_step),
                    "lambda_mass": lambda_mass,
                    "lambda_anom": lambda_anom,
                    "lambda_bnd": lambda_bnd,
                    "best_val_ubrmse": float(best_val_ubrmse),
                    "best_feasible_ubrmse": float(best_feasible_ubrmse),
                    "best_epoch": int(best_epoch),
                    "best_feasible_epoch": int(best_feasible_epoch),
                    "best_val_metrics": best_val_metrics,
                    "best_feasible_metrics": best_feasible_metrics,
                    "epochs_no_improve": int(epochs_no_improve),
                    "history": history,
                    "mlflow_run_id": mlog.run_id,
                    "accumulated_wall_s": float(elapsed_now),
                    "model_state_dict": _cpu_state_dict(raw_model),
                    "ema_state_dict": ema.state_dict(),
                    "bias_tracker_state_dict": bias_tracker.state_dict(),
                    "lr_scheduler_state_dict": lr_scheduler.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if use_amp else {},
                    "config": exp_cfg.to_dict(),
                }
                save_checkpoint_atomic(payload, last_ckpt_path)

            def _handle_interrupt() -> None:
                print(
                    f"\n[Fold {fold} | {mode}] KeyboardInterrupt at epoch {current_epoch + 1}/{epochs}; saving last.pt...",
                    flush=True,
                )
                _save_last(current_epoch, epoch_completed=False, completed=False)

            use_bar = bool(show_progress and sys.stderr.isatty())
            heartbeat_steps: set[int] = (
                {max(1, round(steps_per_epoch * frac)) for frac in (0.25, 0.5, 0.75)}
                if (show_progress and not use_bar and steps_per_epoch >= 8)
                else set()
            )
            progress_log_steps: set[int] = (
                {1} | {max(1, round(steps_per_epoch * k / 10.0)) for k in range(1, 11)}
            )
            use_spatial_xform = bool(
                s2_cfg.patch_size is not None
                or s2_cfg.spatial_augment
                or float(s2_cfg.station_dropout_prob) > 0.0
            )
            keep_bias_fixed_in_epoch = bool(s2_cfg.patch_size is not None or s2_cfg.spatial_augment)
            next_bias_stats: tuple[torch.Tensor, torch.Tensor] | None = (
                initial_epoch0_bias_stats if (not resumed_from_ckpt and start_epoch == 0 and initial_epoch0_bias_stats is not None) else None
            )

            with save_on_interrupt(_handle_interrupt):
                for epoch in range(start_epoch, epochs):
                    current_epoch = epoch
                    ep_t0 = time.monotonic()

                    # Exact epoch-start running bias initialization for ubRMSE anomaly loss
                    if lambda_anom > 0.0:
                        if next_bias_stats is not None:
                            sum_e, cnt_e = next_bias_stats
                            bias_tracker.set_epoch_biases(sum_e, cnt_e)
                            next_bias_stats = None
                        else:
                            mlog.log_progress_line(
                                f"[Fold {fold} | {mode}] Ep {epoch + 1:02d}/{epochs:02d} [bias] computing exact running bias..."
                            )
                            sum_e, cnt_e = compute_exact_running_bias(
                                eval_model=eval_model,
                                source_weights=raw_model.state_dict(),
                                train_ds=train_ds,
                                active_days=train_active_days,
                                preproc=train_preproc,
                                streamer=eval_streamer,
                                device=dev,
                                use_amp=use_amp,
                                use_channels_last=rt_cfg.use_channels_last,
                                show_progress=show_progress,
                                progress_desc=f"Fold {fold} Ep {epoch + 1:02d}/{epochs:02d} [bias] ",
                            )
                            bias_tracker.set_epoch_biases(sum_e, cnt_e)

                    if sampler is not None:
                        epoch_days = sampler.sample_epoch(epoch)
                    else:
                        ep_rng = np.random.default_rng(fold_seed + 1009 * epoch)
                        epoch_days = ep_rng.permutation(train_active_days).astype(np.int32)
                    xform_gen = torch.Generator(device=dev)
                    xform_gen.manual_seed(fold_seed + 20011 * epoch + 7)

                    train_model.train()
                    optimizer.zero_grad(set_to_none=True)
                    lr_scheduler.apply_step(optimizer, global_step)

                    tr_total_t = torch.zeros((), dtype=torch.float64, device=dev)
                    tr_st_t = torch.zeros((), dtype=torch.float64, device=dev)
                    tr_mass_t = torch.zeros((), dtype=torch.float64, device=dev)
                    tr_anom_t = torch.zeros((), dtype=torch.float64, device=dev)
                    tr_bnd_t = torch.zeros((), dtype=torch.float64, device=dev)
                    tr_tv_t = torch.zeros((), dtype=torch.float64, device=dev)
                    tr_delta_t = torch.zeros((), dtype=torch.float64, device=dev)
                    gn_sum_t = torch.zeros((), dtype=torch.float64, device=dev)
                    nonfinite_t = torch.zeros((), dtype=torch.bool, device=dev)
                    zero_f64 = torch.zeros((), dtype=torch.float64, device=dev)
                    mb_count = 0
                    gn_cnt = 0
                    group_len = grad_accum
                    opt_step_in_epoch = 0

                    with tqdm(
                        total=n_micro_batches,
                        desc=f"Fold {fold} Ep {epoch + 1:02d}/{epochs:02d} [{mode}]",
                        file=sys.stderr,
                        leave=False,
                        dynamic_ncols=True,
                        disable=not use_bar,
                    ) as pbar:
                        for mb_idx, batch in enumerate(
                            tr_streamer.iter_batches(epoch_days, drop_last=drop_last_train, pad_to_batch_size=False)
                        ):
                            in_group_idx = mb_idx % grad_accum
                            if in_group_idx == 0:
                                group_len = min(grad_accum, n_micro_batches - mb_idx)

                            gb = train_preproc.transform(
                                batch["dyn_raw"],
                                batch["lst_raw"],
                                batch["target_raw"],
                                use_channels_last=rt_cfg.use_channels_last,
                            )
                            x_in = gb["x"]
                            sm_in = gb["sm_surface"]
                            y_in = gb["y_ground"]
                            st_in = gb["station_mask"]
                            sat_in: torch.Tensor = theta_sat_gpu
                            land_in: torch.Tensor = land_mask_gpu
                            rb_in: torch.Tensor | None = bias_tracker.get_bias_map(dev) if lambda_anom > 0.0 else None

                            if use_spatial_xform:
                                x_in, sm_in, y_in, st_in, sat_in, land_in, rb_in = apply_stage2_spatial_batch_transform(
                                    x=x_in,
                                    sm_surface=sm_in,
                                    y_ground=y_in,
                                    station_mask=st_in,
                                    theta_sat=sat_in,
                                    land_mask=land_in,
                                    running_bias=rb_in,
                                    patch_size=s2_cfg.patch_size,
                                    spatial_augment=s2_cfg.spatial_augment,
                                    station_dropout_prob=s2_cfg.station_dropout_prob,
                                    generator=xform_gen,
                                    use_channels_last=rt_cfg.use_channels_last,
                                )

                            with amp_autocast(dev, enabled=use_amp):
                                theta_hat = train_model(x_in, sm_surface=sm_in)
                                loss, parts = criterion(
                                    theta_hat,
                                    y_in,
                                    st_in,
                                    sm_in,
                                    sat_in,
                                    land_in,
                                    running_bias=rb_in,
                                )

                            nonfinite_t = nonfinite_t | (~torch.isfinite(loss))
                            scaler.scale(loss / float(max(1, group_len))).backward()
                            if not keep_bias_fixed_in_epoch:
                                bias_tracker.update_batch(theta_hat, y_in, st_in)

                            tr_total_t += parts["loss_total"].to(torch.float64)
                            tr_st_t += parts["loss_station"].to(torch.float64)
                            tr_mass_t += parts["loss_mass"].to(torch.float64)
                            tr_anom_t += parts["loss_anom"].to(torch.float64)
                            tr_bnd_t += parts["loss_bnd"].to(torch.float64)
                            tr_tv_t += parts["loss_tv"].to(torch.float64)
                            tr_delta_t += parts["loss_delta"].to(torch.float64)
                            mb_count += 1
                            pbar.update(1)

                            if in_group_idx + 1 == group_len:
                                scaler.unscale_(optimizer)
                                gn_t = torch.nn.utils.clip_grad_norm_(trainable_params, s2_cfg.grad_clip)
                                gn_sum_t += torch.where(torch.isfinite(gn_t), gn_t.to(torch.float64), zero_f64)
                                gn_cnt += 1

                                prev_scale = float(scaler.get_scale()) if use_amp else 1.0
                                scaler.step(optimizer)
                                scaler.update()
                                optimizer.zero_grad(set_to_none=True)

                                new_scale = float(scaler.get_scale()) if use_amp else 1.0
                                if (not use_amp) or (new_scale >= prev_scale):
                                    ema.update(train_model)

                                global_step += 1
                                opt_step_in_epoch += 1
                                deep_lr_now, dec_lr_now = lr_scheduler.apply_step(optimizer, global_step)

                                is_mlflow_step = (global_step == 1) or (global_step % 25 == 0)
                                is_hb_step = opt_step_in_epoch in heartbeat_steps
                                is_prog_step = opt_step_in_epoch in progress_log_steps
                                if is_mlflow_step or is_hb_step or is_prog_step or (use_bar and (opt_step_in_epoch % 5 == 0 or opt_step_in_epoch == steps_per_epoch)):
                                    if bool(nonfinite_t.item()):
                                        raise RuntimeError(
                                            f"Non-finite Stage 2 loss at fold={fold}, epoch={epoch}, step={global_step}"
                                        )
                                    step_loss = float(parts["loss_total"].item())
                                    step_st = float(parts["loss_station"].item())
                                    step_mass = float(parts["loss_mass"].item())
                                    step_anom = float(parts["loss_anom"].item())
                                    step_tv = float(parts["loss_tv"].item())
                                    vram_now = peak_vram_gb(dev)
                                    gn_val = float(gn_t.item()) if bool(torch.isfinite(gn_t).item()) else 0.0
                                    if use_bar:
                                        pbar.set_postfix(
                                            loss=f"{step_loss:.5f}",
                                            st=f"{step_st:.5f}",
                                            lr=f"{dec_lr_now:.1e}",
                                            vram=f"{vram_now:.2f}G",
                                            refresh=False,
                                        )
                                    if is_mlflow_step:
                                        mlog.log_metrics(
                                            {
                                                "step/train_loss": step_loss,
                                                "step/loss_station": step_st,
                                                "step/loss_mass": step_mass,
                                                "step/loss_anom": step_anom,
                                                "step/loss_bnd": float(parts["loss_bnd"].item()),
                                                "step/loss_tv": step_tv,
                                                "step/loss_delta": float(parts["loss_delta"].item()),
                                                "step/decoder_lr": dec_lr_now,
                                                "step/deep_lr": deep_lr_now,
                                                "step/grad_norm": gn_val,
                                                "step/vram_gb": vram_now,
                                            },
                                            step=global_step,
                                        )
                                    if is_prog_step:
                                        elapsed_ep = max(1e-6, time.monotonic() - ep_t0)
                                        done_samples = min(n_epoch_samples, mb_count * micro_bs)
                                        rate_ds = float(done_samples) / elapsed_ep
                                        rem_steps = max(0, steps_per_epoch - opt_step_in_epoch)
                                        ep_eta = _format_duration(rem_steps * (elapsed_ep / max(1, opt_step_in_epoch)))
                                        pct_ep = min(100.0, 100.0 * opt_step_in_epoch / max(1, steps_per_epoch))
                                        mlog.log_progress_line(
                                            f"[Fold {fold} | {mode}] Ep {epoch + 1:02d}/{epochs:02d} "
                                            f"[{opt_step_in_epoch}/{steps_per_epoch} | {pct_ep:5.1f}%] "
                                            f"loss={step_loss:.5f} (st={step_st:.5f} a={step_anom:.5f} m={step_mass:.5f} tv={step_tv:.5f}) | "
                                            f"{rate_ds:.1f} d/s | ep_ETA {ep_eta} | vram={vram_now:.2f}G"
                                        )
                                    if is_hb_step:
                                        print(
                                            f"[Fold {fold} | {mode}] Ep {epoch + 1:02d}/{epochs:02d} "
                                            f"step {opt_step_in_epoch}/{steps_per_epoch} | "
                                            f"loss={step_loss:.5f} (st={step_st:.5f} m={step_mass:.5f} a={step_anom:.5f} tv={step_tv:.5f}) | "
                                            f"lr={dec_lr_now:.2e} | vram={vram_now:.2f}G",
                                            flush=True,
                                        )

                                if save_every_steps > 0 and (global_step % save_every_steps == 0):
                                    _save_last(epoch, epoch_completed=False, completed=False)

                    if bool(nonfinite_t.item()):
                        raise RuntimeError(f"Non-finite Stage 2 loss at fold={fold}, epoch={epoch}")

                    denom_mb = max(1, mb_count)
                    train_loss = float(tr_total_t.item()) / denom_mb
                    train_st = float(tr_st_t.item()) / denom_mb
                    train_mass = float(tr_mass_t.item()) / denom_mb
                    train_anom = float(tr_anom_t.item()) / denom_mb
                    train_bnd = float(tr_bnd_t.item()) / denom_mb
                    train_tv = float(tr_tv_t.item()) / denom_mb
                    train_delta = float(tr_delta_t.item()) / denom_mb
                    mean_gn = float(gn_sum_t.item()) / max(1, gn_cnt)

                    val_metrics: dict[str, Any] = {}
                    improved = False
                    feasible = True
                    early_stop = False
                    lr_reduced = False

                    if not is_refit:
                        assert val_ds is not None and val_preproc is not None
                        want_next_bias = (lambda_anom > 0.0) and (epoch < epochs - 1)
                        mlog.log_progress_line(
                            f"[Fold {fold} | {mode}] Ep {epoch + 1:02d}/{epochs:02d} [val] scoring inner validation..."
                        )
                        val_metrics, next_bias_stats = evaluate_stage2_validation(
                            ema_eval_model=eval_model,
                            ema_state=ema.shadow,
                            val_ds=val_ds,
                            val_df=val_df,
                            val_active_days=val_active_days,
                            val_preproc=val_preproc,
                            streamer=eval_streamer,
                            heldout_block_mask=heldout_block_mask,
                            device=dev,
                            block_size=exp_cfg.data.block_size_9km,
                            min_valid_frac=exp_cfg.data.min_valid_frac_9km,
                            use_amp=use_amp,
                            use_channels_last=rt_cfg.use_channels_last,
                            raw_eval_model=raw_eval_model if want_next_bias else None,
                            raw_state=raw_model.state_dict() if want_next_bias else None,
                            train_preproc=train_preproc if want_next_bias else None,
                            train_active_days=train_active_days if want_next_bias else None,
                            show_progress=show_progress,
                            progress_desc=f"Fold {fold} Ep {epoch + 1:02d}/{epochs:02d} [val]  ",
                        )
                        val_ub = float(val_metrics["ubrmse"])
                        val_r2_9 = float(val_metrics["r2_9km"])
                        val_por = float(val_metrics["porosity_viol"])
                        feasible = (
                            np.isfinite(val_ub)
                            and np.isfinite(val_r2_9)
                            and val_r2_9 >= float(s2_cfg.inner_r2_9km_min)
                            and np.isfinite(val_por)
                            and val_por <= float(s2_cfg.inner_max_porosity_viol)
                        )
                        if np.isfinite(val_ub) and (val_ub < best_val_ubrmse - 1e-7):
                            best_val_ubrmse = val_ub
                            best_epoch = int(epoch)
                            best_val_metrics = {
                                k: v
                                for k, v in val_metrics.items()
                                if k not in ("consistency_9km", "consistency_9km_heldout", "porosity_violations")
                            }

                        if feasible and (val_ub < best_feasible_ubrmse - 1e-7):
                            best_feasible_ubrmse = val_ub
                            best_feasible_epoch = int(epoch)
                            best_feasible_metrics = dict(val_metrics)
                            improved = True
                            epochs_no_improve = 0
                        elif (not feasible) and (best_feasible_epoch < 0) and (best_epoch == int(epoch)):
                            improved = True
                            epochs_no_improve = 0
                        else:
                            epochs_no_improve += 1

                        if improved and not save_final_ema_only:
                            save_checkpoint_atomic(
                                {
                                    "stage": "stage2_unet",
                                    "mode": mode,
                                    "arch": exp_cfg.model.arch,
                                    "fold": int(fold),
                                    "inner_val_fold": inner_val_fold,
                                    "train_folds": list(train_folds),
                                    "epoch": int(epoch),
                                    "global_step": int(global_step),
                                    "lambda_mass": lambda_mass,
                                    "lambda_anom": lambda_anom,
                                    "lambda_bnd": lambda_bnd,
                                    "feasible": bool(feasible),
                                    "val_metrics": val_metrics,
                                    "model_state_dict": {k: v.cpu().clone() for k, v in ema.shadow.items()},
                                    "raw_model_state_dict": _cpu_state_dict(raw_model),
                                    "ema_state_dict": ema.state_dict(),
                                    "bias_tracker_state_dict": bias_tracker.state_dict(),
                                    "config": exp_cfg.to_dict(),
                                },
                                best_ckpt_path,
                            )

                        early_stop = (
                            int(s2_cfg.early_stop_patience) > 0
                            and epochs_no_improve >= int(s2_cfg.early_stop_patience)
                        )
                        lr_reduced = lr_scheduler.step_epoch(
                            optimizer,
                            val_ub,
                            epoch=epoch,
                            feasible=feasible,
                        )
                    else:
                        improved = epoch == epochs - 1

                    ep_time = max(1e-6, time.monotonic() - ep_t0)
                    throughput = float(n_epoch_samples) / ep_time
                    vram_gb = peak_vram_gb(dev)
                    deep_lr_cur = (
                        float(optimizer.param_groups[0]["lr"])
                        if len(optimizer.param_groups) >= 2
                        else 0.0
                    )
                    dec_lr_cur = float(optimizer.param_groups[-1]["lr"])

                    ep_record: dict[str, Any] = {
                        "epoch": int(epoch),
                        "global_step": int(global_step),
                        "train_loss_total": float(train_loss),
                        "train_loss_station": float(train_st),
                        "train_loss_mass": float(train_mass),
                        "train_loss_anom": float(train_anom),
                        "train_loss_bnd": float(train_bnd),
                        "train_loss_tv": float(train_tv),
                        "train_loss_delta": float(train_delta),
                        "decoder_lr": dec_lr_cur,
                        "deep_lr": deep_lr_cur,
                        "lr_reduced": bool(lr_reduced),
                        "lr_reductions": int(lr_scheduler.num_reductions),
                        "grad_norm": mean_gn,
                        "throughput_samples_s": throughput,
                        "peak_vram_gb": vram_gb,
                        "epoch_time_s": ep_time,
                    }
                    if not is_refit:
                        ep_record.update(
                            {
                                "val_ubrmse": float(val_metrics["ubrmse"]),
                                "val_rmse": float(val_metrics["rmse"]),
                                "val_bias": float(val_metrics["bias"]),
                                "val_r": float(val_metrics["r"]),
                                "val_r2_9km": float(val_metrics["r2_9km"]),
                                "val_porosity_viol": float(val_metrics["porosity_viol"]),
                                "feasible": bool(feasible),
                                "improved": bool(improved),
                            }
                        )
                    history.append(ep_record)

                    log_payload = {
                        "train/loss_total": train_loss,
                        "train/loss_station": train_st,
                        "train/loss_mass": train_mass,
                        "train/loss_anom": train_anom,
                        "train/loss_bnd": train_bnd,
                        "train/loss_tv": train_tv,
                        "train/loss_delta": train_delta,
                        "lr/decoder": dec_lr_cur,
                        "lr/deep": deep_lr_cur,
                        "grad_norm": mean_gn,
                        "throughput_samples_s": throughput,
                        "peak_vram_gb": vram_gb,
                        "epoch_time_s": ep_time,
                    }
                    if not is_refit:
                        log_payload.update(
                            {
                                "val/ubrmse": float(val_metrics["ubrmse"]),
                                "val/rmse": float(val_metrics["rmse"]),
                                "val/bias": float(val_metrics["bias"]),
                                "val/r": float(val_metrics["r"]),
                                "val/r2_9km": float(val_metrics["r2_9km"]),
                                "val/porosity_viol": float(val_metrics["porosity_viol"]),
                            }
                        )
                    mlog.log_metrics(log_payload, step=epoch)

                    is_done = (epoch == epochs - 1) or early_stop
                    rem_ep = max(0, epochs - (epoch + 1))
                    avg_ep = (time.monotonic() - run_start_t) / max(1, epoch - start_epoch + 1)
                    eta_str = _format_duration(rem_ep * avg_ep)

                    if is_refit:
                        ep_line = (
                            f"[Fold {fold} | refit] Ep {epoch + 1:02d}/{epochs:02d} | "
                            f"train={train_loss:.5f} (st={train_st:.5f} m={train_mass:.5f} a={train_anom:.5f}) | "
                            f"lr={dec_lr_cur:.2e} | {throughput:.1f} d/s | vram={vram_gb:.2f}G | "
                            f"{ep_time:.1f}s | ETA {eta_str}"
                        )
                    else:
                        tag = "*BEST*" if improved else f"(pat {epochs_no_improve}/{int(s2_cfg.early_stop_patience)})"
                        feas_tag = "" if feasible else " [INFEAS]"
                        lr_tag = " [LR-DECAY]" if lr_reduced else ""
                        ep_line = (
                            f"[Fold {fold} | {mode}] Ep {epoch + 1:02d}/{epochs:02d} | "
                            f"train={train_loss:.5f} | val_ub={val_metrics['ubrmse']:.4f} R={val_metrics['r']:.4f} "
                            f"9kmR2={val_metrics['r2_9km']:.4f} | lr={dec_lr_cur:.1e} gnorm={mean_gn:.2f} | {throughput:.1f} d/s | "
                            f"vram={vram_gb:.2f}G | {ep_time:.1f}s | ETA {eta_str} {tag}{feas_tag}{lr_tag}"
                        )
                    print(ep_line, flush=True)
                    mlog.log_progress_line(ep_line)

                    _save_last(epoch, epoch_completed=True, completed=is_done, early_stopped=early_stop)
                    if early_stop:
                        print(
                            f"[Fold {fold} | {mode}] Early stopping triggered at epoch {epoch + 1}/{epochs}.",
                            flush=True,
                        )
                        break

            total_wall_s = accumulated_wall_s + (time.monotonic() - run_start_t)
            vram_final = peak_vram_gb(dev)

            if is_refit:
                save_checkpoint_atomic(
                    {
                        "stage": "stage2_unet",
                        "mode": mode,
                        "arch": exp_cfg.model.arch,
                        "fold": int(fold),
                        "train_folds": list(train_folds),
                        "epochs_run": len(history),
                        "target_epochs": int(epochs),
                        "global_step": int(global_step),
                        "lambda_mass": lambda_mass,
                        "lambda_anom": lambda_anom,
                        "lambda_bnd": lambda_bnd,
                        "model_state_dict": {k: v.cpu().clone() for k, v in ema.shadow.items()},
                        "raw_model_state_dict": _cpu_state_dict(raw_model),
                        "ema_state_dict": ema.state_dict(),
                        "bias_tracker_state_dict": bias_tracker.state_dict(),
                        "config": exp_cfg.to_dict(),
                        "history": history,
                    },
                    final_ema_path,
                )

            selected_epoch = best_feasible_epoch if best_feasible_epoch >= 0 else best_epoch
            selected_ubrmse = best_feasible_ubrmse if best_feasible_epoch >= 0 else best_val_ubrmse
            selected_metrics = best_feasible_metrics if best_feasible_epoch >= 0 else best_val_metrics
            mlog.log_metrics(
                {
                    "summary/peak_vram_gb": vram_final,
                    "summary/wall_time_s": total_wall_s,
                    **({"summary/best_val_ubrmse": selected_ubrmse} if not is_refit and np.isfinite(selected_ubrmse) else {}),
                }
            )
    finally:
        if own_tr_streamer:
            tr_streamer.__exit__(None, None, None)
        if own_eval_streamer:
            eval_streamer.__exit__(None, None, None)

    mean_tp = float(np.mean([h["throughput_samples_s"] for h in history])) if history else 0.0
    summary: dict[str, Any] = {
        "stage": "stage2_unet",
        "mode": mode,
        "arch": exp_cfg.model.arch,
        "fold": int(fold),
        "inner_val_fold": inner_val_fold,
        "train_folds": list(train_folds),
        "seed": fold_seed,
        "smoke_test": bool(smoke_test),
        "completed": True,
        "epochs_run": len(history),
        "target_epochs": int(epochs),
        "global_step": int(global_step),
        "lr_scheduler_effective": lr_scheduler.effective_mode,
        "lr_reductions": int(lr_scheduler.num_reductions),
        "lambda_mass": lambda_mass,
        "lambda_anom": lambda_anom,
        "lambda_bnd": lambda_bnd,
        "param_count": param_count,
        "trainable_param_count": trainable_param_count,
        "peak_vram_gb": float(vram_final),
        "wall_time_s": float(total_wall_s),
        "mean_throughput_samples_s": mean_tp,
        "checkpoint": str(final_ema_path if is_refit else best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "feature_names": list(train_ds.channel_names),
        "history": history,
    }
    if not is_refit:
        selected_ep = best_feasible_epoch if best_feasible_epoch >= 0 else best_epoch
        selected_m = best_feasible_metrics if best_feasible_epoch >= 0 else best_val_metrics
        summary.update(
            {
                "feasible": bool(best_feasible_epoch >= 0),
                "best_epoch": int(selected_ep),
                "best_epoch_budget": int(selected_ep + 1) if selected_ep >= 0 else int(len(history)),
                "best_val_ubrmse": float(best_feasible_ubrmse if best_feasible_epoch >= 0 else best_val_ubrmse),
                "best_val_metrics": selected_m,
            }
        )
    _atomic_write_json(summary_path, summary)
    if is_refit:
        print(
            f"Stage 2 U-Net fold {fold} ({mode}{', smoke' if smoke_test else ''}) | "
            f"epochs={len(history)}/{epochs} | tp={mean_tp:.1f} d/s | "
            f"peak_vram={vram_final:.2f} GB | wall={_format_duration(total_wall_s)}",
            flush=True,
        )
    else:
        print(
            f"Stage 2 U-Net fold {fold} ({mode}{', smoke' if smoke_test else ''}) | "
            f"epochs={len(history)}/{epochs} | best_ub={summary['best_val_ubrmse']:.4f} @ ep {summary['best_epoch'] + 1} "
            f"(feasible={summary['feasible']}) | tp={mean_tp:.1f} d/s | "
            f"peak_vram={vram_final:.2f} GB | wall={_format_duration(total_wall_s)}",
            flush=True,
        )
    return summary


def select_best_inner_sweep_config(
    results: Sequence[dict[str, Any]],
    r2_9km_min: float = 0.95,
    max_porosity_viol: float = 0.01,
) -> dict[str, Any]:
    """Select optimal `(lambda_mass*, lambda_anom*, best_epoch_budget)` from inner sweep results."""
    if not results:
        raise ValueError("Cannot select best inner sweep config from an empty results list.")

    feasible_rows: list[dict[str, Any]] = []
    for row in results:
        ub = float(row.get("best_val_ubrmse", float("nan")))
        bm = row.get("best_val_metrics", {})
        r2_9 = float(bm.get("r2_9km", float("nan")))
        por = float(bm.get("porosity_viol", float("nan")))
        is_ok = (
            np.isfinite(ub)
            and np.isfinite(r2_9)
            and r2_9 >= float(r2_9km_min)
            and np.isfinite(por)
            and por <= float(max_porosity_viol)
        )
        if is_ok:
            feasible_rows.append(row)

    if feasible_rows:
        winner = min(feasible_rows, key=lambda r: (float(r["best_val_ubrmse"]), -float(r["best_val_metrics"]["r2_9km"])))
        feasible = True
    else:
        finite_rows = [r for r in results if np.isfinite(float(r.get("best_val_ubrmse", float("nan"))))]
        pool = finite_rows if finite_rows else list(results)
        winner = min(pool, key=lambda r: float(r.get("best_val_ubrmse", float("inf"))))
        feasible = False

    return {
        "feasible": feasible,
        "lambda_mass": float(winner["lambda_mass"]),
        "lambda_anom": float(winner["lambda_anom"]),
        "lambda_bnd": float(winner["lambda_bnd"]),
        "best_epoch": int(winner["best_epoch"]),
        "best_epoch_budget": int(winner["best_epoch_budget"]),
        "best_val_ubrmse": float(winner["best_val_ubrmse"]),
        "best_val_metrics": winner.get("best_val_metrics", {}),
        "checkpoint": winner.get("checkpoint"),
    }


def _sweep_tag(lambda_mass: float, lambda_anom: float) -> str:
    return f"lm{lambda_mass:g}_la{lambda_anom:g}".replace(".", "p")


def run_stage2_inner_sweep(
    exp_cfg: ExperimentConfig,
    fold: int = 0,
    bundle: Stage2ModelBundle | None = None,
    device: str | torch.device | None = None,
    smoke_test: bool = False,
    no_compile: bool = False,
    resume: bool = False,
    overwrite: bool = False,
    enable_mlflow: bool = True,
    show_progress: bool = True,
    mlflow_port: int = 5000,
    max_days_override: int | None = None,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Phase 4A: 9-config `(lambda_mass x lambda_anom)` inner spatial sweep sharing compiled models & epoch-0 bias."""
    bootstrap_environment()
    dev = get_device(device)
    s2_cfg = exp_cfg.stage2_unet
    rt_cfg = exp_cfg.runtime
    train_folds, inner_val_fold = resolve_stage2_folds(
        fold=fold,
        mode="inner_sweep",
        n_folds=exp_cfg.data.n_folds,
        inner_val_fold=s2_cfg.inner_val_fold,
    )
    assert inner_val_fold is not None

    out_base = _stage2_out_base(exp_cfg, smoke_test=smoke_test)
    sweep_json_name = "stage2_inner_sweep.json" if int(fold) == 0 else f"stage2_inner_sweep_fold_{int(fold)}.json"
    sweep_json_path = out_base / sweep_json_name
    sweep_ckpt_root = _stage2_ckpt_base(exp_cfg, smoke_test=smoke_test) / f"inner_sweep_fold_{int(fold)}"
    sweep_ckpt_root.mkdir(parents=True, exist_ok=True)

    grid_pairs = [
        (float(lm), float(la))
        for lm in s2_cfg.lambda_mass_grid
        for la in s2_cfg.lambda_anom_grid
    ]
    if smoke_test and len(grid_pairs) > 2:
        grid_pairs = grid_pairs[:2]

    fold_seed = int(rt_cfg.seed) + int(fold)
    train_ds = DownscaleDataset(
        compiled_dir=exp_cfg.data.compiled_dir,
        downscale_dir=exp_cfg.data.downscale_dir,
        val_fold=fold,
        stage="stage2",
        allowed_folds=train_folds,
        smap_dropout_prob=0.0,
        seed=fold_seed,
    )
    val_ds = DownscaleDataset(
        compiled_dir=exp_cfg.data.compiled_dir,
        downscale_dir=exp_cfg.data.downscale_dir,
        val_fold=fold,
        stage="stage2",
        allowed_folds=(inner_val_fold,),
        smap_dropout_prob=0.0,
        seed=fold_seed,
    )
    df_obs = load_enriched_ground_obs(exp_cfg.data.compiled_dir, exp_cfg.data.downscale_dir)
    val_df = df_obs[df_obs["fold"] == int(inner_val_fold)].copy().reset_index(drop=True)

    train_preproc = GPUInputPreprocessor(train_ds, device=dev)
    val_preproc = GPUInputPreprocessor(val_ds, device=dev)

    micro_bs = int(rt_cfg.micro_batch_size)
    eval_bs = max(micro_bs, 16) if dev.type == "cuda" else micro_bs
    active_bundle = (
        bundle
        if bundle is not None
        else Stage2ModelBundle(
            exp_cfg=exp_cfg,
            device=dev,
            compile_enabled=not no_compile,
            smoke_test=smoke_test,
        )
    )

    stage1_ckpt_path = _stage1_best_ckpt_path(exp_cfg, fold=fold, smoke_test=smoke_test)
    if not stage1_ckpt_path.exists():
        raise FileNotFoundError(f"Missing Stage 1 checkpoint for fold {fold}: {stage1_ckpt_path}")
    stage1_sd = load_checkpoint(stage1_ckpt_path, map_location="cpu")["model_state_dict"]

    all_active_train_days = train_ds.active_station_days()
    epoch0_days = _select_active_days(all_active_train_days, max_days_override, smoke_test, smoke_cap=32)

    existing_by_tag: dict[str, dict[str, Any]] = {}
    if resume and not overwrite and sweep_json_path.exists():
        with sweep_json_path.open("r", encoding="utf-8") as f:
            prev = json.load(f)
        for item in prev.get("configs", []):
            existing_by_tag[_sweep_tag(float(item["lambda_mass"]), float(item["lambda_anom"]))] = item

    results: list[dict[str, Any]] = []
    with (
        RawBatchStreamer(
            train_ds,
            batch_size=micro_bs,
            workers=rt_cfg.loader_threads,
            prefetch=rt_cfg.loader_prefetch,
            pin_memory=(dev.type == "cuda"),
        ) as tr_streamer,
        RawBatchStreamer(
            val_ds,
            batch_size=eval_bs,
            workers=rt_cfg.loader_threads,
            prefetch=rt_cfg.loader_prefetch,
            pin_memory=(dev.type == "cuda"),
        ) as val_streamer,
    ):
        shared_ep0_bias: tuple[torch.Tensor, torch.Tensor] | None = None
        if any(la > 0.0 for _, la in grid_pairs):
            ep0_t0 = time.monotonic()
            print(
                f"[Sweep] Computing shared epoch-0 exact running bias across {len(epoch0_days):,} active days...",
                flush=True,
            )
            active_bundle.load_weights_and_freeze(stage1_sd, stage2_cfg=s2_cfg)
            shared_ep0_bias = compute_exact_running_bias(
                eval_model=active_bundle.eval_model,
                source_weights=active_bundle.raw_train_model.state_dict(),
                train_ds=train_ds,
                active_days=epoch0_days,
                preproc=train_preproc,
                streamer=val_streamer,
                device=dev,
                use_amp=bool(rt_cfg.use_amp and dev.type == "cuda"),
                use_channels_last=rt_cfg.use_channels_last,
                show_progress=show_progress,
                progress_desc="Sweep [ep0-bias]",
            )
            print(f"[Sweep] Shared epoch-0 bias ready in {_format_duration(time.monotonic() - ep0_t0)}.", flush=True)

        sweep_t0 = time.monotonic()
        n_ran_now = 0
        for idx, (lm, la) in enumerate(grid_pairs, start=1):
            tag = _sweep_tag(lm, la)
            cfg_ckpt_dir = sweep_ckpt_root / tag
            if resume and not overwrite and tag in existing_by_tag and (cfg_ckpt_dir / "fold_summary.json").exists():
                print(f"[SWEEP {idx}/{len(grid_pairs)}] [SKIP] {tag} already recorded.", flush=True)
                results.append(existing_by_tag[tag])
                continue

            print(
                f"\n=== [SWEEP {idx}/{len(grid_pairs)}] fold={fold} (train={list(train_folds)}, val={inner_val_fold}) "
                f"lambda_mass={lm:g}, lambda_anom={la:g}, lambda_bnd={s2_cfg.lambda_bnd:g} ===",
                flush=True,
            )
            summary = train_stage2_unet_run(
                exp_cfg=exp_cfg,
                fold=fold,
                mode="inner_sweep",
                ckpt_dir=cfg_ckpt_dir,
                bundle=active_bundle,
                device=dev,
                lambda_mass_override=lm,
                lambda_anom_override=la,
                epochs_override=epochs_override,
                max_days_override=max_days_override,
                smoke_test=smoke_test,
                no_compile=no_compile,
                resume=resume,
                overwrite=overwrite,
                enable_mlflow=enable_mlflow,
                show_progress=show_progress,
                mlflow_port=mlflow_port,
                run_name_suffix=f"_{tag}",
                shared_train_ds=train_ds,
                shared_train_preproc=train_preproc,
                shared_train_streamer=tr_streamer,
                shared_val_ds=val_ds,
                shared_val_preproc=val_preproc,
                shared_val_streamer=val_streamer,
                shared_val_df=val_df,
                initial_epoch0_bias_stats=shared_ep0_bias if la > 0.0 else None,
                save_final_ema_only=False,
            )
            compact_row = {
                "tag": tag,
                "lambda_mass": lm,
                "lambda_anom": la,
                "lambda_bnd": float(s2_cfg.lambda_bnd),
                "feasible": bool(summary["feasible"]),
                "best_epoch": int(summary["best_epoch"]),
                "best_epoch_budget": int(summary["best_epoch_budget"]),
                "best_val_ubrmse": float(summary["best_val_ubrmse"]),
                "best_val_metrics": {
                    k: v
                    for k, v in summary.get("best_val_metrics", {}).items()
                    if k not in ("consistency_9km", "consistency_9km_heldout", "porosity_violations")
                },
                "epochs_run": int(summary["epochs_run"]),
                "wall_time_s": float(summary["wall_time_s"]),
                "peak_vram_gb": float(summary["peak_vram_gb"]),
                "checkpoint": summary["checkpoint"],
            }
            results.append(compact_row)
            winner_so_far = select_best_inner_sweep_config(
                results,
                r2_9km_min=s2_cfg.inner_r2_9km_min,
                max_porosity_viol=s2_cfg.inner_max_porosity_viol,
            )
            _atomic_write_json(
                sweep_json_path,
                {
                    "fold": int(fold),
                    "train_folds": list(train_folds),
                    "inner_val_fold": int(inner_val_fold),
                    "r2_9km_min": float(s2_cfg.inner_r2_9km_min),
                    "max_porosity_viol": float(s2_cfg.inner_max_porosity_viol),
                    "completed_configs": len(results),
                    "total_configs": len(grid_pairs),
                    "selected": winner_so_far,
                    "configs": results,
                    "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                },
            )
            n_ran_now += 1
            rem_cfgs = len(grid_pairs) - idx
            avg_cfg_s = (time.monotonic() - sweep_t0) / max(1, n_ran_now)
            w_r2 = float(winner_so_far.get("best_val_metrics", {}).get("r2_9km", float("nan")))
            print(
                f"[SWEEP {idx}/{len(grid_pairs)} done] best_so_far: lm={winner_so_far['lambda_mass']:g}, "
                f"la={winner_so_far['lambda_anom']:g}, ep={winner_so_far['best_epoch_budget']}, "
                f"val_ub={winner_so_far['best_val_ubrmse']:.4f} (9kmR2={w_r2:.4f}) | "
                f"sweep ETA {_format_duration(rem_cfgs * avg_cfg_s)}",
                flush=True,
            )

    selected = select_best_inner_sweep_config(
        results,
        r2_9km_min=s2_cfg.inner_r2_9km_min,
        max_porosity_viol=s2_cfg.inner_max_porosity_viol,
    )
    payload = {
        "fold": int(fold),
        "train_folds": list(train_folds),
        "inner_val_fold": int(inner_val_fold),
        "r2_9km_min": float(s2_cfg.inner_r2_9km_min),
        "max_porosity_viol": float(s2_cfg.inner_max_porosity_viol),
        "completed_configs": len(results),
        "total_configs": len(grid_pairs),
        "selected": selected,
        "configs": results,
        "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    _atomic_write_json(sweep_json_path, payload)
    print("\n--- Stage 2 Inner Sweep Results ---", flush=True)
    print(
        f"{'tag':<14s} {'lm':>5s} {'la':>5s} {'ep':>3s} {'ubRMSE':>8s} {'9kmR2':>8s} {'porViol':>8s} {'feas':>5s} {'wall':>8s}",
        flush=True,
    )
    for r in sorted(results, key=lambda row: (not row["feasible"], float(row["best_val_ubrmse"]))):
        bm = r.get("best_val_metrics", {})
        print(
            f"{r['tag']:<14s} {r['lambda_mass']:5g} {r['lambda_anom']:5g} {r['best_epoch_budget']:3d} "
            f"{r['best_val_ubrmse']:8.4f} {float(bm.get('r2_9km', float('nan'))):8.4f} "
            f"{float(bm.get('porosity_viol', float('nan'))):8.5f} {str(r['feasible']):>5s} "
            f"{_format_duration(float(r['wall_time_s'])):>8s}",
            flush=True,
        )
    print(
        f"\n[SWEEP DONE] Winner -> lambda_mass={selected['lambda_mass']}, lambda_anom={selected['lambda_anom']}, "
        f"epochs={selected['best_epoch_budget']}, val_ubRMSE={selected['best_val_ubrmse']:.4f}, "
        f"feasible={selected['feasible']} | saved -> {sweep_json_path}",
        flush=True,
    )
    return payload


@torch.inference_mode()
def evaluate_stage2_unet_fold(
    exp_cfg: ExperimentConfig,
    fold: int,
    checkpoint_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    eval_model: nn.Module | None = None,
    smoke_test: bool = False,
    device: str | torch.device | None = None,
    max_days: int | None = None,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score Stage 2 `final_ema.pt` on locked outer test `fold` stations and full-domain 9 km / porosity."""
    bootstrap_environment()
    dev = get_device(device)
    cdir = exp_cfg.data.compiled_dir
    ddir = exp_cfg.data.downscale_dir

    ckpt_p = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else (_stage2_ckpt_base(exp_cfg, smoke_test=smoke_test) / f"fold_{int(fold)}" / "final_ema.pt")
    )
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Stage 2 checkpoint not found for fold {fold}: {ckpt_p}")

    odir = Path(out_dir) if out_dir is not None else _stage2_out_base(exp_cfg, smoke_test=smoke_test)
    odir.mkdir(parents=True, exist_ok=True)

    ckpt = load_checkpoint(ckpt_p, map_location="cpu")
    if eval_model is None:
        raw_eval = _build_backbone(exp_cfg, device=dev)
        raw_eval.load_state_dict(ckpt["model_state_dict"], strict=True)
        raw_eval.eval()
        active_eval = maybe_compile_model(
            raw_eval,
            enabled=exp_cfg.runtime.use_compile,
            smoke_test=smoke_test,
            mode="default",
        )
    else:
        active_eval = eval_model
        unwrap_model(active_eval).load_state_dict(ckpt["model_state_dict"], strict=True)
        active_eval.eval()

    ds = DownscaleDataset(
        compiled_dir=cdir,
        downscale_dir=ddir,
        val_fold=fold,
        stage="inputs",
        allowed_folds=(int(fold),),
        smap_dropout_prob=0.0,
        seed=int(exp_cfg.runtime.seed) + int(fold),
    )

    t_len = min(ds.n_days, int(max_days)) if max_days is not None else ds.n_days
    df_obs = load_enriched_ground_obs(cdir, ddir)
    df_k = df_obs[df_obs["fold"] == int(fold)].copy()
    if max_days is not None:
        df_k = df_k[df_k["time_idx"] < t_len].copy()
    df_k = df_k.reset_index(drop=True)

    day_map = _build_day_station_index(df_k, device=dev)
    delta_parts: list[torch.Tensor] = []
    theta_parts: list[torch.Tensor] = []
    pos_parts: list[np.ndarray] = []

    block_folds_2d = block_majority_fold(
        ds.spatial_folds,
        ds.valid_land_mask,
        block_size=exp_cfg.data.block_size_9km,
        min_valid_frac=exp_cfg.data.min_valid_frac_9km,
        n_folds=exp_cfg.data.n_folds,
    )
    heldout_block_mask = block_folds_2d == int(fold)

    acc_9km_all = GPU9kmAccumulator(
        ds.valid_land_mask,
        block_size=exp_cfg.data.block_size_9km,
        min_valid_frac=exp_cfg.data.min_valid_frac_9km,
        device=dev,
    )
    acc_9km_heldout = GPU9kmAccumulator(
        ds.valid_land_mask,
        block_size=exp_cfg.data.block_size_9km,
        min_valid_frac=exp_cfg.data.min_valid_frac_9km,
        device=dev,
        block_filter=heldout_block_mask,
    )
    acc_por = GPUPorosityAccumulator(ds.theta_sat, ds.valid_land_mask, device=dev)

    rt_cfg = exp_cfg.runtime
    use_amp = bool(rt_cfg.use_amp and dev.type == "cuda")
    use_cl = bool(rt_cfg.use_channels_last)
    eval_bs = max(int(rt_cfg.micro_batch_size), 16) if dev.type == "cuda" else int(rt_cfg.micro_batch_size)
    eval_preproc = GPUInputPreprocessor(ds, device=dev)
    n_eval_batches = max(1, int(math.ceil(t_len / max(1, eval_bs))))
    use_eval_bar = bool(show_progress and sys.stderr.isatty())
    eval_t0 = time.monotonic()

    print(
        f"[Fold {fold}] Scoring Stage 2 final_ema on locked outer fold {fold} ({t_len:,} days, {len(df_k):,} obs)...",
        flush=True,
    )
    eval_days = np.arange(t_len, dtype=np.int32)
    pad_eval = bool(dev.type == "cuda" and len(eval_days) >= eval_bs)

    with (
        RawBatchStreamer(
            ds,
            batch_size=eval_bs,
            workers=int(rt_cfg.loader_threads),
            prefetch=int(rt_cfg.loader_prefetch),
            pin_memory=(dev.type == "cuda"),
        ) as streamer,
        tqdm(
            total=n_eval_batches,
            desc=f"Fold {fold} [eval-s2]",
            file=sys.stderr,
            leave=False,
            dynamic_ncols=True,
            disable=not use_eval_bar,
        ) as pbar,
    ):
        for batch in streamer.iter_batches(eval_days, drop_last=False, pad_to_batch_size=pad_eval):
            actual_b = int(batch["actual_batch_size"])
            gb = eval_preproc.transform(batch["dyn_raw"], batch["lst_raw"], use_channels_last=use_cl)
            with amp_autocast(dev, enabled=use_amp):
                delta_hat = active_eval(gb["x"])
            delta_act = delta_hat[:actual_b]
            sm_act = gb["sm_surface"][:actual_b]
            theta_act = sm_act + delta_act

            acc_9km_all.update(theta_act, sm_act, assume_finite=True)
            acc_9km_heldout.update(theta_act, sm_act, assume_finite=True)
            acc_por.update(theta_act, assume_finite=True)

            days_act = batch["day_idx"].tolist()[:actual_b]
            _gather_station_preds(delta_act, days_act, day_map, delta_parts, pos_parts)
            # Reuse same pos_parts alignment by gathering theta_act with identical day_map
            t_only_pos: list[np.ndarray] = []
            _gather_station_preds(theta_act, days_act, day_map, theta_parts, t_only_pos)
            pbar.update(1)

    if not df_k.empty:
        delta_preds = np.full(len(df_k), np.nan, dtype=np.float32)
        theta_preds = np.full(len(df_k), np.nan, dtype=np.float32)
        if pos_parts:
            all_pos = np.concatenate(pos_parts, axis=0)
            delta_preds[all_pos] = torch.cat(delta_parts, dim=0).cpu().numpy()
            theta_preds[all_pos] = torch.cat(theta_parts, dim=0).cpu().numpy()
        if not np.isfinite(theta_preds).all():
            n_bad = int((~np.isfinite(theta_preds)).sum())
            raise ValueError(f"Found {n_bad} non-finite Stage 2 predictions on fold {fold} stations.")
        df_k["delta_pred"] = delta_preds
        df_k["pred"] = theta_preds
    else:
        df_k["delta_pred"] = np.empty(0, dtype=np.float32)
        df_k["pred"] = np.empty(0, dtype=np.float32)

    atomic_write_parquet(df_k, odir / f"preds_fold_{int(fold)}.parquet")
    c9_all = acc_9km_all.finalize()
    por_all = acc_por.finalize()
    eval_wall = float(time.monotonic() - eval_t0)
    eval_summary = {
        "fold": int(fold),
        "checkpoint": str(ckpt_p),
        "n_days_evaluated": int(t_len),
        "n_station_obs": int(len(df_k)),
        "eval_wall_time_s": eval_wall,
        "consistency_9km_all": c9_all,
        "consistency_9km_heldout": acc_9km_heldout.finalize(),
        "porosity_violations": por_all,
        "feature_names": list(ds.channel_names),
        "param_count": int(sum(p.numel() for p in unwrap_model(active_eval).parameters())),
    }
    _atomic_write_json(odir / f"fold_{int(fold)}_eval_summary.json", eval_summary)
    fold_core = compute_core_metrics(df_k["pred"].to_numpy(), df_k["obs"].to_numpy()) if not df_k.empty else {}
    print(
        f"[Fold {fold}] Stage 2 eval done in {eval_wall:.1f}s | obs={len(df_k):,} | "
        f"ubRMSE={fold_core.get('ubrmse', float('nan')):.4f} | R={fold_core.get('r', float('nan')):.4f} | "
        f"9km_R2={c9_all['r2_9km']:.4f} | porosity_viol={por_all['frac_total_violation']:.5f}",
        flush=True,
    )
    return df_k, eval_summary


def aggregate_stage2_unet_metrics(
    exp_cfg: ExperimentConfig,
    out_dir: str | Path,
    fold_train_summaries: dict[int, dict[str, Any]] | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Combine Stage 2 outer-fold predictions and write 5-fold metrics + `eval-4b` sidecar files."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(odir.glob("preds_fold_*.parquet"))
    if not pred_files:
        raise FileNotFoundError(f"No preds_fold_*.parquet files found under {odir}")

    df_all = pd.concat([pd.read_parquet(p) for p in pred_files], ignore_index=True)
    report = evaluate_predictions_table(df_all, pred_col="pred", obs_col="obs", coarse_col="smap")

    eval_files = sorted(odir.glob("fold_*_eval_summary.json"))
    eval_summaries: dict[int, dict[str, Any]] = {}
    for ef in eval_files:
        with ef.open("r", encoding="utf-8") as f:
            item = json.load(f)
        eval_summaries[int(item["fold"])] = item

    def _mean_dict(items: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in keys:
            vals = [float(it[key]) for it in items if key in it and np.isfinite(it[key])]
            out[key] = float(np.mean(vals)) if vals else float("nan")
        return out

    if eval_summaries:
        consistency_by_fold = {f"fold_{k}": es["consistency_9km_all"] for k, es in sorted(eval_summaries.items())}
        heldout_by_fold = {f"fold_{k}": es["consistency_9km_heldout"] for k, es in sorted(eval_summaries.items())}
        por_by_fold = {f"fold_{k}": es["porosity_violations"] for k, es in sorted(eval_summaries.items())}
        c_items = list(consistency_by_fold.values())
        h_items = list(heldout_by_fold.values())
        p_items = list(por_by_fold.values())

        consistency_9km = {
            "n_blocks": int(sum(int(it["n_blocks"]) for it in c_items)),
            **_mean_dict(c_items, ("r2_9km", "rmse_9km", "bias_9km", "pearson_r_9km")),
            "by_fold": consistency_by_fold,
            "heldout_blocks": {
                "n_blocks": int(sum(int(it["n_blocks"]) for it in h_items)),
                **_mean_dict(h_items, ("r2_9km", "rmse_9km", "bias_9km", "pearson_r_9km")),
                "by_fold": heldout_by_fold,
            },
        }
        porosity_violations = {
            "n_valid": int(sum(int(it["n_valid"]) for it in p_items)),
            **_mean_dict(p_items, ("frac_below_zero", "frac_above_sat", "frac_total_violation")),
            "max_undershoot": float(max((float(it["max_undershoot"]) for it in p_items), default=float("nan"))),
            "max_overshoot": float(max((float(it["max_overshoot"]) for it in p_items), default=float("nan"))),
            "by_fold": por_by_fold,
        }
        summary_extra = {
            "consistency_9km": consistency_9km,
            "porosity_violations": porosity_violations,
        }
        _atomic_write_json(odir / "summary_9km_and_porosity.json", summary_extra)
        report.update(summary_extra)

    wall_by_fold: dict[str, float] = {}
    peak_vram = peak_vram_gb()
    param_count = 0
    feature_names: list[str] = []
    if fold_train_summaries:
        for k, ts in sorted(fold_train_summaries.items()):
            wall_by_fold[f"fold_{k}"] = float(ts.get("wall_time_s", 0.0))
            peak_vram = max(peak_vram, float(ts.get("peak_vram_gb", 0.0)))
            param_count = max(param_count, int(ts.get("param_count", 0)))
            if not feature_names and ts.get("feature_names"):
                feature_names = list(ts["feature_names"])
    if not param_count and eval_summaries:
        first_es = next(iter(eval_summaries.values()))
        param_count = int(first_es.get("param_count", 0))
        feature_names = list(first_es.get("feature_names", []))

    manifest = build_run_manifest(
        config_dict=exp_cfg.to_dict(),
        param_count=param_count,
        peak_vram_gb=peak_vram,
        wall_time_s_by_fold=wall_by_fold,
        seed=int(exp_cfg.runtime.seed),
        feature_names=feature_names,
        extra={
            "stage": "stage2_unet_refit",
            "smoke_test": bool(smoke_test),
            "folds_evaluated": sorted(eval_summaries.keys()),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
    )
    _atomic_write_json(odir / "run_manifest.json", manifest)
    atomic_write_parquet(df_all, odir / "stage2_unet_station_preds.parquet")
    _atomic_write_json(odir / "stage2_unet_5fold_metrics.json", report)
    return report


def run_stage2_unet(
    exp_cfg: ExperimentConfig,
    fold: int | None = None,
    mode: str = "refit",
    smoke_test: bool = False,
    no_compile: bool = False,
    resume: bool = False,
    overwrite: bool = False,
    eval_only: bool = False,
    epochs: int | None = None,
    lambda_mass: float | None = None,
    lambda_anom: float | None = None,
    device: str | torch.device | None = None,
    enable_mlflow: bool = True,
    show_progress: bool = True,
    launch_mlflow_ui: bool = True,
    mlflow_port: int = 5000,
) -> dict[str, Any]:
    """Top-level Phase 4 Stage 2 dispatcher for `inner_val`, `inner_sweep`, and `refit`."""
    bootstrap_environment()
    if mode not in ("inner_val", "inner_sweep", "refit"):
        raise ValueError(f"Unsupported Stage 2 mode {mode!r}; expected 'inner_val', 'inner_sweep', or 'refit'")

    cfg = copy.deepcopy(exp_cfg)
    if epochs is not None:
        cfg.stage2_unet.epochs = int(epochs)
    if lambda_mass is not None:
        cfg.stage2_unet.lambda_mass = float(lambda_mass)
    if lambda_anom is not None:
        cfg.stage2_unet.lambda_anom = float(lambda_anom)

    n_folds = int(cfg.data.n_folds)
    if fold is not None and not (0 <= int(fold) < n_folds):
        raise ValueError(f"fold must be in [0, {n_folds - 1}], got {fold}")

    dev = get_device(device)
    amp_str = "fp16" if (cfg.runtime.use_amp and dev.type == "cuda") else "fp32"
    compile_str = str(bool(cfg.runtime.use_compile and not no_compile and not smoke_test))
    mlflow_uri = f"sqlite:///{cfg.data.mlflow_db.resolve().as_posix()}"

    if mode in ("inner_val", "inner_sweep"):
        target_fold = 0 if fold is None else int(fold)
        folds_label = str(target_fold)
    else:
        folds_to_run = [int(fold)] if fold is not None else list(range(n_folds))
        folds_label = str(folds_to_run)

    print(
        f"=== Stage 2 U-Net ({cfg.name}) | mode={mode}{' [smoke]' if smoke_test else ''} | "
        f"folds={folds_label} | dev={_device_label(dev)} | amp={amp_str} | "
        f"channels_last={cfg.runtime.use_channels_last} | compile={compile_str} ===\n"
        f"MLflow DB       : {mlflow_uri}\n"
        f"Progress Log    : {cfg.runtime.progress_log_path}",
        flush=True,
    )

    if launch_mlflow_ui and enable_mlflow and not eval_only:
        ui_info = ensure_mlflow_ui_running(cfg.data.mlflow_db, port=mlflow_port)
        status = ui_info["status"]
        if status == "already_running":
            print(f"MLflow UI       : {ui_info['url']} (already running)", flush=True)
        elif status == "started":
            print(
                f"MLflow UI       : {ui_info['url']} (auto-started pid={ui_info['pid']}, log={ui_info['log_path']})",
                flush=True,
            )
        elif status == "starting":
            print(
                f"MLflow UI       : {ui_info['url']} (starting pid={ui_info['pid']}, log={ui_info['log_path']})",
                flush=True,
            )
        else:
            print(
                f"MLflow UI       : failed to auto-start ({ui_info.get('error', 'unknown')}); "
                f"run manually: {ui_info['command']}",
                flush=True,
            )

    bundle = Stage2ModelBundle(
        exp_cfg=cfg,
        device=dev,
        compile_enabled=not no_compile,
        smoke_test=smoke_test,
    )

    if mode == "inner_sweep":
        target_fold = 0 if fold is None else int(fold)
        if eval_only:
            out_base = _stage2_out_base(cfg, smoke_test=smoke_test)
            name = "stage2_inner_sweep.json" if target_fold == 0 else f"stage2_inner_sweep_fold_{target_fold}.json"
            with (out_base / name).open("r", encoding="utf-8") as f:
                return json.load(f)
        return run_stage2_inner_sweep(
            exp_cfg=cfg,
            fold=target_fold,
            bundle=bundle,
            device=dev,
            smoke_test=smoke_test,
            no_compile=no_compile,
            resume=resume,
            overwrite=overwrite,
            enable_mlflow=enable_mlflow,
            show_progress=show_progress,
            mlflow_port=mlflow_port,
        )

    if mode == "inner_val":
        target_fold = 0 if fold is None else int(fold)
        ckpt_dir = _stage2_ckpt_base(cfg, smoke_test=smoke_test) / f"inner_val_fold_{target_fold}"
        out_base = _stage2_out_base(cfg, smoke_test=smoke_test)
        out_json = out_base / f"stage2_inner_val_fold_{target_fold}.json"
        if eval_only:
            best_ckpt = load_checkpoint(ckpt_dir / "best.pt", map_location="cpu")
            train_folds, inner_val_fold = resolve_stage2_folds(
                target_fold, "inner_val", n_folds=n_folds, inner_val_fold=cfg.stage2_unet.inner_val_fold
            )
            assert inner_val_fold is not None
            val_ds = DownscaleDataset(
                compiled_dir=cfg.data.compiled_dir,
                downscale_dir=cfg.data.downscale_dir,
                val_fold=target_fold,
                stage="stage2",
                allowed_folds=(inner_val_fold,),
                seed=int(cfg.runtime.seed) + target_fold,
            )
            df_obs = load_enriched_ground_obs(cfg.data.compiled_dir, cfg.data.downscale_dir)
            val_df = df_obs[df_obs["fold"] == int(inner_val_fold)].copy().reset_index(drop=True)
            val_active = _select_active_days(val_ds.active_station_days(), None, smoke_test, smoke_cap=16)
            if smoke_test:
                val_df = val_df[val_df["time_idx"].isin(set(val_active.tolist()))].reset_index(drop=True)
            bf2d = block_majority_fold(
                val_ds.spatial_folds, val_ds.valid_land_mask, cfg.data.block_size_9km, cfg.data.min_valid_frac_9km, n_folds
            )
            eval_bs = max(int(cfg.runtime.micro_batch_size), 16) if dev.type == "cuda" else int(cfg.runtime.micro_batch_size)
            with RawBatchStreamer(
                val_ds,
                batch_size=eval_bs,
                workers=cfg.runtime.loader_threads,
                prefetch=cfg.runtime.loader_prefetch,
                pin_memory=(dev.type == "cuda"),
            ) as vs:
                m, _ = evaluate_stage2_validation(
                    ema_eval_model=bundle.eval_model,
                    ema_state=best_ckpt["model_state_dict"],
                    val_ds=val_ds,
                    val_df=val_df,
                    val_active_days=val_active,
                    val_preproc=GPUInputPreprocessor(val_ds, device=dev),
                    streamer=vs,
                    heldout_block_mask=(bf2d == int(inner_val_fold)),
                    device=dev,
                    block_size=cfg.data.block_size_9km,
                    min_valid_frac=cfg.data.min_valid_frac_9km,
                    use_amp=bool(cfg.runtime.use_amp and dev.type == "cuda"),
                    use_channels_last=cfg.runtime.use_channels_last,
                )
            _atomic_write_json(out_json, m)
            return m

        summary = train_stage2_unet_run(
            exp_cfg=cfg,
            fold=target_fold,
            mode="inner_val",
            ckpt_dir=ckpt_dir,
            bundle=bundle,
            device=dev,
            smoke_test=smoke_test,
            no_compile=no_compile,
            resume=resume,
            overwrite=overwrite,
            enable_mlflow=enable_mlflow,
            show_progress=show_progress,
            mlflow_port=mlflow_port,
            save_final_ema_only=False,
        )
        _atomic_write_json(out_json, summary)
        return summary

    # mode == "refit"
    folds_to_run = [int(fold)] if fold is not None else list(range(n_folds))
    out_dir = _stage2_out_base(cfg, smoke_test=smoke_test)
    ckpt_base = _stage2_ckpt_base(cfg, smoke_test=smoke_test)

    fold_train_summaries: dict[int, dict[str, Any]] = {}
    if not eval_only:
        for k in folds_to_run:
            fold_train_summaries[k] = train_stage2_unet_run(
                exp_cfg=cfg,
                fold=k,
                mode="refit",
                ckpt_dir=ckpt_base / f"fold_{k}",
                bundle=bundle,
                device=dev,
                smoke_test=smoke_test,
                no_compile=no_compile,
                resume=resume,
                overwrite=overwrite,
                enable_mlflow=enable_mlflow,
                show_progress=show_progress,
                mlflow_port=mlflow_port,
                save_final_ema_only=True,
            )

    max_eval_days = 32 if smoke_test else None
    for k in folds_to_run:
        evaluate_stage2_unet_fold(
            exp_cfg=cfg,
            fold=k,
            checkpoint_path=ckpt_base / f"fold_{k}" / "final_ema.pt",
            out_dir=out_dir,
            eval_model=bundle.eval_model,
            smoke_test=smoke_test,
            device=dev,
            max_days=max_eval_days,
            show_progress=show_progress,
        )

    report = aggregate_stage2_unet_metrics(
        exp_cfg=cfg,
        out_dir=out_dir,
        fold_train_summaries=fold_train_summaries,
        smoke_test=smoke_test,
    )
    ov = report.get("overall", {})
    c9 = report.get("consistency_9km", {})
    print(
        f"Stage 2 U-Net refit ({'smoke' if smoke_test else f'folds={folds_to_run}'}) -> "
        f"n={ov.get('n', 0):,} | ubRMSE={ov.get('ubrmse', float('nan')):.4f} | "
        f"RMSE={ov.get('rmse', float('nan')):.4f} | Bias={ov.get('bias', float('nan')):+.4f} | "
        f"R={ov.get('r', float('nan')):.4f} | 9km_R2={c9.get('r2_9km', float('nan')):.4f}",
        flush=True,
    )
    return report
