"""Phase 3: Stage 1 dense Residual Attention U-Net pretraining and zero-shot 5-fold evaluation."""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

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
from thesis_sm.eval.diagnostics import (
    _atomic_write_json,
    build_run_manifest,
    evaluate_predictions_table,
)
from thesis_sm.modeling.config import ExperimentConfig
from thesis_sm.modeling.dataset import (
    DownscaleDataset,
    GPUInputPreprocessor,
    raw_threaded_batches,
)
from thesis_sm.modeling.losses import Stage1HuberSSIMLoss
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
    unwrap_model,
)
from thesis_sm.modeling.spatial_ops import block_majority_fold
from thesis_sm.models import build_model


def resolve_stage1_folds(fold: int, n_folds: int = 5) -> tuple[tuple[int, ...], int]:
    """Return `(train_folds, inner_val_fold)` keeping outer `fold` and `inner_val_fold` disjoint."""
    nf = int(n_folds)
    k = int(fold)
    if nf < 3:
        raise ValueError(f"n_folds must be >= 3 to split train/inner_val/outer_test, got {nf}")
    if not (0 <= k < nf):
        raise ValueError(f"fold must be in [0, {nf - 1}], got {k}")
    inner_val = (k + 1) % nf
    train_folds = tuple(f for f in range(nf) if f not in (k, inner_val))
    return train_folds, inner_val


def compute_warmup_cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay from `base_lr` to `min_lr` (0-indexed step)."""
    s = max(0, int(step))
    t_tot = max(1, int(total_steps))
    w_tot = max(0, min(int(warmup_steps), t_tot))
    b_lr = float(base_lr)
    m_lr = float(min_lr)

    if w_tot > 0 and s < w_tot:
        return b_lr * float(s + 1) / float(w_tot)

    denom = max(1, t_tot - w_tot)
    progress = min(1.0, max(0.0, float(s - w_tot) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return m_lr + (b_lr - m_lr) * cosine


def apply_smap_channel_dropout(
    x: torch.Tensor,
    sm_idx: int,
    dsmap_idx: int | None,
    prob: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Independently zero normalized `sm_surface` and `dSMAP_1d` channels per sample with probability `prob`."""
    p = float(prob)
    if p <= 0.0:
        return x
    if p > 1.0:
        raise ValueError(f"SMAP dropout probability must be in [0, 1], got {p}")
    b = int(x.shape[0])
    drop_mask = torch.rand((b,), generator=generator, device=x.device) < p
    if not bool(drop_mask.any()):
        return x
    out = x.clone()
    out[drop_mask, int(sm_idx)] = 0.0
    if dsmap_idx is not None:
        out[drop_mask, int(dsmap_idx)] = 0.0
    return out


def build_stage1_model(
    exp_cfg: ExperimentConfig,
    device: torch.device,
    compile_enabled: bool = True,
    smoke_test: bool = False,
) -> nn.Module:
    """Instantiate the configured Step 4B backbone, move to `device`, and optionally compile."""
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
        model = model.to(device=device, memory_format=torch.channels_last)
    else:
        model = model.to(device=device)
    return maybe_compile_model(
        model,
        enabled=(exp_cfg.runtime.use_compile and compile_enabled),
        smoke_test=smoke_test,
        mode="default",
    )


def _move_input(x: torch.Tensor, device: torch.device, use_channels_last: bool) -> torch.Tensor:
    if use_channels_last and x.ndim == 4:
        return x.to(device=device, memory_format=torch.channels_last, non_blocking=True)
    return x.to(device=device, non_blocking=True)


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = float(lr)


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in unwrap_model(module).state_dict().items()}


def _format_duration(seconds: float) -> str:
    """Format seconds into a compact human-readable duration (`42.1s`, `12m 05s`, `1h 43m`)."""
    if not np.isfinite(seconds) or seconds < 0.0:
        return "?"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    total_s = int(round(seconds))
    if total_s < 3600:
        m, s = divmod(total_s, 60)
        return f"{m}m {s:02d}s"
    h, rem = divmod(total_s, 3600)
    m = rem // 60
    return f"{h}h {m:02d}m"


def _device_label(device: torch.device) -> str:
    """Return human-readable device string including CUDA GPU name when available."""
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return f"cuda:{idx} ({torch.cuda.get_device_name(idx)})"
    return str(device)


@torch.no_grad()
def evaluate_stage1_proxy_loss(
    model: nn.Module,
    ema: EMA,
    val_ds: DownscaleDataset,
    val_days: np.ndarray,
    criterion: Stage1HuberSSIMLoss,
    batch_size: int,
    workers: int,
    prefetch: int,
    device: torch.device,
    use_amp: bool,
    use_channels_last: bool,
    show_progress: bool = True,
    progress_desc: str | None = None,
    preproc: GPUInputPreprocessor | None = None,
) -> dict[str, float]:
    """Compute pixel-weighted Stage 1 validation loss on `val_ds` using EMA parameters."""
    total_w_t = torch.zeros((), dtype=torch.float64, device=device)
    sum_total_t = torch.zeros((), dtype=torch.float64, device=device)
    sum_huber_t = torch.zeros((), dtype=torch.float64, device=device)
    sum_ssim_t = torch.zeros((), dtype=torch.float64, device=device)

    val_preproc = preproc if preproc is not None else GPUInputPreprocessor(val_ds, device=device)
    pad_val = bool(device.type == "cuda" and len(val_days) >= int(batch_size))
    n_val_batches = max(1, int(math.ceil(len(val_days) / max(1, int(batch_size)))))
    use_bar = bool(show_progress and sys.stderr.isatty())

    was_training = model.training
    model.eval()
    try:
        with ema.average_parameters(model):
            with tqdm(
                total=n_val_batches,
                desc=progress_desc or "val",
                file=sys.stderr,
                leave=False,
                dynamic_ncols=True,
                disable=not use_bar,
            ) as pbar:
                for batch in raw_threaded_batches(
                    val_ds,
                    val_days,
                    batch_size=batch_size,
                    workers=workers,
                    prefetch=prefetch,
                    pin_memory=(device.type == "cuda"),
                    drop_last=False,
                    pad_to_batch_size=pad_val,
                ):
                    gpu_batch = val_preproc.transform(
                        batch["dyn_raw"],
                        batch["lst_raw"],
                        batch["target_raw"],
                        use_channels_last=use_channels_last,
                    )
                    x = gpu_batch["x"]
                    actual_b = int(batch["actual_batch_size"])
                    with amp_autocast(device, enabled=use_amp):
                        pred = model(x)
                    if actual_b < int(pred.shape[0]):
                        pred = pred[:actual_b]
                        target = gpu_batch["target_delta"][:actual_b]
                        mask = gpu_batch["target_mask"][:actual_b]
                    else:
                        target = gpu_batch["target_delta"]
                        mask = gpu_batch["target_mask"]
                    _, parts = criterion(pred, target, mask)
                    w_t = mask.sum(dtype=torch.float64)
                    total_w_t = total_w_t + w_t
                    sum_total_t = sum_total_t + parts["loss_total"].to(torch.float64) * w_t
                    sum_huber_t = sum_huber_t + parts["loss_huber"].to(torch.float64) * w_t
                    sum_ssim_t = sum_ssim_t + parts["loss_ssim"].to(torch.float64) * w_t
                    pbar.update(1)
    finally:
        model.train(was_training)

    total_w = float(total_w_t.item())
    sum_total = float(sum_total_t.item())
    sum_huber = float(sum_huber_t.item())
    sum_ssim = float(sum_ssim_t.item())

    if total_w <= 0.0:
        return {
            "loss_total": float("nan"),
            "loss_huber": float("nan"),
            "loss_ssim": float("nan"),
            "n_pixels": 0.0,
        }
    return {
        "loss_total": sum_total / total_w,
        "loss_huber": sum_huber / total_w,
        "loss_ssim": sum_ssim / total_w,
        "n_pixels": total_w,
    }


def _stage1_ckpt_dir(exp_cfg: ExperimentConfig, fold: int, smoke_test: bool) -> Path:
    base = exp_cfg.data.checkpoints_dir / "stage1"
    if smoke_test:
        return base / "_smoke" / f"fold_{int(fold)}"
    return base / f"fold_{int(fold)}"


def _stage1_out_dirs(exp_cfg: ExperimentConfig, smoke_test: bool) -> tuple[Path, Path]:
    out_dir = (exp_cfg.data.outputs_dir / "_smoke") if smoke_test else exp_cfg.data.outputs_dir
    return out_dir, out_dir / "stage1"


def train_stage1_unet_fold(
    exp_cfg: ExperimentConfig,
    fold: int,
    smoke_test: bool = False,
    no_compile: bool = False,
    resume: bool = False,
    overwrite: bool = False,
    device: str | torch.device | None = None,
    enable_mlflow: bool = True,
    max_epochs_override: int | None = None,
    max_days_override: int | None = None,
    show_progress: bool = True,
    mlflow_port: int = 5000,
) -> dict[str, Any]:
    """Train Stage 1 Residual Attention U-Net on one outer fold against the cached LightGBM proxy."""
    bootstrap_environment()
    n_folds = int(exp_cfg.data.n_folds)
    train_folds, inner_val_fold = resolve_stage1_folds(fold=fold, n_folds=n_folds)

    dev = get_device(device)
    fold_seed = int(exp_cfg.runtime.seed) + int(fold)
    seed_everything(fold_seed, deterministic=exp_cfg.runtime.deterministic)

    ckpt_dir = _stage1_ckpt_dir(exp_cfg, fold=fold, smoke_test=smoke_test)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = ckpt_dir / "last.pt"
    best_ckpt_path = ckpt_dir / "best.pt"
    summary_path = ckpt_dir / "fold_summary.json"

    if not overwrite and not resume and best_ckpt_path.exists() and summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("completed", False):
            print(
                f"[SKIP] Stage 1 U-Net fold {fold} already completed -> {best_ckpt_path} "
                f"(best_val={existing.get('best_val_loss', float('nan')):.5f} @ epoch {existing.get('best_epoch', -1)})"
            )
            return existing

    proxy_path = exp_cfg.data.proxies_dir / f"lgbm_delta_fold_{int(fold)}.dat"
    if not proxy_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 1 LightGBM proxy memmap for fold {fold}: {proxy_path}. "
            "Run `thesis-sm train-stage1-lgbm` first."
        )

    s1_cfg = exp_cfg.stage1_unet
    rt_cfg = exp_cfg.runtime

    print(
        f"[Fold {fold}] Loading datasets (train_folds={list(train_folds)}, inner_val={inner_val_fold}, outer_test={fold})...",
        flush=True,
    )
    train_ds = DownscaleDataset(
        compiled_dir=exp_cfg.data.compiled_dir,
        downscale_dir=exp_cfg.data.downscale_dir,
        val_fold=fold,
        stage="stage1",
        allowed_folds=train_folds,
        proxy_path=proxy_path,
        proxy_dtype=exp_cfg.stage1_lgbm.proxy_dtype,
        smap_dropout_prob=0.0,
        seed=fold_seed,
    )
    val_ds = DownscaleDataset(
        compiled_dir=exp_cfg.data.compiled_dir,
        downscale_dir=exp_cfg.data.downscale_dir,
        val_fold=fold,
        stage="stage1",
        allowed_folds=(inner_val_fold,),
        proxy_path=proxy_path,
        proxy_dtype=exp_cfg.stage1_lgbm.proxy_dtype,
        smap_dropout_prob=0.0,
        seed=fold_seed,
    )

    if max_epochs_override is not None:
        epochs = int(max_epochs_override)
    elif smoke_test:
        epochs = min(2, int(s1_cfg.epochs))
    else:
        epochs = int(s1_cfg.epochs)

    if max_days_override is not None:
        n_train_days = min(int(max_days_override), len(train_ds))
        n_val_days = min(int(max_days_override), len(val_ds))
    elif smoke_test:
        n_train_days = min(16, len(train_ds))
        n_val_days = min(8, len(val_ds))
    else:
        n_train_days = len(train_ds)
        n_val_days = len(val_ds)

    train_days = np.arange(n_train_days, dtype=np.int32)
    val_days = np.arange(n_val_days, dtype=np.int32)
    save_every_steps = 1 if smoke_test else int(s1_cfg.save_every_steps)

    micro_bs = int(rt_cfg.micro_batch_size)
    grad_accum = int(rt_cfg.grad_accum_steps)
    drop_last_train = len(train_days) >= micro_bs
    n_micro_batches = max(
        1,
        (len(train_days) // micro_bs) if drop_last_train else int(math.ceil(len(train_days) / micro_bs)),
    )
    n_epoch_samples = (n_micro_batches * micro_bs) if drop_last_train else len(train_days)
    steps_per_epoch = max(1, int(math.ceil(n_micro_batches / grad_accum)))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = min(total_steps, int(s1_cfg.warmup_epochs) * steps_per_epoch)

    print(
        f"[Fold {fold}] Data ready: {len(train_days):,} train days ({n_epoch_samples:,}/ep) | {len(val_days):,} val days | "
        f"micro_bs={micro_bs} x accum={grad_accum} (eff_bs={micro_bs * grad_accum}) | "
        f"{steps_per_epoch} opt steps/ep | {epochs} epochs",
        flush=True,
    )
    print(f"[Fold {fold}] Building model {exp_cfg.model.arch} on {_device_label(dev)}...", flush=True)
    model = build_stage1_model(
        exp_cfg,
        device=dev,
        compile_enabled=not no_compile,
        smoke_test=smoke_test,
    )
    raw_model = unwrap_model(model)
    param_count = int(sum(p.numel() for p in raw_model.parameters()))
    print(f"[Fold {fold}] Model ready: {param_count:,} params | ckpt_dir={ckpt_dir}", flush=True)
    train_preproc = GPUInputPreprocessor(train_ds, device=dev)
    val_preproc = GPUInputPreprocessor(val_ds, device=dev)
    ema = EMA(model, decay=s1_cfg.ema_decay)
    optimizer = build_adamw(
        model.parameters(),
        lr=s1_cfg.lr,
        weight_decay=s1_cfg.weight_decay,
        device=dev,
    )
    criterion = Stage1HuberSSIMLoss(
        huber_delta=s1_cfg.huber_delta,
        w_ssim=s1_cfg.w_ssim,
        ssim_window_size=s1_cfg.ssim_window_size,
        ssim_data_range=s1_cfg.ssim_data_range,
    )

    use_amp = bool(rt_cfg.use_amp and dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else torch.amp.GradScaler("cpu", enabled=False)

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    best_epoch = -1
    best_val_metrics: dict[str, float] = {}
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    resumed_run_id: str | None = None
    accumulated_wall_s = 0.0
    already_completed = False

    if resume and last_ckpt_path.exists():
        ckpt = load_checkpoint(last_ckpt_path, map_location="cpu")
        if int(ckpt.get("fold", -1)) != int(fold):
            raise ValueError(f"Checkpoint fold mismatch: expected {fold}, got {ckpt.get('fold')}")
        if str(ckpt.get("arch", "")) != exp_cfg.model.arch:
            raise ValueError(f"Checkpoint arch mismatch: expected {exp_cfg.model.arch}, got {ckpt.get('arch')}")

        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        ema.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_amp and "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"]:
            scaler.load_state_dict(ckpt["scaler_state_dict"])

        global_step = int(ckpt.get("global_step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", -1))
        best_val_metrics = dict(ckpt.get("best_val_metrics", {}))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        history = list(ckpt.get("history", []))
        resumed_run_id = ckpt.get("mlflow_run_id")
        accumulated_wall_s = float(ckpt.get("accumulated_wall_s", 0.0))

        epoch_done = bool(ckpt.get("epoch_completed", True))
        start_epoch = int(ckpt.get("epoch", 0)) + (1 if epoch_done else 0)
        already_completed = bool(ckpt.get("early_stopped", False)) or (start_epoch >= epochs)

    if already_completed and summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        print(
            f"[RESUME-SKIP] Stage 1 U-Net fold {fold} already finished ({start_epoch}/{epochs} epochs) -> "
            f"{best_ckpt_path}",
            flush=True,
        )
        return existing

    if resume and last_ckpt_path.exists():
        print(
            f"[Fold {fold}] Resuming from last.pt -> epoch {start_epoch + 1}/{epochs} "
            f"(global_step={global_step}, best_val={best_val_loss:.5f} @ ep {best_epoch + 1})",
            flush=True,
        )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    run_name = f"{exp_cfg.name}_stage1_fold{fold}" + ("_smoke" if smoke_test else "")
    current_epoch = start_epoch
    run_start_t = time.monotonic()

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
            print(f"[Fold {fold}] MLflow Run      : {run_name} (run_id={mlog.run_id})", flush=True)
            print(f"[Fold {fold}] MLflow URL      : {mlog.run_url()}", flush=True)
            print(f"[Fold {fold}] Start MLflow UI : {mlog.ui_command()}", flush=True)
        if rt_cfg.use_compile and not no_compile and not smoke_test:
            print(
                f"[Fold {fold}] Note: first batch triggers torch.compile kernel build (may pause ~30-60s)...",
                flush=True,
            )

        if resumed_run_id is None:
            mlog.log_params(
                {
                    "stage": "stage1_unet",
                    "fold": int(fold),
                    "inner_val_fold": int(inner_val_fold),
                    "train_folds": list(train_folds),
                    "seed": fold_seed,
                    "smoke_test": bool(smoke_test),
                    "param_count": param_count,
                    "n_train_days": len(train_days),
                    "n_val_days": len(val_days),
                    **exp_cfg.to_dict(),
                }
            )

        def _save_last(ep_idx: int, epoch_completed: bool, completed: bool, early_stopped: bool = False) -> None:
            elapsed_now = accumulated_wall_s + (time.monotonic() - run_start_t)
            payload = {
                "stage": "stage1_unet",
                "arch": exp_cfg.model.arch,
                "fold": int(fold),
                "inner_val_fold": int(inner_val_fold),
                "train_folds": list(train_folds),
                "epoch": int(ep_idx),
                "epoch_completed": bool(epoch_completed),
                "completed": bool(completed),
                "early_stopped": bool(early_stopped),
                "global_step": int(global_step),
                "best_val_loss": float(best_val_loss),
                "best_epoch": int(best_epoch),
                "best_val_metrics": best_val_metrics,
                "epochs_no_improve": int(epochs_no_improve),
                "history": history,
                "mlflow_run_id": mlog.run_id,
                "accumulated_wall_s": float(elapsed_now),
                "model_state_dict": _cpu_state_dict(model),
                "ema_state_dict": ema.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_amp else {},
                "config": exp_cfg.to_dict(),
            }
            save_checkpoint_atomic(payload, last_ckpt_path)

        def _handle_interrupt() -> None:
            print(
                f"\n[Fold {fold}] KeyboardInterrupt at epoch {current_epoch + 1}/{epochs}; saving atomic last.pt...",
                flush=True,
            )
            _save_last(current_epoch, epoch_completed=False, completed=False)

        use_bar = bool(show_progress and sys.stderr.isatty())
        heartbeat_steps: set[int] = (
            {max(1, round(steps_per_epoch * frac)) for frac in (0.25, 0.5, 0.75)}
            if (show_progress and not use_bar and steps_per_epoch >= 8)
            else set()
        )

        with save_on_interrupt(_handle_interrupt):
            for epoch in range(start_epoch, epochs):
                current_epoch = epoch
                ep_t0 = time.monotonic()

                ep_rng = np.random.default_rng(fold_seed + 1009 * epoch)
                epoch_days = ep_rng.permutation(train_days).astype(np.int32)
                drop_gen = torch.Generator(device=dev)
                drop_gen.manual_seed(fold_seed + 10007 * epoch + 1)

                model.train()
                optimizer.zero_grad(set_to_none=True)
                _set_optimizer_lr(
                    optimizer,
                    compute_warmup_cosine_lr(global_step, total_steps, warmup_steps, s1_cfg.lr, s1_cfg.min_lr),
                )

                tr_w_t = torch.zeros((), dtype=torch.float64, device=dev)
                tr_total_t = torch.zeros((), dtype=torch.float64, device=dev)
                tr_huber_t = torch.zeros((), dtype=torch.float64, device=dev)
                tr_ssim_t = torch.zeros((), dtype=torch.float64, device=dev)
                gn_sum_t = torch.zeros((), dtype=torch.float64, device=dev)
                nonfinite_t = torch.zeros((), dtype=torch.bool, device=dev)
                zero_f64 = torch.zeros((), dtype=torch.float64, device=dev)
                gn_cnt = 0
                group_len = grad_accum
                opt_step_in_epoch = 0

                with tqdm(
                    total=n_micro_batches,
                    desc=f"Fold {fold} Ep {epoch + 1:02d}/{epochs:02d} [train]",
                    file=sys.stderr,
                    leave=False,
                    dynamic_ncols=True,
                    disable=not use_bar,
                ) as pbar:
                    for mb_idx, batch in enumerate(
                        raw_threaded_batches(
                            train_ds,
                            epoch_days,
                            batch_size=micro_bs,
                            workers=rt_cfg.loader_threads,
                            prefetch=rt_cfg.loader_prefetch,
                            pin_memory=(dev.type == "cuda"),
                            drop_last=drop_last_train,
                        )
                    ):
                        in_group_idx = mb_idx % grad_accum
                        if in_group_idx == 0:
                            group_len = min(grad_accum, n_micro_batches - mb_idx)

                        gpu_batch = train_preproc.transform(
                            batch["dyn_raw"],
                            batch["lst_raw"],
                            batch["target_raw"],
                            use_channels_last=rt_cfg.use_channels_last,
                        )
                        x = apply_smap_channel_dropout(
                            gpu_batch["x"],
                            sm_idx=train_ds.sm_surface_out_idx,
                            dsmap_idx=train_ds.dsmap_out_idx,
                            prob=s1_cfg.smap_dropout_prob,
                            generator=drop_gen,
                        )
                        target = gpu_batch["target_delta"]
                        mask = gpu_batch["target_mask"]

                        with amp_autocast(dev, enabled=use_amp):
                            pred = model(x)
                            loss, parts = criterion(pred, target, mask)

                        nonfinite_t = nonfinite_t | (~torch.isfinite(loss))
                        scaler.scale(loss / float(max(1, group_len))).backward()

                        w_t = mask.sum(dtype=torch.float64)
                        tr_w_t = tr_w_t + w_t
                        tr_total_t = tr_total_t + parts["loss_total"].to(torch.float64) * w_t
                        tr_huber_t = tr_huber_t + parts["loss_huber"].to(torch.float64) * w_t
                        tr_ssim_t = tr_ssim_t + parts["loss_ssim"].to(torch.float64) * w_t
                        pbar.update(1)

                        if in_group_idx + 1 == group_len:
                            scaler.unscale_(optimizer)
                            gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), s1_cfg.grad_clip)
                            gn_sum_t = gn_sum_t + torch.where(torch.isfinite(gn_t), gn_t.to(torch.float64), zero_f64)
                            gn_cnt += 1

                            prev_scale = float(scaler.get_scale()) if use_amp else 1.0
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad(set_to_none=True)

                            new_scale = float(scaler.get_scale()) if use_amp else 1.0
                            if (not use_amp) or (new_scale >= prev_scale):
                                ema.update(model)

                            global_step += 1
                            opt_step_in_epoch += 1
                            next_lr = compute_warmup_cosine_lr(
                                global_step, total_steps, warmup_steps, s1_cfg.lr, s1_cfg.min_lr
                            )
                            _set_optimizer_lr(optimizer, next_lr)

                            is_mlflow_step = (global_step == 1) or (global_step % 25 == 0)
                            is_hb_step = opt_step_in_epoch in heartbeat_steps
                            if is_mlflow_step or is_hb_step or (use_bar and (opt_step_in_epoch % 5 == 0 or opt_step_in_epoch == steps_per_epoch)):
                                if bool(nonfinite_t.item()):
                                    raise RuntimeError(
                                        f"Non-finite Stage 1 training loss at fold={fold}, epoch={epoch}, step={global_step}"
                                    )
                                step_loss = float(parts["loss_total"].item())
                                vram_now = peak_vram_gb(dev)
                                if use_bar:
                                    pbar.set_postfix(
                                        loss=f"{step_loss:.5f}",
                                        lr=f"{next_lr:.1e}",
                                        vram=f"{vram_now:.2f}G",
                                        refresh=False,
                                    )
                                if is_mlflow_step:
                                    mlog.log_metrics(
                                        {
                                            "step/train_loss": step_loss,
                                            "step/train_huber": float(parts["loss_huber"].item()),
                                            "step/train_ssim": float(parts["loss_ssim"].item()),
                                            "step/lr": next_lr,
                                            "step/grad_norm": float(gn_t.item()) if bool(torch.isfinite(gn_t).item()) else 0.0,
                                            "step/vram_gb": vram_now,
                                        },
                                        step=global_step,
                                    )
                                if is_hb_step:
                                    print(
                                        f"[Fold {fold}] Ep {epoch + 1:02d}/{epochs:02d} step {opt_step_in_epoch}/{steps_per_epoch} | "
                                        f"loss={step_loss:.5f} | lr={next_lr:.2e} | vram={vram_now:.2f}G",
                                        flush=True,
                                    )

                            if save_every_steps > 0 and (global_step % save_every_steps == 0):
                                _save_last(epoch, epoch_completed=False, completed=False)

                if bool(nonfinite_t.item()):
                    raise RuntimeError(
                        f"Non-finite Stage 1 training loss at fold={fold}, epoch={epoch}, step={global_step}"
                    )

                tr_w = float(tr_w_t.item())
                tr_total = float(tr_total_t.item())
                tr_huber = float(tr_huber_t.item())
                tr_ssim = float(tr_ssim_t.item())
                mean_gn = float(gn_sum_t.item()) / max(1, gn_cnt)

                val_metrics = evaluate_stage1_proxy_loss(
                    model=model,
                    ema=ema,
                    val_ds=val_ds,
                    val_days=val_days,
                    criterion=criterion,
                    batch_size=micro_bs,
                    workers=rt_cfg.loader_threads,
                    prefetch=rt_cfg.loader_prefetch,
                    device=dev,
                    use_amp=use_amp,
                    use_channels_last=rt_cfg.use_channels_last,
                    show_progress=show_progress,
                    progress_desc=f"Fold {fold} Ep {epoch + 1:02d}/{epochs:02d} [val]  ",
                    preproc=val_preproc,
                )

                train_loss = tr_total / tr_w if tr_w > 0.0 else float("nan")
                train_huber = tr_huber / tr_w if tr_w > 0.0 else float("nan")
                train_ssim = tr_ssim / tr_w if tr_w > 0.0 else float("nan")
                val_loss = float(val_metrics["loss_total"])
                ep_time = max(1e-6, time.monotonic() - ep_t0)
                throughput = float(n_epoch_samples) / ep_time
                vram_gb = peak_vram_gb(dev)
                cur_lr = float(optimizer.param_groups[0]["lr"])

                improved = np.isfinite(val_loss) and (val_loss < best_val_loss - 1e-7)
                if improved:
                    best_val_loss = val_loss
                    best_epoch = int(epoch)
                    best_val_metrics = dict(val_metrics)
                    epochs_no_improve = 0
                    save_checkpoint_atomic(
                        {
                            "stage": "stage1_unet",
                            "arch": exp_cfg.model.arch,
                            "fold": int(fold),
                            "inner_val_fold": int(inner_val_fold),
                            "train_folds": list(train_folds),
                            "epoch": int(epoch),
                            "global_step": int(global_step),
                            "best_val_loss": float(best_val_loss),
                            "val_metrics": best_val_metrics,
                            "model_state_dict": {k: v.cpu().clone() for k, v in ema.shadow.items()},
                            "raw_model_state_dict": _cpu_state_dict(model),
                            "ema_state_dict": ema.state_dict(),
                            "config": exp_cfg.to_dict(),
                        },
                        best_ckpt_path,
                    )
                else:
                    epochs_no_improve += 1

                ep_record = {
                    "epoch": int(epoch),
                    "global_step": int(global_step),
                    "train_loss_total": float(train_loss),
                    "train_loss_huber": float(train_huber),
                    "train_loss_ssim": float(train_ssim),
                    "val_loss_total": float(val_loss),
                    "val_loss_huber": float(val_metrics["loss_huber"]),
                    "val_loss_ssim": float(val_metrics["loss_ssim"]),
                    "lr": cur_lr,
                    "grad_norm": mean_gn,
                    "throughput_samples_s": throughput,
                    "peak_vram_gb": vram_gb,
                    "epoch_time_s": ep_time,
                    "improved": bool(improved),
                }
                history.append(ep_record)

                mlog.log_metrics(
                    {
                        "train/loss_total": train_loss,
                        "train/loss_huber": train_huber,
                        "train/loss_ssim": train_ssim,
                        "val/loss_total": val_loss,
                        "val/loss_huber": float(val_metrics["loss_huber"]),
                        "val/loss_ssim": float(val_metrics["loss_ssim"]),
                        "lr": cur_lr,
                        "grad_norm": mean_gn,
                        "throughput_samples_s": throughput,
                        "peak_vram_gb": vram_gb,
                        "epoch_time_s": ep_time,
                    },
                    step=epoch,
                )

                early_stop = (
                    int(s1_cfg.early_stop_patience) > 0
                    and epochs_no_improve >= int(s1_cfg.early_stop_patience)
                )
                is_done = (epoch == epochs - 1) or early_stop

                epochs_done_this_run = epoch - start_epoch + 1
                remaining_epochs = max(0, epochs - (epoch + 1))
                avg_ep_time = (time.monotonic() - run_start_t) / max(1, epochs_done_this_run)
                eta_str = _format_duration(remaining_epochs * avg_ep_time)
                if improved:
                    status_tag = "*BEST*"
                elif int(s1_cfg.early_stop_patience) > 0:
                    status_tag = f"(pat {epochs_no_improve}/{int(s1_cfg.early_stop_patience)})"
                else:
                    status_tag = ""

                ep_line = (
                    f"[Fold {fold}] Ep {epoch + 1:02d}/{epochs:02d} | "
                    f"train={train_loss:.5f} (h={train_huber:.5f} s={train_ssim:.4f}) | "
                    f"val={val_loss:.5f} (h={val_metrics['loss_huber']:.5f} s={val_metrics['loss_ssim']:.4f}) | "
                    f"lr={cur_lr:.2e} | gnorm={mean_gn:.2f} | {throughput:.1f} d/s | "
                    f"vram={vram_gb:.2f}G | {ep_time:.1f}s | ETA {eta_str}"
                )
                if status_tag:
                    ep_line = f"{ep_line} {status_tag}"
                print(ep_line, flush=True)
                mlog.log_progress_line(ep_line)

                _save_last(epoch, epoch_completed=True, completed=is_done, early_stopped=early_stop)
                if early_stop:
                    print(
                        f"[Fold {fold}] Early stopping triggered at epoch {epoch + 1}/{epochs} "
                        f"(best_val={best_val_loss:.5f} @ ep {best_epoch + 1}).",
                        flush=True,
                    )
                    break

        total_wall_s = accumulated_wall_s + (time.monotonic() - run_start_t)
        vram_final = peak_vram_gb(dev)
        mlog.log_metrics(
            {
                "summary/best_val_loss": best_val_loss,
                "summary/best_epoch": float(best_epoch),
                "summary/peak_vram_gb": vram_final,
                "summary/wall_time_s": total_wall_s,
            }
        )

    mean_tp = float(np.mean([h["throughput_samples_s"] for h in history])) if history else 0.0
    summary = {
        "stage": "stage1_unet",
        "arch": exp_cfg.model.arch,
        "fold": int(fold),
        "inner_val_fold": int(inner_val_fold),
        "train_folds": list(train_folds),
        "seed": fold_seed,
        "smoke_test": bool(smoke_test),
        "completed": True,
        "epochs_run": len(history),
        "target_epochs": int(epochs),
        "global_step": int(global_step),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_metrics": best_val_metrics,
        "param_count": param_count,
        "peak_vram_gb": float(vram_final),
        "wall_time_s": float(total_wall_s),
        "mean_throughput_samples_s": mean_tp,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "feature_names": list(train_ds.channel_names),
        "history": history,
    }
    _atomic_write_json(summary_path, summary)
    print(
        f"Stage 1 U-Net fold {fold} {'(smoke) ' if smoke_test else ''}| "
        f"epochs={len(history)}/{epochs} | best_val={best_val_loss:.5f} @ ep {best_epoch + 1} | "
        f"tp={mean_tp:.1f} samples/s | peak_vram={vram_final:.2f} GB",
        flush=True,
    )
    return summary


@torch.no_grad()
def evaluate_stage1_unet_fold(
    exp_cfg: ExperimentConfig,
    fold: int,
    checkpoint_path: str | Path | None = None,
    out_stage1_dir: str | Path | None = None,
    smoke_test: bool = False,
    device: str | torch.device | None = None,
    max_days: int | None = None,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score Stage 1 U-Net zero-shot on locked outer `fold` stations and domain-wide 9 km / porosity."""
    bootstrap_environment()
    dev = get_device(device)
    cdir = exp_cfg.data.compiled_dir
    ddir = exp_cfg.data.downscale_dir

    ckpt_p = Path(checkpoint_path) if checkpoint_path is not None else (_stage1_ckpt_dir(exp_cfg, fold, smoke_test) / "best.pt")
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Stage 1 U-Net checkpoint not found for fold {fold}: {ckpt_p}")

    if out_stage1_dir is None:
        _, s1_out = _stage1_out_dirs(exp_cfg, smoke_test=smoke_test)
    else:
        s1_out = Path(out_stage1_dir)
    s1_out.mkdir(parents=True, exist_ok=True)

    ckpt = load_checkpoint(ckpt_p, map_location="cpu")
    model = build_stage1_model(exp_cfg, device=dev, compile_enabled=False, smoke_test=smoke_test)
    unwrap_model(model).load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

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

    day_to_rows: dict[int, np.ndarray] = {}
    if not df_k.empty:
        for t_val, grp_idx in df_k.groupby("time_idx").groups.items():
            day_to_rows[int(t_val)] = np.asarray(list(grp_idx), dtype=np.int64)
        rows_arr = df_k["row"].to_numpy(dtype=np.int64)
        cols_arr = df_k["col"].to_numpy(dtype=np.int64)
        delta_preds = np.full(len(df_k), np.nan, dtype=np.float32)
        theta_preds = np.full(len(df_k), np.nan, dtype=np.float32)
    else:
        rows_arr = np.empty(0, dtype=np.int64)
        cols_arr = np.empty(0, dtype=np.int64)
        delta_preds = np.empty(0, dtype=np.float32)
        theta_preds = np.empty(0, dtype=np.float32)

    block_folds_2d = block_majority_fold(
        ds.spatial_folds,
        ds.valid_land_mask,
        block_size=exp_cfg.data.block_size_9km,
        min_valid_frac=exp_cfg.data.min_valid_frac_9km,
        n_folds=exp_cfg.data.n_folds,
    )
    heldout_block_mask = block_folds_2d == int(fold)

    acc_9km_all = Streaming9kmAccumulator(
        block_size=exp_cfg.data.block_size_9km,
        min_valid_frac=exp_cfg.data.min_valid_frac_9km,
    )
    acc_9km_heldout = Streaming9kmAccumulator(
        block_size=exp_cfg.data.block_size_9km,
        min_valid_frac=exp_cfg.data.min_valid_frac_9km,
    )
    acc_por = StreamingPorosityAccumulator()

    use_amp = bool(exp_cfg.runtime.use_amp and dev.type == "cuda")
    use_cl = bool(exp_cfg.runtime.use_channels_last)
    rt_cfg = exp_cfg.runtime
    eval_t0 = time.monotonic()

    eval_bs = max(int(rt_cfg.micro_batch_size), 16) if dev.type == "cuda" else int(rt_cfg.micro_batch_size)
    eval_preproc = GPUInputPreprocessor(ds, device=dev)
    n_eval_batches = max(1, int(math.ceil(t_len / max(1, eval_bs))))
    use_eval_bar = bool(show_progress and sys.stderr.isatty())
    print(
        f"[Fold {fold}] Zero-shot evaluation on outer fold {fold} ({t_len:,} days, {len(df_k):,} station-days)...",
        flush=True,
    )

    with tqdm(
        total=n_eval_batches,
        desc=f"Fold {fold} [eval]",
        file=sys.stderr,
        leave=False,
        dynamic_ncols=True,
        disable=not use_eval_bar,
    ) as pbar:
        for batch in raw_threaded_batches(
            ds,
            np.arange(t_len, dtype=np.int32),
            batch_size=eval_bs,
            workers=int(rt_cfg.loader_threads),
            prefetch=int(rt_cfg.loader_prefetch),
            pin_memory=(dev.type == "cuda"),
            drop_last=False,
        ):
            gpu_batch = eval_preproc.transform(
                batch["dyn_raw"],
                batch["lst_raw"],
                use_channels_last=use_cl,
            )
            with amp_autocast(dev, enabled=use_amp):
                delta_hat = model(gpu_batch["x"])

            delta_np = delta_hat.squeeze(1).float().cpu().numpy()
            sm_np = gpu_batch["sm_surface"].squeeze(1).cpu().numpy()
            theta_np = sm_np + delta_np
            theta_masked = np.where(ds.valid_land_mask[None, :, :], theta_np, np.nan).astype(np.float32)

            acc_9km_all.update(theta_masked, sm_np, ds.valid_land_mask)
            acc_9km_heldout.update(theta_masked, sm_np, ds.valid_land_mask, block_filter=heldout_block_mask)
            acc_por.update(theta_masked, ds.theta_sat, ds.valid_land_mask)

            for b_i, d_t in enumerate(batch["day_idx"].tolist()):
                pos = day_to_rows.get(int(d_t))
                if pos is not None:
                    rr = rows_arr[pos]
                    cc = cols_arr[pos]
                    delta_preds[pos] = delta_np[b_i, rr, cc]
                    theta_preds[pos] = theta_np[b_i, rr, cc]
            pbar.update(1)

    if not df_k.empty and not np.isfinite(theta_preds).all():
        n_bad = int((~np.isfinite(theta_preds)).sum())
        raise ValueError(f"Found {n_bad} non-finite Stage 1 U-Net predictions on fold {fold} ground stations.")

    df_k["delta_pred"] = delta_preds
    df_k["pred"] = theta_preds

    atomic_write_parquet(df_k, s1_out / f"preds_fold_{int(fold)}.parquet")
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
        "param_count": int(unwrap_model(model).count_parameters()),
    }
    _atomic_write_json(s1_out / f"fold_{int(fold)}_eval_summary.json", eval_summary)
    print(
        f"[Fold {fold}] Zero-shot eval done in {eval_wall:.1f}s | obs={len(df_k):,} | "
        f"9km_R2={c9_all['r2_9km']:.4f} | porosity_viol={por_all['frac_total_violation']:.5f}",
        flush=True,
    )
    return df_k, eval_summary


def aggregate_stage1_unet_metrics(
    exp_cfg: ExperimentConfig,
    out_dir: str | Path,
    stage1_out_dir: str | Path,
    fold_train_summaries: dict[int, dict[str, Any]] | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Combine available Stage 1 U-Net fold predictions and write zero-shot 5-fold metrics + manifest."""
    odir = Path(out_dir)
    s1_out = Path(stage1_out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    s1_out.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(s1_out.glob("preds_fold_*.parquet"))
    if not pred_files:
        raise FileNotFoundError(f"No preds_fold_*.parquet files found under {s1_out}")

    df_all = pd.concat([pd.read_parquet(p) for p in pred_files], ignore_index=True)
    report = evaluate_predictions_table(df_all, pred_col="pred", obs_col="obs", coarse_col="smap")

    eval_files = sorted(s1_out.glob("fold_*_eval_summary.json"))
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
        consistency_by_fold = {
            f"fold_{k}": es["consistency_9km_all"] for k, es in sorted(eval_summaries.items())
        }
        heldout_by_fold = {
            f"fold_{k}": es["consistency_9km_heldout"] for k, es in sorted(eval_summaries.items())
        }
        por_by_fold = {
            f"fold_{k}": es["porosity_violations"] for k, es in sorted(eval_summaries.items())
        }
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
        _atomic_write_json(s1_out / "summary_9km_and_porosity.json", summary_extra)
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
            "stage": "stage1_unet_zero_shot",
            "smoke_test": bool(smoke_test),
            "folds_evaluated": sorted(eval_summaries.keys()),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
    )
    _atomic_write_json(s1_out / "run_manifest.json", manifest)
    atomic_write_parquet(df_all, odir / "stage1_unet_station_preds.parquet")
    _atomic_write_json(odir / "stage1_unet_5fold_metrics.json", report)
    return report


def run_stage1_unet(
    exp_cfg: ExperimentConfig,
    fold: int | None = None,
    smoke_test: bool = False,
    no_compile: bool = False,
    resume: bool = False,
    overwrite: bool = False,
    eval_only: bool = False,
    device: str | torch.device | None = None,
    enable_mlflow: bool = True,
    show_progress: bool = True,
    launch_mlflow_ui: bool = True,
    mlflow_port: int = 5000,
) -> dict[str, Any]:
    """Run Stage 1 U-Net pretraining and zero-shot ground evaluation for one or all outer folds."""
    bootstrap_environment()
    n_folds = int(exp_cfg.data.n_folds)
    if fold is not None and not (0 <= int(fold) < n_folds):
        raise ValueError(f"fold must be in [0, {n_folds - 1}], got {fold}")

    folds_to_run = [int(fold)] if fold is not None else list(range(n_folds))
    out_dir, stage1_out_dir = _stage1_out_dirs(exp_cfg, smoke_test=smoke_test)

    dev = get_device(device)
    mode_str = "smoke" if smoke_test else ("eval-only" if eval_only else "full")
    amp_str = "fp16" if (exp_cfg.runtime.use_amp and dev.type == "cuda") else "fp32"
    compile_str = str(bool(exp_cfg.runtime.use_compile and not no_compile and not smoke_test))
    mlflow_uri = f"sqlite:///{exp_cfg.data.mlflow_db.resolve().as_posix()}"
    print(
        f"=== Stage 1 U-Net ({exp_cfg.name}) | mode={mode_str} | folds={folds_to_run} | "
        f"dev={_device_label(dev)} | amp={amp_str} | channels_last={exp_cfg.runtime.use_channels_last} | "
        f"compile={compile_str} ===\n"
        f"MLflow DB       : {mlflow_uri}\n"
        f"Progress Log    : {exp_cfg.runtime.progress_log_path}",
        flush=True,
    )

    if launch_mlflow_ui and enable_mlflow and not eval_only:
        ui_info = ensure_mlflow_ui_running(exp_cfg.data.mlflow_db, port=mlflow_port)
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

    fold_train_summaries: dict[int, dict[str, Any]] = {}
    if not eval_only:
        for k in folds_to_run:
            fold_train_summaries[k] = train_stage1_unet_fold(
                exp_cfg=exp_cfg,
                fold=k,
                smoke_test=smoke_test,
                no_compile=no_compile,
                resume=resume,
                overwrite=overwrite,
                device=device,
                enable_mlflow=enable_mlflow,
                show_progress=show_progress,
                mlflow_port=mlflow_port,
            )

    max_eval_days = 32 if smoke_test else None
    for k in folds_to_run:
        evaluate_stage1_unet_fold(
            exp_cfg=exp_cfg,
            fold=k,
            out_stage1_dir=stage1_out_dir,
            smoke_test=smoke_test,
            device=device,
            max_days=max_eval_days,
            show_progress=show_progress,
        )

    report = aggregate_stage1_unet_metrics(
        exp_cfg=exp_cfg,
        out_dir=out_dir,
        stage1_out_dir=stage1_out_dir,
        fold_train_summaries=fold_train_summaries,
        smoke_test=smoke_test,
    )

    ov = report.get("overall", {})
    c9 = report.get("consistency_9km", {})
    print(
        f"Stage 1 U-Net zero-shot ({'smoke' if smoke_test else f'folds={folds_to_run}'}) -> "
        f"n={ov.get('n', 0):,} | ubRMSE={ov.get('ubrmse', float('nan')):.4f} | "
        f"RMSE={ov.get('rmse', float('nan')):.4f} | Bias={ov.get('bias', float('nan')):+.4f} | "
        f"R={ov.get('r', float('nan')):.4f} | 9km_R2={c9.get('r2_9km', float('nan')):.4f}",
        flush=True,
    )
    return report
