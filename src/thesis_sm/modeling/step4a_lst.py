"""Region-portable Step 4A Cloud-Gap LST Reconstruction (Rectified Flow U-Net).

Ports `notebooks/modeling/05_step4a_lst_reconstruction.ipynb` into a reusable,
config-driven module that works on any region bounding box and `(H, W)` grid
via dynamic `pad_multiple=16` padding/cropping.

Supports:
- Local RTX 3050 A 4 GB (`fp16` + activation checkpointing) and Colab L4 22.5 GB
  (`bf16`, larger batch size, no checkpointing) hardware profiles.
- Interrupt-safe 5-fold Rectified Flow training with EMA, MLflow SQLite tracking,
  and `/tmp/thesis_sm_progress.log` live status updates.
- Interrupt-safe full-map inference writing `Compiled/lst_recon_4a.dat`
  (`float32`, `(T, 5, H, W)`: `LST_Day`, `LST_Night`, `DTR`, `lst_uncertainty`,
  `lst_imputed_mask`) and `Compiled/scalers_4b.json` directly from `Compiled/`.
"""

from __future__ import annotations

import gc
import json
import math
import mmap
import os
import sys
import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thesis_sm.io_utils import open_dynamic_base_memmap, open_lst_4a_memmap, resolve_memmap_dtype
from thesis_sm.modeling.runtime import (
    EMA,
    MLflowRunLogger,
    amp_autocast,
    bootstrap_environment,
    detect_hardware_profile,
    ensure_mlflow_ui_running,
    get_available_ram_gb,
    get_device,
    load_checkpoint,
    maybe_compile_model,
    save_checkpoint_atomic,
    save_on_interrupt,
    seed_everything,
    unwrap_model,
)

bootstrap_environment()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter as _cpu_gauss
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset
from tqdm import tqdm

from thesis_sm.config import PipelineConfig

PROGRESS_LOG_PATH = Path("/tmp/thesis_sm_progress.log")
TIME_EMB_SCALE = 1000.0
DEFAULT_STEP4A_RECIPE = {
    "version": 5,
    "time_scale": TIME_EMB_SCALE,
    "vel_loss": "mse",
    "per_ch_res_norm": True,
    "tau_low": [0.25, 0.2],
    "lam_mean": 1.0,
}


# ---------------------------------------------------------------------------
# Hardware & Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Step4AHardwareProfile:
    """Step 4A-specific hardware profile (heavier 64-ch 4-level U-Net w/ bottleneck attn)."""

    name: str
    amp_dtype: str
    use_amp: bool
    use_grad_scaler: bool
    micro_batch_size: int
    grad_accum_steps: int
    eval_batch_size: int
    infer_batch_size: int
    use_ckpt: bool
    use_compile: bool
    loader_threads: int
    loader_prefetch: int = 4
    save_last_every_epochs: int = 1
    ram_resident: bool = False


def _is_crop_tiling_active(h: int, w: int, crop_size: int) -> bool:
    """Return True when spatial crop training + feathered tiled inference should activate."""
    cs = int(crop_size)
    if cs <= 0:
        return False
    return (int(h) * int(w)) > (cs * cs) and (int(h) > cs or int(w) > cs)


def resolve_step4a_hardware(
    override: str = "auto",
    batch_size: str | int = "auto",
    force_compile: bool | None = None,
    device: torch.device | None = None,
    grid_shape: tuple[int, int] | None = None,
    dataset_bytes: int = 0,
    crop_size: int = 0,
    vram_gb: float | None = None,
) -> Step4AHardwareProfile:
    """Resolve adaptive Step 4A precision, batch size, checkpointing, RAM residency, and thread counts."""
    dev = get_device(device)
    base = detect_hardware_profile(
        dataset_bytes=0,
        override=override,
        cuda_available=(dev.type == "cuda"),
    )
    name = base.name

    if name == "cpu":
        prof = Step4AHardwareProfile(
            name="cpu",
            amp_dtype="fp32",
            use_amp=False,
            use_grad_scaler=False,
            micro_batch_size=2,
            grad_accum_steps=2,
            eval_batch_size=4,
            infer_batch_size=4,
            use_ckpt=False,
            use_compile=False,
            loader_threads=2,
            loader_prefetch=2,
            save_last_every_epochs=1,
        )
    elif name == "rtx_4gb":
        prof = Step4AHardwareProfile(
            name="rtx_4gb",
            amp_dtype="fp16",
            use_amp=True,
            use_grad_scaler=True,
            micro_batch_size=4,
            grad_accum_steps=4,
            eval_batch_size=8,
            infer_batch_size=16,
            use_ckpt=True,
            use_compile=False,
            loader_threads=3,
            loader_prefetch=4,
            save_last_every_epochs=1,
        )
    elif name in ("gpu_12gb", "colab_t4"):
        prof = Step4AHardwareProfile(
            name=name,
            amp_dtype=base.amp_dtype,
            use_amp=True,
            use_grad_scaler=(base.amp_dtype == "fp16"),
            micro_batch_size=8,
            grad_accum_steps=2,
            eval_batch_size=16,
            infer_batch_size=24,
            use_ckpt=False,
            use_compile=False,
            loader_threads=4,
            loader_prefetch=4,
            save_last_every_epochs=2,
        )
    else:
        # colab_l4 (22.5 GB VRAM) / colab_a100_g4: eager bf16, large batches, no ckpt needed
        prof = Step4AHardwareProfile(
            name=name,
            amp_dtype="bf16",
            use_amp=True,
            use_grad_scaler=False,
            micro_batch_size=16,
            grad_accum_steps=1,
            eval_batch_size=24,
            infer_batch_size=32,
            use_ckpt=False,
            use_compile=False,
            loader_threads=6,
            loader_prefetch=4,
            save_last_every_epochs=5,
        )

    micro_bs = prof.micro_batch_size
    grad_accum = prof.grad_accum_steps
    eval_bs = prof.eval_batch_size
    infer_bs = prof.infer_batch_size
    use_ckpt = prof.use_ckpt

    if grid_shape is not None:
        gh, gw = int(grid_shape[0]), int(grid_shape[1])
        if _is_crop_tiling_active(gh, gw, crop_size) and prof.name != "cpu":
            eff_h, eff_w = min(gh, int(crop_size)), min(gw, int(crop_size))
            if str(batch_size).strip().lower() == "auto":
                if vram_gb is not None:
                    resolved_vram = float(vram_gb)
                elif dev.type == "cuda":
                    try:
                        resolved_vram = float(torch.cuda.get_device_properties(dev).total_memory) / (1024.0 ** 3)
                    except Exception:
                        resolved_vram = 12.0
                else:
                    resolved_vram = {
                        "rtx_4gb": 4.0,
                        "gpu_12gb": 12.0,
                        "colab_t4": 15.0,
                        "colab_l4": 22.5,
                        "colab_a100_g4": 40.0,
                    }.get(prof.name, 12.0)

                crop_area_scale = (eff_h * eff_w) / float(256 * 256)
                if resolved_vram < 8.0:
                    use_ckpt = True
                    micro_bs = max(2, min(8, int(4.0 / max(0.5, crop_area_scale))))
                    grad_accum = max(1, math.ceil(16 / micro_bs))
                    eval_bs = max(4, min(12, micro_bs * 2))
                    infer_bs = max(4, min(16, micro_bs * 2))
                else:
                    use_ckpt = False
                    usable_gb = max(2.0, resolved_vram * 0.55 - 1.2)
                    raw_bs = int(usable_gb / (0.38 * max(0.25, crop_area_scale)))
                    micro_bs = max(8, min(64, (raw_bs // 4) * 4))
                    grad_accum = max(1, math.ceil(16 / micro_bs))
                    eval_bs = max(16, min(96, ((micro_bs * 3 // 2) // 4) * 4))
                    infer_bs = max(16, min(96, ((micro_bs * 2) // 4) * 4))
        else:
            area_ratio = (gh * gw) / float(167 * 278)
            if area_ratio >= 4.0 and prof.name != "cpu":
                use_ckpt = True
            if str(batch_size).strip().lower() == "auto" and area_ratio > 1.25:
                target_eff_bs = prof.micro_batch_size * prof.grad_accum_steps
                eff_ratio = area_ratio / (2.5 if (use_ckpt and not prof.use_ckpt) else 1.0)
                micro_bs = max(1, min(prof.micro_batch_size, int(prof.micro_batch_size / eff_ratio)))
                grad_accum = max(1, math.ceil(target_eff_bs / micro_bs))
            if area_ratio > 1.0:
                eval_bs = max(1, min(prof.eval_batch_size, int(prof.eval_batch_size / max(1.0, area_ratio))))
                infer_bs = max(1, min(prof.infer_batch_size, int(prof.infer_batch_size / max(1.0, area_ratio))))

    if str(batch_size).strip().lower() != "auto":
        micro_bs = max(1, int(batch_size))
        grad_accum = max(1, math.ceil(16 / micro_bs))

    ram_resident = False
    if dataset_bytes > 0:
        avail_gb = get_available_ram_gb()
        need_gb = float(dataset_bytes) / (1024.0 ** 3)
        ram_resident = avail_gb >= (1.6 * need_gb + 6.0)

    use_compile = prof.use_compile if force_compile is None else bool(force_compile)
    if dev.type != "cuda":
        use_compile = False

    return Step4AHardwareProfile(
        name=prof.name,
        amp_dtype=prof.amp_dtype,
        use_amp=prof.use_amp and (dev.type == "cuda"),
        use_grad_scaler=prof.use_grad_scaler and (dev.type == "cuda"),
        micro_batch_size=micro_bs,
        grad_accum_steps=grad_accum,
        eval_batch_size=eval_bs,
        infer_batch_size=infer_bs,
        use_ckpt=use_ckpt,
        use_compile=use_compile,
        loader_threads=prof.loader_threads,
        loader_prefetch=prof.loader_prefetch,
        save_last_every_epochs=prof.save_last_every_epochs,
        ram_resident=ram_resident,
    )


@dataclass
class Step4ATrainConfig:
    """Hyperparameters and execution controls for Step 4A training & inference."""

    folds: tuple[int, ...] = (0, 1, 2, 3, 4)
    epochs: int = 35
    batch_size: str | int = "auto"
    hardware: str = "auto"
    base_ch: int = 64
    pad_multiple: int = 16
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    ema_decay: float = 0.998
    grad_clip: float = 1.0
    save_every_steps: int = 200
    val_every_epochs: int = 1
    ens_val_every: int = 6
    lr_plateau_patience: int = 2
    early_stop_patience: int = 8
    early_stop_min_delta: float = 0.005
    min_epochs: int = 15
    hard_stop_epochs: int = 12
    tau_low_frac: float = 0.25
    tau_low_max: float = 0.2
    lambda_mean: float = 1.0
    mean_draws: int = 2
    point_estimate: str = "auto"
    n_unc_samples: int = 4
    unc_steps: int = 3
    rf_infer_steps: int = 4
    n_ensemble: int = 6
    n_val_ensemble: int = 3
    vel_loss: str = "mse"
    block_days: int = 16
    crop_size: int = 256
    tile_overlap: int = 64
    crops_per_day: int = 2
    max_val_days: int | None = None
    auto_large_grid_tuning: bool = True
    seed: int = 42
    smoke_test: bool = False
    infer_only: bool = False
    run_inference: bool = True
    use_fold_ensemble: bool = True
    enable_mlflow: bool = True
    start_mlflow_ui: bool = True
    mlflow_port: int = 5000
    force_compile: bool | None = None
    ckpt_dir: Path | None = None
    output_dir: Path | None = None
    device: str | None = None
    progress_log_path: Path = PROGRESS_LOG_PATH


# ---------------------------------------------------------------------------
# Architecture (Dynamic pad_multiple=16 Residual Attention Flow U-Net)
# ---------------------------------------------------------------------------

def compute_pad_tuple(h: int, w: int, pad_multiple: int = 16) -> tuple[int, int, int, int]:
    """Return `(pad_left, pad_right, pad_top, pad_bot)` to pad `(h, w)` to a multiple of `pad_multiple`."""
    m = max(1, int(pad_multiple))
    pad_h = (m - (h % m)) % m
    pad_w = (m - (w % m)) % m
    pad_top = pad_h // 2
    pad_bot = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    return (pad_left, pad_right, pad_top, pad_bot)


def _safe_group_count(channels: int, target_groups: int) -> int:
    g = min(int(target_groups), int(channels))
    while g > 1 and (channels % g) != 0:
        g -= 1
    return max(1, g)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int, scale: float = TIME_EMB_SCALE) -> None:
        super().__init__()
        self.dim = int(dim)
        self.scale = float(scale)
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half, 1))
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(self.dim, self.dim * 4), nn.SiLU(), nn.Linear(self.dim * 4, self.dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t[:, None].float() * self.scale * self.freqs[None, :]
        return self.mlp(torch.cat([torch.sin(args), torch.cos(args)], dim=-1))


class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, time_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_safe_group_count(in_c, groups), in_c)
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_c * 2)
        self.norm2 = nn.GroupNorm(_safe_group_count(out_c, groups), out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x), inplace=True))
        scale, shift = self.time_proj(F.silu(t_emb)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h, inplace=True))
        return h + self.skip(x)


class BottleneckSelfAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8) -> None:
        super().__init__()
        heads = _safe_group_count(channels, num_heads)
        self.norm = nn.GroupNorm(_safe_group_count(channels, 16), channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_in = self.norm(x).reshape(b, c, h * w).transpose(1, 2)
        out, _ = self.attn(x_in, x_in, x_in, need_weights=False)
        return x + out.transpose(1, 2).reshape(b, c, h, w)


class ResidualFlowUNet(nn.Module):
    """4-level Residual Attention U-Net with dynamic `pad_multiple=16` padding/cropping."""

    def __init__(
        self,
        cond_ch: int = 48,
        target_ch: int = 2,
        base_ch: int = 64,
        use_ckpt: bool = True,
        pad_multiple: int = 16,
        time_emb_scale: float = TIME_EMB_SCALE,
    ) -> None:
        super().__init__()
        self.cond_ch = int(cond_ch)
        self.target_ch = int(target_ch)
        self.base_ch = int(base_ch)
        self.use_ckpt = bool(use_ckpt)
        self.pad_multiple = int(pad_multiple)

        time_dim = self.base_ch * 4
        self.time_emb = SinusoidalTimeEmb(time_dim, scale=time_emb_scale)
        self.stem = nn.Conv2d(self.cond_ch + self.target_ch, self.base_ch, 3, padding=1)

        self.enc1 = ResBlock(self.base_ch, self.base_ch, time_dim)
        self.down1 = nn.Conv2d(self.base_ch, self.base_ch * 2, 3, stride=2, padding=1)
        self.enc2 = ResBlock(self.base_ch * 2, self.base_ch * 2, time_dim)
        self.down2 = nn.Conv2d(self.base_ch * 2, self.base_ch * 4, 3, stride=2, padding=1)
        self.enc3 = ResBlock(self.base_ch * 4, self.base_ch * 4, time_dim)
        self.down3 = nn.Conv2d(self.base_ch * 4, self.base_ch * 8, 3, stride=2, padding=1)

        self.mid1 = ResBlock(self.base_ch * 8, self.base_ch * 8, time_dim)
        self.mid_attn = BottleneckSelfAttention(self.base_ch * 8, num_heads=8)
        self.mid2 = ResBlock(self.base_ch * 8, self.base_ch * 8, time_dim)

        self.up3 = nn.Conv2d(self.base_ch * 8, self.base_ch * 4, 3, padding=1)
        self.dec3 = ResBlock(self.base_ch * 8, self.base_ch * 4, time_dim)
        self.up2 = nn.Conv2d(self.base_ch * 4, self.base_ch * 2, 3, padding=1)
        self.dec2 = ResBlock(self.base_ch * 4, self.base_ch * 2, time_dim)
        self.up1 = nn.Conv2d(self.base_ch * 2, self.base_ch, 3, padding=1)
        self.dec1 = ResBlock(self.base_ch * 2, self.base_ch, time_dim)

        self.out_norm = nn.GroupNorm(_safe_group_count(self.base_ch, 8), self.base_ch)
        self.out_conv = nn.Conv2d(self.base_ch, self.target_ch, 3, padding=1)

    def _run(self, fn: Any, *args: Any) -> torch.Tensor:
        if self.use_ckpt and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, x_tau: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x_tau.shape
        pad_left, pad_right, pad_top, pad_bot = compute_pad_tuple(h, w, self.pad_multiple)
        x_cat = torch.cat([x_tau, cond], dim=1)
        if pad_left or pad_right or pad_top or pad_bot:
            pad_mode = "reflect" if (h > max(pad_top, pad_bot) and w > max(pad_left, pad_right)) else "replicate"
            x_in = F.pad(x_cat, (pad_left, pad_right, pad_top, pad_bot), mode=pad_mode)
        else:
            x_in = x_cat

        t_emb = self.time_emb(tau)
        h0 = self.stem(x_in)
        e1 = self._run(self.enc1, h0, t_emb)
        e2 = self._run(self.enc2, self.down1(e1), t_emb)
        e3 = self._run(self.enc3, self.down2(e2), t_emb)

        m = self._run(self.mid1, self.down3(e3), t_emb)
        m = self._run(self.mid_attn, m)
        m = self._run(self.mid2, m, t_emb)

        d3 = self.up3(F.interpolate(m, scale_factor=2, mode="bilinear", align_corners=False))
        d3 = self._run(self.dec3, torch.cat([d3, e3], dim=1), t_emb)
        d2 = self.up2(F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False))
        d2 = self._run(self.dec2, torch.cat([d2, e2], dim=1), t_emb)
        d1 = self.up1(F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False))
        d1 = self._run(self.dec1, torch.cat([d1, e1], dim=1), t_emb)

        out = self.out_conv(F.silu(self.out_norm(d1), inplace=True))
        if pad_left or pad_right or pad_top or pad_bot:
            h_end = out.shape[2] - pad_bot if pad_bot > 0 else out.shape[2]
            w_end = out.shape[3] - pad_right if pad_right > 0 else out.shape[3]
            out = out[:, :, pad_top:h_end, pad_left:w_end]
        return out


# ---------------------------------------------------------------------------
# Context, Cloud-Mask Pool, Residual Stats, Dataset & GPU Conditioning
# ---------------------------------------------------------------------------

def compute_masked_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    if mask is not None:
        m = mask > 0.5
        p, y = pred[m], target[m]
    else:
        p, y = pred.ravel(), target.ravel()
    valid = np.isfinite(p) & np.isfinite(y)
    p, y = p[valid], y[valid]
    if p.size == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "r2": float("nan")}
    err = p - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / max(ss_tot, 1e-12))
    return {"rmse": rmse, "mae": mae, "bias": bias, "r2": r2}


def _smooth_res_cpu(res: np.ndarray, valid: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    num = _cpu_gauss(np.where(valid, res, 0.0).astype(np.float32), sigma, mode="constant", truncate=3.0)
    den = _cpu_gauss(valid.astype(np.float32), sigma, mode="constant", truncate=3.0)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0).astype(np.float32)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _madvise_dontneed(mm: np.memmap | np.ndarray | None, d0: int, d1: int) -> None:
    """Advise the OS kernel to drop page-cache pages for `[d0, d1)` of a read-only memmap."""
    if mm is None or d1 <= d0 or not isinstance(mm, np.memmap) or not hasattr(mmap, "MADV_DONTNEED"):
        return
    raw_mmap = getattr(mm, "_mmap", None)
    if raw_mmap is None or not hasattr(raw_mmap, "madvise"):
        return
    try:
        page_sz = int(os.sysconf("SC_PAGE_SIZE"))
        row_bytes = int(mm.strides[0])
        byte_start = int(d0) * row_bytes
        byte_end = int(d1) * row_bytes
        aligned_start = (byte_start // page_sz) * page_sz
        aligned_len = byte_end - aligned_start
        if aligned_len > 0:
            raw_mmap.madvise(mmap.MADV_DONTNEED, aligned_start, aligned_len)
    except (OSError, ValueError, AttributeError):
        pass


class Step4AContext:
    """Loaded read-only Compiled/ metadata, masks, cloud-mask pool, and fold stats."""

    def __init__(
        self,
        compiled_dir: Path,
        output_dir: Path,
        ram_resident: bool = False,
        chunk_t: int = 256,
    ) -> None:
        self.compiled_dir = Path(compiled_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        with (self.compiled_dir / "metadata.json").open("r", encoding="utf-8") as f:
            self.meta: dict[str, Any] = json.load(f)
        with (self.compiled_dir / "scalers_4a.json").open("r", encoding="utf-8") as f:
            self.scalers_4a: dict[str, Any] = json.load(f)

        self.t_len = int(self.meta["n_days"])
        self.h, self.w = int(self.meta["grid_shape"][0]), int(self.meta["grid_shape"][1])
        self.n_folds = int(self.meta.get("n_folds", len(self.scalers_4a)))

        self.static_all = np.load(self.compiled_dir / "static_1km.npy")
        self.folds = np.load(self.compiled_dir / "spatial_folds.npy")
        self.dyn_names: list[str] = list(self.meta["dynamic_base_names"])
        self.static_names: list[str] = list(self.meta["static_names"])
        self.step_4a_dyn: list[str] = list(self.meta["step_4a_dyn"])
        self.step_4a_static: list[str] = list(self.meta["step_4a_static"])
        self.lst_4a_names: list[str] = list(self.meta["lst_recon_4a_names"])
        self.log1p_set: set[str] = set(self.meta.get("log1p_channels", []))
        self.log_static_set: set[str] = set(self.meta.get("log_static_channels", []))

        self.water_mask = self.static_all[self.static_names.index("water_mask_1km")] > 0
        self.land_mask = ~self.water_mask
        self.dyn_idx = [self.dyn_names.index(n) for n in self.step_4a_dyn]
        self.static_idx = [self.static_names.index(n) for n in self.step_4a_static]

        self.idx_skt = self.dyn_names.index("skin_temperature")
        self.idx_day = self.dyn_names.index("LST_Day_1km")
        self.idx_night = self.dyn_names.index("LST_Night_1km")
        self.c_skt_pos = self.step_4a_dyn.index("skin_temperature")
        self.c_day_pos = self.step_4a_dyn.index("LST_Day_1km")
        self.c_night_pos = self.step_4a_dyn.index("LST_Night_1km")
        self.c_mask_pos = self.step_4a_dyn.index("lst_imputed_mask")

        # 3-day window + static + 2 valid masks + 2 obs_res + 2 sm_res + 4 neighbor residuals
        self.cond_ch = 3 * len(self.step_4a_dyn) + len(self.step_4a_static) + 10

        self.dyn_mm_ro = open_dynamic_base_memmap(self.compiled_dir, self.meta, mode="r")

        # Unit sanity check between ERA5 skin_temperature and MODIS LST
        stride = max(1, self.t_len // 40)
        skt_sample = self.dyn_mm_ro[::stride, self.idx_skt][:, self.land_mask]
        day_sample = self.dyn_mm_ro[::stride, self.idx_day][:, self.land_mask]
        if np.isfinite(skt_sample).any() and np.isfinite(day_sample).any():
            diff = abs(float(np.nanmedian(skt_sample)) - float(np.nanmedian(day_sample)))
            if diff >= 40.0:
                raise RuntimeError(
                    f"Unit mismatch between skin_temperature and MODIS LST_Day_1km (median diff={diff:.2f})."
                )

        # Precompute NaN (cloud) masks in a single chunked sequential pass (optionally caching step_4a_dyn in RAM)
        n_land = max(1, int(self.land_mask.sum()))
        self.day_nan = np.zeros((self.t_len, self.h, self.w), dtype=bool)
        self.night_nan = np.zeros((self.t_len, self.h, self.w), dtype=bool)
        self.ram_resident = bool(ram_resident)
        self.dyn_4a_ram: np.ndarray | None = (
            np.empty((self.t_len, len(self.step_4a_dyn), self.h, self.w), dtype=self.dyn_mm_ro.dtype)
            if self.ram_resident
            else None
        )
        frac_day = np.zeros(self.t_len, dtype=np.float32)
        frac_night = np.zeros(self.t_len, dtype=np.float32)
        step_t = max(1, int(chunk_t))
        for t0 in range(0, self.t_len, step_t):
            t1 = min(self.t_len, t0 + step_t)
            if self.dyn_4a_ram is not None:
                sub = np.asarray(self.dyn_mm_ro[t0:t1, self.dyn_idx])
                self.dyn_4a_ram[t0:t1] = sub
                dn = np.isnan(sub[:, self.c_day_pos])
                nn_ = np.isnan(sub[:, self.c_night_pos])
            else:
                dn = np.isnan(self.dyn_mm_ro[t0:t1, self.idx_day])
                nn_ = np.isnan(self.dyn_mm_ro[t0:t1, self.idx_night])
            self.day_nan[t0:t1] = dn
            self.night_nan[t0:t1] = nn_
            frac_day[t0:t1] = (dn & self.land_mask[None]).sum(axis=(1, 2)) / float(n_land)
            frac_night[t0:t1] = (nn_ & self.land_mask[None]).sum(axis=(1, 2)) / float(n_land)
            _madvise_dontneed(self.dyn_mm_ro, t0, t1)

        if self.dyn_4a_ram is not None:
            self.dyn_4a_ram.flags.writeable = False

        cloud_days_day = np.flatnonzero((frac_day >= 0.15) & (frac_day <= 0.85)).astype(np.int32)
        cloud_days_night = np.flatnonzero((frac_night >= 0.15) & (frac_night <= 0.85)).astype(np.int32)
        if cloud_days_day.size == 0:
            cloud_days_day = np.flatnonzero((frac_day > 0.0) & (frac_day < 1.0)).astype(np.int32)
        if cloud_days_night.size == 0:
            cloud_days_night = np.flatnonzero((frac_night > 0.0) & (frac_night < 1.0)).astype(np.int32)
        clear_days_train = np.flatnonzero((frac_day < 0.75) | (frac_night < 0.75)).astype(np.int32)
        if clear_days_train.size == 0:
            clear_days_train = np.arange(self.t_len, dtype=np.int32)

        self.cloud_days_day = cloud_days_day
        self.cloud_days_night = cloud_days_night
        self.train_days = clear_days_train
        self._res_stats_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def get_residual_stats(self, val_fold: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute fold-strict per-channel (mean, std) for `[LST_Day - skt, LST_Night - skt]`."""
        if val_fold in self._res_stats_cache:
            return self._res_stats_cache[val_fold]
        cache_file = self.output_dir / f"res_stats_fold_{val_fold}.json"
        if cache_file.exists():
            with cache_file.open("r", encoding="utf-8") as f:
                d = json.load(f)
            out = (np.asarray(d["mean"], dtype=np.float32), np.asarray(d["std"], dtype=np.float32))
            self._res_stats_cache[val_fold] = out
            return out

        train_sp = (self.folds >= 0) & (self.folds != val_fold)
        stride = 4 if len(self.train_days) >= 40 else 1
        sample_days = self.train_days[::stride]
        d_n = 0
        d_sum = 0.0
        d_sq = 0.0
        n_n = 0
        n_sum = 0.0
        n_sq = 0.0
        src = self.dyn_4a_ram if self.dyn_4a_ram is not None else self.dyn_mm_ro
        i_skt = self.c_skt_pos if self.dyn_4a_ram is not None else self.idx_skt
        i_day = self.c_day_pos if self.dyn_4a_ram is not None else self.idx_day
        i_ngt = self.c_night_pos if self.dyn_4a_ram is not None else self.idx_night

        for k0 in range(0, len(sample_days), 128):
            idx_k = sample_days[k0 : k0 + 128]
            skt = np.asarray(src[idx_k, i_skt], dtype=np.float32)
            day = np.asarray(src[idx_k, i_day], dtype=np.float32)
            night = np.asarray(src[idx_k, i_ngt], dtype=np.float32)
            vd = train_sp[None] & np.isfinite(day) & np.isfinite(skt)
            vn = train_sp[None] & np.isfinite(night) & np.isfinite(skt)
            if vd.any():
                vals = (day[vd] - skt[vd]).astype(np.float64)
                d_n += vals.size
                d_sum += float(vals.sum())
                d_sq += float(np.dot(vals, vals))
            if vn.any():
                vals = (night[vn] - skt[vn]).astype(np.float64)
                n_n += vals.size
                n_sum += float(vals.sum())
                n_sq += float(np.dot(vals, vals))

        d_mean = (d_sum / d_n) if d_n > 0 else 0.0
        d_std = max(math.sqrt(max((d_sq / d_n) - d_mean ** 2, 0.0)), 1e-3) if d_n > 0 else 1.0
        n_mean = (n_sum / n_n) if n_n > 0 else 0.0
        n_std = max(math.sqrt(max((n_sq / n_n) - n_mean ** 2, 0.0)), 1e-3) if n_n > 0 else 1.0

        res_mean = np.array([d_mean, n_mean], dtype=np.float32)
        res_std = np.array([d_std, n_std], dtype=np.float32)
        _atomic_write_json(cache_file, {"mean": res_mean.tolist(), "std": res_std.tolist()})
        self._res_stats_cache[val_fold] = (res_mean, res_std)
        return res_mean, res_std

    def build_fold_arrays(self, val_fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sc = self.scalers_4a[f"fold_{val_fold}"]
        dyn_mean = np.array(
            [0.0 if n == "lst_imputed_mask" else float(sc[n]["mean"]) for n in self.step_4a_dyn],
            dtype=np.float32,
        )
        dyn_std = np.array(
            [1.0 if n == "lst_imputed_mask" else max(float(sc[n]["std"]), 1e-6) for n in self.step_4a_dyn],
            dtype=np.float32,
        )
        dyn_log1p = np.array([n in self.log1p_set for n in self.step_4a_dyn], dtype=bool)

        static_sub = self.static_all[self.static_idx].copy().astype(np.float32)
        for i, n in enumerate(self.step_4a_static):
            arr = static_sub[i]
            if n in self.log_static_set:
                arr = np.log(np.clip(arr, 1e-6, None))
            arr = (arr - float(sc[n]["mean"])) / max(float(sc[n]["std"]), 1e-6)
            arr = np.where(np.isfinite(arr) & self.land_mask, arr, 0.0)
            static_sub[i] = arr
        return dyn_mean, dyn_std, dyn_log1p, static_sub.astype(np.float32)

    def make_day_split(
        self,
        val_fold: int,
        block_days: int = 16,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Blocked temporal split; drops train days whose +-1 day window touches a val day."""
        n_total = len(self.train_days)
        if n_total < 4:
            return self.train_days.copy(), self.train_days.copy(), self.train_days.copy()

        eff_block = int(block_days) if n_total >= 4 * block_days else max(1, n_total // 4)
        rng = np.random.default_rng(int(seed) + int(val_fold))
        blk = self.train_days // eff_block
        uniq_blks = np.unique(blk)
        n_val_target = min(max(200 if n_total >= 600 else 1, int(0.15 * n_total)), max(1, n_total - 2))

        val_blocks: list[int] = []
        n_got = 0
        for b in rng.permutation(uniq_blks):
            if n_got >= n_val_target:
                break
            if len(val_blocks) + 1 >= len(uniq_blks):
                break
            val_blocks.append(int(b))
            n_got += int((blk == b).sum())

        is_val = np.isin(blk, val_blocks)
        val_days = np.sort(self.train_days[is_val])
        tr_days = self.train_days[~is_val]
        tr_clean = np.sort(tr_days[~(np.isin(tr_days - 1, val_days) | np.isin(tr_days + 1, val_days))])
        if len(tr_clean) > 0:
            tr_days = tr_clean
        else:
            tr_days = np.sort(tr_days)
        val_sub = val_days[np.unique(np.linspace(0, len(val_days) - 1, min(120, len(val_days))).astype(int))]
        return tr_days, val_days, val_sub

    def close(self) -> None:
        del self.dyn_mm_ro
        if getattr(self, "dyn_4a_ram", None) is not None:
            del self.dyn_4a_ram
            self.dyn_4a_ram = None
        gc.collect()


class LST3DayDataset(Dataset):
    """3-day lazy-memmap dataset with deterministic/per-epoch synthetic cloud masking."""

    def __init__(
        self,
        ctx: Step4AContext,
        day_indices: Sequence[int] | np.ndarray,
        val_fold: int,
        mode: str = "train",
        seed: int = 42,
        raw_infer: bool = False,
        gpu_cond: bool = False,
        crop_size: int = 0,
        crops_per_day: int = 1,
    ) -> None:
        self.ctx = ctx
        self.day_indices = np.asarray(day_indices, dtype=np.int32)
        self.val_fold = int(val_fold)
        self.mode = mode
        self.seed = int(seed)
        self.epoch = 0
        self.raw_infer = bool(raw_infer)
        self.gpu_cond = bool(gpu_cond)
        self.crop_active = (mode == "train") and bool(gpu_cond) and _is_crop_tiling_active(ctx.h, ctx.w, crop_size)
        self.crop_h = min(ctx.h, int(crop_size)) if self.crop_active else ctx.h
        self.crop_w = min(ctx.w, int(crop_size)) if self.crop_active else ctx.w
        self.crops_per_day = max(1, int(crops_per_day)) if self.crop_active else 1
        self.dyn_mean, self.dyn_std, self.dyn_log1p, self.static_norm = ctx.build_fold_arrays(self.val_fold)
        self.res_mean, self.res_std = ctx.get_residual_stats(self.val_fold)
        self.log_idx = np.flatnonzero(self.dyn_log1p)
        self.fold_land_mask = (
            (ctx.folds == self.val_fold) if mode == "val" else ((ctx.folds >= 0) & (ctx.folds != self.val_fold))
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return int(len(self.day_indices) * self.crops_per_day)

    def _sample_cloud_mask(self, rng: np.random.Generator, is_day: bool) -> np.ndarray:
        ctx = self.ctx
        pool = ctx.cloud_days_day if is_day else ctx.cloud_days_night
        if len(pool) > 0:
            t_m = int(pool[rng.integers(0, len(pool))])
            return (ctx.day_nan[t_m] if is_day else ctx.night_nan[t_m]) & ctx.land_mask
        # Fallback for synthetic datasets with 0% real clouds: random rectangular patch
        mask = np.zeros((ctx.h, ctx.w), dtype=bool)
        rh = max(1, ctx.h // 3)
        rw = max(1, ctx.w // 3)
        r0 = int(rng.integers(0, max(1, ctx.h - rh + 1)))
        c0 = int(rng.integers(0, max(1, ctx.w - rw + 1)))
        mask[r0 : r0 + rh, c0 : c0 + rw] = True
        return mask & ctx.land_mask

    def _read_window_raw(self, t: int) -> np.ndarray:
        ctx = self.ctx
        if ctx.dyn_4a_ram is not None:
            t_win = [max(0, t - 1), t, min(ctx.t_len - 1, t + 1)]
            return np.ascontiguousarray(ctx.dyn_4a_ram[t_win])
        mm = ctx.dyn_mm_ro
        if 0 < t < ctx.t_len - 1:
            return np.ascontiguousarray(mm[t - 1 : t + 2, ctx.dyn_idx])
        t_win = [max(0, t - 1), t, min(ctx.t_len - 1, t + 1)]
        return np.ascontiguousarray(np.stack([mm[ti, ctx.dyn_idx] for ti in t_win], axis=0))

    def _read_window_raw_crop(self, t: int, r0: int, c0: int, ch: int, cw: int) -> np.ndarray:
        ctx = self.ctx
        r1, c1 = r0 + ch, c0 + cw
        if ctx.dyn_4a_ram is not None:
            t_win = [max(0, t - 1), t, min(ctx.t_len - 1, t + 1)]
            return np.ascontiguousarray(ctx.dyn_4a_ram[t_win, :, r0:r1, c0:c1])
        mm = ctx.dyn_mm_ro
        if 0 < t < ctx.t_len - 1:
            return np.ascontiguousarray(mm[t - 1 : t + 2, ctx.dyn_idx, r0:r1, c0:c1])
        t_win = [max(0, t - 1), t, min(ctx.t_len - 1, t + 1)]
        return np.ascontiguousarray(np.stack([mm[ti, ctx.dyn_idx, r0:r1, c0:c1] for ti in t_win], axis=0))

    def _sample_crop_window(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int, int]:
        ctx = self.ctx
        m_d = self._sample_cloud_mask(rng, is_day=True)
        m_n = self._sample_cloud_mask(rng, is_day=False)
        max_r0 = max(0, ctx.h - self.crop_h)
        max_c0 = max(0, ctx.w - self.crop_w)
        best_r0, best_c0, best_score = 0, 0, -1
        valid_cloud_land = (m_d | m_n) & self.fold_land_mask
        for _ in range(4):
            r0 = int(rng.integers(0, max_r0 + 1)) if max_r0 > 0 else 0
            c0 = int(rng.integers(0, max_c0 + 1)) if max_c0 > 0 else 0
            score = int(valid_cloud_land[r0 : r0 + self.crop_h, c0 : c0 + self.crop_w].sum())
            if score > best_score:
                best_r0, best_c0, best_score = r0, c0, score
            if score >= 64:
                break
        return m_d, m_n, best_r0, best_c0

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        ctx = self.ctx
        if self.crop_active and self.gpu_cond:
            day_pos = int(idx) // self.crops_per_day
            crop_k = int(idx) % self.crops_per_day
            t = int(self.day_indices[day_pos])
            rng = np.random.default_rng([self.seed, self.val_fold, self.epoch, t, crop_k])
            m_d, m_n, r0, c0 = self._sample_crop_window(rng)
            win_native = self._read_window_raw_crop(t, r0, c0, self.crop_h, self.crop_w)
            cloud_crop = np.stack(
                [m_d[r0 : r0 + self.crop_h, c0 : c0 + self.crop_w], m_n[r0 : r0 + self.crop_h, c0 : c0 + self.crop_w]],
                axis=0,
            )
            return (
                torch.from_numpy(win_native),
                torch.from_numpy(np.ascontiguousarray(cloud_crop)),
                torch.tensor([r0, c0], dtype=torch.int64),
            )

        t = int(self.day_indices[idx])
        win_native = self._read_window_raw(t)

        if self.gpu_cond and self.mode in ("train", "val"):
            if self.mode == "train":
                rng = np.random.default_rng([self.seed, self.val_fold, self.epoch, t])
            else:
                rng = np.random.default_rng([self.seed, self.val_fold, 7919, t])
            m_d = self._sample_cloud_mask(rng, is_day=True)
            m_n = self._sample_cloud_mask(rng, is_day=False)
            cloud_mask = np.stack([m_d, m_n], axis=0)
            return torch.from_numpy(win_native), torch.from_numpy(cloud_mask)

        win_raw = win_native.astype(np.float32, copy=True)
        skt_t = win_raw[1, ctx.c_skt_pos]
        day_t = win_raw[1, ctx.c_day_pos]
        night_t = win_raw[1, ctx.c_night_pos]

        valid_day = np.isfinite(day_t) & np.isfinite(skt_t) & ctx.land_mask
        valid_night = np.isfinite(night_t) & np.isfinite(skt_t) & ctx.land_mask

        if self.mode == "infer" and self.raw_infer:
            obs_lst = np.stack([day_t, night_t, skt_t], axis=0).astype(np.float32)
            obs_valid = np.stack([valid_day, valid_night], axis=0)
            return torch.from_numpy(win_raw), torch.from_numpy(obs_lst), torch.from_numpy(obs_valid)

        res_day = np.where(valid_day, (day_t - skt_t - self.res_mean[0]) / self.res_std[0], 0.0).astype(np.float32)
        res_night = np.where(valid_night, (night_t - skt_t - self.res_mean[1]) / self.res_std[1], 0.0).astype(
            np.float32
        )

        nb_res_list: list[np.ndarray] = []
        for w_i in (0, 2):
            s_w = win_raw[w_i, ctx.c_skt_pos]
            for pos, ch_i in ((ctx.c_day_pos, 0), (ctx.c_night_pos, 1)):
                v_w = np.isfinite(win_raw[w_i, pos]) & np.isfinite(s_w) & ctx.land_mask
                nb_res_list.append(
                    np.where(v_w, (win_raw[w_i, pos] - s_w - self.res_mean[ch_i]) / self.res_std[ch_i], 0.0).astype(
                        np.float32
                    )
                )
        nb_res = np.stack(nb_res_list, axis=0)  # (4, H, W)

        if self.log_idx.size:
            win_raw[:, self.log_idx] = np.log1p(np.clip(win_raw[:, self.log_idx], 0.0, None))
        win_raw -= self.dyn_mean[None, :, None, None]
        win_raw /= self.dyn_std[None, :, None, None]
        win_norm = np.where(np.isfinite(win_raw) & ctx.land_mask[None, None, :, :], win_raw, 0.0).astype(np.float32)

        if self.mode in ("train", "val"):
            if self.mode == "train":
                rng = np.random.default_rng([self.seed, self.val_fold, self.epoch, t])
            else:
                rng = np.random.default_rng([self.seed, self.val_fold, 7919, t])
            m_d = self._sample_cloud_mask(rng, is_day=True)
            m_n = self._sample_cloud_mask(rng, is_day=False)

            eval_day = valid_day & m_d & self.fold_land_mask
            eval_night = valid_night & m_n & self.fold_land_mask
            cond_day = valid_day & (~m_d)
            cond_night = valid_night & (~m_n)

            win_norm[1, ctx.c_day_pos] = np.where(cond_day, win_norm[1, ctx.c_day_pos], 0.0)
            win_norm[1, ctx.c_night_pos] = np.where(cond_night, win_norm[1, ctx.c_night_pos], 0.0)
            win_norm[1, ctx.c_mask_pos] = (~(cond_day & cond_night) & ctx.land_mask).astype(np.float32)

            obs_d = np.where(cond_day, res_day, 0.0).astype(np.float32)
            obs_n = np.where(cond_night, res_night, 0.0).astype(np.float32)
            sm_d = _smooth_res_cpu(res_day, cond_day, 6.0)
            sm_n = _smooth_res_cpu(res_night, cond_night, 6.0)
            cond = np.concatenate(
                [
                    win_norm.reshape(-1, ctx.h, ctx.w),
                    self.static_norm,
                    cond_day[None].astype(np.float32),
                    cond_night[None].astype(np.float32),
                    obs_d[None],
                    obs_n[None],
                    sm_d[None],
                    sm_n[None],
                    nb_res,
                ],
                axis=0,
            )
            target = np.stack([res_day, res_night], axis=0)
            eval_mask = np.stack([eval_day, eval_night], axis=0).astype(np.float32)
            return torch.from_numpy(cond), torch.from_numpy(target), torch.from_numpy(eval_mask)

        win_norm[1, ctx.c_mask_pos] = (~(valid_day & valid_night) & ctx.land_mask).astype(np.float32)
        obs_d = np.where(valid_day, res_day, 0.0).astype(np.float32)
        obs_n = np.where(valid_night, res_night, 0.0).astype(np.float32)
        sm_d = _smooth_res_cpu(res_day, valid_day, 6.0)
        sm_n = _smooth_res_cpu(res_night, valid_night, 6.0)
        cond = np.concatenate(
            [
                win_norm.reshape(-1, ctx.h, ctx.w),
                self.static_norm,
                valid_day[None].astype(np.float32),
                valid_night[None].astype(np.float32),
                obs_d[None],
                obs_n[None],
                sm_d[None],
                sm_n[None],
                nb_res,
            ],
            axis=0,
        )
        obs_lst = np.stack([day_t, night_t, skt_t], axis=0).astype(np.float32)
        obs_valid = np.stack([valid_day, valid_night], axis=0)
        return torch.from_numpy(cond), torch.from_numpy(obs_lst), torch.from_numpy(obs_valid)


def threaded_batches(
    ds: Dataset,
    indices: Sequence[int] | np.ndarray,
    batch_size: int,
    workers: int = 3,
    prefetch: int = 4,
    drop_last: bool = False,
    pin_memory: bool = False,
) -> Iterator[tuple[torch.Tensor, ...]]:
    """Yield collated batches built by a thread pool (GIL-free memmap I/O, no forkserver)."""
    idx_arr = np.asarray(indices)
    chunks = [idx_arr[i : i + batch_size] for i in range(0, len(idx_arr), batch_size)]
    if drop_last and chunks and len(chunks[-1]) < batch_size:
        chunks = chunks[:-1]
    if not chunks:
        return

    use_pin = bool(pin_memory and torch.cuda.is_available())

    def _build(chunk: np.ndarray) -> tuple[torch.Tensor, ...]:
        items = [ds[int(i)] for i in chunk]
        stacked = tuple(torch.stack(z) for z in zip(*items))
        if use_pin:
            stacked = tuple(t.pin_memory() for t in stacked)
        return stacked

    if workers <= 1:
        for c in chunks:
            yield _build(c)
        return

    it = iter(chunks)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        q: deque = deque()
        for _ in range(max(1, prefetch)):
            c = next(it, None)
            if c is None:
                break
            q.append(pool.submit(_build, c))
        while q:
            fut = q.popleft()
            c = next(it, None)
            if c is not None:
                q.append(pool.submit(_build, c))
            yield fut.result()


def _resolve_slab_days(ctx: Step4AContext, avail_ram_gb: float | None = None) -> int:
    """Choose contiguous slab length (days) bounded by <=12% free RAM (0.5-4.0 GB/slab)."""
    bytes_per_day = max(1, len(ctx.dyn_idx) * ctx.h * ctx.w * ctx.dyn_mm_ro.dtype.itemsize)
    ram_gb = float(avail_ram_gb) if avail_ram_gb is not None else get_available_ram_gb()
    target_bytes = min(4.0, max(0.5, ram_gb * 0.12)) * (1024.0 ** 3)
    return max(16, min(256, int(target_bytes // bytes_per_day)))


def iter_slab_crop_batches(
    train_ds: LST3DayDataset,
    epoch_seed: int,
    batch_size: int,
    slab_days: int,
    pin_memory: bool = False,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Yield `(win_crop, cloud_crop, coords)` batches via sequential slab reads + 1-slab prefetch."""
    ctx = train_ds.ctx
    t_len = ctx.t_len
    s_days = max(1, int(slab_days))
    slabs: list[tuple[int, int, list[int]]] = []
    days_arr = np.sort(train_ds.day_indices)
    for s0 in range(0, t_len, s_days):
        s1 = min(t_len, s0 + s_days)
        sub_days = [int(d) for d in days_arr[(days_arr >= s0) & (days_arr < s1)]]
        if sub_days:
            slabs.append((s0, s1, sub_days))
    if not slabs:
        return

    rng_slab = np.random.default_rng(int(epoch_seed))
    slab_order = rng_slab.permutation(len(slabs))
    use_pin = bool(pin_memory and torch.cuda.is_available())

    def _load_slab(s0: int, s1: int) -> tuple[int, np.ndarray]:
        r_lo = max(0, s0 - 1)
        r_hi = min(t_len, s1 + 1)
        arr = np.ascontiguousarray(ctx.dyn_mm_ro[r_lo:r_hi, ctx.dyn_idx])
        _madvise_dontneed(ctx.dyn_mm_ro, r_lo, r_hi)
        return r_lo, arr

    carry: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_load_slab, slabs[int(slab_order[0])][0], slabs[int(slab_order[0])][1])
        for pos_i, slab_idx in enumerate(slab_order):
            s0, s1, sub_days = slabs[int(slab_idx)]
            r_lo, arr = fut.result()
            if pos_i + 1 < len(slab_order):
                nxt = slabs[int(slab_order[pos_i + 1])]
                fut = pool.submit(_load_slab, nxt[0], nxt[1])

            pairs = [(t, ck) for t in sub_days for ck in range(train_ds.crops_per_day)]
            perm = rng_slab.permutation(len(pairs))
            for pi in perm:
                t, ck = pairs[int(pi)]
                rng = np.random.default_rng([train_ds.seed, train_ds.val_fold, train_ds.epoch, t, ck])
                m_d, m_n, r0, c0 = train_ds._sample_crop_window(rng)
                t_win = [max(0, t - 1) - r_lo, t - r_lo, min(t_len - 1, t + 1) - r_lo]
                win_crop = np.ascontiguousarray(arr[t_win, :, r0 : r0 + train_ds.crop_h, c0 : c0 + train_ds.crop_w])
                cloud_crop = np.ascontiguousarray(
                    np.stack(
                        [
                            m_d[r0 : r0 + train_ds.crop_h, c0 : c0 + train_ds.crop_w],
                            m_n[r0 : r0 + train_ds.crop_h, c0 : c0 + train_ds.crop_w],
                        ],
                        axis=0,
                    )
                )
                carry.append(
                    (
                        torch.from_numpy(win_crop),
                        torch.from_numpy(cloud_crop),
                        torch.tensor([r0, c0], dtype=torch.int64),
                    )
                )
                if len(carry) == batch_size:
                    stacked = tuple(torch.stack(z) for z in zip(*carry))
                    if use_pin:
                        stacked = tuple(x.pin_memory() for x in stacked)
                    yield stacked  # type: ignore[misc]
                    carry.clear()
            del arr

    if carry:
        stacked = tuple(torch.stack(z) for z in zip(*carry))
        if use_pin:
            stacked = tuple(x.pin_memory() for x in stacked)
        yield stacked  # type: ignore[misc]


def _make_gauss_1d(device: torch.device, sigma: float = 6.0, truncate: float = 3.0) -> tuple[torch.Tensor, torch.Tensor, int]:
    rad = int(truncate * sigma + 0.5)
    xs = torch.arange(-rad, rad + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (xs / sigma) ** 2)
    k = k / k.sum()
    return k.view(1, 1, 1, -1), k.view(1, 1, -1, 1), rad


def _smooth_res_gpu(
    res: torch.Tensor,
    valid: torch.Tensor,
    gk_x: torch.Tensor,
    gk_y: torch.Tensor,
    gk_rad: int,
) -> torch.Tensor:
    b, _, h, w = res.shape
    num = torch.where(valid, res, torch.zeros_like(res)).reshape(b * 2, 1, h, w)
    den = valid.float().reshape(b * 2, 1, h, w)
    num = F.conv2d(F.conv2d(num, gk_x, padding=(0, gk_rad)), gk_y, padding=(gk_rad, 0))
    den = F.conv2d(F.conv2d(den, gk_x, padding=(0, gk_rad)), gk_y, padding=(gk_rad, 0))
    out = torch.where(den > 1e-3, num / den.clamp(min=1e-3), torch.zeros_like(num))
    return out.view(b, 2, h, w)


def make_fold_gpu(ctx: Step4AContext, fold: int, device: torch.device) -> dict[str, Any]:
    """Place one fold's normalization constants and Gaussian kernels on `device`."""
    mean, std, log1p, static_norm = ctx.build_fold_arrays(fold)
    rm, rs = ctx.get_residual_stats(fold)
    gk_x, gk_y, gk_rad = _make_gauss_1d(device, sigma=6.0, truncate=3.0)
    v5 = lambda a: torch.from_numpy(a).to(device)[None, None, :, None, None]
    return {
        "mean": v5(mean),
        "std": v5(std),
        "log": v5(log1p),
        "static": torch.from_numpy(static_norm).to(device)[None],
        "rm": torch.from_numpy(rm).to(device)[None, :, None, None],
        "rs": torch.from_numpy(rs).to(device)[None, :, None, None],
        "land": torch.from_numpy(ctx.land_mask).to(device),
        "gk_x": gk_x,
        "gk_y": gk_y,
        "gk_rad": gk_rad,
    }


def build_cond_gpu(ctx: Step4AContext, win_raw: torch.Tensor, valid: torch.Tensor, fa: dict[str, Any]) -> torch.Tensor:
    """GPU twin of `LST3DayDataset`'s infer path."""
    b = win_raw.size(0)
    land_gpu = fa["land"]
    skt_c = win_raw[:, 1, ctx.c_skt_pos : ctx.c_skt_pos + 1]
    lst_c = torch.stack([win_raw[:, 1, ctx.c_day_pos], win_raw[:, 1, ctx.c_night_pos]], dim=1)
    obs_res = torch.where(valid, (lst_c - skt_c - fa["rm"]) / fa["rs"], torch.zeros_like(lst_c))
    sm_res = _smooth_res_gpu(obs_res, valid, fa["gk_x"], fa["gk_y"], fa["gk_rad"])

    nb_list: list[torch.Tensor] = []
    for w_i in (0, 2):
        skt_w = win_raw[:, w_i, ctx.c_skt_pos]
        for pos, ch_i in ((ctx.c_day_pos, 0), (ctx.c_night_pos, 1)):
            lst_w = win_raw[:, w_i, pos]
            vw = torch.isfinite(lst_w) & torch.isfinite(skt_w) & land_gpu[None]
            nb_list.append(
                torch.where(vw, (lst_w - skt_w - fa["rm"][:, ch_i]) / fa["rs"][:, ch_i], torch.zeros_like(lst_w))
            )
    nb_res = torch.stack(nb_list, dim=1)

    x = torch.where(fa["log"], torch.log1p(win_raw.clamp(min=0.0)), win_raw)
    x = (x - fa["mean"]) / fa["std"]
    x = torch.where(torch.isfinite(x) & land_gpu[None, None, None], x, torch.zeros_like(x))
    x[:, 1, ctx.c_mask_pos] = (~(valid[:, 0] & valid[:, 1]) & land_gpu[None]).float()
    return torch.cat(
        [x.flatten(1, 2), fa["static"].expand(b, -1, -1, -1), valid.float(), obs_res, sm_res, nb_res],
        dim=1,
    )


def build_train_val_batch_gpu(
    ctx: Step4AContext,
    win_raw: torch.Tensor,
    cloud_mask: torch.Tensor,
    fa: dict[str, Any],
    fold_land_gpu: torch.Tensor,
    channels_last: bool = False,
    crop_coords: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU twin of `LST3DayDataset`'s train/val conditioning + target + eval_mask."""
    win_f = win_raw.float()
    b = win_f.size(0)
    if crop_coords is None:
        land_b = fa["land"][None]  # (1, H, W)
        fold_land_b = fold_land_gpu[None]  # (1, H, W)
        static_b = fa["static"].expand(b, -1, -1, -1)
    else:
        ch, cw = int(win_f.shape[-2]), int(win_f.shape[-1])
        coords_list = crop_coords.tolist()
        land_b = torch.stack([fa["land"][r0 : r0 + ch, c0 : c0 + cw] for r0, c0 in coords_list], dim=0)
        fold_land_b = torch.stack([fold_land_gpu[r0 : r0 + ch, c0 : c0 + cw] for r0, c0 in coords_list], dim=0)
        static_b = torch.stack(
            [fa["static"][0, :, r0 : r0 + ch, c0 : c0 + cw] for r0, c0 in coords_list], dim=0
        )

    skt_c = win_f[:, 1, ctx.c_skt_pos : ctx.c_skt_pos + 1]
    lst_c = torch.stack([win_f[:, 1, ctx.c_day_pos], win_f[:, 1, ctx.c_night_pos]], dim=1)
    valid = torch.isfinite(lst_c) & torch.isfinite(skt_c) & land_b[:, None]
    res = torch.where(valid, (lst_c - skt_c - fa["rm"]) / fa["rs"], torch.zeros_like(lst_c))

    eval_mask = (valid & cloud_mask & fold_land_b[:, None]).float()
    cond_valid = valid & (~cloud_mask)
    obs_res = torch.where(cond_valid, res, torch.zeros_like(res))
    sm_res = _smooth_res_gpu(res, cond_valid, fa["gk_x"], fa["gk_y"], fa["gk_rad"])

    nb_list: list[torch.Tensor] = []
    for w_i in (0, 2):
        skt_w = win_f[:, w_i, ctx.c_skt_pos]
        for pos, ch_i in ((ctx.c_day_pos, 0), (ctx.c_night_pos, 1)):
            lst_w = win_f[:, w_i, pos]
            vw = torch.isfinite(lst_w) & torch.isfinite(skt_w) & land_b
            nb_list.append(
                torch.where(vw, (lst_w - skt_w - fa["rm"][:, ch_i]) / fa["rs"][:, ch_i], torch.zeros_like(lst_w))
            )
    nb_res = torch.stack(nb_list, dim=1)

    x = torch.where(fa["log"], torch.log1p(win_f.clamp(min=0.0)), win_f)
    x = (x - fa["mean"]) / fa["std"]
    x = torch.where(torch.isfinite(x) & land_b[:, None, None], x, torch.zeros_like(x))
    x[:, 1, ctx.c_day_pos] = torch.where(cond_valid[:, 0], x[:, 1, ctx.c_day_pos], torch.zeros_like(x[:, 1, ctx.c_day_pos]))
    x[:, 1, ctx.c_night_pos] = torch.where(cond_valid[:, 1], x[:, 1, ctx.c_night_pos], torch.zeros_like(x[:, 1, ctx.c_night_pos]))
    x[:, 1, ctx.c_mask_pos] = (~(cond_valid[:, 0] & cond_valid[:, 1]) & land_b).float()

    cond = torch.cat(
        [x.flatten(1, 2), static_b, cond_valid.float(), obs_res, sm_res, nb_res],
        dim=1,
    )
    if channels_last and cond.device.type == "cuda":
        cond = cond.contiguous(memory_format=torch.channels_last)
    return cond, res, eval_mask


@torch.inference_mode()
def check_gpu_cond(ctx: Step4AContext, fold: int, days: Sequence[int], device: torch.device) -> float:
    """Verify GPU-built conditioning equals CPU training-path conditioning for the same fold."""
    days_arr = np.asarray(days, dtype=np.int32)
    ds_cpu = LST3DayDataset(ctx, days_arr, val_fold=fold, mode="infer")
    ds_raw = LST3DayDataset(ctx, days_arr, val_fold=fold, mode="infer", raw_infer=True)
    cond_cpu = torch.stack([ds_cpu[i][0] for i in range(len(days_arr))])
    raws = [ds_raw[i] for i in range(len(days_arr))]
    cond_gpu = build_cond_gpu(
        ctx,
        torch.stack([r[0] for r in raws]).to(device),
        torch.stack([r[2] for r in raws]).to(device),
        make_fold_gpu(ctx, fold, device),
    ).cpu()
    err = float((cond_cpu - cond_gpu).abs().max())
    if err >= 1e-3:
        raise RuntimeError(f"GPU/CPU conditioning mismatch (max abs err {err:.2e})")
    return err


# ---------------------------------------------------------------------------
# Rectified Flow Samplers & Validation
# ---------------------------------------------------------------------------

@torch.inference_mode()
def sample_rectified_flow(
    model: nn.Module,
    cond: torch.Tensor,
    res_mean: np.ndarray | torch.Tensor,
    res_std: np.ndarray | torch.Tensor,
    steps: int = 4,
    generator: torch.Generator | None = None,
    use_amp: bool = False,
    amp_dtype: str = "fp16",
) -> torch.Tensor:
    """2nd-order Heun ODE integration from tau=0 -> 1 (`2*steps - 1` NFE), unnormalized to K/°C."""
    b, _, h, w = cond.shape
    dev = cond.device
    mem_fmt = torch.channels_last if dev.type == "cuda" else torch.contiguous_format
    cond_in = cond if cond.is_contiguous(memory_format=mem_fmt) else cond.to(memory_format=mem_fmt)
    x = torch.randn((b, 2, h, w), device=dev, dtype=torch.float32, generator=generator)
    dt = 1.0 / max(1, int(steps))

    for i in range(max(1, int(steps))):
        t0 = torch.full((b,), i * dt, device=dev, dtype=torch.float32)
        with amp_autocast(dev, enabled=use_amp, dtype=amp_dtype):
            v0 = model(x.to(memory_format=mem_fmt), t0, cond_in).float()
        x_euler = x + dt * v0
        if i < steps - 1:
            t1 = torch.full((b,), (i + 1) * dt, device=dev, dtype=torch.float32)
            with amp_autocast(dev, enabled=use_amp, dtype=amp_dtype):
                v1 = model(x_euler.to(memory_format=mem_fmt), t1, cond_in).float()
            x = x + 0.5 * dt * (v0 + v1)
        else:
            x = x_euler

    rm = res_mean.view(1, 2, 1, 1) if isinstance(res_mean, torch.Tensor) else torch.as_tensor(res_mean, device=dev, dtype=torch.float32).view(1, 2, 1, 1)
    rs = res_std.view(1, 2, 1, 1) if isinstance(res_std, torch.Tensor) else torch.as_tensor(res_std, device=dev, dtype=torch.float32).view(1, 2, 1, 1)
    return x * rs + rm


@torch.inference_mode()
def posterior_mean_estimate(
    model: nn.Module,
    cond: torch.Tensor,
    res_mean: np.ndarray | torch.Tensor,
    res_std: np.ndarray | torch.Tensor,
    n_draws: int = 2,
    generator: torch.Generator | None = None,
    use_amp: bool = False,
    amp_dtype: str = "fp16",
) -> torch.Tensor:
    """One-shot posterior-mean estimator at tau=0 (`E[x1 | x0, cond] = x0 + v(x0, 0, cond)`)."""
    b, _, h, w = cond.shape
    dev = cond.device
    mem_fmt = torch.channels_last if dev.type == "cuda" else torch.contiguous_format
    cond_in = cond if cond.is_contiguous(memory_format=mem_fmt) else cond.to(memory_format=mem_fmt)
    zeros_tau = torch.zeros((b,), device=dev, dtype=torch.float32)
    acc = torch.zeros((b, 2, h, w), device=dev, dtype=torch.float32)
    n_d = max(1, int(n_draws))
    for _ in range(n_d):
        x0 = torch.randn((b, 2, h, w), device=dev, dtype=torch.float32, generator=generator)
        with amp_autocast(dev, enabled=use_amp, dtype=amp_dtype):
            v0 = model(x0.to(memory_format=mem_fmt), zeros_tau, cond_in).float()
        acc = acc + (x0 + v0)
    mean_x1 = acc / float(n_d)
    rm = res_mean.view(1, 2, 1, 1) if isinstance(res_mean, torch.Tensor) else torch.as_tensor(res_mean, device=dev, dtype=torch.float32).view(1, 2, 1, 1)
    rs = res_std.view(1, 2, 1, 1) if isinstance(res_std, torch.Tensor) else torch.as_tensor(res_std, device=dev, dtype=torch.float32).view(1, 2, 1, 1)
    return mean_x1 * rs + rm


def _compute_tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    """Return sorted 1D tile start indices covering `[0, length)` with `tile_size` and `overlap`."""
    if length <= tile_size:
        return [0]
    stride = max(1, int(tile_size) - int(overlap))
    starts = list(range(0, length - tile_size, stride))
    last = length - tile_size
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _make_feather_window(th: int, tw: int, device: torch.device) -> torch.Tensor:
    """2D separable Hann/raised-cosine feathering window `(1, 1, th, tw)` clamped >= 1e-3."""
    def _w1d(n: int) -> torch.Tensor:
        if n <= 1:
            return torch.ones((n,), device=device, dtype=torch.float32)
        idx = torch.arange(n, device=device, dtype=torch.float32) + 0.5
        w = 0.5 - 0.5 * torch.cos(2.0 * math.pi * idx / float(n))
        return w.clamp_min(1e-3)

    return (_w1d(th)[:, None] * _w1d(tw)[None, :]).view(1, 1, th, tw)


@torch.inference_mode()
def _run_tiled_fn(
    cond_full: torch.Tensor,
    tile_h: int,
    tile_w: int,
    overlap: int,
    tile_batch_size: int,
    fn: Any,
) -> torch.Tensor:
    """Run `fn(cond_tiles) -> (N, 2, tile_h, tile_w)` over overlapping tiles with feathered blending."""
    b, _, h, w = cond_full.shape
    th = min(h, int(tile_h))
    tw = min(w, int(tile_w))
    r_starts = _compute_tile_starts(h, th, overlap)
    c_starts = _compute_tile_starts(w, tw, overlap)
    coords = [(r0, c0) for r0 in r_starts for c0 in c_starts]

    dev = cond_full.device
    mem_fmt = torch.channels_last if dev.type == "cuda" else torch.contiguous_format
    win = _make_feather_window(th, tw, dev)

    tiles: list[torch.Tensor] = []
    tile_meta: list[tuple[int, int, int]] = []
    for bi in range(b):
        for r0, c0 in coords:
            tiles.append(cond_full[bi, :, r0 : r0 + th, c0 : c0 + tw])
            tile_meta.append((bi, r0, c0))

    pred_sum = torch.zeros((b, 2, h, w), device=dev, dtype=torch.float32)
    w_sum = torch.zeros((b, 1, h, w), device=dev, dtype=torch.float32)
    step = max(1, int(tile_batch_size))
    for i0 in range(0, len(tiles), step):
        chunk = torch.stack(tiles[i0 : i0 + step], dim=0)
        if mem_fmt == torch.channels_last:
            chunk = chunk.contiguous(memory_format=torch.channels_last)
        out_chunk = fn(chunk).float()
        for k, (bi, r0, c0) in enumerate(tile_meta[i0 : i0 + step]):
            pred_sum[bi, :, r0 : r0 + th, c0 : c0 + tw] += out_chunk[k] * win[0]
            w_sum[bi, :, r0 : r0 + th, c0 : c0 + tw] += win[0]

    return pred_sum / w_sum.clamp_min(1e-6)


@torch.inference_mode()
def _evaluate_step4a(
    model: nn.Module,
    val_ds: LST3DayDataset,
    device: torch.device,
    hw: Step4AHardwareProfile,
    cfg: Step4ATrainConfig,
    mode: str = "mean1",
    seed: int = 42,
    fa: dict[str, Any] | None = None,
    fold_land_gpu: torch.Tensor | None = None,
) -> dict[str, dict[str, float]]:
    model.eval()
    fa_use = fa if fa is not None else make_fold_gpu(val_ds.ctx, val_ds.val_fold, device)
    fl_gpu = (
        fold_land_gpu
        if fold_land_gpu is not None
        else torch.from_numpy(val_ds.fold_land_mask).to(device)
    )
    rm_t, rs_t = fa_use["rm"], fa_use["rs"]
    gen = torch.Generator(device=device.type)
    gen.manual_seed(int(seed))

    # Accumulate exact sufficient statistics on GPU (float64) -> zero per-batch .cpu().numpy()
    cnt = torch.zeros(2, device=device, dtype=torch.float64)
    s_err = torch.zeros(2, device=device, dtype=torch.float64)
    s_abs = torch.zeros(2, device=device, dtype=torch.float64)
    s_sq = torch.zeros(2, device=device, dtype=torch.float64)
    s_y = torch.zeros(2, device=device, dtype=torch.float64)
    s_y2 = torch.zeros(2, device=device, dtype=torch.float64)

    use_gpu_cond = bool(val_ds.gpu_cond)
    use_cl = device.type == "cuda"
    nb = device.type == "cuda"
    ctx = val_ds.ctx
    tiled = _is_crop_tiling_active(ctx.h, ctx.w, cfg.crop_size)
    if tiled:
        n_tiles = len(_compute_tile_starts(ctx.h, min(ctx.h, cfg.crop_size), cfg.tile_overlap)) * len(
            _compute_tile_starts(ctx.w, min(ctx.w, cfg.crop_size), cfg.tile_overlap)
        )
        day_bs = max(1, min(8, hw.eval_batch_size // max(1, n_tiles)))
    else:
        day_bs = hw.eval_batch_size
    loader = threaded_batches(
        val_ds,
        np.arange(len(val_ds)),
        batch_size=day_bs,
        workers=hw.loader_threads,
        prefetch=hw.loader_prefetch,
        pin_memory=nb,
    )
    for batch in loader:
        if use_gpu_cond:
            win_raw, cloud_mask = batch
            cond_g, target_g, eval_mask_g = build_train_val_batch_gpu(
                val_ds.ctx,
                win_raw.to(device, non_blocking=nb),
                cloud_mask.to(device, non_blocking=nb),
                fa_use,
                fl_gpu,
                channels_last=use_cl,
            )
        else:
            cond, target, eval_mask = batch
            cond_g = cond.to(device, non_blocking=nb)
            target_g = target.to(device, non_blocking=nb)
            eval_mask_g = eval_mask.to(device, non_blocking=nb)

        def _predict_chunk(cond_in: torch.Tensor) -> torch.Tensor:
            if mode == "ensemble":
                draws = [
                    sample_rectified_flow(
                        model,
                        cond_in,
                        rm_t,
                        rs_t,
                        steps=cfg.rf_infer_steps,
                        generator=gen,
                        use_amp=hw.use_amp,
                        amp_dtype=hw.amp_dtype,
                    )
                    for _ in range(max(1, cfg.n_val_ensemble))
                ]
                return torch.stack(draws, dim=0).mean(dim=0)
            return posterior_mean_estimate(
                model,
                cond_in,
                rm_t,
                rs_t,
                n_draws=cfg.mean_draws,
                generator=gen,
                use_amp=hw.use_amp,
                amp_dtype=hw.amp_dtype,
            )

        if tiled:
            pred_phys = _run_tiled_fn(
                cond_g,
                tile_h=min(ctx.h, cfg.crop_size),
                tile_w=min(ctx.w, cfg.crop_size),
                overlap=cfg.tile_overlap,
                tile_batch_size=hw.eval_batch_size,
                fn=_predict_chunk,
            )
        else:
            pred_phys = _predict_chunk(cond_g)

        targ_phys = target_g.float() * rs_t + rm_t
        m = (eval_mask_g > 0.5) & torch.isfinite(pred_phys) & torch.isfinite(targ_phys)
        m_f = m.to(torch.float64)
        err = torch.where(m, (pred_phys - targ_phys).to(torch.float64), 0.0)
        y_m = torch.where(m, targ_phys.to(torch.float64), 0.0)
        cnt += m_f.sum(dim=(0, 2, 3))
        s_err += err.sum(dim=(0, 2, 3))
        s_abs += err.abs().sum(dim=(0, 2, 3))
        s_sq += (err * err).sum(dim=(0, 2, 3))
        s_y += y_m.sum(dim=(0, 2, 3))
        s_y2 += (y_m * y_m).sum(dim=(0, 2, 3))

    c_np, se_np, sa_np, ssq_np, sy_np, sy2_np = (
        cnt.cpu().numpy(),
        s_err.cpu().numpy(),
        s_abs.cpu().numpy(),
        s_sq.cpu().numpy(),
        s_y.cpu().numpy(),
        s_y2.cpu().numpy(),
    )

    def _finalize(i: int) -> dict[str, float]:
        n = float(c_np[i])
        if n <= 0.0:
            return {"rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "r2": float("nan")}
        rmse = float(math.sqrt(max(0.0, ssq_np[i] / n)))
        mae = float(sa_np[i] / n)
        bias = float(se_np[i] / n)
        ss_tot = float(sy2_np[i] - (sy_np[i] ** 2) / n)
        r2 = float(1.0 - ssq_np[i] / max(ss_tot, 1e-12))
        return {"rmse": rmse, "mae": mae, "bias": bias, "r2": r2}

    day_m = _finalize(0)
    night_m = _finalize(1)
    mean_rmse = float(np.nanmean([day_m["rmse"], night_m["rmse"]]))
    return {"day": day_m, "night": night_m, "mean_rmse": mean_rmse}


# ---------------------------------------------------------------------------
# Fold Training
# ---------------------------------------------------------------------------

def _build_recipe(ctx: Step4AContext, cfg: Step4ATrainConfig) -> dict[str, Any]:
    recipe: dict[str, Any] = {
        "version": 5,
        "time_scale": TIME_EMB_SCALE,
        "vel_loss": cfg.vel_loss,
        "per_ch_res_norm": True,
        "cond_ch": int(ctx.cond_ch),
        "base_ch": int(cfg.base_ch),
        "pad_multiple": int(cfg.pad_multiple),
        "tau_low": [float(cfg.tau_low_frac), float(cfg.tau_low_max)],
        "lam_mean": float(cfg.lambda_mean),
    }
    if _is_crop_tiling_active(ctx.h, ctx.w, cfg.crop_size):
        recipe["crop_size"] = int(cfg.crop_size)
        recipe["tile_overlap"] = int(cfg.tile_overlap)
    return recipe


def _masked_elementwise_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    kind: str = "mse",
) -> torch.Tensor:
    if kind == "huber":
        err = F.huber_loss(pred, target, reduction="none", delta=1.0)
    else:
        err = (pred - target) ** 2
    denom = mask.sum().clamp(min=1.0)
    return (err * mask).sum() / denom


def train_step4a_fold(
    ctx: Step4AContext,
    val_fold: int,
    cfg: Step4ATrainConfig,
    hw: Step4AHardwareProfile,
    device: torch.device,
    ckpt_dir: Path,
    region_name: str,
) -> dict[str, Any]:
    """Train one Step 4A spatial fold with interrupt-safe atomic checkpointing & MLflow."""
    fold_ckpt_dir = ckpt_dir / f"fold_{val_fold}"
    fold_ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = fold_ckpt_dir / "last.pt"
    best_path = fold_ckpt_dir / "best.pt"
    recipe = _build_recipe(ctx, cfg)

    tr_days, val_days, val_sub = ctx.make_day_split(val_fold, block_days=cfg.block_days, seed=cfg.seed)
    crop_active = _is_crop_tiling_active(ctx.h, ctx.w, cfg.crop_size)
    if cfg.smoke_test:
        tr_days = tr_days[: max(2, min(len(tr_days), hw.micro_batch_size * 2))]
        val_sub = val_sub[: max(1, min(len(val_sub), hw.eval_batch_size))]
    elif cfg.max_val_days is not None and int(cfg.max_val_days) > 0 and len(val_sub) > int(cfg.max_val_days):
        idx_v = np.linspace(0, len(val_sub) - 1, int(cfg.max_val_days), dtype=int)
        val_sub = val_sub[idx_v]

    eff_crops_per_day = 1 if cfg.smoke_test else int(cfg.crops_per_day)
    train_ds = LST3DayDataset(
        ctx,
        tr_days,
        val_fold=val_fold,
        mode="train",
        seed=cfg.seed,
        gpu_cond=True,
        crop_size=cfg.crop_size,
        crops_per_day=eff_crops_per_day,
    )
    val_ds = LST3DayDataset(ctx, val_sub, val_fold=val_fold, mode="val", seed=cfg.seed + 999, gpu_cond=True)
    fa = make_fold_gpu(ctx, val_fold, device)
    tr_fold_land_gpu = torch.from_numpy(train_ds.fold_land_mask).to(device)
    val_fold_land_gpu = torch.from_numpy(val_ds.fold_land_mask).to(device)

    seed_everything(cfg.seed + val_fold)
    mem_fmt = torch.channels_last if device.type == "cuda" else torch.contiguous_format
    model = ResidualFlowUNet(
        cond_ch=ctx.cond_ch,
        target_ch=2,
        base_ch=cfg.base_ch,
        use_ckpt=hw.use_ckpt,
        pad_multiple=cfg.pad_multiple,
    ).to(device=device, memory_format=mem_fmt)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if hw.use_compile and device.type == "cuda" and not cfg.smoke_test:
        print("[Step4A] torch.compile enabled (first batch includes Triton/Inductor warmup)...", flush=True)
        model = maybe_compile_model(model, enabled=True, smoke_test=cfg.smoke_test, mode="default")

    ema = EMA(model, decay=cfg.ema_decay)
    opt_kwargs: dict[str, Any] = {"lr": cfg.lr, "weight_decay": cfg.weight_decay}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(model.parameters(), **opt_kwargs)
    except (TypeError, RuntimeError):
        opt_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(model.parameters(), **opt_kwargs)

    scaler = torch.amp.GradScaler("cuda", enabled=hw.use_grad_scaler)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=cfg.lr_plateau_patience,
        min_lr=cfg.min_lr,
        cooldown=1,
    )

    start_epoch = 0
    global_step = 0
    best_val_rmse = float("inf")
    best_metrics: dict[str, Any] = {}
    best_point_est = "mean1" if cfg.point_estimate == "auto" else cfg.point_estimate
    epochs_no_improve = 0
    epochs_since_best = 0
    mlflow_run_id: str | None = None
    resume_status = "fresh"

    if last_path.exists():
        ckpt = load_checkpoint(last_path, map_location=device)
        if ckpt.get("recipe") == recipe:
            unwrap_model(model).load_state_dict(ckpt["model"])
            ema.load_state_dict(ckpt["ema_state"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler"])
            if hw.use_grad_scaler and "scaler" in ckpt:
                scaler.load_state_dict(ckpt["scaler"])
            start_epoch = int(ckpt.get("epoch", 0))
            global_step = int(ckpt.get("global_step", 0))
            best_val_rmse = float(ckpt.get("best_val_rmse", float("inf")))
            best_metrics = dict(ckpt.get("best_metrics", {}))
            best_point_est = str(ckpt.get("point_estimate", best_point_est))
            epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
            epochs_since_best = int(ckpt.get("epochs_since_best", 0))
            mlflow_run_id = ckpt.get("mlflow_run_id")
            resume_status = f"resumed@epoch={start_epoch}"

    max_epochs = 1 if cfg.smoke_test else int(cfg.epochs)
    n_micro_batches = max(1, math.ceil(len(train_ds) / hw.micro_batch_size))
    opt_steps_per_epoch = max(1, math.ceil(n_micro_batches / hw.grad_accum_steps))

    print(
        f"[Step4A Fold {val_fold}] Grid=({ctx.h},{ctx.w}) cond_ch={ctx.cond_ch} | "
        f"train_days={len(train_ds)} val_days={len(val_ds)} | "
        f"batch={hw.micro_batch_size}x{hw.grad_accum_steps} ({opt_steps_per_epoch} opt steps/ep) | "
        f"params={n_trainable:,}/{n_params:,} | ckpt={fold_ckpt_dir} ({resume_status})",
        flush=True,
    )

    exp_name = f"Thesis_SM_Step4A_{region_name}"
    run_name = f"step4a_{region_name}_fold_{val_fold}"
    mlflow_db = ctx.output_dir / "mlflow.db"

    with MLflowRunLogger(
        tracking_db=mlflow_db,
        experiment_name=exp_name,
        run_name=run_name,
        run_id=mlflow_run_id,
        enabled=cfg.enable_mlflow,
        progress_log_path=cfg.progress_log_path,
        port=cfg.mlflow_port,
    ) as mlog:
        if cfg.enable_mlflow:
            print(
                f"[Step4A Fold {val_fold}] MLflow run={run_name} id={mlog.run_id} | URL: {mlog.run_url()}",
                flush=True,
            )
            mlog.log_params(
                {
                    "region": region_name,
                    "fold": val_fold,
                    "grid_h": ctx.h,
                    "grid_w": ctx.w,
                    "cond_ch": ctx.cond_ch,
                    "base_ch": cfg.base_ch,
                    "pad_multiple": cfg.pad_multiple,
                    "hardware": hw.name,
                    "amp_dtype": hw.amp_dtype,
                    "micro_batch_size": hw.micro_batch_size,
                    "grad_accum_steps": hw.grad_accum_steps,
                    "epochs": max_epochs,
                    "lr": cfg.lr,
                    "smoke_test": cfg.smoke_test,
                }
            )

        current_epoch = start_epoch

        def _save_last(ep_done: int) -> None:
            state = {
                "epoch": ep_done,
                "global_step": global_step,
                "model": unwrap_model(model).state_dict(),
                "ema_state": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if hw.use_grad_scaler else None,
                "best_val_rmse": best_val_rmse,
                "best_metrics": best_metrics,
                "point_estimate": best_point_est,
                "epochs_no_improve": epochs_no_improve,
                "epochs_since_best": epochs_since_best,
                "mlflow_run_id": mlog.run_id,
                "recipe": recipe,
            }
            save_checkpoint_atomic(state, last_path)

        is_tty = bool(sys.stdout.isatty())
        t_fold_start = time.monotonic()

        with save_on_interrupt(lambda: _save_last(current_epoch)):
            for epoch in range(start_epoch, max_epochs):
                current_epoch = epoch
                t_ep = time.monotonic()
                train_ds.set_epoch(epoch)
                rng_ep = np.random.default_rng(cfg.seed + val_fold * 1000 + epoch)
                order = rng_ep.permutation(len(train_ds))

                model.train()
                optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                loss_total_sum = torch.zeros((), dtype=torch.float64, device=device)
                loss_v_sum = torch.zeros((), dtype=torch.float64, device=device)
                loss_x1_sum = torch.zeros((), dtype=torch.float64, device=device)
                gnorm_sum = torch.zeros((), dtype=torch.float64, device=device)
                gnorm_cnt = torch.zeros((), dtype=torch.int64, device=device)
                zero_f64 = torch.zeros((), dtype=torch.float64, device=device)
                one_i64 = torch.ones((), dtype=torch.int64, device=device)
                zero_i64 = torch.zeros((), dtype=torch.int64, device=device)
                n_steps_ep = 0
                next_log_pct = 10
                next_hb_pct = 25

                nb = device.type == "cuda"
                use_cl = device.type == "cuda"
                if train_ds.crop_active and ctx.dyn_4a_ram is None:
                    loader = iter_slab_crop_batches(
                        train_ds,
                        epoch_seed=cfg.seed + val_fold * 1000 + epoch,
                        batch_size=hw.micro_batch_size,
                        slab_days=_resolve_slab_days(ctx),
                        pin_memory=nb,
                    )
                else:
                    loader = threaded_batches(
                        train_ds,
                        order,
                        batch_size=hw.micro_batch_size,
                        workers=hw.loader_threads,
                        prefetch=hw.loader_prefetch,
                        pin_memory=nb,
                    )
                bar = tqdm(
                    loader,
                    total=n_micro_batches,
                    desc=f"Fold {val_fold} Ep {epoch + 1}/{max_epochs}",
                    disable=not is_tty,
                    leave=False,
                )

                for step_i, batch in enumerate(bar, start=1):
                    if len(batch) == 3:
                        win_raw, cloud_mask, crop_coords = batch
                    else:
                        win_raw, cloud_mask = batch
                        crop_coords = None
                    # 1-epoch linear warmup
                    if epoch == 0:
                        warm_lr = cfg.lr * min(1.0, float(step_i) / max(1.0, float(n_micro_batches)))
                        for pg in optimizer.param_groups:
                            pg["lr"] = warm_lr

                    cond_g, x1, mask_g = build_train_val_batch_gpu(
                        ctx,
                        win_raw.to(device=device, non_blocking=nb),
                        cloud_mask.to(device=device, non_blocking=nb),
                        fa,
                        tr_fold_land_gpu,
                        channels_last=use_cl,
                        crop_coords=crop_coords,
                    )

                    bsz = x1.size(0)
                    x0 = torch.randn_like(x1)
                    tau = torch.sigmoid(torch.randn((bsz,), device=device, dtype=torch.float32))
                    is_low = torch.rand((bsz,), device=device) < cfg.tau_low_frac
                    tau_low = torch.rand((bsz,), device=device, dtype=torch.float32) * cfg.tau_low_max
                    tau = torch.where(is_low, tau_low, tau)

                    tau_4d = tau.view(bsz, 1, 1, 1)
                    x_tau = (1.0 - tau_4d) * x0 + tau_4d * x1
                    v_target = x1 - x0

                    with amp_autocast(device, enabled=hw.use_amp, dtype=hw.amp_dtype):
                        v_pred = model(x_tau.to(memory_format=mem_fmt), tau, cond_g).float()
                        loss_v = _masked_elementwise_loss(v_pred, v_target, mask_g, kind=cfg.vel_loss)
                        if cfg.lambda_mean > 0.0:
                            x1_hat = x_tau + (1.0 - tau_4d) * v_pred
                            low_mask = mask_g * is_low.float().view(bsz, 1, 1, 1)
                            loss_x1 = _masked_elementwise_loss(x1_hat, x1, low_mask, kind="mse")
                        else:
                            loss_x1 = torch.zeros((), device=device, dtype=torch.float32)
                        loss = loss_v + cfg.lambda_mean * loss_x1
                        loss_scaled = loss / float(hw.grad_accum_steps)

                    if hw.use_grad_scaler:
                        scaler.scale(loss_scaled).backward()
                    else:
                        loss_scaled.backward()

                    do_step = (step_i % hw.grad_accum_steps == 0) or (step_i == n_micro_batches)
                    if do_step:
                        if hw.use_grad_scaler:
                            scaler.unscale_(optimizer)
                        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                        gn_fin = torch.isfinite(gnorm)
                        gnorm_sum += torch.where(gn_fin, gnorm.to(torch.float64), zero_f64)
                        gnorm_cnt += torch.where(gn_fin, one_i64, zero_i64)
                        if hw.use_grad_scaler:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        ema.update(model)
                        global_step += 1

                    loss_total_sum += loss.detach().to(torch.float64)
                    loss_v_sum += loss_v.detach().to(torch.float64)
                    loss_x1_sum += loss_x1.detach().to(torch.float64)
                    n_steps_ep += 1

                    pct = int(100.0 * step_i / n_micro_batches)
                    if is_tty and ((step_i % 25 == 0) or (step_i == n_micro_batches)):
                        vram_gb = (
                            torch.cuda.max_memory_allocated(device) / (1024.0 ** 3) if device.type == "cuda" else 0.0
                        )
                        bar.set_postfix(
                            loss=f"{float(loss_total_sum.item()) / n_steps_ep:.4f}",
                            lr=f"{optimizer.param_groups[0]['lr']:.1e}",
                            vram=f"{vram_gb:.2f}G",
                            refresh=False,
                        )
                    elif (not is_tty) and pct >= next_hb_pct and next_hb_pct < 100:
                        print(
                            f"  [Fold {val_fold} Ep {epoch + 1}/{max_epochs} | {pct}%] "
                            f"loss={float(loss_total_sum.item()) / n_steps_ep:.4f} lr={optimizer.param_groups[0]['lr']:.2e}",
                            flush=True,
                        )
                        next_hb_pct += 25

                    if pct >= next_log_pct:
                        mlog.log_progress_line(
                            f"Fold {val_fold} Ep {epoch + 1}/{max_epochs} [{step_i}/{n_micro_batches} | {pct:3d}%] "
                            f"loss={float(loss_total_sum.item()) / n_steps_ep:.4f}"
                        )
                        next_log_pct += 10

                    if hw.save_last_every_epochs == 1 and cfg.save_every_steps > 0 and (step_i % cfg.save_every_steps == 0):
                        _save_last(epoch)

                avg_total = float(loss_total_sum.item()) / max(1, n_steps_ep)
                avg_v = float(loss_v_sum.item()) / max(1, n_steps_ep)
                avg_x1 = float(loss_x1_sum.item()) / max(1, n_steps_ep)
                last_gnorm = float(gnorm_sum.item()) / max(1, int(gnorm_cnt.item())) if int(gnorm_cnt.item()) > 0 else 0.0
                peak_vram_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024.0 ** 3) if device.type == "cuda" else 0.0
                )

                # Validation with EMA weights
                val_metrics = None
                is_best = False
                run_val = ((epoch + 1) % max(1, cfg.val_every_epochs) == 0) or (epoch + 1 == max_epochs)
                if run_val:
                    with ema.average_parameters(model):
                        m_mean1 = _evaluate_step4a(
                            model,
                            val_ds,
                            device,
                            hw,
                            cfg,
                            mode="mean1",
                            seed=cfg.seed + val_fold,
                            fa=fa,
                            fold_land_gpu=val_fold_land_gpu,
                        )
                        val_metrics = m_mean1
                        chosen_mode = "mean1"
                        if cfg.point_estimate == "ensemble" or (
                            cfg.point_estimate == "auto"
                            and (((epoch + 1) % max(1, cfg.ens_val_every) == 0) or (epoch + 1 == max_epochs))
                        ):
                            m_ens = _evaluate_step4a(
                                model,
                                val_ds,
                                device,
                                hw,
                                cfg,
                                mode="ensemble",
                                seed=cfg.seed + val_fold,
                                fa=fa,
                                fold_land_gpu=val_fold_land_gpu,
                            )
                            if cfg.point_estimate == "ensemble" or m_ens["mean_rmse"] < m_mean1["mean_rmse"]:
                                val_metrics = m_ens
                                chosen_mode = "ensemble"

                    cur_rmse = float(val_metrics["mean_rmse"])
                    if np.isfinite(cur_rmse):
                        if epoch >= 1:
                            scheduler.step(cur_rmse)
                        if cur_rmse < best_val_rmse:
                            improved_sig = (best_val_rmse - cur_rmse) >= cfg.early_stop_min_delta
                            best_val_rmse = cur_rmse
                            best_metrics = val_metrics
                            best_point_est = chosen_mode
                            is_best = True
                            epochs_since_best = 0
                            if improved_sig:
                                epochs_no_improve = 0
                            else:
                                epochs_no_improve += 1
                            save_checkpoint_atomic(
                                {
                                    "epoch": epoch + 1,
                                    "ema": {k: v.cpu() for k, v in ema.shadow.items()},
                                    "point_estimate": best_point_est,
                                    "val_metrics": best_metrics,
                                    "recipe": recipe,
                                },
                                best_path,
                            )
                        else:
                            epochs_no_improve += 1
                            epochs_since_best += 1

                if ((epoch + 1) % max(1, hw.save_last_every_epochs) == 0) or (epoch + 1 == max_epochs):
                    _save_last(epoch + 1)
                ep_sec = time.monotonic() - t_ep
                rem_ep = max_epochs - (epoch + 1)
                eta_s = rem_ep * ((time.monotonic() - t_fold_start) / max(1, (epoch + 1 - start_epoch)))
                cur_lr = float(optimizer.param_groups[0]["lr"])

                tag = " *BEST*" if is_best else ""
                val_str = ""
                if val_metrics is not None:
                    val_str = (
                        f" | val_day={val_metrics['day']['rmse']:.3f} "
                        f"val_night={val_metrics['night']['rmse']:.3f} "
                        f"mean={val_metrics['mean_rmse']:.3f} ({best_point_est})"
                    )
                ep_line = (
                    f"[Step4A Fold {val_fold}] Ep {epoch + 1:02d}/{max_epochs} | "
                    f"loss={avg_total:.4f} (v={avg_v:.4f}, x1={avg_x1:.4f}){val_str} | "
                    f"lr={cur_lr:.2e} gnorm={last_gnorm:.2f} vram={peak_vram_gb:.2f}G "
                    f"t={ep_sec:.1f}s eta={eta_s:.0f}s{tag}"
                )
                print(ep_line, flush=True)
                mlog.log_progress_line(ep_line)

                metrics_to_log: dict[str, float] = {
                    "train/loss_total": avg_total,
                    "train/loss_v": avg_v,
                    "train/loss_x1": avg_x1,
                    "train/lr": cur_lr,
                    "train/gnorm": last_gnorm,
                    "sys/peak_vram_gb": peak_vram_gb,
                    "sys/epoch_sec": ep_sec,
                }
                if val_metrics is not None:
                    metrics_to_log.update(
                        {
                            "val/day_rmse": val_metrics["day"]["rmse"],
                            "val/day_r2": val_metrics["day"]["r2"],
                            "val/night_rmse": val_metrics["night"]["rmse"],
                            "val/night_r2": val_metrics["night"]["r2"],
                            "val/mean_rmse": val_metrics["mean_rmse"],
                        }
                    )
                mlog.log_metrics(metrics_to_log, step=epoch + 1)

                if (
                    not cfg.smoke_test
                    and (epoch + 1) >= cfg.min_epochs
                    and (epochs_no_improve >= cfg.early_stop_patience or epochs_since_best >= cfg.hard_stop_epochs)
                ):
                    _save_last(epoch + 1)
                    print(
                        f"[Step4A Fold {val_fold}] Early stopping at epoch {epoch + 1} "
                        f"(no_improve={epochs_no_improve}, since_best={epochs_since_best}).",
                        flush=True,
                    )
                    break

    # Ensure best.pt exists even if validation produced NaN on a tiny synthetic fold
    if not best_path.exists():
        save_checkpoint_atomic(
            {
                "epoch": max_epochs,
                "ema": {k: v.cpu() for k, v in ema.shadow.items()},
                "point_estimate": best_point_est,
                "val_metrics": best_metrics,
                "recipe": recipe,
            },
            best_path,
        )

    del model, optimizer, ema
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "fold": val_fold,
        "best_val_rmse": best_val_rmse,
        "best_metrics": best_metrics,
        "point_estimate": best_point_est,
        "best_ckpt": str(best_path),
    }


# ---------------------------------------------------------------------------
# Interrupt-Safe Full-Map Inference -> lst_recon_4a.dat
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_step4a_inference(
    ctx: Step4AContext,
    cfg: Step4ATrainConfig,
    hw: Step4AHardwareProfile,
    device: torch.device,
    ckpt_dir: Path,
) -> Path:
    """Run interrupt-safe full-map inference across trained folds -> `Compiled/lst_recon_4a.dat`."""
    mem_fmt = torch.channels_last if device.type == "cuda" else torch.contiguous_format
    models: list[tuple[int, nn.Module]] = []
    pe_modes: dict[int, str] = {}
    ckpt_ids: list[str] = []

    for f in cfg.folds:
        ckpt_path = ckpt_dir / f"fold_{f}" / "best.pt"
        if not ckpt_path.exists():
            continue
        ckpt = load_checkpoint(ckpt_path, map_location=device)
        ck_recipe = ckpt.get("recipe", {})
        ck_cond_ch = int(ck_recipe.get("cond_ch", ctx.cond_ch))
        ck_base_ch = int(ck_recipe.get("base_ch", cfg.base_ch))
        ck_pad_mult = int(ck_recipe.get("pad_multiple", cfg.pad_multiple))
        if ck_cond_ch != ctx.cond_ch:
            raise RuntimeError(f"{ckpt_path} cond_ch={ck_cond_ch} != dataset cond_ch={ctx.cond_ch}")

        m = ResidualFlowUNet(
            cond_ch=ck_cond_ch,
            target_ch=2,
            base_ch=ck_base_ch,
            use_ckpt=False,
            pad_multiple=ck_pad_mult,
        ).to(device=device, memory_format=mem_fmt)
        m.load_state_dict(ckpt["ema"])
        m.eval()
        pe_modes[f] = str(ckpt.get("point_estimate", "mean1"))
        st = ckpt_path.stat()
        ckpt_ids.append(f"{f}:{st.st_size}:{int(st.st_mtime)}")
        if hw.use_compile and device.type == "cuda":
            try:
                torch._dynamo.config.suppress_errors = True
                m = torch.compile(m, mode="default")
            except Exception:
                pass
        models.append((f, m))

    if not models:
        raise FileNotFoundError(f"No trained Step 4A checkpoints found under {ckpt_dir} for folds {cfg.folds}")
    if not cfg.use_fold_ensemble:
        models = [models[0]]

    fold_gpu = {f: make_fold_gpu(ctx, f, device) for f, _ in models}
    fold_res = {f: ctx.get_residual_stats(f) for f, _ in models}

    mode = pe_modes[models[0][0]] if cfg.point_estimate == "auto" else cfg.point_estimate
    n_samples = 2 if cfg.smoke_test else (cfg.n_ensemble if mode == "ensemble" else cfg.n_unc_samples)
    n_steps = 2 if cfg.smoke_test else (cfg.rf_infer_steps if mode == "ensemble" else cfg.unc_steps)
    n_mean_draws = 1 if cfg.smoke_test else cfg.mean_draws
    eff_crop_size = int(ck_recipe.get("crop_size", cfg.crop_size))
    eff_overlap = int(ck_recipe.get("tile_overlap", cfg.tile_overlap))
    tiled = _is_crop_tiling_active(ctx.h, ctx.w, eff_crop_size)
    tile_tag = f"|crop{eff_crop_size}_ov{eff_overlap}" if tiled else ""
    tag = f"v5|{mode}|{n_samples}x{n_steps}{tile_tag}|" + ";".join(ckpt_ids)

    check_days = sorted({0, ctx.t_len // 2, max(0, ctx.t_len - 1)})
    cond_err = check_gpu_cond(ctx, models[0][0], check_days, device)
    print(
        f"[Step4A Infer] folds={[f for f, _ in models]} mode={mode} ({n_samples}x{n_steps}) | "
        f"GPU/CPU cond err={cond_err:.1e}",
        flush=True,
    )

    prog_path = ctx.output_dir / "infer_progress.json"
    start_day = 0
    if prog_path.exists():
        with prog_path.open("r", encoding="utf-8") as f:
            prog = json.load(f)
        if prog.get("tag") == tag:
            start_day = int(prog.get("completed_days", 0))
            if start_day >= ctx.t_len:
                print(f"[Step4A Infer] Already completed ({start_day}/{ctx.t_len} days).", flush=True)
                return ctx.compiled_dir / "lst_recon_4a.dat"
            print(f"[Step4A Infer] Resuming from day {start_day}/{ctx.t_len}...", flush=True)
        else:
            print("[Step4A Infer] Model/settings changed -> restarting from day 0.", flush=True)

    inf_ds = LST3DayDataset(ctx, np.arange(start_day, ctx.t_len), val_fold=models[0][0], mode="infer", raw_infer=True)
    if tiled:
        n_tiles = len(_compute_tile_starts(ctx.h, min(ctx.h, eff_crop_size), eff_overlap)) * len(
            _compute_tile_starts(ctx.w, min(ctx.w, eff_crop_size), eff_overlap)
        )
        batch_size = max(1, min(8, hw.infer_batch_size // max(1, n_tiles)))
    else:
        batch_size = hw.infer_batch_size
    nb = device.type == "cuda"
    inf_loader = threaded_batches(
        inf_ds,
        np.arange(len(inf_ds)),
        batch_size=batch_size,
        workers=hw.loader_threads,
        prefetch=hw.loader_prefetch,
        pin_memory=nb,
    )

    lst_path = ctx.compiled_dir / "lst_recon_4a.dat"
    mm_mode = "r+" if (lst_path.exists() and start_day > 0) else "w+"
    lst_dtype = resolve_memmap_dtype(ctx.meta, "lst_recon_4a_dtype", "float32")
    lst_mm = np.memmap(lst_path, dtype=lst_dtype, mode=mm_mode, shape=(ctx.t_len, 5, ctx.h, ctx.w))
    gen = torch.Generator(device=device.type)
    gen.manual_seed(cfg.seed + start_day)
    water_gpu = torch.from_numpy(ctx.water_mask).to(device)
    torch_out_dtype = torch.float16 if np.dtype(lst_dtype) == np.float16 else torch.float32

    t_cursor = start_day
    last_flush_day = start_day
    next_log_pct = 10
    is_tty = bool(sys.stdout.isatty())
    try:
        for win_raw, obs_lst, obs_valid in tqdm(
            inf_loader,
            total=math.ceil(len(inf_ds) / batch_size),
            desc=f"Step 4A inference ({mode})",
            disable=not is_tty,
        ):
            b = win_raw.size(0)
            win_gpu = win_raw.to(device, non_blocking=nb)
            valid_gpu = obs_valid.to(device, non_blocking=nb)
            obs_gpu = obs_lst.to(device, non_blocking=nb)
            cond_cache: dict[int, torch.Tensor] = {}

            def _cond_for(fk: int) -> torch.Tensor:
                if fk not in cond_cache:
                    c = build_cond_gpu(ctx, win_gpu, valid_gpu, fold_gpu[fk])
                    cond_cache[fk] = c.contiguous(memory_format=mem_fmt) if mem_fmt == torch.channels_last else c
                return cond_cache[fk]

            def _sample_one(s_idx: int) -> torch.Tensor:
                fk, m = models[s_idx % len(models)]
                cond_f = _cond_for(fk)
                if tiled:
                    return _run_tiled_fn(
                        cond_f,
                        tile_h=min(ctx.h, eff_crop_size),
                        tile_w=min(ctx.w, eff_crop_size),
                        overlap=eff_overlap,
                        tile_batch_size=hw.infer_batch_size,
                        fn=lambda c: sample_rectified_flow(
                            m,
                            c,
                            fold_gpu[fk]["rm"],
                            fold_gpu[fk]["rs"],
                            steps=n_steps,
                            generator=gen,
                            use_amp=hw.use_amp,
                            amp_dtype=hw.amp_dtype,
                        ),
                    )
                return sample_rectified_flow(
                    m,
                    cond_f,
                    fold_gpu[fk]["rm"],
                    fold_gpu[fk]["rs"],
                    steps=n_steps,
                    generator=gen,
                    use_amp=hw.use_amp,
                    amp_dtype=hw.amp_dtype,
                )

            samples_t = torch.stack([_sample_one(s_idx) for s_idx in range(n_samples)], dim=0)
            std_res = samples_t.std(dim=0, unbiased=True) if n_samples > 1 else torch.zeros_like(samples_t[0])

            if mode == "ensemble":
                mean_res = samples_t.mean(dim=0)
            else:
                def _post_mean(fk: int, m: nn.Module) -> torch.Tensor:
                    cond_f = _cond_for(fk)
                    if tiled:
                        return _run_tiled_fn(
                            cond_f,
                            tile_h=min(ctx.h, eff_crop_size),
                            tile_w=min(ctx.w, eff_crop_size),
                            overlap=eff_overlap,
                            tile_batch_size=hw.infer_batch_size,
                            fn=lambda c: posterior_mean_estimate(
                                m,
                                c,
                                fold_gpu[fk]["rm"],
                                fold_gpu[fk]["rs"],
                                n_draws=n_mean_draws,
                                generator=gen,
                                use_amp=hw.use_amp,
                                amp_dtype=hw.amp_dtype,
                            ),
                        )
                    return posterior_mean_estimate(
                        m,
                        cond_f,
                        fold_gpu[fk]["rm"],
                        fold_gpu[fk]["rs"],
                        n_draws=n_mean_draws,
                        generator=gen,
                        use_amp=hw.use_amp,
                        amp_dtype=hw.amp_dtype,
                    )

                mean_res = torch.stack([_post_mean(fk, m) for fk, m in models], dim=0).mean(dim=0)

            day_obs, night_obs, skt = obs_gpu[:, 0], obs_gpu[:, 1], obs_gpu[:, 2]
            skt_fin = torch.isfinite(skt)
            if skt_fin.all():
                skt_safe = skt
            elif skt_fin.any():
                skt_safe = torch.where(skt_fin, skt, skt[skt_fin].median())
            else:
                skt_safe = torch.full_like(skt, 290.0)

            v_d, v_n = valid_gpu[:, 0], valid_gpu[:, 1]
            lst_day = torch.where(v_d, day_obs, skt_safe + mean_res[:, 0])
            lst_night = torch.where(v_n, night_obs, skt_safe + mean_res[:, 1])
            dtr = lst_day - lst_night
            lst_unc = 0.5 * (
                torch.where(v_d, torch.zeros_like(std_res[:, 0]), std_res[:, 0])
                + torch.where(v_n, torch.zeros_like(std_res[:, 1]), std_res[:, 1])
            )
            imp_mask = (~(v_d & v_n)).float()
            out_gpu = torch.stack([lst_day, lst_night, dtr, lst_unc, imp_mask], dim=1)
            out_gpu[:, :, water_gpu] = float("nan")
            lst_mm[t_cursor : t_cursor + b] = out_gpu.to(dtype=torch_out_dtype).cpu().numpy()

            del win_gpu, valid_gpu, obs_gpu, cond_cache, samples_t, out_gpu
            t_cursor += b

            if (t_cursor - last_flush_day) >= 256:
                lst_mm.flush()
                _atomic_write_json(prog_path, {"completed_days": t_cursor, "tag": tag})
                last_flush_day = t_cursor

            pct = int(100.0 * t_cursor / max(1, ctx.t_len))
            if (not is_tty) and pct >= next_log_pct and next_log_pct < 100:
                print(f"  [Step4A Infer] {t_cursor}/{ctx.t_len} days ({pct}%)", flush=True)
                next_log_pct += 10

        lst_mm.flush()
        _atomic_write_json(prog_path, {"completed_days": t_cursor, "tag": tag})
    except KeyboardInterrupt:
        lst_mm.flush()
        _atomic_write_json(prog_path, {"completed_days": t_cursor, "tag": tag})
        print(f"\n[Step4A Infer] Interrupted! Flushed and saved progress at day {t_cursor}/{ctx.t_len}.", flush=True)
        raise
    finally:
        del lst_mm
        for _, m in models:
            del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[Step4A Infer] Populated {lst_path} ({t_cursor}/{ctx.t_len} days).", flush=True)
    return lst_path


# ---------------------------------------------------------------------------
# scalers_4b.json Computation & Integrity Check (Compiled/-only, Colab-safe)
# ---------------------------------------------------------------------------

def _apply_skew(arr: np.ndarray, name: str, log1p_set: set[str], log_static_set: set[str]) -> np.ndarray:
    if name in log1p_set:
        return np.log1p(np.clip(arr, 0.0, None))
    if name in log_static_set:
        return np.log(np.clip(arr, 1e-6, None))
    return arr


def _streaming_fold_stats(
    mm_arr: np.memmap,
    ch_idx: int,
    name: str,
    folds: np.ndarray,
    n_folds: int,
    log1p_set: set[str],
    log_static_set: set[str],
    apply_skew: bool = True,
    chunk_t: int = 256,
) -> dict[int, dict[str, float]]:
    t_len = mm_arr.shape[0]
    fold_n = np.zeros(n_folds, dtype=np.int64)
    fold_sum = np.zeros(n_folds, dtype=np.float64)
    fold_sq = np.zeros(n_folds, dtype=np.float64)
    ref: float | None = None
    fold_masks = [(folds == f) for f in range(n_folds)]

    for t0 in range(0, t_len, chunk_t):
        chunk = mm_arr[t0 : t0 + chunk_t, ch_idx, :, :].astype(np.float32, copy=False)
        if apply_skew:
            chunk = _apply_skew(chunk, name, log1p_set, log_static_set)
        if ref is None:
            finite = chunk[np.isfinite(chunk)]
            ref = float(np.mean(finite)) if finite.size > 0 else 0.0
        for f in range(n_folds):
            vals = chunk[:, fold_masks[f]]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            shifted = vals.astype(np.float64) - ref
            fold_n[f] += vals.size
            fold_sum[f] += float(shifted.sum())
            fold_sq[f] += float(np.dot(shifted, shifted))
        del chunk

    out: dict[int, dict[str, float]] = {}
    for val_fold in range(n_folds):
        other = [f for f in range(n_folds) if f != val_fold]
        n = int(fold_n[other].sum())
        if n == 0:
            out[val_fold] = {"mean": 0.0, "std": 1.0}
            continue
        s, sq = float(fold_sum[other].sum()), float(fold_sq[other].sum())
        mean_shifted = s / n
        var = max((sq / n) - (mean_shifted ** 2), 1e-12)
        out[val_fold] = {"mean": float((ref or 0.0) + mean_shifted), "std": float(np.sqrt(var))}
    return out


def compute_step4b_scalers(ctx: Step4AContext, chunk_t: int = 256) -> dict[str, dict[str, dict[str, float]]]:
    """Compute fold-strict `scalers_4b.json` in two single-pass chunked sweeps and verify zero land NaNs."""
    lst_path = ctx.compiled_dir / "lst_recon_4a.dat"
    if not lst_path.exists():
        raise FileNotFoundError(f"Missing {lst_path}; run Step 4A inference first.")

    lst_mm = open_lst_4a_memmap(ctx.compiled_dir, ctx.meta, mode="r")
    scalers: dict[str, dict[str, dict[str, float]]] = {f"fold_{f}": {} for f in range(ctx.n_folds)}
    step_4b_dyn = list(ctx.meta["step_4b_dyn"])
    step_4b_static = list(ctx.meta["step_4b_static"])
    fold_masks = [(ctx.folds == f) for f in range(ctx.n_folds)]
    step_t = max(1, int(chunk_t))

    def _finalize_from_acc(
        n_arr: np.ndarray,
        sum_arr: np.ndarray,
        sq_arr: np.ndarray,
        ref_val: float | None,
    ) -> dict[int, dict[str, float]]:
        out: dict[int, dict[str, float]] = {}
        for val_fold in range(ctx.n_folds):
            other = [f for f in range(ctx.n_folds) if f != val_fold]
            n = int(n_arr[other].sum())
            if n == 0:
                out[val_fold] = {"mean": 0.0, "std": 1.0}
                continue
            s, sq = float(sum_arr[other].sum()), float(sq_arr[other].sum())
            mean_shifted = s / n
            var = max((sq / n) - (mean_shifted ** 2), 1e-12)
            out[val_fold] = {"mean": float((ref_val or 0.0) + mean_shifted), "std": float(np.sqrt(var))}
        return out

    # Pass 1: single sequential sweep over lst_recon_4a.dat (NaN check + stats)
    n_lst = len(ctx.lst_4a_names)
    lst_n = np.zeros((n_lst, ctx.n_folds), dtype=np.int64)
    lst_sum = np.zeros((n_lst, ctx.n_folds), dtype=np.float64)
    lst_sq = np.zeros((n_lst, ctx.n_folds), dtype=np.float64)
    lst_ref: list[float | None] = [None] * n_lst

    for t0 in range(0, ctx.t_len, step_t):
        t1 = min(ctx.t_len, t0 + step_t)
        chunk_all = np.asarray(lst_mm[t0:t1], dtype=np.float32)
        for i, name in enumerate(ctx.lst_4a_names):
            ch = chunk_all[:, i]
            land_nans = int(np.isnan(ch[:, ctx.land_mask]).sum())
            if land_nans > 0:
                del lst_mm
                raise RuntimeError(f"lst_recon_4a.dat channel {name!r} has {land_nans} NaNs on land pixels!")
            if name == "lst_imputed_mask":
                continue
            if lst_ref[i] is None:
                fin = ch[np.isfinite(ch)]
                lst_ref[i] = float(np.mean(fin)) if fin.size > 0 else 0.0
            ref_i = lst_ref[i] or 0.0
            for f in range(ctx.n_folds):
                vals = ch[:, fold_masks[f]]
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue
                shifted = vals.astype(np.float64) - ref_i
                lst_n[i, f] += vals.size
                lst_sum[i, f] += float(shifted.sum())
                lst_sq[i, f] += float(np.dot(shifted, shifted))
        del chunk_all
        _madvise_dontneed(lst_mm, t0, t1)

    for i, name in enumerate(ctx.lst_4a_names):
        if name == "lst_imputed_mask":
            for f in range(ctx.n_folds):
                scalers[f"fold_{f}"][name] = {"mean": 0.0, "std": 1.0}
        else:
            stats = _finalize_from_acc(lst_n[i], lst_sum[i], lst_sq[i], lst_ref[i])
            for f in range(ctx.n_folds):
                scalers[f"fold_{f}"][name] = stats[f]

    # Pass 2: single sequential sweep over dynamic_base.dat for step_4b_dyn
    n_dyn = len(step_4b_dyn)
    dyn_indices = [ctx.dyn_names.index(n) for n in step_4b_dyn]
    dyn_n = np.zeros((n_dyn, ctx.n_folds), dtype=np.int64)
    dyn_sum = np.zeros((n_dyn, ctx.n_folds), dtype=np.float64)
    dyn_sq = np.zeros((n_dyn, ctx.n_folds), dtype=np.float64)
    dyn_ref: list[float | None] = [None] * n_dyn

    for t0 in range(0, ctx.t_len, step_t):
        t1 = min(ctx.t_len, t0 + step_t)
        chunk_all = np.asarray(ctx.dyn_mm_ro[t0:t1, dyn_indices], dtype=np.float32)
        for i, name in enumerate(step_4b_dyn):
            ch = _apply_skew(chunk_all[:, i], name, ctx.log1p_set, ctx.log_static_set)
            if dyn_ref[i] is None:
                fin = ch[np.isfinite(ch)]
                dyn_ref[i] = float(np.mean(fin)) if fin.size > 0 else 0.0
            ref_i = dyn_ref[i] or 0.0
            for f in range(ctx.n_folds):
                vals = ch[:, fold_masks[f]]
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue
                shifted = vals.astype(np.float64) - ref_i
                dyn_n[i, f] += vals.size
                dyn_sum[i, f] += float(shifted.sum())
                dyn_sq[i, f] += float(np.dot(shifted, shifted))
        del chunk_all
        _madvise_dontneed(ctx.dyn_mm_ro, t0, t1)

    for i, name in enumerate(step_4b_dyn):
        stats = _finalize_from_acc(dyn_n[i], dyn_sum[i], dyn_sq[i], dyn_ref[i])
        for f in range(ctx.n_folds):
            scalers[f"fold_{f}"][name] = stats[f]

    for name in step_4b_static:
        c_idx = ctx.static_names.index(name)
        for val_fold in range(ctx.n_folds):
            train_mask = (ctx.folds >= 0) & (ctx.folds != val_fold)
            vals = _apply_skew(ctx.static_all[c_idx][train_mask], name, ctx.log1p_set, ctx.log_static_set)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                scalers[f"fold_{val_fold}"][name] = {"mean": 0.0, "std": 1.0}
            else:
                scalers[f"fold_{val_fold}"][name] = {
                    "mean": float(np.mean(vals)),
                    "std": float(max(float(np.std(vals)), 1e-6)),
                }

    del lst_mm
    gc.collect()

    out_path = ctx.compiled_dir / "scalers_4b.json"
    _atomic_write_json(out_path, scalers)
    print(f"[Step4A] Saved verified scalers_4b.json -> {out_path}", flush=True)
    return scalers


# ---------------------------------------------------------------------------
# End-to-End Entry Point
# ---------------------------------------------------------------------------

def default_step4a_dirs(cfg: PipelineConfig) -> tuple[Path, Path]:
    """Return `(ckpt_dir, output_dir)` preserving `Step4A` for Oklahoma and `Step4A_<region>` elsewhere."""
    region_name = cfg.region.name
    if region_name == "Oklahoma":
        return cfg.checkpoints_root / "Step4A", cfg.outputs_root / "Step4A"
    return cfg.checkpoints_root / f"Step4A_{region_name}", cfg.outputs_root / f"Step4A_{region_name}"


def run_step4a_pipeline(
    region_cfg: PipelineConfig,
    train_cfg: Step4ATrainConfig | None = None,
) -> dict[str, Any]:
    """Run Step 4A training (unless `infer_only`) + full-map inference + `scalers_4b.json`."""
    tcfg = train_cfg or Step4ATrainConfig()
    def_ckpt, def_out = default_step4a_dirs(region_cfg)
    ckpt_dir = Path(tcfg.ckpt_dir) if tcfg.ckpt_dir is not None else def_ckpt
    output_dir = Path(tcfg.output_dir) if tcfg.output_dir is not None else def_out
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(tcfg.seed)
    device = get_device(tcfg.device)
    with (region_cfg.compiled_dir / "metadata.json").open("r", encoding="utf-8") as f:
        meta_hdr = json.load(f)
    grid_shape = (int(meta_hdr["grid_shape"][0]), int(meta_hdr["grid_shape"][1]))
    n_days_hdr = int(meta_hdr["n_days"])
    n_4a_dyn = len(meta_hdr["step_4a_dyn"])
    dyn_dtype_hdr = resolve_memmap_dtype(meta_hdr, "dynamic_dtype", "float32")
    subcube_bytes = n_days_hdr * n_4a_dyn * grid_shape[0] * grid_shape[1] * np.dtype(dyn_dtype_hdr).itemsize

    crop_active = _is_crop_tiling_active(grid_shape[0], grid_shape[1], tcfg.crop_size)
    if crop_active and tcfg.auto_large_grid_tuning:
        if tcfg.val_every_epochs == 1:
            tcfg.val_every_epochs = 2
        if tcfg.max_val_days is None:
            tcfg.max_val_days = 256
        if tcfg.n_unc_samples == 4:
            tcfg.n_unc_samples = 3
        if tcfg.unc_steps == 3:
            tcfg.unc_steps = 2
        if tcfg.mean_draws == 2:
            tcfg.mean_draws = 1
        if tcfg.n_ensemble == 6:
            tcfg.n_ensemble = 3
        if tcfg.rf_infer_steps == 4:
            tcfg.rf_infer_steps = 3

    hw = resolve_step4a_hardware(
        override=tcfg.hardware,
        batch_size=tcfg.batch_size,
        force_compile=tcfg.force_compile,
        device=device,
        grid_shape=grid_shape,
        dataset_bytes=subcube_bytes,
        crop_size=tcfg.crop_size,
    )

    tile_info = ""
    if crop_active:
        n_tiles = len(_compute_tile_starts(grid_shape[0], min(grid_shape[0], tcfg.crop_size), tcfg.tile_overlap)) * len(
            _compute_tile_starts(grid_shape[1], min(grid_shape[1], tcfg.crop_size), tcfg.tile_overlap)
        )
        tile_info = f" | crop={tcfg.crop_size}x{tcfg.crop_size} (overlap={tcfg.tile_overlap}, {n_tiles} tiles/day)"

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"=== Step 4A LST Reconstruction ({region_cfg.region.name}) ===\n"
        f"  Device         : {device} ({gpu_name}) | profile={hw.name} | AMP={hw.use_amp} ({hw.amp_dtype})\n"
        f"  Grid / Runtime : grid={grid_shape}{tile_info} | bs={hw.micro_batch_size}x{hw.grad_accum_steps} "
        f"eval_bs={hw.eval_batch_size} infer_bs={hw.infer_batch_size} | ckpt={hw.use_ckpt} "
        f"ram_resident={hw.ram_resident} save_every={hw.save_last_every_epochs}ep\n"
        f"  Compiled Dir   : {region_cfg.compiled_dir}\n"
        f"  Checkpoints    : {ckpt_dir}\n"
        f"  Outputs/MLflow : {output_dir} (db={output_dir / 'mlflow.db'})\n"
        f"  Progress Log   : {tcfg.progress_log_path}\n"
        f"  Folds / Mode   : folds={list(tcfg.folds)} | infer_only={tcfg.infer_only} | smoke_test={tcfg.smoke_test}",
        flush=True,
    )

    if tcfg.enable_mlflow and tcfg.start_mlflow_ui and not tcfg.infer_only:
        ui = ensure_mlflow_ui_running(output_dir / "mlflow.db", port=tcfg.mlflow_port)
        print(
            f"  MLflow UI      : {ui['status']} -> {ui['url']} (manual: {ui['command']})",
            flush=True,
        )

    ctx = Step4AContext(region_cfg.compiled_dir, output_dir, ram_resident=hw.ram_resident)
    try:
        folds_to_run = (tcfg.folds[0],) if (tcfg.smoke_test and not tcfg.infer_only) else tuple(tcfg.folds)
        fold_summaries: list[dict[str, Any]] = []

        if not tcfg.infer_only:
            for f in folds_to_run:
                summary = train_step4a_fold(
                    ctx=ctx,
                    val_fold=int(f),
                    cfg=tcfg,
                    hw=hw,
                    device=device,
                    ckpt_dir=ckpt_dir,
                    region_name=region_cfg.region.name,
                )
                fold_summaries.append(summary)

        lst_path: Path | None = None
        scalers_4b_path: Path | None = None
        if tcfg.run_inference or tcfg.infer_only:
            infer_cfg = Step4ATrainConfig(**{**tcfg.__dict__, "folds": folds_to_run if tcfg.smoke_test else tcfg.folds})
            lst_path = run_step4a_inference(ctx, infer_cfg, hw, device, ckpt_dir)
            compute_step4b_scalers(ctx)
            scalers_4b_path = region_cfg.compiled_dir / "scalers_4b.json"

        return {
            "region": region_cfg.region.name,
            "grid_shape": [ctx.h, ctx.w],
            "cond_ch": ctx.cond_ch,
            "hardware_profile": hw.name,
            "fold_summaries": fold_summaries,
            "lst_recon_path": str(lst_path) if lst_path is not None else None,
            "scalers_4b_path": str(scalers_4b_path) if scalers_4b_path is not None else None,
        }
    finally:
        ctx.close()
