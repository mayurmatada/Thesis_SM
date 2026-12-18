"""Forward-only 5-fold streaming ensemble 1 km physical soil moisture inference."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from thesis_sm.modeling.batch_runner import _apply_experiment_overrides
from thesis_sm.modeling.config import (
    ExperimentConfig,
    _rebase_extra_path,
    apply_region_config_to_experiment,
    load_experiment_config,
    resolve_region_data_paths,
)
from thesis_sm.modeling.dataset import PixelZGPUInputPreprocessor, PixelZTemporalDataset
from thesis_sm.modeling.runtime import EMA, amp_autocast, bootstrap_environment, get_device, load_checkpoint
from thesis_sm.modeling.train_v2 import _model_forward_pair, build_v2_model


def _log_progress(plog: Path, msg: str, mode: str = "a") -> None:
    try:
        with plog.open(mode, encoding="utf-8") as fh:
            fh.write(msg + "\n")
            fh.flush()
    except OSError:
        pass


def _fmt_duration(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _emit_status(plog: Path, msg: str, verbose: bool = True, mode: str = "a") -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    _log_progress(plog, line, mode=mode)
    if verbose:
        print(line, flush=True)


class _Streaming9kmGPU:
    """Zero-sync GPU float64 accumulator matching `Streaming9kmAccumulator`."""

    def __init__(
        self,
        h: int,
        w: int,
        device: torch.device,
        block_size: int = 9,
        min_valid_frac: float = 0.5,
    ) -> None:
        self.block_size = int(block_size)
        self.min_valid_frac = float(min_valid_frac)
        self.h_b = int(math.ceil(h / self.block_size))
        self.w_b = int(math.ceil(w / self.block_size))
        self.pad_h = self.h_b * self.block_size - h
        self.pad_w = self.w_b * self.block_size - w
        dom = torch.ones((h, w), dtype=torch.float64, device=device)
        if self.pad_h > 0 or self.pad_w > 0:
            dom = F.pad(dom, (0, self.pad_w, 0, self.pad_h), mode="constant", value=0.0)
        self.dom_cnt = dom.reshape(self.h_b, self.block_size, self.w_b, self.block_size).sum(dim=(1, 3)).clamp(min=1.0)
        self.n_blocks = torch.zeros((), dtype=torch.int64, device=device)
        self.sum_s = torch.zeros((), dtype=torch.float64, device=device)
        self.sum_s2 = torch.zeros((), dtype=torch.float64, device=device)
        self.sum_p = torch.zeros((), dtype=torch.float64, device=device)
        self.sum_p2 = torch.zeros((), dtype=torch.float64, device=device)
        self.sum_ps = torch.zeros((), dtype=torch.float64, device=device)
        self.sum_err = torch.zeros((), dtype=torch.float64, device=device)
        self.sum_err2 = torch.zeros((), dtype=torch.float64, device=device)

    def _agg(self, arr: torch.Tensor, land_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fin = land_2d.unsqueeze(0) & torch.isfinite(arr)
        clean = torch.where(fin, arr.to(torch.float64), 0.0)
        mask_f = fin.to(torch.float64)
        if self.pad_h > 0 or self.pad_w > 0:
            clean = F.pad(clean, (0, self.pad_w, 0, self.pad_h), mode="constant", value=0.0)
            mask_f = F.pad(mask_f, (0, self.pad_w, 0, self.pad_h), mode="constant", value=0.0)
        b_sz = int(arr.shape[0])
        val_sum = clean.reshape(b_sz, self.h_b, self.block_size, self.w_b, self.block_size).sum(dim=(2, 4))
        val_cnt = mask_f.reshape(b_sz, self.h_b, self.block_size, self.w_b, self.block_size).sum(dim=(2, 4))
        valid_frac = val_cnt / self.dom_cnt.unsqueeze(0)
        blk_valid = (val_cnt > 0.0) & (valid_frac >= self.min_valid_frac)
        blk_mean = (val_sum / torch.clamp(val_cnt, min=1.0)).to(torch.float32).to(torch.float64)
        return blk_mean, blk_valid

    @torch.no_grad()
    def update(self, pred_f32: torch.Tensor, smap_f32: torch.Tensor, land_2d: torch.Tensor) -> None:
        pred_blk, valid_p = self._agg(pred_f32, land_2d)
        smap_blk, valid_s = self._agg(smap_f32, land_2d)
        both = valid_p & valid_s & torch.isfinite(pred_blk) & torch.isfinite(smap_blk)
        p = torch.where(both, pred_blk, 0.0)
        s = torch.where(both, smap_blk, 0.0)
        err = p - s
        self.n_blocks.add_(both.sum(dtype=torch.int64))
        self.sum_s.add_(s.sum())
        self.sum_s2.add_((s * s).sum())
        self.sum_p.add_(p.sum())
        self.sum_p2.add_((p * p).sum())
        self.sum_ps.add_((p * s).sum())
        self.sum_err.add_(err.sum())
        self.sum_err2.add_((err * err).sum())

    def finalize(self) -> dict[str, float | int]:
        n = int(self.n_blocks.item())
        if n == 0:
            return {
                "n_blocks": 0,
                "r2_9km": float("nan"),
                "rmse_9km": float("nan"),
                "bias_9km": float("nan"),
                "pearson_r_9km": float("nan"),
            }
        sum_s = float(self.sum_s.item())
        sum_s2 = float(self.sum_s2.item())
        sum_p = float(self.sum_p.item())
        sum_p2 = float(self.sum_p2.item())
        sum_ps = float(self.sum_ps.item())
        sum_err = float(self.sum_err.item())
        sum_err2 = float(self.sum_err2.item())

        rmse = float(math.sqrt(max(0.0, sum_err2 / n)))
        bias = float(sum_err / n)
        sst = max(0.0, sum_s2 - (sum_s * sum_s) / n)
        sse = max(0.0, sum_err2)
        r2 = float(1.0 - sse / sst) if sst > 1e-12 else (1.0 if sse <= 1e-12 else float("nan"))
        var_p_sum = max(0.0, sum_p2 - (sum_p * sum_p) / n)
        den = math.sqrt(var_p_sum * sst)
        if n >= 2 and den > 1e-12:
            cov_sum = sum_ps - (sum_p * sum_s) / n
            r = float(np.clip(cov_sum / den, -1.0, 1.0))
        else:
            r = float("nan")
        return {
            "n_blocks": n,
            "r2_9km": r2,
            "rmse_9km": rmse,
            "bias_9km": bias,
            "pearson_r_9km": r,
        }


class _StreamingPorosityGPU:
    """Zero-sync GPU accumulator matching `StreamingPorosityAccumulator`."""

    def __init__(self, device: torch.device) -> None:
        self.n_valid = torch.zeros((), dtype=torch.int64, device=device)
        self.n_below = torch.zeros((), dtype=torch.int64, device=device)
        self.n_above = torch.zeros((), dtype=torch.int64, device=device)
        self.n_viol = torch.zeros((), dtype=torch.int64, device=device)
        self.max_undershoot = torch.zeros((), dtype=torch.float64, device=device)
        self.max_overshoot = torch.zeros((), dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, pred_f32: torch.Tensor, theta_sat_1hw: torch.Tensor, land_2d: torch.Tensor) -> None:
        ok = land_2d.unsqueeze(0) & torch.isfinite(pred_f32) & torch.isfinite(theta_sat_1hw)
        p = pred_f32.to(torch.float64)
        s = theta_sat_1hw.to(torch.float64)
        below = ok & (p < 0.0)
        above = ok & (p > s)
        self.n_valid.add_(ok.sum(dtype=torch.int64))
        self.n_below.add_(below.sum(dtype=torch.int64))
        self.n_above.add_(above.sum(dtype=torch.int64))
        self.n_viol.add_((below | above).sum(dtype=torch.int64))
        under = torch.where(ok, torch.clamp(-p, min=0.0), 0.0).amax()
        over = torch.where(ok, torch.clamp(p - s, min=0.0), 0.0).amax()
        torch.maximum(self.max_undershoot, under, out=self.max_undershoot)
        torch.maximum(self.max_overshoot, over, out=self.max_overshoot)

    def finalize(self) -> dict[str, float | int]:
        n = int(self.n_valid.item())
        if n == 0:
            return {
                "n_valid": 0,
                "frac_below_zero": float("nan"),
                "frac_above_sat": float("nan"),
                "frac_total_violation": float("nan"),
                "max_undershoot": float("nan"),
                "max_overshoot": float("nan"),
            }
        return {
            "n_valid": n,
            "frac_below_zero": float(int(self.n_below.item()) / n),
            "frac_above_sat": float(int(self.n_above.item()) / n),
            "frac_total_violation": float(int(self.n_viol.item()) / n),
            "max_undershoot": float(self.max_undershoot.item()),
            "max_overshoot": float(self.max_overshoot.item()),
        }


def _can_share_fullgrid_preproc(bundles: Sequence[FoldInferenceBundle]) -> bool:
    p0 = bundles[0].preproc
    if any(b.ds_seq_len != 1 for b in bundles):
        return False
    has_doy = p0.doy_table is not None
    for b in bundles[1:]:
        pk = b.preproc
        if (pk.doy_table is not None) != has_doy:
            return False
        if pk.n_extra != p0.n_extra or getattr(pk, "has_extra_pz", False) != getattr(p0, "has_extra_pz", False):
            return False
        if pk.smap_raw_pos != p0.smap_raw_pos:
            return False
    return True


@torch.no_grad()
def _prepare_shared_fullgrid_inputs(
    p0: PixelZGPUInputPreprocessor,
    raw_seq_gpu: torch.Tensor,
    day_idx_gpu: torch.Tensor,
) -> dict[str, Any]:
    """Compute all fold-independent normalized tensors once per batch."""
    raw_cl = raw_seq_gpu.permute(0, 2, 1, 3, 4).float()
    if p0.raw_offsets is not None:
        raw_cl = raw_cl + p0.raw_offsets
    b_sz, _, l_len, hh, ww = raw_cl.shape
    land_5d = p0.valid_land_mask.unsqueeze(2)

    z_raw = raw_cl.index_select(1, p0.z_src_idx)
    z_fin = torch.isfinite(z_raw)
    z_pos = torch.where(p0.z_log1p_mask, torch.log1p(torch.clamp(z_raw, min=0.0)), z_raw)
    del z_raw
    z_norm = (z_pos - p0.clim_mean.unsqueeze(2)) * p0.clim_inv_std.unsqueeze(2)
    del z_pos
    z_norm = torch.where(land_5d & z_fin & torch.isfinite(z_norm), z_norm, p0._zero)
    del z_fin

    f_raw = raw_cl.index_select(1, p0.frc_src_idx)
    f_fin = torch.isfinite(f_raw)
    f_pos = torch.where(p0.frc_log1p_mask, torch.log1p(torch.clamp(f_raw, min=0.0)), f_raw)
    del f_raw
    f_valid = land_5d & f_fin
    del f_fin

    doy_vals: torch.Tensor | None = None
    if p0.doy_table is not None:
        d_base = day_idx_gpu.view(b_sz, 1)
        offsets = torch.arange(l_len - 1, -1, -1, dtype=torch.int64, device=p0.device).view(1, l_len)
        d_seq = torch.clamp(d_base - offsets, min=0, max=p0.doy_table.shape[0] - 1)
        doy_vals = p0.doy_table[d_seq].permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)  # (B, 2, L, 1, 1)

    e_pos: torch.Tensor | None = None
    e_valid: torch.Tensor | None = None
    e_pz_norm: torch.Tensor | None = None
    if p0.n_extra > 0:
        e_raw = raw_cl.index_select(1, p0.extra_src_idx)
        e_fin = torch.isfinite(e_raw)
        e_pos = torch.where(p0.extra_log1p_mask, torch.log1p(torch.clamp(e_raw, min=0.0)), e_raw)
        del e_raw
        e_valid = land_5d & e_fin
        del e_fin
        if p0.has_extra_pz and p0.extra_pz_mean is not None and p0.extra_pz_inv_std is not None:
            e_pz_raw = (e_pos - p0.extra_pz_mean.unsqueeze(2)) * p0.extra_pz_inv_std.unsqueeze(2)
            e_pz_norm = torch.where(e_valid & torch.isfinite(e_pz_raw), e_pz_raw, p0._zero)
            del e_pz_raw

    sm_raw_t = raw_cl[:, p0.smap_raw_pos : p0.smap_raw_pos + 1, -1, :, :]
    del raw_cl
    sm_surface = torch.where(p0.valid_land_mask & torch.isfinite(sm_raw_t), sm_raw_t, p0._zero)
    del sm_raw_t

    return {
        "b_sz": b_sz,
        "hh": hh,
        "ww": ww,
        "land_5d": land_5d,
        "z_norm": z_norm,
        "f_pos": f_pos,
        "f_valid": f_valid,
        "doy_vals": doy_vals,
        "e_pos": e_pos,
        "e_valid": e_valid,
        "e_pz_norm": e_pz_norm,
        "sm_surface": sm_surface,
    }


@torch.no_grad()
def _finalize_fold_x_seq(
    pk: PixelZGPUInputPreprocessor,
    shared: dict[str, Any],
) -> torch.Tensor:
    """Apply per-fold affine normalization onto shared fold-independent tensors."""
    b_sz = shared["b_sz"]
    hh = shared["hh"]
    ww = shared["ww"]
    land_5d = shared["land_5d"]

    f_norm_sp = (shared["f_pos"] - pk.frc_mean) * pk.frc_inv_std
    f_norm_sp = torch.where(shared["f_valid"] & torch.isfinite(f_norm_sp), f_norm_sp, pk._zero)
    doy_vals = shared["doy_vals"]
    if doy_vals is not None and pk.doy_mean is not None and pk.doy_inv_std is not None:
        doy_norm = (doy_vals - pk.doy_mean) * pk.doy_inv_std
        doy_norm = torch.where(land_5d, doy_norm.expand(-1, -1, -1, hh, ww), pk._zero)
        f_norm = torch.cat([f_norm_sp[:, :12], doy_norm, f_norm_sp[:, 12:]], dim=1)
        del doy_norm
    else:
        f_norm = f_norm_sp
    del f_norm_sp

    parts = [shared["z_norm"], f_norm]
    if pk.n_extra > 0 and shared["e_pos"] is not None:
        e_norm = (shared["e_pos"] - pk.extra_mean) * pk.extra_inv_std
        e_norm = torch.where(shared["e_valid"] & torch.isfinite(e_norm), e_norm, pk._zero)
        if shared["e_pz_norm"] is not None and pk.extra_pz_mask is not None:
            e_norm = torch.where(pk.extra_pz_mask, shared["e_pz_norm"], e_norm)
        parts.append(e_norm)

    x_seq = torch.cat(parts, dim=1)
    del f_norm, parts
    if pk.channels_last:
        x_out = x_seq[:, :, 0, :, :].contiguous(memory_format=torch.channels_last)
    else:
        x_out = x_seq[:, :, 0, :, :].contiguous()
    del x_seq
    return x_out


def resolve_ensemble_config(
    exp_id: str,
    sweep_config: str | Path | None,
    compiled_dir: Path,
    downscale_dir: Path,
    region_config: str | Path | None = None,
) -> ExperimentConfig:
    """Resolve `ExperimentConfig` from sweep YAML + optional region config."""
    sc_path = Path(sweep_config) if sweep_config is not None else None
    if sc_path is not None and sc_path.exists():
        raw = yaml.safe_load(sc_path.read_text(encoding="utf-8")) or {}
        base_cfg_path = Path(raw.get("base_config", "configs/exp00_v2_local_unet.yaml"))
        base_cfg = load_experiment_config(base_cfg_path)
        default_v2 = raw.get("default_v2", {}) or {}
        for exp_spec in raw.get("experiments", []) or []:
            if str(exp_spec.get("id")) == str(exp_id):
                merged = copy.deepcopy(exp_spec)
                merged_v2 = dict(default_v2)
                merged_v2.update(exp_spec.get("v2", {}) or {})
                merged["v2"] = merged_v2
                cfg = _apply_experiment_overrides(base_cfg, merged)
                if region_config is not None:
                    apply_region_config_to_experiment(cfg, region_config)
                cfg.data.compiled_dir = compiled_dir
                cfg.data.downscale_dir = downscale_dir
                if region_config is not None or downscale_dir != Path("Data/Oklahoma/Compiled/downscale"):
                    extra_root = downscale_dir / "extra_features"
                    if cfg.v2.extra_feature_dir is not None:
                        cfg.v2.extra_feature_dir = _rebase_extra_path(cfg.v2.extra_feature_dir, extra_root)
                    for sc in cfg.v2.extra_sidecars:
                        sc.dir = _rebase_extra_path(sc.dir, extra_root)
                    if cfg.v2.extra_static_path is not None:
                        cfg.v2.extra_static_path = _rebase_extra_path(cfg.v2.extra_static_path, extra_root)
                return cfg
        if exp_id != "exp00_v2":
            raise KeyError(f"Experiment '{exp_id}' not found in {sc_path}")

    cfg = load_experiment_config("configs/exp00_v2_local_unet.yaml")
    cfg.v2.use_static_film = True
    cfg.v2.use_spca = True
    cfg.v2.spca_mode = "sensor_family"
    if region_config is not None:
        apply_region_config_to_experiment(cfg, region_config)
    cfg.data.compiled_dir = compiled_dir
    cfg.data.downscale_dir = downscale_dir
    return cfg


@dataclass
class FoldInferenceBundle:
    """Loaded fold model (EMA-baked, eval-only) and GPU input preprocessor."""

    fold: int
    cfg: ExperimentConfig
    preproc: PixelZGPUInputPreprocessor
    model: nn.Module
    ckpt_path: Path
    ds_seq_len: int = 1
    epoch: int | None = None


def load_fold_inference_bundle(
    fold: int,
    ckpt_root: Path,
    exp_cfg: ExperimentConfig,
    compiled_dir: Path,
    downscale_dir: Path,
    device: torch.device,
    use_amp: bool,
    tag: str = "",
    shared_preproc: PixelZGPUInputPreprocessor | None = None,
    compile_model: bool = False,
) -> tuple[FoldInferenceBundle, PixelZTemporalDataset]:
    """Load `cv5_fold_{fold}{tag}/best.pt` with EMA weights baked in for forward-only inference."""
    ckpt_p = ckpt_root / f"cv5_fold_{fold}{tag}" / "best.pt"
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    ckpt = load_checkpoint(ckpt_p, map_location="cpu")
    cfg_k = copy.deepcopy(exp_cfg)
    ckpt_v2 = (ckpt.get("config") or {}).get("v2") or {}
    extra_root = downscale_dir / "extra_features"
    for attr in (
        "arch",
        "in_channels",
        "seq_len",
        "hidden_channels",
        "unet_channels",
        "temporal_dilations",
        "norm_groups",
        "pad_multiple",
        "temporal_dropout",
        "spatial_dropout",
        "use_static_film",
        "use_spca",
        "spca_mode",
        "static_noise_std",
        "static_dropout",
        "film_mode",
        "use_climate_prior",
        "prior_noise_std",
        "porosity_head_mode",
        "head_temperature",
        "extra_feature_dir",
        "extra_feature_channels",
        "extra_static_path",
        "extra_static_channels",
    ):
        if attr in ckpt_v2:
            val = ckpt_v2[attr]
            if attr in ("unet_channels", "temporal_dilations"):
                val = tuple(int(v) for v in val)
            elif attr in ("extra_feature_channels", "extra_static_channels"):
                val = tuple(str(v) for v in val)
            elif attr in ("extra_feature_dir", "extra_static_path") and val is not None:
                val = _rebase_extra_path(Path(val), extra_root)
            setattr(cfg_k.v2, attr, val)

    eff_seq = 1 if cfg_k.v2.arch in ("local_res_attn_unet", "mega_sm_net") else int(cfg_k.v2.seq_len)
    use_cl = bool(cfg_k.runtime.use_channels_last and device.type == "cuda" and eff_seq == 1)

    ds = PixelZTemporalDataset(
        compiled_dir=compiled_dir,
        downscale_dir=downscale_dir,
        val_fold=fold,
        allowed_folds=(fold,),
        seq_len=eff_seq,
        patch_size=cfg_k.v2.patch_size,
        slab_days=cfg_k.v2.slab_days,
        year_stratified=False,
        spca_mode=cfg_k.v2.spca_mode,
        extra_feature_dir=cfg_k.v2.extra_feature_dir,
        extra_feature_channels=cfg_k.v2.extra_feature_channels,
        extra_sidecars=cfg_k.v2.extra_sidecars,
        extra_static_path=cfg_k.v2.extra_static_path,
        extra_static_channels=cfg_k.v2.extra_static_channels,
        load_ground_obs=False,
    )
    preproc = PixelZGPUInputPreprocessor(
        ds,
        device=device,
        channels_last=use_cl,
        use_amp=use_amp,
        shared_source=shared_preproc,
    )

    model = build_v2_model(cfg_k, device=device, in_channels=ds.n_channels, dataset=ds)
    if use_cl:
        model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    if ckpt.get("ema_state_dict"):
        ema = EMA(model, decay=cfg_k.v2.ema_decay)
        ema.load_state_dict(ckpt["ema_state_dict"])
        ema.copy_to(model)
        del ema
    ckpt_epoch = ckpt.get("epoch")
    del ckpt

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if compile_model and device.type == "cuda":
        model = torch.compile(model)

    return (
        FoldInferenceBundle(
            fold=fold,
            cfg=cfg_k,
            preproc=preproc,
            model=model,
            ckpt_path=ckpt_p,
            ds_seq_len=eff_seq,
            epoch=int(ckpt_epoch) if ckpt_epoch is not None else None,
        ),
        ds,
    )


def _resolve_amp_dtype(amp_dtype: str, device: torch.device) -> tuple[bool, str]:
    if device.type != "cuda":
        return False, "fp32"
    req = str(amp_dtype).strip().lower()
    if req in ("auto", ""):
        if torch.cuda.is_bf16_supported():
            return True, "bf16"
        return True, "fp16"
    if req in ("fp32", "float32", "none", "off"):
        return False, "fp32"
    if req in ("bf16", "bfloat16"):
        return True, "bf16"
    if req in ("fp16", "float16"):
        return True, "fp16"
    raise ValueError(f"Unsupported amp_dtype {amp_dtype!r}")


def _resolve_batch_size(batch_size: int, h: int, w: int, device: torch.device) -> int:
    if int(batch_size) > 0:
        return int(batch_size)
    n_pix = int(h) * int(w)
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        if vram_gb >= 16.0:
            return 16 if n_pix <= 100_000 else (8 if n_pix <= 250_000 else 4)
        return 4 if n_pix <= 100_000 else (2 if n_pix <= 250_000 else 1)
    return 4 if n_pix <= 100_000 else 2


def run_ensemble_fullmap_inference(
    exp_id: str,
    ckpt_root: str | Path,
    out_dir: str | Path,
    sweep_config: str | Path | None = Path("configs/champion_p5_template.yaml"),
    region_config: str | Path | None = None,
    compiled_dir: str | Path | None = None,
    downscale_dir: str | Path | None = None,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    tag: str = "",
    output_dtype: str = "float16",
    batch_size: int = 0,
    amp_dtype: str = "auto",
    device: str = "auto",
    compile_models: bool = False,
    stride: int = 1,
    progress_log_path: str | Path = Path("/tmp/thesis_sm_progress.log"),
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream 5-fold ensemble 1 km `pred_phys` inference into a single memmap + 9 km/porosity audit."""
    bootstrap_environment()
    t0 = time.perf_counter()

    if region_config is not None:
        rpaths = resolve_region_data_paths(region_config)
        cdir = Path(compiled_dir) if compiled_dir is not None else rpaths["compiled_dir"]
        ddir = Path(downscale_dir) if downscale_dir is not None else rpaths["downscale_dir"]
    else:
        cdir = Path(compiled_dir) if compiled_dir is not None else Path("Data/Oklahoma/Compiled")
        ddir = Path(downscale_dir) if downscale_dir is not None else Path("Data/Oklahoma/Compiled/downscale")

    ckpt_dir = Path(ckpt_root)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    plog = Path(progress_log_path)

    out_dt_str = str(output_dtype).strip().lower()
    if out_dt_str in ("float16", "fp16"):
        out_np_dtype = np.float16
        dtype_tag = "fp16"
    elif out_dt_str in ("float32", "fp32"):
        out_np_dtype = np.float32
        dtype_tag = "fp32"
    else:
        raise ValueError(f"output_dtype must be 'float16' or 'float32', got {output_dtype!r}")

    dev = get_device(None if device in (None, "", "auto") else device)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(dev)
        gpu_name = torch.cuda.get_device_name(dev)
        vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024.0 ** 3)
        dev_desc = f"{dev} ({gpu_name}, {vram_gb:.1f} GiB VRAM)"
    else:
        dev_desc = str(dev)
    use_amp, eff_amp_dtype = _resolve_amp_dtype(amp_dtype, dev)

    exp_cfg = resolve_ensemble_config(
        exp_id=exp_id,
        sweep_config=sweep_config,
        compiled_dir=cdir,
        downscale_dir=ddir,
        region_config=region_config,
    )

    fold_list = [int(f) for f in folds]
    if not fold_list:
        raise ValueError("folds must be non-empty")

    _emit_status(
        plog,
        f"=== Ensemble Full-Map Inference START | exp={exp_id} | folds={fold_list} | "
        f"dev={dev_desc} | amp={eff_amp_dtype} | out={dtype_tag} | stride={stride} | "
        f"compile={compile_models} | log={plog} ===",
        verbose=verbose,
        mode="w",
    )

    t_load0 = time.perf_counter()
    bundles: list[FoldInferenceBundle] = []
    ds0: PixelZTemporalDataset | None = None
    shared_preproc: PixelZGPUInputPreprocessor | None = None
    for idx_f, f_id in enumerate(fold_list):
        bundle, ds_k = load_fold_inference_bundle(
            fold=f_id,
            ckpt_root=ckpt_dir,
            exp_cfg=exp_cfg,
            compiled_dir=cdir,
            downscale_dir=ddir,
            device=dev,
            use_amp=use_amp,
            tag=tag,
            shared_preproc=shared_preproc,
            compile_model=compile_models,
        )
        bundles.append(bundle)
        if idx_f == 0:
            ds0 = ds_k
            shared_preproc = bundle.preproc
        else:
            del ds_k
        n_params = sum(p.numel() for p in bundle.model.parameters())
        ep_str = f"ep={bundle.epoch}" if bundle.epoch is not None else "ep=?"
        _emit_status(
            plog,
            f"  [load {idx_f + 1}/{len(fold_list)}] fold={f_id} | {ep_str} | "
            f"spca={bundle.cfg.v2.spca_mode} | ch={bundle.cfg.v2.unet_channels} | "
            f"params={n_params:,} | {bundle.ckpt_path.name}",
            verbose=verbose,
        )
    load_sec = float(time.perf_counter() - t_load0)

    assert ds0 is not None and shared_preproc is not None
    t_total = int(ds0.n_days)
    h, w = ds0.grid_shape
    eff_bs = _resolve_batch_size(batch_size, h, w, dev)
    share_preproc_ok = _can_share_fullgrid_preproc(bundles)
    target_days = np.arange(0, t_total, max(1, int(stride)), dtype=np.int32)
    n_out_days = int(len(target_days))
    if n_out_days == 0:
        raise ValueError(f"No days selected for t_total={t_total}, stride={stride}")
    day_to_pos = {int(d): i for i, d in enumerate(target_days.tolist())}
    n_batches = int(math.ceil(n_out_days / eff_bs))
    out_bytes_gib = (n_out_days * h * w * np.dtype(out_np_dtype).itemsize) / (1024.0 ** 3)
    _emit_status(
        plog,
        f"Ready: shape=({n_out_days}, {h}, {w}) ({out_bytes_gib:.2f} GiB {dtype_tag}) | "
        f"batch_size={eff_bs} ({n_batches} batches) | n_raw={ds0.n_raw} | "
        f"n_in={ds0.n_channels} | shared_preproc={share_preproc_ok} | load={_fmt_duration(load_sec)}",
        verbose=verbose,
    )

    valid_land_2d = ds0.valid_land_mask
    theta_sat_f32 = ds0.theta_sat.astype(np.float32)
    theta_sat_f32_gpu = shared_preproc.theta_sat[0]  # (1, H, W)
    if out_np_dtype == np.float16:
        sat_f16 = theta_sat_f32.astype(np.float16)
        over = sat_f16.astype(np.float32) > theta_sat_f32
        sat_safe = np.where(over, np.nextafter(sat_f16, np.float16(0.0)), sat_f16)
        theta_sat_clamp_gpu = torch.from_numpy(sat_safe.astype(np.float32)).to(dev).unsqueeze(0)
    else:
        theta_sat_clamp_gpu = theta_sat_f32_gpu

    land_gpu_2d = shared_preproc.valid_land_mask[0, 0]  # (H, W)
    land_gpu_3d = land_gpu_2d.unsqueeze(0)
    nan_scalar = torch.tensor(float("nan"), dtype=torch.float32, device=dev)

    mm_path = odir / f"ensemble_pred_phys_{dtype_tag}.dat"
    out_mm = np.memmap(mm_path, dtype=out_np_dtype, mode="w+", shape=(n_out_days, h, w))

    acc_9km = _Streaming9kmGPU(h, w, device=dev, block_size=9, min_valid_frac=0.5)
    acc_por = _StreamingPorosityGPU(device=dev)
    pixel_sum_gpu = torch.zeros((h, w), dtype=torch.float64, device=dev)
    pixel_cnt_gpu = torch.zeros((h, w), dtype=torch.int64, device=dev)
    daily_pred_mean_gpu = torch.full((n_out_days,), float("nan"), dtype=torch.float32, device=dev)
    daily_smap_mean_gpu = torch.full((n_out_days,), float("nan"), dtype=torch.float32, device=dev)
    daily_smap_vf_gpu = torch.zeros((n_out_days,), dtype=torch.float32, device=dev)
    n_land = max(1, int(valid_land_2d.sum()))

    inv_k = 1.0 / float(len(bundles))
    done_days = 0
    t_stream0 = time.perf_counter()
    last_log_t = t_stream0
    last_log_pct = -1
    log_pct_step = 5.0
    log_sec_step = 30.0
    nb = dev.type == "cuda"

    pbar = None
    if verbose:
        try:
            from tqdm.auto import tqdm

            pbar = tqdm(total=n_out_days, unit="day", desc=f"Ensemble {exp_id}", mininterval=2.0, dynamic_ncols=True)
        except Exception:
            pbar = None

    try:
        with torch.inference_mode():
            for batch in ds0.iter_full_grid_batches(target_days, batch_size=eff_bs, pin_memory=nb):
                raw_seq_gpu = batch["raw_seq"].to(dev, non_blocking=nb)
                day_idx_gpu = batch["day_idx"].to(dev, non_blocking=nb)
                cur_b = int(raw_seq_gpu.shape[0])

                acc_phys = torch.zeros((cur_b, h, w), dtype=torch.float32, device=dev)
                smap_gpu: torch.Tensor | None = None

                if share_preproc_ok:
                    shared_in = _prepare_shared_fullgrid_inputs(shared_preproc, raw_seq_gpu, day_idx_gpu)
                    smap_gpu = shared_in["sm_surface"][:, 0]
                    del raw_seq_gpu
                    for bundle in bundles:
                        pk = bundle.preproc
                        x_in = _finalize_fold_x_seq(pk, shared_in)
                        x_stat = pk.static_norm_cl.expand(cur_b, -1, -1, -1)
                        x_pri = pk.prior_norm_cl.expand(cur_b, -1, -1, -1)
                        th_sat = pk.theta_sat.expand(cur_b, -1, -1, -1)
                        with amp_autocast(dev, enabled=use_amp, dtype=eff_amp_dtype):
                            p_phys_k, _ = _model_forward_pair(
                                bundle.model,
                                x_in,
                                th_sat,
                                x_stat,
                                bundle.cfg.v2.use_static_film,
                                x_prior=x_pri,
                                use_climate_prior=bundle.cfg.v2.use_climate_prior,
                            )
                        acc_phys.add_(p_phys_k[:, 0].float())
                        del x_in, p_phys_k
                    del shared_in
                else:
                    for k_i, bundle in enumerate(bundles):
                        gb_k = bundle.preproc.transform_full_grid_batch(raw_seq_gpu, day_idx=day_idx_gpu)
                        if k_i == 0:
                            smap_gpu = gb_k["sm_surface"][:, 0]
                        with amp_autocast(dev, enabled=use_amp, dtype=eff_amp_dtype):
                            p_phys_k, _ = _model_forward_pair(
                                bundle.model,
                                gb_k["x_seq"],
                                gb_k["theta_sat"],
                                gb_k["x_static"],
                                bundle.cfg.v2.use_static_film,
                                x_prior=gb_k.get("x_prior"),
                                use_climate_prior=bundle.cfg.v2.use_climate_prior,
                            )
                        acc_phys.add_(p_phys_k[:, 0].float())
                    del raw_seq_gpu

                acc_phys.mul_(inv_k)
                acc_phys.clamp_(min=0.0)
                acc_phys = torch.minimum(acc_phys, theta_sat_clamp_gpu)
                acc_phys = torch.where(land_gpu_3d, acc_phys, nan_scalar)

                if out_np_dtype == np.float16:
                    pred_out_gpu = acc_phys.half()
                    pred_f32_gpu = pred_out_gpu.float()
                else:
                    pred_out_gpu = acc_phys
                    pred_f32_gpu = acc_phys

                # Transfer compact output tensor to CPU (half PCIe traffic for float16)
                pred_out = pred_out_gpu.cpu().numpy()

                # Zero-sync GPU streaming stats (9 km consistency, porosity, pixel mean, daily means)
                assert smap_gpu is not None
                acc_9km.update(pred_f32_gpu, smap_gpu, land_gpu_2d)
                acc_por.update(pred_f32_gpu, theta_sat_f32_gpu, land_gpu_2d)

                fin_p = torch.isfinite(pred_f32_gpu)
                pixel_sum_gpu.add_(torch.where(fin_p, pred_f32_gpu, 0.0).sum(dim=0, dtype=torch.float64))
                pixel_cnt_gpu.add_(fin_p.sum(dim=0, dtype=torch.int64))

                p_ok = land_gpu_3d & fin_p
                p_cnt = p_ok.sum(dim=(1, 2), dtype=torch.int64)
                p_sum = torch.where(p_ok, pred_f32_gpu, 0.0).sum(dim=(1, 2), dtype=torch.float64)
                p_mean = torch.where(p_cnt > 0, p_sum / torch.clamp(p_cnt, min=1).to(torch.float64), float("nan")).to(
                    torch.float32
                )

                s_ok = land_gpu_3d & torch.isfinite(smap_gpu) & (smap_gpu > 0.0)
                s_cnt = s_ok.sum(dim=(1, 2), dtype=torch.int64)
                s_sum = torch.where(s_ok, smap_gpu.float(), 0.0).sum(dim=(1, 2), dtype=torch.float64)
                s_mean = torch.where(s_cnt > 0, s_sum / torch.clamp(s_cnt, min=1).to(torch.float64), float("nan")).to(
                    torch.float32
                )
                s_vf = (s_cnt.to(torch.float32) / float(n_land))

                day_list = batch["day_idx"].tolist()
                positions = [day_to_pos[int(d)] for d in day_list]
                is_contig = len(positions) > 1 and positions == list(range(positions[0], positions[0] + len(positions)))
                if is_contig:
                    p0_i = positions[0]
                    p1_i = p0_i + len(positions)
                    out_mm[p0_i:p1_i] = pred_out
                    daily_pred_mean_gpu[p0_i:p1_i] = p_mean
                    daily_smap_mean_gpu[p0_i:p1_i] = s_mean
                    daily_smap_vf_gpu[p0_i:p1_i] = s_vf
                else:
                    for b_i, pos in enumerate(positions):
                        out_mm[pos] = pred_out[b_i]
                    pos_t = torch.tensor(positions, dtype=torch.int64, device=dev)
                    daily_pred_mean_gpu.index_copy_(0, pos_t, p_mean)
                    daily_smap_mean_gpu.index_copy_(0, pos_t, s_mean)
                    daily_smap_vf_gpu.index_copy_(0, pos_t, s_vf)

                done_days += cur_b
                if pbar is not None:
                    pbar.update(cur_b)
                now = time.perf_counter()
                pct = 100.0 * done_days / n_out_days
                should_log = (
                    done_days == n_out_days
                    or (pct - last_log_pct) >= log_pct_step
                    or (now - last_log_t) >= log_sec_step
                )
                if should_log:
                    last_log_t = now
                    last_log_pct = pct
                    elapsed = max(1e-6, now - t_stream0)
                    rate = done_days / elapsed
                    eta = (n_out_days - done_days) / max(rate, 1e-6)
                    vram_str = ""
                    if nb:
                        v_alloc = torch.cuda.memory_allocated(dev) / (1024.0 ** 3)
                        v_peak = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
                        vram_str = f" | VRAM {v_alloc:.2f}/{v_peak:.2f} GiB"
                        if pbar is not None:
                            pbar.set_postfix_str(f"{rate:.2f} d/s | ETA {_fmt_duration(eta)} | vram {v_peak:.1f}G", refresh=False)
                    msg = (
                        f"[ensemble-infer] [{done_days}/{n_out_days} | {pct:5.1f}%] "
                        f"{rate:.2f} days/s | elapsed {_fmt_duration(elapsed)} | ETA {_fmt_duration(eta)}{vram_str}"
                    )
                    _log_progress(plog, msg)
                    # Print flushed newline milestones even with tqdm so Colab logs persist across reconnects
                    if verbose and (pbar is None or not getattr(sys.stdout, "isatty", lambda: False)()):
                        print(msg, flush=True)
    finally:
        if pbar is not None:
            pbar.close()

    stream_sec = float(time.perf_counter() - t_stream0)
    t_save0 = time.perf_counter()
    out_mm.flush()
    del out_mm

    pixel_sum = pixel_sum_gpu.cpu().numpy()
    pixel_cnt = pixel_cnt_gpu.cpu().numpy()
    daily_pred_mean = daily_pred_mean_gpu.cpu().numpy()
    daily_smap_mean = daily_smap_mean_gpu.cpu().numpy()
    daily_smap_valid_frac = daily_smap_vf_gpu.cpu().numpy()

    mean_map = np.where(valid_land_2d & (pixel_cnt > 0), pixel_sum / np.maximum(pixel_cnt, 1), np.nan).astype(np.float32)
    mean_map_path = odir / "ensemble_mean_map.npy"
    np.save(mean_map_path, mean_map)

    dates_sel = [ds0.dates[int(d)] for d in target_days.tolist()]
    daily_stats_path = odir / "ensemble_daily_stats.npz"
    np.savez_compressed(
        daily_stats_path,
        day_indices=target_days,
        dates=np.asarray(dates_sel),
        daily_pred_mean=daily_pred_mean,
        daily_smap_mean=daily_smap_mean,
        daily_smap_valid_frac=daily_smap_valid_frac,
    )

    c9 = acc_9km.finalize()
    por = acc_por.finalize()
    save_sec = float(time.perf_counter() - t_save0)
    elapsed_total = float(time.perf_counter() - t0)

    meta_out = {
        "exp_id": exp_id,
        "folds": fold_list,
        "checkpoints": [str(b.ckpt_path) for b in bundles],
        "compiled_dir": str(cdir),
        "downscale_dir": str(ddir),
        "memmap_path": str(mm_path),
        "memmap_file": mm_path.name,
        "mean_map_path": str(mean_map_path),
        "daily_stats_path": str(daily_stats_path),
        "shape": [n_out_days, h, w],
        "dtype": out_np_dtype.__name__,
        "stride": int(stride),
        "amp_dtype": eff_amp_dtype,
        "batch_size": eff_bs,
        "shared_preproc": share_preproc_ok,
        "dates": dates_sel,
        "consistency_9km": c9,
        "porosity": por,
        "elapsed_sec": elapsed_total,
        "timing": {"load_sec": load_sec, "stream_sec": stream_sec, "save_sec": save_sec},
    }
    meta_path = odir / "ensemble_pred_phys_meta.json"
    tmp_meta = odir / ".ensemble_pred_phys_meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta_out, indent=2, default=float), encoding="utf-8")
    os.replace(tmp_meta, meta_path)

    _emit_status(
        plog,
        f"[DONE] shape={meta_out['shape']} | rate={n_out_days / max(stream_sec, 1e-6):.2f} days/s | "
        f"R2_9km={c9['r2_9km']:.4f} | r={c9['pearson_r_9km']:.4f} | por_viol={por['frac_total_violation']:.6f} | "
        f"load={_fmt_duration(load_sec)} stream={_fmt_duration(stream_sec)} save={_fmt_duration(save_sec)} total={_fmt_duration(elapsed_total)}",
        verbose=verbose,
    )
    return meta_out


def _resolve_grid_crs_transform(
    region_config: str | Path | None,
    compiled_dir: Path,
) -> tuple[str, Any]:
    if region_config is not None:
        from thesis_sm.config import load_config
        from thesis_sm.grid import MasterGrid

        grid = MasterGrid.from_config(load_config(region_config))
        return grid.crs, grid.transform

    from rasterio.transform import Affine

    base_meta = json.loads((compiled_dir / "metadata.json").read_text(encoding="utf-8"))
    crs = base_meta.get("crs")
    tf_raw = base_meta.get("transform")
    if crs is None or tf_raw is None:
        raise ValueError("Provide region_config or ensure compiled_dir/metadata.json contains 'crs' and 'transform'.")
    return str(crs), Affine(*tf_raw[:6])


def export_ensemble_geotiffs(
    memmap_path: str | Path,
    meta_path: str | Path,
    out_dir: str | Path,
    day_indices: Sequence[int],
    region_config: str | Path | None = None,
) -> list[Path]:
    """Export selected day indices from the ensemble memmap as LZW-compressed float32 GeoTIFFs."""
    import rasterio

    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    t_n, h, w = (int(v) for v in meta["shape"])
    mm = np.memmap(memmap_path, dtype=np.dtype(meta["dtype"]), mode="r", shape=(t_n, h, w))
    crs, transform = _resolve_grid_crs_transform(region_config, Path(meta["compiled_dir"]))

    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    dates = meta.get("dates") or [f"day_{i:04d}" for i in range(t_n)]
    for idx in day_indices:
        i = int(idx)
        if i < 0 or i >= t_n:
            continue
        arr = np.asarray(mm[i], dtype=np.float32)
        out_tif = odir / f"pred_phys_{dates[i]}.tif"
        with rasterio.open(
            out_tif,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            dtype="float32",
            crs=crs,
            transform=transform,
            nodata=float("nan"),
            compress="lzw",
        ) as dst:
            dst.write(arr, 1)
        written.append(out_tif)
    del mm
    return written


def export_ensemble_netcdf(
    memmap_path: str | Path,
    meta_path: str | Path,
    out_nc_path: str | Path,
    region_config: str | Path | None = None,
    chunk_t: int = 64,
) -> Path:
    """Stream the ensemble memmap into a compressed CF-1.8 NetCDF4 file."""
    import netCDF4 as nc

    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    t_n, h, w = (int(v) for v in meta["shape"])
    mm = np.memmap(memmap_path, dtype=np.dtype(meta["dtype"]), mode="r", shape=(t_n, h, w))
    crs, transform = _resolve_grid_crs_transform(region_config, Path(meta["compiled_dir"]))

    out_nc = Path(out_nc_path)
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    tmp_nc = out_nc.with_name(out_nc.name + ".tmp")

    xs = transform.c + (np.arange(w, dtype=np.float64) + 0.5) * transform.a
    ys = transform.f + (np.arange(h, dtype=np.float64) + 0.5) * transform.e

    with nc.Dataset(tmp_nc, "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.8"
        ds.title = f"Thesis_SM 5-fold Ensemble 1 km Soil Moisture ({meta.get('exp_id', '')})"
        ds.crs = str(crs)
        ds.createDimension("time", t_n)
        ds.createDimension("y", h)
        ds.createDimension("x", w)

        t_var = ds.createVariable("time", "i4", ("time",))
        t_var[:] = np.arange(t_n, dtype=np.int32)
        t_var.units = f"days since {meta['dates'][0]}" if meta.get("dates") else "days"

        y_var = ds.createVariable("y", "f8", ("y",))
        y_var[:] = ys
        x_var = ds.createVariable("x", "f8", ("x",))
        x_var[:] = xs

        sm_var = ds.createVariable(
            "sm_pred_phys",
            "f4",
            ("time", "y", "x"),
            zlib=True,
            complevel=4,
            fill_value=np.float32(np.nan),
        )
        sm_var.units = "m3 m-3"
        sm_var.long_name = "5-fold ensemble 1 km physical surface soil moisture"

        step = max(1, int(chunk_t))
        for t0 in range(0, t_n, step):
            t1 = min(t_n, t0 + step)
            sm_var[t0:t1, :, :] = np.asarray(mm[t0:t1], dtype=np.float32)

    del mm
    os.replace(tmp_nc, out_nc)
    return out_nc


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Forward-only 5-fold streaming ensemble 1 km soil moisture inference")
    ap.add_argument("--exp-id", type=str, default="P5_mega48_mrms_sar_swir_reg")
    ap.add_argument("--ckpt-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sweep-config", type=Path, default=Path("configs/champion_p5_template.yaml"))
    ap.add_argument("--region-config", type=Path, default=None)
    ap.add_argument("--compiled-dir", type=Path, default=None)
    ap.add_argument("--downscale-dir", type=Path, default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--output-dtype", type=str, default="float16", choices=["float16", "float32"])
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--amp-dtype", type=str, default="auto")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--compile-models", action="store_true")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    res = run_ensemble_fullmap_inference(
        exp_id=args.exp_id,
        ckpt_root=args.ckpt_root,
        out_dir=args.out_dir,
        sweep_config=args.sweep_config,
        region_config=args.region_config,
        compiled_dir=args.compiled_dir,
        downscale_dir=args.downscale_dir,
        folds=args.folds,
        tag=args.tag,
        output_dtype=args.output_dtype,
        batch_size=args.batch_size,
        amp_dtype=args.amp_dtype,
        device=args.device,
        compile_models=args.compile_models,
        stride=args.stride,
        verbose=not args.quiet,
    )
    c9 = res["consistency_9km"]
    por = res["porosity"]
    print(f"Saved: {res['memmap_path']} {res['shape']} ({res['dtype']})")
    print(
        f"9 km consistency: R2={c9['r2_9km']:.4f} | r={c9['pearson_r_9km']:.4f} | "
        f"RMSE={c9['rmse_9km']:.5f} | bias={c9['bias_9km']:+.5f}"
    )
    print(f"Porosity violations: {100.0 * por['frac_total_violation']:.4f}%")


if __name__ == "__main__":
    main()
