"""Full-map mu_hat_UNet(pixel) and 9 km consistency promotion-gate audit for EXP-05A hybrids."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import yaml

from thesis_sm.eval.baselines import Streaming9kmAccumulator
from thesis_sm.eval.blend_screen import ubrmse, within_ubrmse
from thesis_sm.io_utils import open_dynamic_base_memmap
from thesis_sm.modeling.batch_runner import _apply_experiment_overrides
from thesis_sm.modeling.config import (
    ExperimentConfig,
    _rebase_extra_path,
    apply_region_config_to_experiment,
    load_experiment_config,
    resolve_region_data_paths,
)
from thesis_sm.modeling.dataset import PixelZGPUInputPreprocessor, PixelZTemporalDataset
from thesis_sm.config import load_config
from thesis_sm.modeling.exp05a_anomaly_lgbm import EWM_SPANS, filter_dead_stations
from thesis_sm.modeling.runtime import EMA, amp_autocast, bootstrap_environment, get_device, load_checkpoint
from thesis_sm.modeling.sensor_groups import compute_obs_weight_matrix
from thesis_sm.modeling.train_v2 import _model_forward_pair, build_v2_model, compute_error_decomposition, unwrap_model

DEFAULT_LOCKED_CHAMP_PREDS = Path("Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca_sfam")
DEFAULT_CHAMP_FOLD_UBRMSE: dict[int, float] = {
    0: 0.07619,
    1: 0.05874,
    2: 0.06731,
    3: 0.06884,
    4: 0.06963,
}

_TRITON_LGBM_KERNEL: Any = None
_TRITON_AVAILABLE: bool | None = None


def _get_triton_lgbm_kernel() -> Any:
    """Lazily compile and return the Triton LightGBM tree-ensemble kernel, or None if unavailable."""
    global _TRITON_LGBM_KERNEL, _TRITON_AVAILABLE
    if _TRITON_AVAILABLE is False:
        return None
    if _TRITON_LGBM_KERNEL is not None:
        return _TRITON_LGBM_KERNEL
    try:
        if not os.environ.get("TRITON_CACHE_DIR"):
            default_cache = Path.home() / ".triton"
            try:
                default_cache.mkdir(parents=True, exist_ok=True)
            except OSError:
                os.environ["TRITON_CACHE_DIR"] = "/tmp/triton_cache"
        import triton
        import triton.language as tl

        @triton.jit
        def _lgbm_predict_kernel(
            X_ptr,
            stride_n,
            feat_ptr,
            thr_ptr,
            flags_ptr,
            lc_ptr,
            rc_ptr,
            leaf_ptr,
            out_ptr,
            N,
            n_trees,
            max_nodes,
            max_depth: tl.constexpr,
            BLOCK_N: tl.constexpr,
            TREES_PER_BLOCK: tl.constexpr,
        ):
            pid_n = tl.program_id(0)
            pid_tg = tl.program_id(1)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            mask = offs_n < N
            t_start = pid_tg * TREES_PER_BLOCK
            t_end = tl.minimum(t_start + TREES_PER_BLOCK, n_trees)
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for t in range(t_start, t_end):
                base = t * max_nodes
                node = tl.zeros((BLOCK_N,), dtype=tl.int32)
                for _ in tl.static_range(max_depth):
                    idx = base + node
                    fi = tl.load(feat_ptr + idx)
                    v = tl.load(X_ptr + offs_n * stride_n + fi, mask=mask, other=0.0)
                    thr = tl.load(thr_ptr + idx)
                    flags = tl.load(flags_ptr + idx)
                    is_nan = v != v
                    nm = (flags & 1) != 0
                    dl = (flags & 2) != 0
                    v_eff = tl.where(is_nan & (~nm), 0.0, v)
                    go_left = tl.where(is_nan & nm, dl, v_eff <= thr)
                    lc = tl.load(lc_ptr + idx)
                    rc = tl.load(rc_ptr + idx)
                    node = tl.where(go_left, lc, rc)
                acc += tl.load(leaf_ptr + base + node)
            tl.atomic_add(out_ptr + offs_n, acc, mask=mask)

        _TRITON_LGBM_KERNEL = (_lgbm_predict_kernel, triton)
        _TRITON_AVAILABLE = True
        return _TRITON_LGBM_KERNEL
    except Exception:
        _TRITON_AVAILABLE = False
        return None


class TorchLGBMPredictor:
    """GPU-accelerated LightGBM tree-ensemble predictor using Triton (with PyTorch fallback)."""

    def __init__(self, booster: lgb.Booster, device: torch.device) -> None:
        self.booster = booster
        self.device = device
        dump = booster.dump_model()
        self.average_output = bool(dump.get("average_output", False))
        trees = dump.get("tree_info", [])
        self.n_trees = len(trees)
        self._supported = True
        self.max_nodes = 1
        self.max_depth = 0

        if self.n_trees == 0:
            return

        flat: list[tuple[list[tuple[int, float, int, int, int, float]], int]] = []
        for t_info in trees:
            nodes: list[tuple[int, float, int, int, int, float] | None] = []

            def _dfs(node: dict[str, Any], depth: int) -> tuple[int, int]:
                idx = len(nodes)
                nodes.append(None)
                if "leaf_index" in node:
                    nodes[idx] = (0, 0.0, 0, idx, idx, float(node["leaf_value"]))
                    return idx, depth
                if node.get("decision_type", "<=") != "<=":
                    self._supported = False
                    return idx, depth
                lc, ld = _dfs(node["left_child"], depth + 1)
                rc, rd = _dfs(node["right_child"], depth + 1)
                nm = 1 if (node.get("missing_type") == "NaN") else 0
                dl = 2 if bool(node.get("default_left", False)) else 0
                nodes[idx] = (
                    int(node["split_feature"]),
                    float(node["threshold"]),
                    nm | dl,
                    lc,
                    rc,
                    0.0,
                )
                return idx, max(ld, rd)

            _, md = _dfs(t_info["tree_structure"], 0)
            if not self._supported:
                return
            flat.append(([n for n in nodes if n is not None], md))

        self.max_nodes = max(len(n) for n, _ in flat)
        self.max_depth = max(md for _, md in flat)

        feat_idx = torch.zeros((self.n_trees, self.max_nodes), dtype=torch.int32)
        threshold = torch.zeros((self.n_trees, self.max_nodes), dtype=torch.float32)
        flags_t = torch.zeros((self.n_trees, self.max_nodes), dtype=torch.int32)
        left_child = torch.zeros((self.n_trees, self.max_nodes), dtype=torch.int32)
        right_child = torch.zeros((self.n_trees, self.max_nodes), dtype=torch.int32)
        leaf_value = torch.zeros((self.n_trees, self.max_nodes), dtype=torch.float32)

        f32_max = float(np.finfo(np.float32).max)
        for ti, (nodes, _) in enumerate(flat):
            for ni, (fi, thr, fl, lc, rc, lv) in enumerate(nodes):
                if thr > f32_max:
                    thr = float("inf")
                elif thr < -f32_max:
                    thr = float("-inf")
                feat_idx[ti, ni] = fi
                threshold[ti, ni] = thr
                flags_t[ti, ni] = fl
                left_child[ti, ni] = lc
                right_child[ti, ni] = rc
                leaf_value[ti, ni] = lv

        self.feat_idx = feat_idx.to(device)
        self.threshold = threshold.to(device)
        self.flags_t = flags_t.to(device)
        self.left_child = left_child.to(device)
        self.right_child = right_child.to(device)
        self.leaf_value = leaf_value.to(device)

    def predict_tensor(self, X: torch.Tensor, chunk_size: int = 65536) -> torch.Tensor:
        """Predict `(N,)` float32 values for `(N, F)` float32 tensor `X` on `self.device`."""
        n_rows = int(X.shape[0])
        if self.n_trees == 0:
            return torch.zeros(n_rows, dtype=torch.float32, device=X.device)
        if not self._supported:
            pred_np = self.booster.predict(X.detach().cpu().numpy()).astype(np.float32)
            return torch.from_numpy(pred_np).to(X.device)

        if X.is_cuda:
            triton_pair = _get_triton_lgbm_kernel()
            if triton_pair is not None:
                kernel, triton = triton_pair
                X_c = X if X.is_contiguous() else X.contiguous()
                out = torch.zeros(n_rows, dtype=torch.float32, device=X.device)
                trees_per_block = 16
                grid = (triton.cdiv(n_rows, 128), triton.cdiv(self.n_trees, trees_per_block))
                kernel[grid](
                    X_c,
                    X_c.stride(0),
                    self.feat_idx,
                    self.threshold,
                    self.flags_t,
                    self.left_child,
                    self.right_child,
                    self.leaf_value,
                    out,
                    n_rows,
                    self.n_trees,
                    self.max_nodes,
                    max_depth=max(1, self.max_depth),
                    BLOCK_N=128,
                    TREES_PER_BLOCK=trees_per_block,
                )
                if self.average_output:
                    out /= float(self.n_trees)
                return out

        # Pure PyTorch fallback
        feat_l = self.feat_idx.long()
        lc_l = self.left_child.long()
        rc_l = self.right_child.long()
        nm_t = (self.flags_t & 1) != 0
        dl_t = (self.flags_t & 2) != 0
        t_ids = torch.arange(self.n_trees, dtype=torch.int64, device=X.device).unsqueeze(0)
        out = torch.empty(n_rows, dtype=torch.float32, device=X.device)
        for s in range(0, n_rows, chunk_size):
            e = min(s + chunk_size, n_rows)
            Xb = X[s:e]
            node = torch.zeros((e - s, self.n_trees), dtype=torch.int64, device=X.device)
            for _ in range(self.max_depth):
                v = torch.gather(Xb, 1, feat_l[t_ids, node])
                is_nan = torch.isnan(v)
                nm = nm_t[t_ids, node]
                dl = dl_t[t_ids, node]
                thr = self.threshold[t_ids, node]
                v_eff = torch.where(is_nan & (~nm), 0.0, v)
                go_left = torch.where(is_nan & nm, dl, v_eff <= thr)
                node = torch.where(go_left, lc_l[t_ids, node], rc_l[t_ids, node])
            out[s:e] = self.leaf_value[t_ids, node].sum(dim=1)
        if self.average_output:
            out /= float(self.n_trees)
        return out


def _log_progress(plog: Path, msg: str, mode: str = "a") -> None:
    try:
        with plog.open(mode, encoding="utf-8") as fh:
            fh.write(msg + "\n")
            fh.flush()
    except OSError:
        pass


def _resolve_exp_config(
    exp_id: str,
    sweep_config: Path | None,
    compiled_dir: Path,
    downscale_dir: Path,
    region_config: str | Path | None = None,
) -> ExperimentConfig:
    if sweep_config is not None and sweep_config.exists():
        raw = yaml.safe_load(sweep_config.read_text(encoding="utf-8")) or {}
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
            raise KeyError(f"Experiment '{exp_id}' not found in {sweep_config}")

    cfg = load_experiment_config("configs/exp00_v2_local_unet.yaml")
    cfg.v2.use_static_film = True
    cfg.v2.use_spca = True
    cfg.v2.spca_mode = "sensor_family"
    if region_config is not None:
        apply_region_config_to_experiment(cfg, region_config)
    cfg.data.compiled_dir = compiled_dir
    cfg.data.downscale_dir = downscale_dir
    return cfg


def _open_memmap_sources(downscale_dir: Path) -> tuple[list[dict[str, Any]], np.ndarray | None, list[str], int, tuple[int, int]]:
    sources: list[dict[str, Any]] = []
    doy_arr: np.ndarray | None = None
    doy_names: list[str] = ["sin_doy", "cos_doy"]
    n_days = 0
    grid_shape = (0, 0)

    raw_meta_p = downscale_dir / "v2_raw_fp16_meta.json"
    raw_dat_p = downscale_dir / "v2_raw_fp16.dat"
    if raw_meta_p.exists() and raw_dat_p.exists():
        meta = json.loads(raw_meta_p.read_text(encoding="utf-8"))
        n_days = int(meta["n_days"])
        grid_shape = (int(meta["grid_shape"][0]), int(meta["grid_shape"][1]))
        ch_names = list(meta["spatial_channels"])
        offsets = np.asarray(meta.get("offsets", [0.0] * len(ch_names)), dtype=np.float32)
        mm = np.memmap(raw_dat_p, dtype=np.dtype(meta.get("dtype", "float16")), mode="r", shape=(n_days, len(ch_names), *grid_shape))
        sources.append({"mm": mm, "channels": ch_names, "offsets": offsets})
        doy_p = downscale_dir / "v2_raw_fp16_doy.npy"
        if doy_p.exists():
            doy_arr = np.load(doy_p).astype(np.float32)
            doy_names = list(meta.get("doy_channels", ["sin_doy", "cos_doy"]))

    ef_dir = downscale_dir / "extra_features"
    for sdir, meta_name in (
        (ef_dir / "mrms_precip", "mrms_meta.json"),
        (ef_dir / "s1_sar", "meta.json"),
        (ef_dir / "swir_flux", "meta.json"),
    ):
        mp = sdir / meta_name
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        dat_p = sdir / str(meta["dat_file"])
        if not dat_p.exists():
            continue
        ch_names = list(meta["channel_names"])
        sd_n_days = int(meta["n_days"])
        sd_shape = (int(meta["grid_shape"][0]), int(meta["grid_shape"][1]))
        if n_days == 0:
            n_days, grid_shape = sd_n_days, sd_shape
        mm = np.memmap(dat_p, dtype=np.dtype(meta.get("dtype", "float16")), mode="r", shape=(sd_n_days, len(ch_names), *sd_shape))
        sources.append({"mm": mm, "channels": ch_names, "offsets": None})

    return sources, doy_arr, doy_names, n_days, grid_shape


def _extract_day_land_dict(
    t: int,
    sources: list[dict[str, Any]],
    doy_arr: np.ndarray | None,
    doy_names: list[str],
    land_r: np.ndarray,
    land_c: np.ndarray,
    needed_base: set[str],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for src in sources:
        mm = src["mm"]
        offs = src["offsets"]
        slab = mm[t]
        for j, name in enumerate(src["channels"]):
            if name in needed_base or (name == "sm_surface" and "smap" in needed_base):
                vals = slab[j, land_r, land_c].astype(np.float32, copy=False)
                if offs is not None and float(offs[j]) != 0.0:
                    vals = vals + float(offs[j])
                if name in needed_base:
                    out[name] = vals
                if name == "sm_surface" and "smap" in needed_base:
                    out["smap"] = vals
    if doy_arr is not None:
        t_clip = min(max(t, 0), len(doy_arr) - 1)
        n_land = len(land_r)
        for j, name in enumerate(doy_names):
            if name in needed_base and j < doy_arr.shape[1]:
                out[name] = np.full(n_land, float(doy_arr[t_clip, j]), dtype=np.float32)
    return out


def _run_lgbm_feature_and_predict_gpu(
    *,
    dev: torch.device,
    t_total: int,
    h: int,
    w: int,
    land_r: np.ndarray,
    land_c: np.ndarray,
    sources: list[dict[str, Any]],
    doy_arr: np.ndarray | None,
    doy_names: list[str],
    x_cols: list[str],
    pxanom_cols: list[str],
    ewm_specs: list[tuple[str, int, str]],
    ewm_targets: list[str],
    needed_base: set[str],
    sampled_set: set[int],
    n_samp: int,
    boosters: dict[int, lgb.Booster],
    raw_lgbm_sampled: dict[int, np.ndarray],
    plog: Path,
    sta_land_valid: np.ndarray | None = None,
    valid_sta_m: np.ndarray | None = None,
    raw_lgbm_sta_all: dict[int, np.ndarray] | None = None,
) -> None:
    """GPU-accelerated pxanom, causal EWM, and LightGBM tree-ensemble inference."""
    n_land = len(land_r)
    land_flat_t = torch.as_tensor(land_r.astype(np.int64) * w + land_c.astype(np.int64), dtype=torch.int64, device=dev)
    has_sta_all = (
        raw_lgbm_sta_all is not None
        and sta_land_valid is not None
        and valid_sta_m is not None
        and len(sta_land_valid) > 0
    )
    sta_land_valid_t = (
        torch.as_tensor(sta_land_valid, dtype=torch.int64, device=dev) if has_sta_all else None
    )

    # Spatial channel slots (excluding doy_names, which are scalar-per-day)
    doy_set = set(doy_names) if doy_arr is not None else set()
    all_spatial_needed = sorted((needed_base | set(pxanom_cols)) - doy_set)
    slot_of = {name: i for i, name in enumerate(all_spatial_needed)}
    n_slots = len(all_spatial_needed)

    def _build_src_plan(target_names: set[str]) -> list[tuple[Any, list[int], torch.Tensor, torch.Tensor | None]]:
        plan = []
        for src in sources:
            offs = src["offsets"]
            ch_idx: list[int] = []
            dst_idx: list[int] = []
            ch_offs: list[float] = []
            for j, name in enumerate(src["channels"]):
                off_val = float(offs[j]) if offs is not None else 0.0
                if name in target_names and name in slot_of:
                    ch_idx.append(j)
                    dst_idx.append(slot_of[name])
                    ch_offs.append(off_val)
                if name == "sm_surface" and "smap" in target_names and "smap" in slot_of:
                    ch_idx.append(j)
                    dst_idx.append(slot_of["smap"])
                    ch_offs.append(off_val)
            if ch_idx:
                dst_t = torch.as_tensor(dst_idx, dtype=torch.int64, device=dev)
                off_t = (
                    torch.as_tensor(ch_offs, dtype=torch.float32, device=dev).unsqueeze(1)
                    if any(v != 0.0 for v in ch_offs)
                    else None
                )
                plan.append((src["mm"], ch_idx, dst_t, off_t))
        return plan

    def _load_day_slots(
        t_val: int,
        plan: list[tuple[Any, list[int], torch.Tensor, torch.Tensor | None]],
        buf: torch.Tensor,
    ) -> None:
        buf.fill_(float("nan"))
        for mm, ch_idx, dst_t, off_t in plan:
            arr_np = np.asarray(mm[t_val, ch_idx])
            t_gpu = torch.from_numpy(arr_np).to(dev, non_blocking=True).reshape(len(ch_idx), h * w)[:, land_flat_t].float()
            if off_t is not None:
                t_gpu = t_gpu + off_t
            buf[dst_t] = t_gpu
        if doy_arr is not None:
            t_clip = min(max(t_val, 0), len(doy_arr) - 1)
            for j, name in enumerate(doy_names):
                if name in slot_of and j < doy_arr.shape[1]:
                    buf[slot_of[name]].fill_(float(doy_arr[t_clip, j]))

    day_buf = torch.empty((max(1, n_slots), n_land), dtype=torch.float32, device=dev)

    # Pass 1: pixel means for *_pxanom
    px_mean_gpu: torch.Tensor | None = None
    if pxanom_cols:
        px_plan = _build_src_plan(set(pxanom_cols))
        px_slot_idx = torch.as_tensor([slot_of[b] for b in pxanom_cols if b in slot_of], dtype=torch.int64, device=dev)
        px_sum = torch.zeros((len(px_slot_idx), n_land), dtype=torch.float64, device=dev)
        px_cnt = torch.zeros((len(px_slot_idx), n_land), dtype=torch.int32, device=dev)
        _log_progress(plog, f"[lgbm-prep][GPU] Computing pixel means across {t_total} days for {len(pxanom_cols)} pxanom cols...")
        with torch.inference_mode():
            for t_val in range(t_total):
                _load_day_slots(t_val, px_plan, day_buf)
                vals = day_buf[px_slot_idx]
                fin = torch.isfinite(vals)
                px_sum += torch.where(fin, vals.double(), 0.0)
                px_cnt += fin.int()
            px_mean_gpu = torch.where(px_cnt > 0, px_sum / px_cnt.clamp(min=1), 0.0).float()
        del px_sum, px_cnt

    # Pass 2: causal EWM + feature assembly + GPU LightGBM inference
    infer_plan = _build_src_plan(needed_base)
    predictors = {k: TorchLGBMPredictor(b, device=dev) for k, b in boosters.items()}

    ewm_target_slots = [slot_of[b] for b in ewm_targets if b in slot_of]
    ewm_target_pos = {b: i for i, b in enumerate(ewm_targets) if b in slot_of}
    n_ewm_t = len(ewm_target_slots)
    n_spans = len(EWM_SPANS)
    span_pos = {sp: i for i, sp in enumerate(EWM_SPANS)}
    if n_ewm_t > 0:
        ewm_target_slot_t = torch.as_tensor(ewm_target_slots, dtype=torch.int64, device=dev)
        ewm_num = torch.zeros((n_ewm_t, n_spans, n_land), dtype=torch.float32, device=dev)
        ewm_den = torch.zeros((n_ewm_t, n_spans, n_land), dtype=torch.float32, device=dev)
        one_m_t = torch.tensor([1.0 - 2.0 / (sp + 1.0) for sp in EWM_SPANS], dtype=torch.float32, device=dev).view(1, n_spans, 1)
    else:
        ewm_target_slot_t = None
        ewm_num = None
        ewm_den = None
        one_m_t = None

    col_to_idx = {c: i for i, c in enumerate(x_cols)}
    base_dst = [j for c, j in col_to_idx.items() if c in slot_of]
    base_src = [slot_of[c] for c in col_to_idx if c in slot_of]
    base_dst_t = torch.as_tensor(base_dst, dtype=torch.int64, device=dev) if base_dst else None
    base_src_t = torch.as_tensor(base_src, dtype=torch.int64, device=dev) if base_src else None

    doy_dst_list: list[tuple[int, int]] = []
    if doy_arr is not None:
        for j_d, name in enumerate(doy_names):
            if name in col_to_idx and j_d < doy_arr.shape[1]:
                doy_dst_list.append((col_to_idx[name], j_d))

    px_dst = [col_to_idx[f"{b}_pxanom"] for b in pxanom_cols if f"{b}_pxanom" in col_to_idx and b in slot_of]
    px_mean_rows = [i for i, b in enumerate(pxanom_cols) if f"{b}_pxanom" in col_to_idx and b in slot_of]
    px_src_slots = [slot_of[b] for b in pxanom_cols if f"{b}_pxanom" in col_to_idx and b in slot_of]
    px_dst_t = torch.as_tensor(px_dst, dtype=torch.int64, device=dev) if px_dst else None
    px_mean_rows_t = torch.as_tensor(px_mean_rows, dtype=torch.int64, device=dev) if px_mean_rows else None
    px_src_slots_t = torch.as_tensor(px_src_slots, dtype=torch.int64, device=dev) if px_src_slots else None

    ewm_dst = []
    ewm_flat = []
    for b, sp, cname in ewm_specs:
        if cname in col_to_idx and b in ewm_target_pos and sp in span_pos:
            ewm_dst.append(col_to_idx[cname])
            ewm_flat.append(ewm_target_pos[b] * n_spans + span_pos[sp])
    ewm_dst_t = torch.as_tensor(ewm_dst, dtype=torch.int64, device=dev) if ewm_dst else None
    ewm_flat_t = torch.as_tensor(ewm_flat, dtype=torch.int64, device=dev) if ewm_flat else None

    X_gpu = torch.empty((n_land, len(x_cols)), dtype=torch.float32, device=dev)
    samp_pos = 0
    _log_progress(plog, f"[lgbm-infer][GPU] Streaming causal EWM & predicting {n_samp} sampled days...")
    with torch.inference_mode():
        for t_val in range(t_total):
            _load_day_slots(t_val, infer_plan, day_buf)
            if ewm_target_slot_t is not None and ewm_num is not None and ewm_den is not None and one_m_t is not None:
                v_ewm = day_buf[ewm_target_slot_t]
                fin_ewm = torch.isfinite(v_ewm).unsqueeze(1)
                v_clean = torch.where(fin_ewm, v_ewm.unsqueeze(1), 0.0)
                ewm_num = torch.where(fin_ewm, one_m_t * ewm_num + v_clean, ewm_num)
                ewm_den = torch.where(fin_ewm, one_m_t * ewm_den + 1.0, ewm_den)

            if t_val in sampled_set:
                X_gpu.fill_(float("nan"))
                if base_dst_t is not None and base_src_t is not None:
                    X_gpu[:, base_dst_t] = day_buf[base_src_t].T
                if doy_arr is not None and doy_dst_list:
                    t_clip = min(max(t_val, 0), len(doy_arr) - 1)
                    for col_j, doy_j in doy_dst_list:
                        X_gpu[:, col_j] = float(doy_arr[t_clip, doy_j])
                if px_dst_t is not None and px_mean_gpu is not None and px_mean_rows_t is not None and px_src_slots_t is not None:
                    X_gpu[:, px_dst_t] = (day_buf[px_src_slots_t] - px_mean_gpu[px_mean_rows_t]).T
                if ewm_dst_t is not None and ewm_flat_t is not None and ewm_num is not None and ewm_den is not None:
                    ewm_val = torch.where(ewm_den > 0.0, ewm_num / ewm_den.clamp(min=1e-12), float("nan"))
                    X_gpu[:, ewm_dst_t] = ewm_val.reshape(n_ewm_t * n_spans, n_land)[ewm_flat_t].T

                for k, pred_fn in predictors.items():
                    pred_gpu = pred_fn.predict_tensor(X_gpu)
                    raw_lgbm_sampled[k][samp_pos] = pred_gpu.half().cpu().numpy()
                    if has_sta_all and sta_land_valid_t is not None and raw_lgbm_sta_all is not None and valid_sta_m is not None:
                        raw_lgbm_sta_all[k][t_val, valid_sta_m] = pred_gpu[sta_land_valid_t].float().cpu().numpy()
                samp_pos += 1
                if samp_pos % 100 == 0 or samp_pos == n_samp:
                    _log_progress(plog, f"[lgbm-infer][GPU] [{samp_pos}/{n_samp} | {100.0 * samp_pos / n_samp:.1f}%]")
            elif has_sta_all and sta_land_valid_t is not None and raw_lgbm_sta_all is not None and valid_sta_m is not None:
                n_s_v = int(len(sta_land_valid_t))
                X_sta_gpu = torch.empty((n_s_v, len(x_cols)), dtype=torch.float32, device=dev)
                X_sta_gpu.fill_(float("nan"))
                if base_dst_t is not None and base_src_t is not None:
                    X_sta_gpu[:, base_dst_t] = day_buf[base_src_t][:, sta_land_valid_t].T
                if doy_arr is not None and doy_dst_list:
                    t_clip = min(max(t_val, 0), len(doy_arr) - 1)
                    for col_j, doy_j in doy_dst_list:
                        X_sta_gpu[:, col_j] = float(doy_arr[t_clip, doy_j])
                if px_dst_t is not None and px_mean_gpu is not None and px_mean_rows_t is not None and px_src_slots_t is not None:
                    X_sta_gpu[:, px_dst_t] = (day_buf[px_src_slots_t][:, sta_land_valid_t] - px_mean_gpu[px_mean_rows_t][:, sta_land_valid_t]).T
                if ewm_dst_t is not None and ewm_flat_t is not None and ewm_num is not None and ewm_den is not None:
                    ewm_s = torch.where(ewm_den[:, :, sta_land_valid_t] > 0.0, ewm_num[:, :, sta_land_valid_t] / ewm_den[:, :, sta_land_valid_t].clamp(min=1e-12), float("nan"))
                    X_sta_gpu[:, ewm_dst_t] = ewm_s.reshape(n_ewm_t * n_spans, n_s_v).T
                for k, pred_fn in predictors.items():
                    raw_lgbm_sta_all[k][t_val, valid_sta_m] = pred_fn.predict_tensor(X_sta_gpu).float().cpu().numpy()

    del day_buf, px_mean_gpu, ewm_num, ewm_den, X_gpu, predictors, land_flat_t
    torch.cuda.empty_cache()


def _evaluate_six_gates(
    df_new: pd.DataFrame,
    df_ref: pd.DataFrame,
    r2_9km_new: float,
    champ_ubrmse: float,
    champ_bias: float,
    champ_r2_9km: float,
    champ_fold_ubrmse: dict[int, float] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    e_new = (df_new["pred_cal"] - df_new["obs"]).to_numpy(np.float64)
    bias_new = float(np.mean(e_new))
    ub_new = ubrmse(e_new)

    decomp = compute_error_decomposition(df_new, ref_df=df_ref, n_boot=n_boot, seed=seed)
    ci95 = decomp.get("delta_ubrmse_ci95", [float("nan"), float("nan")])

    # Gate 1: mean held-out cal_ubRMSE improvement <= -0.0015 on >= 4/5 folds
    fold_deltas: dict[int, float] = {}
    n_folds_beating = 0
    for k in sorted(df_new["fold"].unique().tolist()):
        k_i = int(k)
        sub_n = df_new[df_new["fold"] == k_i]
        ub_n_k = ubrmse((sub_n["pred_cal"] - sub_n["obs"]).to_numpy(np.float64))
        if champ_fold_ubrmse is not None and k_i in champ_fold_ubrmse:
            ub_r_k = float(champ_fold_ubrmse[k_i])
        else:
            sub_r = df_ref[df_ref["fold"] == k_i]
            ref_col = "pred_cal" if "pred_cal" in sub_r.columns else "pred"
            ub_r_k = ubrmse((sub_r[ref_col] - sub_r["obs"]).to_numpy(np.float64))
        d_k = ub_n_k - ub_r_k
        fold_deltas[k_i] = float(d_k)
        if d_k <= -0.0015:
            n_folds_beating += 1
    mean_fold_delta = float(np.mean(list(fold_deltas.values()))) if fold_deltas else float("nan")
    gate1 = bool(mean_fold_delta <= -0.0015 and n_folds_beating >= 4)

    # Gate 2: SOILSCAPE-1-cluster 95% CI excludes 0
    gate2 = bool(np.isfinite(ci95[1]) and float(ci95[1]) < 0.0)

    # Gate 3: |Bias_new| - |Bias_champ| <= 0.003
    bias_diff = abs(bias_new) - abs(champ_bias)
    gate3 = bool(bias_diff <= 0.003)

    # Gate 4: R2_9km_champ - R2_9km_new <= 0.01
    r2_9km_drop = float(champ_r2_9km - r2_9km_new)
    gate4 = bool(np.isfinite(r2_9km_new) and r2_9km_drop <= 0.01)

    # Gate 5: Zero regression on any individual network
    ref_col = "pred_cal" if "pred_cal" in df_ref.columns else "pred"
    net_metrics: dict[str, dict[str, float]] = {}
    gate5 = True
    all_nets = sorted(
        set(df_new["network"].dropna().astype(str).unique())
        | set(df_ref["network"].dropna().astype(str).unique())
    )
    for net in all_nets:
        sn = df_new[df_new["network"] == net]
        sr = df_ref[df_ref["network"] == net]
        if sn.empty or sr.empty:
            continue
        u_n = ubrmse((sn["pred_cal"] - sn["obs"]).to_numpy(np.float64))
        u_r = ubrmse((sr[ref_col] - sr["obs"]).to_numpy(np.float64))
        net_metrics[net] = {"new_ubrmse": u_n, "champ_ubrmse": u_r, "delta": u_n - u_r}
        if u_n > u_r + 1e-6:
            gate5 = False

    # Gate 6: §5 error decomposition
    gate6 = bool("within_ubrmse" in decomp and "between_std" in decomp)

    all_pass = bool(gate1 and gate2 and gate3 and gate5 and gate6)
    return {
        "all_gates_pass": all_pass,
        "summary": {
            "cal_ubrmse": ub_new,
            "champ_ubrmse": champ_ubrmse,
            "delta_ubrmse": ub_new - champ_ubrmse,
            "bias": bias_new,
            "champ_bias": champ_bias,
            "r2_9km": r2_9km_new,
            "champ_r2_9km": champ_r2_9km,
            "within_ubrmse": float(decomp.get("within_ubrmse", float("nan"))),
            "between_std": float(decomp.get("between_std", float("nan"))),
            "do_no_harm_stations": decomp.get("do_no_harm_stations"),
            "total_stations": decomp.get("total_stations"),
            "delta_ubrmse_ci95": ci95,
        },
        "gates": {
            "gate1_fold_improvement": {"pass": gate1, "n_folds_beating": n_folds_beating, "mean_delta": mean_fold_delta, "fold_deltas": fold_deltas},
            "gate2_cluster_bootstrap_ci95": {"pass": gate2, "ci95": ci95},
            "gate3_bias_stability": {"pass": gate3, "abs_bias_diff": bias_diff, "bias_new": bias_new},
            "gate4_r2_9km": {"pass": gate4, "blocking": False, "r2_9km_new": r2_9km_new, "r2_9km_drop": r2_9km_drop},
            "gate5_network_non_regression": {"pass": gate5, "networks": net_metrics},
            "gate6_error_decomposition": {"pass": gate6, "decomposition": decomp},
        },
    }


def run_fullmap_promotion_gate(
    hybrid_dir: str | Path,
    exp_id: str,
    ckpt_root: str | Path,
    sweep_config: str | Path | None = Path("configs/colab_pruned_sweep.yaml"),
    compiled_dir: str | Path | None = None,
    downscale_dir: str | Path | None = None,
    region_config: str | Path | None = None,
    locked_champ_dir: str | Path = DEFAULT_LOCKED_CHAMP_PREDS,
    stride: int = 5,
    batch_size: int = 16,
    n_folds: int = 5,
    tag: str = "",
    device: str = "auto",
    champ_ubrmse: float = 0.06829,
    champ_bias: float = 0.00518,
    champ_r2_9km: float = 0.7517,
    progress_log_path: str | Path = Path("/tmp/thesis_sm_progress.log"),
) -> dict[str, Any]:
    """Run full-map `mu_hat_UNet(pixel)` & `R2_9km` promotion-gate audit on an EXP-05A hybrid."""
    bootstrap_environment()
    t0 = time.perf_counter()
    hdir = Path(hybrid_dir)
    if region_config is not None:
        rpaths = resolve_region_data_paths(region_config)
        cdir = Path(compiled_dir) if compiled_dir is not None else rpaths["compiled_dir"]
        ddir = Path(downscale_dir) if downscale_dir is not None else rpaths["downscale_dir"]
    else:
        cdir = Path(compiled_dir) if compiled_dir is not None else Path("Data/Oklahoma/Compiled")
        ddir = Path(downscale_dir) if downscale_dir is not None else Path("Data/Oklahoma/Compiled/downscale")
    ckpt_dir = Path(ckpt_root)
    plog = Path(progress_log_path)

    _log_progress(plog, f"=== EXP-05A Full-Map Promotion Gate (hybrid={hdir}, exp_id={exp_id}, stride={stride}) ===", mode="w")
    print(f"Starting EXP-05A full-map gate audit (progress -> {plog})", flush=True)

    rep = json.loads((hdir / "exp05a_report.json").read_text(encoding="utf-8"))
    x_cols: list[str] = list(rep["feature_cols"])
    chosen_w: dict[int, float] = {int(k): float(v) for k, v in rep["chosen_weights"].items()}

    boosters: dict[int, lgb.Booster] = {}
    for k in range(n_folds):
        bp = hdir / f"lgbm_fold_{k}.txt"
        if not bp.exists():
            raise FileNotFoundError(f"Missing saved LightGBM booster {bp}. Re-run train-exp05a-hybrid first.")
        boosters[k] = lgb.Booster(model_file=str(bp))

    exp_cfg = _resolve_exp_config(
        exp_id,
        Path(sweep_config) if sweep_config else None,
        cdir,
        ddir,
        region_config=region_config,
    )
    dev = get_device(None if device in (None, "", "auto") else device)
    use_amp = bool(exp_cfg.runtime.use_amp and dev.type == "cuda")

    meta = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))
    t_total = int(meta["n_days"])
    h, w = int(meta["grid_shape"][0]), int(meta["grid_shape"][1])
    dyn_names = list(meta["dynamic_base_names"])
    static_names = list(meta["static_names"])
    i_sm = dyn_names.index("sm_surface")

    valid_mask = np.load(ddir / "valid_land_mask.npy").astype(bool)
    land_r, land_c = np.where(valid_mask)
    n_land = int(len(land_r))
    static_arr = np.load(cdir / "static_1km.npy").astype(np.float32)
    theta_sat_land = static_arr[static_names.index("theta_sat"), land_r, land_c].astype(np.float32)

    sampled_days = np.arange(0, t_total, max(1, int(stride)), dtype=np.int32)
    sampled_set = set(sampled_days.tolist())
    n_samp = len(sampled_days)

    # 1. Load SMAP 9 km reference for sampled days (prefer v2_raw_fp16.dat so dynamic_base.dat can be freed on Colab)
    sources, doy_arr, doy_names, _, _ = _open_memmap_sources(ddir)
    smap_sampled = np.empty((n_samp, h, w), dtype=np.float32)
    v2_src = next((s for s in sources if "sm_surface" in s["channels"]), None)
    if v2_src is not None:
        sm_ch_idx = v2_src["channels"].index("sm_surface")
        sm_off = float(v2_src["offsets"][sm_ch_idx])
        sm_mm = v2_src["mm"]
        for idx_t, t_val in enumerate(sampled_days.tolist()):
            sm_raw = np.asarray(sm_mm[t_val, sm_ch_idx], dtype=np.float32)
            if sm_off != 0.0:
                sm_raw = sm_raw + sm_off
            smap_sampled[idx_t] = np.where(valid_mask, sm_raw, np.nan)
    else:
        dyn_mm = open_dynamic_base_memmap(cdir, meta, mode="r")
        try:
            for idx_t, t_val in enumerate(sampled_days.tolist()):
                smap_sampled[idx_t] = np.where(valid_mask, dyn_mm[t_val, i_sm], np.nan)
        finally:
            del dyn_mm

    # 2. Precompute full-map LGBM feature means & causal EWM across all days, predicting on sampled days
    pxanom_cols = [c[:-7] for c in x_cols if c.endswith("_pxanom")]
    ewm_specs: list[tuple[str, int, str]] = []
    for c in x_cols:
        for sp in EWM_SPANS:
            suf = f"_ewm{sp}"
            if c.endswith(suf):
                ewm_specs.append((c[: -len(suf)], sp, c))
                break
    ewm_targets = sorted({b for b, _, _ in ewm_specs})
    needed_base = {c for c in x_cols if not c.endswith("_pxanom") and not any(c.endswith(f"_ewm{sp}") for sp in EWM_SPANS)}
    needed_base.update(pxanom_cols)
    needed_base.update(ewm_targets)

    dead_map = load_config(region_config).ground.dead_stations if region_config is not None else {}
    hyb_dfs = [pd.read_parquet(hdir / f"preds_fold_{k}.parquet") for k in range(n_folds)]
    non_empty_hyb = [d for d in hyb_dfs if not d.empty]
    df_hyb = filter_dead_stations(pd.concat(non_empty_hyb if non_empty_hyb else hyb_dfs, ignore_index=True), dead_map)

    land_idx_grid = np.full((h, w), -1, dtype=np.int64)
    land_idx_grid[land_r, land_c] = np.arange(n_land, dtype=np.int64)
    if len(df_hyb) > 0:
        uniq_rc, inv_sta = np.unique(df_hyb[["row", "col"]].to_numpy(np.int64), axis=0, return_inverse=True)
        sta_land_idx = land_idx_grid[np.clip(uniq_rc[:, 0], 0, h - 1), np.clip(uniq_rc[:, 1], 0, w - 1)]
        in_bounds = (uniq_rc[:, 0] >= 0) & (uniq_rc[:, 0] < h) & (uniq_rc[:, 1] >= 0) & (uniq_rc[:, 1] < w)
        sta_land_idx = np.where(in_bounds, sta_land_idx, -1)
    else:
        uniq_rc = np.zeros((0, 2), dtype=np.int64)
        inv_sta = np.zeros(0, dtype=np.int64)
        sta_land_idx = np.zeros(0, dtype=np.int64)
    valid_sta_m = sta_land_idx >= 0
    sta_land_valid = sta_land_idx[valid_sta_m]
    n_sta = len(uniq_rc)
    raw_lgbm_sta_all = {k: np.full((t_total, n_sta), np.nan, dtype=np.float32) for k in range(n_folds)}

    raw_lgbm_sampled = {k: np.empty((n_samp, n_land), dtype=np.float16) for k in range(n_folds)}
    if dev.type == "cuda":
        _run_lgbm_feature_and_predict_gpu(
            dev=dev,
            t_total=t_total,
            h=h,
            w=w,
            land_r=land_r,
            land_c=land_c,
            sources=sources,
            doy_arr=doy_arr,
            doy_names=doy_names,
            x_cols=x_cols,
            pxanom_cols=pxanom_cols,
            ewm_specs=ewm_specs,
            ewm_targets=ewm_targets,
            needed_base=needed_base,
            sampled_set=sampled_set,
            n_samp=n_samp,
            boosters=boosters,
            raw_lgbm_sampled=raw_lgbm_sampled,
            plog=plog,
            sta_land_valid=sta_land_valid,
            valid_sta_m=valid_sta_m,
            raw_lgbm_sta_all=raw_lgbm_sta_all,
        )
    else:
        px_sum = {b: np.zeros(n_land, dtype=np.float64) for b in pxanom_cols}
        px_cnt = {b: np.zeros(n_land, dtype=np.int32) for b in pxanom_cols}

        _log_progress(plog, f"[lgbm-prep] Computing pixel means across {t_total} days for {len(pxanom_cols)} pxanom cols...")
        for t_val in range(t_total):
            day_d = _extract_day_land_dict(t_val, sources, doy_arr, doy_names, land_r, land_c, set(pxanom_cols))
            for b in pxanom_cols:
                if b in day_d:
                    v = day_d[b]
                    fin = np.isfinite(v)
                    px_sum[b][fin] += v[fin]
                    px_cnt[b][fin] += 1
        px_mean = {b: np.where(px_cnt[b] > 0, px_sum[b] / np.maximum(px_cnt[b], 1), 0.0).astype(np.float32) for b in pxanom_cols}

        # Causal EWM state per (target, span)
        ewm_num: dict[tuple[str, int], np.ndarray] = {}
        ewm_den: dict[tuple[str, int], np.ndarray] = {}
        for b, sp, _ in ewm_specs:
            ewm_num[(b, sp)] = np.zeros(n_land, dtype=np.float32)
            ewm_den[(b, sp)] = np.zeros(n_land, dtype=np.float32)

        col_to_idx = {c: i for i, c in enumerate(x_cols)}
        X_buf = np.full((n_land, len(x_cols)), np.nan, dtype=np.float32)

        samp_pos = 0
        _log_progress(plog, f"[lgbm-infer] Streaming causal EWM & predicting {n_samp} sampled days...")
        for t_val in range(t_total):
            day_d = _extract_day_land_dict(t_val, sources, doy_arr, doy_names, land_r, land_c, needed_base)
            for b in ewm_targets:
                if b not in day_d:
                    continue
                v = day_d[b]
                fin = np.isfinite(v)
                for sp in EWM_SPANS:
                    if (b, sp) not in ewm_num:
                        continue
                    alpha = np.float32(2.0 / (sp + 1.0))
                    one_m = np.float32(1.0 - alpha)
                    num = ewm_num[(b, sp)]
                    den = ewm_den[(b, sp)]
                    num[fin] = one_m * num[fin] + v[fin]
                    den[fin] = one_m * den[fin] + np.float32(1.0)

            if t_val in sampled_set:
                X_buf.fill(np.nan)
                for c, j in col_to_idx.items():
                    if c in day_d:
                        X_buf[:, j] = day_d[c]
                for b in pxanom_cols:
                    cname = f"{b}_pxanom"
                    if cname in col_to_idx and b in day_d:
                        X_buf[:, col_to_idx[cname]] = day_d[b] - px_mean[b]
                for b, sp, cname in ewm_specs:
                    if cname in col_to_idx:
                        den = ewm_den[(b, sp)]
                        num = ewm_num[(b, sp)]
                        X_buf[:, col_to_idx[cname]] = np.where(den > 0.0, num / np.maximum(den, 1e-12), np.nan)

                for k in range(n_folds):
                    pred_np = boosters[k].predict(X_buf).astype(np.float32)
                    raw_lgbm_sampled[k][samp_pos] = pred_np.astype(np.float16)
                    if len(sta_land_valid) > 0:
                        raw_lgbm_sta_all[k][t_val, valid_sta_m] = pred_np[sta_land_valid]
                samp_pos += 1
                if samp_pos % 100 == 0 or samp_pos == n_samp:
                    _log_progress(plog, f"[lgbm-infer] [{samp_pos}/{n_samp} | {100.0 * samp_pos / n_samp:.1f}%]")
            elif len(sta_land_valid) > 0:
                X_sta_buf = np.full((len(sta_land_valid), len(x_cols)), np.nan, dtype=np.float32)
                for c, j in col_to_idx.items():
                    if c in day_d:
                        X_sta_buf[:, j] = day_d[c][sta_land_valid]
                for b in pxanom_cols:
                    cname = f"{b}_pxanom"
                    if cname in col_to_idx and b in day_d:
                        X_sta_buf[:, col_to_idx[cname]] = day_d[b][sta_land_valid] - px_mean[b][sta_land_valid]
                for b, sp, cname in ewm_specs:
                    if cname in col_to_idx:
                        den_s = ewm_den[(b, sp)][sta_land_valid]
                        num_s = ewm_num[(b, sp)][sta_land_valid]
                        X_sta_buf[:, col_to_idx[cname]] = np.where(den_s > 0.0, num_s / np.maximum(den_s, 1e-12), np.nan)
                for k in range(n_folds):
                    raw_lgbm_sta_all[k][t_val, valid_sta_m] = boosters[k].predict(X_sta_buf).astype(np.float32)

    # 3. U-Net full-grid inference + 9 km & porosity evaluation per fold
    mu_unet_maps: dict[int, np.ndarray] = {}
    mu_lgbm_maps: dict[int, np.ndarray] = {}
    spca_params: dict[int, tuple[str, np.ndarray, np.ndarray]] = {}
    fold_r2_9km: dict[int, float] = {}
    fold_unet_r2_9km: dict[int, float] = {}
    total_por_viol = 0
    total_por_count = 0
    eff_tag = tag if tag else ("_film_spca_sfam" if exp_id == "exp00_v2" else "")

    for k in range(n_folds):
        ckpt_p = ckpt_dir / f"cv5_fold_{k}{eff_tag}" / "best.pt"
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")
        ckpt = load_checkpoint(ckpt_p, map_location="cpu")
        cfg_k = copy.deepcopy(exp_cfg)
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
            spca_mode=cfg_k.v2.spca_mode,
            extra_feature_dir=cfg_k.v2.extra_feature_dir,
            extra_feature_channels=cfg_k.v2.extra_feature_channels,
            extra_sidecars=cfg_k.v2.extra_sidecars,
            extra_static_path=cfg_k.v2.extra_static_path,
            extra_static_channels=cfg_k.v2.extra_static_channels,
        )
        preproc = PixelZGPUInputPreprocessor(ds, device=dev, channels_last=use_cl, use_amp=use_amp)
        model = build_v2_model(cfg_k, device=dev, in_channels=ds.n_channels, dataset=ds)
        if use_cl:
            model = model.to(memory_format=torch.channels_last)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        ema = EMA(model, decay=cfg_k.v2.ema_decay)
        if ckpt.get("ema_state_dict"):
            ema.load_state_dict(ckpt["ema_state_dict"])

        is_multigroup = bool(cfg_k.v2.use_spca and cfg_k.v2.spca_mode != "binary")
        y_unet_land = np.empty((n_samp, n_land), dtype=np.float16)
        day_to_pos = {int(t): i for i, t in enumerate(sampled_days.tolist())}
        with torch.inference_mode():
            with ema.average_parameters(model):
                if is_multigroup:
                    spca_mod = getattr(unwrap_model(model), "spca", None)
                    if spca_mod is not None and hasattr(spca_mod, "get_group_params"):
                        sc_t, sh_t = spca_mod.get_group_params()
                        spca_params[k] = (
                            str(cfg_k.v2.spca_mode),
                            sc_t.detach().cpu().numpy().astype(np.float64),
                            sh_t.detach().cpu().numpy().astype(np.float64),
                        )
                for batch in ds.iter_full_grid_batches(sampled_days, batch_size=batch_size, pin_memory=(dev.type == "cuda")):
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
                    for b_i, d_val in enumerate(batch["day_idx"].tolist()):
                        y_unet_land[day_to_pos[int(d_val)]] = arr[b_i, land_r, land_c].astype(np.float16)

        mu_u_land = np.mean(y_unet_land.astype(np.float32), axis=0)
        mu_l_land = np.mean(raw_lgbm_sampled[k].astype(np.float32), axis=0)
        mu_map = np.full((h, w), np.nan, dtype=np.float32)
        mu_map[land_r, land_c] = mu_u_land
        mu_unet_maps[k] = mu_map
        mu_l_map = np.full((h, w), np.nan, dtype=np.float32)
        mu_l_map[land_r, land_c] = mu_l_land
        mu_lgbm_maps[k] = mu_l_map

        w_k = chosen_w[k]
        acc_9km = Streaming9kmAccumulator(block_size=9, min_valid_frac=0.5)
        acc_unet_9km = Streaming9kmAccumulator(block_size=9, min_valid_frac=0.5)
        grid_buf = np.full((h, w), np.nan, dtype=np.float32)
        unet_buf = np.full((h, w), np.nan, dtype=np.float32)
        for idx_t in range(n_samp):
            y_u_t = y_unet_land[idx_t].astype(np.float32)
            a_u = y_u_t - mu_u_land
            a_l = raw_lgbm_sampled[k][idx_t].astype(np.float32) - mu_l_land
            y_hyb = mu_u_land + (1.0 - w_k) * a_u + w_k * a_l
            total_por_viol += int(np.sum((y_hyb > theta_sat_land + 1e-4) | (y_hyb < 0.0)))
            total_por_count += n_land
            grid_buf[land_r, land_c] = y_hyb
            unet_buf[land_r, land_c] = y_u_t
            acc_9km.update(grid_buf, smap_sampled[idx_t], valid_mask)
            acc_unet_9km.update(unet_buf, smap_sampled[idx_t], valid_mask)
        c9 = acc_9km.finalize()
        fold_r2_9km[k] = float(c9["r2_9km"])
        fold_unet_r2_9km[k] = float(acc_unet_9km.finalize()["r2_9km"])
        del raw_lgbm_sampled[k], y_unet_land, model, ema
        _log_progress(plog, f"[fold {k + 1}/{n_folds}] full-map R2_9km={fold_r2_9km[k]:.4f} (unet_only={fold_unet_r2_9km[k]:.4f})")

    r2_9km_new = float(np.mean(list(fold_r2_9km.values())))
    r2_9km_unet_only = float(np.mean(list(fold_unet_r2_9km.values())))
    porosity_viol_rate = float(total_por_viol / max(total_por_count, 1))

    # 4. Re-score station-days with exact full-map mu_hat_UNet(pixel) and full-timeline centered a_lgbm
    mu_exact = np.empty(len(df_hyb), dtype=np.float64)
    a_lgbm_exact = df_hyb["a_lgbm"].to_numpy(np.float64).copy()
    for k in range(n_folds):
        mk = (df_hyb["fold"].to_numpy(np.int64) == k)
        if not np.any(mk):
            continue
        r_idx = df_hyb.loc[mk, "row"].to_numpy(np.int64)
        c_idx = df_hyb.loc[mk, "col"].to_numpy(np.int64)
        t_idx_k = np.clip(df_hyb.loc[mk, "time_idx"].to_numpy(np.int64), 0, t_total - 1)
        mu_phys_k = mu_unet_maps[k][r_idx, c_idx].astype(np.float64)
        if k in spca_params:
            spca_mode_k, sc_k, sh_k = spca_params[k]
            sub_k = df_hyb.loc[mk]
            nets_k = sub_k["network"] if "network" in sub_k.columns else [""] * len(sub_k)
            w_obs = compute_obs_weight_matrix(nets_k, sub_k["sensor"], spca_mode_k)
            eff_sc = w_obs @ sc_k
            eff_sh = w_obs @ sh_k
            mu_exact[mk] = mu_phys_k * eff_sc + eff_sh
        else:
            mu_exact[mk] = mu_phys_k
        if n_sta > 0:
            sp_idx_k = inv_sta[mk]
            raw_sta_k = raw_lgbm_sta_all[k][t_idx_k, sp_idx_k].astype(np.float64)
            mu_l_sta_k = mu_lgbm_maps[k][r_idx, c_idx].astype(np.float64)
            cand_a_l = raw_sta_k - mu_l_sta_k
            fin_al = np.isfinite(cand_a_l)
            a_lgbm_exact[mk] = np.where(fin_al, cand_a_l, a_lgbm_exact[mk])

    # Reconstruct base neural prediction U = mu_old + a_unet, then re-center with mu_exact
    u_orig = df_hyb["mu_unet_pixel"].to_numpy(np.float64) + df_hyb["a_unet"].to_numpy(np.float64)
    a_unet_exact = u_orig - mu_exact
    w_arr = np.array([chosen_w[int(k)] for k in df_hyb["fold"].to_numpy(np.int64)], dtype=np.float64)
    df_hyb["mu_unet_pixel"] = mu_exact
    df_hyb["a_unet"] = a_unet_exact
    df_hyb["a_lgbm"] = a_lgbm_exact
    df_hyb["pred_cal"] = mu_exact + (1.0 - w_arr) * a_unet_exact + w_arr * a_lgbm_exact

    lchamp = Path(locked_champ_dir)
    if not (lchamp / "preds_fold_0.parquet").exists() and (lchamp / "cv5" / "preds_fold_0.parquet").exists():
        lchamp = lchamp / "cv5"
    is_default_ok_champ = (region_config is None) and (Path(locked_champ_dir) == DEFAULT_LOCKED_CHAMP_PREDS)
    if (lchamp / "preds_fold_0.parquet").exists():
        ref_dfs = [pd.read_parquet(lchamp / f"preds_fold_{k}.parquet") for k in range(n_folds)]
        non_empty_ref = [d for d in ref_dfs if not d.empty]
        df_ref = pd.concat(non_empty_ref if non_empty_ref else ref_dfs, ignore_index=True)
        champ_fold_map = DEFAULT_CHAMP_FOLD_UBRMSE if is_default_ok_champ else None
    else:
        pdir = Path(rep.get("preds_dir", hdir))
        if not (pdir / "preds_fold_0.parquet").exists() and (pdir / "cv5" / "preds_fold_0.parquet").exists():
            pdir = pdir / "cv5"
        ref_dfs = [pd.read_parquet(pdir / f"preds_fold_{k}.parquet") for k in range(n_folds)]
        non_empty_ref = [d for d in ref_dfs if not d.empty]
        df_ref = pd.concat(non_empty_ref if non_empty_ref else ref_dfs, ignore_index=True)
        champ_fold_map = None

    df_ref = filter_dead_stations(df_ref, dead_map)

    if is_default_ok_champ:
        eff_champ_ubrmse = champ_ubrmse
        eff_champ_bias = champ_bias
        eff_champ_r2_9km = champ_r2_9km
    else:
        ref_col = "pred_cal" if "pred_cal" in df_ref.columns else "pred"
        e_ref = (df_ref[ref_col] - df_ref["obs"]).to_numpy(np.float64)
        eff_champ_ubrmse = ubrmse(e_ref)
        eff_champ_bias = float(np.mean(e_ref))
        eff_champ_r2_9km = r2_9km_unet_only

    gate_res = _evaluate_six_gates(
        df_new=df_hyb,
        df_ref=df_ref,
        r2_9km_new=r2_9km_new,
        champ_ubrmse=eff_champ_ubrmse,
        champ_bias=eff_champ_bias,
        champ_r2_9km=eff_champ_r2_9km,
        champ_fold_ubrmse=champ_fold_map,
    )
    gate_res["stride"] = int(stride)
    gate_res["n_sampled_days"] = int(n_samp)
    gate_res["fold_r2_9km"] = fold_r2_9km
    gate_res["r2_9km_unet_only"] = r2_9km_unet_only
    gate_res["fold_unet_r2_9km"] = fold_unet_r2_9km
    gate_res["porosity_violation_rate"] = porosity_viol_rate
    gate_res["elapsed_sec"] = float(time.perf_counter() - t0)

    tmp = hdir / ".full_promotion_gate_report.json.tmp"
    tmp.write_text(json.dumps(gate_res, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, hdir / "full_promotion_gate_report.json")
    _log_progress(plog, f"[DONE] all_gates_pass={gate_res['all_gates_pass']} R2_9km={r2_9km_new:.4f}")
    return gate_res


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="EXP-05A Full-Map mu_UNet & 9 km Promotion Gate Audit")
    ap.add_argument("--hybrid-dir", type=Path, required=True)
    ap.add_argument("--exp-id", type=str, required=True)
    ap.add_argument("--ckpt-root", type=Path, required=True)
    ap.add_argument("--sweep-config", type=Path, default=Path("configs/colab_pruned_sweep.yaml"))
    ap.add_argument("--region-config", type=Path, default=None, help="Optional region PipelineConfig YAML to resolve compiled/downscale/sidecar paths")
    ap.add_argument("--compiled-dir", type=Path, default=None)
    ap.add_argument("--downscale-dir", type=Path, default=None)
    ap.add_argument("--locked-champ-dir", type=Path, default=DEFAULT_LOCKED_CHAMP_PREDS)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args(argv)

    res = run_fullmap_promotion_gate(
        hybrid_dir=args.hybrid_dir,
        exp_id=args.exp_id,
        ckpt_root=args.ckpt_root,
        sweep_config=args.sweep_config,
        compiled_dir=args.compiled_dir,
        downscale_dir=args.downscale_dir,
        region_config=args.region_config,
        locked_champ_dir=args.locked_champ_dir,
        stride=args.stride,
        batch_size=args.batch_size,
        n_folds=args.n_folds,
        tag=args.tag,
        device=args.device,
    )
    s = res["summary"]
    g = res["gates"]
    print(f"\n=== EXP-05A Full-Map Promotion Gate: {'PASS' if res['all_gates_pass'] else 'FAIL'} ===")
    print(f"cal_ubRMSE : {s['cal_ubrmse']:.5f} (vs champ {s['champ_ubrmse']:.5f}, delta={s['delta_ubrmse']:+.5f})")
    print(f"within/btw : {s['within_ubrmse']:.5f} / {s['between_std']:.5f} | Bias={s['bias']:+.5f} | R2_9km={s['r2_9km']:.4f}")
    print(f"Gate 1 (folds): {g['gate1_fold_improvement']['pass']} ({g['gate1_fold_improvement']['n_folds_beating']}/5)")
    print(f"Gate 2 (CI95) : {g['gate2_cluster_bootstrap_ci95']['pass']} ({[round(x, 5) for x in s['delta_ubrmse_ci95']]})")
    print(f"Gate 3 (Bias) : {g['gate3_bias_stability']['pass']} (|diff|={g['gate3_bias_stability']['abs_bias_diff']:+.5f})")
    print(f"Gate 4 (9km)  : {g['gate4_r2_9km']['pass']} (drop={g['gate4_r2_9km']['r2_9km_drop']:+.4f}) [informational, non-blocking]")
    print(f"Gate 5 (Nets) : {g['gate5_network_non_regression']['pass']}")
    print(f"Gate 6 (Decomp): {g['gate6_error_decomposition']['pass']} | Do-No-Harm={s['do_no_harm_stations']}/{s['total_stations']}")


if __name__ == "__main__":
    main()
