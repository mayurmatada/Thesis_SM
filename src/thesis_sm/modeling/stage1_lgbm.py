"""Stage 1 fold-strict 9 km -> 1 km residual-corrected LightGBM proxy training, caching, and scoring."""

from __future__ import annotations

import datetime as dt
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from thesis_sm.eval.baselines import (
    Streaming9kmAccumulator,
    StreamingPorosityAccumulator,
    atomic_write_parquet,
    load_enriched_ground_obs,
)
from thesis_sm.eval.diagnostics import _atomic_write_json, build_run_manifest, evaluate_predictions_table
from thesis_sm.eval.metrics import compute_core_metrics
from thesis_sm.modeling.config import ExperimentConfig, Stage1LGBMConfig
from thesis_sm.modeling.runtime import FileProgressLogger, bootstrap_environment, peak_vram_gb
from thesis_sm.modeling.spatial_ops import (
    aggregate_9km_numpy,
    block_majority_fold,
    residual_correct_1km_proxy,
)

try:
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    import torch
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only fallback
    torch = None  # type: ignore[assignment]
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

EXCLUDED_SMAP_CHANNELS: tuple[str, ...] = ("sm_surface", "dSMAP_1d")

if _HAS_TRITON:

    @triton.jit
    def _lgbm_eval_kernel(
        X_ptr,
        Out_ptr,
        Feat_ptr,
        Thresh_ptr,
        Left_ptr,
        Right_ptr,
        Leaf_ptr,
        N_rows,
        N_FEAT: tl.constexpr,
        N_TREES: tl.constexpr,
        MAX_NODES: tl.constexpr,
        MAX_DEPTH: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = row_offs < N_rows
        acc = tl.zeros((BLOCK_N,), dtype=tl.float64)
        for t in range(N_TREES):
            tree_base = t * MAX_NODES
            node = tl.zeros((BLOCK_N,), dtype=tl.int32)
            for _ in range(MAX_DEPTH):
                idx = tree_base + node
                f = tl.load(Feat_ptr + idx)
                th = tl.load(Thresh_ptr + idx)
                l = tl.load(Left_ptr + idx)
                r = tl.load(Right_ptr + idx)
                x_val = tl.load(X_ptr + row_offs * N_FEAT + f, mask=mask, other=0.0).to(tl.float64)
                node = tl.where(x_val <= th, l, r)
            acc += tl.load(Leaf_ptr + tree_base + node).to(tl.float64)
        tl.store(Out_ptr + row_offs, acc.to(tl.float32), mask=mask)


class FastLGBMPredictor:
    """Exact Triton GPU LightGBM tree evaluator with verified parity and automatic CPU fallback."""

    def __init__(
        self,
        booster: lgb.Booster,
        n_features: int,
        n_jobs: int = 4,
        use_gpu: bool = True,
        max_tile_rows: int = 1_000_000,
    ) -> None:
        self.booster = booster
        self.n_features = int(n_features)
        self.n_jobs = int(n_jobs)
        self.max_tile_rows = int(max_tile_rows)
        self.backend = "cpu"
        self._verified = False
        self._gpu_state: dict[str, Any] | None = None

        if use_gpu and _HAS_TRITON:
            bootstrap_environment()
            if torch.cuda.is_available():
                try:
                    self._gpu_state = self._compile_gpu_tables(booster)
                    self.backend = "triton_gpu"
                except Exception:
                    self._gpu_state = None
                    self.backend = "cpu"

    @staticmethod
    def _compile_gpu_tables(booster: lgb.Booster) -> dict[str, Any]:
        dump = booster.dump_model()
        trees = dump["tree_info"]
        n_trees = len(trees)
        if n_trees == 0:
            raise ValueError("Booster contains zero trees.")
        max_nodes = max(2 * int(t["num_leaves"]) - 1 for t in trees)

        feat_arr = np.zeros((n_trees, max_nodes), dtype=np.int32)
        thresh_arr = np.zeros((n_trees, max_nodes), dtype=np.float64)
        left_arr = np.zeros((n_trees, max_nodes), dtype=np.int32)
        right_arr = np.zeros((n_trees, max_nodes), dtype=np.int32)
        leaf_val = np.zeros((n_trees, max_nodes), dtype=np.float64)
        observed_max_depth = 0

        for ti, tr in enumerate(trees):
            order: list[dict[str, Any]] = []

            def _assign(node: dict[str, Any], depth: int) -> int:
                nonlocal observed_max_depth
                if depth > observed_max_depth:
                    observed_max_depth = depth
                nid = len(order)
                order.append(node)
                if "split_feature" in node:
                    if node.get("decision_type", "<=") != "<=":
                        raise ValueError(f"Unsupported LightGBM decision_type: {node.get('decision_type')!r}")
                    l_id = _assign(node["left_child"], depth + 1)
                    r_id = _assign(node["right_child"], depth + 1)
                    feat_arr[ti, nid] = int(node["split_feature"])
                    thresh_arr[ti, nid] = float(node["threshold"])
                    left_arr[ti, nid] = l_id
                    right_arr[ti, nid] = r_id
                else:
                    leaf_val[ti, nid] = float(node["leaf_value"])
                    left_arr[ti, nid] = nid
                    right_arr[ti, nid] = nid
                return nid

            _assign(tr["tree_structure"], 0)

        dev = torch.device("cuda")
        return {
            "device": dev,
            "n_trees": n_trees,
            "max_nodes": max_nodes,
            "max_depth": max(1, observed_max_depth),
            "feat": torch.from_numpy(feat_arr.ravel()).to(dev),
            "thresh": torch.from_numpy(thresh_arr.ravel()).to(dev),
            "left": torch.from_numpy(left_arr.ravel()).to(dev),
            "right": torch.from_numpy(right_arr.ravel()).to(dev),
            "leaf": torch.from_numpy(leaf_val.ravel()).to(dev),
        }

    def _predict_triton(self, X_contig: np.ndarray) -> np.ndarray:
        assert self._gpu_state is not None
        st = self._gpu_state
        dev = st["device"]
        n_rows = int(X_contig.shape[0])
        out_np = np.empty(n_rows, dtype=np.float32)
        block_n = 256

        for s in range(0, n_rows, self.max_tile_rows):
            e = min(n_rows, s + self.max_tile_rows)
            n_tile = e - s
            xb = torch.from_numpy(X_contig[s:e]).to(dev)
            out_t = torch.empty(n_tile, dtype=torch.float32, device=dev)
            grid = ((n_tile + block_n - 1) // block_n,)
            _lgbm_eval_kernel[grid](
                xb,
                out_t,
                st["feat"],
                st["thresh"],
                st["left"],
                st["right"],
                st["leaf"],
                n_tile,
                N_FEAT=self.n_features,
                N_TREES=st["n_trees"],
                MAX_NODES=st["max_nodes"],
                MAX_DEPTH=st["max_depth"],
                BLOCK_N=block_n,
            )
            out_np[s:e] = out_t.cpu().numpy()
        return out_np

    def predict(self, X_flat: np.ndarray) -> np.ndarray:
        """Predict 1D float32 outputs for `(N, n_features)` finite float32 input rows."""
        if X_flat.ndim != 2 or X_flat.shape[1] != self.n_features:
            raise ValueError(f"Expected shape (N, {self.n_features}), got {X_flat.shape}")
        if not np.isfinite(X_flat).all():
            raise ValueError("FastLGBMPredictor received non-finite input features.")

        if self.backend == "triton_gpu" and self._gpu_state is not None:
            try:
                X_contig = np.ascontiguousarray(X_flat, dtype=np.float32)
                if not self._verified:
                    n_chk = min(256, int(X_contig.shape[0]))
                    p_gpu = self._predict_triton(X_contig[:n_chk])
                    p_cpu = self.booster.predict(X_contig[:n_chk], num_threads=self.n_jobs).astype(np.float32)
                    max_diff = float(np.max(np.abs(p_gpu - p_cpu))) if n_chk > 0 else 0.0
                    if not np.isfinite(max_diff) or max_diff >= 1e-4:
                        raise RuntimeError(f"Triton parity check failed: max_diff={max_diff}")
                    self._verified = True
                return self._predict_triton(X_contig)
            except Exception:
                self._gpu_state = None
                self.backend = "cpu"

        return self.booster.predict(X_flat, num_threads=self.n_jobs).astype(np.float32, copy=False)


def resolve_stage1_lgbm_features(
    base_meta: dict[str, Any],
    ds_meta: dict[str, Any],
) -> dict[str, Any]:
    """Resolve the 28 non-SMAP predictor bands and base memmap indices for Stage 1 LightGBM."""
    dyn_base_names = list(base_meta["dynamic_base_names"])
    lst_base_names = list(base_meta["lst_recon_4a_names"])
    static_base_names = list(base_meta["static_names"])

    ds_dyn = list(ds_meta["dynamic_channels"])
    dyn_features = [c for c in ds_dyn if c not in EXCLUDED_SMAP_CHANNELS]
    lst_features = list(ds_meta["lst_channels"])
    static_features = list(ds_meta["static_channels"])
    feature_names = dyn_features + lst_features + static_features

    for forbidden in EXCLUDED_SMAP_CHANNELS:
        if forbidden in feature_names:
            raise ValueError(f"SMAP channel {forbidden!r} must be excluded from Stage 1 LightGBM features.")

    expected_len = (len(ds_dyn) - sum(1 for c in EXCLUDED_SMAP_CHANNELS if c in ds_dyn)) + len(lst_features) + len(static_features)
    if len(feature_names) != expected_len:
        raise ValueError(f"Feature count mismatch: expected {expected_len}, got {len(feature_names)}")

    return {
        "feature_names": feature_names,
        "dyn_features": dyn_features,
        "lst_features": lst_features,
        "static_features": static_features,
        "dyn_indices": [dyn_base_names.index(c) for c in dyn_features],
        "lst_indices": [lst_base_names.index(c) for c in lst_features],
        "static_indices": [static_base_names.index(c) for c in static_features],
        "sm_surface_idx": dyn_base_names.index("sm_surface"),
        "theta_sat_idx": static_base_names.index("theta_sat"),
        "water_mask_idx": static_base_names.index("water_mask_1km") if "water_mask_1km" in static_base_names else None,
        "n_dyn_base": len(dyn_base_names),
        "n_lst_base": len(lst_base_names),
    }


def aggregate_9km_training_table(
    compiled_dir: str | Path,
    downscale_dir: str | Path,
    feat_spec: dict[str, Any],
    block_size: int = 9,
    min_valid_frac: float = 0.5,
    n_folds: int = 5,
    max_days: int | None = None,
    chunk_t: int = 32,
    progress: FileProgressLogger | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate 28 non-SMAP bands and `sm_surface` onto valid 9 km spatial blocks."""
    cdir = Path(compiled_dir)
    ddir = Path(downscale_dir)

    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    n_days_total = int(base_meta["n_days"])
    t_len = min(n_days_total, int(max_days)) if max_days is not None else n_days_total
    h, w = map(int, base_meta["grid_shape"])

    valid_mask = np.load(ddir / "valid_land_mask.npy").astype(bool)
    spatial_folds = np.load(cdir / "spatial_folds.npy").astype(np.int8)
    block_folds_2d = block_majority_fold(
        spatial_folds,
        valid_mask,
        block_size=block_size,
        min_valid_frac=min_valid_frac,
        n_folds=n_folds,
    )
    valid_blk_mask = block_folds_2d >= 0
    blk_rows, blk_cols = np.where(valid_blk_mask)
    n_blk = int(blk_rows.size)
    if n_blk == 0:
        raise ValueError("No valid 9 km blocks found under block_size/min_valid_frac.")
    block_folds = block_folds_2d[blk_rows, blk_cols].astype(np.int8)

    dyn_idx = list(feat_spec["dyn_indices"])
    lst_idx = list(feat_spec["lst_indices"])
    stat_idx = list(feat_spec["static_indices"])
    sm_idx = int(feat_spec["sm_surface_idx"])
    n_dyn = len(dyn_idx)
    n_lst = len(lst_idx)
    n_stat = len(stat_idx)
    n_feat = n_dyn + n_lst + n_stat

    static_all = np.load(cdir / "static_1km.npy").astype(np.float32)
    static_sel = static_all[stat_idx]
    static_9km, _ = aggregate_9km_numpy(
        static_sel,
        valid_mask,
        block_size=block_size,
        min_valid_frac=min_valid_frac,
    )
    static_blk = static_9km[:, blk_rows, blk_cols].T.astype(np.float32)  # (N_blk, n_stat)

    X_9km = np.empty((t_len, n_blk, n_feat), dtype=np.float32)
    y_9km = np.empty((t_len, n_blk), dtype=np.float32)

    dyn_mm = np.memmap(
        cdir / "dynamic_base.dat",
        dtype=np.float32,
        mode="r",
        shape=(n_days_total, int(feat_spec["n_dyn_base"]), h, w),
    )
    lst_mm = np.memmap(
        cdir / "lst_recon_4a.dat",
        dtype=np.float32,
        mode="r",
        shape=(n_days_total, int(feat_spec["n_lst_base"]), h, w),
    )

    dyn_plus_sm = dyn_idx + [sm_idx]
    try:
        step = max(1, int(chunk_t))
        for t0 in range(0, t_len, step):
            t1 = min(t_len, t0 + step)
            dyn_raw = np.asarray(dyn_mm[t0:t1, dyn_plus_sm, :, :], dtype=np.float32)
            dyn_9km, _ = aggregate_9km_numpy(
                dyn_raw,
                valid_mask,
                block_size=block_size,
                min_valid_frac=min_valid_frac,
            )
            dyn_blk = dyn_9km[:, :, blk_rows, blk_cols].transpose(0, 2, 1)  # (dt, N_blk, n_dyn + 1)
            X_9km[t0:t1, :, :n_dyn] = dyn_blk[:, :, :n_dyn]
            y_9km[t0:t1, :] = dyn_blk[:, :, n_dyn]

            lst_raw = np.asarray(lst_mm[t0:t1, lst_idx, :, :], dtype=np.float32)
            lst_9km, _ = aggregate_9km_numpy(
                lst_raw,
                valid_mask,
                block_size=block_size,
                min_valid_frac=min_valid_frac,
            )
            X_9km[t0:t1, :, n_dyn : n_dyn + n_lst] = lst_9km[:, :, blk_rows, blk_cols].transpose(0, 2, 1)
            X_9km[t0:t1, :, n_dyn + n_lst :] = static_blk[None, :, :]

            if progress is not None:
                progress.step(note=f"agg_9km days {t0}..{t1 - 1}")
    finally:
        del dyn_mm, lst_mm

    return X_9km, y_9km, block_folds, block_folds_2d


def _subsample_block_rows(
    X_9km: np.ndarray,
    y_9km: np.ndarray,
    block_mask: np.ndarray,
    max_rows: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten `(T, N_blk_sel, F)` rows, filter finite entries, and deterministically subsample."""
    cols = np.flatnonzero(np.asarray(block_mask, dtype=bool))
    if cols.size == 0:
        raise ValueError("Selected block_mask contains zero 9 km blocks.")

    n_feat = X_9km.shape[2]
    X_sub = X_9km[:, cols, :].reshape(-1, n_feat)
    y_sub = y_9km[:, cols].ravel()

    finite = np.isfinite(y_sub) & np.all(np.isfinite(X_sub), axis=1)
    valid_idx = np.flatnonzero(finite)
    if valid_idx.size == 0:
        raise ValueError("No finite 9 km rows available after filtering.")

    if max_rows is not None and valid_idx.size > int(max_rows):
        rng = np.random.default_rng(int(seed))
        chosen = rng.choice(valid_idx, size=int(max_rows), replace=False)
        chosen.sort()
    else:
        chosen = valid_idx

    return (
        np.ascontiguousarray(X_sub[chosen], dtype=np.float32),
        np.ascontiguousarray(y_sub[chosen], dtype=np.float32),
    )


def _build_lgbm_regressor(
    lgbm_cfg: Stage1LGBMConfig,
    max_depth: int,
    num_leaves: int,
    min_child_samples: int,
    n_estimators: int,
    seed: int,
    n_jobs: int,
) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=int(n_estimators),
        learning_rate=float(lgbm_cfg.learning_rate),
        max_depth=int(max_depth),
        num_leaves=int(num_leaves),
        min_child_samples=int(min_child_samples),
        colsample_bytree=float(lgbm_cfg.colsample_bytree),
        subsample=float(lgbm_cfg.subsample),
        subsample_freq=int(lgbm_cfg.subsample_freq),
        reg_lambda=float(lgbm_cfg.reg_lambda),
        random_state=int(seed),
        n_jobs=int(n_jobs),
        force_col_wise=True,
        verbosity=-1,
    )


def tune_stage1_lgbm_inner(
    X_9km: np.ndarray,
    y_9km: np.ndarray,
    block_folds: np.ndarray,
    feature_names: list[str],
    lgbm_cfg: Stage1LGBMConfig,
    inner_val_fold: int = 1,
    seed: int = 42,
    n_jobs: int = 4,
    progress: FileProgressLogger | None = None,
) -> dict[str, Any]:
    """Tune conservative LightGBM regularization on Fold 0's inner split (train != {0, val}, val == val)."""
    train_mask = (block_folds >= 0) & (block_folds != 0) & (block_folds != int(inner_val_fold))
    val_mask = block_folds == int(inner_val_fold)

    X_tr, y_tr = _subsample_block_rows(X_9km, y_9km, train_mask, lgbm_cfg.max_train_rows, seed=seed)
    X_val, y_val = _subsample_block_rows(X_9km, y_9km, val_mask, max_rows=None, seed=seed + 1)

    candidates: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None

    for depth in lgbm_cfg.max_depth_grid:
        num_leaves = int(lgbm_cfg.num_leaves_by_depth.get(int(depth), min(2 ** int(depth) - 1, 63)))
        for mcs in lgbm_cfg.min_child_samples_grid:
            t_start = time.monotonic()
            model = _build_lgbm_regressor(
                lgbm_cfg=lgbm_cfg,
                max_depth=int(depth),
                num_leaves=num_leaves,
                min_child_samples=int(mcs),
                n_estimators=int(lgbm_cfg.n_estimators),
                seed=seed,
                n_jobs=n_jobs,
            )
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                eval_metric="rmse",
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            best_iter = int(getattr(model, "best_iteration_", 0) or lgbm_cfg.n_estimators)
            best_iter = max(10, best_iter)
            pred_val = model.predict(X_val, num_iteration=best_iter)
            m = compute_core_metrics(pred_val, y_val)
            wall_s = round(time.monotonic() - t_start, 2)

            entry = {
                "max_depth": int(depth),
                "num_leaves": int(num_leaves),
                "min_child_samples": int(mcs),
                "n_estimators": int(best_iter),
                "val_rmse": float(m["rmse"]),
                "val_ubrmse": float(m["ubrmse"]),
                "val_bias": float(m["bias"]),
                "val_r": float(m["r"]),
                "val_mae": float(m["mae"]),
                "wall_time_s": wall_s,
            }
            candidates.append(entry)
            if best_entry is None or entry["val_rmse"] < best_entry["val_rmse"]:
                best_entry = entry

            if progress is not None:
                progress.step(
                    note=f"tune depth={depth} mcs={mcs} iter={best_iter} rmse={entry['val_rmse']:.5f}"
                )

    assert best_entry is not None
    return {
        "outer_locked_fold": 0,
        "inner_val_fold": int(inner_val_fold),
        "n_train_rows": int(X_tr.shape[0]),
        "n_val_rows": int(X_val.shape[0]),
        "n_features": len(feature_names),
        "candidates": candidates,
        "best_params": {
            "max_depth": int(best_entry["max_depth"]),
            "num_leaves": int(best_entry["num_leaves"]),
            "min_child_samples": int(best_entry["min_child_samples"]),
            "n_estimators": int(best_entry["n_estimators"]),
        },
        "best_val_metrics": best_entry,
    }


def _summarize_quantile_sample(values: list[np.ndarray]) -> dict[str, float]:
    if not values:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan")}
    arr = np.concatenate(values)
    if arr.size == 0:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan")}
    q50, q95, q99 = np.percentile(arr, [50.0, 95.0, 99.0])
    return {"p50": float(q50), "p95": float(q95), "p99": float(q99)}


def cache_multi_fold_proxies(
    folds: list[int],
    X_9km: np.ndarray,
    y_9km: np.ndarray,
    block_folds: np.ndarray,
    block_folds_2d: np.ndarray,
    feat_spec: dict[str, Any],
    best_params: dict[str, Any],
    lgbm_cfg: Stage1LGBMConfig,
    compiled_dir: str | Path,
    downscale_dir: str | Path,
    proxies_dir: str | Path,
    stage1_lgbm_dir: str | Path,
    block_size: int = 9,
    min_valid_frac: float = 0.5,
    max_days: int | None = None,
    chunk_t: int = 16,
    seed: int = 42,
    n_jobs: int = 4,
    use_gpu: bool = True,
    progress: FileProgressLogger | None = None,
) -> dict[int, dict[str, Any]]:
    """Fit fold-strict LightGBM models and stream 1 km feature assembly + caching in a single I/O pass."""
    cdir = Path(compiled_dir)
    ddir = Path(downscale_dir)
    pdir = Path(proxies_dir)
    sdir = Path(stage1_lgbm_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)

    feature_names: list[str] = list(feat_spec["feature_names"])
    n_feat = len(feature_names)
    np_dt = np.float16 if lgbm_cfg.proxy_dtype == "float16" else np.float32

    fit_state: dict[int, dict[str, Any]] = {}
    for k in [int(f) for f in folds]:
        t_fit_start = time.monotonic()
        train_mask = (block_folds >= 0) & (block_folds != k)
        X_tr, y_tr = _subsample_block_rows(X_9km, y_9km, train_mask, lgbm_cfg.max_train_rows, seed=seed + k)

        model = _build_lgbm_regressor(
            lgbm_cfg=lgbm_cfg,
            max_depth=int(best_params["max_depth"]),
            num_leaves=int(best_params["num_leaves"]),
            min_child_samples=int(best_params["min_child_samples"]),
            n_estimators=int(best_params["n_estimators"]),
            seed=seed + k,
            n_jobs=n_jobs,
        )
        model.fit(X_tr, y_tr)

        model_path = sdir / f"lgbm_fold_{k}.txt"
        tmp_model_path = model_path.with_name(model_path.name + ".tmp")
        tmp_model_path.unlink(missing_ok=True)
        model.booster_.save_model(str(tmp_model_path))
        os.replace(tmp_model_path, model_path)

        gain_imp = model.booster_.feature_importance(importance_type="gain").tolist()
        split_imp = model.booster_.feature_importance(importance_type="split").tolist()
        predictor = FastLGBMPredictor(model.booster_, n_features=n_feat, n_jobs=n_jobs, use_gpu=use_gpu)

        fit_state[k] = {
            "model_path": model_path,
            "n_train_rows": int(X_tr.shape[0]),
            "fit_time_s": time.monotonic() - t_fit_start,
            "predictor": predictor,
            "importances": {
                "gain": {name: float(val) for name, val in zip(feature_names, gain_imp)},
                "split": {name: int(val) for name, val in zip(feature_names, split_imp)},
            },
        }
        if progress is not None:
            progress.step(note=f"fit fold {k} ({predictor.backend})")

    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    n_days_total = int(base_meta["n_days"])
    t_len = min(n_days_total, int(max_days)) if max_days is not None else n_days_total
    h, w = map(int, base_meta["grid_shape"])

    valid_mask = np.load(ddir / "valid_land_mask.npy").astype(bool)
    land_rr, land_cc = np.where(valid_mask)
    n_land = int(land_rr.size)

    static_all = np.load(cdir / "static_1km.npy").astype(np.float32)
    theta_sat = static_all[int(feat_spec["theta_sat_idx"])]
    stat_idx = list(feat_spec["static_indices"])
    static_land = static_all[stat_idx][:, land_rr, land_cc].T.astype(np.float32)

    water_idx = feat_spec.get("water_mask_idx")
    if water_idx is not None:
        water_2d = static_all[int(water_idx)] > 0.5
    else:
        water_2d = ~valid_mask
    water_adj_2d = binary_dilation(water_2d, structure=np.ones((3, 3), dtype=bool)) & valid_mask
    interior_2d = valid_mask & (~water_adj_2d)

    dyn_idx = list(feat_spec["dyn_indices"])
    lst_idx = list(feat_spec["lst_indices"])
    sm_idx = int(feat_spec["sm_surface_idx"])
    n_dyn = len(dyn_idx)
    n_lst = len(lst_idx)

    fold_io: dict[int, dict[str, Any]] = {}
    for k in fit_state:
        final_proxy_path = pdir / f"lgbm_delta_fold_{k}.dat"
        tmp_proxy_path = pdir / f"lgbm_delta_fold_{k}.dat.tmp"
        tmp_proxy_path.unlink(missing_ok=True)
        fold_io[k] = {
            "final_path": final_proxy_path,
            "tmp_path": tmp_proxy_path,
            "delta_mm": np.memmap(tmp_proxy_path, dtype=np_dt, mode="w+", shape=(t_len, h, w)),
            "acc_9km_all": Streaming9kmAccumulator(block_size=block_size, min_valid_frac=min_valid_frac),
            "acc_9km_heldout": Streaming9kmAccumulator(block_size=block_size, min_valid_frac=min_valid_frac),
            "acc_por": StreamingPorosityAccumulator(),
            "heldout_blk_filter": block_folds_2d == k,
            "land_nan_count": 0,
            "water_non_nan_count": 0,
            "max_abs_delta": 0.0,
            "max_abs_shore": 0.0,
            "max_abs_interior": 0.0,
            "sum_abs_shore": 0.0,
            "cnt_shore": 0,
            "sum_abs_interior": 0.0,
            "cnt_interior": 0,
            "shore_samples": [],
            "interior_samples": [],
        }

    dyn_mm = np.memmap(
        cdir / "dynamic_base.dat",
        dtype=np.float32,
        mode="r",
        shape=(n_days_total, int(feat_spec["n_dyn_base"]), h, w),
    )
    lst_mm = np.memmap(
        cdir / "lst_recon_4a.dat",
        dtype=np.float32,
        mode="r",
        shape=(n_days_total, int(feat_spec["n_lst_base"]), h, w),
    )

    t_stream_start = time.monotonic()
    try:
        step = max(1, int(chunk_t))
        for c_idx, t0 in enumerate(range(0, t_len, step)):
            t1 = min(t_len, t0 + step)
            dt_len = t1 - t0

            X_chunk = np.empty((dt_len, n_land, n_feat), dtype=np.float32)
            dyn_raw = np.asarray(dyn_mm[t0:t1, dyn_idx, :, :], dtype=np.float32)
            X_chunk[:, :, :n_dyn] = dyn_raw[:, :, land_rr, land_cc].transpose(0, 2, 1)

            lst_raw = np.asarray(lst_mm[t0:t1, lst_idx, :, :], dtype=np.float32)
            X_chunk[:, :, n_dyn : n_dyn + n_lst] = lst_raw[:, :, land_rr, land_cc].transpose(0, 2, 1)
            X_chunk[:, :, n_dyn + n_lst :] = static_land[None, :, :]
            X_flat = X_chunk.reshape(-1, n_feat)

            smap_chunk = np.asarray(dyn_mm[t0:t1, sm_idx, :, :], dtype=np.float32)
            proxy_3d = np.full((dt_len, h, w), np.nan, dtype=np.float32)

            for k, st in fit_state.items():
                io_st = fold_io[k]
                pred_flat = st["predictor"].predict(X_flat)
                proxy_3d[:, land_rr, land_cc] = pred_flat.reshape(dt_len, n_land)

                delta_3d = residual_correct_1km_proxy(proxy_3d, valid_mask, block_size=block_size)
                delta_out = delta_3d.astype(np_dt, copy=False)
                io_st["delta_mm"][t0:t1] = delta_out

                delta_eval = delta_out.astype(np.float32, copy=False)
                land_vals = delta_eval[:, land_rr, land_cc]
                io_st["land_nan_count"] += int((~np.isfinite(land_vals)).sum())
                water_vals = delta_eval[:, ~valid_mask]
                io_st["water_non_nan_count"] += int(np.isfinite(water_vals).sum())

                abs_delta = np.abs(land_vals)
                if abs_delta.size > 0:
                    io_st["max_abs_delta"] = max(io_st["max_abs_delta"], float(np.nanmax(abs_delta)))

                if np.any(water_adj_2d):
                    shore_abs = np.abs(delta_eval[:, water_adj_2d])
                    io_st["max_abs_shore"] = max(io_st["max_abs_shore"], float(np.max(shore_abs)))
                    io_st["sum_abs_shore"] += float(np.sum(shore_abs))
                    io_st["cnt_shore"] += int(shore_abs.size)
                    if c_idx % 8 == 0:
                        io_st["shore_samples"].append(shore_abs.ravel())

                if np.any(interior_2d):
                    int_abs = np.abs(delta_eval[:, interior_2d])
                    io_st["max_abs_interior"] = max(io_st["max_abs_interior"], float(np.max(int_abs)))
                    io_st["sum_abs_interior"] += float(np.sum(int_abs))
                    io_st["cnt_interior"] += int(int_abs.size)
                    if c_idx % 8 == 0:
                        io_st["interior_samples"].append(int_abs.ravel()[::4])

                theta_corr = smap_chunk + delta_eval
                io_st["acc_9km_all"].update(theta_corr, smap_chunk, valid_mask)
                io_st["acc_9km_heldout"].update(
                    theta_corr, smap_chunk, valid_mask, block_filter=io_st["heldout_blk_filter"]
                )
                io_st["acc_por"].update(theta_corr, theta_sat, valid_mask)

            if progress is not None:
                progress.step(note=f"cache {len(fit_state)} folds days {t0}..{t1 - 1}")

        for io_st in fold_io.values():
            io_st["delta_mm"].flush()
    finally:
        for io_st in fold_io.values():
            if "delta_mm" in io_st:
                del io_st["delta_mm"]
        del dyn_mm, lst_mm

    stream_time_s = time.monotonic() - t_stream_start
    n_cached = max(1, len(fold_io))
    summaries: dict[int, dict[str, Any]] = {}
    for k, io_st in fold_io.items():
        if io_st["land_nan_count"] > 0 or io_st["water_non_nan_count"] > 0:
            io_st["tmp_path"].unlink(missing_ok=True)
            raise RuntimeError(
                f"Fold {k} proxy failed finite/mask check: "
                f"land_nans={io_st['land_nan_count']}, water_non_nans={io_st['water_non_nan_count']}"
            )
        os.replace(io_st["tmp_path"], io_st["final_path"])
        st = fit_state[k]
        summaries[k] = {
            "fold": k,
            "proxy_path": str(io_st["final_path"]),
            "model_path": str(st["model_path"]),
            "predictor_backend": st["predictor"].backend,
            "n_train_rows": st["n_train_rows"],
            "shape": [t_len, h, w],
            "dtype": str(lgbm_cfg.proxy_dtype),
            "wall_time_s": round(st["fit_time_s"] + stream_time_s / n_cached, 2),
            "importances": st["importances"],
            "consistency_9km_all": io_st["acc_9km_all"].finalize(),
            "consistency_9km_heldout": io_st["acc_9km_heldout"].finalize(),
            "porosity_violations": io_st["acc_por"].finalize(),
            "sanity": {
                "land_nan_count": io_st["land_nan_count"],
                "water_non_nan_count": io_st["water_non_nan_count"],
                "max_abs_delta": float(io_st["max_abs_delta"]),
                "shoreline_pixels": int(water_adj_2d.sum()),
                "shoreline_mean_abs_delta": (
                    float(io_st["sum_abs_shore"] / io_st["cnt_shore"]) if io_st["cnt_shore"] > 0 else float("nan")
                ),
                "shoreline_max_abs_delta": float(io_st["max_abs_shore"]),
                "shoreline_abs_delta_quantiles": _summarize_quantile_sample(io_st["shore_samples"]),
                "interior_pixels": int(interior_2d.sum()),
                "interior_mean_abs_delta": (
                    float(io_st["sum_abs_interior"] / io_st["cnt_interior"])
                    if io_st["cnt_interior"] > 0
                    else float("nan")
                ),
                "interior_max_abs_delta": float(io_st["max_abs_interior"]),
                "interior_abs_delta_quantiles": _summarize_quantile_sample(io_st["interior_samples"]),
            },
        }
    return summaries


def train_and_cache_fold_proxy(
    fold: int,
    X_9km: np.ndarray,
    y_9km: np.ndarray,
    block_folds: np.ndarray,
    block_folds_2d: np.ndarray,
    feat_spec: dict[str, Any],
    best_params: dict[str, Any],
    lgbm_cfg: Stage1LGBMConfig,
    compiled_dir: str | Path,
    downscale_dir: str | Path,
    proxies_dir: str | Path,
    stage1_lgbm_dir: str | Path,
    block_size: int = 9,
    min_valid_frac: float = 0.5,
    max_days: int | None = None,
    chunk_t: int = 16,
    seed: int = 42,
    n_jobs: int = 4,
    use_gpu: bool = True,
    progress: FileProgressLogger | None = None,
) -> dict[str, Any]:
    """Train LightGBM strictly on `block_folds != fold`, predict 1 km, residual-correct, and cache memmap."""
    res = cache_multi_fold_proxies(
        folds=[int(fold)],
        X_9km=X_9km,
        y_9km=y_9km,
        block_folds=block_folds,
        block_folds_2d=block_folds_2d,
        feat_spec=feat_spec,
        best_params=best_params,
        lgbm_cfg=lgbm_cfg,
        compiled_dir=compiled_dir,
        downscale_dir=downscale_dir,
        proxies_dir=proxies_dir,
        stage1_lgbm_dir=stage1_lgbm_dir,
        block_size=block_size,
        min_valid_frac=min_valid_frac,
        max_days=max_days,
        chunk_t=chunk_t,
        seed=seed,
        n_jobs=n_jobs,
        use_gpu=use_gpu,
        progress=progress,
    )
    return res[int(fold)]


def score_stage1_lgbm_folds(
    folds: list[int],
    compiled_dir: str | Path,
    downscale_dir: str | Path,
    proxies_dir: str | Path,
    stage1_lgbm_dir: str | Path,
    baselines_dir: str | Path,
    proxy_dtype: str = "float32",
    max_days: int | None = None,
    fold_summaries: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score cached Stage 1 LightGBM proxy memmaps on ground observations and save baseline metrics."""
    cdir = Path(compiled_dir)
    ddir = Path(downscale_dir)
    pdir = Path(proxies_dir)
    sdir = Path(stage1_lgbm_dir)
    bdir = Path(baselines_dir)

    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    n_days_total = int(base_meta["n_days"])
    t_len = min(n_days_total, int(max_days)) if max_days is not None else n_days_total
    h, w = map(int, base_meta["grid_shape"])
    np_dt = np.float16 if proxy_dtype == "float16" else np.float32

    df = load_enriched_ground_obs(cdir, ddir)
    if max_days is not None:
        df = df[df["time_idx"] < t_len].copy()

    scored_frames: list[pd.DataFrame] = []
    for k in folds:
        proxy_path = pdir / f"lgbm_delta_fold_{k}.dat"
        if not proxy_path.exists():
            raise FileNotFoundError(f"Missing fold {k} proxy memmap: {proxy_path}")

        df_k = df[df["fold"] == int(k)].copy()
        if not df_k.empty:
            t_idx = df_k["time_idx"].to_numpy(dtype=np.int64)
            rows = df_k["row"].to_numpy(dtype=np.int64)
            cols = df_k["col"].to_numpy(dtype=np.int64)

            delta_mm = np.memmap(proxy_path, dtype=np_dt, mode="r", shape=(t_len, h, w))
            try:
                deltas = np.asarray(delta_mm[t_idx, rows, cols], dtype=np.float32)
            finally:
                del delta_mm

            if not np.isfinite(deltas).all():
                n_bad = int((~np.isfinite(deltas)).sum())
                raise ValueError(f"Found {n_bad} non-finite Stage 1 LGBM delta predictions on fold {k} ground stations.")
            df_k["delta_lgbm"] = deltas
            df_k["pred"] = (df_k["smap"].to_numpy(dtype=np.float32) + deltas).astype(np.float32)
        else:
            df_k["delta_lgbm"] = np.empty(0, dtype=np.float32)
            df_k["pred"] = np.empty(0, dtype=np.float32)

        atomic_write_parquet(df_k, sdir / f"preds_fold_{k}.parquet")
        scored_frames.append(df_k)

    # Combine all available fold parquets in stage1_lgbm_dir so single-fold runs remain consistent
    all_fold_files = sorted(sdir.glob("preds_fold_*.parquet"))
    if all_fold_files:
        df_all = pd.concat([pd.read_parquet(p) for p in all_fold_files], ignore_index=True)
    else:
        df_all = pd.concat(scored_frames, ignore_index=True)

    report = evaluate_predictions_table(df_all, pred_col="pred", obs_col="obs", coarse_col="smap")

    if fold_summaries:
        consistency_by_fold = {
            f"fold_{k}": fs["consistency_9km_all"] for k, fs in sorted(fold_summaries.items())
        }
        heldout_by_fold = {
            f"fold_{k}": fs["consistency_9km_heldout"] for k, fs in sorted(fold_summaries.items())
        }
        por_by_fold = {
            f"fold_{k}": fs["porosity_violations"] for k, fs in sorted(fold_summaries.items())
        }

        def _mean_dict(items: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for key in keys:
                vals = [float(it[key]) for it in items if key in it and np.isfinite(it[key])]
                out[key] = float(np.mean(vals)) if vals else float("nan")
            return out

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
        _atomic_write_json(sdir / "summary_9km_and_porosity.json", summary_extra)
        report.update(summary_extra)

    atomic_write_parquet(df_all, bdir / "stage1_lgbm_station_preds.parquet")
    _atomic_write_json(bdir / "stage1_lgbm_5fold_metrics.json", report)
    return report


def generate_stage1_lgbm_sanity_maps(
    compiled_dir: str | Path,
    downscale_dir: str | Path,
    proxy_path: str | Path,
    out_png: str | Path,
    proxy_dtype: str = "float32",
    max_days: int | None = None,
) -> dict[str, Any]:
    """Plot 3x3 sanity figure (Dry P10 / Median P50 / Wet P95): Raw SMAP, LGBM delta, 1 km Proxy."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cdir = Path(compiled_dir)
    ddir = Path(downscale_dir)
    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)

    n_days_total = int(base_meta["n_days"])
    t_len = min(n_days_total, int(max_days)) if max_days is not None else n_days_total
    h, w = map(int, base_meta["grid_shape"])
    dyn_names = list(base_meta["dynamic_base_names"])
    sm_idx = dyn_names.index("sm_surface")
    dates = list(base_meta["dates"])

    valid_mask = np.load(ddir / "valid_land_mask.npy").astype(bool)
    dyn_mm = np.memmap(cdir / "dynamic_base.dat", dtype=np.float32, mode="r", shape=(n_days_total, len(dyn_names), h, w))
    np_dt = np.float16 if proxy_dtype == "float16" else np.float32
    delta_mm = np.memmap(Path(proxy_path), dtype=np_dt, mode="r", shape=(t_len, h, w))

    try:
        daily_means = np.empty(t_len, dtype=np.float64)
        for t0 in range(0, t_len, 64):
            t1 = min(t_len, t0 + 64)
            chunk = np.asarray(dyn_mm[t0:t1, sm_idx, :, :], dtype=np.float32)
            daily_means[t0:t1] = np.nanmean(np.where(valid_mask[None, :, :], chunk, np.nan), axis=(1, 2))

        order = np.argsort(daily_means)
        picks = [
            ("Dry (P10)", int(order[max(0, min(t_len - 1, int(round(0.10 * (t_len - 1)))))])),
            ("Median (P50)", int(order[max(0, min(t_len - 1, int(round(0.50 * (t_len - 1)))))])),
            ("Wet (P95)", int(order[max(0, min(t_len - 1, int(round(0.95 * (t_len - 1)))))])),
        ]

        cmap_sm = plt.get_cmap("YlGnBu").with_extremes(bad="#d9d9d9")
        cmap_delta = plt.get_cmap("RdBu").with_extremes(bad="#d9d9d9")

        fig, axes = plt.subplots(3, 3, figsize=(15, 9), constrained_layout=True)
        selected_info: list[dict[str, Any]] = []

        for r_idx, (label, t_idx) in enumerate(picks):
            smap_2d = np.where(valid_mask, np.asarray(dyn_mm[t_idx, sm_idx], dtype=np.float32), np.nan)
            delta_2d = np.where(valid_mask, np.asarray(delta_mm[t_idx], dtype=np.float32), np.nan)
            proxy_2d = smap_2d + delta_2d
            date_s = str(dates[t_idx])
            selected_info.append(
                {
                    "label": label,
                    "time_idx": t_idx,
                    "date": date_s,
                    "smap_mean": float(np.nanmean(smap_2d)),
                    "delta_std": float(np.nanstd(delta_2d)),
                    "delta_max_abs": float(np.nanmax(np.abs(delta_2d))),
                }
            )

            im0 = axes[r_idx, 0].imshow(smap_2d, vmin=0.0, vmax=0.45, cmap=cmap_sm, interpolation="nearest")
            axes[r_idx, 0].set_title(f"{label} | {date_s}\nRaw SMAP L4 (mean={np.nanmean(smap_2d):.3f})", fontsize=10)

            im1 = axes[r_idx, 1].imshow(delta_2d, vmin=-0.08, vmax=0.08, cmap=cmap_delta, interpolation="nearest")
            axes[r_idx, 1].set_title(
                f"Stage 1 LGBM Δθ (std={np.nanstd(delta_2d):.4f}, max={np.nanmax(np.abs(delta_2d)):.3f})",
                fontsize=10,
            )

            im2 = axes[r_idx, 2].imshow(proxy_2d, vmin=0.0, vmax=0.45, cmap=cmap_sm, interpolation="nearest")
            axes[r_idx, 2].set_title(
                f"1 km LGBM Proxy (mean={np.nanmean(proxy_2d):.3f}, std={np.nanstd(proxy_2d):.3f})",
                fontsize=10,
            )

            for c_idx in range(3):
                axes[r_idx, c_idx].set_xticks([])
                axes[r_idx, c_idx].set_yticks([])

        fig.colorbar(im0, ax=axes[:, 0], shrink=0.8, label="Soil Moisture (m³/m³)")
        fig.colorbar(im1, ax=axes[:, 1], shrink=0.8, label="Δθ Residual (m³/m³)")
        fig.colorbar(im2, ax=axes[:, 2], shrink=0.8, label="Soil Moisture (m³/m³)")

        out_path = Path(out_png)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_png = out_path.with_name(out_path.stem + ".tmp" + out_path.suffix)
        tmp_png.unlink(missing_ok=True)
        fig.savefig(tmp_png, dpi=150)
        plt.close(fig)
        os.replace(tmp_png, out_path)
    finally:
        del delta_mm, dyn_mm

    return {"sanity_map": str(out_png), "days": selected_info}


def run_stage1_lgbm(
    exp_cfg: ExperimentConfig,
    fold: int | None = None,
    smoke_test: bool = False,
    overwrite: bool = False,
    n_jobs: int | None = None,
    skip_maps: bool = False,
) -> dict[str, Any]:
    """Run fold-strict Stage 1 LightGBM tuning, 1 km proxy caching, and 5-fold baseline scoring."""
    cdir = exp_cfg.data.compiled_dir
    ddir = exp_cfg.data.downscale_dir
    n_folds = int(exp_cfg.data.n_folds)
    if fold is not None and not (0 <= int(fold) < n_folds):
        raise ValueError(f"fold must be in [0, {n_folds - 1}], got {fold}")

    lgbm_cfg = exp_cfg.stage1_lgbm
    jobs = int(n_jobs) if n_jobs is not None else int(lgbm_cfg.n_jobs)
    seed = int(exp_cfg.runtime.seed)

    if smoke_test:
        proxies_dir = exp_cfg.data.proxies_dir / "_smoke"
        stage1_dir = exp_cfg.data.stage1_lgbm_dir / "_smoke"
        baselines_dir = exp_cfg.data.baselines_dir / "_smoke"
        lgbm_cfg = Stage1LGBMConfig(
            max_depth_grid=(int(lgbm_cfg.max_depth_grid[0]),),
            min_child_samples_grid=(20,),
            num_leaves_by_depth=dict(lgbm_cfg.num_leaves_by_depth),
            n_estimators=20,
            learning_rate=lgbm_cfg.learning_rate,
            colsample_bytree=lgbm_cfg.colsample_bytree,
            subsample=lgbm_cfg.subsample,
            subsample_freq=lgbm_cfg.subsample_freq,
            reg_lambda=lgbm_cfg.reg_lambda,
            max_train_rows=4000,
            proxy_dtype=lgbm_cfg.proxy_dtype,
            n_jobs=jobs,
        )
        agg_chunk_t = 12
        pred_chunk_t = 12
    else:
        proxies_dir = exp_cfg.data.proxies_dir
        stage1_dir = exp_cfg.data.stage1_lgbm_dir
        baselines_dir = exp_cfg.data.baselines_dir
        agg_chunk_t = 32
        pred_chunk_t = 16

    proxies_dir.mkdir(parents=True, exist_ok=True)
    stage1_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir.mkdir(parents=True, exist_ok=True)

    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    with (ddir / "metadata.json").open("r", encoding="utf-8") as f:
        ds_meta = json.load(f)

    n_days_total = int(base_meta["n_days"])
    max_days = min(24, n_days_total) if smoke_test else None
    t_len = max_days if max_days is not None else n_days_total

    feat_spec = resolve_stage1_lgbm_features(base_meta, ds_meta)
    folds_to_run = [int(fold)] if fold is not None else list(range(n_folds))

    tuning_path = stage1_dir / "inner_tuning.json"
    need_tuning = overwrite or not tuning_path.exists()

    uncached_folds: list[int] = []
    for k in folds_to_run:
        proxy_path = proxies_dir / f"lgbm_delta_fold_{k}.dat"
        model_path = stage1_dir / f"lgbm_fold_{k}.txt"
        meta_cache_path = stage1_dir / f"fold_{k}_cache_summary.json"
        if overwrite or not (proxy_path.exists() and model_path.exists() and meta_cache_path.exists()):
            uncached_folds.append(k)

    agg_steps = int(math.ceil(t_len / agg_chunk_t))
    tune_steps = (len(lgbm_cfg.max_depth_grid) * len(lgbm_cfg.min_child_samples_grid)) if need_tuning else 0
    fit_steps = len(uncached_folds)
    cache_steps = int(math.ceil(t_len / pred_chunk_t)) if uncached_folds else 0
    total_steps = agg_steps + tune_steps + fit_steps + cache_steps + 1

    fold_summaries: dict[int, dict[str, Any]] = {}
    sanity_checks: dict[str, Any] = {}
    wall_by_fold: dict[str, float] = {}
    importances_by_fold: dict[str, Any] = {}

    with FileProgressLogger(
        "train-stage1-lgbm" + (" (smoke)" if smoke_test else ""),
        total=total_steps,
        log_path=exp_cfg.runtime.progress_log_path,
    ) as prog:
        X_9km, y_9km, block_folds, block_folds_2d = aggregate_9km_training_table(
            compiled_dir=cdir,
            downscale_dir=ddir,
            feat_spec=feat_spec,
            block_size=exp_cfg.data.block_size_9km,
            min_valid_frac=exp_cfg.data.min_valid_frac_9km,
            n_folds=n_folds,
            max_days=max_days,
            chunk_t=agg_chunk_t,
            progress=prog,
        )

        if need_tuning:
            tuning_res = tune_stage1_lgbm_inner(
                X_9km=X_9km,
                y_9km=y_9km,
                block_folds=block_folds,
                feature_names=feat_spec["feature_names"],
                lgbm_cfg=lgbm_cfg,
                inner_val_fold=exp_cfg.stage2_unet.inner_val_fold,
                seed=seed,
                n_jobs=jobs,
                progress=prog,
            )
            _atomic_write_json(tuning_path, tuning_res)
        else:
            with tuning_path.open("r", encoding="utf-8") as f:
                tuning_res = json.load(f)

        best_params = dict(tuning_res["best_params"])

        for k in folds_to_run:
            if k not in uncached_folds:
                with (stage1_dir / f"fold_{k}_cache_summary.json").open("r", encoding="utf-8") as f:
                    fold_summaries[k] = json.load(f)

        if uncached_folds:
            new_summaries = cache_multi_fold_proxies(
                folds=uncached_folds,
                X_9km=X_9km,
                y_9km=y_9km,
                block_folds=block_folds,
                block_folds_2d=block_folds_2d,
                feat_spec=feat_spec,
                best_params=best_params,
                lgbm_cfg=lgbm_cfg,
                compiled_dir=cdir,
                downscale_dir=ddir,
                proxies_dir=proxies_dir,
                stage1_lgbm_dir=stage1_dir,
                block_size=exp_cfg.data.block_size_9km,
                min_valid_frac=exp_cfg.data.min_valid_frac_9km,
                max_days=max_days,
                chunk_t=pred_chunk_t,
                seed=seed,
                n_jobs=jobs,
                use_gpu=True,
                progress=prog,
            )
            for k, fs in new_summaries.items():
                _atomic_write_json(stage1_dir / f"fold_{k}_cache_summary.json", fs)
                fold_summaries[k] = fs

        for k in folds_to_run:
            fs = fold_summaries[k]
            wall_by_fold[str(k)] = float(fs["wall_time_s"])
            importances_by_fold[f"fold_{k}"] = fs["importances"]
            sanity_checks[f"fold_{k}"] = {
                "consistency_9km_all": fs["consistency_9km_all"],
                "consistency_9km_heldout": fs["consistency_9km_heldout"],
                "porosity_violations": fs["porosity_violations"],
                **fs["sanity"],
            }
            rmse_9km = float(fs["consistency_9km_all"]["rmse_9km"])
            if not np.isfinite(rmse_9km) or rmse_9km >= 1e-4:
                raise RuntimeError(f"Fold {k} 9 km re-aggregation RMSE check failed: {rmse_9km}")

        # Load any existing fold summaries if only a subset of folds was run this invocation
        for other_k in range(n_folds):
            if other_k not in fold_summaries:
                other_sum = stage1_dir / f"fold_{other_k}_cache_summary.json"
                if other_sum.exists():
                    with other_sum.open("r", encoding="utf-8") as f:
                        fold_summaries[other_k] = json.load(f)

        del X_9km, y_9km
        gc.collect()

        _atomic_write_json(stage1_dir / "feature_importances.json", importances_by_fold)

        report = score_stage1_lgbm_folds(
            folds=folds_to_run,
            compiled_dir=cdir,
            downscale_dir=ddir,
            proxies_dir=proxies_dir,
            stage1_lgbm_dir=stage1_dir,
            baselines_dir=baselines_dir,
            proxy_dtype=lgbm_cfg.proxy_dtype,
            max_days=max_days,
            fold_summaries=fold_summaries,
        )

        map_info: dict[str, Any] = {}
        map_fold = 0 if 0 in fold_summaries else folds_to_run[0]
        if not skip_maps and (proxies_dir / f"lgbm_delta_fold_{map_fold}.dat").exists():
            map_info = generate_stage1_lgbm_sanity_maps(
                compiled_dir=cdir,
                downscale_dir=ddir,
                proxy_path=proxies_dir / f"lgbm_delta_fold_{map_fold}.dat",
                out_png=stage1_dir / f"sanity_maps_fold_{map_fold}.png",
                proxy_dtype=lgbm_cfg.proxy_dtype,
                max_days=max_days,
            )

        _atomic_write_json(
            stage1_dir / "sanity_checks.json",
            {
                "best_params": best_params,
                "folds": sanity_checks,
                **map_info,
            },
        )

        manifest = build_run_manifest(
            config_dict=exp_cfg.to_dict(),
            param_count=0,
            peak_vram_gb=peak_vram_gb(),
            wall_time_s_by_fold=wall_by_fold,
            seed=seed,
            feature_names=feat_spec["feature_names"],
            extra={
                "stage": "stage1_lgbm",
                "smoke_test": bool(smoke_test),
                "best_params": best_params,
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            },
        )
        _atomic_write_json(stage1_dir / "run_manifest.json", manifest)
        prog.step(note="scored and saved artifacts")

    ov = report.get("overall", {})
    c9 = report.get("consistency_9km", {})
    print(
        f"Stage 1 LightGBM ({'smoke' if smoke_test else f'folds={folds_to_run}'}) -> "
        f"n={ov.get('n', 0):,} | ubRMSE={ov.get('ubrmse', float('nan')):.4f} | "
        f"RMSE={ov.get('rmse', float('nan')):.4f} | Bias={ov.get('bias', float('nan')):+.4f} | "
        f"R={ov.get('r', float('nan')):.4f} | 9km_RMSE={c9.get('rmse_9km', float('nan')):.2e}"
    )
    return report
