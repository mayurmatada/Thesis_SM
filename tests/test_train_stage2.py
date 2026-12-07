"""Unit and integration tests for Phase 4 Stage 2 U-Net fine-tuning and GPU accumulators."""

from __future__ import annotations

import copy
import datetime as dt
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
import yaml

from thesis_sm.cli import main
from thesis_sm.config import DEFAULT_LST_4A_NAMES, DEFAULT_STEP_4B_DYN, DEFAULT_STEP_4B_STATIC
from thesis_sm.eval.baselines import Streaming9kmAccumulator, StreamingPorosityAccumulator
from thesis_sm.eval.diagnostics import run_eval_4b
from thesis_sm.eval.gpu_accumulators import GPU9kmAccumulator, GPUPorosityAccumulator
from thesis_sm.modeling.config import load_experiment_config
from thesis_sm.modeling.dataset import DownscaleDataset, GPUInputPreprocessor, RawBatchStreamer, _contiguous_runs, raw_threaded_batches
from thesis_sm.modeling.losses import Stage2CompositeLoss
from thesis_sm.modeling.runtime import load_checkpoint, save_checkpoint_atomic
from thesis_sm.modeling.spatial_ops import aggregate_9km_numpy
from thesis_sm.modeling.train_stage2 import (
    Stage2LRScheduler,
    Stage2ModelBundle,
    aggregate_stage2_unet_metrics,
    apply_stage2_spatial_batch_transform,
    compute_cosine_lr,
    compute_exact_running_bias,
    compute_warmup_cosine_lr,
    evaluate_stage2_unet_fold,
    evaluate_stage2_validation,
    resolve_stage2_folds,
    run_stage2_inner_sweep,
    run_stage2_unet,
    select_best_inner_sweep_config,
    train_stage2_unet_run,
)
from thesis_sm.models import build_model


def _build_stage2_workspace(
    root: Path,
    n_days: int = 8,
    h: int = 18,
    w: int = 45,
    epochs: int = 3,
    patience: int = 5,
    poison_heldout_ground: bool = True,
) -> tuple[Path, Path, Path]:
    comp = root / "Compiled"
    ds_dir = comp / "downscale"
    proxies_dir = ds_dir / "proxies"
    ckpt_dir = root / "Checkpoints" / "exp00"
    out_dir = root / "Outputs" / "exp00"
    comp.mkdir(parents=True, exist_ok=True)
    ds_dir.mkdir(parents=True, exist_ok=True)
    proxies_dir.mkdir(parents=True, exist_ok=True)

    # Span 2 years so YearStratifiedDaySampler covers multiple buckets
    start = dt.date(2020, 12, 28)
    dates = [(start + dt.timedelta(days=i)).isoformat() for i in range(n_days)]
    dyn_base_names = list(DEFAULT_STEP_4B_DYN) + ["tmin", "swe"]
    lst_names = list(DEFAULT_LST_4A_NAMES)
    static_names = list(DEFAULT_STEP_4B_STATIC) + ["theta_sat", "water_mask_1km"]
    all_30 = list(DEFAULT_STEP_4B_DYN) + lst_names + list(DEFAULT_STEP_4B_STATIC)

    with (comp / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "n_days": n_days,
                "grid_shape": [h, w],
                "dates": dates,
                "dynamic_base_names": dyn_base_names,
                "lst_recon_4a_names": lst_names,
                "static_names": static_names,
            },
            f,
        )
    with (ds_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "n_days": n_days,
                "grid_shape": [h, w],
                "dynamic_channels": list(DEFAULT_STEP_4B_DYN),
                "lst_channels": lst_names,
                "static_channels": list(DEFAULT_STEP_4B_STATIC),
                "log1p_channels": ["prcp", "prcp_lag1", "API_7d", "API_14d", "API_30d", "days_since_rain"],
                "log_static_channels": [],
                "dSMAP_1d_day0_fill": 0.0,
            },
            f,
        )

    scalers = {f"fold_{k}": {ch: {"mean": 0.0, "std": 1.0} for ch in all_30} for k in range(5)}
    with (ds_dir / "scalers.json").open("w", encoding="utf-8") as f:
        json.dump(scalers, f)

    valid_mask = np.ones((h, w), dtype=bool)
    valid_mask[:2, :2] = False
    np.save(ds_dir / "valid_land_mask.npy", valid_mask)

    folds = np.zeros((h, w), dtype=np.int8)
    for blk_c in range(5):
        folds[:, blk_c * 9 : (blk_c + 1) * 9] = blk_c
    folds[~valid_mask] = -1
    np.save(comp / "spatial_folds.npy", folds)

    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
    static_arr = np.full((len(static_names), h, w), 0.5, dtype=np.float32)
    static_arr[static_names.index("clay_0_5")] = (10.0 + 20.0 * xx).astype(np.float32)
    static_arr[static_names.index("theta_sat")] = 0.48
    static_arr[static_names.index("water_mask_1km")] = (~valid_mask).astype(np.float32)
    static_arr[:, ~valid_mask] = np.nan
    np.save(comp / "static_1km.npy", static_arr)

    dyn_mm = np.memmap(comp / "dynamic_base.dat", dtype=np.float32, mode="w+", shape=(n_days, len(dyn_base_names), h, w))
    lst_mm = np.memmap(comp / "lst_recon_4a.dat", dtype=np.float32, mode="w+", shape=(n_days, len(lst_names), h, w))
    ground_mm = np.memmap(ds_dir / "ground_train.dat", dtype=np.float32, mode="w+", shape=(n_days, h, w))
    ground_mm[:] = np.nan

    sm_idx = dyn_base_names.index("sm_surface")
    dsmap_idx = dyn_base_names.index("dSMAP_1d")
    imp_idx = lst_names.index("lst_imputed_mask")

    rng = np.random.default_rng(11)
    for t in range(n_days):
        base_sm = 0.24 + 0.03 * np.sin(2.0 * np.pi * t / max(1, n_days))
        true_1km = np.clip(base_sm + 0.02 * (xx - 0.5) + 0.01 * (yy - 0.5), 0.05, 0.44).astype(np.float32)
        sm_blk, _ = aggregate_9km_numpy(true_1km, valid_mask, block_size=9, min_valid_frac=0.0)
        sm_coarse = np.repeat(np.repeat(sm_blk, 9, axis=0), 9, axis=1)[:h, :w]

        dyn_mm[t] = 0.3
        dyn_mm[t, sm_idx] = sm_coarse
        dyn_mm[t, dsmap_idx] = np.nan if t == 0 else 0.01
        dyn_mm[t, :, ~valid_mask] = np.nan

        lst_mm[t] = 294.0
        lst_mm[t, imp_idx] = float(t % 2)
        lst_mm[t, :, ~valid_mask] = np.nan

    nets = ["Mesonet", "ARM", "USCRN", "SOILSCAPE"]
    obs_rows = []
    for k in range(5):
        for s_off, row_pos in enumerate((4, 13)):
            col_pos = k * 9 + 4 + s_off
            st_id = f"ST_{k}_{s_off}"
            net = nets[(k + s_off) % len(nets)]
            for t in range(n_days):
                clean_val = float(np.clip(dyn_mm[t, sm_idx, row_pos, col_pos] + rng.normal(0.0, 0.01), 0.04, 0.42))
                # If poison_heldout_ground is True, put extreme values into fold 0 ground_train.dat
                # (fold 1 is val in inner_val/sweep, fold 0 is outer test) to verify strict train-fold isolation.
                if poison_heldout_ground and k == 0:
                    ground_mm[t, row_pos, col_pos] = np.float32(1000.0)
                else:
                    ground_mm[t, row_pos, col_pos] = np.float32(clean_val)
                obs_rows.append(
                    {
                        "time_idx": np.int32(t),
                        "date": dt.date.fromisoformat(dates[t]),
                        "row": np.int32(row_pos),
                        "col": np.int32(col_pos),
                        "fold": np.int8(k),
                        "network": net,
                        "station_id": st_id,
                        "sensor": "probe",
                        "soil_moisture": np.float32(clean_val),
                        "soil_temp_c": np.float32(18.0),
                        "minutes_from_target": np.float32(0.0),
                    }
                )

    dyn_mm.flush()
    lst_mm.flush()
    ground_mm.flush()
    del dyn_mm, lst_mm, ground_mm
    pd.DataFrame(obs_rows).to_parquet(ds_dir / "ground_station_obs.parquet", index=False)

    # Create synthetic Stage 1 best.pt checkpoints for folds 0 and 1
    model = build_model(
        "exp00_res_attn_unet",
        in_channels=30,
        out_channels=1,
        channels=(8, 16, 32, 64),
        norm_groups=4,
        decoder_dropout=0.1,
        pad_multiple=16,
    )
    s1_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for fk in (0, 1):
        save_checkpoint_atomic(
            {"stage": "stage1_unet", "arch": "exp00_res_attn_unet", "fold": fk, "model_state_dict": s1_sd},
            ckpt_dir / "stage1" / f"fold_{fk}" / "best.pt",
        )

    cfg_dict = {
        "name": "test_stage2_unet",
        "description": "Synthetic Stage 2 U-Net test config",
        "data": {
            "compiled_dir": comp.as_posix(),
            "downscale_dir": ds_dir.as_posix(),
            "proxies_dir": proxies_dir.as_posix(),
            "checkpoints_dir": ckpt_dir.as_posix(),
            "outputs_dir": out_dir.as_posix(),
            "mlflow_db": (root / "Outputs" / "mlflow.db").as_posix(),
            "n_folds": 5,
            "block_size_9km": 9,
            "min_valid_frac_9km": 0.5,
        },
        "model": {
            "arch": "exp00_res_attn_unet",
            "in_channels": 30,
            "out_channels": 1,
            "channels": [8, 16, 32, 64],
            "norm_groups": 4,
            "decoder_dropout": 0.1,
            "pad_multiple": 16,
            "activation_checkpointing": False,
        },
        "stage2_unet": {
            "epochs": epochs,
            "freeze_encoder_levels": [0, 1, 2],
            "encoder_deep_lr": 0.0001,
            "encoder_deep_min_lr": 0.00001,
            "decoder_lr": 0.001,
            "decoder_min_lr": 0.0001,
            "weight_decay": 0.0001,
            "grad_clip": 1.0,
            "ema_decay": 0.9,
            "huber_delta": 0.02,
            "lambda_mass": 0.5,
            "lambda_anom": 0.5,
            "lambda_bnd": 1.0,
            "lambda_mass_grid": [0.2, 0.5],
            "lambda_anom_grid": [0.25, 0.5],
            "inner_val_fold": 1,
            "inner_r2_9km_min": 0.90,
            "inner_max_porosity_viol": 0.05,
            "bias_ema_momentum": 0.95,
            "year_stratified_sampling": True,
            "early_stop_patience": patience,
            "save_every_steps": 1,
        },
        "runtime": {
            "seed": 42,
            "deterministic": True,
            "micro_batch_size": 2,
            "grad_accum_steps": 2,
            "loader_threads": 2,
            "loader_prefetch": 2,
            "use_amp": False,
            "use_channels_last": True,
            "use_compile": False,
            "mlflow_experiment": "Test_Stage2_UNet",
            "progress_log_path": (root / "progress.log").as_posix(),
        },
    }
    cfg_path = root / "exp_stage2.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
    return comp, ds_dir, cfg_path


class TestTrainStage2UNet(unittest.TestCase):
    def test_resolve_stage2_folds_and_cosine_lr(self) -> None:
        self.assertEqual(resolve_stage2_folds(0, "inner_val", n_folds=5, inner_val_fold=1), ((2, 3, 4), 1))
        self.assertEqual(resolve_stage2_folds(0, "inner_sweep", n_folds=5, inner_val_fold=1), ((2, 3, 4), 1))
        self.assertEqual(resolve_stage2_folds(1, "inner_val", n_folds=5), ((0, 3, 4), 2))
        self.assertEqual(resolve_stage2_folds(0, "refit", n_folds=5), ((1, 2, 3, 4), None))
        self.assertEqual(resolve_stage2_folds(3, "refit", n_folds=5), ((0, 1, 2, 4), None))

        with self.assertRaises(ValueError):
            resolve_stage2_folds(0, "bad_mode")
        with self.assertRaises(ValueError):
            resolve_stage2_folds(0, "inner_val", n_folds=5, inner_val_fold=0)
        with self.assertRaises(ValueError):
            resolve_stage2_folds(5, "refit", n_folds=5)

        self.assertAlmostEqual(compute_cosine_lr(0, 10, 1e-5, 1e-6), 1e-5)
        self.assertAlmostEqual(compute_cosine_lr(5, 10, 1e-5, 1e-6), 0.5 * (1e-5 + 1e-6))
        self.assertAlmostEqual(compute_cosine_lr(10, 10, 1e-5, 1e-6), 1e-6)

    def test_gpu_accumulators_match_streaming_numpy_accumulators(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 18, 25  # Non-multiples of 9 to exercise edge remainder blocks
        valid_mask = np.ones((h, w), dtype=bool)
        valid_mask[:2, :3] = False
        theta_sat = rng.uniform(0.35, 0.50, size=(h, w)).astype(np.float32)
        pred_np = rng.uniform(-0.05, 0.55, size=(6, h, w)).astype(np.float32)
        smap_np = rng.uniform(0.10, 0.40, size=(6, h, w)).astype(np.float32)
        pred_np[2, 5:10, 5:10] = np.nan
        pred_np[:, ~valid_mask] = np.nan
        smap_np[:, ~valid_mask] = np.nan

        bf = np.zeros((2, 3), dtype=bool)
        bf[0, 1] = True
        bf[1, 2] = True

        s_9 = Streaming9kmAccumulator(block_size=9, min_valid_frac=0.5)
        s_9f = Streaming9kmAccumulator(block_size=9, min_valid_frac=0.5)
        s_por = StreamingPorosityAccumulator()
        g_9 = GPU9kmAccumulator(valid_mask, block_size=9, min_valid_frac=0.5, device="cpu")
        g_9f = GPU9kmAccumulator(valid_mask, block_size=9, min_valid_frac=0.5, device="cpu", block_filter=bf)
        g_por = GPUPorosityAccumulator(theta_sat, valid_mask, device="cpu")

        for sl in (slice(0, 3), slice(3, 6)):
            s_9.update(pred_np[sl], smap_np[sl], valid_mask)
            s_9f.update(pred_np[sl], smap_np[sl], valid_mask, block_filter=bf)
            s_por.update(pred_np[sl], theta_sat, valid_mask)

            g_9.update(torch.from_numpy(pred_np[sl]), torch.from_numpy(smap_np[sl]), assume_finite=False)
            g_9f.update(torch.from_numpy(pred_np[sl]), torch.from_numpy(smap_np[sl]), assume_finite=False)
            g_por.update(torch.from_numpy(pred_np[sl]), assume_finite=False)

        r_s9, r_g9 = s_9.finalize(), g_9.finalize()
        self.assertEqual(r_s9["n_blocks"], r_g9["n_blocks"])
        for k in ("r2_9km", "rmse_9km", "bias_9km", "pearson_r_9km"):
            self.assertAlmostEqual(float(r_s9[k]), float(r_g9[k]), places=5)

        r_s9f, r_g9f = s_9f.finalize(), g_9f.finalize()
        self.assertEqual(r_s9f["n_blocks"], r_g9f["n_blocks"])
        self.assertAlmostEqual(float(r_s9f["r2_9km"]), float(r_g9f["r2_9km"]), places=5)

        r_sp, r_gp = s_por.finalize(), g_por.finalize()
        self.assertEqual(r_sp["n_valid"], r_gp["n_valid"])
        for k in ("frac_below_zero", "frac_above_sat", "frac_total_violation", "max_undershoot", "max_overshoot"):
            self.assertAlmostEqual(float(r_sp[k]), float(r_gp[k]), places=5)

    def test_contiguous_runs_and_raw_batch_streamer_equivalence(self) -> None:
        self.assertEqual(_contiguous_runs([0, 1, 2, 5, 6, 9]), [(0, 3, 0, 3), (3, 5, 5, 7), (5, 6, 9, 10)])
        self.assertEqual(_contiguous_runs([]), [])

        with tempfile.TemporaryDirectory() as tmp:
            comp, ds_dir, _ = _build_stage2_workspace(Path(tmp), n_days=5)
            ds = DownscaleDataset(comp, ds_dir, val_fold=0, stage="stage2", allowed_folds=(2, 3, 4))
            idx = np.array([0, 2, 4], dtype=np.int32)
            legacy = list(raw_threaded_batches(ds, idx, batch_size=2, workers=2, prefetch=2, pad_to_batch_size=True))
            with RawBatchStreamer(ds, batch_size=2, workers=2, prefetch=2) as streamer:
                streamed = list(streamer.iter_batches(idx, pad_to_batch_size=True))

            self.assertEqual(len(legacy), len(streamed))
            for b_leg, b_str in zip(legacy, streamed):
                self.assertEqual(b_leg["actual_batch_size"], b_str["actual_batch_size"])
                self.assertTrue(torch.equal(b_leg["day_idx"], b_str["day_idx"]))
                for key in ("dyn_raw", "lst_raw", "target_raw"):
                    self.assertTrue(torch.equal(torch.isnan(b_leg[key]), torch.isnan(b_str[key])))
                    self.assertTrue(torch.equal(torch.nan_to_num(b_leg[key]), torch.nan_to_num(b_str[key])))

    def test_inner_val_freeze_isolation_fused_bias_resume_and_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comp, ds_dir, cfg_path = _build_stage2_workspace(root, n_days=8, epochs=2, patience=5)
            exp_cfg = load_experiment_config(cfg_path)
            s1_sd = load_checkpoint(exp_cfg.data.checkpoints_dir / "stage1" / "fold_0" / "best.pt")["model_state_dict"]
            frozen_before = {k: v.clone() for k, v in s1_sd.items() if k.startswith(("enc_blocks.0.", "enc_blocks.1.", "enc_blocks.2."))}
            decoder_before = {k: v.clone() for k, v in s1_sd.items() if k.startswith("dec_blocks.")}

            # Verify missing Stage 1 ckpt fails clearly
            with self.assertRaises(FileNotFoundError):
                train_stage2_unet_run(
                    exp_cfg,
                    fold=2,
                    mode="inner_val",
                    ckpt_dir=exp_cfg.data.checkpoints_dir / "stage2" / "f2",
                    device="cpu",
                    enable_mlflow=False,
                )

            ckpt_dir = exp_cfg.data.checkpoints_dir / "stage2" / "inner_val_fold_0"
            ep1_buf = io.StringIO()
            with redirect_stdout(ep1_buf):
                sum_ep1 = train_stage2_unet_run(
                    exp_cfg,
                    fold=0,
                    mode="inner_val",
                    ckpt_dir=ckpt_dir,
                    epochs_override=1,
                    device="cpu",
                    enable_mlflow=True,
                    overwrite=True,
                )
            ep1_out = ep1_buf.getvalue()
            self.assertIn("[Fold 0 | inner_val] MLflow Run", ep1_out)
            self.assertIn("MLflow URL      : http://127.0.0.1:5000/#/experiments/", ep1_out)
            self.assertIn("Start MLflow UI : mlflow ui --backend-store-uri", ep1_out)
            self.assertIn("[Fold 0 | inner_val] Ep 01/01 |", ep1_out)
            self.assertIn("Stage 2 U-Net fold 0", ep1_out)
            self.assertEqual(sum_ep1["train_folds"], [2, 3, 4])
            self.assertEqual(sum_ep1["inner_val_fold"], 1)
            self.assertTrue(np.isfinite(sum_ep1["best_val_ubrmse"]))
            self.assertTrue(np.isfinite(sum_ep1["history"][0]["train_loss_total"]))
            # Poisoned fold 0 (1000.0) never leaked into train loss!
            self.assertLess(sum_ep1["history"][0]["train_loss_total"], 1.0)

            last_1 = load_checkpoint(ckpt_dir / "last.pt")
            best_1 = load_checkpoint(ckpt_dir / "best.pt")
            self.assertEqual(last_1["epoch"], 0)
            self.assertIn("bias_tracker_state_dict", last_1)
            # Frozen encoder levels remained bit-for-bit identical; decoder updated
            for k, v0 in frozen_before.items():
                self.assertTrue(torch.equal(last_1["model_state_dict"][k], v0), f"Frozen weight {k} changed!")
            self.assertTrue(any(not torch.equal(last_1["model_state_dict"][k], v0) for k, v0 in decoder_before.items()))
            for k, v in best_1["ema_state_dict"]["shadow"].items():
                self.assertTrue(torch.equal(best_1["model_state_dict"][k], v))

            # Resume to epoch 2 -> doubles global_step & reuses MLflow run_id
            with redirect_stdout(io.StringIO()):
                sum_ep2 = train_stage2_unet_run(
                    exp_cfg,
                    fold=0,
                    mode="inner_val",
                    ckpt_dir=ckpt_dir,
                    epochs_override=2,
                    device="cpu",
                    enable_mlflow=True,
                    resume=True,
                )
            self.assertEqual(sum_ep2["epochs_run"], 2)
            self.assertEqual(sum_ep2["global_step"], 2 * sum_ep1["global_step"])
            last_2 = load_checkpoint(ckpt_dir / "last.pt")
            self.assertEqual(last_2["mlflow_run_id"], last_1["mlflow_run_id"])
            self.assertTrue(last_2["completed"])

            # Verify fused next-epoch bias in evaluate_stage2_validation matches standalone compute_exact_running_bias
            # Also verify Stage2ModelBundle respects explicit stage2_cfg override when bundle.exp_cfg differs.
            bundle = Stage2ModelBundle(exp_cfg, torch.device("cpu"), compile_enabled=False)
            override_s2 = copy.deepcopy(exp_cfg.stage2_unet)
            override_s2.freeze_encoder_levels = (0, 1, 2, 3)
            override_s2.freeze_bottleneck = True
            _, override_trainable = bundle.load_weights_and_freeze(last_2["model_state_dict"], stage2_cfg=override_s2)
            _, default_trainable = bundle.load_weights_and_freeze(last_2["model_state_dict"])
            self.assertLess(len(override_trainable), len(default_trainable))
            tr_ds = DownscaleDataset(comp, ds_dir, val_fold=0, stage="stage2", allowed_folds=(2, 3, 4))
            va_ds = DownscaleDataset(comp, ds_dir, val_fold=0, stage="stage2", allowed_folds=(1,))
            tr_pre = GPUInputPreprocessor(tr_ds, "cpu")
            va_pre = GPUInputPreprocessor(va_ds, "cpu")
            tr_days = tr_ds.active_station_days()
            va_days = va_ds.active_station_days()
            df_obs = pd.read_parquet(ds_dir / "ground_station_obs.parquet").rename(columns={"soil_moisture": "obs"})
            val_df = df_obs[df_obs["fold"] == 1].reset_index(drop=True)
            with RawBatchStreamer(va_ds, batch_size=4, workers=1, prefetch=1) as streamer:
                s_err_standalone, cnt_standalone = compute_exact_running_bias(
                    bundle.eval_model,
                    last_2["model_state_dict"],
                    tr_ds,
                    tr_days,
                    tr_pre,
                    streamer,
                    torch.device("cpu"),
                    use_amp=False,
                    use_channels_last=True,
                )
                _, fused_bias = evaluate_stage2_validation(
                    ema_eval_model=bundle.eval_model,
                    ema_state=best_1["model_state_dict"],
                    val_ds=va_ds,
                    val_df=val_df,
                    val_active_days=va_days,
                    val_preproc=va_pre,
                    streamer=streamer,
                    heldout_block_mask=np.ones((2, 5), dtype=bool),
                    device=torch.device("cpu"),
                    block_size=9,
                    min_valid_frac=0.5,
                    use_amp=False,
                    use_channels_last=True,
                    raw_eval_model=bundle.get_raw_eval_model(),
                    raw_state=last_2["model_state_dict"],
                    train_preproc=tr_pre,
                    train_active_days=tr_days,
                )
            assert fused_bias is not None
            self.assertTrue(torch.allclose(s_err_standalone, fused_bias[0], atol=1e-5))
            self.assertTrue(torch.equal(cnt_standalone, fused_bias[1]))

            # KeyboardInterrupt atomic save + resume recovery
            orig_fwd = Stage2CompositeLoss.forward
            calls = {"n": 0}

            def _interrupt_on_second(self_loss, *args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise KeyboardInterrupt("simulated ctrl-c")
                return orig_fwd(self_loss, *args, **kwargs)

            int_dir = exp_cfg.data.checkpoints_dir / "stage2" / "interrupt_test"
            with mock.patch.object(Stage2CompositeLoss, "forward", _interrupt_on_second):
                with self.assertRaises(KeyboardInterrupt):
                    with redirect_stdout(io.StringIO()):
                        train_stage2_unet_run(
                            exp_cfg,
                            fold=0,
                            mode="inner_val",
                            ckpt_dir=int_dir,
                            epochs_override=2,
                            device="cpu",
                            enable_mlflow=False,
                            overwrite=True,
                        )
            mid_ckpt = load_checkpoint(int_dir / "last.pt")
            self.assertFalse(mid_ckpt["epoch_completed"])
            with redirect_stdout(io.StringIO()):
                resumed_int = train_stage2_unet_run(
                    exp_cfg,
                    fold=0,
                    mode="inner_val",
                    ckpt_dir=int_dir,
                    epochs_override=2,
                    device="cpu",
                    enable_mlflow=False,
                    resume=True,
                )
            self.assertTrue(resumed_int["completed"])
            self.assertEqual(resumed_int["epochs_run"], 2)

    def test_inner_sweep_selection_resume_and_constraints(self) -> None:
        # Unit test selection constraint + fallback
        synth = [
            {"lambda_mass": 0.2, "lambda_anom": 0.25, "lambda_bnd": 1.0, "best_epoch": 3, "best_epoch_budget": 4, "best_val_ubrmse": 0.030, "best_val_metrics": {"r2_9km": 0.80, "porosity_viol": 0.001}},
            {"lambda_mass": 0.5, "lambda_anom": 0.50, "lambda_bnd": 1.0, "best_epoch": 5, "best_epoch_budget": 6, "best_val_ubrmse": 0.035, "best_val_metrics": {"r2_9km": 0.96, "porosity_viol": 0.002}},
            {"lambda_mass": 1.0, "lambda_anom": 0.50, "lambda_bnd": 1.0, "best_epoch": 4, "best_epoch_budget": 5, "best_val_ubrmse": 0.032, "best_val_metrics": {"r2_9km": 0.97, "porosity_viol": 0.050}},
        ]
        sel = select_best_inner_sweep_config(synth, r2_9km_min=0.95, max_porosity_viol=0.01)
        self.assertTrue(sel["feasible"])
        self.assertEqual((sel["lambda_mass"], sel["lambda_anom"], sel["best_epoch_budget"]), (0.5, 0.5, 6))

        sel_fb = select_best_inner_sweep_config(synth[:1], r2_9km_min=0.95, max_porosity_viol=0.01)
        self.assertFalse(sel_fb["feasible"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, cfg_path = _build_stage2_workspace(root, n_days=8, epochs=2, patience=1)
            exp_cfg = load_experiment_config(cfg_path)
            sweep_buf = io.StringIO()
            with redirect_stdout(sweep_buf):
                sweep = run_stage2_inner_sweep(
                    exp_cfg,
                    fold=0,
                    device="cpu",
                    enable_mlflow=False,
                    overwrite=True,
                )
            sweep_out = sweep_buf.getvalue()
            self.assertIn("--- Stage 2 Inner Sweep Results ---", sweep_out)
            self.assertIn("[SWEEP DONE]", sweep_out)
            self.assertEqual(sweep["completed_configs"], 4)
            self.assertTrue((exp_cfg.data.outputs_dir / "stage2_inner_sweep.json").exists())

            # Resume skips already completed configs cleanly
            skip_buf = io.StringIO()
            with redirect_stdout(skip_buf):
                sweep_resumed = run_stage2_inner_sweep(
                    exp_cfg,
                    fold=0,
                    device="cpu",
                    enable_mlflow=False,
                    resume=True,
                )
            self.assertEqual(sweep_resumed["completed_configs"], 4)
            self.assertIn("[SKIP]", skip_buf.getvalue())

    def test_refit_eval_aggregate_and_cli_smoke_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, cfg_path = _build_stage2_workspace(root, n_days=8, epochs=2, patience=1)
            exp_cfg = load_experiment_config(cfg_path)

            # Refit ignores early_stop_patience=1 and trains exact fixed epochs=2;
            # verify launch_mlflow_ui=True calls ensure_mlflow_ui_running and prints MLflow UI status.
            refit_buf = io.StringIO()
            with mock.patch(
                "thesis_sm.modeling.train_stage2.ensure_mlflow_ui_running",
                return_value={"status": "started", "url": "http://127.0.0.1:5000", "pid": 9999, "log_path": "/tmp/ui.log", "command": "mlflow ui"},
            ) as mock_ui:
                with redirect_stdout(refit_buf):
                    report = run_stage2_unet(
                        exp_cfg,
                        fold=0,
                        mode="refit",
                        epochs=2,
                        device="cpu",
                        enable_mlflow=True,
                        launch_mlflow_ui=True,
                        overwrite=True,
                    )
            mock_ui.assert_called_once()
            self.assertIn("MLflow UI       : http://127.0.0.1:5000 (auto-started pid=9999", refit_buf.getvalue())

            final_ema_path = exp_cfg.data.checkpoints_dir / "stage2" / "fold_0" / "final_ema.pt"
            self.assertTrue(final_ema_path.exists())
            final_ckpt = load_checkpoint(final_ema_path)
            self.assertEqual(final_ckpt["epochs_run"], 2)
            for k, v in final_ckpt["ema_state_dict"]["shadow"].items():
                self.assertTrue(torch.equal(final_ckpt["model_state_dict"][k], v))

            out_dir = exp_cfg.data.outputs_dir
            self.assertTrue((out_dir / "preds_fold_0.parquet").exists())
            self.assertTrue((out_dir / "summary_9km_and_porosity.json").exists())
            self.assertTrue((out_dir / "run_manifest.json").exists())
            self.assertTrue((out_dir / "stage2_unet_5fold_metrics.json").exists())
            self.assertTrue((out_dir / "stage2_unet_station_preds.parquet").exists())

            with redirect_stdout(io.StringIO()):
                diag_rep = run_eval_4b(run_dir=out_dir, config_path=cfg_path)
            self.assertAlmostEqual(diag_rep["overall"]["ubrmse"], report["overall"]["ubrmse"], places=6)

            # CLI --smoke-test isolates artifacts to _smoke/
            with redirect_stdout(io.StringIO()):
                main(
                    [
                        "train-stage2-unet",
                        "--config",
                        str(cfg_path),
                        "--fold",
                        "0",
                        "--mode",
                        "inner_val",
                        "--smoke-test",
                        "--no-mlflow-ui",
                        "--no-progress",
                    ]
                )
            self.assertTrue((exp_cfg.data.checkpoints_dir / "stage2" / "_smoke" / "inner_val_fold_0" / "last.pt").exists())
            self.assertTrue((out_dir / "_smoke" / "stage2_inner_val_fold_0.json").exists())

    def test_spatial_batch_transform_and_patched_stage2_run_with_progress_log(self) -> None:
        torch.manual_seed(0)
        b, c, h, w = 2, 4, 24, 32
        x = torch.arange(b * c * h * w, dtype=torch.float32).reshape(b, c, h, w)
        sm = torch.full((b, 1, h, w), 0.20)
        y = torch.zeros((b, 1, h, w))
        st = torch.zeros((b, 1, h, w), dtype=torch.bool)
        st[0, 0, 5, 7] = True
        st[0, 0, 18, 25] = True
        st[1, 0, 12, 16] = True
        # Encode coordinates in channel 0 of y & running_bias to verify exact alignment after crop + D4 aug
        yy_grid = torch.arange(h, dtype=torch.float32).view(1, 1, h, 1).expand(b, 1, h, w)
        xx_grid = torch.arange(w, dtype=torch.float32).view(1, 1, 1, w).expand(b, 1, h, w)
        y = yy_grid * 100.0 + xx_grid
        rb = (yy_grid[0, 0] * 100.0 + xx_grid[0, 0]).clone()
        sat = torch.full((1, 1, h, w), 0.45)
        land = torch.ones((1, 1, h, w), dtype=torch.bool)

        gen = torch.Generator().manual_seed(123)
        x_o, sm_o, y_o, st_o, sat_o, land_o, rb_o = apply_stage2_spatial_batch_transform(
            x=x,
            sm_surface=sm,
            y_ground=y,
            station_mask=st,
            theta_sat=sat,
            land_mask=land,
            running_bias=rb,
            patch_size=16,
            spatial_augment=True,
            station_dropout_prob=0.5,
            generator=gen,
            use_channels_last=True,
        )
        self.assertEqual(tuple(x_o.shape), (2, 4, 16, 16))
        self.assertEqual(tuple(y_o.shape), (2, 1, 16, 16))
        self.assertIsNotNone(rb_o)
        assert rb_o is not None
        self.assertTrue(torch.equal(y_o, rb_o))
        self.assertGreaterEqual(int(st_o.sum().item()), 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, cfg_path = _build_stage2_workspace(root, n_days=8, epochs=2, patience=5)
            exp_cfg = load_experiment_config(cfg_path)
            exp_cfg.stage2_unet.freeze_encoder_levels = (0, 1, 2, 3)
            exp_cfg.stage2_unet.freeze_bottleneck = True
            exp_cfg.stage2_unet.freeze_decoder_levels = (0, 1)
            exp_cfg.stage2_unet.decoder_dropout_override = 0.25
            exp_cfg.stage2_unet.lambda_station = 0.1
            exp_cfg.stage2_unet.lambda_tv = 0.05
            exp_cfg.stage2_unet.patch_size = 16
            exp_cfg.stage2_unet.spatial_augment = True
            exp_cfg.stage2_unet.station_dropout_prob = 0.25

            ckpt_dir = exp_cfg.data.checkpoints_dir / "stage2" / "patched_inner_val"
            with redirect_stdout(io.StringIO()):
                res = train_stage2_unet_run(
                    exp_cfg,
                    fold=0,
                    mode="inner_val",
                    ckpt_dir=ckpt_dir,
                    epochs_override=1,
                    device="cpu",
                    enable_mlflow=False,
                    overwrite=True,
                )
            self.assertLess(res["trainable_param_count"], 30_000)
            self.assertTrue(np.isfinite(res["best_val_ubrmse"]))
            prog_txt = exp_cfg.runtime.progress_log_path.read_text(encoding="utf-8")
            self.assertIn("[1/2 |  50.0%]", prog_txt)
            self.assertIn("tv=", prog_txt)

    def test_warmup_cosine_plateau_scheduler_zero_head_and_resume(self) -> None:
        # 1. Warmup + cosine curve continuity
        self.assertAlmostEqual(compute_warmup_cosine_lr(0, 10, 4, 1e-4, 1e-5, warmup_start_factor=0.1), 1e-5)
        self.assertAlmostEqual(compute_warmup_cosine_lr(2, 10, 4, 1e-4, 1e-5, warmup_start_factor=0.1), 5.5e-5)
        self.assertAlmostEqual(compute_warmup_cosine_lr(4, 10, 4, 1e-4, 1e-5, warmup_start_factor=0.1), 1e-4)
        self.assertAlmostEqual(compute_warmup_cosine_lr(7, 10, 4, 1e-4, 1e-5, warmup_start_factor=0.1), 0.5 * (1e-4 + 1e-5))
        self.assertAlmostEqual(compute_warmup_cosine_lr(10, 10, 4, 1e-4, 1e-5, warmup_start_factor=0.1), 1e-5)

        # 2. Plateau scheduler: warmup suppression, patience decay, min_lr floor, state_dict, and refit fallback
        p_deep = torch.nn.Parameter(torch.zeros(2))
        p_dec = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.SGD([{"params": [p_deep], "lr": 1e-5}, {"params": [p_dec], "lr": 4e-5}])
        sched = Stage2LRScheduler(
            mode="plateau",
            total_steps=20,
            warmup_steps=4,
            warmup_epochs=1,
            encoder_deep_lr=1e-5,
            encoder_deep_min_lr=2.5e-6,
            decoder_lr=4e-5,
            decoder_min_lr=1e-5,
            plateau_factor=0.5,
            plateau_patience=2,
            plateau_min_delta=1e-4,
            plateau_cooldown=0,
            is_refit=False,
        )
        d0, c0 = sched.apply_step(opt, 0)
        self.assertAlmostEqual(d0, 1e-6)
        self.assertAlmostEqual(c0, 4e-6)
        d_full, c_full = sched.apply_step(opt, 4)
        self.assertAlmostEqual(d_full, 1e-5)
        self.assertAlmostEqual(c_full, 4e-5)

        # Warmup epoch (epoch=0, <= warmup_epochs=1) sets initial best and suppresses bad-epoch count
        self.assertFalse(sched.step_epoch(opt, 0.090, epoch=0, feasible=True))
        self.assertEqual(sched.num_bad_epochs, 0)
        # Stagnant epochs after warmup
        self.assertFalse(sched.step_epoch(opt, 0.091, epoch=1, feasible=True))
        self.assertEqual(sched.num_bad_epochs, 1)
        self.assertTrue(sched.step_epoch(opt, 0.092, epoch=2, feasible=True))
        self.assertEqual(sched.num_reductions, 1)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 5e-6)
        self.assertAlmostEqual(opt.param_groups[1]["lr"], 2e-5)

        # Second decay reaches min_lr floor, third attempt cannot reduce further
        self.assertFalse(sched.step_epoch(opt, 0.092, epoch=3, feasible=True))
        self.assertTrue(sched.step_epoch(opt, 0.092, epoch=4, feasible=True))
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 2.5e-6)
        self.assertAlmostEqual(opt.param_groups[1]["lr"], 1e-5)
        self.assertFalse(sched.step_epoch(opt, 0.092, epoch=5, feasible=True))
        self.assertFalse(sched.step_epoch(opt, 0.092, epoch=6, feasible=True))
        self.assertEqual(sched.num_reductions, 2)

        saved_state = sched.state_dict()
        sched_copy = Stage2LRScheduler(
            mode="plateau",
            total_steps=20,
            warmup_steps=4,
            warmup_epochs=1,
            encoder_deep_lr=1e-5,
            encoder_deep_min_lr=2.5e-6,
            decoder_lr=4e-5,
            decoder_min_lr=1e-5,
            is_refit=False,
        )
        sched_copy.load_state_dict(saved_state)
        self.assertEqual(sched_copy.state_dict(), saved_state)

        refit_sched = Stage2LRScheduler(
            mode="plateau",
            total_steps=20,
            warmup_steps=4,
            warmup_epochs=1,
            encoder_deep_lr=1e-5,
            encoder_deep_min_lr=1e-6,
            decoder_lr=4e-5,
            decoder_min_lr=4e-6,
            is_refit=True,
        )
        self.assertEqual(refit_sched.effective_mode, "warmup_cosine")
        self.assertFalse(refit_sched.step_epoch(opt, 0.5, epoch=1, feasible=True))

        # 3 & 4. reset_head_to_zero + plateau end-to-end & resume
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, cfg_path = _build_stage2_workspace(root, n_days=8, epochs=3, patience=5)
            exp_cfg = load_experiment_config(cfg_path)
            exp_cfg.stage2_unet.lr_scheduler = "plateau"
            exp_cfg.stage2_unet.warmup_epochs = 1
            exp_cfg.stage2_unet.plateau_patience = 1
            exp_cfg.stage2_unet.plateau_factor = 0.5
            exp_cfg.stage2_unet.reset_head_to_zero = True

            s1_sd = load_checkpoint(exp_cfg.data.checkpoints_dir / "stage1" / "fold_0" / "best.pt")["model_state_dict"]
            bundle = Stage2ModelBundle(exp_cfg, torch.device("cpu"), compile_enabled=False)
            bundle.load_weights_and_freeze(s1_sd, stage2_cfg=exp_cfg.stage2_unet)
            bundle.raw_train_model.eval()
            with torch.no_grad():
                x_probe = torch.randn(1, 30, 18, 45)
                sm_probe = torch.full((1, 1, 18, 45), 0.25)
                pred_zero = bundle.raw_train_model(x_probe, sm_surface=sm_probe)
                self.assertTrue(torch.allclose(pred_zero, sm_probe, atol=1e-6))
                for k, v in s1_sd.items():
                    if k.startswith(("enc_blocks.", "dec_blocks.")):
                        self.assertTrue(torch.equal(bundle.raw_train_model.state_dict()[k], v))

            ckpt_dir = exp_cfg.data.checkpoints_dir / "stage2" / "plateau_resume_test"
            with redirect_stdout(io.StringIO()):
                sum_ep1 = train_stage2_unet_run(
                    exp_cfg,
                    fold=0,
                    mode="inner_val",
                    ckpt_dir=ckpt_dir,
                    bundle=bundle,
                    epochs_override=1,
                    device="cpu",
                    enable_mlflow=False,
                    overwrite=True,
                )
            ckpt1 = load_checkpoint(ckpt_dir / "last.pt")
            self.assertIn("lr_scheduler_state_dict", ckpt1)
            self.assertEqual(ckpt1["lr_scheduler_state_dict"]["effective_mode"], "plateau")
            self.assertEqual(sum_ep1["lr_scheduler_effective"], "plateau")

            with redirect_stdout(io.StringIO()):
                sum_ep3 = train_stage2_unet_run(
                    exp_cfg,
                    fold=0,
                    mode="inner_val",
                    ckpt_dir=ckpt_dir,
                    bundle=bundle,
                    epochs_override=3,
                    device="cpu",
                    enable_mlflow=False,
                    resume=True,
                )
            self.assertEqual(sum_ep3["epochs_run"], 3)
            self.assertEqual(sum_ep3["lr_scheduler_effective"], "plateau")


if __name__ == "__main__":
    unittest.main()
