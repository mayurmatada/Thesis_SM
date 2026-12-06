"""Unit and integration tests for Phase 3 Stage 1 U-Net pretraining and zero-shot evaluation."""

from __future__ import annotations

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
from thesis_sm.eval.diagnostics import run_eval_4b
from thesis_sm.modeling.config import load_experiment_config
from thesis_sm.modeling.losses import Stage1HuberSSIMLoss
from thesis_sm.modeling.runtime import load_checkpoint
from thesis_sm.modeling.spatial_ops import aggregate_9km_numpy, residual_correct_1km_proxy
from thesis_sm.modeling.train_stage1 import (
    _format_duration,
    aggregate_stage1_unet_metrics,
    apply_smap_channel_dropout,
    compute_warmup_cosine_lr,
    evaluate_stage1_unet_fold,
    resolve_stage1_folds,
    run_stage1_unet,
    train_stage1_unet_fold,
)


def _build_stage1_unet_workspace(
    root: Path,
    n_days: int = 8,
    h: int = 18,
    w: int = 45,
    epochs: int = 2,
    patience: int = 5,
    poison_fold0_proxy: bool = True,
) -> tuple[Path, Path, Path]:
    comp = root / "Compiled"
    ds_dir = comp / "downscale"
    proxies_dir = ds_dir / "proxies"
    comp.mkdir(parents=True, exist_ok=True)
    ds_dir.mkdir(parents=True, exist_ok=True)
    proxies_dir.mkdir(parents=True, exist_ok=True)

    start = dt.date(2020, 5, 1)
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
    clay_map = (10.0 + 20.0 * xx).astype(np.float32)

    static_arr = np.full((len(static_names), h, w), 0.5, dtype=np.float32)
    static_arr[static_names.index("clay_0_5")] = clay_map
    static_arr[static_names.index("theta_sat")] = 0.48
    static_arr[static_names.index("water_mask_1km")] = (~valid_mask).astype(np.float32)
    static_arr[:, ~valid_mask] = np.nan
    np.save(comp / "static_1km.npy", static_arr)

    dyn_mm = np.memmap(comp / "dynamic_base.dat", dtype=np.float32, mode="w+", shape=(n_days, len(dyn_base_names), h, w))
    lst_mm = np.memmap(comp / "lst_recon_4a.dat", dtype=np.float32, mode="w+", shape=(n_days, len(lst_names), h, w))
    proxy_mm = np.memmap(proxies_dir / "lgbm_delta_fold_0.dat", dtype=np.float32, mode="w+", shape=(n_days, h, w))

    sm_idx = dyn_base_names.index("sm_surface")
    dsmap_idx = dyn_base_names.index("dSMAP_1d")
    imp_idx = lst_names.index("lst_imputed_mask")

    rng = np.random.default_rng(7)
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

        delta = residual_correct_1km_proxy(true_1km, valid_mask, block_size=9)
        if poison_fold0_proxy:
            # Put extreme values in held-out outer fold 0 to verify it never enters Stage 1 train/val loss
            delta = np.where(folds == 0, 1000.0, delta).astype(np.float32)
        delta = np.where(valid_mask, delta, np.nan).astype(np.float32)
        proxy_mm[t] = delta

    dyn_mm.flush()
    lst_mm.flush()
    proxy_mm.flush()

    nets = ["Mesonet", "ARM", "USCRN", "SOILSCAPE"]
    obs_rows = []
    for k in range(5):
        for s_off, row_pos in enumerate((4, 13)):
            col_pos = k * 9 + 4 + s_off
            st_id = f"ST_{k}_{s_off}"
            net = nets[(k + s_off) % len(nets)]
            for t in range(n_days):
                sm_val = float(dyn_mm[t, sm_idx, row_pos, col_pos] + rng.normal(0.0, 0.01))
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
                        "soil_moisture": np.float32(np.clip(sm_val, 0.03, 0.45)),
                        "soil_temp_c": np.float32(18.0),
                        "minutes_from_target": np.float32(0.0),
                    }
                )
    del dyn_mm, lst_mm, proxy_mm
    pd.DataFrame(obs_rows).to_parquet(ds_dir / "ground_station_obs.parquet", index=False)

    cfg_dict = {
        "name": "test_stage1_unet",
        "description": "Synthetic Stage 1 U-Net test config",
        "data": {
            "compiled_dir": comp.as_posix(),
            "downscale_dir": ds_dir.as_posix(),
            "proxies_dir": proxies_dir.as_posix(),
            "checkpoints_dir": (root / "Checkpoints" / "exp00").as_posix(),
            "outputs_dir": (root / "Outputs" / "exp00").as_posix(),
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
        "stage1_lgbm": {
            "proxy_dtype": "float32",
        },
        "stage1_unet": {
            "epochs": epochs,
            "warmup_epochs": 1,
            "lr": 0.001,
            "min_lr": 0.0001,
            "weight_decay": 0.0001,
            "grad_clip": 1.0,
            "ema_decay": 0.9,
            "huber_delta": 0.02,
            "w_ssim": 0.15,
            "ssim_window_size": 5,
            "ssim_data_range": 0.5,
            "smap_dropout_prob": 0.25,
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
            "mlflow_experiment": "Test_Stage1_UNet",
            "progress_log_path": (root / "progress.log").as_posix(),
        },
    }
    cfg_path = root / "exp_stage1.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
    return comp, ds_dir, cfg_path


class TestTrainStage1UNet(unittest.TestCase):
    def test_resolve_stage1_folds_and_validation(self) -> None:
        expected = {
            0: ((2, 3, 4), 1),
            1: ((0, 3, 4), 2),
            2: ((0, 1, 4), 3),
            3: ((0, 1, 2), 4),
            4: ((1, 2, 3), 0),
        }
        for k, exp in expected.items():
            train_folds, val_fold = resolve_stage1_folds(k, n_folds=5)
            self.assertEqual((train_folds, val_fold), exp)
            self.assertNotIn(k, train_folds)
            self.assertNotIn(val_fold, train_folds)
            self.assertNotEqual(k, val_fold)

        with self.assertRaises(ValueError):
            resolve_stage1_folds(0, n_folds=2)
        with self.assertRaises(ValueError):
            resolve_stage1_folds(5, n_folds=5)
        with self.assertRaises(ValueError):
            resolve_stage1_folds(-1, n_folds=5)

    def test_warmup_cosine_lr_schedule(self) -> None:
        self.assertAlmostEqual(compute_warmup_cosine_lr(0, total_steps=10, warmup_steps=4, base_lr=1e-3, min_lr=1e-5), 2.5e-4)
        self.assertAlmostEqual(compute_warmup_cosine_lr(3, total_steps=10, warmup_steps=4, base_lr=1e-3, min_lr=1e-5), 1e-3)
        self.assertAlmostEqual(compute_warmup_cosine_lr(4, total_steps=10, warmup_steps=4, base_lr=1e-3, min_lr=1e-5), 1e-3)
        mid = compute_warmup_cosine_lr(7, total_steps=10, warmup_steps=4, base_lr=1e-3, min_lr=1e-5)
        self.assertAlmostEqual(mid, 0.5 * (1e-3 + 1e-5), places=8)
        self.assertAlmostEqual(compute_warmup_cosine_lr(10, total_steps=10, warmup_steps=4, base_lr=1e-3, min_lr=1e-5), 1e-5)
        self.assertAlmostEqual(compute_warmup_cosine_lr(0, total_steps=6, warmup_steps=0, base_lr=1e-3, min_lr=1e-5), 1e-3)

    def test_format_duration(self) -> None:
        self.assertEqual(_format_duration(-1.0), "?")
        self.assertEqual(_format_duration(42.14), "42.1s")
        self.assertEqual(_format_duration(125.0), "2m 05s")
        self.assertEqual(_format_duration(3725.0), "1h 02m")

    def test_smap_channel_dropout(self) -> None:
        x = torch.ones((4, 6, 4, 4), dtype=torch.float32)
        self.assertIs(apply_smap_channel_dropout(x, sm_idx=0, dsmap_idx=1, prob=0.0), x)

        x_all = apply_smap_channel_dropout(x, sm_idx=0, dsmap_idx=1, prob=1.0)
        self.assertTrue(torch.equal(x, torch.ones_like(x)))  # Original tensor not mutated
        self.assertTrue(torch.equal(x_all[:, :2], torch.zeros((4, 2, 4, 4))))
        self.assertTrue(torch.equal(x_all[:, 2:], torch.ones((4, 4, 4, 4))))

        g1 = torch.Generator().manual_seed(123)
        g2 = torch.Generator().manual_seed(123)
        x_p1 = apply_smap_channel_dropout(x, sm_idx=0, dsmap_idx=1, prob=0.5, generator=g1)
        x_p2 = apply_smap_channel_dropout(x, sm_idx=0, dsmap_idx=1, prob=0.5, generator=g2)
        self.assertTrue(torch.equal(x_p1, x_p2))
        with self.assertRaises(ValueError):
            apply_smap_channel_dropout(x, sm_idx=0, dsmap_idx=1, prob=1.2)

    def test_train_stage1_fold_isolation_resume_skip_interrupt_early_stop_and_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, cfg_path = _build_stage1_unet_workspace(
                root,
                n_days=8,
                epochs=2,
                patience=5,
                poison_fold0_proxy=True,
            )
            exp_cfg = load_experiment_config(cfg_path)

            # Missing proxy file check
            with self.assertRaises(FileNotFoundError):
                train_stage1_unet_fold(exp_cfg, fold=1, device="cpu", enable_mlflow=False)

            # 1) Train 1 epoch first so we can verify --resume continuation
            buf = io.StringIO()
            with redirect_stdout(buf):
                sum_ep1 = train_stage1_unet_fold(
                    exp_cfg,
                    fold=0,
                    resume=False,
                    overwrite=True,
                    device="cpu",
                    enable_mlflow=True,
                    max_epochs_override=1,
                )
            self.assertEqual(sum_ep1["train_folds"], [2, 3, 4])
            self.assertEqual(sum_ep1["inner_val_fold"], 1)
            self.assertEqual(sum_ep1["epochs_run"], 1)
            self.assertLess(sum_ep1["best_val_loss"], 1.0)  # Poisoned fold 0 (1000.0) never leaked!
            self.assertTrue(np.isfinite(sum_ep1["best_val_loss"]))

            stdout_ep1 = buf.getvalue()
            self.assertIn("[Fold 0] Loading datasets", stdout_ep1)
            self.assertIn("[Fold 0] Data ready:", stdout_ep1)
            self.assertIn("[Fold 0] Model ready:", stdout_ep1)
            self.assertIn("MLflow URL      : http://127.0.0.1:5000/#/experiments/", stdout_ep1)
            self.assertIn("Start MLflow UI : mlflow ui --backend-store-uri", stdout_ep1)
            self.assertIn("[Fold 0] Ep 01/01 | train=", stdout_ep1)
            self.assertIn("val=", stdout_ep1)
            self.assertIn("*BEST*", stdout_ep1)

            ckpt_dir = exp_cfg.data.checkpoints_dir / "stage1" / "fold_0"
            last_1 = load_checkpoint(ckpt_dir / "last.pt")
            best_1 = load_checkpoint(ckpt_dir / "best.pt")
            self.assertEqual(last_1["epoch"], 0)
            self.assertTrue(last_1["epoch_completed"])
            self.assertIsNotNone(last_1["mlflow_run_id"])
            # best.pt model_state_dict holds EMA shadow weights
            for k, v in best_1["ema_state_dict"]["shadow"].items():
                self.assertTrue(torch.equal(best_1["model_state_dict"][k], v))

            # 2) Resume to target 2 epochs -> doubles global_step & reuses mlflow_run_id
            with redirect_stdout(io.StringIO()):
                sum_ep2 = train_stage1_unet_fold(
                    exp_cfg,
                    fold=0,
                    resume=True,
                    overwrite=False,
                    device="cpu",
                    enable_mlflow=True,
                    max_epochs_override=2,
                )
            self.assertEqual(sum_ep2["epochs_run"], 2)
            self.assertEqual(sum_ep2["global_step"], 2 * sum_ep1["global_step"])
            last_2 = load_checkpoint(ckpt_dir / "last.pt")
            self.assertEqual(last_2["mlflow_run_id"], last_1["mlflow_run_id"])
            self.assertTrue(last_2["completed"])
            self.assertTrue(exp_cfg.data.mlflow_db.exists())
            self.assertIn("mlflow ui --backend-store-uri", exp_cfg.runtime.progress_log_path.read_text(encoding="utf-8"))

            # 3) Idempotent skip when completed and overwrite=False, resume=False
            skip_buf = io.StringIO()
            with redirect_stdout(skip_buf):
                sum_skip = train_stage1_unet_fold(exp_cfg, fold=0, device="cpu", enable_mlflow=False)
            self.assertIn("[SKIP]", skip_buf.getvalue())
            self.assertEqual(sum_skip["global_step"], sum_ep2["global_step"])

            # 4) Zero-shot evaluation + aggregate + eval-4b compatibility
            _, eval_sum = evaluate_stage1_unet_fold(exp_cfg, fold=0, device="cpu")
            self.assertGreater(eval_sum["n_station_obs"], 0)
            self.assertTrue(np.isfinite(eval_sum["consistency_9km_all"]["r2_9km"]))

            out_dir = exp_cfg.data.outputs_dir
            s1_out = out_dir / "stage1"
            report = aggregate_stage1_unet_metrics(
                exp_cfg,
                out_dir=out_dir,
                stage1_out_dir=s1_out,
                fold_train_summaries={0: sum_ep2},
            )
            self.assertTrue((out_dir / "stage1_unet_5fold_metrics.json").exists())
            self.assertTrue((out_dir / "stage1_unet_station_preds.parquet").exists())
            self.assertTrue((s1_out / "preds_fold_0.parquet").exists())
            self.assertTrue((s1_out / "summary_9km_and_porosity.json").exists())
            self.assertTrue((s1_out / "run_manifest.json").exists())
            self.assertIn("consistency_9km", report)
            self.assertIn("porosity_violations", report)

            with redirect_stdout(io.StringIO()):
                diag_rep = run_eval_4b(run_dir=s1_out, config_path=cfg_path)
            self.assertAlmostEqual(diag_rep["overall"]["ubrmse"], report["overall"]["ubrmse"], places=6)

            # 5) KeyboardInterrupt atomic save + resume recovery
            orig_fwd = Stage1HuberSSIMLoss.forward
            calls = {"n": 0}

            def _interrupt_on_second(self_loss, pred, target, mask):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise KeyboardInterrupt()
                return orig_fwd(self_loss, pred, target, mask)

            with mock.patch.object(Stage1HuberSSIMLoss, "forward", _interrupt_on_second):
                with self.assertRaises(KeyboardInterrupt):
                    train_stage1_unet_fold(
                        exp_cfg,
                        fold=0,
                        overwrite=True,
                        device="cpu",
                        enable_mlflow=False,
                        max_epochs_override=2,
                    )
            ckpt_int = load_checkpoint(ckpt_dir / "last.pt")
            self.assertEqual(ckpt_int["epoch"], 0)
            self.assertFalse(ckpt_int["epoch_completed"])
            self.assertFalse(ckpt_int["completed"])

            with redirect_stdout(io.StringIO()):
                sum_rec = train_stage1_unet_fold(
                    exp_cfg,
                    fold=0,
                    resume=True,
                    device="cpu",
                    enable_mlflow=False,
                    max_epochs_override=2,
                )
            self.assertTrue(sum_rec["completed"])
            self.assertEqual(sum_rec["epochs_run"], 2)

            # 6) Early stopping when inner val loss fails to improve
            val_losses = iter(
                [
                    {"loss_total": 0.05, "loss_huber": 0.04, "loss_ssim": 0.06, "n_pixels": 100.0},
                    {"loss_total": 0.08, "loss_huber": 0.07, "loss_ssim": 0.07, "n_pixels": 100.0},
                    {"loss_total": 0.09, "loss_huber": 0.08, "loss_ssim": 0.07, "n_pixels": 100.0},
                ]
            )
            exp_cfg.stage1_unet.early_stop_patience = 1
            with mock.patch(
                "thesis_sm.modeling.train_stage1.evaluate_stage1_proxy_loss",
                side_effect=lambda *args, **kwargs: next(val_losses),
            ):
                with redirect_stdout(io.StringIO()):
                    sum_es = train_stage1_unet_fold(
                        exp_cfg,
                        fold=0,
                        overwrite=True,
                        device="cpu",
                        enable_mlflow=False,
                        max_epochs_override=4,
                    )
            self.assertEqual(sum_es["epochs_run"], 2)
            self.assertEqual(sum_es["best_epoch"], 0)

    def test_cli_train_stage1_unet_smoke_and_eval_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, cfg_path = _build_stage1_unet_workspace(
                root,
                n_days=8,
                epochs=2,
                patience=5,
                poison_fold0_proxy=False,
            )
            with redirect_stdout(io.StringIO()):
                main(
                    [
                        "train-stage1-unet",
                        "--config",
                        str(cfg_path),
                        "--fold",
                        "0",
                        "--smoke-test",
                        "--no-compile",
                        "--overwrite",
                        "--no-mlflow-ui",
                    ]
                )
            exp_cfg = load_experiment_config(cfg_path)
            smoke_ckpt = exp_cfg.data.checkpoints_dir / "stage1" / "_smoke" / "fold_0" / "best.pt"
            smoke_metrics = exp_cfg.data.outputs_dir / "_smoke" / "stage1_unet_5fold_metrics.json"
            self.assertTrue(smoke_ckpt.exists())
            self.assertTrue(smoke_metrics.exists())

            # Remove metrics file and regenerate via --eval-only
            smoke_metrics.unlink()
            with redirect_stdout(io.StringIO()):
                main(
                    [
                        "train-stage1-unet",
                        "--config",
                        str(cfg_path),
                        "--fold",
                        "0",
                        "--smoke-test",
                        "--eval-only",
                    ]
                )
            self.assertTrue(smoke_metrics.exists())

            # Verify default launch_mlflow_ui=True calls ensure_mlflow_ui_running and prints URL
            ui_buf = io.StringIO()
            with mock.patch(
                "thesis_sm.modeling.train_stage1.ensure_mlflow_ui_running",
                return_value={
                    "status": "started",
                    "url": "http://127.0.0.1:5055",
                    "pid": 12345,
                    "log_path": "/tmp/thesis_sm_mlflow_ui.log",
                    "command": "mlflow ui --port 5055",
                },
            ) as ui_mock, redirect_stdout(ui_buf):
                run_stage1_unet(
                    exp_cfg,
                    fold=0,
                    smoke_test=True,
                    no_compile=True,
                    overwrite=True,
                    device="cpu",
                    mlflow_port=5055,
                )
            ui_mock.assert_called_once_with(exp_cfg.data.mlflow_db, port=5055)
            out_txt = ui_buf.getvalue()
            self.assertIn("MLflow UI       : http://127.0.0.1:5055 (auto-started pid=12345", out_txt)
            self.assertIn("http://127.0.0.1:5055/#/experiments/", out_txt)


if __name__ == "__main__":
    unittest.main()
