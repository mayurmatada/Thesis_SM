"""Unit tests for ExperimentConfig, single-path runtime, EMA/checkpoints, DownscaleDataset, samplers, and CLI."""

from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import yaml

from thesis_sm.cli import build_parser, main
from thesis_sm.config import DEFAULT_LST_4A_NAMES, DEFAULT_STEP_4B_DYN, DEFAULT_STEP_4B_STATIC
from thesis_sm.modeling import (
    DataPathsConfig,
    ExperimentConfig,
    ModelConfig,
    RuntimeConfig,
    Stage1LGBMConfig,
    Stage1UNetConfig,
    Stage2UNetConfig,
    load_experiment_config,
)
from thesis_sm.modeling.dataset import (
    DownscaleDataset,
    GPUInputPreprocessor,
    YearStratifiedDaySampler,
    raw_threaded_batches,
    threaded_batches,
)
from thesis_sm.modeling.runtime import (
    EMA,
    FileProgressLogger,
    MLflowRunLogger,
    amp_autocast,
    bootstrap_environment,
    build_adamw,
    ensure_mlflow_ui_running,
    get_device,
    load_checkpoint,
    maybe_compile_model,
    save_checkpoint_atomic,
    save_on_interrupt,
    seed_everything,
    unwrap_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_synthetic_downscale_workspace(root: Path, dates: list[str], h: int = 10, w: int = 12) -> tuple[Path, Path]:
    comp = root / "Compiled"
    ds_dir = comp / "downscale"
    comp.mkdir(parents=True, exist_ok=True)
    ds_dir.mkdir(parents=True, exist_ok=True)

    t_len = len(dates)
    dyn_base_names = list(DEFAULT_STEP_4B_DYN) + ["tmin", "swe"]
    lst_names = list(DEFAULT_LST_4A_NAMES)
    static_names = list(DEFAULT_STEP_4B_STATIC) + ["theta_sat", "water_mask_1km"]

    with (comp / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "n_days": t_len,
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
                "n_days": t_len,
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

    all_30 = list(DEFAULT_STEP_4B_DYN) + lst_names + list(DEFAULT_STEP_4B_STATIC)
    # Give fold_0 and fold_1 distinct scalers so fold-strict selection is verifiable numerically
    scalers = {}
    for k in range(5):
        scalers[f"fold_{k}"] = {ch: {"mean": 0.0, "std": 1.0} for ch in all_30}
    scalers["fold_0"]["prcp"] = {"mean": 0.5, "std": 2.0}
    scalers["fold_1"]["prcp"] = {"mean": 10.0, "std": 5.0}
    scalers["fold_0"]["ksat_0_5"] = {"mean": 0.25, "std": 0.5}
    scalers["fold_0"]["sm_surface"] = {"mean": 0.20, "std": 0.10}
    with (ds_dir / "scalers.json").open("w", encoding="utf-8") as f:
        json.dump(scalers, f)

    valid_mask = np.ones((h, w), dtype=bool)
    valid_mask[0, :2] = False  # Water pixels
    np.save(ds_dir / "valid_land_mask.npy", valid_mask)

    folds = np.zeros((h, w), dtype=np.int8)
    for c in range(w):
        folds[:, c] = c % 5
    folds[~valid_mask] = -1
    np.save(comp / "spatial_folds.npy", folds)

    static_arr = np.full((len(static_names), h, w), 1.0, dtype=np.float32)
    static_arr[static_names.index("ksat_0_5")] = 0.75
    static_arr[static_names.index("theta_sat")] = 0.45
    static_arr[static_names.index("water_mask_1km")] = (~valid_mask).astype(np.float32)
    static_arr[:, ~valid_mask] = np.nan
    np.save(comp / "static_1km.npy", static_arr)

    dyn_mm = np.memmap(comp / "dynamic_base.dat", dtype=np.float32, mode="w+", shape=(t_len, len(dyn_base_names), h, w))
    dyn_mm[:] = 0.25
    dyn_mm[:, dyn_base_names.index("prcp")] = 3.0  # log1p(3.0) = ln(4)
    dyn_mm[0, dyn_base_names.index("dSMAP_1d")] = np.nan  # Day 0 NaN -> 0.0
    dyn_mm[1:, dyn_base_names.index("dSMAP_1d")] = 0.05
    dyn_mm[:, :, ~valid_mask] = np.nan
    dyn_mm.flush()
    del dyn_mm

    lst_mm = np.memmap(comp / "lst_recon_4a.dat", dtype=np.float32, mode="w+", shape=(t_len, len(lst_names), h, w))
    lst_mm[:] = 290.0
    lst_mm[:, lst_names.index("lst_imputed_mask")] = 1.0
    lst_mm[:, :, ~valid_mask] = np.nan
    lst_mm.flush()
    del lst_mm

    return comp, ds_dir


class TestModelingConfigRuntimeAndDataset(unittest.TestCase):
    def test_exp00_yaml_roundtrip_and_config_validation(self) -> None:
        cfg = load_experiment_config(REPO_ROOT / "configs" / "exp00_unet.yaml")
        self.assertIsInstance(cfg, ExperimentConfig)
        self.assertEqual(cfg.model.arch, "exp00_res_attn_unet")
        self.assertEqual(cfg.model.channels, (32, 64, 128, 256))
        self.assertEqual(cfg.model.in_channels, 30)
        self.assertEqual(cfg.runtime.micro_batch_size, 8)
        self.assertEqual(cfg.runtime.grad_accum_steps, 2)
        self.assertEqual(cfg.runtime.effective_batch_size, 16)

        d = cfg.to_dict()
        self.assertEqual(d["data"]["downscale_dir"], "Data/Oklahoma/Compiled/downscale")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "roundtrip.yaml"
            p.write_text(yaml.safe_dump(d), encoding="utf-8")
            reloaded = load_experiment_config(p)
            self.assertEqual(reloaded.to_dict(), d)

            bad_p = Path(tmp) / "bad.yaml"
            bad_p.write_text("- not_a_mapping\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_experiment_config(bad_p)

        # Validation guards across sub-configs
        with self.assertRaises(ValueError):
            DataPathsConfig(n_folds=1)
        with self.assertRaises(ValueError):
            DataPathsConfig(min_valid_frac_9km=1.2)
        with self.assertRaises(ValueError):
            ModelConfig(decoder_dropout=1.0)
        with self.assertRaises(ValueError):
            ModelConfig(pad_multiple=15)
        with self.assertRaises(ValueError):
            Stage1LGBMConfig(proxy_dtype="float64")
        with self.assertRaises(ValueError):
            Stage1UNetConfig(ssim_window_size=4)
        with self.assertRaises(ValueError):
            Stage2UNetConfig(bias_ema_momentum=1.0)
        with self.assertRaises(ValueError):
            RuntimeConfig(micro_batch_size=0)

    def test_runtime_bootstrap_seeding_compile_ema_checkpoints_and_mlflow(self) -> None:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        bootstrap_environment()
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", os.environ)
        self.assertEqual(os.environ.get("KMP_DUPLICATE_LIB_OK"), "TRUE")

        seed_everything(123, deterministic=True)
        r1 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
        seed_everything(123, deterministic=True)
        r2 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
        self.assertEqual(r1, r2)

        dev_cpu = get_device("cpu")
        self.assertEqual(dev_cpu.type, "cpu")
        with amp_autocast(dev_cpu, enabled=True):
            _ = torch.ones(2, 2)

        net = nn.Conv2d(4, 2, 3, padding=1)
        self.assertIs(maybe_compile_model(net, enabled=False), net)
        self.assertIs(maybe_compile_model(net, enabled=True, smoke_test=True), net)
        wrapped = nn.Module()
        wrapped._orig_mod = net
        self.assertIs(unwrap_model(wrapped), net)

        # EMA exact warmup decay, state_dict/load_state_dict, copy_to, and exception-safe restore
        with self.assertRaises(ValueError):
            EMA(net, decay=1.0)

        opt = build_adamw(net.parameters(), lr=1e-3, device=dev_cpu)
        ema = EMA(net, decay=0.99)
        w0 = net.weight.detach().clone()
        with torch.no_grad():
            net.weight.fill_(2.0)
        ema.update(net)
        # num_updates == 1 -> d = min(0.99, 2/11) = 2/11
        d1 = 2.0 / 11.0
        expected_w = d1 * w0 + (1.0 - d1) * 2.0
        self.assertTrue(torch.allclose(ema.shadow["weight"], expected_w, atol=1e-6))

        with self.assertRaises(RuntimeError):
            with ema.average_parameters(net):
                self.assertTrue(torch.allclose(net.weight, expected_w, atol=1e-6))
                raise RuntimeError("boom")
        # Restored even after exception
        self.assertTrue(torch.allclose(net.weight, torch.full_like(net.weight, 2.0)))

        ema_copy = EMA(nn.Conv2d(4, 2, 3, padding=1), decay=0.99)
        ema_copy.load_state_dict(ema.state_dict())
        self.assertEqual(ema_copy.num_updates, 1)
        ema_copy.copy_to(net)
        self.assertTrue(torch.allclose(net.weight, expected_w, atol=1e-6))

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ckpt_path = tdir / "last.pt"
            save_checkpoint_atomic({"epoch": 3, "ema": ema.state_dict(), "opt": opt.state_dict()}, ckpt_path)
            loaded = load_checkpoint(ckpt_path)
            self.assertEqual(loaded["epoch"], 3)

            interrupted = {"saved": False}
            with self.assertRaises(KeyboardInterrupt):
                with save_on_interrupt(lambda: interrupted.__setitem__("saved", True)):
                    raise KeyboardInterrupt()
            self.assertTrue(interrupted["saved"])

            prog_log = tdir / "progress.log"
            with FileProgressLogger("test_job", total=2, log_path=prog_log) as plog:
                plog.step(note="step1")
                plog.step(note="step2")
            txt = prog_log.read_text(encoding="utf-8")
            self.assertIn("[1/2 |  50.0%]", txt)
            self.assertIn("DONE test_job", txt)

            prog_err = tdir / "progress_err.log"
            with self.assertRaises(ValueError):
                with FileProgressLogger("fail_job", total=2, log_path=prog_err):
                    raise ValueError("bad_step")
            self.assertIn("FAILED fail_job: bad_step", prog_err.read_text(encoding="utf-8"))

            db_path = tdir / "mlflow.db"
            ml_log = tdir / "mlflow_progress.log"
            with MLflowRunLogger(
                tracking_db=db_path,
                experiment_name="test_exp",
                run_name="smoke_run",
                progress_log_path=ml_log,
            ) as logger:
                logger.log_params({"model": {"arch": "exp00"}, "lr": 1e-3})
                logger.log_metrics({"loss": 0.123, "bad": float("nan")}, step=1)
                logger.log_progress_line("Ep 01/02 | val=0.12345")
                run_id = logger.run_id
                exp_id = logger.experiment_id
                self.assertIsNotNone(run_id)
                self.assertIsNotNone(exp_id)
                self.assertEqual(
                    logger.run_url(),
                    f"http://127.0.0.1:5000/#/experiments/{exp_id}/runs/{run_id}",
                )
                self.assertIn("mlflow ui --backend-store-uri", logger.ui_command())
            self.assertTrue(db_path.exists())
            ml_txt = ml_log.read_text(encoding="utf-8")
            self.assertIn("mlflow ui --backend-store-uri", ml_txt)
            self.assertIn(f"http://127.0.0.1:5000/#/experiments/{exp_id}/runs/{run_id}", ml_txt)
            self.assertIn("Ep 01/02 | val=0.12345", ml_txt)

            # Resume existing run_id and disabled logger no-op
            with MLflowRunLogger(
                tracking_db=db_path,
                experiment_name="test_exp",
                run_name="smoke_run",
                run_id=run_id,
                progress_log_path=None,
            ) as resumed:
                self.assertEqual(resumed.run_id, run_id)
                resumed.log_metrics({"loss": 0.05}, step=2)

            with MLflowRunLogger(
                tracking_db=tdir / "unused.db",
                experiment_name="noop",
                run_name="noop",
                enabled=False,
                progress_log_path=None,
            ) as disabled:
                disabled.log_params({"a": 1})
                disabled.log_metrics({"b": 2.0})
                self.assertIsNone(disabled.run_id)

    def test_ensure_mlflow_ui_running_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            db_path = tdir / "mlflow.db"
            log_path = tdir / "ui.log"

            # 1) Port already open -> already_running without spawning Popen
            with mock.patch("thesis_sm.modeling.runtime._is_tcp_port_open", return_value=True), mock.patch(
                "thesis_sm.modeling.runtime.subprocess.Popen"
            ) as popen_mock:
                res = ensure_mlflow_ui_running(db_path, port=5055, ui_log_path=log_path)
            self.assertEqual(res["status"], "already_running")
            self.assertEqual(res["url"], "http://127.0.0.1:5055")
            popen_mock.assert_not_called()

            # 2) Port closed -> spawns Popen, waits until port opens -> started
            fake_proc = mock.MagicMock()
            fake_proc.pid = 4242
            fake_proc.poll.return_value = None
            with mock.patch(
                "thesis_sm.modeling.runtime._is_tcp_port_open", side_effect=[False, False, True]
            ), mock.patch("thesis_sm.modeling.runtime.subprocess.Popen", return_value=fake_proc) as popen_mock, mock.patch(
                "thesis_sm.modeling.runtime.time.sleep"
            ):
                res = ensure_mlflow_ui_running(db_path, port=5055, wait_s=2.0, ui_log_path=log_path)
            self.assertEqual(res["status"], "started")
            self.assertEqual(res["pid"], 4242)
            self.assertEqual(res["url"], "http://127.0.0.1:5055")
            popen_mock.assert_called_once()
            self.assertEqual(popen_mock.call_args.args[0][-2:], ["--workers", "1"])

            # 3) Subprocess exits immediately -> failed gracefully without raising
            dead_proc = mock.MagicMock()
            dead_proc.pid = 9999
            dead_proc.poll.return_value = 1
            dead_proc.returncode = 1
            with mock.patch("thesis_sm.modeling.runtime._is_tcp_port_open", return_value=False), mock.patch(
                "thesis_sm.modeling.runtime.subprocess.Popen", return_value=dead_proc
            ):
                res = ensure_mlflow_ui_running(db_path, port=5055, wait_s=1.0, ui_log_path=log_path)
            self.assertEqual(res["status"], "failed")
            self.assertIn("exited with code 1", res["error"])

    def test_downscale_dataset_transforms_stages_smap_dropout_and_batching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = ["2019-05-01", "2019-06-01", "2020-05-01", "2020-06-01", "2021-05-01", "2021-06-01"]
            t_len, h, w = len(dates), 10, 12
            comp, ds_dir = _build_synthetic_downscale_workspace(root, dates, h=h, w=w)

            g_mm = np.memmap(ds_dir / "ground_train.dat", dtype=np.float32, mode="w+", shape=(t_len, h, w))
            g_mm[:] = np.nan
            g_mm[0, 3, 2] = 0.25
            g_mm[2, 3, 2] = 0.28
            g_mm[4, 3, 2] = 0.21
            g_mm[1, 3, 0] = 0.30  # Fold 0 column -> excluded when allowed_folds=(1,2,3,4)
            g_mm.flush()
            del g_mm

            ds2 = DownscaleDataset(comp, ds_dir, val_fold=0, stage="stage2", allowed_folds=(1, 2, 3, 4))
            active = ds2.active_station_days()
            self.assertEqual(active.tolist(), [0, 2, 4])

            s0 = ds2[0]
            self.assertEqual(tuple(s0["x"].shape), (30, h, w))
            self.assertTrue(torch.isfinite(s0["x"]).all())

            # Numerical verification of fold_0 scaler & log1p on prcp, no log on ksat_0_5, dSMAP_1d day0 fill
            prcp_idx = ds2.channel_names.index("prcp")
            expected_prcp = (np.log1p(3.0) - 0.5) / 2.0
            self.assertAlmostEqual(float(s0["x"][prcp_idx, 3, 3].item()), expected_prcp, places=5)

            ksat_idx = ds2.channel_names.index("ksat_0_5")
            expected_ksat = (0.75 - 0.25) / 0.5  # Raw POLARIS value, no log()
            self.assertAlmostEqual(float(s0["x"][ksat_idx, 3, 3].item()), expected_ksat, places=5)

            dsmap_idx = ds2.channel_names.index("dSMAP_1d")
            self.assertAlmostEqual(float(s0["x"][dsmap_idx, 3, 3].item()), 0.0, places=6)
            self.assertAlmostEqual(float(ds2[1]["x"][dsmap_idx, 3, 3].item()), 0.05, places=6)

            imp_idx = ds2.channel_names.index("lst_imputed_mask")
            self.assertEqual(float(s0["x"][imp_idx, 3, 3].item()), 1.0)
            self.assertEqual(float(s0["x"][imp_idx, 0, 0].item()), 0.0)

            # SMAP dropout zeroes normalized sm_surface & dSMAP_1d in x while preserving raw sm_surface
            ds_drop = DownscaleDataset(comp, ds_dir, val_fold=0, stage="inputs", smap_dropout_prob=1.0, seed=7)
            sd = ds_drop[1]
            sm_idx = ds_drop.channel_names.index("sm_surface")
            self.assertEqual(float(sd["x"][sm_idx, 3, 3].item()), 0.0)
            self.assertEqual(float(sd["x"][dsmap_idx, 3, 3].item()), 0.0)
            self.assertAlmostEqual(float(sd["sm_surface"][0, 3, 3].item()), 0.25, places=6)

            # Stage 1 float16 and float32 proxy memmaps
            for pdtype, np_dt in (("float32", np.float32), ("float16", np.float16)):
                p_path = root / f"proxy_{pdtype}.dat"
                pmm = np.memmap(p_path, dtype=np_dt, mode="w+", shape=(t_len, h, w))
                pmm[:] = 0.03
                pmm.flush()
                del pmm
                ds1 = DownscaleDataset(comp, ds_dir, val_fold=0, stage="stage1", proxy_path=p_path, proxy_dtype=pdtype)
                s1 = ds1[0]
                self.assertIn("target_delta", s1)
                self.assertAlmostEqual(float(s1["target_delta"][0, 3, 2].item()), 0.03, places=3)
                self.assertFalse(bool(s1["target_mask"][0, 3, 0].item()))  # val_fold=0 excluded

            # threaded_batches parity vs sequential stacking & drop_last
            seq_x = torch.stack([ds2[int(i)]["x"] for i in active], dim=0)
            batches = list(threaded_batches(ds2, active, batch_size=2, workers=2, prefetch=2, drop_last=False))
            self.assertEqual(len(batches), 2)
            thr_x = torch.cat([b["x"] for b in batches], dim=0)
            self.assertTrue(torch.equal(seq_x, thr_x))

            batches_drop = list(threaded_batches(ds2, active, batch_size=2, workers=2, prefetch=2, drop_last=True))
            self.assertEqual(len(batches_drop), 1)
            self.assertEqual(list(threaded_batches(ds2, [], batch_size=2)), [])

    def test_raw_threaded_batches_and_gpu_preprocessor_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = ["2019-05-01", "2019-06-01", "2020-05-01", "2020-06-01", "2021-05-01", "2021-06-01"]
            t_len, h, w = len(dates), 10, 12
            comp, ds_dir = _build_synthetic_downscale_workspace(root, dates, h=h, w=w)

            p_path = root / "proxy_f32.dat"
            pmm = np.memmap(p_path, dtype=np.float32, mode="w+", shape=(t_len, h, w))
            for t in range(t_len):
                pmm[t] = 0.01 * (t + 1)
            pmm.flush()
            del pmm

            ds1 = DownscaleDataset(comp, ds_dir, val_fold=0, stage="stage1", proxy_path=p_path, proxy_dtype="float32")
            ref_items = [ds1[i] for i in range(t_len)]
            ref_x = torch.stack([it["x"] for it in ref_items], dim=0)
            ref_sm = torch.stack([it["sm_surface"] for it in ref_items], dim=0)
            ref_tgt = torch.stack([it["target_delta"] for it in ref_items], dim=0)
            ref_msk = torch.stack([it["target_mask"] for it in ref_items], dim=0)

            devices = [torch.device("cpu")]
            if torch.cuda.is_available():
                devices.append(torch.device("cuda"))

            for dev in devices:
                preproc = GPUInputPreprocessor(ds1, device=dev)
                got_x, got_sm, got_tgt, got_msk = [], [], [], []
                for b in raw_threaded_batches(
                    ds1,
                    np.arange(t_len),
                    batch_size=4,
                    workers=2,
                    prefetch=2,
                    pin_memory=(dev.type == "cuda"),
                    drop_last=False,
                    pad_to_batch_size=True,
                ):
                    actual_b = int(b["actual_batch_size"])
                    self.assertEqual(tuple(b["dyn_raw"].shape[:2]), (4, len(ds1.dyn_channels)))
                    gb = preproc.transform(b["dyn_raw"], b["lst_raw"], b["target_raw"], use_channels_last=True)
                    self.assertEqual(tuple(gb["x"].shape), (4, 30, h, w))
                    got_x.append(gb["x"][:actual_b].cpu())
                    got_sm.append(gb["sm_surface"][:actual_b].cpu())
                    got_tgt.append(gb["target_delta"][:actual_b].cpu())
                    got_msk.append(gb["target_mask"][:actual_b].cpu())

                self.assertTrue(torch.allclose(torch.cat(got_x, dim=0), ref_x, atol=1e-5))
                self.assertTrue(torch.allclose(torch.cat(got_sm, dim=0), ref_sm, atol=1e-6))
                self.assertTrue(torch.allclose(torch.cat(got_tgt, dim=0), ref_tgt, atol=1e-6))
                self.assertTrue(torch.equal(torch.cat(got_msk, dim=0), ref_msk))

    def test_year_stratified_sampler_imbalanced_years_and_determinism(self) -> None:
        # 2 days in 2015 vs 20 days in 2020 -> balanced per calendar year
        dates = ["2015-04-01", "2015-05-01"] + [f"2020-06-{d:02d}" for d in range(1, 21)]
        eligible = np.arange(len(dates))
        sampler = YearStratifiedDaySampler(dates, eligible, samples_per_epoch=10, seed=42)

        ep0_a = sampler.sample_epoch(0)
        ep0_b = sampler.sample_epoch(0)
        ep1 = sampler.sample_epoch(1)
        self.assertTrue(np.array_equal(ep0_a, ep0_b))
        self.assertFalse(np.array_equal(ep0_a, ep1))

        yrs = [dates[int(i)][:4] for i in ep0_a]
        self.assertEqual(yrs.count("2015"), 5)
        self.assertEqual(yrs.count("2020"), 5)

        empty_sampler = YearStratifiedDaySampler(dates, np.empty(0, dtype=np.int32), seed=42)
        self.assertEqual(empty_sampler.sample_epoch(0).size, 0)

    def test_phase1_cli_parsers_and_unimplemented_training_drivers(self) -> None:
        parser = build_parser()
        a0 = parser.parse_args(["eval-smap-baseline", "--config", "c.yaml", "--overwrite"])
        self.assertEqual((a0.command, a0.overwrite), ("eval-smap-baseline", True))
        a1 = parser.parse_args(["train-stage1-lgbm", "--config", "c.yaml", "--fold", "0", "--smoke-test", "--n-jobs", "2", "--skip-maps"])
        self.assertEqual((a1.command, a1.fold, a1.smoke_test, a1.n_jobs, a1.skip_maps), ("train-stage1-lgbm", 0, True, 2, True))
        a2 = parser.parse_args(
            [
                "train-stage1-unet",
                "--config",
                "c.yaml",
                "--fold",
                "1",
                "--no-compile",
                "--resume",
                "--overwrite",
                "--eval-only",
                "--no-progress",
                "--no-mlflow-ui",
                "--mlflow-port",
                "5055",
            ]
        )
        self.assertEqual(
            (
                a2.command,
                a2.fold,
                a2.no_compile,
                a2.resume,
                a2.overwrite,
                a2.eval_only,
                a2.no_progress,
                a2.no_mlflow_ui,
                a2.mlflow_port,
            ),
            ("train-stage1-unet", 1, True, True, True, True, True, True, 5055),
        )
        a2_all = parser.parse_args(["train-stage1-unet", "--config", "c.yaml"])
        self.assertIsNone(a2_all.fold)
        self.assertFalse(a2_all.no_mlflow_ui)
        self.assertEqual(a2_all.mlflow_port, 5000)
        a3 = parser.parse_args(
            [
                "train-stage2-unet",
                "--config",
                "c.yaml",
                "--fold",
                "0",
                "--mode",
                "inner_sweep",
                "--overwrite",
                "--eval-only",
                "--epochs",
                "12",
                "--lambda-mass",
                "0.5",
                "--lambda-anom",
                "0.25",
                "--no-mlflow-ui",
                "--mlflow-port",
                "5056",
            ]
        )
        self.assertEqual(
            (
                a3.command,
                a3.fold,
                a3.mode,
                a3.overwrite,
                a3.eval_only,
                a3.epochs,
                a3.lambda_mass,
                a3.lambda_anom,
                a3.no_mlflow_ui,
                a3.mlflow_port,
            ),
            ("train-stage2-unet", 0, "inner_sweep", True, True, 12, 0.5, 0.25, True, 5056),
        )
        a3_all = parser.parse_args(["train-stage2-unet", "--config", "c.yaml"])
        self.assertIsNone(a3_all.fold)
        self.assertEqual(a3_all.mode, "refit")
        self.assertFalse(a3_all.no_mlflow_ui)
        self.assertEqual(a3_all.mlflow_port, 5000)

        a4 = parser.parse_args(["eval-4b", "--run-dir", "Outputs/Step4B/exp00", "--config", "configs/exp00_unet.yaml"])
        self.assertEqual(a4.command, "eval-4b")

    def test_scale_eval_batch_size_for_grid(self) -> None:
        from thesis_sm.modeling.train_v2 import scale_eval_batch_size_for_grid

        self.assertEqual(scale_eval_batch_size_for_grid(64, (167, 278)), 64)
        self.assertLessEqual(scale_eval_batch_size_for_grid(64, (606, 833)), 8)
        self.assertGreaterEqual(scale_eval_batch_size_for_grid(64, (606, 833)), 2)
        self.assertLessEqual(scale_eval_batch_size_for_grid(96, (606, 833)), 12)

    def test_mlflow_run_logger_missing_run_id_fallback(self) -> None:
        from thesis_sm.modeling.runtime import MLflowRunLogger

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "mlflow.db"
            # Attempting to resume a non-existent run_id (e.g., checkpoint copied to fresh runtime)
            # must fall back cleanly to starting a new run instead of raising MlflowException.
            with MLflowRunLogger(
                tracking_db=db_path,
                experiment_name="TestFallbackExp",
                run_name="test_fallback_run",
                run_id="00000000000000000000000000000000",
                enabled=True,
            ) as mlog:
                self.assertIsNotNone(mlog.run_id)
                self.assertNotEqual(mlog.run_id, "00000000000000000000000000000000")
                mlog.log_params({"hardware": "L4", "batch_size": 28})
                saved_id = mlog.run_id

            # Resuming an existing run_id with changed hardware params must also not crash.
            with MLflowRunLogger(
                tracking_db=db_path,
                experiment_name="TestFallbackExp",
                run_name="test_fallback_run",
                run_id=saved_id,
                enabled=True,
            ) as mlog2:
                self.assertEqual(mlog2.run_id, saved_id)
                mlog2.log_params({"hardware": "A100", "batch_size": 52, "new_param": 1})


if __name__ == "__main__":
    unittest.main()
