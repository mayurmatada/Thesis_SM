"""Unit tests for Phase 2 & Phase 3: HardwareProfile, ram_resident, MegaSMNet, and EXP-05A."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from thesis_sm.modeling.config import ExtraSidecarConfig, load_experiment_config
from thesis_sm.modeling.dataset import (
    FORCING_CHANNELS,
    PIXEL_Z_CHANNELS,
    PixelZGPUInputPreprocessor,
    PixelZTemporalDataset,
    V2_RAW_FP16_DOY_NAME,
    V2_RAW_FP16_META_NAME,
    V2_RAW_FP16_NAME,
)
from thesis_sm.modeling.exp05a_anomaly_lgbm import run_exp05a_anomaly_hybrid
from thesis_sm.modeling.runtime import detect_hardware_profile, scale_lr_for_batch
from thesis_sm.models import LocalResAttnUNet, MegaSMNet, build_model


def _make_synthetic_dataset(root: Path, n_days: int = 12, h: int = 36, w: int = 36) -> tuple[Path, Path, Path]:
    cdir = root / "Compiled"
    ddir = cdir / "downscale"
    sc_dir = ddir / "extra_features" / "swir_flux"
    cdir.mkdir(parents=True, exist_ok=True)
    ddir.mkdir(parents=True, exist_ok=True)
    sc_dir.mkdir(parents=True, exist_ok=True)

    dates = [f"2020-01-{d + 1:02d}" for d in range(n_days)]
    static_names = ["sand_0_5", "clay_0_5", "bd_0_5", "ksat_0_5", "dem_1km", "slope_1km", "slope_std_1km", "twi_1km", "theta_sat"]
    (cdir / "metadata.json").write_text(
        json.dumps(
            {
                "n_days": n_days,
                "grid_shape": [h, w],
                "dates": dates,
                "dynamic_base_names": list(PIXEL_Z_CHANNELS),
                "lst_recon_4a_names": [],
                "static_names": static_names,
            }
        ),
        encoding="utf-8",
    )
    (ddir / "metadata.json").write_text(
        json.dumps(
            {
                "n_days": n_days,
                "grid_shape": [h, w],
                "static_channels": static_names[:8],
                "log_static_channels": [],
            }
        ),
        encoding="utf-8",
    )
    folds = np.zeros((h, w), dtype=np.int8)
    folds[h // 2 :, :] = 1
    np.save(cdir / "spatial_folds.npy", folds)
    np.save(ddir / "valid_land_mask.npy", np.ones((h, w), dtype=bool))
    static_arr = np.full((len(static_names), h, w), 0.3, dtype=np.float32)
    static_arr[8] = 0.45  # theta_sat
    np.save(cdir / "static_1km.npy", static_arr)

    scalers = {}
    for k in range(2):
        scalers[f"fold_{k}"] = {c: {"mean": 0.0, "std": 1.0} for c in list(FORCING_CHANNELS) + static_names[:8]}
    (ddir / "scalers.json").write_text(json.dumps(scalers), encoding="utf-8")

    np.savez_compressed(
        ddir / "pixel_clim_stats.npz",
        channel_names=np.array(PIXEL_Z_CHANNELS),
        log1p_channels=np.array([]),
        mean=np.zeros((len(PIXEL_Z_CHANNELS), h, w), dtype=np.float32),
        std=np.ones((len(PIXEL_Z_CHANNELS), h, w), dtype=np.float32),
    )

    spatial_ch = list(PIXEL_Z_CHANNELS) + [c for c in FORCING_CHANNELS if c not in ("sin_doy", "cos_doy")]
    spatial_ch = list(dict.fromkeys(spatial_ch))
    rng = np.random.default_rng(1)
    raw = rng.normal(0.2, 0.05, size=(n_days, len(spatial_ch), h, w)).astype(np.float16)
    mm = np.memmap(ddir / V2_RAW_FP16_NAME, dtype=np.float16, mode="w+", shape=raw.shape)
    mm[:] = raw[:]
    mm.flush()
    del mm
    np.save(ddir / V2_RAW_FP16_DOY_NAME, np.zeros((n_days, 2), dtype=np.float32))
    (ddir / V2_RAW_FP16_META_NAME).write_text(
        json.dumps({"spatial_channels": spatial_ch, "offsets": [0.0] * len(spatial_ch)}),
        encoding="utf-8",
    )

    obs_rows = []
    for t in range(n_days):
        d_str = f"2020-01-{t + 1:02d}"
        obs_rows.append({"date": d_str, "time_idx": t, "row": 4, "col": 4, "fold": 0, "network": "Mesonet", "station_id": "M1", "sensor": "HydraProbe", "obs": 0.25})
        obs_rows.append({"date": d_str, "time_idx": t, "row": h - 4, "col": 4, "fold": 1, "network": "ARM", "station_id": "A1", "sensor": "SMP1", "obs": 0.22})
    pd.DataFrame(obs_rows).to_parquet(ddir / "ground_station_obs.parquet", index=False)

    # Extra sidecar
    sc_ch = ["optram_str", "ndmi"]
    sc_raw = rng.normal(0.0, 1.0, size=(n_days, len(sc_ch), h, w)).astype(np.float16)
    sc_mm = np.memmap(sc_dir / "swir_flux.dat", dtype=np.float16, mode="w+", shape=sc_raw.shape)
    sc_mm[:] = sc_raw[:]
    sc_mm.flush()
    del sc_mm
    (sc_dir / "meta.json").write_text(
        json.dumps({"n_days": n_days, "grid_shape": [h, w], "channel_names": sc_ch, "dat_file": "swir_flux.dat"}),
        encoding="utf-8",
    )
    (sc_dir / "scalers.json").write_text(
        json.dumps({f"fold_{k}": {c: {"mean": 0.0, "std": 1.0} for c in sc_ch} for k in range(2)}),
        encoding="utf-8",
    )
    return cdir, ddir, sc_dir


class TestMegaSMNetAndRuntime(unittest.TestCase):
    def test_hardware_profiles_and_lr_scaling(self) -> None:
        gb = 1024 ** 3
        p_cpu = detect_hardware_profile(override="auto", cuda_available=False)
        self.assertEqual(p_cpu.name, "cpu")
        self.assertFalse(p_cpu.use_amp)

        p_4 = detect_hardware_profile(dataset_bytes=12 * gb, override="auto", avail_ram_gb=5.0, cuda_available=True, vram_gb=4.0)
        self.assertEqual(p_4.name, "rtx_4gb")
        self.assertEqual(p_4.amp_dtype, "fp16")
        self.assertTrue(p_4.use_grad_scaler)
        self.assertFalse(p_4.ram_resident)

        p_12 = detect_hardware_profile(dataset_bytes=4 * gb, override="auto", avail_ram_gb=32.0, cuda_available=True, vram_gb=12.0, bf16_supported=True)
        self.assertEqual(p_12.name, "gpu_12gb")
        self.assertEqual(p_12.amp_dtype, "bf16")
        self.assertFalse(p_12.use_grad_scaler)
        self.assertTrue(p_12.ram_resident)

        p_t4 = detect_hardware_profile(dataset_bytes=4 * gb, override="auto", avail_ram_gb=32.0, cuda_available=True, vram_gb=16.0, gpu_name="Tesla T4")
        self.assertEqual(p_t4.name, "colab_t4")
        self.assertEqual(p_t4.amp_dtype, "fp16")
        self.assertTrue(p_t4.use_grad_scaler)

        p_l4 = detect_hardware_profile(dataset_bytes=12 * gb, override="auto", avail_ram_gb=50.0, cuda_available=True, vram_gb=24.0, gpu_name="NVIDIA L4", bf16_supported=True)
        self.assertEqual(p_l4.name, "colab_l4")
        self.assertEqual(p_l4.amp_dtype, "bf16")
        self.assertFalse(p_l4.use_grad_scaler)
        self.assertTrue(p_l4.ram_resident)
        self.assertEqual(p_l4.micro_batch_size, 64)
        self.assertFalse(p_l4.use_compile)
        self.assertEqual(p_l4.save_last_every_epochs, 5)
        self.assertEqual(p_l4.patch_buffer_epochs_ram, 2)

        p_a100 = detect_hardware_profile(dataset_bytes=12 * gb, override="auto", avail_ram_gb=80.0, cuda_available=True, vram_gb=40.0, gpu_name="NVIDIA A100")
        self.assertEqual(p_a100.name, "colab_a100_g4")
        self.assertFalse(p_a100.use_compile)

        from thesis_sm.modeling.runtime import scale_ema_decay_for_batch
        self.assertAlmostEqual(scale_lr_for_batch(1e-3, 64, 16), 2e-3, places=7)
        self.assertAlmostEqual(scale_ema_decay_for_batch(0.995, 16, 16), 0.995, places=7)
        self.assertAlmostEqual(scale_ema_decay_for_batch(0.995, 64, 16), 0.995 ** 4, places=7)

    def test_step0_zero_init_parity_and_modality_dropout(self) -> None:
        torch.manual_seed(0)
        base = LocalResAttnUNet(
            in_channels=25,
            channels=(32, 64),
            use_static_film=True,
            use_spca=True,
            spca_mode="sensor_family",
        ).eval()
        mega = build_model(
            "mega_sm_net",
            in_channels=30,
            base_channels=25,
            channels=(32, 64),
            use_static_film=True,
            use_spca=True,
            spca_mode="sensor_family",
            modality_slices={"base": (0, 25), "s1_sar": (25, 30)},
            modality_channel_names={"s1_sar": ("s1_vv_anom", "s1_vh_anom", "s1_vh_vv_rvi", "s1_days_since", "s1_valid_today")},
            modality_dropout_probs={"s1_sar": 1.0},
        ).eval()

        # Copy shared base weights
        base_sd = base.state_dict()
        mega_sd = mega.state_dict()
        for k, v in base_sd.items():
            if k in mega_sd and mega_sd[k].shape == v.shape:
                mega_sd[k] = v.clone()
        mega.load_state_dict(mega_sd)

        x_full = torch.randn(2, 30, 32, 32)
        x_base = x_full[:, :25]
        theta_sat = torch.full((2, 1, 32, 32), 0.45)
        x_stat = torch.randn(2, 8, 32, 32)

        with torch.no_grad():
            y_base = base(x_base, theta_sat=theta_sat, x_static=x_stat)
            y_mega = mega(x_full, theta_sat=theta_sat, x_static=x_stat)
        torch.testing.assert_close(y_mega, y_base, atol=1e-5, rtol=1e-5)

        # Verify forward + backward in bfloat16 and modality dropout p=1.0
        mega.train()
        with torch.no_grad():
            mega.modality_stems["s1_sar"].gate.fill_(1.0)
        x_full_req = x_full.clone().requires_grad_(True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y_bf16 = mega(x_full_req, theta_sat=theta_sat, x_static=x_stat)
            loss = y_bf16.mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        # Because s1_sar dropout_prob=1.0 in train mode, s1_sar channels should receive zero grad
        self.assertEqual(float(x_full_req.grad[:, 25:].abs().max()), 0.0)

    def test_ram_resident_equivalence_and_multi_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cdir, ddir, sc_dir = _make_synthetic_dataset(Path(tmp))
            sc_cfg = [ExtraSidecarConfig(name="swir", dir=sc_dir, channels=("optram_str", "ndmi"), modality_group="swir_flux")]
            ds_mm = PixelZTemporalDataset(cdir, ddir, val_fold=1, seq_len=1, patch_size=16, extra_sidecars=sc_cfg, ram_resident=False)
            ds_ram = PixelZTemporalDataset(cdir, ddir, val_fold=1, seq_len=1, patch_size=16, extra_sidecars=sc_cfg, ram_resident=True)
            self.assertEqual(ds_ram.n_channels, 27)
            self.assertEqual(ds_ram.modality_slices["swir_flux"], slice(25, 27))
            raw_mm = ds_mm._read_raw_days(0, 4)
            raw_ram = ds_ram._read_raw_days(0, 4)
            np.testing.assert_array_equal(raw_mm, raw_ram)

            pre = PixelZGPUInputPreprocessor(ds_ram, device="cpu")
            out = pre.transform_full_grid_batch(torch.from_numpy(raw_ram[:1, None, 0] if False else raw_ram[:1].reshape(1, 1, -1, 36, 36)))
            self.assertEqual(tuple(out["x_seq"].shape), (1, 27, 1, 36, 36))

    def test_exp05a_anomaly_lgbm_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pdir = tdir / "preds"
            odir = tdir / "out"
            pdir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(5)
            for k in range(5):
                rows = []
                for t in range(15):
                    for s in range(2):
                        obs = 0.25 + 0.04 * np.sin(t / 3.0) + rng.normal(0, 0.01)
                        rows.append(
                            {
                                "time_idx": t,
                                "fold": k,
                                "network": "Mesonet",
                                "station_id": f"S{k}_{s}",
                                "row": k * 2 + s,
                                "col": 3,
                                "obs": float(obs),
                                "pred_cal": float(obs + rng.normal(0, 0.02)),
                                "smap": float(obs + rng.normal(0, 0.03)),
                            }
                        )
                pd.DataFrame(rows).to_parquet(pdir / f"preds_fold_{k}.parquet", index=False)
            rep = run_exp05a_anomaly_hybrid(pdir, out_dir=odir, n_folds=5, n_jobs=1)
            self.assertIn("hybrid_ubrmse", rep)
            self.assertTrue((odir / "exp05a_report.json").exists())

    def test_extra_static_loading_and_shared_ram_source(self) -> None:
        from thesis_sm.models.mega_sm_net import _CDLPhenologyStem

        self.assertEqual(_CDLPhenologyStem(6, 16).phenology_indices, (5, 6, 22, 23))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir, ddir, sc_dir = _make_synthetic_dataset(root, n_days=10, h=36, w=36)
            est_dir = ddir / "extra_features" / "static_hydro_subsurface"
            est_dir.mkdir(parents=True, exist_ok=True)
            est_ch = ["hand_1km", "log_upa_1km"]
            np.save(est_dir / "static_hydro_subsurface.npy", np.ones((2, 36, 36), dtype=np.float32) * 3.0)
            (est_dir / "meta.json").write_text(json.dumps({"channel_names": est_ch}), encoding="utf-8")
            (est_dir / "scalers.json").write_text(
                json.dumps({f"fold_{k}": {c: {"mean": 1.0, "std": 2.0} for c in est_ch} for k in range(2)}),
                encoding="utf-8",
            )

            sc_cfg = ExtraSidecarConfig(name="swir_flux", dir=sc_dir, channels=("optram_str", "ndmi"), modality_group="swir_flux")
            ds_tr = PixelZTemporalDataset(
                compiled_dir=cdir,
                downscale_dir=ddir,
                val_fold=0,
                allowed_folds=(1,),
                seq_len=1,
                patch_size=16,
                extra_sidecars=(sc_cfg,),
                extra_static_path=est_dir / "static_hydro_subsurface.npy",
                extra_static_channels=("hand_1km", "log_upa_1km"),
                ram_resident=True,
            )
            ds_ev = PixelZTemporalDataset(
                compiled_dir=cdir,
                downscale_dir=ddir,
                val_fold=0,
                allowed_folds=(0,),
                seq_len=1,
                patch_size=16,
                extra_sidecars=(sc_cfg,),
                extra_static_path=est_dir / "static_hydro_subsurface.npy",
                extra_static_channels=("hand_1km", "log_upa_1km"),
                ram_resident=True,
                shared_ram_source=ds_tr,
            )
            self.assertEqual(ds_tr.n_static_channels, 10)
            self.assertEqual(ds_tr.static_norm.shape, (10, 36, 36))
            self.assertTrue(np.allclose(ds_tr.static_norm[8:], 1.0))
            self.assertIs(ds_ev.raw_mm, ds_tr.raw_mm)
            self.assertIs(ds_ev.sidecar_entries[0]["mm"], ds_tr.sidecar_entries[0]["mm"])

            # Cross-fold process-level shared RAM cache (no shared_ram_source passed)
            ds_fold1 = PixelZTemporalDataset(
                compiled_dir=cdir,
                downscale_dir=ddir,
                val_fold=1,
                allowed_folds=(0,),
                seq_len=1,
                patch_size=16,
                extra_sidecars=(sc_cfg,),
                ram_resident=True,
            )
            self.assertIs(ds_fold1.raw_mm, ds_tr.raw_mm)
            self.assertIs(ds_fold1.sidecar_entries[0]["mm"], ds_tr.sidecar_entries[0]["mm"])
            self.assertFalse(ds_tr.raw_mm.flags.writeable)

            # Async vs sync buffered patch staging equivalence with max_epochs_per_block=2
            sync_batches = [
                (ep, [b["raw_seq"].clone() for b in it])
                for ep, it in ds_tr.iter_buffered_train_patch_batches(
                    epochs=[0, 1, 2], batch_size=2, drop_last=True, max_epochs_per_block=2, async_batch_prep=False
                )
            ]
            async_batches = [
                (ep, [b["raw_seq"].clone() for b in it])
                for ep, it in ds_tr.iter_buffered_train_patch_batches(
                    epochs=[0, 1, 2], batch_size=2, drop_last=True, max_epochs_per_block=2, async_batch_prep=True
                )
            ]
            self.assertEqual(len(sync_batches), len(async_batches))
            for (ep_s, bs_s), (ep_a, bs_a) in zip(sync_batches, async_batches):
                self.assertEqual(ep_s, ep_a)
                self.assertEqual(len(bs_s), len(bs_a))
                for ts, ta in zip(bs_s, bs_a):
                    torch.testing.assert_close(ts, ta)

            from thesis_sm.modeling.dataset import clear_shared_ram_cache
            clear_shared_ram_cache()

    def test_tensorboard_logger_and_drive_sync(self) -> None:
        from unittest.mock import MagicMock, patch
        from thesis_sm.modeling.runtime import TensorBoardRunLogger, sync_fold_to_drive

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            tb_dir = tdir / "tb" / "M1" / "cv5_fold0"
            fake_writer = MagicMock()

            fake_tb_mod = MagicMock()
            fake_tb_mod.SummaryWriter.return_value = fake_writer
            with patch.dict("sys.modules", {"torch.utils.tensorboard": fake_tb_mod}):
                with TensorBoardRunLogger(tb_dir, enabled=True, flush_secs=5) as tblog:
                    self.assertTrue(tblog.active)
                    tblog.log_metrics({"train/loss": 0.01, "nan_m": float("nan")}, step=1, flush=True)
                    tblog.log_text("run/config", "test", step=0)
                    (tb_dir / "events.out.tfevents.1").write_bytes(b"ev")

            fake_writer.add_scalar.assert_called_once_with("train/loss", 0.01, global_step=1)
            fake_writer.add_text.assert_called_once_with("run/config", "test", global_step=0)
            self.assertGreaterEqual(fake_writer.flush.call_count, 2)
            fake_writer.close.assert_called_once()

            # Sync includes tensorboard dir
            cdir = tdir / "cdir" / "fold_0"
            odir = tdir / "odir" / "cv5"
            cdir.mkdir(parents=True)
            odir.mkdir(parents=True)
            drive_dir = tdir / "drive"
            sync_fold_to_drive("M1", cdir, odir, None, drive_dir, tensorboard_run_dir=tb_dir)
            self.assertTrue((drive_dir / "tensorboard" / "M1" / "cv5_fold0" / "events.out.tfevents.1").exists())

            # Async Drive sync + flush
            from thesis_sm.modeling.runtime import enqueue_fold_drive_sync, flush_drive_sync

            (cdir / "best.pt").write_bytes(b"ckpt")
            enqueue_fold_drive_sync("M1_async", cdir, odir, None, drive_dir, tensorboard_run_dir=tb_dir)
            flush_drive_sync()
            self.assertTrue((drive_dir / "Checkpoints" / "M1_async" / "fold_0" / "best.pt").exists())

    def test_eval_direct_pinned_streaming_and_mid_fold_resume_with_stretched_epochs(self) -> None:
        from unittest.mock import MagicMock, patch
        from thesis_sm.modeling.config import load_experiment_config
        from thesis_sm.modeling.dataset import clear_shared_ram_cache
        from thesis_sm.modeling.runtime import flush_drive_sync
        from thesis_sm.modeling.train_v2 import train_v2_fold

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir, ddir, sc_dir = _make_synthetic_dataset(root, n_days=12, h=36, w=36)
            sc_cfg = ExtraSidecarConfig(name="swir", dir=sc_dir, channels=("optram_str", "ndmi"), modality_group="swir_flux")
            ds = PixelZTemporalDataset(cdir, ddir, val_fold=0, allowed_folds=(1,), seq_len=1, patch_size=16, extra_sidecars=(sc_cfg,), ram_resident=True)

            # Verify direct zero-double-copy full-grid eval matches _read_selected_days (contiguous + gapped)
            for days_test in (np.arange(0, 8, dtype=np.int32), np.array([0, 2, 5, 7, 9], dtype=np.int32)):
                expected = ds._read_selected_days(days_test)
                got_parts = [b["raw_seq"][:, 0].numpy().copy() for b in ds.iter_full_grid_batches(days_test, batch_size=2, pin_memory=False)]
                got = np.concatenate(got_parts, axis=0)
                np.testing.assert_array_equal(got, expected)

            # End-to-end mid-fold resume when epoch budget stretches (e.g. stopped at ep 2 -> resumed to ep 4)
            cfg = load_experiment_config("configs/exp00_v2_local_unet.yaml")
            cfg.name = "resume_test"
            cfg.data.compiled_dir = cdir
            cfg.data.downscale_dir = ddir
            cfg.data.checkpoints_dir = root / "ckpts"
            cfg.data.outputs_dir = root / "outs"
            cfg.data.n_folds = 2
            cfg.v2.arch = "mega_sm_net"
            cfg.v2.unet_channels = (16, 32)
            cfg.v2.patch_size = 16
            cfg.v2.use_static_film = True
            cfg.v2.use_spca = True
            cfg.v2.spca_mode = "sensor_family"
            cfg.v2.extra_sidecars = (sc_cfg,)
            cfg.v2.epochs = 2
            cfg.v2.warmup_epochs = 1
            cfg.v2.eval_batch_size = 4
            cfg.runtime.hardware_profile = "cpu"
            cfg.runtime.micro_batch_size = 2
            cfg.runtime.grad_accum_steps = 1
            cfg.runtime.use_compile = False
            cfg.runtime.drive_sync_dir = root / "drive"
            cfg.runtime.tensorboard_dir = root / "tb"

            s1 = train_v2_fold(cfg, fold=0, mode="cv5", smoke_test=False, resume=False, overwrite=True, enable_mlflow=False, show_progress=False, device="cpu")
            flush_drive_sync()
            self.assertTrue(s1["completed"])
            fold_cdir = cfg.data.checkpoints_dir / "cv5_fold_0"
            self.assertTrue((fold_cdir / "last.pt").exists())

            # Simulate interrupted mid-fold state (only last.pt exists; stretched epochs 2 -> 4)
            (fold_cdir / "best.pt").unlink()
            (fold_cdir / "fold_summary.json").unlink()
            for p_drv in (root / "drive" / "Checkpoints" / "resume_test" / "cv5_fold_0").glob("*"):
                if p_drv.name in ("best.pt", "fold_summary.json"):
                    p_drv.unlink()
            cfg.v2.epochs = 4

            fake_writer = MagicMock()
            fake_tb_mod = MagicMock()
            fake_tb_mod.SummaryWriter.return_value = fake_writer
            with patch.dict("sys.modules", {"torch.utils.tensorboard": fake_tb_mod}):
                s2 = train_v2_fold(cfg, fold=0, mode="cv5", smoke_test=False, resume=True, overwrite=False, enable_mlflow=False, show_progress=False, device="cpu")
            flush_drive_sync()
            self.assertTrue(s2["completed"])
            self.assertEqual(s2["best_epoch"], 3)
            # Replayed epochs 0, 1 + new epochs 2, 3 + final test metrics at step 4
            steps_logged = {call.kwargs.get("global_step") for call in fake_writer.add_scalar.call_args_list}
            self.assertTrue({0, 1, 2, 3, 4}.issubset(steps_logged))
            self.assertTrue((root / "drive" / "Checkpoints" / "resume_test" / "cv5_fold_0" / "fold_summary.json").exists())

            # Subsequent call with resume=True must immediately skip completed fold
            s3 = train_v2_fold(cfg, fold=0, mode="cv5", smoke_test=False, resume=True, overwrite=False, enable_mlflow=False, show_progress=False, device="cpu")
            self.assertEqual(s3["best_epoch"], 3)
            clear_shared_ram_cache()


if __name__ == "__main__":
    unittest.main()
