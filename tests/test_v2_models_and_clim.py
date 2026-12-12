"""Unit tests for EXP-00 v2 models (LocalResAttnUNet, HydroSTNet), Pixel-Z climatology, and losses."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from thesis_sm.config import DEFAULT_LST_4A_NAMES, DEFAULT_STEP_4B_STATIC
from thesis_sm.modeling.losses import EndToEndDownscaleLoss
from thesis_sm.modeling.pixel_climatology import (
    PIXEL_Z_CHANNELS,
    build_pixel_climatology,
    load_pixel_climatology,
)
from thesis_sm.models import build_model


class TestV2ModelsClimAndLosses(unittest.TestCase):
    def test_pixel_climatology_build_and_zscore_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir = root / "Compiled"
            ddir = cdir / "downscale"
            cdir.mkdir(parents=True)
            ddir.mkdir(parents=True)

            t_len, h, w = 12, 8, 8
            dyn_names = [
                "sm_surface", "dSMAP_1d", "prcp", "prcp_lag1", "API_7d", "API_14d", "API_30d",
                "days_since_rain", "APEI", "VPD", "VPD_3d_mean", "srad", "tmax", "NDVI_smooth",
                "EVI_smooth", "sin_doy", "cos_doy",
            ]
            lst_names = list(DEFAULT_LST_4A_NAMES)
            with (cdir / "metadata.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "n_days": t_len,
                        "grid_shape": [h, w],
                        "dynamic_base_names": dyn_names,
                        "lst_recon_4a_names": lst_names,
                        "static_names": list(DEFAULT_STEP_4B_STATIC) + ["theta_sat", "water_mask_1km"],
                    },
                    f,
                )

            valid_mask = np.ones((h, w), dtype=bool)
            valid_mask[0, 0] = False
            np.save(ddir / "valid_land_mask.npy", valid_mask)

            rng = np.random.default_rng(7)
            dyn_mm = np.memmap(cdir / "dynamic_base.dat", dtype=np.float32, mode="w+", shape=(t_len, len(dyn_names), h, w))
            dyn_mm[:] = rng.uniform(0.1, 2.0, size=dyn_mm.shape).astype(np.float32)
            dyn_mm[:, :, ~valid_mask] = np.nan
            dyn_mm.flush()
            del dyn_mm

            lst_mm = np.memmap(cdir / "lst_recon_4a.dat", dtype=np.float32, mode="w+", shape=(t_len, len(lst_names), h, w))
            lst_mm[:] = rng.uniform(270.0, 310.0, size=lst_mm.shape).astype(np.float32)
            lst_mm[:, :, ~valid_mask] = np.nan
            lst_mm.flush()
            del lst_mm

            out_npz = build_pixel_climatology(cdir, ddir, chunk_t=4, log_path=root / "prog.log")
            clim = load_pixel_climatology(out_npz)
            self.assertEqual(clim["channel_names"], PIXEL_Z_CHANNELS)
            self.assertEqual(clim["mean"].shape, (len(PIXEL_Z_CHANNELS), h, w))
            self.assertTrue(np.isfinite(clim["mean"][:, valid_mask]).all())
            self.assertTrue(np.all(clim["std"][:, valid_mask] >= 1e-5))

            selected_days = np.asarray([0, 2, 4], dtype=np.int64)
            subset_path = build_pixel_climatology(
                cdir,
                ddir,
                out_path=root / "pixel_clim_train.npz",
                chunk_t=2,
                log_path=root / "prog.log",
                time_indices=selected_days,
            )
            subset = load_pixel_climatology(subset_path)
            dyn_read = np.memmap(
                cdir / "dynamic_base.dat",
                dtype=np.float32,
                mode="r",
                shape=(t_len, len(dyn_names), h, w),
            )
            expected_mean = float(np.mean(dyn_read[selected_days, dyn_names.index("sm_surface"), 1, 1]))
            del dyn_read
            self.assertEqual(subset["n_days"], len(selected_days))
            np.testing.assert_array_equal(subset["time_indices"], selected_days)
            self.assertAlmostEqual(float(subset["mean"][0, 1, 1]), expected_mean, places=6)

    def test_local_unet_shapes_porosity_film_and_spca(self) -> None:
        m = build_model(
            "local_res_attn_unet",
            in_channels=25,
            channels=(32, 64),
            use_static_film=True,
            use_spca=True,
        )
        n_params = m.count_parameters()
        self.assertGreater(n_params, 100_000)
        self.assertLess(n_params, 500_000)

        x = torch.randn(2, 25, 32, 32)
        sat = torch.full((2, 1, 32, 32), 0.42)
        xs = torch.randn(2, 8, 32, 32)
        p_phys, p_mp = m(x, theta_sat=sat, x_static=xs, return_phys_and_mp=True)
        self.assertEqual(tuple(p_phys.shape), (2, 1, 32, 32))
        self.assertEqual(tuple(p_mp.shape), (2, 1, 32, 32))
        self.assertTrue(bool(((p_phys > 0.0) & (p_phys < sat)).all().item()))
        self.assertTrue(bool(((p_mp > 0.0) & (p_mp < sat)).all().item()))

        # Also accepts 5D (B, C, 1, H, W)
        p5 = m(x.unsqueeze(2), theta_sat=sat, x_static=xs)
        self.assertEqual(tuple(p5.shape), (2, 1, 32, 32))

    def test_hydro_st_net_strict_causality_bounded_rf_and_porosity(self) -> None:
        m = build_model(
            "hydro_st_net",
            in_channels=25,
            hidden_channels=64,
            temporal_dilations=(1, 2, 4),
            use_static_film=True,
            use_spca=True,
        )
        m.eval()
        n_params = m.count_parameters()
        self.assertGreater(n_params, 100_000)
        self.assertLess(n_params, 500_000)

        torch.manual_seed(0)
        x_seq = torch.randn(1, 25, 14, 32, 32)
        sat = torch.full((1, 1, 32, 32), 0.45)
        xs = torch.randn(1, 8, 32, 32)
        with torch.no_grad():
            y1 = m(x_seq, theta_sat=sat, x_static=xs)
            self.assertTrue(bool(((y1 > 0.0) & (y1 < sat)).all().item()))

            # 1. Causality check: prefix [:8] must be completely unaffected by frames [8:]
            x_prefix = x_seq[:, :, :8, :, :].clone()
            x_prefix_pert = x_seq[:, :, :8, :, :].clone()
            # Modifying frame 0 DOES affect frame 7, whereas modifying a separate future appended frame cannot affect frame 7
            # Wait: verify by slicing full vs truncated sequence at t=7 -> Wait: attn pool aggregates over L!
            # Check causal TCN blocks directly: output at t=7 of tcn_blocks must be invariant to x[:,:,8:]!
            h_full = m.in_proj(x_seq)
            for blk in m.tcn_blocks:
                h_full = blk(h_full)
            x_fut = x_seq.clone()
            x_fut[:, :, 8:, :, :] += 50.0
            h_fut = m.in_proj(x_fut)
            for blk in m.tcn_blocks:
                h_fut = blk(h_fut)
            diff_causal = (h_full[:, :, :8] - h_fut[:, :, :8]).abs().max().item()
            self.assertAlmostEqual(diff_causal, 0.0, places=6)

            # 2. Bounded spatial RF check: perturb pixel (0, 0) -> pixel (25, 25) must change by exact 0.0
            x_sp = x_seq.clone()
            x_sp[:, :, :, 0, 0] += 100.0
            y_sp = m(x_sp, theta_sat=sat, x_static=xs)
            diff_rf = (y1[:, :, 25, 25] - y_sp[:, :, 25, 25]).abs().max().item()
            self.assertAlmostEqual(diff_rf, 0.0, places=6)

    def test_end_to_end_loss_shift_invariance_and_spca_gradients(self) -> None:
        crit = EndToEndDownscaleLoss(lambda_station=1.0, lambda_anom=1.0, lambda_9km_corr=0.5, lambda_tv=0.01)
        p_phys = torch.full((2, 1, 18, 18), 0.22, requires_grad=True)
        # Add spatially varying pattern so std > 0
        grid = torch.linspace(0.0, 0.1, 18).view(1, 1, 1, 18).expand(2, 1, 18, 18)
        p_var = (p_phys + grid).detach().clone().requires_grad_(True)
        p_mp = (p_var * 1.1 + 0.04)

        y_all = torch.full((2, 1, 18, 18), 0.25)
        m_all = torch.zeros((2, 1, 18, 18), dtype=torch.bool)
        m_all[:, :, 3, 4] = True
        m_diel = m_all.clone()
        m_mat = torch.zeros_like(m_all)
        m_mat[:, :, 12, 12] = True
        y_diel = y_all.clone()
        y_mat = torch.full((2, 1, 18, 18), 0.32)

        sm = 0.15 + (grid ** 2) * 8.0
        sm_z = grid * 10.0 - 0.5
        land = torch.ones((2, 1, 18, 18), dtype=torch.bool)

        loss_a, parts_a = crit(p_var, p_mp, y_all, m_all, y_diel, m_diel, y_mat, m_mat, sm, sm_z, land, use_spca=True)
        loss_a.backward()
        self.assertTrue(torch.isfinite(loss_a))
        self.assertGreater(float(parts_a["loss_9km_corr"].item()), 0.0)
        self.assertIsNotNone(p_var.grad)
        self.assertTrue(torch.isfinite(p_var.grad).all())

        # Verify loss_9km_corr is invariant to adding constant +0.05 or positive affine shift to p_var
        _, parts_shift = crit(p_var.detach() + 0.05, p_mp.detach(), y_all, m_all, y_diel, m_diel, y_mat, m_mat, sm, sm_z, land, use_spca=True)
        self.assertAlmostEqual(
            float(parts_a["loss_9km_corr"].item()),
            float(parts_shift["loss_9km_corr"].item()),
            places=5,
        )
        _, parts_scale = crit(p_var.detach() * 1.3 + 0.05, p_mp.detach(), y_all, m_all, y_diel, m_diel, y_mat, m_mat, sm, sm_z, land, use_spca=True)
        self.assertAlmostEqual(
            float(parts_a["loss_9km_corr"].item()),
            float(parts_scale["loss_9km_corr"].item()),
            places=3,
        )

    def test_static_film_identity_init_outlier_clamping_and_lr_groups(self) -> None:
        from thesis_sm.modeling.config import ExperimentConfig
        from thesis_sm.modeling.train_v2 import build_v2_param_groups
        from thesis_sm.models.local_unet import StaticFiLMModulator

        film = StaticFiLMModulator(static_channels=8, feature_channels=32, hidden_dim=16)
        film.eval()
        h = torch.randn(2, 32, 16, 16)
        xs = torch.randn(2, 8, 16, 16)
        # Exact identity at initialization
        out_init = film(h, xs)
        self.assertAlmostEqual(float((out_init - h).abs().max().item()), 0.0, places=6)

        # Even after non-zero weights and extreme +/-50 sigma outliers, output remains bounded in +-15%
        with torch.no_grad():
            film.net[-1].weight.fill_(0.5)
            film.net[-1].bias.fill_(0.1)
        xs_extreme = xs.clone()
        xs_extreme[:, :, 0, 0] = 50.0
        xs_extreme[:, :, 0, 1] = -50.0
        xs_clamped_ref = xs_extreme.clamp(min=-4.0, max=4.0)
        out_ext = film(h, xs_extreme)
        out_ref = film(h, xs_clamped_ref)
        self.assertTrue(torch.isfinite(out_ext).all())
        self.assertAlmostEqual(float((out_ext - out_ref).abs().max().item()), 0.0, places=6)
        # Boundedness: |out - h| <= 0.15 * |h| + 0.15
        bound = 0.15 * h.abs() + 0.15 + 1e-5
        self.assertTrue(bool(((out_ext - h).abs() <= bound).all().item()))

        # Param groups check
        cfg = ExperimentConfig()
        cfg.v2.arch = "local_res_attn_unet"
        cfg.v2.lr = 1e-3
        cfg.v2.static_lr_scale = 0.5
        cfg.v2.static_weight_decay = 0.10
        cfg.v2.use_static_film = True
        cfg.v2.use_spca = True
        model = build_model(
            "local_res_attn_unet",
            in_channels=25,
            channels=(32, 64),
            use_static_film=True,
            use_spca=True,
        )
        groups = build_v2_param_groups(model, cfg)
        film_groups = [g for g in groups if abs(float(g["lr_scale"]) - 0.5) < 1e-9]
        self.assertEqual(len(film_groups), 2)  # decay_film + no_decay_film
        wds = sorted(float(g["weight_decay"]) for g in film_groups)
        self.assertEqual(wds, [0.0, 0.10])
        for g in film_groups:
            self.assertAlmostEqual(float(g["lr"]), 5e-4, places=8)

    def test_run_eval_4b_dual_phys_and_cal_reports(self) -> None:
        import pandas as pd
        from thesis_sm.eval.diagnostics import run_eval_4b

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "cv5"
            rdir.mkdir(parents=True)
            rng = np.random.default_rng(12)
            rows = []
            for f_id in range(5):
                for t in range(10):
                    obs = 0.22 + 0.05 * np.sin(t)
                    pred_cal_v = obs + float(rng.normal(0.0, 0.01))
                    rows.append(
                        {
                            "time_idx": t,
                            "date": f"2021-06-{t + 1:02d}",
                            "row": 2,
                            "col": f_id,
                            "fold": f_id,
                            "network": "Mesonet" if f_id % 2 == 0 else "ARM",
                            "station_id": f"ST_{f_id}",
                            "obs": obs,
                            "smap": obs + 0.02,
                            "pred_phys": obs + float(rng.normal(0.0, 0.02)),
                            "pred_cal": pred_cal_v,
                            "pred": pred_cal_v,
                        }
                    )
            df = pd.DataFrame(rows)
            for f_id in range(5):
                df[df["fold"] == f_id].to_parquet(rdir / f"preds_fold_{f_id}.parquet", index=False)

            rep = run_eval_4b(rdir)
            self.assertIn("report_phys", rep)
            self.assertIn("report_cal", rep)
            self.assertEqual(rep["report_phys"]["overall"]["n"], 50)
            self.assertEqual(rep["report_cal"]["overall"]["n"], 50)
            saved = json.loads((rdir / "eval_report.json").read_text(encoding="utf-8"))
            self.assertIn("report_phys", saved)
            self.assertIn("report_cal", saved)

    def test_v2_raw_fp16_cache_buffered_patches_and_vectorized_d4(self) -> None:
        import pandas as pd
        from thesis_sm.modeling.dataset import (
            PixelZGPUInputPreprocessor,
            PixelZTemporalDataset,
            build_v2_raw_fp16_cache,
        )
        from thesis_sm.modeling.pixelz_lgbm import FORCING_CHANNELS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir = root / "Compiled"
            ddir = cdir / "downscale"
            cdir.mkdir(parents=True)
            ddir.mkdir(parents=True)

            t_len, h, w = 8, 20, 20
            dyn_names = [
                "sm_surface", "dSMAP_1d", "prcp", "prcp_lag1", "API_7d", "API_14d", "API_30d",
                "days_since_rain", "APEI", "VPD", "VPD_3d_mean", "srad", "tmax", "NDVI_smooth",
                "EVI_smooth", "sin_doy", "cos_doy", "lst_imputed_mask",
            ]
            lst_names = list(DEFAULT_LST_4A_NAMES)
            static_names = list(DEFAULT_STEP_4B_STATIC) + ["theta_sat", "water_mask_1km"]
            with (cdir / "metadata.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "n_days": t_len,
                        "grid_shape": [h, w],
                        "dates": [f"2021-05-{d + 1:02d}" for d in range(t_len)],
                        "dynamic_base_names": dyn_names,
                        "lst_recon_4a_names": lst_names,
                        "static_names": static_names,
                    },
                    f,
                )
            with (ddir / "metadata.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "n_days": t_len,
                        "grid_shape": [h, w],
                        "static_channels": list(DEFAULT_STEP_4B_STATIC),
                        "log_static_channels": [],
                        "dSMAP_1d_day0_fill": 0.0,
                    },
                    f,
                )

            valid_mask = np.ones((h, w), dtype=bool)
            valid_mask[0, 0] = False
            np.save(ddir / "valid_land_mask.npy", valid_mask)
            folds = np.zeros((h, w), dtype=np.int8)
            folds[:, 10:] = 1
            np.save(cdir / "spatial_folds.npy", folds)

            rng = np.random.default_rng(19)
            static_arr = rng.uniform(0.5, 2.0, size=(len(static_names), h, w)).astype(np.float32)
            static_arr[static_names.index("theta_sat")] = 0.45
            static_arr[static_names.index("water_mask_1km")] = (~valid_mask).astype(np.float32)
            np.save(cdir / "static_1km.npy", static_arr)

            scalers = {}
            all_names = list(FORCING_CHANNELS) + list(DEFAULT_STEP_4B_STATIC)
            for f_id in range(5):
                scalers[f"fold_{f_id}"] = {n: {"mean": 0.5, "std": 1.0} for n in all_names}
                scalers[f"fold_{f_id}"]["srad"] = {"mean": 225.0, "std": 100.0}
            with (ddir / "scalers.json").open("w", encoding="utf-8") as f:
                json.dump(scalers, f)

            dyn_mm = np.memmap(cdir / "dynamic_base.dat", dtype=np.float32, mode="w+", shape=(t_len, len(dyn_names), h, w))
            dyn_mm[:] = rng.uniform(0.05, 0.40, size=dyn_mm.shape).astype(np.float32)
            dyn_mm[:, dyn_names.index("srad")] = rng.uniform(100.0, 350.0, size=(t_len, h, w)).astype(np.float32)
            for t in range(t_len):
                dyn_mm[t, dyn_names.index("sin_doy")] = float(np.sin(2.0 * np.pi * (t + 1) / 365.0))
                dyn_mm[t, dyn_names.index("cos_doy")] = float(np.cos(2.0 * np.pi * (t + 1) / 365.0))
            dyn_mm[:, :, ~valid_mask] = np.nan
            dyn_mm.flush()
            del dyn_mm

            lst_mm = np.memmap(cdir / "lst_recon_4a.dat", dtype=np.float32, mode="w+", shape=(t_len, len(lst_names), h, w))
            lst_mm[:] = rng.uniform(275.0, 305.0, size=lst_mm.shape).astype(np.float32)
            lst_mm[:, lst_names.index("DTR")] = rng.uniform(5.0, 15.0, size=(t_len, h, w)).astype(np.float32)
            lst_mm[:, :, ~valid_mask] = np.nan
            lst_mm.flush()
            del lst_mm

            build_pixel_climatology(cdir, ddir, chunk_t=4, log_path=root / "clim.log")

            obs_rows = []
            for t in range(t_len):
                obs_rows.append(
                    {
                        "time_idx": t,
                        "date": f"2021-05-{t + 1:02d}",
                        "row": 8,
                        "col": 5,
                        "fold": 0,
                        "network": "Mesonet",
                        "station_id": "M_TEST",
                        "sensor": "CSI-229L",
                        "soil_moisture": 0.22 + 0.01 * t,
                    }
                )
            pd.DataFrame(obs_rows).to_parquet(ddir / "ground_station_obs.parquet", index=False)

            ds_raw = PixelZTemporalDataset(cdir, ddir, val_fold=1, allowed_folds=(0,), seq_len=1, patch_size=16)
            self.assertFalse(ds_raw.use_fp16_cache)
            pp_raw = PixelZGPUInputPreprocessor(ds_raw, device="cpu")

            build_v2_raw_fp16_cache(cdir, ddir, chunk_t=4, log_path=root / "fp16.log")
            ds_fp16 = PixelZTemporalDataset(cdir, ddir, val_fold=1, allowed_folds=(0,), seq_len=1, patch_size=16)
            self.assertTrue(ds_fp16.use_fp16_cache)
            pp_fp16 = PixelZGPUInputPreprocessor(ds_fp16, device="cpu")

            # Compare full-grid normalized outputs between uncached float32 and cached float16
            b_raw = next(ds_raw.iter_full_grid_batches([0, 3, 7], batch_size=3))
            b_fp = next(ds_fp16.iter_full_grid_batches([0, 3, 7], batch_size=3))
            g_raw = pp_raw.transform_full_grid_batch(b_raw["raw_seq"], day_idx=b_raw["day_idx"])
            g_fp = pp_fp16.transform_full_grid_batch(b_fp["raw_seq"], day_idx=b_fp["day_idx"])
            max_norm_diff = float((g_raw["x_seq"] - g_fp["x_seq"]).abs().max().item())
            self.assertLess(max_norm_diff, 0.05)

            # Verify multi-epoch buffered patch loader + vectorized 3-bit D4 augmentation
            ep_seen = []
            for ep_idx, ep_iter in ds_fp16.iter_buffered_train_patch_batches(
                epochs=[0, 1], batch_size=4, drop_last=True, pin_memory=False
            ):
                ep_seen.append(ep_idx)
                batches = list(ep_iter)
                self.assertGreaterEqual(len(batches), 1)
                gb = pp_fp16.transform_train_patch_batch(
                    batches[0],
                    running_bias=torch.zeros((h, w), dtype=torch.float32),
                    spatial_augment=True,
                    station_dropout_prob=0.2,
                )
                self.assertEqual(tuple(gb["x_seq"].shape), (4, 25, 1, 16, 16))
                self.assertTrue(torch.isfinite(gb["x_seq"]).all())
            self.assertEqual(ep_seen, [0, 1])

    def test_sensor_group_encoding_and_mixed_probe_blending(self) -> None:
        from thesis_sm.modeling.sensor_groups import compute_obs_weight_matrix, encode_obs_profiles

        pairs = [
            ("ARM", "Stevens-Hydraprobe-Digital"),
            ("ARM", "SMP1"),
            ("ARM", "SMP1+Stevens-Hydraprobe-Digital"),
            ("ARM", "Campbell-229"),
            ("ARM", "Campbell-229+SMP1"),
            ("ARM", "Campbell-229+Stevens-Hydraprobe-Digital"),
            ("Mesonet", "CSI-229L"),
            ("USCRN", "Stevens-Hydraprobe-Digital"),
            ("SOILSCAPE", "Meter-EC5"),
            ("UNKNOWN", "MysteryProbe"),
        ]
        nets = [p[0] for p in pairs]
        sens = [p[1] for p in pairs]

        pids_sf, w_sf, grp_sf = encode_obs_profiles(nets, sens, "sensor_family")
        self.assertEqual(grp_sf, ("hydraprobe", "mesonet_csi229l", "arm_smp1", "arm_c229", "soilscape_ec5"))
        w_obs_sf = compute_obs_weight_matrix(nets, sens, "sensor_family")
        np.testing.assert_allclose(w_sf[pids_sf], w_obs_sf, atol=1e-6)
        # Mixed SMP1+Hydraprobe -> [0.5, 0, 0.5, 0, 0]
        np.testing.assert_allclose(w_obs_sf[2], [0.5, 0.0, 0.5, 0.0, 0.0], atol=1e-6)
        # USCRN Hydraprobe -> [1, 0, 0, 0, 0]
        np.testing.assert_allclose(w_obs_sf[7], [1.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6)
        # Unknown fallback -> anchor [1, 0, 0, 0, 0]
        np.testing.assert_allclose(w_obs_sf[9], [1.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6)

        _, _, grp_net = encode_obs_profiles(nets, sens, "network")
        self.assertEqual(grp_net, ("ARM", "Mesonet", "USCRN", "SOILSCAPE"))
        w_obs_net = compute_obs_weight_matrix(nets, sens, "network")
        np.testing.assert_allclose(w_obs_net[6], [0.0, 1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(w_obs_net[9], [1.0, 0.0, 0.0, 0.0], atol=1e-6)

        pids_bin, w_bin, grp_bin = encode_obs_profiles(nets, sens, "binary")
        self.assertEqual(grp_bin, ("dielectric", "matric"))
        self.assertEqual(int(pids_bin[0]), 0)
        self.assertEqual(int(pids_bin[3]), 1)
        self.assertEqual(int(pids_bin[6]), 1)
        self.assertEqual(w_bin.shape, (2, 2))

    def test_multigroup_spca_anchor_unseen_freeze_and_gradients(self) -> None:
        from thesis_sm.modeling.sensor_groups import build_profile_table
        from thesis_sm.models.local_unet import MultiGroupSensorAdapter

        groups = ("hydraprobe", "mesonet_csi229l", "arm_smp1", "arm_c229", "soilscape_ec5")
        adapter = MultiGroupSensorAdapter(groups, anchor_idx=0, spca_mode="sensor_family")
        # Group 4 (soilscape_ec5) unseen in training fold
        adapter.set_active_groups([True, True, True, True, False])
        _, w_np = build_profile_table("sensor_family")
        w_prof = torch.from_numpy(w_np)

        theta_phys = torch.full((2, 1, 4, 4), 0.25, requires_grad=True)
        theta_sat = torch.full((2, 1, 4, 4), 0.40)
        prof_slots = torch.zeros((2, 3, 4, 4), dtype=torch.long)
        prof_slots[:, 0] = 0  # anchor hydraprobe
        prof_slots[:, 1] = 5  # 50/50 arm_smp1 + hydraprobe
        prof_slots[:, 2] = 4  # unseen soilscape_ec5

        opt = torch.optim.AdamW(adapter.parameters(), lr=0.1, weight_decay=0.0)
        out = adapter.apply_profiles(theta_phys, w_prof, prof_slots, theta_sat=theta_sat)
        self.assertTrue(bool(((out >= 1e-4 - 1e-7) & (out <= theta_sat - 1e-4 + 1e-7)).all().item()))

        target = torch.full_like(out, 0.30)
        loss = ((out - target) ** 2).mean()
        loss.backward()

        self.assertEqual(float(adapter.log_scales.grad[0].item()), 0.0)
        self.assertEqual(float(adapter.shifts.grad[0].item()), 0.0)
        self.assertEqual(float(adapter.log_scales.grad[4].item()), 0.0)
        self.assertEqual(float(adapter.shifts.grad[4].item()), 0.0)
        self.assertGreater(abs(float(adapter.log_scales.grad[2].item())), 0.0)
        self.assertGreater(abs(float(adapter.shifts.grad[2].item())), 0.0)
        self.assertTrue(torch.isfinite(theta_phys.grad).all())

        opt.step()
        scales, shifts = adapter.get_group_params()
        self.assertAlmostEqual(float(scales[0].item()), 1.0, places=6)
        self.assertAlmostEqual(float(shifts[0].item()), 0.0, places=6)
        self.assertAlmostEqual(float(scales[4].item()), 1.0, places=6)
        self.assertAlmostEqual(float(shifts[4].item()), 0.0, places=6)

    def test_multigroup_colocated_slots_d4_aug_and_profile_bias(self) -> None:
        import pandas as pd
        from thesis_sm.modeling.dataset import PixelZGPUInputPreprocessor, PixelZTemporalDataset
        from thesis_sm.modeling.losses import StationRunningBiasTracker
        from thesis_sm.modeling.pixel_climatology import build_pixel_climatology
        from thesis_sm.modeling.pixelz_lgbm import FORCING_CHANNELS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir = root / "Compiled"
            ddir = cdir / "downscale"
            cdir.mkdir(parents=True)
            ddir.mkdir(parents=True)

            t_len, h, w = 4, 20, 20
            dyn_names = [
                "sm_surface", "dSMAP_1d", "prcp", "prcp_lag1", "API_7d", "API_14d", "API_30d",
                "days_since_rain", "APEI", "VPD", "VPD_3d_mean", "srad", "tmax", "NDVI_smooth",
                "EVI_smooth", "sin_doy", "cos_doy", "lst_imputed_mask",
            ]
            lst_names = list(DEFAULT_LST_4A_NAMES)
            static_names = list(DEFAULT_STEP_4B_STATIC) + ["theta_sat", "water_mask_1km"]
            (cdir / "metadata.json").write_text(
                json.dumps(
                    {
                        "n_days": t_len,
                        "grid_shape": [h, w],
                        "dates": [f"2021-05-{d + 1:02d}" for d in range(t_len)],
                        "dynamic_base_names": dyn_names,
                        "lst_recon_4a_names": lst_names,
                        "static_names": static_names,
                    }
                ),
                encoding="utf-8",
            )
            (ddir / "metadata.json").write_text(
                json.dumps(
                    {
                        "n_days": t_len,
                        "grid_shape": [h, w],
                        "static_channels": list(DEFAULT_STEP_4B_STATIC),
                        "log_static_channels": [],
                        "dSMAP_1d_day0_fill": 0.0,
                    }
                ),
                encoding="utf-8",
            )

            valid_mask = np.ones((h, w), dtype=bool)
            np.save(ddir / "valid_land_mask.npy", valid_mask)
            folds = np.zeros((h, w), dtype=np.int8)
            folds[:, 10:] = 1
            np.save(cdir / "spatial_folds.npy", folds)
            static_arr = np.ones((len(static_names), h, w), dtype=np.float32)
            static_arr[static_names.index("theta_sat")] = 0.45
            static_arr[static_names.index("water_mask_1km")] = 0.0
            np.save(cdir / "static_1km.npy", static_arr)

            scalers = {
                f"fold_{f_id}": {n: {"mean": 0.5, "std": 1.0} for n in list(FORCING_CHANNELS) + list(DEFAULT_STEP_4B_STATIC)}
                for f_id in range(5)
            }
            (ddir / "scalers.json").write_text(json.dumps(scalers), encoding="utf-8")

            rng = np.random.default_rng(5)
            dyn_mm = np.memmap(cdir / "dynamic_base.dat", dtype=np.float32, mode="w+", shape=(t_len, len(dyn_names), h, w))
            dyn_mm[:] = rng.uniform(0.1, 0.3, size=dyn_mm.shape).astype(np.float32)
            dyn_mm.flush()
            del dyn_mm
            lst_mm = np.memmap(cdir / "lst_recon_4a.dat", dtype=np.float32, mode="w+", shape=(t_len, len(lst_names), h, w))
            lst_mm[:] = rng.uniform(280.0, 300.0, size=lst_mm.shape).astype(np.float32)
            lst_mm.flush()
            del lst_mm
            build_pixel_climatology(cdir, ddir, chunk_t=2, log_path=root / "clim.log")

            # Co-located ARM + Mesonet at exact same (t, row=8, col=5)
            obs_rows = []
            for t in range(t_len):
                obs_rows.append(
                    {
                        "time_idx": t, "date": f"2021-05-{t + 1:02d}", "row": 8, "col": 5,
                        "fold": 0, "network": "ARM", "station_id": "A1",
                        "sensor": "Stevens-Hydraprobe-Digital", "soil_moisture": 0.20,
                    }
                )
                obs_rows.append(
                    {
                        "time_idx": t, "date": f"2021-05-{t + 1:02d}", "row": 8, "col": 5,
                        "fold": 0, "network": "Mesonet", "station_id": "M1",
                        "sensor": "CSI-229L", "soil_moisture": 0.28,
                    }
                )
            pd.DataFrame(obs_rows).to_parquet(ddir / "ground_station_obs.parquet", index=False)

            ds = PixelZTemporalDataset(cdir, ddir, val_fold=1, allowed_folds=(0,), seq_len=1, patch_size=16, spca_mode="sensor_family")
            pp = PixelZGPUInputPreprocessor(ds, device="cpu")
            tracker = StationRunningBiasTracker(ds.grid_shape, momentum=0.95, num_profiles=ds.num_profiles)

            sum_e = torch.zeros((ds.num_profiles, h, w), dtype=torch.float32)
            cnt_e = torch.zeros((ds.num_profiles, h, w), dtype=torch.float32)
            sum_e[0, 8, 5] = 0.03
            sum_e[1, 8, 5] = -0.05
            cnt_e[0, 8, 5] = 1.0
            cnt_e[1, 8, 5] = 1.0
            tracker.set_epoch_biases(sum_e, cnt_e)

            batch = next(ds.iter_train_patch_batches(epoch=0, batch_size=2, drop_last=True))
            gb = pp.transform_train_patch_batch(
                batch, running_bias=tracker.get_bias_map(), spatial_augment=True, station_dropout_prob=0.0
            )
            ms = gb["mask_slots"]
            # Both slots must be active at the exact same transformed pixel
            coloc_count = int((ms[:, 0] & ms[:, 1]).sum().item())
            self.assertEqual(coloc_count, 2)
            self.assertEqual(int(gb["prof_slots"][0, 0][ms[0, 0]].item()), 0)
            self.assertEqual(int(gb["prof_slots"][0, 1][ms[0, 1]].item()), 1)
            self.assertAlmostEqual(float(gb["running_bias"][0, 0][ms[0, 0]].item()), 0.03, places=5)
            self.assertAlmostEqual(float(gb["running_bias"][0, 1][ms[0, 1]].item()), -0.05, places=5)

            # Verify loss_anom is invariant to adding independent constant offsets per profile
            crit = EndToEndDownscaleLoss(lambda_station=1.0, lambda_anom=1.0, lambda_9km_corr=0.0, lambda_tv=0.0)
            p_phys = torch.full((2, 1, 16, 16), 0.22)
            p_slots = torch.zeros_like(gb["y_slots"])
            p_slots[:, 0] = 0.23
            p_slots[:, 1] = 0.23
            _, parts_a = crit(
                p_phys, p_phys, gb["y_all"], gb["mask_all"], gb["y_diel"], gb["mask_diel"],
                gb["y_mat"], gb["mask_mat"], gb["sm_surface"], gb["sm_surface_z"], gb["land_mask"],
                running_bias=gb["running_bias"], pred_slots=p_slots, y_slots=gb["y_slots"], mask_slots=ms,
            )
            p_slots_shift = p_slots.clone()
            p_slots_shift[:, 0] += 0.04
            p_slots_shift[:, 1] -= 0.06
            rb_shift = gb["running_bias"].clone()
            rb_shift[:, 0] += 0.04
            rb_shift[:, 1] -= 0.06
            _, parts_b = crit(
                p_phys, p_phys, gb["y_all"], gb["mask_all"], gb["y_diel"], gb["mask_diel"],
                gb["y_mat"], gb["mask_mat"], gb["sm_surface"], gb["sm_surface_z"], gb["land_mask"],
                running_bias=rb_shift, pred_slots=p_slots_shift, y_slots=gb["y_slots"], mask_slots=ms,
            )
            self.assertAlmostEqual(float(parts_a["loss_anom"].item()), float(parts_b["loss_anom"].item()), places=5)

    def test_binary_spca_backward_compatibility(self) -> None:
        from thesis_sm.models.local_unet import SensorPhysicsAdapter

        for arch, kwargs in (
            ("local_res_attn_unet", {"channels": (32, 64)}),
            ("hydro_st_net", {"hidden_channels": 32, "temporal_dilations": (1, 2)}),
        ):
            m_def = build_model(arch, in_channels=25, use_spca=True, **kwargs)
            m_bin = build_model(arch, in_channels=25, use_spca=True, spca_mode="binary", **kwargs)
            self.assertIsInstance(m_def.spca, SensorPhysicsAdapter)
            self.assertIsInstance(m_bin.spca, SensorPhysicsAdapter)
            self.assertEqual(set(m_def.state_dict().keys()), set(m_bin.state_dict().keys()))
            self.assertIn("spca.log_scale_mp", m_bin.state_dict())
            self.assertIn("spca.shift_mp", m_bin.state_dict())
            m_bin.load_state_dict(m_def.state_dict(), strict=True)
            m_def.eval()
            m_bin.eval()
            x = torch.randn(1, 25, 16, 16)
            sat = torch.full((1, 1, 16, 16), 0.42)
            with torch.no_grad():
                p1, mp1 = m_def(x, theta_sat=sat, return_phys_and_mp=True)
                p2, mp2 = m_bin(x, theta_sat=sat, return_phys_and_mp=True)
            self.assertAlmostEqual(float((p1 - p2).abs().max().item()), 0.0, places=6)
            self.assertAlmostEqual(float((mp1 - mp2).abs().max().item()), 0.0, places=6)

    def test_pixel_day_average_loss_cancels_opposing_profile_errors(self) -> None:
        p_phys = torch.full((1, 1, 4, 4), 0.25)
        p_slots = torch.tensor([0.30, 0.20]).view(1, 2, 1, 1).expand(-1, -1, 4, 4).clone()
        y_slots = torch.tensor([0.20, 0.30]).view(1, 2, 1, 1).expand(-1, -1, 4, 4)
        mask_slots = torch.zeros_like(y_slots, dtype=torch.bool)
        mask_slots[:, :, 1, 1] = True
        smap = torch.full((1, 1, 4, 4), 0.25)
        land = torch.ones((1, 1, 4, 4), dtype=torch.bool)

        per_profile = EndToEndDownscaleLoss(
            lambda_anom=0.0, lambda_9km_corr=0.0, lambda_tv=0.0, pixel_day_average_slots=False
        )
        pixel_day = EndToEndDownscaleLoss(
            lambda_anom=0.0, lambda_9km_corr=0.0, lambda_tv=0.0, pixel_day_average_slots=True
        )
        _, profile_parts = per_profile(
            p_phys, p_phys, sm_surface=smap, sm_surface_z=smap, land_mask=land,
            pred_slots=p_slots, y_slots=y_slots, mask_slots=mask_slots,
        )
        pixel_loss, pixel_parts = pixel_day(
            p_phys, p_phys, sm_surface=smap, sm_surface_z=smap, land_mask=land,
            pred_slots=p_slots, y_slots=y_slots, mask_slots=mask_slots,
        )

        self.assertGreater(float(profile_parts["loss_station"]), 0.0)
        self.assertAlmostEqual(float(pixel_parts["loss_station"]), 0.0, places=7)
        self.assertAlmostEqual(float(pixel_loss), 0.0, places=7)


if __name__ == "__main__":
    unittest.main()
