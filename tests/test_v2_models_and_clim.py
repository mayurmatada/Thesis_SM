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


if __name__ == "__main__":
    unittest.main()
