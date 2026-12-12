"""Targeted unit tests for EXP-04: PostNormDualFiLM, LowRankClimateSoilPrior, porosity head, KGE/tail loss."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from thesis_sm.modeling.config import load_experiment_config
from thesis_sm.modeling.dataset import PixelZGPUInputPreprocessor, PixelZTemporalDataset
from thesis_sm.modeling.losses import EndToEndDownscaleLoss, StationRunningBiasTracker, aggregate_9km_torch
from thesis_sm.modeling.train_v2 import build_v2_param_groups
from thesis_sm.models.local_unet import (
    LocalResAttnUNet,
    LowRankClimateSoilPrior,
    PostNormDualFiLM,
    apply_porosity_head,
)


class TestExp04Components(unittest.TestCase):
    def test_post_norm_dual_film_identity_and_non_neutralization(self) -> None:
        torch.manual_seed(0)
        film = PostNormDualFiLM(static_channels=8, feature_channels=16, noise_std=0.0, dropout=0.0)
        film.eval()
        h = torch.randn(2, 16, 12, 12)
        s = torch.randn(2, 8, 12, 12)

        # Zero-init heads produce exact identity
        h_mod, amp, offset = film(h, s)
        self.assertTrue(torch.allclose(h_mod, h, atol=1e-6))
        self.assertTrue(torch.allclose(amp, torch.ones_like(amp), atol=1e-6))
        self.assertTrue(torch.allclose(offset, torch.zeros_like(offset), atol=1e-6))

        # Non-zero head weights shift/scale output without GroupNorm neutralization
        with torch.no_grad():
            film.amp_scale_head.bias.fill_(0.5)
            film.mean_offset_head.bias.fill_(0.4)
        _, amp2, offset2 = film(h, s)
        self.assertGreater(float(amp2.mean()), 1.10)
        self.assertLessEqual(float(amp2.max()), 1.3001)
        self.assertGreater(float(offset2.mean()), 0.08)
        self.assertLessEqual(float(offset2.max()), 0.2501)

    def test_low_rank_climate_soil_prior_params_and_bounds(self) -> None:
        prior = LowRankClimateSoilPrior(prior_channels=5, noise_std=0.0, max_offset=0.50)
        prior.eval()
        self.assertEqual(sum(p.numel() for p in prior.parameters()), 6)
        x_p = torch.randn(2, 5, 16, 16, requires_grad=True)
        out0 = prior(x_p)
        self.assertTrue(torch.allclose(out0, torch.zeros_like(out0), atol=1e-6))

        with torch.no_grad():
            prior.linear.weight.fill_(2.0)
            prior.linear.bias.fill_(1.0)
        out1 = prior(torch.full((1, 5, 8, 8), 10.0))
        self.assertLessEqual(float(out1.detach().abs().max()), 0.5001)
        out_grad = prior(x_p).sum()
        out_grad.backward()
        self.assertIsNotNone(prior.linear.weight.grad)
        self.assertTrue(torch.isfinite(prior.linear.weight.grad).all())

    def test_porosity_head_modes_bounds_and_tail_gradients(self) -> None:
        theta_sat = torch.full((1, 1, 4, 4), 0.45)
        extreme = torch.tensor([[[[-50.0, -5.0, 5.0, 50.0]] * 4]])
        for mode in ("sigmoid", "temp_sigmoid", "linear_clamped"):
            out = apply_porosity_head(extreme, theta_sat=theta_sat, mode=mode, temperature=1.5)
            if mode == "linear_clamped":
                self.assertTrue(torch.all(out > 0.0), msg=f"{mode} violated > 0")
                self.assertTrue(torch.all(out < theta_sat), msg=f"{mode} violated < theta_sat")
            else:
                self.assertTrue(torch.all(out >= 0.0), msg=f"{mode} violated >= 0")
                self.assertTrue(torch.all(out <= theta_sat), msg=f"{mode} violated <= theta_sat")

        # Verify linear_clamped preserves stronger tail gradients than standard sigmoid at u ~ 0.15 / 0.85
        raw_tail_sig = torch.tensor([-1.8, 1.8], requires_grad=True)
        y_sig = apply_porosity_head(raw_tail_sig, mode="sigmoid")
        y_sig.sum().backward()
        g_sig = raw_tail_sig.grad.abs().mean().item()

        raw_tail_lin = torch.tensor([-0.55, 0.55], requires_grad=True)  # u ~ 0.133, 0.867
        y_lin = apply_porosity_head(raw_tail_lin, mode="linear_clamped", temperature=1.5)
        y_lin.sum().backward()
        g_lin = raw_tail_lin.grad.abs().mean().item()
        self.assertGreater(g_lin, g_sig)

    def test_kge_and_tail_weighted_loss_across_routing_modes(self) -> None:
        torch.manual_seed(7)
        loss_base = EndToEndDownscaleLoss(lambda_anom=0.0, lambda_9km_corr=0.0, lambda_tv=0.0)
        loss_exp04 = EndToEndDownscaleLoss(
            huber_weight=0.25,
            mse_weight=1.0,
            lambda_anom=0.0,
            lambda_kge=0.05,
            tail_weight_alpha=1.5,
            tail_dry_thresh=0.15,
            tail_wet_thresh=0.38,
            lambda_9km_corr=0.0,
            lambda_tv=0.0,
        )

        # Tail errors (y=0.10, err=0.05) should be weighted higher than mid-range errors (y=0.25, err=0.05)
        y_mid = torch.full((1, 1, 16, 16), 0.25)
        y_tail = torch.full((1, 1, 16, 16), 0.10)
        mask = torch.zeros((1, 1, 16, 16), dtype=torch.bool)
        mask[0, 0, :4, :4] = True
        land = torch.ones((1, 1, 16, 16), dtype=torch.bool)
        smap = torch.full((1, 1, 16, 16), 0.22)

        l_mid, _ = loss_exp04(y_mid + 0.05, y_mid + 0.05, y_mid, mask, y_mid, mask, y_mid, mask, smap, smap, land)
        l_tail, _ = loss_exp04(y_tail + 0.05, y_tail + 0.05, y_tail, mask, y_tail, mask, y_tail, mask, smap, smap, land)
        # With uniform y_tail, denominator normalizes uniform weights, so test mixed batch:
        y_mix = torch.cat([y_mid[:, :, :8, :], y_tail[:, :, 8:, :]], dim=2)
        mask_mix = torch.zeros_like(mask)
        mask_mix[0, 0, 0, 0] = True
        mask_mix[0, 0, 8, 0] = True
        p_err_mid = y_mix.clone()
        p_err_mid[0, 0, 0, 0] += 0.08
        p_err_tail = y_mix.clone()
        p_err_tail[0, 0, 8, 0] += 0.08
        lm, _ = loss_exp04(p_err_mid, p_err_mid, y_mix, mask_mix, y_mix, mask_mix, y_mix, mask_mix, smap, smap, land)
        lt, _ = loss_exp04(p_err_tail, p_err_tail, y_mix, mask_mix, y_mix, mask_mix, y_mix, mask_mix, smap, smap, land)
        self.assertGreater(float(lt), float(lm))
        self.assertIsNotNone(l_mid)
        self.assertIsNotNone(l_tail)

        # KGE loss penalizes variance compression and supports standard, binary SPCA, and pred_slots
        y_var = torch.linspace(0.08, 0.42, 16).view(1, 1, 4, 4)
        m_var = torch.ones((1, 1, 4, 4), dtype=torch.bool)
        p_comp = 0.25 + 0.3 * (y_var - 0.25)
        p_good = y_var.clone()
        _, parts_comp = loss_exp04(p_comp, p_comp, y_var, m_var, y_var, m_var, y_var, m_var, smap[:, :, :4, :4], smap[:, :, :4, :4], land[:, :, :4, :4])
        _, parts_good = loss_exp04(p_good, p_good, y_var, m_var, y_var, m_var, y_var, m_var, smap[:, :, :4, :4], smap[:, :, :4, :4], land[:, :, :4, :4])
        self.assertGreater(float(parts_comp["loss_kge"]), float(parts_good["loss_kge"]))

        # Backward compatibility check for default loss
        _, parts_base = loss_base(p_comp, p_comp, y_var, m_var, y_var, m_var, y_var, m_var, smap[:, :, :4, :4], smap[:, :, :4, :4], land[:, :, :4, :4])
        self.assertEqual(float(parts_base["loss_kge"]), 0.0)

        # pred_slots routing
        p_sl = p_comp.expand(-1, 3, -1, -1).clone().requires_grad_(True)
        y_sl = y_var.expand(-1, 3, -1, -1)
        m_sl = m_var.expand(-1, 3, -1, -1)
        tot_sl, parts_sl = loss_exp04(
            p_comp, p_comp, y_var, m_var, y_var, m_var, y_var, m_var,
            smap[:, :, :4, :4], smap[:, :, :4, :4], land[:, :, :4, :4],
            pred_slots=p_sl, y_slots=y_sl, mask_slots=m_sl,
        )
        tot_sl.backward()
        self.assertTrue(torch.isfinite(p_sl.grad).all())
        self.assertGreater(float(parts_sl["loss_kge"]), 0.0)

    def test_exp04_config_param_groups_and_forward_backward(self) -> None:
        cfg_path = Path("configs/exp04_dual_film_kge_prior.yaml")
        cfg = load_experiment_config(cfg_path)
        self.assertEqual(cfg.v2.film_mode, "post_norm_dual")
        self.assertTrue(cfg.v2.use_climate_prior)
        self.assertEqual(cfg.v2.porosity_head_mode, "linear_clamped")
        self.assertAlmostEqual(cfg.v2.lambda_kge, 0.015)
        self.assertAlmostEqual(cfg.v2.tail_weight_alpha, 1.0)

        model = LocalResAttnUNet(
            in_channels=25,
            channels=(32, 64),
            use_static_film=True,
            film_mode=cfg.v2.film_mode,
            use_climate_prior=cfg.v2.use_climate_prior,
            prior_channels=5,
            prior_noise_std=cfg.v2.prior_noise_std,
            porosity_head_mode=cfg.v2.porosity_head_mode,
            head_temperature=cfg.v2.head_temperature,
            use_spca=True,
            spca_mode=cfg.v2.spca_mode,
        )
        groups = build_v2_param_groups(model, cfg)
        wds = {g["weight_decay"] for g in groups}
        self.assertIn(cfg.v2.prior_weight_decay, wds)

        x = torch.randn(2, 25, 32, 32)
        xs = torch.randn(2, 8, 32, 32)
        xp = torch.randn(2, 5, 32, 32)
        sat = torch.full((2, 1, 32, 32), 0.45)
        p_phys, p_mp = model(x, theta_sat=sat, x_static=xs, x_prior=xp, return_phys_and_mp=True)
        self.assertEqual(tuple(p_phys.shape), (2, 1, 32, 32))
        self.assertTrue(torch.all((p_phys > 0.0) & (p_phys < sat)))
        (p_phys.mean() + p_mp.mean()).backward()
        self.assertIsNotNone(model.climate_prior.linear.weight.grad)
        self.assertTrue(torch.isfinite(model.climate_prior.linear.weight.grad).all())

    def test_zero_sync_kge_and_9km_corr_match_boolean_reference(self) -> None:
        torch.manual_seed(11)
        crit = EndToEndDownscaleLoss(
            lambda_station=0.0,
            lambda_anom=0.0,
            lambda_kge=1.0,
            lambda_9km_corr=1.0,
            lambda_tv=0.0,
            block_size=9,
            min_valid_frac_9km=0.5,
        )
        b, h, w = 2, 18, 18
        p_phys = torch.rand((b, 1, h, w)) * 0.35 + 0.05
        p_mp = p_phys * 0.9 + 0.02
        y = torch.rand((b, 1, h, w)) * 0.35 + 0.05
        mask = torch.rand((b, 1, h, w)) > 0.7
        mask_d = torch.rand((b, 1, h, w)) > 0.75
        mask_m = torch.rand((b, 1, h, w)) > 0.75
        smap = torch.rand((b, 1, h, w)) * 0.35 + 0.05
        land = torch.ones((b, 1, h, w), dtype=torch.bool)
        land[:, :, :2, :2] = False

        def _ref_kge(pv: torch.Tensor, yv: torch.Tensor) -> float:
            if pv.numel() < 8:
                return 0.0
            ps = pv.std(unbiased=False)
            ys = yv.std(unbiased=False)
            if float(ys) <= 1e-4 or float(ps) <= 1e-6:
                return 0.0
            pc, yc = pv - pv.mean(), yv - yv.mean()
            r = ((pc * yc).mean() / (ps * ys + 1e-5)).clamp(-1.0, 1.0)
            a = (ps + 1e-5) / (ys + 1e-5)
            bt = (pv.mean() - yv.mean()) / (ys + 1e-5)
            return float(0.5 * (1.0 - r) + 2.0 * (a - 1.0).pow(2) + 0.25 * bt.pow(2))

        p9, blk_v = aggregate_9km_torch(p_phys, land, block_size=9, min_valid_frac=0.5)
        s9, _ = aggregate_9km_torch(smap, land, block_size=9, min_valid_frac=0.5)
        pv9, sv9 = p9[blk_v], s9[blk_v]
        ps9, ss9 = pv9.std(unbiased=False), sv9.std(unbiased=False)
        pz = (pv9 - pv9.mean()) / (ps9 + 1e-5)
        sz = (sv9 - sv9.mean()) / (ss9 + 1e-5)
        ref_9k = float((1.0 - (pz * sz).mean().clamp(-1.0, 1.0)) + 0.25 * torch.nn.functional.huber_loss(pz, sz, reduction="mean", delta=0.5))

        # 1. Non-SPCA (single)
        _, parts_single = crit(p_phys, p_mp, y_all=y, mask_all=mask, sm_surface=smap, sm_surface_z=smap, land_mask=land, use_spca=False)
        self.assertAlmostEqual(float(parts_single["loss_kge"]), _ref_kge(p_phys[mask], y[mask]), places=5)
        self.assertAlmostEqual(float(parts_single["loss_9km_corr"]), ref_9k, places=5)

        # 2. Binary SPCA
        _, parts_bin = crit(
            p_phys, p_mp, y_diel=y, mask_diel=mask_d, y_mat=y, mask_mat=mask_m,
            sm_surface=smap, sm_surface_z=smap, land_mask=land, use_spca=True,
        )
        self.assertAlmostEqual(
            float(parts_bin["loss_kge"]),
            _ref_kge(torch.cat([p_phys[mask_d], p_mp[mask_m]]), torch.cat([y[mask_d], y[mask_m]])),
            places=5,
        )

        # 3. pred_slots
        p_sl = p_phys.expand(-1, 3, -1, -1)
        y_sl = y.expand(-1, 3, -1, -1)
        m_sl = torch.rand_like(p_sl) > 0.8
        _, parts_sl = crit(
            p_phys, p_mp, sm_surface=smap, sm_surface_z=smap, land_mask=land,
            pred_slots=p_sl, y_slots=y_sl, mask_slots=m_sl,
        )
        self.assertAlmostEqual(float(parts_sl["loss_kge"]), _ref_kge(p_sl[m_sl], y_sl[m_sl]), places=5)

        # 4. Edge case: < 8 observations -> 0.0
        m_few = torch.zeros_like(mask)
        m_few[0, 0, 0, :5] = True
        _, parts_few = crit(p_phys, p_mp, y_all=y, mask_all=m_few, sm_surface=smap, sm_surface_z=smap, land_mask=land)
        self.assertEqual(float(parts_few["loss_kge"]), 0.0)

    def test_bias_tracker_update_epoch_biases_preserves_unseen_cells(self) -> None:
        tracker = StationRunningBiasTracker((4, 4), num_profiles=2)
        sum0 = torch.zeros((2, 4, 4))
        cnt0 = torch.zeros((2, 4, 4))
        sum0[0, 1, 1] = 0.4
        cnt0[0, 1, 1] = 2.0  # mean = 0.2
        sum0[1, 2, 2] = -0.3
        cnt0[1, 2, 2] = 3.0  # mean = -0.1
        tracker.set_epoch_biases(sum0, cnt0)

        sum1 = torch.zeros((2, 4, 4))
        cnt1 = torch.zeros((2, 4, 4))
        sum1[0, 1, 1] = 0.9
        cnt1[0, 1, 1] = 3.0  # updated mean = 0.3
        sum1[0, 3, 3] = 0.5
        cnt1[0, 3, 3] = 5.0  # newly observed = 0.1
        tracker.update_epoch_biases(sum1, cnt1)

        bmap = tracker.get_bias_map()
        self.assertAlmostEqual(float(bmap[0, 1, 1]), 0.3, places=5)
        self.assertAlmostEqual(float(bmap[0, 3, 3]), 0.1, places=5)
        self.assertAlmostEqual(float(bmap[1, 2, 2]), -0.1, places=5)  # preserved!
        self.assertTrue(bool(tracker.initialized[1, 2, 2]))
        self.assertTrue(bool(tracker.initialized[0, 3, 3]))

    def test_dataset_target_modes_and_d4_grid_coords(self) -> None:
        from tests.test_exp01_mrms import _build_synthetic_workspace

        with tempfile.TemporaryDirectory() as tmp:
            compiled_dir, downscale_dir, _ = _build_synthetic_workspace(Path(tmp), n_days=8, h=20, w=20)
            ds = PixelZTemporalDataset(
                compiled_dir=compiled_dir,
                downscale_dir=downscale_dir,
                val_fold=0,
                allowed_folds=(1, 2, 3, 4),
                seq_len=1,
                patch_size=16,
                slab_days=4,
                seed=7,
                spca_mode="sensor_family",
            )
            pre = PixelZGPUInputPreprocessor(ds, device=torch.device("cpu"), channels_last=False, use_amp=False)

            expected_keys = {
                "slots": ({"y_slots", "mask_slots", "prof_slots"}, {"y_all", "mask_all", "y_diel", "mask_diel", "y_mat", "mask_mat"}),
                "binary": ({"y_diel", "mask_diel", "y_mat", "mask_mat"}, {"y_all", "mask_all", "y_slots", "mask_slots", "prof_slots"}),
                "single": ({"y_all", "mask_all"}, {"y_diel", "mask_diel", "y_mat", "mask_mat", "y_slots", "mask_slots", "prof_slots"}),
            }
            for mode, (req, forbid) in expected_keys.items():
                _, ep_iter = next(
                    ds.iter_buffered_train_patch_batches([0], batch_size=2, drop_last=False, target_mode=mode)
                )
                raw_b = next(ep_iter)
                self.assertTrue(req.issubset(raw_b.keys()), msg=f"{mode} missing {req - set(raw_b.keys())}")
                self.assertTrue(forbid.isdisjoint(raw_b.keys()), msg=f"{mode} unexpected {forbid & set(raw_b.keys())}")
                gb = pre.transform_train_patch_batch(raw_b, spatial_augment=True, station_dropout_prob=0.2)
                self.assertIn("grid_row", gb)
                self.assertIn("grid_col", gb)
                self.assertEqual(tuple(gb["grid_row"].shape), (len(raw_b["r0"]), 1, 16, 16))
                self.assertTrue(req.issubset(gb.keys()))
                self.assertTrue(forbid.isdisjoint(gb.keys()))
                # Verify D4-augmented grid_row/grid_col match theta_sat at those coordinates
                sat_lookup = pre.theta_sat[0, 0, gb["grid_row"][:, 0], gb["grid_col"][:, 0]]
                self.assertTrue(torch.allclose(sat_lookup, gb["theta_sat"][:, 0], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
