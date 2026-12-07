"""Unit tests for Stage 1 Huber+SSIM and Stage 2 4-component composite losses."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from thesis_sm.modeling.losses import (
    Stage1HuberSSIMLoss,
    Stage2CompositeLoss,
    StationRunningBiasTracker,
    masked_ssim_loss,
)


class TestStep4BLosses(unittest.TestCase):
    def test_stage1_huber_ssim_bit_identical_under_water_nans_and_extremes(self) -> None:
        torch.manual_seed(0)
        criterion = Stage1HuberSSIMLoss(huber_delta=0.02, w_ssim=0.15, ssim_window_size=5, ssim_data_range=0.5)
        mask = torch.zeros((2, 1, 18, 18), dtype=torch.bool)
        mask[:, :, 2:16, 2:16] = True

        target_clean = torch.rand((2, 1, 18, 18)) * 0.2
        target_clean[~mask] = 0.0

        target_garbage = target_clean.clone()
        target_garbage[:, :, :2, :] = float("nan")
        target_garbage[:, :, -2:, :] = 1e5

        # Exact match inside mask -> 0 loss even with NaN/1e5 outside mask
        pred_exact = target_clean.clone().requires_grad_(True)
        loss_exact, comps_exact = criterion(pred_exact, target_garbage, mask)
        self.assertAlmostEqual(float(loss_exact.item()), 0.0, places=6)
        self.assertAlmostEqual(float(comps_exact["loss_ssim"].item()), 0.0, places=6)

        # Compare loss and gradients with clean vs NaN/1e5 masked-out target pixels
        pred_base = (torch.rand((2, 1, 18, 18)) * 0.2).requires_grad_(True)
        loss_a, _ = criterion(pred_base, target_clean, mask)
        loss_a.backward()
        grad_a = pred_base.grad.detach().clone()

        pred_b = pred_base.detach().clone().requires_grad_(True)
        loss_b, _ = criterion(pred_b, target_garbage, mask)
        loss_b.backward()
        grad_b = pred_b.grad.detach().clone()

        self.assertTrue(torch.equal(loss_a.detach(), loss_b.detach()))
        self.assertTrue(torch.equal(grad_a, grad_b))
        self.assertTrue((grad_b[~mask] == 0.0).all())
        self.assertGreater(float(grad_b[mask].abs().sum().item()), 0.0)

        self.assertAlmostEqual(
            float(masked_ssim_loss(target_garbage, target_clean, mask, window_size=5).item()),
            0.0,
            places=6,
        )
        # Empty mask returns 0
        self.assertEqual(float(masked_ssim_loss(target_clean, target_clean, torch.zeros_like(mask)).item()), 0.0)

    def test_stage2_hand_computed_station_mass_bounds_and_empty_station_mask(self) -> None:
        criterion = Stage2CompositeLoss(
            huber_delta=0.02,
            lambda_mass=0.5,
            lambda_anom=0.5,
            lambda_bnd=1.0,
            block_size=9,
            min_valid_frac_9km=0.5,
        )
        land_mask = torch.ones((1, 1, 18, 18), dtype=torch.bool)
        land_mask[:, :, :2, :2] = False
        station_mask = torch.zeros((1, 1, 18, 18), dtype=torch.bool)
        station_mask[0, 0, 5, 5] = True
        station_mask[0, 0, 12, 12] = True

        theta_sat = torch.full((1, 1, 18, 18), 0.45)
        sm_surface = torch.full((1, 1, 18, 18), 0.25)
        y_ground = torch.full((1, 1, 18, 18), float("nan"))
        y_ground[0, 0, 5, 5] = 0.26
        y_ground[0, 0, 12, 12] = 0.24

        # Inside [0, theta_sat] and uniform 0.25 -> exact hand-computed station Huber (err=+-0.01 < delta=0.02 -> 0.5*err^2)
        theta_ok = torch.full((1, 1, 18, 18), 0.25, requires_grad=True)
        loss_ok, comps_ok = criterion(theta_ok, y_ground, station_mask, sm_surface, theta_sat, land_mask)
        expected_huber = float(F.huber_loss(torch.tensor([0.25, 0.25]), torch.tensor([0.26, 0.24]), delta=0.02))
        self.assertAlmostEqual(float(comps_ok["loss_station"].item()), expected_huber, places=6)
        self.assertAlmostEqual(float(comps_ok["loss_mass"].item()), 0.0, places=6)
        self.assertAlmostEqual(float(comps_ok["loss_bnd"].item()), 0.0, places=7)
        loss_ok.backward()
        self.assertTrue(torch.isfinite(theta_ok.grad).all())

        # Zero-mean 1 km texture inside each 9x9 block -> loss_mass == 0
        # Use a full-land 9x18 grid with alternating +0.04/-0.04 pairs + one zero column -> exact 0 block mean!
        land_full = torch.ones((1, 1, 9, 18), dtype=torch.bool)
        st_empty = torch.zeros((1, 1, 9, 18), dtype=torch.bool)
        smap_9 = torch.full((1, 1, 9, 18), 0.25)
        sat_9 = torch.full((1, 1, 9, 18), 0.45)
        y_9 = torch.zeros((1, 1, 9, 18))
        pattern = torch.tensor([0.04, -0.04] * 4 + [0.0], dtype=torch.float32).view(1, 1, 1, 9).repeat(1, 1, 9, 2)
        pred_conserving = (smap_9 + pattern).requires_grad_(True)
        loss_cons, comps_cons = criterion(pred_conserving, y_9, st_empty, smap_9, sat_9, land_full)
        self.assertTrue(torch.isfinite(loss_cons))
        self.assertAlmostEqual(float(comps_cons["loss_mass"].item()), 0.0, places=6)
        loss_cons.backward()
        self.assertTrue(torch.isfinite(pred_conserving.grad).all())

        # Shifted block mean -> loss_mass > 0
        pred_shifted_mass = (smap_9 + 0.05).requires_grad_(True)
        _, comps_mass_bad = criterion(pred_shifted_mass, y_9, st_empty, smap_9, sat_9, land_full)
        self.assertGreater(float(comps_mass_bad["loss_mass"].item()), 0.0)

        # Porosity violations (< 0 and > theta_sat) -> strictly positive boundary penalty
        theta_bad = torch.full((1, 1, 18, 18), 0.25)
        theta_bad[0, 0, 4, 4] = -0.10
        theta_bad[0, 0, 6, 6] = 0.60
        theta_bad.requires_grad_(True)
        loss_bad, comps_bad = criterion(theta_bad, y_ground, station_mask, sm_surface, theta_sat, land_mask)
        self.assertGreater(float(comps_bad["loss_bnd"].item()), 0.0)
        loss_bad.backward()
        self.assertTrue(torch.isfinite(theta_bad.grad).all())

    def test_running_bias_tracker_ema_math_reset_and_ubrmse_offset_invariance(self) -> None:
        with self.assertRaises(ValueError):
            StationRunningBiasTracker((9, 9), momentum=1.0)

        tracker = StationRunningBiasTracker((4, 4), momentum=0.95)
        st = torch.zeros((2, 1, 4, 4), dtype=torch.bool)
        st[:, 0, 1, 1] = True  # Both batch samples observe (1, 1)
        y1 = torch.zeros((2, 1, 4, 4))
        p1 = torch.zeros((2, 1, 4, 4))
        p1[0, 0, 1, 1] = 0.02
        p1[1, 0, 1, 1] = 0.06  # Batch mean error = 0.04

        tracker.update_batch(p1, y1, st)
        self.assertTrue(bool(tracker.initialized[1, 1]))
        self.assertFalse(bool(tracker.initialized[0, 0]))
        self.assertAlmostEqual(float(tracker.get_bias_map()[1, 1].item()), 0.04, places=6)

        p2 = torch.zeros((2, 1, 4, 4))
        p2[:, 0, 1, 1] = 0.14  # Batch mean error = 0.14
        tracker.update_batch(p2, y1, st)
        expected_ema = 0.95 * 0.04 + 0.05 * 0.14
        self.assertAlmostEqual(float(tracker.get_bias_map()[1, 1].item()), expected_ema, places=6)
        self.assertEqual(float(tracker.get_bias_map()[0, 0].item()), 0.0)

        tracker.reset()
        self.assertFalse(bool(tracker.initialized.any()))
        self.assertEqual(float(tracker.get_bias_map().abs().sum().item()), 0.0)

        # Adding a constant per-station offset c_i to predictions (when tracked by e_bar_i)
        # must leave the anomaly loss term invariant.
        criterion = Stage2CompositeLoss(lambda_mass=0.0, lambda_anom=1.0, lambda_bnd=0.0)
        land_mask = torch.ones((4, 1, 9, 9), dtype=torch.bool)
        station_mask = torch.zeros((4, 1, 9, 9), dtype=torch.bool)
        station_mask[:, 0, 2, 2] = True
        station_mask[:, 0, 6, 6] = True

        sm_surface = torch.full((4, 1, 9, 9), 0.22)
        theta_sat = torch.full((4, 1, 9, 9), 0.45)
        y_ground = torch.zeros((4, 1, 9, 9))
        y_ground[:, 0, 2, 2] = torch.tensor([0.18, 0.21, 0.24, 0.20])
        y_ground[:, 0, 6, 6] = torch.tensor([0.30, 0.28, 0.26, 0.29])

        pred_base = y_ground.clone()
        pred_base[:, 0, 2, 2] += torch.tensor([0.01, -0.02, 0.03, -0.02])
        pred_base[:, 0, 6, 6] += torch.tensor([-0.03, 0.02, 0.01, 0.00])

        offset = torch.zeros((1, 1, 9, 9))
        offset[0, 0, 2, 2] = 0.08
        offset[0, 0, 6, 6] = -0.05
        pred_shifted = pred_base + offset

        tracker_base = StationRunningBiasTracker((9, 9), momentum=0.95)
        tracker_shift = StationRunningBiasTracker((9, 9), momentum=0.95)
        err_base = (pred_base - y_ground).squeeze(1)
        err_shift = (pred_shifted - y_ground).squeeze(1)
        cnt = station_mask.squeeze(1).float().sum(dim=0)
        tracker_base.set_epoch_biases((err_base * station_mask.squeeze(1)).sum(dim=0), cnt)
        tracker_shift.set_epoch_biases((err_shift * station_mask.squeeze(1)).sum(dim=0), cnt)

        eb_shift = tracker_shift.get_bias_map()
        self.assertFalse(eb_shift.requires_grad)

        _, comps_base = criterion(
            pred_base, y_ground, station_mask, sm_surface, theta_sat, land_mask, running_bias=tracker_base.get_bias_map()
        )
        _, comps_shift = criterion(
            pred_shifted, y_ground, station_mask, sm_surface, theta_sat, land_mask, running_bias=eb_shift
        )
        self.assertAlmostEqual(float(comps_base["loss_anom"].item()), float(comps_shift["loss_anom"].item()), places=6)

    def test_stage2_station_weight_tv_smoothness_and_delta_l2(self) -> None:
        crit = Stage2CompositeLoss(
            lambda_station=0.1,
            lambda_mass=0.0,
            lambda_anom=0.0,
            lambda_bnd=0.0,
            lambda_tv=0.5,
            lambda_delta=0.2,
        )
        land = torch.ones((1, 1, 9, 9), dtype=torch.bool)
        land[0, 0, 0, 0] = False  # water pixel
        st = torch.zeros((1, 1, 9, 9), dtype=torch.bool)
        st[0, 0, 4, 4] = True
        smap = torch.full((1, 1, 9, 9), 0.25)
        sat = torch.full((1, 1, 9, 9), 0.45)
        y = torch.full((1, 1, 9, 9), 0.30)

        # Spatially constant delta=0 -> tv=0, delta=0
        pred_zero = smap.clone()
        loss_0, comps_0 = crit(pred_zero, y, st, smap, sat, land)
        self.assertAlmostEqual(float(comps_0["loss_tv"].item()), 0.0, places=7)
        self.assertAlmostEqual(float(comps_0["loss_delta"].item()), 0.0, places=7)
        self.assertAlmostEqual(float(loss_0.item()), 0.1 * float(comps_0["loss_station"].item()), places=7)

        # 1-pixel spike at (4,4) -> strictly positive loss_tv and loss_delta
        pred_spike = smap.clone()
        pred_spike[0, 0, 4, 4] += 0.10
        pred_spike[0, 0, 0, 0] = float("nan")  # water NaN ignored
        pred_spike.requires_grad_(True)
        loss_s, comps_s = crit(pred_spike, y, st, smap, sat, land)
        self.assertGreater(float(comps_s["loss_tv"].item()), 0.0)
        self.assertGreater(float(comps_s["loss_delta"].item()), 0.0)
        loss_s.backward()
        self.assertTrue(torch.isfinite(pred_spike.grad[land]).all())


if __name__ == "__main__":
    unittest.main()
