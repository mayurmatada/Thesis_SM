"""Unit tests for MegaSMNet Captum, ablation, receptive-field, and internals."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from thesis_sm.eval.interpret_mega import (
    MegaCenterPixelWrapper,
    _ablate_group_predictions,
    _radial_ring_masks,
    _run_gradshap_chunked,
    extract_mega_internals,
)
from thesis_sm.models.mega_sm_net import MegaSMNet


class _DummyBundle:
    def __init__(self, fold: int, model: MegaSMNet) -> None:
        self.fold = fold
        self.model = model


class TestInterpretMega(unittest.TestCase):
    def _make_model(self) -> MegaSMNet:
        m = MegaSMNet(
            in_channels=10,
            base_channels=6,
            channels=(8, 16),
            norm_groups=4,
            static_channels=4,
            use_static_film=True,
            use_spca=True,
            spca_mode="sensor_family_v2",
            modality_slices={"base": (0, 6), "mrms_precip": (6, 8), "s1_sar": (8, 10)},
            modality_channel_names={"s1_sar": ("s1_vv_anom", "s1_days_since")},
        )
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m

    def test_captum_ig_completeness_and_ablation(self) -> None:
        from captum.attr import GradientShap, IntegratedGradients

        m = self._make_model()
        wrapper = MegaCenterPixelWrapper(m, r_loc=8, c_loc=8)
        x = torch.randn(4, 10, 16, 16)
        xs = torch.randn(4, 4, 16, 16)
        sat = torch.full((4, 1, 16, 16), 0.45)

        ig = IntegratedGradients(wrapper)
        attr, delta = ig.attribute(
            inputs=(x, xs),
            baselines=(torch.zeros_like(x), torch.zeros_like(xs)),
            additional_forward_args=(sat,),
            n_steps=64,
            method="gausslegendre",
            return_convergence_delta=True,
        )
        self.assertEqual(attr[0].shape, x.shape)
        self.assertTrue(torch.isfinite(delta).all())

        gs = GradientShap(wrapper)
        gs_attr = _run_gradshap_chunked(
            gs,
            x,
            xs,
            sat,
            torch.zeros(2, 10, 16, 16),
            torch.zeros(2, 4, 16, 16),
            n_samples=6,
            max_effective_batch=4,
        )
        self.assertEqual(gs_attr.shape, x.shape)
        self.assertTrue(torch.isfinite(gs_attr).all())

        # Radial ring masks partition the 16x16 patch
        rings = _radial_ring_masks(16)
        total_mask = sum(m_r.int() for m_r in rings.values())
        self.assertTrue(torch.all(total_mask == 1))

        # Stem-bypass ablation runs cleanly
        p_full = _ablate_group_predictions(m, x, xs, sat, 8, 8, "none", ())
        p_abl = _ablate_group_predictions(m, x, xs, sat, 8, 8, "stem_bypass", "mrms_precip")
        self.assertEqual(p_full.shape, (4,))
        self.assertEqual(p_abl.shape, (4,))

    def test_extract_internals(self) -> None:
        m = self._make_model()
        bundles = [_DummyBundle(0, m), _DummyBundle(1, m)]
        xs_full = torch.randn(1, 4, 16, 16)
        land = np.ones((16, 16), dtype=bool)
        internals = extract_mega_internals(bundles, static_norm_full=xs_full, valid_land_mask=land)
        self.assertIn("s1_tau_mean_days", internals)
        self.assertGreater(internals["s1_tau_mean_days"], 0.5)
        self.assertIn("film_gamma_l2_map", internals)
        self.assertEqual(internals["film_gamma_l2_map"].shape, (16, 16))


if __name__ == "__main__":
    unittest.main()
