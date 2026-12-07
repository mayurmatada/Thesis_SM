"""Unit tests for reflection pad/unpad and masked 9 km block aggregation operators."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from thesis_sm.modeling.spatial_ops import (
    aggregate_9km,
    aggregate_9km_numpy,
    aggregate_9km_torch,
    block_majority_fold,
    broadcast_9km_to_1km_numpy,
    broadcast_9km_to_1km_torch,
    compute_pad_tuple,
    reflection_pad,
    residual_correct_1km_proxy,
    unpad_tensor,
)


class TestSpatialOps(unittest.TestCase):
    def test_reflection_pad_and_unpad_roundtrip_including_exact_multiple(self) -> None:
        pad_ok = compute_pad_tuple(167, 278, multiple=16)
        self.assertEqual(pad_ok, (5, 5, 4, 5))

        x = torch.randn(2, 3, 167, 278)
        padded, pt = reflection_pad(x, multiple=16)
        self.assertEqual(tuple(padded.shape), (2, 3, 176, 288))
        unpadded = unpad_tensor(padded, orig_shape=(167, 278), pad_tuple=pt)
        self.assertTrue(torch.allclose(unpadded, x))

        # Exact multiple of 16 -> pad=(0,0,0,0), unpad must not break on -0 slice
        x32 = torch.randn(4, 32, 48)
        padded32, pt32 = reflection_pad(x32, multiple=16)
        self.assertEqual(pt32, (0, 0, 0, 0))
        self.assertTrue(torch.allclose(unpad_tensor(padded32, (32, 48), pt32), x32))

    def test_hand_computed_block_means_edge_remainders_and_min_valid_frac(self) -> None:
        # 14 x 18 grid -> 2 x 2 blocks of 9x9:
        #   top-left (9x9 = 81 domain px): 40 valid (< 50% of 81) -> invalid!
        #   top-right (9x9 = 81 domain px): 41 valid (>= 50% of 81) -> valid, exact mean!
        #   bottom-left (5x9 = 45 domain px): all 45 valid (valid_frac = 1.0) -> valid!
        #   bottom-right (5x9 = 45 domain px): 22 valid (22/45 = 0.489 < 0.5) -> invalid!
        h, w = 14, 18
        arr = np.zeros((h, w), dtype=np.float32)
        mask = np.zeros((h, w), dtype=bool)

        # Block (0, 0): 40 valid pixels of value 10.0, 41 invalid pixels of value 999.0
        arr[:9, :9] = 999.0
        mask[:4, :9] = True  # 36
        mask[4, :4] = True   # +4 = 40
        arr[:9, :9][mask[:9, :9]] = 10.0

        # Block (0, 1): 41 valid pixels (values 1..41)
        mask[:4, 9:18] = True  # 36
        mask[4, 9:14] = True   # +5 = 41
        arr[:9, 9:18] = np.nan
        arr[:9, 9:18][mask[:9, 9:18]] = np.arange(1, 42, dtype=np.float32)

        # Block (1, 0): all 45 in-domain pixels valid with value 3.5
        mask[9:14, :9] = True
        arr[9:14, :9] = 3.5

        # Block (1, 1): 22 valid pixels (22/45 < 0.5)
        mask[9:11, 9:18] = True  # 18
        mask[11, 9:13] = True    # +4 = 22
        arr[9:14, 9:18][mask[9:14, 9:18]] = 7.0

        np_mean, np_ok = aggregate_9km_numpy(arr, mask, block_size=9, min_valid_frac=0.5)
        t_mean, t_ok = aggregate_9km_torch(torch.from_numpy(arr), torch.from_numpy(mask), block_size=9, min_valid_frac=0.5)

        expected_ok = np.array([[False, True], [True, False]])
        self.assertTrue(np.array_equal(np_ok, expected_ok))
        self.assertTrue(np.array_equal(t_ok.numpy(), expected_ok))
        self.assertTrue(np.isnan(np_mean[0, 0]))
        self.assertTrue(np.isnan(np_mean[1, 1]))
        self.assertAlmostEqual(float(np_mean[0, 1]), 21.0, places=5)
        self.assertAlmostEqual(float(np_mean[1, 0]), 3.5, places=5)
        self.assertAlmostEqual(float(t_mean[0, 1]), 21.0, places=5)
        self.assertAlmostEqual(float(t_mean[1, 0]), 3.5, places=5)
        self.assertEqual(float(t_mean[0, 0]), 0.0)
        self.assertEqual(float(t_mean[1, 1]), 0.0)

    def test_aggregate_9km_ranks_and_nan_gradient_invariance(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 23, 31  # Non-multiples of 9 -> tests edge remainder blocks
        arr_4d = rng.uniform(0.05, 0.45, size=(2, 3, h, w)).astype(np.float32)
        valid_2d = np.ones((h, w), dtype=bool)
        valid_2d[:5, :5] = False
        valid_2d[9:14, 9:18] = False

        # Test 2D, 3D, 4D with 2D mask and 4D with 3D/4D mask
        valid_3d = np.stack([valid_2d, valid_2d], axis=0)
        valid_3d[1, 10:18, 0:9] = False  # Different mask in sample 1
        for data_np, m_np in [
            (arr_4d[0, 0], valid_2d),
            (arr_4d[0], valid_2d),
            (arr_4d, valid_2d),
            (arr_4d, valid_3d),
            (arr_4d[:, :1], valid_3d[:, None, :, :]),
        ]:
            m_bc = np.broadcast_to(m_np[:, None, :, :] if (m_np.ndim == 3 and data_np.ndim == 4) else m_np, data_np.shape)
            data_nan = np.where(m_bc, data_np, np.nan).astype(np.float32)
            np_m, np_v = aggregate_9km(data_nan, m_np, block_size=9, min_valid_frac=0.5)
            t_in = torch.from_numpy(data_nan)
            t_m, t_v = aggregate_9km(t_in, torch.from_numpy(m_np), block_size=9, min_valid_frac=0.5)
            self.assertEqual(np_v.shape, t_v.shape)
            self.assertTrue(np.array_equal(np_v, t_v.numpy()))
            valid_idx = np.isfinite(np_m)
            np.testing.assert_allclose(np_m[valid_idx], t_m.numpy()[valid_idx], rtol=1e-5, atol=1e-6)

        # Backprop through water NaNs must stay finite and zero on water pixels
        arr_nan_4d = np.where(np.broadcast_to(valid_2d, arr_4d.shape), arr_4d, np.nan).astype(np.float32)
        t_grad_in = torch.from_numpy(arr_nan_4d).requires_grad_(True)
        t_mask = torch.from_numpy(valid_2d)
        t_mean, t_valid = aggregate_9km(t_grad_in, t_mask, block_size=9, min_valid_frac=0.5)
        t_mean[:, :, t_valid].sum().backward()
        self.assertTrue(torch.isfinite(t_grad_in.grad).all())
        self.assertTrue((t_grad_in.grad[:, :, ~t_mask] == 0.0).all())

    def test_residual_correct_1km_proxy_conserves_9km_smap_mean(self) -> None:
        rng = np.random.default_rng(19)
        h, w = 23, 31
        valid_mask = np.ones((h, w), dtype=bool)
        valid_mask[0:4, 0:4] = False
        valid_mask[-3:, -3:] = False

        smap_blk = rng.uniform(0.15, 0.35, size=(3, 4)).astype(np.float32)
        smap_1km = broadcast_9km_to_1km_numpy(smap_blk, (h, w), block_size=9)
        smap_1km = np.where(valid_mask, smap_1km, np.nan)

        proxy_1km = rng.uniform(0.05, 0.50, size=(h, w)).astype(np.float32)
        proxy_1km[~valid_mask] = np.nan

        delta = residual_correct_1km_proxy(proxy_1km, valid_mask, block_size=9)
        self.assertTrue(np.isnan(delta[~valid_mask]).all())
        self.assertTrue(np.isfinite(delta[valid_mask]).all())

        theta_corr = smap_1km + delta
        corr_blk, blk_ok = aggregate_9km_numpy(theta_corr, valid_mask, block_size=9, min_valid_frac=0.5)
        smap_agg_blk, _ = aggregate_9km_numpy(smap_1km, valid_mask, block_size=9, min_valid_frac=0.5)
        np.testing.assert_allclose(corr_blk[blk_ok], smap_agg_blk[blk_ok], atol=1e-6)

    def test_broadcast_9km_to_1km_and_block_majority_fold(self) -> None:
        blk = torch.arange(6, dtype=torch.float32).view(1, 1, 2, 3)
        up = broadcast_9km_to_1km_torch(blk, orig_shape=(13, 21), block_size=9)
        self.assertEqual(tuple(up.shape), (1, 1, 13, 21))
        self.assertEqual(float(up[0, 0, 12, 20]), 5.0)

        # 14 x 18 -> 2x2 blocks:
        # (0, 0): mostly water (-1) -> -1
        # (0, 1): 50 px fold 2, 31 px fold 4 -> majority 2
        # (1, 0): edge 5x9=45 px all fold 3 -> 3
        # (1, 1): edge 5x9=45 px, only 10 valid (< 50%) -> -1
        folds = np.full((14, 18), -1, dtype=np.int8)
        folds[0:3, 0:9] = 0
        folds[:9, 9:18] = 4
        folds[:6, 9:18] = 2  # 54 px of fold 2 vs 27 px of fold 4
        folds[9:14, :9] = 3
        folds[9:11, 9:14] = 1  # 10 px / 45 < 0.5
        valid = folds >= 0
        maj = block_majority_fold(folds, valid, block_size=9, min_valid_frac=0.5, n_folds=5)
        self.assertEqual(maj.tolist(), [[-1, 2], [3, -1]])

    def test_invalid_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_pad_tuple(0, 10, multiple=16)
        with self.assertRaises(ValueError):
            reflection_pad(torch.zeros(10, 10), multiple=16)
        with self.assertRaises(ValueError):
            aggregate_9km_torch(torch.zeros(4), torch.ones(4, dtype=torch.bool))
        with self.assertRaises(ValueError):
            aggregate_9km_numpy(np.zeros((4, 4)), np.ones((4, 4), dtype=bool), block_size=0)


if __name__ == "__main__":
    unittest.main()
