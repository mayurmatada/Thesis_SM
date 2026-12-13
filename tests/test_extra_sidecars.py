"""Unit tests for Phase 1 extra sidecars, causal S1 LOCF, MODIS warp tag, and EXP-06-0 gate."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from thesis_sm.config import load_config
from thesis_sm.data.extra_sidecars import (
    G1_CHANNELS,
    compute_causal_s1_locf,
    compute_fold_strict_scalers,
    compute_pixel_clim_stats,
)
from thesis_sm.data.registry import get_active_sources
from thesis_sm.eval.static_observability_gate import run_static_observability_gate
from thesis_sm.grid import MODIS_GEOREF_TAG


class TestExtraSidecarsAndGate(unittest.TestCase):
    def test_oklahoma_extra_config_sources(self) -> None:
        cfg = load_config("configs/oklahoma_extra.yaml")
        sources = get_active_sources(cfg)
        names = [s.name for s in sources]
        self.assertEqual(
            names,
            [
                "MERIT_Hydro",
                "POLARIS_Extra",
                "USDA_CDL",
                "NLCD",
                "MODIS_MCD43A4_SWIR",
                "SMAP_L4_Fluxes",
                "ERA5_Land_Fluxes",
                "Sentinel1_SAR",
            ],
        )
        self.assertTrue(all(not s.compile_into_base for s in sources))
        self.assertEqual(MODIS_GEOREF_TAG, "sinu-sphere-lonlat-passthrough-v2")

    def test_causal_s1_locf_has_zero_future_leakage_and_masks_water(self) -> None:
        t_len, h, w = 6, 4, 5
        valid_land = np.ones((h, w), dtype=bool)
        valid_land[0, 0] = False  # water pixel

        rng = np.random.default_rng(7)
        vv_asc = rng.normal(-10.0, 1.0, size=(t_len, h, w)).astype(np.float32)
        vh_asc = rng.normal(-16.0, 1.0, size=(t_len, h, w)).astype(np.float32)
        vv_desc = np.full((t_len, h, w), np.nan, dtype=np.float32)
        vh_desc = np.full((t_len, h, w), np.nan, dtype=np.float32)
        # Missing days 1..3
        vv_asc[1:4] = np.nan
        vh_asc[1:4] = np.nan

        out1 = compute_causal_s1_locf(vv_asc, vh_asc, vv_desc, vh_desc, valid_land)
        self.assertEqual(out1.dtype, np.float16)
        self.assertEqual(out1.shape, (t_len, 5, h, w))
        # Water pixel must remain NaN across all channels/days
        self.assertTrue(np.all(np.isnan(out1[:, :, 0, 0])))
        # Check days_since & valid_today on land pixel (2, 2)
        self.assertEqual(float(out1[0, 4, 2, 2]), 1.0)
        self.assertEqual(float(out1[0, 3, 2, 2]), 0.0)
        self.assertEqual(float(out1[2, 4, 2, 2]), 0.0)
        self.assertEqual(float(out1[2, 3, 2, 2]), 2.0)

        # Mutate future day t=4 in vv_desc; days 0..3 must be unchanged for LOCF valid_today/days_since
        # Note: per-pixel orbit mean uses all days for vv_desc, so test vv_desc=NaN before t=4 and mutate t=5 of vv_desc
        vv_desc2 = vv_desc.copy()
        vh_desc2 = vh_desc.copy()
        vv_desc2[5, 2, 2] = -5.0
        vh_desc2[5, 2, 2] = -12.0
        out2 = compute_causal_s1_locf(vv_asc, vh_asc, vv_desc2, vh_desc2, valid_land)
        np.testing.assert_allclose(out1[:5, :3, 2, 2], out2[:5, :3, 2, 2], equal_nan=True)
        np.testing.assert_allclose(out1[:5, 3:, 2, 2], out2[:5, 3:, 2, 2], equal_nan=True)

    def test_fold_strict_scalers_and_pixel_clim(self) -> None:
        h, w = 4, 4
        folds = np.zeros((h, w), dtype=np.int32)
        folds[2:, :] = 1
        valid_land = np.ones((h, w), dtype=bool)
        arr = np.ones((len(G1_CHANNELS), h, w), dtype=np.float32)
        arr[0, 2:, :] = 100.0  # only in fold 1

        sc = compute_fold_strict_scalers(arr, folds, valid_land, G1_CHANNELS, n_folds=2)
        # fold_1 scaler excludes fold_1 pixels, so mean of channel 0 must be 1.0
        self.assertAlmostEqual(sc["fold_1"]["hand_1km"]["mean"], 1.0, places=5)
        self.assertGreater(sc["fold_0"]["hand_1km"]["mean"], 10.0)

        dyn = np.arange(10 * 2 * h * w, dtype=np.float32).reshape(10, 2, h, w)
        m, s = compute_pixel_clim_stats(dyn, valid_land, ["a", "b"], ["b"])
        self.assertEqual(m.shape, (1, h, w))
        self.assertTrue(np.all(s > 0))

    def test_static_observability_gate_fdr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "preds"
            pdir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(12)
            rows_list = []
            h, w = 10, 10
            signal_raster = np.linspace(-1.0, 1.0, h * w).reshape(h, w)
            noise_raster = rng.normal(0.0, 1.0, size=(h, w))

            for k in range(5):
                df_k = []
                for s_idx in range(6):
                    r = (k * 2 + s_idx) % h
                    c = (k * 3 + s_idx) % w
                    bias = float(signal_raster[r, c]) * 0.05
                    obs = rng.normal(0.25, 0.04, size=10)
                    pred_cal = obs + bias
                    smap = obs + rng.normal(0.0, 0.06, size=10)
                    for d_i in range(10):
                        df_k.append(
                            {
                                "time_idx": d_i,
                                "fold": k,
                                "network": "Mesonet",
                                "station_id": f"S_{k}_{s_idx}",
                                "row": r,
                                "col": c,
                                "obs": float(obs[d_i]),
                                "pred_cal": float(pred_cal[d_i]),
                                "smap": float(smap[d_i]),
                            }
                        )
                pd.DataFrame(df_k).to_parquet(pdir / f"preds_fold_{k}.parquet", index=False)

            out_json = Path(tmp) / "gate.json"
            rep = run_static_observability_gate(
                pdir,
                {"true_signal": signal_raster, "pure_noise": noise_raster},
                out_path=out_json,
            )
            self.assertTrue(out_json.exists())
            self.assertIn("true_signal", rep["passing_channels"])
            self.assertNotIn("pure_noise", rep["passing_channels"])
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["passing_channels"], rep["passing_channels"])


if __name__ == "__main__":
    unittest.main()
