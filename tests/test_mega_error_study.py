"""Unit tests for thesis_sm.eval.mega_error_study."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from thesis_sm.eval.mega_error_study import (
    compute_orthogonal_error_decomposition,
    compute_subpixel_representativeness_floor,
    load_region_mega_predictions,
)


class TestMegaErrorStudy(unittest.TestCase):
    def test_orthogonal_error_decomposition_identity(self) -> None:
        rng = np.random.default_rng(42)
        rows = []
        for st_idx, st_bias in enumerate([-0.05, 0.0, 0.04, -0.02]):
            for t in range(50):
                obs = 0.20 + 0.05 * np.sin(t / 7.0) + rng.normal(0.0, 0.02)
                pred = obs + st_bias + rng.normal(0.0, 0.03)
                rows.append(
                    {
                        "network": "Mesonet",
                        "station_id": f"ST{st_idx}",
                        "obs": obs,
                        "pred_cal": pred,
                        "smap": obs + rng.normal(0.0, 0.06),
                    }
                )
        df = pd.DataFrame(rows)
        dec = compute_orthogonal_error_decomposition(df, "pred_cal")
        self.assertAlmostEqual(
            dec["bias"] ** 2 + dec["between_std"] ** 2 + dec["within_ubrmse"] ** 2,
            dec["rmse"] ** 2,
            places=10,
        )
        self.assertAlmostEqual(
            dec["between_std"] ** 2 + dec["within_ubrmse"] ** 2,
            dec["ubrmse"] ** 2,
            places=10,
        )

    def test_subpixel_floor_unbiased_dof(self) -> None:
        rng = np.random.default_rng(7)
        sigma = 0.04
        rows = []
        for t in range(500):
            true_px = 0.25 + 0.05 * np.cos(t / 10.0)
            for k in range(3):
                rows.append(
                    {
                        "row": 10,
                        "col": 20,
                        "time_idx": t,
                        "station_id": f"node_{k}",
                        "obs": true_px + rng.normal(0.0, sigma),
                    }
                )
        fl = compute_subpixel_representativeness_floor(pd.DataFrame(rows))
        self.assertEqual(fl["n_pixels"], 1)
        self.assertAlmostEqual(fl["sigma_sub_total"], sigma, delta=0.004)
        self.assertAlmostEqual(fl["sigma_sub_temporal"], sigma, delta=0.004)

    def test_load_region_handles_empty_fold_and_misaligned_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p5_dir = Path(tmp) / "p5" / "cv5"
            hyb_dir = Path(tmp) / "hyb"
            p5_dir.mkdir(parents=True)
            hyb_dir.mkdir(parents=True)

            df_f0 = pd.DataFrame(
                {
                    "fold": [0, 0],
                    "network": ["TxSON", "TxSON"],
                    "station_id": ["S1", "S2"],
                    "sensor": ["CS655", "CS655"],
                    "time_idx": [1, 2],
                    "row": [5, 6],
                    "col": [7, 8],
                    "obs": [0.21, 0.31],
                    "smap": [0.20, 0.30],
                    "pred_phys": [0.22, 0.29],
                    "pred": [0.23, 0.28],
                }
            )
            df_f0.to_parquet(p5_dir / "preds_fold_0.parquet", index=False)
            # Reversed order in hyb
            df_f0_rev = df_f0.iloc[::-1].copy()
            df_f0_rev["pred_cal"] = [0.27, 0.24]
            df_f0_rev.to_parquet(hyb_dir / "preds_fold_0.parquet", index=False)

            empty = df_f0.iloc[0:0].copy()
            for k in range(1, 5):
                empty.to_parquet(p5_dir / f"preds_fold_{k}.parquet", index=False)
                empty.to_parquet(hyb_dir / f"preds_fold_{k}.parquet", index=False)

            merged = load_region_mega_predictions(p5_dir, hyb_dir)
            self.assertEqual(len(merged), 2)
            s1 = merged[merged["station_id"] == "S1"].iloc[0]
            self.assertAlmostEqual(s1["p5_cal"], 0.23, places=6)
            self.assertAlmostEqual(s1["pred_cal"], 0.24, places=6)


if __name__ == "__main__":
    unittest.main()
