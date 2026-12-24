"""Unit tests for EXP-05A native TreeSHAP interpretability."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from thesis_sm.eval.interpret_exp05a import (
    classify_feature_family,
    classify_repr_type,
    run_exp05a_interpretability,
)


class TestInterpretExp05a(unittest.TestCase):
    def test_classifiers(self) -> None:
        self.assertEqual(classify_feature_family("mrms_prcp_24h_ewm14"), "MRMS Precip")
        self.assertEqual(classify_feature_family("s1_vv_anom_pxanom"), "Sentinel-1 SAR")
        self.assertEqual(classify_feature_family("optram_str_ewm7"), "SWIR Optical")
        self.assertEqual(classify_feature_family("sm_surface_z"), "SMAP L4")
        self.assertEqual(classify_repr_type("mrms_prcp_24h_ewm14"), "ewm_14d")
        self.assertEqual(classify_repr_type("prcp_lag1_pxanom"), "pxanom")
        self.assertEqual(classify_repr_type("s1_vh_vv_rvi"), "raw")

    def test_treeshap_additivity_and_signal_recovery(self) -> None:
        rng = np.random.default_rng(7)
        feature_cols = [
            "mrms_prcp_24h_ewm7",
            "s1_vv_anom_pxanom",
            "optram_str",
            "sm_rootzone_ewm30",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            edir = tdir / "exp05a"
            odir = tdir / "out"
            edir.mkdir(parents=True, exist_ok=True)

            weights = {"0": 0.8, "1": 0.6}
            for k in (0, 1):
                n = 160
                X = rng.normal(0.0, 1.0, size=(n, len(feature_cols))).astype(np.float32)
                y = 0.05 * X[:, 0] + 0.005 * X[:, 1] + rng.normal(0.0, 0.002, size=n)
                reg = lgb.LGBMRegressor(
                    n_estimators=25, learning_rate=0.1, num_leaves=7, min_child_samples=10, random_state=k, verbose=-1
                )
                reg.fit(X, y)
                reg.booster_.save_model(str(edir / f"lgbm_fold_{k}.txt"))

                df = pd.DataFrame(X, columns=feature_cols)
                df["row"] = np.repeat(np.arange(8), 20)
                df["col"] = np.repeat(np.arange(8), 20)
                df["date"] = pd.date_range("2022-05-01", periods=n, freq="D").strftime("%Y-%m-%d")
                df["fold"] = k
                df["network"] = "Mesonet" if k == 0 else "ARM"
                df["obs"] = 0.20 + y
                df["pred_cal"] = 0.20 + y
                df["clay_0_5"] = rng.uniform(10.0, 40.0, size=n)
                df["mrms_prcp_24h"] = np.where(np.arange(n) % 5 == 0, 5.0, 0.0)
                df["days_since_rain"] = np.where(np.arange(n) % 5 == 0, 0.0, 8.0)
                df.to_parquet(edir / f"preds_fold_{k}.parquet", index=False)

            report = {
                "feature_cols": feature_cols,
                "chosen_weights": weights,
            }
            (edir / "exp05a_report.json").write_text(json.dumps(report), encoding="utf-8")

            summary = run_exp05a_interpretability(
                exp05a_dir=edir,
                out_dir=odir,
                folds=(0, 1),
                beeswarm_n=40,
                n_jobs=1,
                progress_log_path=tdir / "prog.log",
                verbose=False,
            )
            self.assertLess(summary["max_abs_additivity_err"], 1e-5)
            self.assertEqual(summary["top_10_features"][0]["feature"], "mrms_prcp_24h_ewm7")
            self.assertGreater(summary["top_10_features"][0]["shap_x_corr"], 0.8)
            for fname in (
                "exp05a_shap_summary.json",
                "feature_shap_global.csv",
                "family_shap_by_fold.csv",
                "family_shap_by_regime.csv",
                "repr_type_shap.csv",
                "beeswarm_sample.parquet",
            ):
                self.assertTrue((odir / fname).exists(), f"Missing {fname}")


if __name__ == "__main__":
    unittest.main()
