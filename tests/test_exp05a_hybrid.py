"""Unit tests for EXP-05A anomaly hybrid persistence, full_map_mu, and 6-gate evaluator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from thesis_sm.eval.exp05a_fullmap_gate import _evaluate_six_gates
from thesis_sm.modeling.exp05a_anomaly_lgbm import run_exp05a_anomaly_hybrid


def _write_synthetic_preds(pdir: Path, n_folds: int = 5, n_days: int = 20) -> None:
    pdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    nets = ("Mesonet", "ARM", "USCRN", "SOILSCAPE")
    for k in range(n_folds):
        rows = []
        for t in range(n_days):
            for s in range(2):
                obs = 0.25 + 0.05 * np.sin(t / 3.0) + rng.normal(0, 0.005)
                rows.append(
                    {
                        "time_idx": t,
                        "fold": k,
                        "network": nets[(k + s) % len(nets)],
                        "station_id": f"S{k}_{s}",
                        "row": k * 2 + s,
                        "col": 3,
                        "obs": float(obs),
                        "pred_cal": float(obs + rng.normal(0, 0.03)),
                        "smap": float(obs + rng.normal(0, 0.02)),
                    }
                )
        pd.DataFrame(rows).to_parquet(pdir / f"preds_fold_{k}.parquet", index=False)


class TestExp05aHybrid(unittest.TestCase):
    def test_saves_boosters_and_uses_full_map_mu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pdir = tdir / "preds"
            odir1 = tdir / "out1"
            odir2 = tdir / "out2"
            _write_synthetic_preds(pdir)

            rep = run_exp05a_anomaly_hybrid(pdir, out_dir=odir1, n_folds=5, n_jobs=1)
            self.assertIn("feature_cols", rep)
            self.assertIn("preds_dir", rep)
            for k in range(5):
                self.assertTrue((odir1 / f"lgbm_fold_{k}.txt").exists())

            saved_rep = json.loads((odir1 / "exp05a_report.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_rep["feature_cols"], rep["feature_cols"])

            full_map_mu = {k: np.full((16, 16), 0.31 + 0.01 * k, dtype=np.float32) for k in range(5)}
            run_exp05a_anomaly_hybrid(pdir, full_map_mu=full_map_mu, out_dir=odir2, n_folds=5, n_jobs=1)
            for k in range(5):
                df_k = pd.read_parquet(odir2 / f"preds_fold_{k}.parquet")
                np.testing.assert_allclose(df_k["mu_unet_pixel"].to_numpy(), 0.31 + 0.01 * k, atol=1e-5)
                pix_means = df_k.groupby(["row", "col"])["a_lgbm"].mean().to_numpy()
                np.testing.assert_allclose(pix_means, 0.0, atol=1e-6)

    def test_evaluate_six_gates_pass(self) -> None:
        rng = np.random.default_rng(11)
        nets = ("Mesonet", "ARM", "USCRN", "SOILSCAPE")
        rows_ref, rows_new = [], []
        for k in range(5):
            for t in range(30):
                for s in range(2):
                    obs = 0.25 + 0.04 * np.sin(t / 4.0)
                    err_ref = rng.normal(0.0, 0.04)
                    err_new = err_ref * 0.5
                    base = {
                        "time_idx": t,
                        "fold": k,
                        "network": nets[(k + s) % len(nets)],
                        "station_id": f"S{k}_{s}",
                        "row": k * 2 + s,
                        "col": 2,
                        "obs": obs,
                        "smap": obs + rng.normal(0.0, 0.05),
                    }
                    rows_ref.append({**base, "pred_cal": obs + err_ref})
                    rows_new.append({**base, "pred_cal": obs + err_new})
        df_ref = pd.DataFrame(rows_ref)
        df_new = pd.DataFrame(rows_new)
        gate = _evaluate_six_gates(
            df_new=df_new,
            df_ref=df_ref,
            r2_9km_new=0.755,
            champ_ubrmse=0.040,
            champ_bias=0.002,
            champ_r2_9km=0.752,
            n_boot=200,
        )
        self.assertTrue(gate["all_gates_pass"])
        self.assertTrue(gate["gates"]["gate1_fold_improvement"]["pass"])
        self.assertTrue(gate["gates"]["gate4_r2_9km"]["pass"])
        self.assertFalse(gate["gates"]["gate4_r2_9km"]["blocking"])

        # Gate 4 (9km) is informational/non-blocking: a >0.01 drop should not fail all_gates_pass
        gate_drop = _evaluate_six_gates(
            df_new=df_new,
            df_ref=df_ref,
            r2_9km_new=0.700,
            champ_ubrmse=0.040,
            champ_bias=0.002,
            champ_r2_9km=0.752,
            n_boot=200,
        )
        self.assertFalse(gate_drop["gates"]["gate4_r2_9km"]["pass"])
        self.assertFalse(gate_drop["gates"]["gate4_r2_9km"]["blocking"])
        self.assertTrue(gate_drop["all_gates_pass"])

    def test_run_exp05a_auto_resolves_cv5_subdir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = root / "P5_exp"
            cv5_dir = pdir / "cv5"
            cv5_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(7)
            for k in range(5):
                df_k = pd.DataFrame(
                    {
                        "time_idx": np.arange(20),
                        "fold": k,
                        "network": "Mesonet",
                        "station_id": f"ST{k}",
                        "row": k + 1,
                        "col": k + 2,
                        "obs": 0.20 + 0.03 * rng.normal(size=20),
                        "pred_cal": 0.20 + 0.02 * rng.normal(size=20),
                        "smap": 0.20 + 0.04 * rng.normal(size=20),
                    }
                )
                df_k.to_parquet(cv5_dir / f"preds_fold_{k}.parquet", index=False)
            odir = root / "out"
            rep = run_exp05a_anomaly_hybrid(pdir, out_dir=odir, n_folds=5, n_jobs=1)
            self.assertEqual(Path(rep["preds_dir"]), cv5_dir)
            self.assertTrue((odir / "exp05a_report.json").exists())


if __name__ == "__main__":
    unittest.main()
