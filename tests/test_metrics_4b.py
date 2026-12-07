"""Unit tests for Step 4B metrics, PSD1/PSD2, 9 km consistency, stratifications, promotion gate, and CLI eval."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from thesis_sm.cli import main
from thesis_sm.config import DEFAULT_LST_4A_NAMES, DEFAULT_STEP_4B_STATIC
from thesis_sm.eval import (
    build_run_manifest,
    check_promotion_gate,
    compute_9km_consistency,
    compute_core_metrics,
    compute_porosity_violations,
    compute_psd1,
    compute_psd2,
    evaluate_predictions_table,
    run_eval_4b,
    tag_clay_bins,
    tag_season,
    tag_smap_outage,
)


class TestMetricsAndDiagnostics4B(unittest.TestCase):
    def test_core_metrics_identity_and_edge_cases(self) -> None:
        rng = np.random.default_rng(3)
        obs = rng.uniform(0.10, 0.40, size=200)
        pred = obs + 0.03 + rng.normal(0.0, 0.02, size=200)
        m = compute_core_metrics(pred, obs)
        self.assertEqual(m["n"], 200)
        self.assertAlmostEqual(m["ubrmse"] ** 2 + m["bias"] ** 2, m["rmse"] ** 2, places=10)
        self.assertGreater(m["r"], 0.90)
        self.assertAlmostEqual(m["r_sq"], m["r"] ** 2, places=12)
        expected_r2 = 1.0 - np.sum((pred - obs) ** 2) / np.sum((obs - np.mean(obs)) ** 2)
        self.assertAlmostEqual(m["r2"], expected_r2, places=12)

        # Edge cases: empty, all-NaN, single sample, constant prediction, mixed NaN filtering
        m_empty = compute_core_metrics(np.array([]), np.array([]))
        self.assertEqual(m_empty["n"], 0)
        self.assertTrue(np.isnan(m_empty["ubrmse"]))

        m_nan = compute_core_metrics(np.array([np.nan, 0.2]), np.array([0.2, np.nan]))
        self.assertEqual(m_nan["n"], 0)

        m_one = compute_core_metrics(np.array([0.25, np.nan]), np.array([0.20, 0.30]))
        self.assertEqual(m_one["n"], 1)
        self.assertAlmostEqual(m_one["bias"], 0.05, places=10)
        self.assertTrue(np.isnan(m_one["r"]))

        m_const = compute_core_metrics(np.array([0.2, 0.2, 0.2]), np.array([0.1, 0.2, 0.3]))
        self.assertEqual(m_const["n"], 3)
        self.assertTrue(np.isnan(m_const["r"]))

    def test_psd1_hand_computed_psd2_9km_stack_and_porosity(self) -> None:
        # Hand-computed PSD1 across 3 stations:
        # ST_POS: e_coarse = [-0.04, 0.04, -0.04, 0.04] -> var=0.0016; e_down = [-0.02, 0.02, -0.02, 0.02] -> var=0.0004 => PSD1 = 0.75
        # ST_EQ:  e_down == e_coarse => PSD1 = 0.0
        # ST_NEG: var_down = 4 * var_coarse => PSD1 = -3.0
        # ST_SHORT: only 2 obs (< min_obs=4) => excluded
        rows = []
        e_coarse = np.array([-0.04, 0.04, -0.04, 0.04])
        obs_base = np.array([0.20, 0.25, 0.30, 0.22])
        for t in range(4):
            d = f"2021-06-0{t + 1}"
            rows.append({"date": d, "network": "ARM", "station_id": "ST_POS", "obs": obs_base[t], "smap": obs_base[t] + e_coarse[t], "pred": obs_base[t] + 0.5 * e_coarse[t]})
            rows.append({"date": d, "network": "ARM", "station_id": "ST_EQ", "obs": obs_base[t], "smap": obs_base[t] + e_coarse[t], "pred": obs_base[t] + e_coarse[t]})
            rows.append({"date": d, "network": "Mesonet", "station_id": "ST_NEG", "obs": obs_base[t], "smap": obs_base[t] + e_coarse[t], "pred": obs_base[t] + 2.0 * e_coarse[t]})
            if t < 2:
                rows.append({"date": d, "network": "USCRN", "station_id": "ST_SHORT", "obs": obs_base[t], "smap": obs_base[t] + e_coarse[t], "pred": obs_base[t]})
        psd1 = compute_psd1(pd.DataFrame(rows), min_obs=4)
        self.assertEqual(psd1["n_stations"], 3)
        by_st = {r["station_id"]: r["psd1"] for r in psd1["per_station"]}
        self.assertAlmostEqual(by_st["ST_POS"], 0.75, places=6)
        self.assertAlmostEqual(by_st["ST_EQ"], 0.0, places=6)
        self.assertAlmostEqual(by_st["ST_NEG"], -3.0, places=6)
        self.assertAlmostEqual(psd1["mean"], (0.75 + 0.0 - 3.0) / 3.0, places=6)
        self.assertAlmostEqual(psd1["frac_positive"], 1.0 / 3.0, places=6)

        # PSD2: check min_stations exclusion and exact delta_r
        psd2_rows = []
        # Day 1: 5 stations -> included (pred matches obs perfectly r=1.0, smap inverted r=-1.0 -> delta=2.0)
        for i in range(5):
            y = 0.10 + 0.05 * i
            psd2_rows.append({"date": "2021-07-01", "obs": y, "pred": y, "smap": 0.40 - 0.05 * i})
        # Day 2: only 4 stations -> excluded when min_stations=5
        for i in range(4):
            y = 0.10 + 0.05 * i
            psd2_rows.append({"date": "2021-07-02", "obs": y, "pred": 0.2, "smap": 0.2})
        psd2 = compute_psd2(pd.DataFrame(psd2_rows), min_stations=5)
        self.assertEqual(psd2["n_days"], 1)
        self.assertAlmostEqual(psd2["mean_r_down"], 1.0, places=6)
        self.assertAlmostEqual(psd2["mean_r_coarse"], -1.0, places=6)
        self.assertAlmostEqual(psd2["mean_delta_r"], 2.0, places=6)

        # 3D (T, H, W) 9 km consistency with water NaNs & zero-mean intra-block perturbation -> exact R2=1.0
        valid_mask = np.ones((18, 18), dtype=bool)
        valid_mask[:2, :2] = False
        smap_3d = np.zeros((3, 18, 18), dtype=np.float32)
        for t in range(3):
            smap_3d[t, :9, :] = 0.20 + 0.05 * t
            smap_3d[t, 9:, :] = 0.30 + 0.05 * t
        smap_3d[:, ~valid_mask] = np.nan
        pred_3d = smap_3d.copy()
        # Add zero-mean intra-block perturbation strictly on full valid block (9:18, 0:9)
        pred_3d[:, 9:18, 0:8:2] += 0.02
        pred_3d[:, 9:18, 1:8:2] -= 0.02
        c9 = compute_9km_consistency(pred_3d, smap_3d, valid_mask, block_size=9)
        self.assertEqual(c9["n_blocks"], 12)  # 3 days * 4 blocks
        self.assertAlmostEqual(c9["r2_9km"], 1.0, places=6)
        self.assertAlmostEqual(c9["rmse_9km"], 0.0, places=6)

        sat = np.full((18, 18), 0.42, dtype=np.float32)
        pred_3d[0, 5, 5] = -0.02
        pred_3d[1, 6, 6] = 0.48
        pv = compute_porosity_violations(pred_3d, sat, valid_mask)
        self.assertEqual(pv["n_valid"], 3 * int(valid_mask.sum()))
        self.assertAlmostEqual(pv["max_undershoot"], 0.02, places=6)
        self.assertAlmostEqual(pv["max_overshoot"], 0.06, places=6)

    def test_promotion_gate_all_failure_modes(self) -> None:
        nets = ["Mesonet", "ARM", "USCRN", "SOILSCAPE"]
        ref_folds = {f"fold_{k}": {"ubrmse": 0.050, "rmse": 0.051, "bias": 0.001, "r": 0.70} for k in range(5)}
        ref_nets = {n: {"ubrmse": 0.050, "rmse": 0.051, "bias": 0.001, "r": 0.70} for n in nets}
        ref = {
            "overall": {"ubrmse": 0.050, "rmse": 0.051, "bias": 0.001, "r": 0.70},
            "by_fold": ref_folds,
            "fold_mean_std": {"ubrmse": {"mean": 0.050, "std": 0.0, "n_folds": 5}},
            "by_network": ref_nets,
            "consistency_9km": {"r2_9km": 0.97},
        }

        cand_good = deepcopy(ref)
        for k in range(5):
            cand_good["by_fold"][f"fold_{k}"]["ubrmse"] = 0.047
        cand_good["fold_mean_std"]["ubrmse"]["mean"] = 0.047
        cand_good["overall"]["ubrmse"] = 0.047
        for n in nets:
            cand_good["by_network"][n]["ubrmse"] = 0.047
        self.assertTrue(check_promotion_gate(cand_good, ref)["passed"])

        # 1. Fail Fold 0 + Fold 1 screen
        c1 = deepcopy(cand_good)
        c1["by_fold"]["fold_1"]["ubrmse"] = 0.051
        g1 = check_promotion_gate(c1, ref)
        self.assertFalse(g1["passed"])
        self.assertFalse(g1["screen_fold0_1_passed"])

        # 2. Fail < 4/5 folds improved
        c2 = deepcopy(cand_good)
        c2["by_fold"]["fold_3"]["ubrmse"] = 0.051
        c2["by_fold"]["fold_4"]["ubrmse"] = 0.051
        g2 = check_promotion_gate(c2, ref)
        self.assertFalse(g2["passed"])
        self.assertFalse(g2["folds_threshold_passed"])

        # 3. Fail gain threshold (< 0.0015 and < 3%)
        c3 = deepcopy(cand_good)
        for k in range(5):
            c3["by_fold"][f"fold_{k}"]["ubrmse"] = 0.0495
        c3["fold_mean_std"]["ubrmse"]["mean"] = 0.0495
        g3 = check_promotion_gate(c3, ref)
        self.assertFalse(g3["passed"])
        self.assertFalse(g3["gain_threshold_passed"])

        # 4. Fail |Bias| regression (> 0.003)
        c4 = deepcopy(cand_good)
        c4["overall"]["bias"] = 0.005
        g4 = check_promotion_gate(c4, ref)
        self.assertFalse(g4["passed"])
        self.assertFalse(g4["bias_passed"])

        # 5. Fail 9 km R2 drop (> 0.01)
        c5 = deepcopy(cand_good)
        c5["consistency_9km"]["r2_9km"] = 0.955
        g5 = check_promotion_gate(c5, ref)
        self.assertFalse(g5["passed"])
        self.assertFalse(g5["r2_9km_passed"])

        # 6. Fail individual network (SOILSCAPE) regression
        c6 = deepcopy(cand_good)
        c6["by_network"]["SOILSCAPE"]["ubrmse"] = 0.052
        g6 = check_promotion_gate(c6, ref)
        self.assertFalse(g6["passed"])
        self.assertFalse(g6["networks_passed"])
        self.assertIn("SOILSCAPE", g6["network_ubrmse_regressions"])

    def test_stratifications_run_eval_4b_enrichment_and_cli(self) -> None:
        self.assertTrue(bool(tag_smap_outage(["2019-06-19"])[0]))
        self.assertTrue(bool(tag_smap_outage(["2022-09-20"])[0]))
        self.assertFalse(bool(tag_smap_outage(["2021-07-01"])[0]))
        self.assertEqual(list(tag_season(["2020-12-01", "2020-02-28", "2020-03-01"])), ["winter", "winter", "warm"])
        self.assertEqual(list(tag_clay_bins([10.0, 18.0, 28.0, np.nan])), ["low (<15%)", "mid (15-22%)", "high (>=22%)", "unknown"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comp = root / "Compiled"
            comp.mkdir(parents=True)
            t_len, h, w = 6, 4, 4
            lst_names = list(DEFAULT_LST_4A_NAMES)
            static_names = list(DEFAULT_STEP_4B_STATIC) + ["theta_sat", "water_mask_1km"]
            with (comp / "metadata.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "n_days": t_len,
                        "grid_shape": [h, w],
                        "static_names": static_names,
                        "lst_recon_4a_names": lst_names,
                    },
                    f,
                )
            static_arr = np.full((len(static_names), h, w), 10.0, dtype=np.float32)
            static_arr[static_names.index("clay_0_5"), :, 0] = 10.0  # low
            static_arr[static_names.index("clay_0_5"), :, 1] = 18.0  # mid
            static_arr[static_names.index("clay_0_5"), :, 2] = 28.0  # high
            np.save(comp / "static_1km.npy", static_arr)

            lst_mm = np.memmap(comp / "lst_recon_4a.dat", dtype=np.float32, mode="w+", shape=(t_len, len(lst_names), h, w))
            lst_mm[:] = 290.0
            for t in range(t_len):
                lst_mm[t, lst_names.index("lst_imputed_mask")] = float(t % 2)
            lst_mm.flush()
            del lst_mm

            cfg_yaml = root / "exp.yaml"
            cfg_yaml.write_text(f"data:\n  compiled_dir: {comp.as_posix()}\n", encoding="utf-8")

            run_dir = root / "exp00"
            run_dir.mkdir(parents=True)
            dates = ["2019-06-25", "2019-07-10", "2020-01-15", "2021-07-01", "2022-08-20", "2023-05-10"]
            rng = np.random.default_rng(5)
            nets = ["Mesonet", "ARM", "USCRN", "SOILSCAPE"]
            rows = []
            for f_id in range(5):
                for t_idx, d in enumerate(dates):
                    obs = float(0.22 + 0.04 * np.sin(t_idx))
                    rows.append(
                        {
                            "time_idx": t_idx,
                            "row": 1,
                            "col": t_idx % 3,
                            "date": d,
                            "fold": f_id,
                            "network": nets[t_idx % len(nets)],
                            "station_id": f"S_{f_id}_{t_idx % len(nets)}",
                            "obs": obs,
                            "smap": float(obs + rng.normal(0.0, 0.05)),
                            "pred": float(obs + rng.normal(0.0, 0.015)),
                        }
                    )
            df = pd.DataFrame(rows)
            for f_id in range(5):
                df[df["fold"] == f_id].to_parquet(run_dir / f"preds_fold_{f_id}.parquet", index=False)

            buf = io.StringIO()
            with redirect_stdout(buf):
                main(["eval-4b", "--run-dir", str(run_dir), "--config", str(cfg_yaml)])
            self.assertIn("ubRMSE=", buf.getvalue())
            saved = json.loads((run_dir / "eval_report.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["overall"]["n"], len(df))
            self.assertEqual(saved["untouched_4fold_mean_std"]["ubrmse"]["n_folds"], 4)
            self.assertEqual(set(saved["by_clay_bin"].keys()), {"low (<15%)", "mid (15-22%)", "high (>=22%)"})
            self.assertIn("clear_sky_0", saved["by_lst_imputed"])
            self.assertIn("imputed_1", saved["by_lst_imputed"])
            self.assertIn("by_fold", saved["by_lst_imputed"])
            self.assertIn("outage", saved["by_smap_outage"])

            manifest = build_run_manifest(
                config_dict={"name": "exp00"},
                param_count=4_366_385,
                peak_vram_gb=0.95,
                wall_time_s_by_fold={"0": 120.5},
                seed=42,
                feature_names=["sm_surface", "dSMAP_1d"],
            )
            self.assertEqual(manifest["param_count"], 4_366_385)
            self.assertEqual(manifest["n_features"], 2)

            # Station summary with >= 20 obs per station & r2_anom identity
            rng_st = np.random.default_rng(17)
            st_rows = []
            for st_idx, (net, st_name) in enumerate([("ARM", "A1"), ("Mesonet", "M1"), ("SOILSCAPE", "S1")]):
                t_vals = np.linspace(0.0, 2.0 * np.pi, 30)
                obs_s = 0.20 + 0.05 * st_idx + 0.06 * np.sin(t_vals)
                pred_s = 0.20 + 0.06 * np.sin(t_vals) + rng_st.normal(0.0, 0.005, size=30)
                for k_i in range(30):
                    st_rows.append(
                        {
                            "date": f"2021-05-{(k_i % 28) + 1:02d}",
                            "fold": st_idx % 5,
                            "network": net,
                            "station_id": st_name,
                            "obs": float(obs_s[k_i]),
                            "smap": float(obs_s[k_i] + 0.02),
                            "pred": float(pred_s[k_i]),
                        }
                    )
            rep_st = evaluate_predictions_table(pd.DataFrame(st_rows))
            self.assertIn("station_summary", rep_st)
            self.assertEqual(rep_st["station_summary"]["overall"]["n_stations"], 3)
            self.assertEqual(rep_st["station_summary"]["non_soilscape"]["n_stations"], 2)
            self.assertGreater(rep_st["station_summary"]["non_soilscape"]["median_r2_anom"], 0.95)
            self.assertGreater(rep_st["station_summary"]["non_soilscape"]["median_r_sq"], 0.95)


if __name__ == "__main__":
    unittest.main()
