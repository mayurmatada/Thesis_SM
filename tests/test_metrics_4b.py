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
    build_v2_comparison_report,
    check_promotion_gate,
    classify_annual_hydro_regimes,
    compute_9km_consistency,
    compute_core_metrics,
    compute_pixel_day_average_metrics,
    compute_porosity_violations,
    compute_psd1,
    compute_psd2,
    evaluate_predictions_table,
    export_v2_diagnostic_maps,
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

    def test_pixel_day_average_metrics_equal_weight_profiles_not_stations(self) -> None:
        df = pd.DataFrame(
            [
                {"time_idx": 1, "row": 4, "col": 7, "network": "ARM", "station_id": "A1",
                 "sensor": "Stevens-Hydraprobe-Digital", "obs": 0.20, "pred_cal": 0.25},
                {"time_idx": 1, "row": 4, "col": 7, "network": "ARM", "station_id": "A2",
                 "sensor": "Stevens-Hydraprobe-Digital", "obs": 0.30, "pred_cal": 0.25},
                {"time_idx": 1, "row": 4, "col": 7, "network": "Mesonet", "station_id": "M1",
                 "sensor": "CSI-229L", "obs": 0.40, "pred_cal": 0.35},
            ]
        )
        metrics = compute_pixel_day_average_metrics(df)
        self.assertEqual(metrics["n"], 1)
        self.assertAlmostEqual(metrics["bias"], -0.025, places=7)
        self.assertAlmostEqual(metrics["rmse"], 0.025, places=7)
        self.assertAlmostEqual(metrics["ubrmse"], 0.0, places=7)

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

    def test_classify_annual_hydro_regimes(self) -> None:
        stats = {
            "2015": {"days": 276, "mean_sm": 0.255, "total_prcp_mm": 1100.0, "prcp_per_day": 1100.0 / 276.0},
            "2019": {"days": 365, "mean_sm": 0.285, "total_prcp_mm": 1335.0, "prcp_per_day": 1335.0 / 365.0},
            "2020": {"days": 366, "mean_sm": 0.240, "total_prcp_mm": 1120.0, "prcp_per_day": 1120.0 / 366.0},
            "2022": {"days": 365, "mean_sm": 0.190, "total_prcp_mm": 720.0, "prcp_per_day": 720.0 / 365.0},
        }
        tagged = classify_annual_hydro_regimes(stats)
        self.assertEqual(tagged["2019"]["regime"], "Wet / Pluvial")
        self.assertEqual(tagged["2022"]["regime"], "Dry / Drought")
        self.assertIn("(partial yr)", tagged["2015"]["regime"])
        self.assertEqual(tagged["2020"]["regime"], "Normal")

    def test_build_v2_comparison_report_full_phase5_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bdir = root / "baselines"
            vbdir = root / "v2_baselines"
            leg_dir = root / "legacy_exp00"
            v2_root = root / "exp00_v2"
            rdir = v2_root / "local_unet" / "cv5_film_spca"
            for d in (bdir, vbdir, leg_dir / "_bench_fixes", v2_root / "local_unet", rdir):
                d.mkdir(parents=True, exist_ok=True)

            rng = np.random.default_rng(21)
            rows = []
            for f_id in range(5):
                for t_idx, d_str in enumerate(["2019-06-25", "2020-01-15", "2022-07-01", "2022-08-20"]):
                    obs = 0.22 + 0.04 * np.sin(t_idx)
                    rows.append(
                        {
                            "time_idx": t_idx,
                            "row": 1,
                            "col": f_id,
                            "date": d_str,
                            "fold": f_id,
                            "network": ["Mesonet", "ARM", "USCRN", "SOILSCAPE"][t_idx % 4],
                            "station_id": f"ST_{f_id}_{t_idx % 4}",
                            "obs": obs,
                            "smap": float(obs + rng.normal(0.0, 0.05)),
                            "clay_0_5": 12.0 if t_idx == 0 else (18.0 if t_idx == 1 else 25.0),
                            "lst_imputed_mask": float(t_idx % 2),
                            "pred_phys": float(obs + rng.normal(0.0, 0.02)),
                            "pred_cal": float(obs + rng.normal(0.0, 0.012)),
                            "pred": float(obs + rng.normal(0.0, 0.012)),
                        }
                    )
            df = pd.DataFrame(rows)
            for f_id in range(5):
                df[df["fold"] == f_id].to_parquet(rdir / f"preds_fold_{f_id}.parquet", index=False)

            (rdir / "summary_9km_and_porosity.json").write_text(
                json.dumps(
                    {
                        "consistency_9km": {
                            "r2_9km": 0.75,
                            "pearson_r_9km": 0.88,
                            "rmse_9km": 0.04,
                            "by_fold": {
                                f"fold_{k}": {"n_blocks": 100, "r2_9km": 0.75, "rmse_9km": 0.04, "bias_9km": -0.005, "pearson_r_9km": 0.88}
                                for k in range(5)
                            },
                        },
                        "porosity_violations": {"frac_total_violation": 0.0, "mean_frac_total_violation": 0.0},
                        "bullseye_jump_mean": 0.0004,
                        "bullseye_jump_by_fold": {f"fold_{k}": 0.0004 for k in range(5)},
                        "spca_params_by_fold": {f"fold_{k}": {"scale_mp": 1.18, "shift_mp": 0.015} for k in range(5)},
                    }
                ),
                encoding="utf-8",
            )
            (rdir / "run_manifest.json").write_text(
                json.dumps(
                    {
                        "created_utc": "2026-12-07T10:51:58+00:00",
                        "git_commit": "abc1234",
                        "seed": 42,
                        "param_count": 284869,
                        "peak_vram_gb": 1.309,
                        "wall_time_s_by_fold": {"0": 10.0, "1": 11.0},
                        "n_features": 33,
                        "feature_names": ["sm_surface_z"],
                        "mode": "cv5",
                        "tag": "_film_spca",
                        "config": {"name": "exp00_v2_local_unet", "v2": {"arch": "local_res_attn_unet"}},
                    }
                ),
                encoding="utf-8",
            )

            # Synthetic Raw SMAP & Pixel-Z LGBM metrics JSONs
            df_smap = df.copy()
            df_smap["pred"] = df_smap["smap"]
            (bdir / "smap_raw_v2_clean_5fold_metrics.json").write_text(
                json.dumps(evaluate_predictions_table(df_smap)), encoding="utf-8"
            )
            df_pz = df.copy()
            df_pz["pred"] = df["obs"] + rng.normal(0.0, 0.025, size=len(df))
            rep_pz = evaluate_predictions_table(df_pz)
            (vbdir / "pixelz_lgbm_1d_5fold_metrics.json").write_text(json.dumps(rep_pz), encoding="utf-8")
            (vbdir / "pixelz_lgbm_14d_5fold_metrics.json").write_text(json.dumps(rep_pz), encoding="utf-8")

            # Legacy Stage 1 LGBM + Legacy Stage 1 U-Net + Stage 2 audit
            df_leg = df.copy()
            df_leg["pred"] = df_smap["smap"] + rng.normal(0.0, 0.01, size=len(df))
            df_leg.to_parquet(bdir / "stage1_lgbm_station_preds.parquet", index=False)
            df_leg.to_parquet(leg_dir / "stage1_unet_station_preds.parquet", index=False)
            (leg_dir / "stage1_unet_5fold_metrics.json").write_text(
                json.dumps({"overall": {"n": len(df_leg), "ubrmse": 0.094, "r": 0.54}}), encoding="utf-8"
            )
            (leg_dir / "stage2_inner_sweep.json").write_text(
                json.dumps({"selected": {"best_val_metrics": {"ubrmse": 0.0816, "r": 0.637, "r2_9km": 0.975}}}),
                encoding="utf-8",
            )

            # Synthetic Fold-0 ablation summaries
            (v2_root / "local_unet" / "summary_inner_val_fold_0_S1_base.json").write_text(
                json.dumps(
                    {
                        "arch": "local_res_attn_unet",
                        "param_count": 283603,
                        "peak_vram_gb": 0.60,
                        "wall_time_s": 100.0,
                        "best_epoch": 15,
                        "final_metrics": {
                            "ubrmse": 0.0709, "rmse": 0.073, "bias": -0.01, "r": 0.735, "r2": 0.493,
                            "st_med_r2": 0.705, "st_mean_ubrmse": 0.052, "pearson_r_9km": 0.826, "r2_9km": 0.448, "rmse_9km": 0.05, "porosity_viol": 0.0,
                        },
                    }
                ),
                encoding="utf-8",
            )

            out_j = v2_root / "exp00_v2_5fold_comparison.json"
            out_m = v2_root / "exp00_v2_5fold_comparison.md"
            payload = build_v2_comparison_report(
                v2_run_dir=rdir,
                out_json=out_j,
                out_md=out_m,
                baselines_dir=bdir,
                v2_baselines_dir=vbdir,
                legacy_exp00_dir=leg_dir,
                v2_root_dir=v2_root,
                compiled_dir=None,
                downscale_dir=None,
            )
            self.assertIn("legacy_stage1_unet_clean", payload["models"])
            self.assertIn("fold_mean_std", payload["models"]["exp00_v2_pred_cal"])
            self.assertIn("untouched_4fold_mean_std", payload["models"]["exp00_v2_pred_cal"])
            self.assertAlmostEqual(payload["models"]["exp00_v2_theta_phys"]["consistency_9km"]["bias_9km"], -0.005, places=6)
            self.assertEqual(len(payload["ablations_inner_val"]), 1)
            self.assertTrue(payload["gate_b_signoff"]["gate_b_passed"])
            md_txt = out_m.read_text(encoding="utf-8")
            self.assertIn("Untouched 4-Fold", md_txt)
            self.assertIn("Step 4A Clear-Sky vs. Cloud-Filled Per-Fold", md_txt)
            self.assertIn("Fold-0 `inner_val` Ablation Screen", md_txt)

    def test_export_v2_diagnostic_maps_synthetic(self) -> None:
        import torch
        from thesis_sm.modeling.config import ExperimentConfig
        from thesis_sm.modeling.pixel_climatology import build_pixel_climatology
        from thesis_sm.modeling.pixelz_lgbm import FORCING_CHANNELS
        from thesis_sm.modeling.train_v2 import build_v2_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir = root / "Compiled"
            ddir = cdir / "downscale"
            ckpt_dir = root / "Checkpoints"
            cdir.mkdir(parents=True)
            ddir.mkdir(parents=True)
            ckpt_dir.mkdir(parents=True)

            t_len, h, w = 8, 16, 16
            dyn_names = [
                "sm_surface", "dSMAP_1d", "prcp", "prcp_lag1", "API_7d", "API_14d", "API_30d",
                "days_since_rain", "APEI", "VPD", "VPD_3d_mean", "srad", "tmax", "NDVI_smooth",
                "EVI_smooth", "sin_doy", "cos_doy", "lst_imputed_mask",
            ]
            lst_names = list(DEFAULT_LST_4A_NAMES)
            static_names = list(DEFAULT_STEP_4B_STATIC) + ["theta_sat", "water_mask_1km"]
            with (cdir / "metadata.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "n_days": t_len,
                        "grid_shape": [h, w],
                        "dates": [f"2021-05-{d + 1:02d}" for d in range(t_len)],
                        "dynamic_base_names": dyn_names,
                        "lst_recon_4a_names": lst_names,
                        "static_names": static_names,
                    },
                    f,
                )
            with (ddir / "metadata.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "n_days": t_len,
                        "grid_shape": [h, w],
                        "static_channels": list(DEFAULT_STEP_4B_STATIC),
                        "log_static_channels": [],
                        "dSMAP_1d_day0_fill": 0.0,
                    },
                    f,
                )

            valid_mask = np.ones((h, w), dtype=bool)
            valid_mask[0, :2] = False
            np.save(ddir / "valid_land_mask.npy", valid_mask)
            folds = np.zeros((h, w), dtype=np.int8)
            folds[:, 8:] = 1
            np.save(cdir / "spatial_folds.npy", folds)

            rng = np.random.default_rng(7)
            static_arr = rng.uniform(0.5, 2.0, size=(len(static_names), h, w)).astype(np.float32)
            static_arr[static_names.index("theta_sat")] = 0.45
            static_arr[static_names.index("water_mask_1km")] = (~valid_mask).astype(np.float32)
            np.save(cdir / "static_1km.npy", static_arr)

            scalers = {
                f"fold_{f_id}": {n: {"mean": 0.5, "std": 1.0} for n in (list(FORCING_CHANNELS) + list(DEFAULT_STEP_4B_STATIC))}
                for f_id in range(5)
            }
            with (ddir / "scalers.json").open("w", encoding="utf-8") as f:
                json.dump(scalers, f)

            dyn_mm = np.memmap(cdir / "dynamic_base.dat", dtype=np.float32, mode="w+", shape=(t_len, len(dyn_names), h, w))
            for t in range(t_len):
                dyn_mm[t] = 0.2
                dyn_mm[t, dyn_names.index("sm_surface")] = 0.12 + 0.03 * t
                dyn_mm[t, dyn_names.index("prcp")] = 50.0 if t == 2 else 1.0
                dyn_mm[t, dyn_names.index("sin_doy")] = float(np.sin(2.0 * np.pi * (t + 1) / 365.0))
                dyn_mm[t, dyn_names.index("cos_doy")] = float(np.cos(2.0 * np.pi * (t + 1) / 365.0))
            dyn_mm[:, :, ~valid_mask] = np.nan
            dyn_mm.flush()
            del dyn_mm

            lst_mm = np.memmap(cdir / "lst_recon_4a.dat", dtype=np.float32, mode="w+", shape=(t_len, len(lst_names), h, w))
            lst_mm[:] = 290.0
            lst_mm[:, :, ~valid_mask] = np.nan
            lst_mm.flush()
            del lst_mm

            build_pixel_climatology(cdir, ddir, chunk_t=4, log_path=root / "clim.log")
            pd.DataFrame(
                [{"time_idx": 0, "date": "2021-05-01", "row": 4, "col": 4, "fold": 0, "network": "ARM", "station_id": "A1", "sensor": "Hydra", "soil_moisture": 0.2}]
            ).to_parquet(ddir / "ground_station_obs.parquet", index=False)

            exp_cfg = ExperimentConfig()
            exp_cfg.data.compiled_dir = cdir
            exp_cfg.data.downscale_dir = ddir
            exp_cfg.data.n_folds = 2
            exp_cfg.v2.arch = "local_res_attn_unet"
            exp_cfg.v2.unet_channels = (16, 32)
            exp_cfg.v2.use_static_film = True
            exp_cfg.v2.use_spca = True
            exp_cfg.runtime.use_amp = False
            exp_cfg.runtime.use_channels_last = False

            for k in range(2):
                m = build_v2_model(exp_cfg, device=torch.device("cpu"))
                fdir = ckpt_dir / f"cv5_fold_{k}_film_spca"
                fdir.mkdir(parents=True)
                torch.save({"model_state_dict": m.state_dict(), "config": exp_cfg.to_dict()}, fdir / "best.pt")

            out_npz = root / "diagnostic_maps_4regimes.npz"
            meta_out = export_v2_diagnostic_maps(
                exp_cfg=exp_cfg,
                checkpoints_dir=ckpt_dir,
                out_npz=out_npz,
                tag="_film_spca",
                device="cpu",
            )
            self.assertEqual(meta_out["n_folds_loaded"], 2)
            self.assertEqual(meta_out["porosity_violations_mean_map"]["frac_total_violation"], 0.0)
            arrs = np.load(out_npz)
            self.assertEqual(arrs["pred_phys_folds"].shape, (2, 4, h, w))
            self.assertEqual(arrs["pred_phys_mean"].shape, (4, h, w))
            self.assertTrue(np.all(np.isfinite(arrs["pred_phys_mean"][:, valid_mask])))
            self.assertTrue(np.all(np.isnan(arrs["pred_phys_mean"][:, ~valid_mask])))
            # Peak storm day is index 2 (prcp=50.0)
            self.assertEqual(int(arrs["day_indices"][3]), 2)


if __name__ == "__main__":
    unittest.main()
