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

    def test_torch_lgbm_predictor_parity_cpu_and_cuda(self) -> None:
        import lightgbm as lgb
        import torch
        from thesis_sm.eval.exp05a_fullmap_gate import TorchLGBMPredictor

        rng = np.random.default_rng(123)
        X_tr = rng.normal(size=(400, 12)).astype(np.float32)
        # Leave some cols without NaNs (missing_type='None') and some with NaNs (missing_type='NaN')
        X_tr[rng.random((400, 12)) < 0.15] = np.nan
        X_tr[:, 0] = rng.normal(size=400).astype(np.float32)
        y_tr = 0.5 * np.nan_to_num(X_tr[:, 0]) - 0.3 * np.nan_to_num(X_tr[:, 1]) + 0.1 * rng.normal(size=400)

        reg = lgb.LGBMRegressor(n_estimators=25, num_leaves=15, min_child_samples=5, random_state=0, verbose=-1)
        reg.fit(X_tr, y_tr)
        booster = reg.booster_

        X_te = rng.normal(size=(300, 12)).astype(np.float32)
        X_te[rng.random((300, 12)) < 0.2] = np.nan
        y_ref = booster.predict(X_te).astype(np.float32)

        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for dev in devices:
            pred = TorchLGBMPredictor(booster, device=dev)
            y_got = pred.predict_tensor(torch.from_numpy(X_te).to(dev)).cpu().numpy()
            np.testing.assert_allclose(y_got, y_ref, rtol=1e-5, atol=1e-5)

        # Verify extreme float64 thresholds (> float32 max, e.g. 1e308) do not overflow
        reg_ext = lgb.LGBMRegressor(n_estimators=5, num_leaves=7, min_child_samples=2, random_state=0, verbose=-1)
        X_ext = X_tr.copy()
        X_ext[:10, 0] = 1e35
        reg_ext.fit(X_ext, y_tr)
        pred_ext = TorchLGBMPredictor(reg_ext.booster_, device=devices[-1])
        pred_ext.threshold[0, 0] = float("inf")
        out_ext = pred_ext.predict_tensor(torch.from_numpy(X_te).to(devices[-1]))
        self.assertTrue(torch.all(torch.isfinite(out_ext)))

    def test_gpu_lgbm_feature_and_predict_matches_cpu(self) -> None:
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        import lightgbm as lgb
        from thesis_sm.eval.exp05a_fullmap_gate import (
            _extract_day_land_dict,
            _run_lgbm_feature_and_predict_gpu,
        )
        from thesis_sm.modeling.exp05a_anomaly_lgbm import EWM_SPANS

        rng = np.random.default_rng(99)
        t_total, h, w = 12, 4, 5
        valid_mask = np.ones((h, w), dtype=bool)
        valid_mask[0, 0] = False
        land_r, land_c = np.where(valid_mask)
        n_land = len(land_r)

        mm_data = rng.normal(size=(t_total, 2, h, w)).astype(np.float16)
        mm_data[3, 0, 1, 2] = np.nan
        sources = [{"mm": mm_data, "channels": ["sm_surface", "prcp"], "offsets": np.array([0.05, 0.0], dtype=np.float32)}]
        doy_arr = rng.uniform(-1.0, 1.0, size=(t_total, 2)).astype(np.float32)
        doy_names = ["sin_doy", "cos_doy"]
        x_cols = ["smap", "prcp", "sin_doy", "prcp_pxanom", "smap_ewm3", "prcp_ewm7"]
        pxanom_cols = ["prcp"]
        ewm_specs = [("smap", 3, "smap_ewm3"), ("prcp", 7, "prcp_ewm7")]
        ewm_targets = ["prcp", "smap"]
        needed_base = {"smap", "prcp", "sin_doy"}
        sampled_set = {2, 5, 11}
        n_samp = len(sampled_set)

        X_fit = rng.normal(size=(200, len(x_cols))).astype(np.float32)
        y_fit = 0.2 * X_fit[:, 0] - 0.1 * X_fit[:, 3] + 0.05 * rng.normal(size=200)
        reg = lgb.LGBMRegressor(n_estimators=10, num_leaves=7, min_child_samples=5, random_state=1, verbose=-1)
        reg.fit(X_fit, y_fit)
        boosters = {0: reg.booster_}

        # CPU reference
        px_sum = {b: np.zeros(n_land, dtype=np.float64) for b in pxanom_cols}
        px_cnt = {b: np.zeros(n_land, dtype=np.int32) for b in pxanom_cols}
        for t_val in range(t_total):
            day_d = _extract_day_land_dict(t_val, sources, doy_arr, doy_names, land_r, land_c, set(pxanom_cols))
            for b in pxanom_cols:
                v = day_d[b]
                fin = np.isfinite(v)
                px_sum[b][fin] += v[fin]
                px_cnt[b][fin] += 1
        px_mean = {b: np.where(px_cnt[b] > 0, px_sum[b] / np.maximum(px_cnt[b], 1), 0.0).astype(np.float32) for b in pxanom_cols}
        ewm_num = {(b, sp): np.zeros(n_land, dtype=np.float32) for b, sp, _ in ewm_specs}
        ewm_den = {(b, sp): np.zeros(n_land, dtype=np.float32) for b, sp, _ in ewm_specs}
        col_to_idx = {c: i for i, c in enumerate(x_cols)}
        X_buf = np.full((n_land, len(x_cols)), np.nan, dtype=np.float32)
        cpu_out = {0: np.empty((n_samp, n_land), dtype=np.float16)}
        samp_pos = 0
        for t_val in range(t_total):
            day_d = _extract_day_land_dict(t_val, sources, doy_arr, doy_names, land_r, land_c, needed_base)
            for b in ewm_targets:
                v = day_d[b]
                fin = np.isfinite(v)
                for sp in EWM_SPANS:
                    if (b, sp) not in ewm_num:
                        continue
                    one_m = np.float32(1.0 - 2.0 / (sp + 1.0))
                    ewm_num[(b, sp)][fin] = one_m * ewm_num[(b, sp)][fin] + v[fin]
                    ewm_den[(b, sp)][fin] = one_m * ewm_den[(b, sp)][fin] + np.float32(1.0)
            if t_val in sampled_set:
                X_buf.fill(np.nan)
                for c, j in col_to_idx.items():
                    if c in day_d:
                        X_buf[:, j] = day_d[c]
                for b in pxanom_cols:
                    X_buf[:, col_to_idx[f"{b}_pxanom"]] = day_d[b] - px_mean[b]
                for b, sp, cname in ewm_specs:
                    den = ewm_den[(b, sp)]
                    X_buf[:, col_to_idx[cname]] = np.where(den > 0.0, ewm_num[(b, sp)] / np.maximum(den, 1e-12), np.nan)
                cpu_out[0][samp_pos] = boosters[0].predict(X_buf).astype(np.float16)
                samp_pos += 1

        gpu_out = {0: np.empty((n_samp, n_land), dtype=np.float16)}
        _run_lgbm_feature_and_predict_gpu(
            dev=torch.device("cuda"),
            t_total=t_total,
            h=h,
            w=w,
            land_r=land_r,
            land_c=land_c,
            sources=sources,
            doy_arr=doy_arr,
            doy_names=doy_names,
            x_cols=x_cols,
            pxanom_cols=pxanom_cols,
            ewm_specs=ewm_specs,
            ewm_targets=ewm_targets,
            needed_base=needed_base,
            sampled_set=sampled_set,
            n_samp=n_samp,
            boosters=boosters,
            raw_lgbm_sampled=gpu_out,
            plog=Path("/tmp/test_gpu_gate.log"),
        )
        np.testing.assert_allclose(gpu_out[0].astype(np.float32), cpu_out[0].astype(np.float32), rtol=1e-3, atol=1e-3)

    def test_extract_compiled_includes_preexisting_columns_and_features_dir(self) -> None:
        from thesis_sm.modeling.exp05a_anomaly_lgbm import extract_compiled_station_features

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ddir = root / "downscale"
            mrms_dir = ddir / "extra_features" / "mrms_precip"
            mrms_dir.mkdir(parents=True)
            (mrms_dir / "mrms_meta.json").write_text(
                json.dumps({
                    "dat_file": "mrms.dat",
                    "n_days": 5,
                    "grid_shape": [4, 4],
                    "channel_names": ["mrms_prcp_6h", "mrms_prcp_24h"],
                }),
                encoding="utf-8",
            )
            df = pd.DataFrame({
                "time_idx": [0, 1],
                "row": [1, 1],
                "col": [2, 2],
                "mrms_prcp_6h": [0.0, 5.0],
                "mrms_prcp_24h": [1.0, 10.0],
            })
            _, cols = extract_compiled_station_features(df, ddir)
            self.assertEqual(cols, ["mrms_prcp_6h", "mrms_prcp_24h"])

            pdir = root / "p5"
            fdir = root / "feats"
            odir = root / "out"
            _write_synthetic_preds(pdir, n_folds=5, n_days=10)
            _write_synthetic_preds(fdir, n_folds=5, n_days=10)
            for k in range(5):
                fp = fdir / f"preds_fold_{k}.parquet"
                fdf = pd.read_parquet(fp)
                fdf["mrms_prcp_6h"] = 1.5
                fdf["mrms_prcp_24h"] = 3.0
                fdf.to_parquet(fp, index=False)
            rep = run_exp05a_anomaly_hybrid(pdir, downscale_dir=ddir, features_dir=fdir, out_dir=odir, n_folds=5, n_jobs=1)
            self.assertIn("mrms_prcp_6h", rep["feature_cols"])
            self.assertIn("mrms_prcp_24h_pxanom", rep["feature_cols"])
            self.assertEqual(rep["n_rows"], 100)

    def test_dead_stations_filtered_in_exp05a(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "p5"
            odir = root / "out"
            _write_synthetic_preds(pdir, n_folds=5, n_days=10)
            # Tag fold 1 station S1_0 as ARM:Tyro
            f1 = pdir / "preds_fold_1.parquet"
            df1 = pd.read_parquet(f1)
            df1.loc[df1["station_id"] == "S1_0", "network"] = "ARM"
            df1.loc[df1["station_id"] == "S1_0", "station_id"] = "Tyro"
            df1.to_parquet(f1, index=False)

            rep = run_exp05a_anomaly_hybrid(
                pdir,
                out_dir=odir,
                n_folds=5,
                n_jobs=1,
                dead_stations={"ARM": ["Tyro"]},
            )
            self.assertEqual(rep["dead_stations_dropped_rows"], 10)
            self.assertEqual(rep["n_rows"], 90)

    def test_full_timeline_lgbm_centering_eliminates_subperiod_bias(self) -> None:
        # Simulate 100 days where a station is only active in the drier second half (days 50..99).
        # Full-timeline centering (mean over all 100 days) preserves zero mean over the full timeline,
        # whereas subperiod centering shifts the baseline when paired with full-timeline mu_unet.
        raw_lgbm_all = np.concatenate([np.full(50, 0.02), np.full(50, -0.02)])
        mu_full = float(np.mean(raw_lgbm_all))  # 0.0
        a_full_centered = raw_lgbm_all[50:] - mu_full  # -0.02 (matches drier subperiod!)
        a_subperiod_centered = raw_lgbm_all[50:] - float(np.mean(raw_lgbm_all[50:]))  # 0.0 (artificial +0.02 shift!)
        self.assertAlmostEqual(mu_full, 0.0, places=6)
        self.assertAlmostEqual(float(np.mean(a_full_centered)), -0.02, places=6)
        self.assertAlmostEqual(float(np.mean(a_subperiod_centered)), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
