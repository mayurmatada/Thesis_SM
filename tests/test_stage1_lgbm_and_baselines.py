"""Unit tests for Phase 2 raw SMAP baseline, streaming accumulators, and fold-strict Stage 1 LightGBM."""

from __future__ import annotations

import datetime as dt
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from thesis_sm.cli import main
from thesis_sm.config import DEFAULT_LST_4A_NAMES, DEFAULT_STEP_4B_DYN, DEFAULT_STEP_4B_STATIC
from thesis_sm.eval import (
    Streaming9kmAccumulator,
    StreamingPorosityAccumulator,
    compute_9km_consistency,
    compute_porosity_violations,
    evaluate_raw_smap_baseline,
)
from thesis_sm.modeling.config import load_experiment_config
from thesis_sm.modeling.spatial_ops import aggregate_9km_numpy
from thesis_sm.modeling.stage1_lgbm import (
    FastLGBMPredictor,
    aggregate_9km_training_table,
    resolve_stage1_lgbm_features,
    run_stage1_lgbm,
    train_and_cache_fold_proxy,
    tune_stage1_lgbm_inner,
)


def _build_phase2_synthetic_workspace(
    root: Path,
    n_days: int = 30,
    h: int = 18,
    w: int = 45,
) -> tuple[Path, Path, Path]:
    """Create a synthetic 5-fold 18x45 workspace with 10 valid 9 km blocks (2 per fold)."""
    comp = root / "Compiled"
    ds_dir = comp / "downscale"
    comp.mkdir(parents=True, exist_ok=True)
    ds_dir.mkdir(parents=True, exist_ok=True)

    start = dt.date(2020, 5, 1)
    dates = [(start + dt.timedelta(days=i)).isoformat() for i in range(n_days)]
    dyn_base_names = list(DEFAULT_STEP_4B_DYN) + ["tmin", "swe"]
    lst_names = list(DEFAULT_LST_4A_NAMES)
    static_names = list(DEFAULT_STEP_4B_STATIC) + ["theta_sat", "water_mask_1km"]

    with (comp / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "n_days": n_days,
                "grid_shape": [h, w],
                "dates": dates,
                "dynamic_base_names": dyn_base_names,
                "lst_recon_4a_names": lst_names,
                "static_names": static_names,
            },
            f,
        )

    with (ds_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "n_days": n_days,
                "grid_shape": [h, w],
                "dynamic_channels": list(DEFAULT_STEP_4B_DYN),
                "lst_channels": lst_names,
                "static_channels": list(DEFAULT_STEP_4B_STATIC),
                "log1p_channels": ["prcp", "prcp_lag1", "API_7d", "API_14d", "API_30d", "days_since_rain"],
                "log_static_channels": [],
                "dSMAP_1d_day0_fill": 0.0,
            },
            f,
        )

    valid_mask = np.ones((h, w), dtype=bool)
    valid_mask[:2, :2] = False  # Small water pocket in block (0, 0), still >=50% valid land

    folds = np.zeros((h, w), dtype=np.int8)
    for blk_c in range(5):
        folds[:, blk_c * 9 : (blk_c + 1) * 9] = blk_c
    folds[~valid_mask] = -1
    np.save(comp / "spatial_folds.npy", folds)
    np.save(ds_dir / "valid_land_mask.npy", valid_mask)

    rng = np.random.default_rng(101)
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
    clay_map = (10.0 + 20.0 * xx).astype(np.float32)  # Spans <15, 15-22, >=22
    twi_map = (5.0 + 4.0 * yy - 2.0 * xx).astype(np.float32)

    static_arr = np.full((len(static_names), h, w), 1.0, dtype=np.float32)
    static_arr[static_names.index("clay_0_5")] = clay_map
    static_arr[static_names.index("twi_1km")] = twi_map
    static_arr[static_names.index("theta_sat")] = 0.48
    static_arr[static_names.index("water_mask_1km")] = (~valid_mask).astype(np.float32)
    static_arr[:, ~valid_mask] = np.nan
    np.save(comp / "static_1km.npy", static_arr)

    dyn_mm = np.memmap(comp / "dynamic_base.dat", dtype=np.float32, mode="w+", shape=(n_days, len(dyn_base_names), h, w))
    lst_mm = np.memmap(comp / "lst_recon_4a.dat", dtype=np.float32, mode="w+", shape=(n_days, len(lst_names), h, w))

    sm_idx = dyn_base_names.index("sm_surface")
    dsmap_idx = dyn_base_names.index("dSMAP_1d")
    api7_idx = dyn_base_names.index("API_7d")
    vpd_idx = dyn_base_names.index("VPD")
    imp_idx = lst_names.index("lst_imputed_mask")

    for t in range(n_days):
        base_sm = 0.22 + 0.06 * np.sin(2.0 * np.pi * t / max(1, n_days))
        api7 = np.clip(10.0 * (1.0 + np.sin(2.0 * np.pi * t / max(1, n_days))) + 3.0 * yy, 0.0, 40.0).astype(np.float32)
        vpd = np.clip(1.2 - 0.5 * np.sin(2.0 * np.pi * t / max(1, n_days)) + 0.3 * xx, 0.1, 3.0).astype(np.float32)
        true_1km = np.clip(base_sm + 0.002 * (api7 - 10.0) - 0.015 * (vpd - 1.2) + 0.001 * (clay_map - 20.0), 0.05, 0.44).astype(np.float32)

        dyn_mm[t] = 0.5
        dyn_mm[t, api7_idx] = api7
        dyn_mm[t, vpd_idx] = vpd
        # Block-average true_1km so SMAP resembles 9 km coarse observations
        sm_blk, _ = aggregate_9km_numpy(true_1km, valid_mask, block_size=9, min_valid_frac=0.0)
        sm_coarse = np.repeat(np.repeat(sm_blk, 9, axis=0), 9, axis=1)[:h, :w]
        dyn_mm[t, sm_idx] = sm_coarse
        dyn_mm[t, dsmap_idx] = np.nan if t == 0 else 0.01
        dyn_mm[t, :, ~valid_mask] = np.nan

        lst_mm[t] = 295.0 - 2.0 * np.sin(2.0 * np.pi * t / max(1, n_days))
        lst_mm[t, imp_idx] = float(t % 2)
        lst_mm[t, :, ~valid_mask] = np.nan

    dyn_mm.flush()
    lst_mm.flush()

    # Build ground_station_obs.parquet with at least 2 stations per fold
    nets = ["Mesonet", "ARM", "USCRN", "SOILSCAPE"]
    obs_rows = []
    for k in range(5):
        for s_off, row_pos in enumerate((4, 13)):
            col_pos = k * 9 + 4 + s_off
            st_id = f"ST_{k}_{s_off}"
            net = nets[(k + s_off) % len(nets)]
            for t in range(n_days):
                sm_val = float(dyn_mm[t, sm_idx, row_pos, col_pos] + rng.normal(0.0, 0.015))
                obs_rows.append(
                    {
                        "time_idx": np.int32(t),
                        "date": dt.date.fromisoformat(dates[t]),
                        "row": np.int32(row_pos),
                        "col": np.int32(col_pos),
                        "fold": np.int8(k),
                        "network": net,
                        "station_id": st_id,
                        "sensor": "probe",
                        "soil_moisture": np.float32(np.clip(sm_val, 0.02, 0.46)),
                        "soil_temp_c": np.float32(18.0),
                        "minutes_from_target": np.float32(0.0),
                    }
                )
    del dyn_mm, lst_mm
    pd.DataFrame(obs_rows).to_parquet(ds_dir / "ground_station_obs.parquet", index=False)

    exp_yaml = root / "exp_phase2.yaml"
    cfg_dict = {
        "name": "test_phase2",
        "description": "Synthetic Phase 2 test config",
        "data": {
            "compiled_dir": comp.as_posix(),
            "downscale_dir": ds_dir.as_posix(),
            "proxies_dir": (ds_dir / "proxies").as_posix(),
            "checkpoints_dir": (root / "Checkpoints" / "exp00").as_posix(),
            "outputs_dir": (root / "Outputs" / "exp00").as_posix(),
            "mlflow_db": (root / "Outputs" / "mlflow.db").as_posix(),
            "n_folds": 5,
            "block_size_9km": 9,
            "min_valid_frac_9km": 0.5,
        },
        "stage1_lgbm": {
            "max_depth_grid": [4, 6],
            "min_child_samples_grid": [5, 10],
            "num_leaves_by_depth": {4: 15, 6: 31},
            "n_estimators": 30,
            "learning_rate": 0.08,
            "colsample_bytree": 0.9,
            "subsample": 0.9,
            "subsample_freq": 1,
            "reg_lambda": 1.0,
            "max_train_rows": 5000,
            "proxy_dtype": "float32",
            "n_jobs": 2,
        },
        "stage2_unet": {
            "inner_val_fold": 1,
        },
        "runtime": {
            "seed": 42,
            "progress_log_path": (root / "progress.log").as_posix(),
        },
    }
    exp_yaml.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
    return comp, ds_dir, exp_yaml


class TestStage1LGBMAndBaselines(unittest.TestCase):
    def test_streaming_accumulators_match_exact_batch_functions(self) -> None:
        rng = np.random.default_rng(17)
        t_len, h, w = 10, 20, 29
        valid_mask = np.ones((h, w), dtype=bool)
        valid_mask[:3, :3] = False
        smap = rng.uniform(0.10, 0.40, size=(t_len, h, w)).astype(np.float32)
        pred = np.clip(smap + rng.normal(0.0, 0.03, size=(t_len, h, w)), -0.05, 0.55).astype(np.float32)
        sat = rng.uniform(0.38, 0.48, size=(h, w)).astype(np.float32)
        smap[:, ~valid_mask] = np.nan
        pred[:, ~valid_mask] = np.nan

        exact_9km = compute_9km_consistency(pred, smap, valid_mask, block_size=9, min_valid_frac=0.5)
        exact_por = compute_porosity_violations(pred, sat, valid_mask)

        acc_9 = Streaming9kmAccumulator(block_size=9, min_valid_frac=0.5)
        acc_p = StreamingPorosityAccumulator()
        for t0 in range(0, t_len, 3):
            t1 = min(t_len, t0 + 3)
            acc_9.update(pred[t0:t1], smap[t0:t1], valid_mask)
            acc_p.update(pred[t0:t1], sat, valid_mask)

        s_9km = acc_9.finalize()
        s_por = acc_p.finalize()

        self.assertEqual(s_9km["n_blocks"], exact_9km["n_blocks"])
        for key in ("r2_9km", "rmse_9km", "bias_9km", "pearson_r_9km"):
            self.assertAlmostEqual(float(s_9km[key]), float(exact_9km[key]), places=6)

        self.assertEqual(s_por["n_valid"], exact_por["n_valid"])
        for key in ("frac_below_zero", "frac_above_sat", "frac_total_violation", "max_undershoot", "max_overshoot"):
            self.assertAlmostEqual(float(s_por[key]), float(exact_por[key]), places=6)

    def test_raw_smap_baseline_cli_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, exp_yaml = _build_phase2_synthetic_workspace(root, n_days=16)
            exp_cfg = load_experiment_config(exp_yaml)

            buf = io.StringIO()
            with redirect_stdout(buf):
                main(["eval-smap-baseline", "--config", str(exp_yaml)])
            self.assertIn("Raw SMAP L4 baseline", buf.getvalue())

            metrics_path = exp_cfg.data.baselines_dir / "smap_raw_5fold_metrics.json"
            preds_path = exp_cfg.data.baselines_dir / "smap_raw_station_preds.parquet"
            self.assertTrue(metrics_path.exists())
            self.assertTrue(preds_path.exists())

            report = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(report["overall"]["n"], 160)
            self.assertAlmostEqual(report["consistency_9km"]["r2_9km"], 1.0, places=6)
            self.assertAlmostEqual(report["consistency_9km"]["rmse_9km"], 0.0, places=6)
            self.assertEqual(report["psd1"]["n_stations"], 10)
            self.assertAlmostEqual(report["psd1"]["mean"], 0.0, places=6)
            self.assertIn("by_clay_bin", report)
            self.assertIn("by_lst_imputed", report)
            self.assertEqual(len(report["by_fold"]), 5)

            # Skip branch when already exists and overwrite=False
            r2 = evaluate_raw_smap_baseline(exp_cfg, overwrite=False)
            self.assertEqual(r2["overall"]["n"], 160)

    def test_stage1_lgbm_feature_resolution_and_zero_fold_leakage(self) -> None:
        """Corrupting held-out fold 0 SMAP values MUST produce bit-identical tuning & fold-0 proxy outputs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comp_a, ds_a, yaml_a = _build_phase2_synthetic_workspace(root / "clean", n_days=24)
            comp_b, ds_b, yaml_b = _build_phase2_synthetic_workspace(root / "corrupt", n_days=24)

            with (comp_a / "metadata.json").open("r", encoding="utf-8") as f:
                base_meta = json.load(f)
            with (ds_a / "metadata.json").open("r", encoding="utf-8") as f:
                ds_meta = json.load(f)
            feat_spec = resolve_stage1_lgbm_features(base_meta, ds_meta)
            self.assertEqual(len(feat_spec["feature_names"]), 28)
            self.assertNotIn("sm_surface", feat_spec["feature_names"])
            self.assertNotIn("dSMAP_1d", feat_spec["feature_names"])

            # Corrupt sm_surface on fold 0 blocks (cols 0..8) in workspace B
            dyn_names = list(base_meta["dynamic_base_names"])
            sm_idx = dyn_names.index("sm_surface")
            dyn_b = np.memmap(comp_b / "dynamic_base.dat", dtype=np.float32, mode="r+", shape=(24, len(dyn_names), 18, 45))
            dyn_b[:, sm_idx, :, :9] = 999.0
            dyn_b.flush()
            del dyn_b

            cfg_a = load_experiment_config(yaml_a)
            cfg_b = load_experiment_config(yaml_b)

            Xa, ya, fa, f2da = aggregate_9km_training_table(comp_a, ds_a, feat_spec, n_folds=5, chunk_t=12)
            Xb, yb, fb, f2db = aggregate_9km_training_table(comp_b, ds_b, feat_spec, n_folds=5, chunk_t=12)

            tune_a = tune_stage1_lgbm_inner(Xa, ya, fa, feat_spec["feature_names"], cfg_a.stage1_lgbm, inner_val_fold=1, seed=42, n_jobs=2)
            tune_b = tune_stage1_lgbm_inner(Xb, yb, fb, feat_spec["feature_names"], cfg_b.stage1_lgbm, inner_val_fold=1, seed=42, n_jobs=2)
            self.assertEqual(tune_a["best_params"], tune_b["best_params"])
            cand_a = [{k: v for k, v in c.items() if k != "wall_time_s"} for c in tune_a["candidates"]]
            cand_b = [{k: v for k, v in c.items() if k != "wall_time_s"} for c in tune_b["candidates"]]
            self.assertEqual(cand_a, cand_b)

            train_and_cache_fold_proxy(
                fold=0,
                X_9km=Xa,
                y_9km=ya,
                block_folds=fa,
                block_folds_2d=f2da,
                feat_spec=feat_spec,
                best_params=tune_a["best_params"],
                lgbm_cfg=cfg_a.stage1_lgbm,
                compiled_dir=comp_a,
                downscale_dir=ds_a,
                proxies_dir=cfg_a.data.proxies_dir,
                stage1_lgbm_dir=cfg_a.data.stage1_lgbm_dir,
                chunk_t=12,
                seed=42,
                n_jobs=2,
            )
            train_and_cache_fold_proxy(
                fold=0,
                X_9km=Xb,
                y_9km=yb,
                block_folds=fb,
                block_folds_2d=f2db,
                feat_spec=feat_spec,
                best_params=tune_b["best_params"],
                lgbm_cfg=cfg_b.stage1_lgbm,
                compiled_dir=comp_b,
                downscale_dir=ds_b,
                proxies_dir=cfg_b.data.proxies_dir,
                stage1_lgbm_dir=cfg_b.data.stage1_lgbm_dir,
                chunk_t=12,
                seed=42,
                n_jobs=2,
            )

            delta_a = np.memmap(cfg_a.data.proxies_dir / "lgbm_delta_fold_0.dat", dtype=np.float32, mode="r", shape=(24, 18, 45))
            delta_b = np.memmap(cfg_b.data.proxies_dir / "lgbm_delta_fold_0.dat", dtype=np.float32, mode="r", shape=(24, 18, 45))
            np.testing.assert_array_equal(np.asarray(delta_a), np.asarray(delta_b))
            del delta_a, delta_b

    def test_stage1_lgbm_full_5fold_smoke_and_eval4b_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comp, ds_dir, exp_yaml = _build_phase2_synthetic_workspace(root, n_days=28)
            exp_cfg = load_experiment_config(exp_yaml)
            valid_mask = np.load(ds_dir / "valid_land_mask.npy")

            # Smoke test isolates into _smoke without touching main dirs
            smoke_rep = run_stage1_lgbm(exp_cfg, fold=0, smoke_test=True)
            self.assertTrue((exp_cfg.data.proxies_dir / "_smoke" / "lgbm_delta_fold_0.dat").exists())
            self.assertFalse((exp_cfg.data.proxies_dir / "lgbm_delta_fold_0.dat").exists())
            self.assertLess(smoke_rep["consistency_9km"]["rmse_9km"], 1e-4)

            # Full 5-fold CLI execution
            buf = io.StringIO()
            with redirect_stdout(buf):
                main(["train-stage1-lgbm", "--config", str(exp_yaml), "--n-jobs", "2"])
            self.assertIn("Stage 1 LightGBM", buf.getvalue())

            sdir = exp_cfg.data.stage1_lgbm_dir
            bdir = exp_cfg.data.baselines_dir
            for k in range(5):
                p_path = exp_cfg.data.proxies_dir / f"lgbm_delta_fold_{k}.dat"
                self.assertTrue(p_path.exists())
                mm = np.memmap(p_path, dtype=np.float32, mode="r", shape=(28, 18, 45))
                arr = np.asarray(mm)
                del mm
                self.assertTrue(np.isfinite(arr[:, valid_mask]).all())
                self.assertTrue(np.isnan(arr[:, ~valid_mask]).all())
                self.assertTrue((sdir / f"lgbm_fold_{k}.txt").exists())
                self.assertTrue((sdir / f"preds_fold_{k}.parquet").exists())

            self.assertTrue((sdir / "inner_tuning.json").exists())
            self.assertTrue((sdir / "feature_importances.json").exists())
            self.assertTrue((sdir / "sanity_checks.json").exists())
            self.assertTrue((sdir / "sanity_maps_fold_0.png").exists())
            self.assertTrue((sdir / "run_manifest.json").exists())
            self.assertTrue((bdir / "stage1_lgbm_5fold_metrics.json").exists())
            self.assertTrue((bdir / "stage1_lgbm_station_preds.parquet").exists())

            metrics = json.loads((bdir / "stage1_lgbm_5fold_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["overall"]["n"], 280)
            self.assertLess(metrics["consistency_9km"]["rmse_9km"], 1e-5)
            self.assertGreater(metrics["consistency_9km"]["r2_9km"], 0.9999)

            # Verify eval-4b works seamlessly on stage1_lgbm_dir
            main(["eval-4b", "--run-dir", str(sdir), "--config", str(exp_yaml)])
            eval_rep = json.loads((sdir / "eval_report.json").read_text(encoding="utf-8"))
            self.assertIn("consistency_9km", eval_rep)
            self.assertEqual(eval_rep["overall"]["n"], 280)

    def test_fast_lgbm_predictor_parity_gpu_and_cpu(self) -> None:
        import lightgbm as lgb
        import torch

        rng = np.random.default_rng(123)
        X = rng.normal(size=(1500, 12)).astype(np.float32)
        y = (0.3 * X[:, 0] - 0.2 * np.abs(X[:, 1]) + 0.1 * (X[:, 2] > 0) + rng.normal(0.0, 0.05, size=1500)).astype(
            np.float32
        )
        reg = lgb.LGBMRegressor(
            n_estimators=25,
            max_depth=6,
            num_leaves=31,
            min_child_samples=15,
            learning_rate=0.1,
            random_state=42,
            n_jobs=2,
            verbosity=-1,
        )
        reg.fit(X, y)
        booster = reg.booster_
        X_eval = rng.normal(size=(600, 12)).astype(np.float32)
        ref = booster.predict(X_eval, num_threads=2).astype(np.float32)

        pred_cpu = FastLGBMPredictor(booster, n_features=12, n_jobs=2, use_gpu=False)
        self.assertEqual(pred_cpu.backend, "cpu")
        np.testing.assert_allclose(pred_cpu.predict(X_eval), ref, atol=1e-6)

        pred_auto = FastLGBMPredictor(booster, n_features=12, n_jobs=2, use_gpu=True)
        out_auto = pred_auto.predict(X_eval)
        if torch.cuda.is_available():
            self.assertEqual(pred_auto.backend, "triton_gpu")
        np.testing.assert_allclose(out_auto, ref, atol=1e-5)

        with self.assertRaises(ValueError):
            pred_auto.predict(X_eval[:, :5])
        X_bad = X_eval.copy()
        X_bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            pred_auto.predict(X_bad)


if __name__ == "__main__":
    unittest.main()
