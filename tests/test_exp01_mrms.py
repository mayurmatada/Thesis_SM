"""Unit tests for EXP-01 (NOAA MRMS 1 km QPE sidecar, dataset wiring, diagnostics, and smoke training)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

from thesis_sm.config import DEFAULT_LST_4A_NAMES, DEFAULT_STEP_4B_STATIC, load_config
from thesis_sm.data.mrms_precip import (
    MRMS_CHANNEL_NAMES,
    MRMS_WINDOWS_HOURS,
    build_mrms_feature_cache,
    resolve_mrms_urls,
    verify_mrms_feature_cache,
)
from thesis_sm.eval.diagnostics import (
    build_exp01_ablation_report,
    evaluate_predictions_table,
    tag_rain_regime,
)
from thesis_sm.modeling.config import ExperimentConfig
from thesis_sm.modeling.dataset import (
    PixelZGPUInputPreprocessor,
    PixelZTemporalDataset,
    build_v2_raw_fp16_cache,
)
from thesis_sm.modeling.pixel_climatology import build_pixel_climatology
from thesis_sm.modeling.pixelz_lgbm import FORCING_CHANNELS
from thesis_sm.modeling.train_v2 import run_v2_experiment


def _build_synthetic_workspace(root: Path, n_days: int = 8, h: int = 20, w: int = 20) -> tuple[Path, Path, Path]:
    """Create minimal Compiled, downscale, and MRMS NetCDF fixtures in `root`."""
    cdir = root / "Compiled"
    ddir = cdir / "downscale"
    mrms_dir = root / "MRMS"
    cdir.mkdir(parents=True)
    ddir.mkdir(parents=True)
    mrms_dir.mkdir(parents=True)

    dates = [f"2020-10-{11 + d:02d}" for d in range(n_days)]  # spans 2020-10-14 -> 2020-10-15 switch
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
                "n_days": n_days,
                "grid_shape": [h, w],
                "dates": dates,
                "dynamic_base_names": dyn_names,
                "lst_recon_4a_names": lst_names,
                "static_names": static_names,
            },
            f,
        )
    with (ddir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "n_days": n_days,
                "grid_shape": [h, w],
                "static_channels": list(DEFAULT_STEP_4B_STATIC),
                "log_static_channels": [],
                "dSMAP_1d_day0_fill": 0.0,
            },
            f,
        )

    valid_mask = np.ones((h, w), dtype=bool)
    valid_mask[0, 0] = False
    np.save(ddir / "valid_land_mask.npy", valid_mask)
    folds = np.zeros((h, w), dtype=np.int8)
    folds[:, w // 3 : (2 * w) // 3] = 1
    folds[:, (2 * w) // 3 :] = 2
    np.save(cdir / "spatial_folds.npy", folds)

    rng = np.random.default_rng(42)
    static_arr = rng.uniform(0.5, 2.0, size=(len(static_names), h, w)).astype(np.float32)
    static_arr[static_names.index("theta_sat")] = 0.45
    static_arr[static_names.index("water_mask_1km")] = (~valid_mask).astype(np.float32)
    np.save(cdir / "static_1km.npy", static_arr)

    scalers = {}
    all_names = list(FORCING_CHANNELS) + list(DEFAULT_STEP_4B_STATIC)
    for f_id in range(5):
        scalers[f"fold_{f_id}"] = {n: {"mean": 0.5, "std": 1.0} for n in all_names}
        scalers[f"fold_{f_id}"]["srad"] = {"mean": 225.0, "std": 100.0}
    with (ddir / "scalers.json").open("w", encoding="utf-8") as f:
        json.dump(scalers, f)

    dyn_mm = np.memmap(cdir / "dynamic_base.dat", dtype=np.float32, mode="w+", shape=(n_days, len(dyn_names), h, w))
    dyn_mm[:] = rng.uniform(0.05, 0.40, size=dyn_mm.shape).astype(np.float32)
    dyn_mm[:, dyn_names.index("prcp")] = rng.uniform(0.0, 10.0, size=(n_days, h, w)).astype(np.float32)
    dyn_mm[:, dyn_names.index("srad")] = rng.uniform(100.0, 350.0, size=(n_days, h, w)).astype(np.float32)
    for t in range(n_days):
        dyn_mm[t, dyn_names.index("sin_doy")] = float(np.sin(2.0 * np.pi * (t + 1) / 365.0))
        dyn_mm[t, dyn_names.index("cos_doy")] = float(np.cos(2.0 * np.pi * (t + 1) / 365.0))
    dyn_mm[:, :, ~valid_mask] = np.nan
    dyn_mm.flush()
    del dyn_mm

    lst_mm = np.memmap(cdir / "lst_recon_4a.dat", dtype=np.float32, mode="w+", shape=(n_days, len(lst_names), h, w))
    lst_mm[:] = rng.uniform(275.0, 305.0, size=lst_mm.shape).astype(np.float32)
    lst_mm[:, :, ~valid_mask] = np.nan
    lst_mm.flush()
    del lst_mm

    build_pixel_climatology(cdir, ddir, chunk_t=4, log_path=root / "clim.log")

    # Station observations across fold 0 and fold 1 with multiple sensor families
    rows_obs = []
    stations = [
        ("Mesonet", "ST_F0_M", "CSI229L", 0, 4, 3),
        ("ARM", "ST_F0_A", "HYD", 0, 6, 4),
        ("Mesonet", "ST_F1_M", "CSI229L", 1, 5, 9),
        ("USCRN", "ST_F2_U", "HYD", 2, 8, 16),
    ]
    for t, d_str in enumerate(dates):
        for net, st_id, sens, f_id, r, c in stations:
            rows_obs.append(
                {
                    "time_idx": t,
                    "date": d_str,
                    "network": net,
                    "station_id": st_id,
                    "sensor": sens,
                    "fold": f_id,
                    "row": r,
                    "col": c,
                    "obs": float(rng.uniform(0.12, 0.35)),
                }
            )
    pd.DataFrame(rows_obs).to_parquet(ddir / "ground_station_obs.parquet", index=False)

    # Synthetic yearly MRMS NetCDF with fold-distinct rainfall and a missing sentinel day
    arrays = {}
    tiers = {}
    for win in MRMS_WINDOWS_HOURS:
        arr = np.where(folds[None, :, :] == 0, 2.0, 12.0).astype(np.float32)
        arr = np.broadcast_to(arr, (n_days, h, w)).copy()
        arr[0, :, :] = np.nan  # missing day 0
        arr[1, 2, 2] = -3.0  # negative sentinel converted to NaN by builder
        arrays[f"prcp_{win}h"] = (("time", "y", "x"), arr)
        t_arr = np.ones(n_days, dtype=np.int8)
        t_arr[0] = 0
        tiers[f"source_tier_{win}h"] = (("time",), t_arr)

    ds = xr.Dataset(
        data_vars=arrays | tiers,
        coords={"time": pd.to_datetime(dates), "y": np.arange(h, dtype=np.float64), "x": np.arange(w, dtype=np.float64)},
    )
    ds.to_netcdf(mrms_dir / "mrms_qpe_1km_2020.nc")
    ds.close()
    return cdir, ddir, mrms_dir


class TestExp01Mrms(unittest.TestCase):
    def test_url_resolution_and_v11_v12_switch(self) -> None:
        u_v11 = resolve_mrms_urls("2020-10-14", 6, cutoff_hour=13)
        self.assertEqual(u_v11[0][1], 1)
        self.assertIn("mtarchive.geol.iastate.edu/2020/10/14/mrms/ncep/GaugeCorr_QPE_06H/", u_v11[0][0])
        self.assertTrue(u_v11[0][0].endswith("20201014-130000.grib2.gz"))

        u_v12 = resolve_mrms_urls("2020-10-15", 24, cutoff_hour=13)
        self.assertEqual(u_v12[0][1], 1)
        self.assertIn("noaa-mrms-pds.s3.amazonaws.com/CONUS/MultiSensor_QPE_24H_Pass2_00.00/20201015/", u_v12[0][0])
        self.assertTrue(u_v12[0][0].endswith("20201015-130000.grib2.gz"))

    def test_sidecar_build_missing_sentinels_and_fold_strict_scalers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir, ddir, mrms_dir = _build_synthetic_workspace(root)
            cfg = load_config("configs/oklahoma.yaml")
            cfg.compile.n_folds = 2

            meta = build_mrms_feature_cache(
                cfg,
                compiled_dir=cdir,
                downscale_dir=ddir,
                mrms_dir=mrms_dir,
                progress_log_path=root / "mrms_build.log",
            )
            self.assertEqual(meta["channel_names"], list(MRMS_CHANNEL_NAMES))
            self.assertIn("24h", meta["v11_vs_v12_continuity"])

            sidecar_dir = ddir / "extra_features" / "mrms_precip"
            with (sidecar_dir / "mrms_scalers.json").open("r", encoding="utf-8") as f:
                scalers = json.load(f)

            # fold_0 trains on folds 1 & 2 (all 12.0 mm), fold_1 trains on folds 0 (2.0 mm) & 2 (12.0 mm) -> strictly different scalers!
            self.assertGreater(scalers["fold_0"]["mrms_prcp_24h"]["mean"], scalers["fold_1"]["mrms_prcp_24h"]["mean"])
            self.assertAlmostEqual(scalers["fold_0"]["mrms_prcp_24h"]["mean"], float(np.log1p(12.0)), places=4)
            self.assertLess(scalers["fold_1"]["mrms_prcp_24h"]["mean"], float(np.log1p(12.0)))
            self.assertGreater(scalers["fold_1"]["mrms_prcp_24h"]["mean"], float(np.log1p(2.0)))
            self.assertEqual(scalers["fold_0"]["mrms_valid_24h"], {"mean": 0.0, "std": 1.0})

            rep = verify_mrms_feature_cache(cfg, compiled_dir=cdir, downscale_dir=ddir)
            self.assertTrue(rep["verified"])

    def test_dataset_and_gpu_preprocessor_extra_channels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir, ddir, mrms_dir = _build_synthetic_workspace(root)
            cfg = load_config("configs/oklahoma.yaml")
            cfg.compile.n_folds = 2
            build_mrms_feature_cache(
                cfg, compiled_dir=cdir, downscale_dir=ddir, mrms_dir=mrms_dir, progress_log_path=root / "b.log"
            )
            build_v2_raw_fp16_cache(cdir, ddir, chunk_t=4, log_path=root / "fp16.log")
            sidecar_dir = ddir / "extra_features" / "mrms_precip"

            for chs, expected_c in (
                (("mrms_prcp_6h", "mrms_valid_6h"), 27),
                (MRMS_CHANNEL_NAMES, 31),
            ):
                ds = PixelZTemporalDataset(
                    cdir,
                    ddir,
                    val_fold=1,
                    allowed_folds=(0,),
                    seq_len=1,
                    patch_size=16,
                    extra_feature_dir=sidecar_dir,
                    extra_feature_channels=chs,
                )
                self.assertEqual(ds.n_channels, expected_c)
                pre = PixelZGPUInputPreprocessor(ds, device="cpu", channels_last=False)
                epoch_batches = [
                    b for _, b_iter in ds.iter_buffered_train_patch_batches(epochs=[0], batch_size=2, max_days=4) for b in b_iter
                ]
                self.assertGreater(len(epoch_batches), 0)
                tr_b = pre.transform_train_patch_batch(epoch_batches[0], spatial_augment=True)
                self.assertEqual(tr_b["x_seq"].shape[1], expected_c)
                self.assertTrue(torch.isfinite(tr_b["x_seq"]).all())

                fg_b = next(ds.iter_full_grid_batches(np.array([0, 2]), batch_size=2))
                fg_out = pre.transform_full_grid_batch(fg_b["raw_seq"], day_idx=fg_b["day_idx"])
                self.assertEqual(fg_out["x_seq"].shape, (2, expected_c, 1, 20, 20))
                self.assertTrue(torch.isfinite(fg_out["x_seq"]).all())

    def test_train_v2_smoke_with_extra_channels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir, ddir, mrms_dir = _build_synthetic_workspace(root)
            cfg = load_config("configs/oklahoma.yaml")
            cfg.compile.n_folds = 3
            build_mrms_feature_cache(
                cfg, compiled_dir=cdir, downscale_dir=ddir, mrms_dir=mrms_dir, progress_log_path=root / "b.log"
            )
            build_v2_raw_fp16_cache(cdir, ddir, chunk_t=4, log_path=root / "fp16.log")

            exp_cfg = ExperimentConfig(name="exp01_smoke_test")
            exp_cfg.data.compiled_dir = cdir
            exp_cfg.data.downscale_dir = ddir
            exp_cfg.data.checkpoints_dir = root / "ckpts"
            exp_cfg.data.outputs_dir = root / "outs"
            exp_cfg.data.mlflow_db = root / "mlflow.db"
            exp_cfg.data.n_folds = 3
            exp_cfg.v2.arch = "local_res_attn_unet"
            exp_cfg.v2.in_channels = 31
            exp_cfg.v2.seq_len = 1
            exp_cfg.v2.patch_size = 16
            exp_cfg.v2.unet_channels = (16, 32)
            exp_cfg.v2.use_static_film = True
            exp_cfg.v2.use_spca = True
            exp_cfg.v2.spca_mode = "sensor_family"
            exp_cfg.v2.extra_feature_dir = ddir / "extra_features" / "mrms_precip"
            exp_cfg.v2.extra_feature_channels = MRMS_CHANNEL_NAMES
            exp_cfg.v2.epochs = 1
            exp_cfg.v2.batch_size = 2
            exp_cfg.v2.eval_batch_size = 2
            exp_cfg.v2.inner_val_fold = 1
            exp_cfg.v2.min_pearson_r_9km = 0.0
            exp_cfg.runtime.micro_batch_size = 2
            exp_cfg.runtime.use_amp = False
            exp_cfg.runtime.use_compile = False
            exp_cfg.runtime.use_channels_last = False
            exp_cfg.runtime.progress_log_path = root / "train_prog.log"

            res = run_v2_experiment(
                exp_cfg,
                mode="inner_val",
                fold=0,
                smoke_test=True,
                show_progress=False,
                launch_mlflow_ui=False,
            )
            self.assertTrue(res["completed"])
            self.assertEqual(res["fold"], 0)

    def test_rain_regime_diagnostics_and_exp01_ablation_report(self) -> None:
        df = pd.DataFrame(
            {
                "date": ["2020-10-13", "2020-10-14", "2020-10-15", "2020-10-16"],
                "fold": [0, 0, 1, 1],
                "network": ["Mesonet", "Mesonet", "ARM", "ARM"],
                "station_id": ["S1", "S1", "S2", "S2"],
                "obs": [0.30, 0.25, 0.20, 0.15],
                "pred": [0.29, 0.24, 0.21, 0.16],
                "smap": [0.28, 0.26, 0.22, 0.17],
                "mrms_prcp_6h": [2.0, 0.0, 0.0, 0.0],
                "mrms_prcp_24h": [12.0, 4.0, 0.5, 0.0],
                "mrms_prcp_72h": [15.0, 6.0, 5.0, 0.2],
            }
        )
        regimes = tag_rain_regime(df)
        self.assertEqual(list(regimes), ["active_rain_6h", "recent_rain_24h", "early_drydown_72h", "extended_dry"])

        rep = evaluate_predictions_table(df, pred_col="pred", obs_col="obs", coarse_col="smap")
        self.assertIn("by_rain_regime", rep)
        self.assertIn("by_heavy_rain", rep)
        self.assertIn("by_mrms_era", rep)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_dir = root / "ref"
            cand_dir = root / "exp01" / "mrms_6h"
            ref_dir.mkdir(parents=True)
            cand_dir.mkdir(parents=True)

            ref_rep = {
                "overall": {"ubrmse": 0.070, "bias": 0.005, "r": 0.75, "r2": 0.55},
                "by_fold": {f"fold_{k}": {"ubrmse": 0.070} for k in range(5)},
                "by_network": {"Mesonet": {"ubrmse": 0.070}},
                "station_summary": {"non_soilscape": {"median_r_sq": 0.70}},
            }
            cand_rep = {
                "overall": {"ubrmse": 0.067, "bias": 0.004, "r": 0.78, "r2": 0.59},
                "by_fold": {f"fold_{k}": {"ubrmse": 0.067} for k in range(5)},
                "by_network": {"Mesonet": {"ubrmse": 0.067}},
                "station_summary": {"non_soilscape": {"median_r_sq": 0.73}},
            }
            (ref_dir / "eval_report.json").write_text(json.dumps(ref_rep), encoding="utf-8")
            (cand_dir / "eval_report.json").write_text(json.dumps(cand_rep), encoding="utf-8")

            ab = build_exp01_ablation_report(ref_dir, root / "exp01")
            self.assertIn("mrms_6h", ab["variants"])
            self.assertTrue(ab["variants"]["mrms_6h"]["promotion_gate"]["passed"])
            self.assertTrue((root / "exp01" / "exp01_ablation_report.md").exists())


if __name__ == "__main__":
    unittest.main()
