"""Tests for timestamp audit, downscale dataset preparation/verification, and live progress tracking."""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import rasterio
from pydantic import ValidationError
from pyproj import Transformer

from thesis_sm.cli import build_parser
from thesis_sm.config import (
    DEFAULT_LST_4A_NAMES,
    DEFAULT_STEP_4B_DYN,
    DEFAULT_STEP_4B_STATIC,
    PipelineConfig,
    TimeConfig,
    load_config,
)
from thesis_sm.data.audit import audit_smap_timestamps, audit_timestamps
from thesis_sm.data.downscale_dataset import (
    _discover_ismn_networks_in_bbox,
    load_aligned_ground_obs,
    prepare_downscale_dataset,
    verify_downscale_dataset,
)
from thesis_sm.grid import MasterGrid
from thesis_sm.progress import ProgressTracker

REPO_ROOT = Path(__file__).resolve().parents[1]

DYN_BASE_NAMES: list[str] = [
    "sm_surface",
    "dSMAP_1d",
    "prcp",
    "prcp_lag1",
    "API_7d",
    "API_14d",
    "API_30d",
    "days_since_rain",
    "APEI",
    "VPD",
    "VPD_3d_mean",
    "srad",
    "tmax",
    "tmin",
    "swe",
    "NDVI",
    "EVI",
    "NDVI_smooth",
    "EVI_smooth",
    "LST_Day_1km",
    "LST_Night_1km",
    "lst_imputed_mask",
    "skin_temperature",
    "snow_cover",
    "sin_doy",
    "cos_doy",
]

STATIC_NAMES: list[str] = [
    "dem_1km",
    "slope_1km",
    "slope_std_1km",
    "twi_1km",
    "sand_0_5",
    "clay_0_5",
    "bd_0_5",
    "ksat_0_5",
    "theta_sat",
    "water_mask_1km",
]


def _pixel_lonlat(grid: MasterGrid, row: int, col: int) -> tuple[float, float]:
    tr = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(float(grid.x_coords[col]), float(grid.y_coords[row]))
    return float(lon), float(lat)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_smap_tif(path: Path, grid: MasterGrid, band_descs: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prof = grid.profile(count=len(band_descs))
    with rasterio.open(path, "w", **prof) as dst:
        for i, desc in enumerate(band_descs, start=1):
            dst.write(np.full((grid.height, grid.width), 0.25, dtype=np.float32), i)
            dst.set_band_description(i, desc)


def _make_downscale_cfg(tmp_path: Path, start_date: str = "2020-06-01", end_date: str = "2020-06-04") -> PipelineConfig:
    return PipelineConfig.model_validate(
        {
            "data_root": str(tmp_path / "Data"),
            "outputs_root": str(tmp_path / "Outputs"),
            "checkpoints_root": str(tmp_path / "Checkpoints"),
            "region": {
                "name": "DownscaleTest",
                "bbox": [-97.10, 36.00, -97.00, 36.10],
                "crs": "EPSG:32614",
                "resolution_m": 1000.0,
                "grid_shape": [10, 10],
            },
            "time": {
                "start_date": start_date,
                "end_date": end_date,
                "target_utc_time": "13:30",
                "overpass_window_utc": ["12:00", "15:00"],
                "ismn_match_policy": "window_mean",
                "nearest_max_offset_min": 90,
            },
            "ground": {
                "primary_networks": ["ARM", "USCRN", "SOILSCAPE", "Mesonet"],
                "cosmos_networks": [],
                "excluded_networks": ["PBO_H2O", "COSMOS"],
                "dead_stations": {"SOILSCAPE": ["node104"]},
                "surface_max_depth_from_m": 0.05,
                "surface_max_depth_to_m": 0.10,
                "frozen_temp_thresh_c": 1.5,
                "sm_valid_range": [0.0, 0.70],
                "extra_holdouts": [
                    {
                        "name": "mesonet",
                        "kind": "oklahoma_mesonet",
                        "derived_parquet": str(tmp_path / "Data" / "DownscaleTest" / "Ground_SM" / "mesonet_soil_moisture_derived.parquet"),
                        "dataset_role": "primary_train_eval",
                        "optional": False,
                    }
                ],
            },
            "compile": {
                "block_size_km": 2,
                "n_folds": 5,
                "fold_seed": 42,
                "chunk_t": 2,
                "log1p_channels": ["prcp", "prcp_lag1", "API_7d", "API_14d", "API_30d", "days_since_rain"],
                "log_static_channels": [],
                "step_4b_dyn": list(DEFAULT_STEP_4B_DYN),
                "step_4b_static": list(DEFAULT_STEP_4B_STATIC),
                "lst_4a_names": list(DEFAULT_LST_4A_NAMES),
            },
        }
    )


def _populate_synthetic_compiled_and_ground(
    cfg: PipelineConfig,
    *,
    fold0_outlier: bool = False,
) -> tuple[MasterGrid, np.ndarray, list[str], dict[str, str]]:
    """Create a complete synthetic base Compiled/ + Ground_SM/ workspace."""
    grid = MasterGrid.from_config(cfg)
    cfg.static_dir.mkdir(parents=True, exist_ok=True)
    cfg.compiled_dir.mkdir(parents=True, exist_ok=True)
    cfg.ground_dir.mkdir(parents=True, exist_ok=True)
    grid.save_master_tif(cfg.static_dir / "master_grid.tif")

    h, w = grid.height, grid.width
    dates = pd.date_range(cfg.time.start_date, cfg.time.end_date, freq="D")
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    t_len = len(date_strs)

    rows_g, cols_g = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    blk_id = (rows_g // 2) * 10 + (cols_g // 2)
    folds = (blk_id % 5).astype(np.int8)
    water = np.zeros((h, w), dtype=bool)
    water[0, 0] = True
    folds[water] = -1
    np.save(cfg.compiled_dir / "spatial_folds.npy", folds)

    static = np.zeros((len(STATIC_NAMES), h, w), dtype=np.float32)
    static_defaults = {
        "dem_1km": 300.0,
        "slope_1km": 2.0,
        "slope_std_1km": 0.5,
        "twi_1km": 8.0,
        "sand_0_5": 35.0,
        "clay_0_5": 20.0,
        "bd_0_5": 1.35,
        "ksat_0_5": -1.25,
        "theta_sat": 1.0 - (1.35 / 2.65),
        "water_mask_1km": 0.0,
    }
    for i, nm in enumerate(STATIC_NAMES):
        static[i] = static_defaults[nm]
    static[STATIC_NAMES.index("water_mask_1km"), water] = 1.0
    static[:9, water] = np.nan
    static[STATIC_NAMES.index("dem_1km"), 0, 9] = np.nan

    if fold0_outlier:
        f0 = folds == 0
        static[STATIC_NAMES.index("dem_1km"), f0] = 50000.0
    np.save(cfg.compiled_dir / "static_1km.npy", static)

    dyn_mm = np.memmap(
        cfg.compiled_dir / "dynamic_base.dat",
        dtype=np.float32,
        mode="w+",
        shape=(t_len, len(DYN_BASE_NAMES), h, w),
    )
    for i, nm in enumerate(DYN_BASE_NAMES):
        if nm in ("swe", "snow_cover", "lst_imputed_mask"):
            dyn_mm[:, i] = 0.0
        elif nm == "skin_temperature":
            dyn_mm[:, i] = 290.0
        elif nm == "sm_surface":
            dyn_mm[:, i] = 0.25
        elif nm == "dSMAP_1d":
            dyn_mm[:, i] = 0.01
        elif nm == "prcp":
            dyn_mm[:, i] = 2.0
        elif nm in ("NDVI_smooth", "EVI_smooth"):
            dyn_mm[:, i] = 0.45
        else:
            dyn_mm[:, i] = 1.0
    dyn_mm[0, DYN_BASE_NAMES.index("dSMAP_1d")] = np.nan
    dyn_mm[2, DYN_BASE_NAMES.index("swe"), 5, 5] = 4.0
    dyn_mm[3, DYN_BASE_NAMES.index("skin_temperature"), 7, 7] = 272.0
    if fold0_outlier:
        dyn_mm[:, DYN_BASE_NAMES.index("tmax"), folds == 0] = 9000.0
    dyn_mm.flush()
    del dyn_mm

    lst_mm = np.memmap(
        cfg.compiled_dir / "lst_recon_4a.dat",
        dtype=np.float32,
        mode="w+",
        shape=(t_len, len(DEFAULT_LST_4A_NAMES), h, w),
    )
    lst_mm[:, 0] = 298.0
    lst_mm[:, 1] = 284.0
    lst_mm[:, 2] = 14.0
    lst_mm[:, 3] = 0.2
    lst_mm[:, 4] = 0.0
    lst_mm[:, :, water] = np.nan
    lst_mm.flush()
    del lst_mm

    g_leg = np.memmap(cfg.compiled_dir / "ground_ismn_train.dat", dtype=np.float32, mode="w+", shape=(t_len, h, w))
    g_leg[:] = np.nan
    g_leg[0, 5, 5] = 0.21
    g_leg.flush()
    del g_leg

    (cfg.compiled_dir / "scalers_4a.json").write_text('{"fold_0": {"skin_temperature": {"mean": 290.0, "std": 1.0}}}', encoding="utf-8")
    (cfg.compiled_dir / "scalers_4b.json").write_text('{"fold_0": {"ksat_0_5": {"mean": -13.8, "std": 0.1}}}', encoding="utf-8")

    meta = {
        "start_date": cfg.time.start_date,
        "end_date": cfg.time.end_date,
        "n_days": t_len,
        "grid_shape": [h, w],
        "crs": grid.crs,
        "transform": list(grid.transform)[:6],
        "dates": date_strs,
        "static_names": STATIC_NAMES,
        "dynamic_base_names": DYN_BASE_NAMES,
        "lst_recon_4a_names": list(DEFAULT_LST_4A_NAMES),
        "step_4b_dyn": list(DEFAULT_STEP_4B_DYN),
        "step_4b_lst_4a": list(DEFAULT_LST_4A_NAMES),
        "step_4b_static": list(DEFAULT_STEP_4B_STATIC),
        "log1p_channels": ["prcp"],
        "log_static_channels": [],
    }
    (cfg.compiled_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    lon_55, lat_55 = _pixel_lonlat(grid, 5, 5)
    lon_33, lat_33 = _pixel_lonlat(grid, 3, 3)
    lon_77, lat_77 = _pixel_lonlat(grid, 7, 7)
    lon_w, lat_w = _pixel_lonlat(grid, 0, 0)
    lon_b, lat_b = _pixel_lonlat(grid, 0, 9)

    ismn_rows = [
        (1, "ARM", "S1", lat_55, lon_55, 0.05, 0.05, "Hydraprobe", "sm", "Soil moisture", "2020-06-01T12:00:00Z", 0.15, "G"),
        (1, "ARM", "S1", lat_55, lon_55, 0.05, 0.05, "Hydraprobe", "sm", "Soil moisture", "2020-06-01T13:00:00Z", 0.25, "G"),
        (2, "ARM", "S1", lat_55, lon_55, 0.05, 0.05, "Hydraprobe", "sm", "Soil moisture", "2020-06-01T14:00:00Z", 0.40, "G"),
        (1, "ARM", "S1", lat_55, lon_55, 0.05, 0.05, "Hydraprobe", "sm", "Soil moisture", "2020-06-02T13:00:00Z", 0.22, "G"),
        (1, "ARM", "S1", lat_55, lon_55, 0.05, 0.05, "Hydraprobe", "ts", "Soil temperature", "2020-06-02T13:00:00Z", 1.0, "G"),
        (1, "ARM", "S1", lat_55, lon_55, 0.50, 0.50, "Hydraprobe", "ts", "Soil temperature", "2020-06-02T13:00:00Z", 15.0, "G"),
        (1, "ARM", "S1", lat_55, lon_55, 0.05, 0.05, "Hydraprobe", "sm", "Soil moisture", "2020-06-03T13:00:00Z", 0.25, "G"),
        (3, "USCRN", "U1", lat_55, lon_55, 0.05, 0.05, "Stevens", "sm", "Soil moisture", "2020-06-01T13:00:00Z", 0.20, "G"),
        (4, "SOILSCAPE", "node101", lat_33, lon_33, 0.04, 0.04, "Meter-EC5", "sm", "Soil moisture", "2020-06-01T14:00:00Z", 0.18, "G"),
        (5, "SOILSCAPE", "node104", lat_33, lon_33, 0.04, 0.04, "Meter-EC5", "sm", "Soil moisture", "2020-06-01T14:00:00Z", 0.35, "G"),
        (6, "PBO_H2O", "P1", lat_33, lon_33, 0.05, 0.05, "GPS", "sm", "Soil moisture", "2020-06-01T12:00:00Z", 0.31, "G"),
        (7, "COSMOS", "C1", lat_33, lon_33, 0.0, 0.25, "CRP", "sm", "Soil moisture", "2020-06-01T13:00:00Z", 0.29, "G"),
        (8, "ARM", "SWAT", lat_w, lon_w, 0.05, 0.05, "Hydraprobe", "sm", "Soil moisture", "2020-06-01T13:00:00Z", 0.45, "G"),
        (9, "ARM", "SBORD", lat_b, lon_b, 0.05, 0.05, "Hydraprobe", "sm", "Soil moisture", "2020-06-01T13:00:00Z", 0.26, "G"),
    ]
    ismn_df = pd.DataFrame(
        ismn_rows,
        columns=[
            "file_id", "network", "station", "latitude", "longitude",
            "depth_from_m", "depth_to_m", "sensor", "variable_code", "variable",
            "timestamp", "value", "ismn_flag",
        ],
    )
    ismn_df["timestamp"] = pd.to_datetime(ismn_df["timestamp"], utc=True)
    ismn_df["elevation_m"] = np.float32(300.0)
    ismn_df["provider_flag"] = "M"
    ismn_df["gap_before"] = False
    ismn_df.to_parquet(cfg.ismn_parquet, index=False)

    meso_rows = [
        {"DATE": dt.date(2020, 6, 1), "TIME": "12:30", "STID": "ACME", "NLAT": lat_77, "ELON": lon_77, "VWC_05": np.float32(0.24), "TS05": np.float32(15.0), "SM_QA_PASS_05": True},
        {"DATE": dt.date(2020, 6, 2), "TIME": "12:30", "STID": "ACME", "NLAT": lat_77, "ELON": lon_77, "VWC_05": np.float32(0.22), "TS05": np.float32(1.3), "SM_QA_PASS_05": True},
        {"DATE": dt.date(2020, 6, 3), "TIME": "12:30", "STID": "ACME", "NLAT": lat_77, "ELON": lon_77, "VWC_05": np.float32(0.26), "TS05": np.float32(np.nan), "SM_QA_PASS_05": True},
        {"DATE": dt.date(2020, 6, 4), "TIME": "12:30", "STID": "ACME", "NLAT": lat_77, "ELON": lon_77, "VWC_05": np.float32(0.21), "TS05": np.float32(np.nan), "SM_QA_PASS_05": True},
    ]
    pd.DataFrame(meso_rows).to_parquet(cfg.ground_dir / "mesonet_soil_moisture_derived.parquet", index=False)

    legacy_hashes = {
        fn: _sha256(cfg.compiled_dir / fn)
        for fn in (
            "dynamic_base.dat",
            "lst_recon_4a.dat",
            "static_1km.npy",
            "spatial_folds.npy",
            "scalers_4a.json",
            "scalers_4b.json",
            "ground_ismn_train.dat",
            "metadata.json",
        )
    }
    return grid, folds, date_strs, legacy_hashes


class TestProgressTracker(unittest.TestCase):
    def test_progress_tracker_lifecycle_updates_json_and_suppresses_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            status_path = Path(tmp) / "progress" / "job.json"
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            observed_mid: dict | None = None

            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                with ProgressTracker(
                    "demo_job", n_stages=2, status_path=status_path, show_progress=False, write_interval_s=0.0
                ) as tracker:
                    tracker.stage(1, "Scanning", total=3)
                    items = ["ch_a", "ch_b", "ch_c"]
                    for idx, item in enumerate(tracker.iter(items, desc="Scan", item_label=lambda s: s)):
                        if idx == 1:
                            observed_mid = json.loads(status_path.read_text(encoding="utf-8"))
                    tracker.stage(2, "Finalizing")
                    tracker.finish("All done")

            self.assertEqual(out_buf.getvalue(), "")
            self.assertEqual(err_buf.getvalue(), "")
            self.assertIsNotNone(observed_mid)
            self.assertEqual(observed_mid["status"], "running")  # type: ignore[index]
            self.assertEqual(observed_mid["current"], 2)  # type: ignore[index]
            self.assertEqual(observed_mid["total"], 3)  # type: ignore[index]
            self.assertEqual(observed_mid["item"], "ch_b")  # type: ignore[index]

            final_data = json.loads(status_path.read_text(encoding="utf-8"))
            self.assertEqual(final_data["task"], "demo_job")
            self.assertEqual(final_data["status"], "done")
            self.assertEqual(final_data["pct"], 100.0)
            self.assertEqual(final_data["message"], "All done")
            self.assertGreaterEqual(final_data["elapsed_s"], 0.0)

    def test_progress_tracker_records_failure_on_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            status_path = Path(tmp) / "progress" / "fail.json"
            with self.assertRaises(RuntimeError):
                with ProgressTracker("fail_job", n_stages=1, status_path=status_path, show_progress=False) as tracker:
                    tracker.stage(1, "Step one")
                    raise RuntimeError("boom")

            data = json.loads(status_path.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "failed")
            self.assertIn("RuntimeError: boom", data["error"])


class TestAuditTimestamps(unittest.TestCase):
    def test_smap_timestamp_audit_detects_exact_1330_and_anomalies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_downscale_cfg(Path(tmp), start_date="2020-06-01", end_date="2020-06-04")
            grid = MasterGrid.from_config(cfg)
            tif_path = cfg.raw_sat_dir / "SMAP_L4_smap_l4_2020.tif"

            _write_smap_tif(
                tif_path,
                grid,
                [
                    "20200601_1330_sm_surface",
                    "20200602_1330_sm_surface",
                    "20200603_1330_sm_surface",
                    "20200604_1330_sm_surface",
                ],
            )
            res_ok = audit_smap_timestamps(cfg)
            self.assertEqual(res_ok["utc_time_counts"], {"13:30": 4})
            self.assertEqual(res_ok["verified_target_utc_time"], "13:30")
            self.assertEqual(res_ok["verified_overpass_window_utc"], ["12:00", "15:00"])
            self.assertEqual(res_ok["missing_days_count"], 0)
            self.assertEqual(res_ok["multi_frame_days_count"], 0)

            _write_smap_tif(
                tif_path,
                grid,
                [
                    "20200601_1330_sm_surface",
                    "20200603_1330_sm_surface",
                    "20200603_1630_sm_surface",
                    "20200604_1330_sm_surface",
                ],
            )
            res_anom = audit_smap_timestamps(cfg)
            self.assertEqual(res_anom["missing_days"], ["2020-06-02"])
            self.assertEqual(res_anom["multi_frame_days"], {"2020-06-03": 2})

    def test_audit_timestamps_compares_policies_and_excludes_cosmos_pbo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_downscale_cfg(Path(tmp))
            grid, _, _, _ = _populate_synthetic_compiled_and_ground(cfg)
            _write_smap_tif(
                cfg.raw_sat_dir / "SMAP_L4_smap_l4_2020.tif",
                grid,
                [
                    "20200601_1330_sm_surface",
                    "20200602_1330_sm_surface",
                    "20200603_1330_sm_surface",
                    "20200604_1330_sm_surface",
                ],
            )
            out_json = cfg.outputs_root / "downscale" / "timestamp_audit.json"
            with redirect_stdout(io.StringIO()):
                report = audit_timestamps(cfg, output_json=out_json, show_progress=False)

            self.assertTrue(out_json.exists())
            self.assertTrue(out_json.with_suffix(".md").exists())
            self.assertTrue((cfg.outputs_root / "progress" / "audit_timestamps.json").exists())
            self.assertEqual(report["smap_timestamps"]["verified_target_utc_time"], "13:30")

            wmean = report["policies"]["window_mean"]
            near = report["policies"]["nearest"]
            self.assertEqual(wmean["by_network"]["ARM"]["station_days"], 1)
            self.assertEqual(wmean["by_network"]["USCRN"]["station_days"], 1)
            self.assertEqual(wmean["by_network"]["SOILSCAPE"]["station_days"], 1)
            self.assertEqual(wmean["by_network"]["Mesonet"]["station_days"], 2)
            self.assertEqual(near["by_network"]["Mesonet"]["station_days"], 2)
            self.assertEqual(near["by_network"]["USCRN"]["time_offset_min"]["p50"], -30.0)


class TestPrepareAndVerifyDownscale(unittest.TestCase):
    def test_prepare_downscale_pooling_scalers_base_protection_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_downscale_cfg(Path(tmp))
            _, _, _, legacy_hashes = _populate_synthetic_compiled_and_ground(cfg, fold0_outlier=True)

            with redirect_stdout(io.StringIO()):
                meta_ds = prepare_downscale_dataset(cfg, overwrite=True, show_progress=False)
                ver = verify_downscale_dataset(cfg, show_progress=False)

            for fn, expected_hash in legacy_hashes.items():
                self.assertEqual(_sha256(cfg.compiled_dir / fn), expected_hash, f"Base file {fn} was altered!")

            prep_prog = json.loads((cfg.outputs_root / "progress" / "prepare_downscale.json").read_text(encoding="utf-8"))
            ver_prog = json.loads((cfg.outputs_root / "progress" / "verify_downscale.json").read_text(encoding="utf-8"))
            self.assertEqual(prep_prog["status"], "done")
            self.assertEqual(ver_prog["status"], "done")

            obs = pl.read_parquet(cfg.downscale_dir / "ground_station_obs.parquet")
            self.assertEqual(set(obs["network"].unique().to_list()), {"ARM", "USCRN", "SOILSCAPE", "Mesonet"})
            self.assertEqual(obs.height, 5)

            arm_sm = float(obs.filter(pl.col("network") == "ARM")["soil_moisture"][0])
            self.assertAlmostEqual(arm_sm, 0.30, places=5)

            g_mm = np.memmap(cfg.downscale_dir / "ground_train.dat", dtype=np.float32, mode="r", shape=(4, 10, 10))
            self.assertAlmostEqual(float(g_mm[0, 5, 5]), 0.25, places=5)
            self.assertTrue(np.isnan(g_mm[1, 5, 5]))
            self.assertTrue(np.isnan(g_mm[2, 5, 5]))
            self.assertAlmostEqual(float(g_mm[0, 7, 7]), 0.24, places=5)
            self.assertTrue(np.isnan(g_mm[1, 7, 7]))
            self.assertAlmostEqual(float(g_mm[2, 7, 7]), 0.26, places=5)
            self.assertTrue(np.isnan(g_mm[3, 7, 7]))
            self.assertTrue(np.isnan(g_mm[0, 0, 0]))
            self.assertTrue(np.isnan(g_mm[0, 0, 9]))
            del g_mm

            scalers = json.loads((cfg.downscale_dir / "scalers.json").read_text(encoding="utf-8"))
            self.assertEqual(len(scalers["fold_0"]), 30)
            self.assertAlmostEqual(scalers["fold_0"]["tmax"]["mean"], 1.0, places=4)
            self.assertAlmostEqual(scalers["fold_0"]["dem_1km"]["mean"], 300.0, places=4)
            self.assertGreater(scalers["fold_1"]["tmax"]["mean"], 100.0)
            self.assertGreater(scalers["fold_1"]["dem_1km"]["mean"], 1000.0)
            self.assertAlmostEqual(scalers["fold_0"]["ksat_0_5"]["mean"], -1.25, places=5)
            self.assertAlmostEqual(scalers["fold_0"]["prcp"]["mean"], float(np.log1p(2.0)), places=5)
            self.assertEqual(scalers["fold_0"]["lst_imputed_mask"], {"mean": 0.0, "std": 1.0})
            self.assertEqual(ver["dsmap_1d_day0_nans"], meta_ds["valid_land_mask_summary"]["valid_land_pixels"])

    def test_verify_downscale_catches_corruptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_downscale_cfg(Path(tmp))
            _populate_synthetic_compiled_and_ground(cfg)
            with redirect_stdout(io.StringIO()):
                prepare_downscale_dataset(cfg, overwrite=True, show_progress=False)

            obs_path = cfg.downscale_dir / "ground_station_obs.parquet"
            obs_orig = pl.read_parquet(obs_path)

            bad_row = obs_orig.head(1).with_columns(pl.lit("COSMOS").alias("network"))
            pl.concat([obs_orig, bad_row]).write_parquet(obs_path)
            with self.assertRaises(AssertionError):
                verify_downscale_dataset(cfg, show_progress=False)
            obs_orig.write_parquet(obs_path)

            bad_fold = obs_orig.head(1).with_columns([pl.lit(1).cast(pl.Int32).alias("time_idx"), pl.lit(np.int8(4)).alias("fold")])
            pl.concat([obs_orig, bad_fold]).write_parquet(obs_path)
            with self.assertRaises(AssertionError):
                verify_downscale_dataset(cfg, show_progress=False)
            obs_orig.write_parquet(obs_path)

            g_path = cfg.downscale_dir / "ground_train.dat"
            g_mm = np.memmap(g_path, dtype=np.float32, mode="r+", shape=(4, 10, 10))
            g_mm[0, 0, 0] = 0.25
            g_mm.flush()
            del g_mm
            with self.assertRaises(AssertionError):
                verify_downscale_dataset(cfg, show_progress=False)
            g_mm = np.memmap(g_path, dtype=np.float32, mode="r+", shape=(4, 10, 10))
            g_mm[0, 0, 0] = np.nan
            g_mm.flush()
            del g_mm

            dyn_path = cfg.compiled_dir / "dynamic_base.dat"
            dyn_mm = np.memmap(dyn_path, dtype=np.float32, mode="r+", shape=(4, len(DYN_BASE_NAMES), 10, 10))
            ds_idx = DYN_BASE_NAMES.index("dSMAP_1d")
            orig_val = float(dyn_mm[1, ds_idx, 5, 5])
            dyn_mm[1, ds_idx, 5, 5] = np.nan
            dyn_mm.flush()
            del dyn_mm
            with self.assertRaises(AssertionError):
                verify_downscale_dataset(cfg, show_progress=False)
            dyn_mm = np.memmap(dyn_path, dtype=np.float32, mode="r+", shape=(4, len(DYN_BASE_NAMES), 10, 10))
            dyn_mm[1, ds_idx, 5, 5] = orig_val
            dyn_mm.flush()
            del dyn_mm

            s4a_path = cfg.compiled_dir / "scalers_4a.json"
            s4a_orig = s4a_path.read_text(encoding="utf-8")
            s4a_path.write_text('{"tampered": true}', encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify_downscale_dataset(cfg, show_progress=False)
            s4a_path.write_text(s4a_orig, encoding="utf-8")


class TestDownscaleConfigAndCLI(unittest.TestCase):
    def test_oklahoma_yaml_and_time_config_validation(self) -> None:
        cfg = load_config(REPO_ROOT / "configs" / "oklahoma.yaml")
        self.assertEqual(cfg.time.target_utc_time, "13:30")
        self.assertEqual(cfg.time.overpass_window_utc, ("12:00", "15:00"))
        self.assertEqual(cfg.time.ismn_match_policy, "window_mean")
        self.assertEqual(cfg.time.nearest_max_offset_min, 90)
        self.assertEqual(cfg.ground.primary_networks, ["ARM", "USCRN", "SOILSCAPE", "Mesonet"])
        self.assertEqual(cfg.ground.excluded_networks, ["PBO_H2O", "COSMOS"])
        self.assertEqual(cfg.compile.log_static_channels, [])
        self.assertEqual(len(cfg.compile.step_4b_dyn), 17)
        self.assertEqual(len(cfg.compile.lst_4a_names), 5)
        self.assertEqual(len(cfg.compile.step_4b_static), 8)
        self.assertIn("NDVI_smooth", cfg.compile.step_4b_dyn)
        self.assertIn("EVI_smooth", cfg.compile.step_4b_dyn)
        self.assertEqual(cfg.downscale_dir, Path("Data/Oklahoma/Compiled/downscale"))

        with self.assertRaises(ValidationError):
            TimeConfig(start_date="2020-01-01", end_date="2020-01-02", nearest_max_offset_min=-1)

    def test_downscale_cli_parsers(self) -> None:
        parser = build_parser()
        a1 = parser.parse_args(
            ["audit-timestamps", "--config", "configs/oklahoma.yaml", "--output", "out.json", "--no-progress"]
        )
        self.assertEqual(a1.command, "audit-timestamps")
        self.assertEqual(a1.output, Path("out.json"))
        self.assertTrue(a1.no_progress)

        a2 = parser.parse_args(["prepare-downscale", "--config", "configs/oklahoma.yaml", "--overwrite"])
        self.assertEqual(a2.command, "prepare-downscale")
        self.assertTrue(a2.overwrite)
        self.assertFalse(a2.no_progress)

        a3 = parser.parse_args(["verify-downscale", "--config", "configs/oklahoma.yaml", "--no-progress"])
        self.assertEqual(a3.command, "verify-downscale")
        self.assertTrue(a3.no_progress)


class TestMultiNetworkDownscaleIngestion(unittest.TestCase):
    def _make_multinet_workspace(
        self,
        tmp_path: Path,
        *,
        primary_networks: str | list[str] = "auto",
        policy: str = "window_mean",
        extra_holdout_role: str = "primary_train_eval",
        excluded_networks: list[str] | None = None,
    ) -> tuple[PipelineConfig, MasterGrid, np.ndarray, np.ndarray, list[str], np.ndarray]:
        tex_parquet = tmp_path / "Data" / "Shared" / "TexMesonet" / "texmesonet_5cm.parquet"
        tex_parquet.parent.mkdir(parents=True, exist_ok=True)
        cfg = PipelineConfig.model_validate(
            {
                "data_root": str(tmp_path / "Data"),
                "outputs_root": str(tmp_path / "Outputs"),
                "checkpoints_root": str(tmp_path / "Checkpoints"),
                "region": {
                    "name": "TexasTest",
                    "bbox": [-97.10, 36.00, -97.00, 36.10],
                    "crs": "EPSG:32614",
                    "resolution_m": 1000.0,
                    "grid_shape": [10, 10],
                },
                "time": {
                    "start_date": "2020-06-01",
                    "end_date": "2020-06-04",
                    "target_utc_time": "13:30",
                    "overpass_window_utc": ["12:00", "15:00"],
                    "ismn_match_policy": policy,
                    "nearest_max_offset_min": 90,
                },
                "ground": {
                    "primary_networks": primary_networks,
                    "cosmos_networks": ["COSMOS"],
                    "excluded_networks": ["PBO_H2O", "COSMOS"] if excluded_networks is None else excluded_networks,
                    "dead_stations": {"WTM": ["WTM_DEAD"]},
                    "surface_max_depth_from_m": 0.05,
                    "surface_max_depth_to_m": 0.10,
                    "frozen_temp_thresh_c": 1.5,
                    "sm_valid_range": [0.0, 0.70],
                    "extra_holdouts": [
                        {
                            "name": "texmesonet",
                            "kind": "standardized_parquet",
                            "derived_parquet": str(tex_parquet),
                            "dataset_role": extra_holdout_role,
                            "optional": False,
                        }
                    ],
                },
                "compile": {
                    "block_size_km": 2,
                    "n_folds": 5,
                    "fold_seed": 42,
                    "chunk_t": 2,
                    "log1p_channels": ["prcp", "prcp_lag1", "API_7d", "API_14d", "API_30d", "days_since_rain"],
                    "log_static_channels": [],
                    "step_4b_dyn": list(DEFAULT_STEP_4B_DYN),
                    "step_4b_static": list(DEFAULT_STEP_4B_STATIC),
                    "lst_4a_names": list(DEFAULT_LST_4A_NAMES),
                },
            }
        )
        grid, folds, date_strs, _ = _populate_synthetic_compiled_and_ground(cfg)

        lon_22, lat_22 = _pixel_lonlat(grid, 2, 2)
        lon_44, lat_44 = _pixel_lonlat(grid, 4, 4)
        lon_66, lat_66 = _pixel_lonlat(grid, 6, 6)
        lon_77, lat_77 = _pixel_lonlat(grid, 7, 7)

        # Replace ISMN parquet with TxSON, SCAN, excluded PBO_H2O/COSMOS, and an out-of-bbox network
        ismn_rows = [
            (1, "TxSON", "TX1", lat_22, lon_22, 0.05, 0.05, "CS655", "sm", "Soil moisture", "2020-06-01T13:00:00Z", 0.21, "G"),
            (1, "TxSON", "TX1", lat_22, lon_22, 0.05, 0.05, "CS655", "ts", "Soil temperature", "2020-06-01T13:00:00Z", 20.0, "G"),
            (2, "SCAN", "SC1", lat_44, lon_44, 0.05, 0.05, "Hydraprobe", "sm", "Soil moisture", "2020-06-01T14:00:00Z", 0.19, "G"),
            (3, "PBO_H2O", "PB1", lat_22, lon_22, 0.05, 0.05, "GPS", "sm", "Soil moisture", "2020-06-01T13:00:00Z", 0.30, "G"),
            (4, "COSMOS", "CO1", lat_44, lon_44, 0.0, 0.25, "CRP", "sm", "Soil moisture", "2020-06-01T13:00:00Z", 0.28, "G"),
            # Out of bbox network should not be discovered
            (5, "SNOTEL", "SN_FAR", 40.0, -105.0, 0.05, 0.05, "Hydraprobe", "sm", "Soil moisture", "2020-06-01T13:00:00Z", 0.25, "G"),
        ]
        ismn_df = pd.DataFrame(
            ismn_rows,
            columns=[
                "file_id", "network", "station", "latitude", "longitude",
                "depth_from_m", "depth_to_m", "sensor", "variable_code", "variable",
                "timestamp", "value", "ismn_flag",
            ],
        )
        ismn_df["timestamp"] = pd.to_datetime(ismn_df["timestamp"], utc=True)
        ismn_df["elevation_m"] = np.float32(300.0)
        ismn_df["provider_flag"] = "M"
        ismn_df["gap_before"] = False
        ismn_df.to_parquet(cfg.ismn_parquet, index=False)

        # Write standardized_parquet (TexMesonet TWDB + WTM) with multiple timestamps, frozen day, QA fail, dead station, and excluded net
        tex_rows = [
            # TWDB station on day 0: two samples in 12:00-15:00 window (12:30 -> 0.20, 13:35 -> 0.30)
            # window_mean = 0.25, nearest to 13:30 = 0.30 (offset +5 min)
            {"network": "TWDB", "station_id": "TW1", "sensor": "CS655", "latitude": lat_66, "longitude": lon_66, "timestamp": "2020-06-01T12:30:00Z", "depth_from_m": 0.05, "depth_to_m": 0.05, "soil_moisture": 0.20, "soil_temp_c": 18.0, "qa_pass": True},
            {"network": "TWDB", "station_id": "TW1", "sensor": "CS655", "latitude": lat_66, "longitude": lon_66, "timestamp": "2020-06-01T13:35:00Z", "depth_from_m": 0.05, "depth_to_m": 0.05, "soil_moisture": 0.30, "soil_temp_c": 20.0, "qa_pass": True},
            # Outside overpass window (16:30) should be ignored by both window_mean and nearest (max_offset=90)
            {"network": "TWDB", "station_id": "TW1", "sensor": "CS655", "latitude": lat_66, "longitude": lon_66, "timestamp": "2020-06-01T16:30:00Z", "depth_from_m": 0.05, "depth_to_m": 0.05, "soil_moisture": 0.50, "soil_temp_c": 22.0, "qa_pass": True},
            # Frozen soil day (soil_temp_c = 1.2 < 1.5) -> must be masked out
            {"network": "TWDB", "station_id": "TW1", "sensor": "CS655", "latitude": lat_66, "longitude": lon_66, "timestamp": "2020-06-02T13:30:00Z", "depth_from_m": 0.05, "depth_to_m": 0.05, "soil_moisture": 0.24, "soil_temp_c": 1.2, "qa_pass": True},
            # QA failed row -> must be filtered out
            {"network": "TWDB", "station_id": "TW1", "sensor": "CS655", "latitude": lat_66, "longitude": lon_66, "timestamp": "2020-06-03T13:30:00Z", "depth_from_m": 0.05, "depth_to_m": 0.05, "soil_moisture": 0.27, "soil_temp_c": 16.0, "qa_pass": False},
            # WTM valid row on day 0 and null soil_temp_c on day 3 at (7, 7) where ERA5 skin_temperature=272K (frozen fallback!)
            {"network": "WTM", "station_id": "WT1", "sensor": "WTM_Dielectric", "latitude": lat_77, "longitude": lon_77, "timestamp": "2020-06-01T13:20:00Z", "depth_from_m": 0.05, "depth_to_m": 0.05, "soil_moisture": 0.33, "soil_temp_c": 19.0, "qa_pass": True},
            {"network": "WTM", "station_id": "WT1", "sensor": "WTM_Dielectric", "latitude": lat_77, "longitude": lon_77, "timestamp": "2020-06-04T13:30:00Z", "depth_from_m": 0.05, "depth_to_m": 0.05, "soil_moisture": 0.31, "soil_temp_c": np.nan, "qa_pass": True},
            # Dead WTM station -> must be excluded
            {"network": "WTM", "station_id": "WTM_DEAD", "sensor": "WTM_Dielectric", "latitude": lat_66, "longitude": lon_66, "timestamp": "2020-06-01T13:30:00Z", "depth_from_m": 0.05, "depth_to_m": 0.05, "soil_moisture": 0.15, "soil_temp_c": 18.0, "qa_pass": True},
            # Excluded network sneaking into standardized_parquet -> must be excluded
            {"network": "PBO_H2O", "station_id": "PB_STD", "sensor": "GPS", "latitude": lat_66, "longitude": lon_66, "timestamp": "2020-06-01T13:30:00Z", "depth_from_m": 0.05, "depth_to_m": 0.05, "soil_moisture": 0.29, "soil_temp_c": 18.0, "qa_pass": True},
        ]
        tex_df = pd.DataFrame(tex_rows)
        tex_df["timestamp"] = pd.to_datetime(tex_df["timestamp"], utc=True)
        tex_df.to_parquet(tex_parquet, index=False)

        valid_land = np.ones((grid.height, grid.width), dtype=bool)
        valid_land[0, 0] = False
        valid_land[0, 9] = False
        dyn_mm = np.memmap(
            cfg.compiled_dir / "dynamic_base.dat",
            dtype=np.float32,
            mode="r",
            shape=(len(date_strs), len(DYN_BASE_NAMES), grid.height, grid.width),
        )
        return cfg, grid, folds, valid_land, date_strs, dyn_mm

    def test_auto_discovery_ismn_and_standardized_parquet_window_mean_and_nearest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid, folds, valid_land, date_strs, dyn_mm = self._make_multinet_workspace(
                Path(tmp), primary_networks="auto", policy="window_mean"
            )
            discovered = _discover_ismn_networks_in_bbox(cfg)
            self.assertEqual(discovered, ["SCAN", "TxSON"])

            obs_wm = load_aligned_ground_obs(cfg, grid, date_strs, valid_land, folds, DYN_BASE_NAMES, dyn_mm)
            self.assertEqual(set(obs_wm["network"].unique().to_list()), {"SCAN", "TxSON", "TWDB", "WTM"})
            self.assertEqual(obs_wm.height, 4)

            tw_wm = obs_wm.filter(pl.col("network") == "TWDB")
            self.assertEqual(tw_wm.height, 1)
            self.assertAlmostEqual(float(tw_wm["soil_moisture"][0]), 0.25, places=5)
            self.assertEqual(tw_wm["sensor"][0], "CS655")

            # Frozen day (2020-06-02 TWDB soil_temp_c=1.2) and ERA5 skin_temperature fallback (2020-06-04 WTM) masked
            self.assertEqual(obs_wm.filter((pl.col("network") == "TWDB") & (pl.col("time_idx") == 1)).height, 0)
            self.assertEqual(obs_wm.filter((pl.col("network") == "WTM") & (pl.col("time_idx") == 3)).height, 0)

            # Nearest policy picks 13:35 -> 0.30 (+5 min from 13:30)
            obs_near = load_aligned_ground_obs(
                cfg, grid, date_strs, valid_land, folds, DYN_BASE_NAMES, dyn_mm, policy="nearest"
            )
            tw_near = obs_near.filter(pl.col("network") == "TWDB")
            self.assertEqual(tw_near.height, 1)
            self.assertAlmostEqual(float(tw_near["soil_moisture"][0]), 0.30, places=5)
            self.assertAlmostEqual(float(tw_near["minutes_from_target"][0]), 5.0, places=4)

            del dyn_mm
            # Full prepare + verify round-trip with primary_networks="auto"
            with redirect_stdout(io.StringIO()):
                meta_ds = prepare_downscale_dataset(cfg, overwrite=True, show_progress=False)
                ver = verify_downscale_dataset(cfg, show_progress=False)
            self.assertEqual(meta_ds["primary_networks"], ["SCAN", "TWDB", "TxSON", "WTM"])
            self.assertEqual(ver["ground_summary"]["total_station_obs"], 4)

    def test_explicit_primary_networks_and_non_primary_holdout_role_and_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Explicit list filters both ISMN (TxSON kept, SCAN dropped) and standardized_parquet (TWDB kept, WTM dropped)
            # Even if PBO_H2O/COSMOS are listed in primary_networks or omitted from excluded_networks, they stay excluded
            cfg, grid, folds, valid_land, date_strs, dyn_mm = self._make_multinet_workspace(
                Path(tmp),
                primary_networks=["TxSON", "TWDB", "PBO_H2O", "COSMOS"],
                excluded_networks=[],
            )
            obs = load_aligned_ground_obs(cfg, grid, date_strs, valid_land, folds, DYN_BASE_NAMES, dyn_mm)
            self.assertEqual(set(obs["network"].unique().to_list()), {"TxSON", "TWDB"})
            self.assertEqual(obs.height, 2)
            del dyn_mm

        with tempfile.TemporaryDirectory() as tmp:
            # In auto mode, extra_holdouts with dataset_role != "primary_train_eval" are skipped
            cfg, grid, folds, valid_land, date_strs, dyn_mm = self._make_multinet_workspace(
                Path(tmp),
                primary_networks="auto",
                extra_holdout_role="unseen_holdout",
                excluded_networks=[],
            )
            obs = load_aligned_ground_obs(cfg, grid, date_strs, valid_land, folds, DYN_BASE_NAMES, dyn_mm)
            self.assertEqual(set(obs["network"].unique().to_list()), {"SCAN", "TxSON"})
            self.assertNotIn("PBO_H2O", obs["network"].to_list())
            self.assertNotIn("COSMOS", obs["network"].to_list())
            del dyn_mm

    def test_patch_downscale_ground_preserves_scalers_and_mask(self) -> None:
        from thesis_sm.data.downscale_dataset import patch_downscale_ground

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg, grid, folds, valid_land, date_strs, dyn_mm = self._make_multinet_workspace(tmp_path)
            del dyn_mm
            prepare_downscale_dataset(cfg, overwrite=True, show_progress=False)

            mask_before = (cfg.downscale_dir / "valid_land_mask.npy").read_bytes()
            scalers_before = (cfg.downscale_dir / "scalers.json").read_bytes()

            # Exclude ARM and re-patch ground targets only
            cfg.ground.excluded_networks = ["PBO_H2O", "COSMOS", "ARM"]
            meta_patched = patch_downscale_ground(cfg, show_progress=False)

            self.assertEqual((cfg.downscale_dir / "valid_land_mask.npy").read_bytes(), mask_before)
            self.assertEqual((cfg.downscale_dir / "scalers.json").read_bytes(), scalers_before)
            self.assertNotIn("ARM", meta_patched["ground_summary"]["by_network"])
            verify_downscale_dataset(cfg, show_progress=False)


if __name__ == "__main__":
    unittest.main()
