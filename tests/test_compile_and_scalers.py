"""Tests for dataset compilation, spatial CV folds, fold-strict scalers, and verification."""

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
import polars as pl
import rasterio
from pyproj import Transformer

from thesis_sm.config import ExtraGroundHoldoutConfig, PipelineConfig
from thesis_sm.data.compile_dataset import (
    _study_date_series,
    compile_all,
    compile_dynamic_base,
    compile_ground_targets,
    compile_static_and_folds,
    compute_fold_scalers,
    verify_compiled_dataset,
)
from thesis_sm.grid import MasterGrid
from thesis_sm.io_utils import make_xr_dataset, open_dynamic_base_memmap, open_lst_4a_memmap, save_nc


def _build_minimal_processed_workspace(tmp_path: Path, n_days: int = 6, block_size_km: int = 2) -> tuple[PipelineConfig, MasterGrid]:
    """Create a fast, clean Processed/ + Total_ground.parquet workspace for compile tests."""
    start = dt.date(2020, 6, 1)
    end = start + dt.timedelta(days=n_days - 1)
    cfg = PipelineConfig.model_validate(
        {
            "data_root": str(tmp_path / "Data"),
            "region": {
                "name": "CompTest",
                "bbox": [-97.10, 36.00, -97.00, 36.10],
                "crs": "EPSG:32614",
                "resolution_m": 1000.0,
                "grid_shape": [10, 10],
            },
            "time": {"start_date": start.isoformat(), "end_date": end.isoformat()},
            "datasets": {"enabled": ["POLARIS", "DEM_GLO30", "JRC_Water", "SMAP_L4", "ERA5_Land", "Daymet_V4"]},
            "ground": {
                "extra_holdouts": [
                    ExtraGroundHoldoutConfig(
                        name="mesonet",
                        kind="oklahoma_mesonet",
                        dataset_role="mesonet_unseen_holdout",
                        optional=False,
                    ).model_dump()
                ]
            },
            "compile": {
                "block_size_km": block_size_km,
                "n_folds": 5,
                "fold_seed": 42,
                "chunk_t": 2,
                "log1p_channels": ["prcp"],
                "log_static_channels": [],
                "step_4a_dyn": ["skin_temperature", "prcp"],
                "step_4a_static": ["dem_1km", "sand_0_5"],
                "step_4b_dyn": ["sm_surface", "prcp", "sin_doy"],
                "step_4b_static": ["dem_1km", "sand_0_5"],
            },
        }
    )
    grid = MasterGrid.from_config(cfg)
    cfg.static_dir.mkdir(parents=True, exist_ok=True)
    cfg.ground_dir.mkdir(parents=True, exist_ok=True)
    grid.save_master_tif(cfg.static_dir / "master_grid.tif")

    h, w = grid.height, grid.width
    water = np.zeros((h, w), dtype="uint8")
    water[0, 0] = 1  # single water pixel at (0, 0)
    with rasterio.open(cfg.static_dir / "water_mask_1km.tif", "w", **grid.profile(dtype="uint8", nodata=255)) as dst:
        dst.write(water[None, :, :])

    for name, val in (("dem_1km", 300.0), ("slope_1km", 2.0), ("slope_std_1km", 0.5), ("twi_1km", 8.0)):
        arr = np.full((h, w), val, dtype="float32")
        arr[water > 0] = np.nan
        with rasterio.open(cfg.static_dir / f"{name}.tif", "w", **grid.profile()) as dst:
            dst.write(arr[None, :, :])

    pol_names = ["sand_0_5", "clay_0_5", "bd_0_5", "ksat_0_5", "theta_sat"]
    pol_vals = [40.0, 20.0, 1.35, -1.5, 0.49]
    with rasterio.open(cfg.static_dir / "polaris_soil_1km.tif", "w", **grid.profile(count=5)) as dst:
        for i, (nm, v) in enumerate(zip(pol_names, pol_vals), start=1):
            a = np.full((h, w), v, dtype="float32")
            a[water > 0] = np.nan
            dst.write(a, i)
            dst.set_band_description(i, nm)

    dates = pd.date_range(start, end, freq="D")

    def save_dyn_nc(folder: str, fname: str, var_dict: dict[str, np.ndarray]):
        ds = make_xr_dataset(grid, var_dict, dates)
        save_nc(ds, cfg.proc_sat_dir / folder / fname)

    sm = np.full((n_days, h, w), 0.25, dtype="float32")
    sm[:, 0, 0] = np.nan
    save_dyn_nc("SMAP", "smap_l4_1km_2020.nc", {"sm_surface": sm, "dSMAP_1d": np.zeros_like(sm)})

    skin_t = np.full((n_days, h, w), 290.0, dtype="float32")
    snow_c = np.zeros((n_days, h, w), dtype="float32")
    snow_c[1, 5, 5] = 0.4  # snow on day 1 at pixel (5, 5)
    save_dyn_nc("ERA5_Land", "era5_land_1km_2020.nc", {"skin_temperature": skin_t, "snow_cover": snow_c})

    dm_vars = {
        v: np.full((n_days, h, w), 1.0, dtype="float32")
        for v in (
            "prcp", "prcp_lag1", "API_7d", "API_14d", "API_30d",
            "days_since_rain", "APEI", "VPD", "VPD_3d_mean", "srad", "tmax", "tmin", "swe",
        )
    }
    dm_vars["swe"] = np.zeros((n_days, h, w), dtype="float32")
    dm_vars["swe"][2, 5, 5] = 5.0  # SWE > 0 on day 2 at pixel (5, 5)
    save_dyn_nc("Daymet", "daymet_1km_2020.nc", dm_vars)

    return cfg, grid


def _pixel_lonlat(grid: MasterGrid, row: int, col: int) -> tuple[float, float]:
    tr = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(float(grid.x_coords[col]), float(grid.y_coords[row]))
    return float(lon), float(lat)


class TestCompileAndScalers(unittest.TestCase):
    def test_spatial_folds_block_coherence_water_mask_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid = _build_minimal_processed_workspace(Path(tmp), block_size_km=2)
            with redirect_stdout(io.StringIO()):
                _, folds1, static_names = compile_static_and_folds(cfg, grid)
                _, folds2, _ = compile_static_and_folds(cfg, grid)

            np.testing.assert_array_equal(folds1, folds2)
            self.assertEqual(folds1[0, 0], -1)  # water pixel must be -1
            self.assertIn("water_mask_1km", static_names)

            # Every 2x2 land block must share a single fold ID
            for r0 in range(2, grid.height, 2):
                for c0 in range(2, grid.width, 2):
                    blk = folds1[r0 : r0 + 2, c0 : c0 + 2]
                    self.assertEqual(len(np.unique(blk)), 1)

            # Changing fold_seed changes fold assignment
            cfg.compile.fold_seed = 999
            with redirect_stdout(io.StringIO()):
                _, folds3, _ = compile_static_and_folds(cfg, grid)
            self.assertFalse(np.array_equal(folds1, folds3))

    def test_ground_targets_no_holdout_leakage_snow_water_mask_and_pixel_averaging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid = _build_minimal_processed_workspace(Path(tmp), n_days=4)
            lon_land, lat_land = _pixel_lonlat(grid, 5, 5)
            lon_water, lat_water = _pixel_lonlat(grid, 0, 0)
            lon_other, lat_other = _pixel_lonlat(grid, 7, 7)

            # Build Total_ground.parquet with:
            # - Two ISMN stations in same pixel (5,5) on day 0 (0.20 & 0.30 -> mean 0.25)
            # - Day 1 at (5,5): snow_cover=0.4 -> MUST be masked out!
            # - Day 2 at (5,5): swe=5.0 -> MUST be masked out!
            # - Day 0 at water pixel (0,0): MUST be masked out!
            # - COSMOS at (7,7) day 0: MUST go to ground_cosmos_benchmark.parquet, NOT ground_ismn_train.dat!
            # - Mesonet at (7,7) day 0: MUST go to ground_mesonet_holdout.parquet, NOT ground_ismn_train.dat!
            rows = [
                ("ISMN", "ARM", "S1", "ismn_surface_train_eval", dt.date(2020, 6, 1), lat_land, lon_land, 0.20, 15.0, True, True, True, False),
                ("ISMN", "USCRN", "S2", "ismn_surface_train_eval", dt.date(2020, 6, 1), lat_land, lon_land, 0.30, 15.0, True, True, True, False),
                ("ISMN", "ARM", "S1", "ismn_surface_train_eval", dt.date(2020, 6, 2), lat_land, lon_land, 0.25, 15.0, True, True, True, False),
                ("ISMN", "ARM", "S1", "ismn_surface_train_eval", dt.date(2020, 6, 3), lat_land, lon_land, 0.25, 15.0, True, True, True, False),
                ("ISMN", "ARM", "SW", "ismn_surface_train_eval", dt.date(2020, 6, 1), lat_water, lon_water, 0.40, 15.0, True, True, True, False),
                ("ISMN", "COSMOS", "C1", "ismn_cosmos_benchmark", dt.date(2020, 6, 1), lat_other, lon_other, 0.22, 15.0, True, True, True, False),
                ("Mesonet", "Mesonet", "M1", "mesonet_unseen_holdout", dt.date(2020, 6, 1), lat_other, lon_other, 0.28, 15.0, True, True, True, False),
            ]
            cols = [
                "source", "network", "station_id", "dataset_role", "date", "latitude", "longitude",
                "soil_moisture", "soil_temp_c", "in_bounding_box", "in_study_window", "is_valid_surface", "is_frozen",
            ]
            pl.DataFrame(rows, schema=cols, orient="row").write_parquet(cfg.total_ground_parquet)

            dates_pl, date_strs = _study_date_series(cfg)
            with redirect_stdout(io.StringIO()):
                static_stack, _, static_names = compile_static_and_folds(cfg, grid)
                water_mask = static_stack[static_names.index("water_mask_1km")] > 0
                dyn_names = compile_dynamic_base(cfg, grid, dates_pl, date_strs, overwrite=True)
                counts = compile_ground_targets(cfg, grid, date_strs, dyn_names, water_mask)

            self.assertEqual(counts["ismn_pixel_days"], 1)
            self.assertEqual(counts["cosmos_rows"], 1)
            self.assertEqual(counts["holdout_mesonet"], 1)

            g_mm = np.memmap(cfg.compiled_dir / "ground_ismn_train.dat", dtype=np.float32, mode="r", shape=(4, 10, 10))
            # Pixel (5,5) day 0 averaged to 0.25
            self.assertAlmostEqual(float(g_mm[0, 5, 5]), 0.25, places=5)
            # Snow days (day 1 snow_cover, day 2 swe) are NaN
            self.assertTrue(np.isnan(g_mm[1, 5, 5]))
            self.assertTrue(np.isnan(g_mm[2, 5, 5]))
            # Water pixel (0,0) is NaN
            self.assertTrue(np.isnan(g_mm[0, 0, 0]))
            # COSMOS and Mesonet pixel (7,7) MUST NOT leak into training memmap
            self.assertTrue(np.isnan(g_mm[0, 7, 7]))
            del g_mm

    def test_fold_scalers_zero_validation_leakage_and_chunk_invariance(self) -> None:
        """Critical scientific test: fold_k scalers MUST NOT see any pixel belonging to fold_k."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid = _build_minimal_processed_workspace(Path(tmp), n_days=6, block_size_km=2)
            dates_pl, date_strs = _study_date_series(cfg)
            with redirect_stdout(io.StringIO()):
                static_stack, folds, static_names = compile_static_and_folds(cfg, grid)
                dyn_names = compile_dynamic_base(cfg, grid, dates_pl, date_strs, overwrite=True)

            # Inject an extreme outlier (10000.0) ONLY in fold_0 pixels for both a dynamic channel and a static channel
            fold0_mask = folds == 0
            self.assertTrue(fold0_mask.any())

            dyn_path = cfg.compiled_dir / "dynamic_base.dat"
            dyn_mm = np.memmap(dyn_path, dtype=np.float32, mode="r+", shape=(6, len(dyn_names), 10, 10))
            skin_idx = dyn_names.index("skin_temperature")
            dyn_mm[:, skin_idx, :, :] = 290.0
            dyn_mm[:, skin_idx, fold0_mask] = 10000.0
            dyn_mm.flush()
            del dyn_mm

            dem_idx = static_names.index("dem_1km")
            static_stack[dem_idx, fold0_mask] = 99999.0
            np.save(cfg.compiled_dir / "static_1km.npy", static_stack)

            # Populate lst_recon_4a.dat with finite data so use_4a_lst=True can also be tested
            lst_mm = np.memmap(cfg.compiled_dir / "lst_recon_4a.dat", dtype=np.float32, mode="r+", shape=(6, 5, 10, 10))
            lst_mm[:] = 295.0
            lst_mm[:, 0, fold0_mask] = 5000.0  # outlier in LST_Day only in fold 0
            lst_mm.flush()
            del lst_mm

            # Compute scalers with chunk_t=2 vs chunk_t=100
            cfg.compile.chunk_t = 2
            s_small = compute_fold_scalers(
                cfg, grid, 6, dyn_names, static_names, ["skin_temperature", "prcp"], ["dem_1km"], use_4a_lst=True
            )
            cfg.compile.chunk_t = 100
            s_large = compute_fold_scalers(
                cfg, grid, 6, dyn_names, static_names, ["skin_temperature", "prcp"], ["dem_1km"], use_4a_lst=True
            )

            # Fold 0 scalers MUST NOT see the fold 0 outlier!
            self.assertAlmostEqual(s_small["fold_0"]["skin_temperature"]["mean"], 290.0, places=4)
            self.assertAlmostEqual(s_small["fold_0"]["dem_1km"]["mean"], 300.0, places=4)
            self.assertAlmostEqual(s_small["fold_0"]["LST_Day"]["mean"], 295.0, places=4)
            # lst_imputed_mask is always pinned to mean=0, std=1
            self.assertEqual(s_small["fold_0"]["lst_imputed_mask"], {"mean": 0.0, "std": 1.0})

            # Fold 1 scalers DO include fold 0 in their training set, so mean MUST be shifted way above 290/300
            self.assertGreater(s_small["fold_1"]["skin_temperature"]["mean"], 500.0)
            self.assertGreater(s_small["fold_1"]["dem_1km"]["mean"], 1000.0)

            # Chunk-size invariance
            for fk in s_small:
                for ch in s_small[fk]:
                    self.assertAlmostEqual(s_small[fk][ch]["mean"], s_large[fk][ch]["mean"], places=4)
                    self.assertAlmostEqual(s_small[fk][ch]["std"], s_large[fk][ch]["std"], places=4)

            # Skew transform verification: prcp=1.0 -> log1p(1.0) = ln(2)
            self.assertAlmostEqual(s_small["fold_0"]["prcp"]["mean"], float(np.log1p(1.0)), places=5)

    def test_compile_dynamic_base_preserves_existing_lst_4a_when_not_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid = _build_minimal_processed_workspace(Path(tmp), n_days=3)
            dates_pl, date_strs = _study_date_series(cfg)
            cfg.compiled_dir.mkdir(parents=True, exist_ok=True)

            # Pre-populate lst_recon_4a.dat with sentinel value 312.5
            lst_path = cfg.compiled_dir / "lst_recon_4a.dat"
            mm = np.memmap(lst_path, dtype=np.float32, mode="w+", shape=(3, 5, 10, 10))
            mm[:] = 312.5
            mm.flush()
            del mm

            with redirect_stdout(io.StringIO()):
                dyn_names = compile_dynamic_base(cfg, grid, dates_pl, date_strs, overwrite=False)

            # Existing lst_recon_4a.dat MUST be untouched
            mm_chk = np.memmap(lst_path, dtype=np.float32, mode="r", shape=(3, 5, 10, 10))
            np.testing.assert_allclose(mm_chk[:], 312.5)
            del mm_chk

            # sin_doy^2 + cos_doy^2 == 1.0
            dyn_mm = np.memmap(cfg.compiled_dir / "dynamic_base.dat", dtype=np.float32, mode="r", shape=(3, len(dyn_names), 10, 10))
            sin_v = dyn_mm[:, dyn_names.index("sin_doy"), 0, 0]
            cos_v = dyn_mm[:, dyn_names.index("cos_doy"), 0, 0]
            np.testing.assert_allclose(sin_v ** 2 + cos_v ** 2, 1.0, atol=1e-5)
            del dyn_mm

    def test_verify_compiled_dataset_catches_corruptions_and_checks_4b(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid = _build_minimal_processed_workspace(Path(tmp), n_days=3)
            # Empty valid ground parquet
            cols = [
                "source", "network", "station_id", "dataset_role", "date", "latitude", "longitude",
                "soil_moisture", "soil_temp_c", "in_bounding_box", "in_study_window", "is_valid_surface", "is_frozen",
            ]
            pl.DataFrame(
                schema={
                    "source": pl.String, "network": pl.String, "station_id": pl.String, "dataset_role": pl.String,
                    "date": pl.Date, "latitude": pl.Float32, "longitude": pl.Float32, "soil_moisture": pl.Float32,
                    "soil_temp_c": pl.Float32, "in_bounding_box": pl.Boolean, "in_study_window": pl.Boolean,
                    "is_valid_surface": pl.Boolean, "is_frozen": pl.Boolean,
                }
            ).write_parquet(cfg.total_ground_parquet)

            with redirect_stdout(io.StringIO()):
                compile_all(cfg, overwrite=True, recompute_scalers_4b=False)

            # check_4b=True should fail because scalers_4b.json doesn't exist yet
            with self.assertRaises(FileNotFoundError):
                verify_compiled_dataset(cfg, check_4b=True)

            # Populate lst_recon_4a.dat and recompute scalers_4b.json -> check_4b=True passes with 0 land NaNs
            lst_mm = np.memmap(cfg.compiled_dir / "lst_recon_4a.dat", dtype=np.float32, mode="r+", shape=(3, 5, 10, 10))
            lst_mm[:] = 295.0
            lst_mm[:, :, 0, 0] = np.nan  # water pixel NaN is allowed
            lst_mm.flush()
            del lst_mm
            with redirect_stdout(io.StringIO()):
                compile_all(cfg, overwrite=False, recompute_scalers_4b=True)
                report = verify_compiled_dataset(cfg, check_4b=True)
            self.assertEqual(report["lst_4a_land_nans"], 0)

            # Corruption 1: ground target on water pixel -> AssertionError
            g_mm = np.memmap(cfg.compiled_dir / "ground_ismn_train.dat", dtype=np.float32, mode="r+", shape=(3, 10, 10))
            g_mm[0, 0, 0] = 0.25
            g_mm.flush()
            del g_mm
            with self.assertRaises(AssertionError):
                verify_compiled_dataset(cfg, check_4b=False)
            # Restore
            g_mm = np.memmap(cfg.compiled_dir / "ground_ismn_train.dat", dtype=np.float32, mode="r+", shape=(3, 10, 10))
            g_mm[0, 0, 0] = np.nan
            g_mm.flush()
            del g_mm

            # Corruption 2: water pixel fold != -1 -> AssertionError
            folds_path = cfg.compiled_dir / "spatial_folds.npy"
            folds = np.load(folds_path)
            folds[0, 0] = 2
            np.save(folds_path, folds)
            with self.assertRaises(AssertionError):
                verify_compiled_dataset(cfg, check_4b=False)
            folds[0, 0] = -1
            np.save(folds_path, folds)

            # Corruption 3: bad scaler std == 0 -> AssertionError
            s4a_path = cfg.compiled_dir / "scalers_4a.json"
            s4a = json.loads(s4a_path.read_text(encoding="utf-8"))
            s4a["fold_0"]["skin_temperature"]["std"] = 0.0
            s4a_path.write_text(json.dumps(s4a), encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify_compiled_dataset(cfg, check_4b=False)

    def test_float16_compiled_memmaps_half_size_verify_and_scaler_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _ = _build_minimal_processed_workspace(Path(tmp), n_days=4)
            pl.DataFrame(
                schema={
                    "source": pl.String, "network": pl.String, "station_id": pl.String, "dataset_role": pl.String,
                    "date": pl.Date, "latitude": pl.Float32, "longitude": pl.Float32, "soil_moisture": pl.Float32,
                    "soil_temp_c": pl.Float32, "in_bounding_box": pl.Boolean, "in_study_window": pl.Boolean,
                    "is_valid_surface": pl.Boolean, "is_frozen": pl.Boolean,
                }
            ).write_parquet(cfg.total_ground_parquet)

            with redirect_stdout(io.StringIO()):
                compile_all(cfg, overwrite=True, recompute_scalers_4b=False)
            fp32_dyn_size = (cfg.compiled_dir / "dynamic_base.dat").stat().st_size
            fp32_lst_size = (cfg.compiled_dir / "lst_recon_4a.dat").stat().st_size
            scalers_fp32 = json.loads((cfg.compiled_dir / "scalers_4a.json").read_text(encoding="utf-8"))

            cfg.compile.dynamic_dtype = "float16"
            cfg.compile.lst_4a_dtype = "float16"
            with redirect_stdout(io.StringIO()):
                compile_all(cfg, overwrite=True, recompute_scalers_4b=False)

            self.assertEqual((cfg.compiled_dir / "dynamic_base.dat").stat().st_size, fp32_dyn_size // 2)
            self.assertEqual((cfg.compiled_dir / "lst_recon_4a.dat").stat().st_size, fp32_lst_size // 2)

            meta = json.loads((cfg.compiled_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["dynamic_base_dtype"], "float16")
            self.assertEqual(meta["lst_recon_4a_dtype"], "float16")

            lst_mm = open_lst_4a_memmap(cfg.compiled_dir, meta, mode="r+")
            self.assertEqual(lst_mm.dtype, np.float16)
            lst_mm[:] = 295.0
            lst_mm[:, :, 0, 0] = np.nan
            lst_mm.flush()
            del lst_mm

            with redirect_stdout(io.StringIO()):
                compile_all(cfg, overwrite=False, recompute_scalers_4b=True)
                report = verify_compiled_dataset(cfg, check_4b=True)
            self.assertEqual(report["lst_4a_land_nans"], 0)

            scalers_fp16 = json.loads((cfg.compiled_dir / "scalers_4a.json").read_text(encoding="utf-8"))
            for fk in scalers_fp32:
                for ch in scalers_fp32[fk]:
                    self.assertAlmostEqual(scalers_fp16[fk][ch]["mean"], scalers_fp32[fk][ch]["mean"], delta=1e-2)
                    self.assertAlmostEqual(scalers_fp16[fk][ch]["std"], scalers_fp32[fk][ch]["std"], delta=1e-2)

    def test_legacy_metadata_without_dtype_opens_as_float32(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _ = _build_minimal_processed_workspace(Path(tmp), n_days=3)
            pl.DataFrame(
                schema={
                    "source": pl.String, "network": pl.String, "station_id": pl.String, "dataset_role": pl.String,
                    "date": pl.Date, "latitude": pl.Float32, "longitude": pl.Float32, "soil_moisture": pl.Float32,
                    "soil_temp_c": pl.Float32, "in_bounding_box": pl.Boolean, "in_study_window": pl.Boolean,
                    "is_valid_surface": pl.Boolean, "is_frozen": pl.Boolean,
                }
            ).write_parquet(cfg.total_ground_parquet)

            with redirect_stdout(io.StringIO()):
                compile_all(cfg, overwrite=True, recompute_scalers_4b=False)

            meta_path = cfg.compiled_dir / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta.pop("dynamic_base_dtype", None)
            meta.pop("lst_recon_4a_dtype", None)
            meta_path.write_text(json.dumps(meta), encoding="utf-8")

            dyn_mm = open_dynamic_base_memmap(cfg.compiled_dir, meta, mode="r")
            lst_mm = open_lst_4a_memmap(cfg.compiled_dir, meta, mode="r")
            self.assertEqual(dyn_mm.dtype, np.float32)
            self.assertEqual(lst_mm.dtype, np.float32)
            del dyn_mm, lst_mm

            with redirect_stdout(io.StringIO()):
                verify_compiled_dataset(cfg, check_4b=False)

    def test_compile_all_prune_processed_nc_preserves_static(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _ = _build_minimal_processed_workspace(Path(tmp), n_days=3)
            pl.DataFrame(
                schema={
                    "source": pl.String, "network": pl.String, "station_id": pl.String, "dataset_role": pl.String,
                    "date": pl.Date, "latitude": pl.Float32, "longitude": pl.Float32, "soil_moisture": pl.Float32,
                    "soil_temp_c": pl.Float32, "in_bounding_box": pl.Boolean, "in_study_window": pl.Boolean,
                    "is_valid_surface": pl.Boolean, "is_frozen": pl.Boolean,
                }
            ).write_parquet(cfg.total_ground_parquet)

            with redirect_stdout(io.StringIO()):
                compile_all(cfg, overwrite=True, prune_processed_nc=True)

            for folder in ("SMAP", "ERA5_Land", "Daymet"):
                self.assertEqual(list((cfg.proc_sat_dir / folder).glob("*.nc")), [])
            self.assertTrue((cfg.static_dir / "master_grid.tif").exists())
            self.assertTrue((cfg.static_dir / "polaris_soil_1km.tif").exists())


if __name__ == "__main__":
    unittest.main()
