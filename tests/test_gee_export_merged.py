"""Tests for Phase 3C GEE EECU-saving optimizations, merged *_ALL ingestion, and tile mosaicking."""

from __future__ import annotations

import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.transform import from_bounds

from thesis_sm.config import PipelineConfig
from thesis_sm.data.extra_sidecars import build_swir_flux_sidecar
from thesis_sm.data.gee_export import (
    _build_s1_sar_collection,
    estimate_eecu_summary,
    export_all,
    find_reusable_raw_tifs,
    tile_mosaic_raw_tifs,
)
from thesis_sm.data.process_satellite import (
    process_era5,
    process_modis_nbar,
    process_polaris,
    process_smap,
    process_water_mask,
)
from thesis_sm.data.registry import get_active_sources
from thesis_sm.grid import MasterGrid
from thesis_sm.io_utils import index_geotiff_bands


def _make_cfg(
    tmp_path: Path,
    start: str = "2020-07-01",
    end: str = "2020-07-02",
    enabled: list[str] | None = None,
    gee_extra: dict | None = None,
    bbox: tuple[float, float, float, float] = (-98.0, 36.0, -97.9, 36.1),
    grid_shape: tuple[int, int] = (4, 4),
) -> PipelineConfig:
    payload = {
        "data_root": str(tmp_path / "Data"),
        "region": {
            "name": "Test3C",
            "bbox": list(bbox),
            "crs": "EPSG:32614",
            "grid_shape": list(grid_shape),
        },
        "time": {"start_date": start, "end_date": end},
        "datasets": {"enabled": enabled or ["POLARIS", "JRC_Water", "SMAP_L4_ALL", "ERA5_Land_ALL", "MODIS_MCD43A4_ALL"]},
        "gee": gee_extra or {},
        "processing": {"nbar_causal": True, "savgol_window": 3},
    }
    return PipelineConfig.model_validate(payload)


def _write_tif(
    path: Path,
    data: np.ndarray,
    crs: object,
    transform: object,
    descriptions: list[str] | None = None,
    nodata: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=str(data.dtype),
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data)
        if descriptions:
            for i, d in enumerate(descriptions, start=1):
                dst.set_band_description(i, d)


class TestPhase3CMergedAndOptimizations(unittest.TestCase):
    def test_index_geotiff_bands_filters_merged_manifest_by_expected_bands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "merged.tif"
            mpath = Path(tmp) / "manifest.csv"
            arr = np.ones((4, 2, 2), dtype=np.float32)
            descs = ["2020_07_01_sm_surface", "2020_07_01_sm_rootzone", "2020_07_02_sm_surface", "2020_07_02_sm_rootzone"]
            _write_tif(tpath, arr, "EPSG:4326", from_bounds(-98, 36, -97.9, 36.1, 2, 2), descriptions=descs)
            pd.DataFrame(
                [
                    {"image_idx": 0, "system_index": "2020_07_01", "date": "2020-07-01", "band": "sm_surface", "stacked_band_name": descs[0]},
                    {"image_idx": 0, "system_index": "2020_07_01", "date": "2020-07-01", "band": "sm_rootzone", "stacked_band_name": descs[1]},
                    {"image_idx": 1, "system_index": "2020_07_02", "date": "2020-07-02", "band": "sm_surface", "stacked_band_name": descs[2]},
                    {"image_idx": 1, "system_index": "2020_07_02", "date": "2020-07-02", "band": "sm_rootzone", "stacked_band_name": descs[3]},
                ]
            ).to_csv(mpath, index=False)

            sub = index_geotiff_bands(tpath, ["sm_surface"], mpath)
            self.assertEqual(sub["var"].tolist(), ["sm_surface", "sm_surface"])
            self.assertEqual(sub["band_idx"].tolist(), [1, 3])

    def test_merged_all_sources_feed_both_process_satellite_and_swir_flux_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(
                Path(tmp),
                start="2020-07-01",
                end="2020-07-02",
                enabled=["SMAP_L4_ALL", "ERA5_Land_ALL", "MODIS_MCD43A4_ALL"],
            )
            grid = MasterGrid.from_config(cfg)
            water_mask = np.zeros((grid.height, grid.width), dtype=bool)
            valid_land = ~water_mask

            # Prepare compiled masks for build_swir_flux_sidecar
            cfg.compiled_dir.mkdir(parents=True, exist_ok=True)
            np.save(cfg.compiled_dir / "spatial_folds.npy", np.zeros((grid.height, grid.width), dtype=np.int16))
            np.save(cfg.compiled_dir / "static_1km.npy", np.ones((1, grid.height, grid.width), dtype=np.float32))

            # 1) SMAP_L4_ALL raw GeoTIFF + manifest (8 bands x 2 days = 16 bands)
            smap_bands = [
                "sm_surface",
                "sm_rootzone",
                "sm_profile",
                "land_evapotranspiration_flux",
                "soil_temp_layer1",
                "heat_flux_latent",
                "heat_flux_sensible",
                "leaf_area_index",
            ]
            smap_descs = []
            smap_rows = []
            for d_idx, d_str in enumerate(["2020-07-01", "2020-07-02"]):
                sys_id = d_str.replace("-", "_")
                for b in smap_bands:
                    sname = f"{sys_id}_{b}"
                    smap_descs.append(sname)
                    smap_rows.append({"image_idx": d_idx, "system_index": sys_id, "date": d_str, "band": b, "stacked_band_name": sname})
            smap_arr = np.full((len(smap_descs), 4, 4), 0.25, dtype=np.float32)
            _write_tif(
                cfg.raw_sat_dir / "SMAP_L4_ALL" / "smap_l4_all_2020.tif",
                smap_arr,
                "EPSG:4326",
                from_bounds(-98.2, 35.8, -97.7, 36.3, 4, 4),
                descriptions=smap_descs,
            )
            cfg.manifest_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(smap_rows).to_csv(cfg.manifest_dir / "SMAP_L4_ALL_2020.csv", index=False)

            # 2) ERA5_Land_ALL raw GeoTIFF + manifest (7 bands x 2 days = 14 bands)
            era5_bands = [
                "skin_temperature",
                "snow_cover",
                "volumetric_soil_water_layer_1",
                "volumetric_soil_water_layer_2",
                "u_component_of_wind_10m",
                "v_component_of_wind_10m",
                "total_evaporation_hourly",
            ]
            era5_descs = []
            era5_rows = []
            for d_idx, d_str in enumerate(["2020-07-01", "2020-07-02"]):
                sys_id = d_str.replace("-", "_")
                for b in era5_bands:
                    sname = f"{sys_id}_{b}"
                    era5_descs.append(sname)
                    era5_rows.append({"image_idx": d_idx, "system_index": sys_id, "date": d_str, "band": b, "stacked_band_name": sname})
            era5_arr = np.full((len(era5_descs), 4, 4), 3.0, dtype=np.float32)
            _write_tif(
                cfg.raw_sat_dir / "ERA5_Land_ALL" / "era5_land_all_2020.tif",
                era5_arr,
                "EPSG:4326",
                from_bounds(-98.2, 35.8, -97.7, 36.3, 4, 4),
                descriptions=era5_descs,
            )
            pd.DataFrame(era5_rows).to_csv(cfg.manifest_dir / "ERA5_Land_ALL_2020.csv", index=False)

            # 3) MODIS_MCD43A4_ALL raw GeoTIFF + manifest (10 bands x 2 days = 20 bands)
            mcd_bands = [
                "Nadir_Reflectance_Band1",
                "Nadir_Reflectance_Band2",
                "Nadir_Reflectance_Band3",
                "Nadir_Reflectance_Band6",
                "Nadir_Reflectance_Band7",
                "BRDF_Albedo_Band_Mandatory_Quality_Band1",
                "BRDF_Albedo_Band_Mandatory_Quality_Band2",
                "BRDF_Albedo_Band_Mandatory_Quality_Band3",
                "BRDF_Albedo_Band_Mandatory_Quality_Band6",
                "BRDF_Albedo_Band_Mandatory_Quality_Band7",
            ]
            mcd_descs = []
            mcd_rows = []
            mcd_vals = []
            for d_idx, d_str in enumerate(["2020-07-01", "2020-07-02"]):
                sys_id = d_str.replace("-", "_")
                for b in mcd_bands:
                    sname = f"{sys_id}_{b}"
                    mcd_descs.append(sname)
                    mcd_rows.append({"image_idx": d_idx, "system_index": sys_id, "date": d_str, "band": b, "stacked_band_name": sname})
                    if "Quality" in b:
                        mcd_vals.append(0)
                    elif b.endswith("Band2"):
                        mcd_vals.append(4000)
                    else:
                        mcd_vals.append(1500)
            mcd_arr = np.empty((len(mcd_descs), 4, 4), dtype=np.int16)
            for i, v in enumerate(mcd_vals):
                mcd_arr[i] = v
            _write_tif(
                cfg.raw_sat_dir / "MODIS_MCD43A4_ALL" / "mcd43a4_all_2020_H2.tif",
                mcd_arr,
                "EPSG:4326",
                from_bounds(-98.2, 35.8, -97.7, 36.3, 4, 4),
                descriptions=mcd_descs,
            )
            pd.DataFrame(mcd_rows).to_csv(cfg.manifest_dir / "MODIS_MCD43A4_ALL_2020_H2.csv", index=False)

            with redirect_stdout(io.StringIO()):
                process_smap(cfg, grid, water_mask, overwrite=True)
                process_era5(cfg, grid, water_mask, overwrite=True)
                process_modis_nbar(cfg, grid, water_mask, overwrite=True)
                sdir = build_swir_flux_sidecar(cfg, overwrite=True)

            with xr.open_dataset(cfg.proc_sat_dir / "SMAP" / "smap_l4_1km_2020.nc") as ds_s:
                self.assertAlmostEqual(float(np.nanmean(ds_s["sm_surface"].values)), 0.25, places=4)
            with xr.open_dataset(cfg.proc_sat_dir / "ERA5_Land" / "era5_land_1km_2020.nc") as ds_e:
                self.assertAlmostEqual(float(np.nanmean(ds_e["skin_temperature"].values)), 3.0, places=4)
            with xr.open_dataset(cfg.proc_sat_dir / "MODIS_NBAR" / "modis_nbar_1km_2020.nc") as ds_m:
                self.assertIn("NDVI", ds_m)
                self.assertTrue(np.isfinite(ds_m["NDVI"].values).any())

            mm = np.memmap(sdir / "swir_flux.dat", dtype=np.float16, mode="r", shape=(2, 15, grid.height, grid.width))
            self.assertTrue(np.isfinite(mm[:, 0]).any())  # optram_str
            self.assertTrue(np.isfinite(mm[:, 1]).any())  # ndmi (requires Band2 + Band6)
            self.assertTrue(np.isfinite(mm[:, 4]).any())  # sm_rootzone
            self.assertTrue(np.isfinite(mm[:, 13]).any())  # era5_wind10m

    def test_polaris_90m_and_jrc_pre_reduce_export_and_processing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(
                Path(tmp),
                enabled=["POLARIS", "JRC_Water"],
                gee_extra={"polaris_scale_m": 90, "jrc_pre_reduce": True, "jrc_reduce_scale_m": 250},
            )
            with redirect_stdout(io.StringIO()):
                planned = export_all(cfg, dry_run=True)

            by_src = {p["source"]: p for p in planned}
            self.assertEqual(by_src["POLARIS"]["scale"], 90)
            self.assertIn("polaris_0_5_90m", by_src["POLARIS"]["file_prefix"])
            self.assertEqual(by_src["JRC_Water"]["scale"], 250)
            self.assertIn("jrc_gsw_water_frac_250m", by_src["JRC_Water"]["file_prefix"])

            # Local processing reads polaris_0_5_90m and jrc_gsw_water_frac_250m
            grid = MasterGrid.from_config(cfg)
            jrc_arr = np.zeros((1, grid.height, grid.width), dtype=np.float32)
            jrc_arr[0, : grid.height // 2, :] = 0.95
            _write_tif(
                cfg.raw_sat_dir / "JRC_Water" / "jrc_gsw_water_frac_250m.tif",
                jrc_arr,
                grid.crs,
                grid.transform,
            )
            pol_arr = np.ones((4, 4, 4), dtype=np.float32)
            pol_arr[2] = 1.325  # bd -> theta_sat = 0.5
            _write_tif(
                cfg.raw_sat_dir / "POLARIS" / "polaris_0_5_90m.tif",
                pol_arr,
                "EPSG:4326",
                from_bounds(-98.2, 35.8, -97.7, 36.3, 4, 4),
            )
            with redirect_stdout(io.StringIO()):
                wmask = process_water_mask(cfg, grid, overwrite=True)
                process_polaris(cfg, grid, wmask, overwrite=True)

            self.assertTrue(wmask.any())
            self.assertFalse(wmask.all())
            self.assertTrue((cfg.static_dir / "polaris_soil_1km.tif").exists())

    def test_s1_grd_float_builder_mosaics_same_day_orbit_without_exp(self) -> None:
        exp_called = False
        set_default_proj_calls: list[object] = []

        class _MockImg:
            def __init__(self, vals: dict[str, float] | None = None):
                self.vals = vals or {"VV": 0.1, "VH": 0.01}

            def set(self, k, v=None):
                return self

            def get(self, k):
                if k == "system:time_start":
                    return 1717200000000
                if k == "orbitProperties_pass":
                    return "ASCENDING"
                return "2024-06-01"

            def select(self, *args):
                return self

            def projection(self):
                return "s1_10m_proj"

            def setDefaultProjection(self, p):
                set_default_proj_calls.append(p)
                return self

            def reduceResolution(self, **kwargs):
                return self

            def exp(self):
                nonlocal exp_called
                exp_called = True
                return self

            def max(self, v):
                return self

            def log10(self):
                return self

            def multiply(self, v):
                return self

            def rename(self, name):
                return self

            def toFloat(self):
                return self

        class _MockList:
            def __init__(self, items):
                self._items = list(items)

            def distinct(self):
                return _MockList(list(dict.fromkeys(self._items)))

            def map(self, fn):
                return _MockList([fn(x) for x in self._items])

        class _MockCol:
            def __init__(self, n=1):
                self._n = n

            def filterBounds(self, roi):
                return self

            def filterDate(self, s, e):
                return self

            def filter(self, f):
                return self

            def map(self, fn):
                fn(_MockImg())
                return self

            def aggregate_array(self, prop):
                return _MockList(["2024-06-01"])

            def first(self):
                return _MockImg()

            def select(self, bands):
                return self

            def mosaic(self):
                return _MockImg()

            def merge(self, other):
                return self

        fake_ee = SimpleNamespace(
            ImageCollection=SimpleNamespace(
                __call__=lambda self, name: _MockCol(),
                fromImages=lambda imgs: _MockCol(),
            ),
            Image=SimpleNamespace(cat=lambda bs: _MockImg()),
            Date=lambda ts: SimpleNamespace(format=lambda fmt: "2024-06-01"),
            String=lambda s: SimpleNamespace(cat=lambda suf: s + suf),
            Reducer=SimpleNamespace(mean=lambda: "mean"),
            Filter=SimpleNamespace(
                eq=lambda k, v: (k, v),
                listContains=lambda k, v: (k, v),
            ),
        )
        # Make ImageCollection callable directly as a class/function
        ic_api = MagicMock(return_value=_MockCol())
        ic_api.fromImages = MagicMock(return_value=_MockCol())
        fake_ee.ImageCollection = ic_api

        _build_s1_sar_collection(fake_ee, "roi", "2024-06-01", "2024-06-02")
        ic_api.assert_called_with("COPERNICUS/S1_GRD_FLOAT")
        self.assertFalse(exp_called)
        self.assertGreaterEqual(len(set_default_proj_calls), 2)

        # Verify linear power -> dB math equivalence: 10*log10(mean([0.1, 0.3])) == 10*log10(0.2)
        db_val = 10.0 * math.log10(max((0.1 + 0.3) / 2.0, 1e-6))
        self.assertAlmostEqual(db_val, -6.989700043, places=6)

    def test_tile_mosaic_raw_tifs_and_reuse_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "reuse"
            t1 = tdir / "POLARIS" / "tile1.tif"
            t2 = tdir / "POLARIS" / "tile2.tif"
            a1 = np.full((2, 4, 4), 10.0, dtype=np.float32)
            a2 = np.full((2, 4, 4), 20.0, dtype=np.float32)
            _write_tif(t1, a1, "EPSG:4326", from_bounds(-98.0, 36.0, -97.0, 37.0, 4, 4), descriptions=["sand_0_5", "clay_0_5"])
            _write_tif(t2, a2, "EPSG:4326", from_bounds(-97.0, 36.0, -96.0, 37.0, 4, 4), descriptions=["sand_0_5", "clay_0_5"])

            cfg = _make_cfg(Path(tmp), gee_extra={"reuse_raw_dirs": [tdir]})
            found = find_reusable_raw_tifs(cfg, "*tile*.tif")
            self.assertEqual(len(found), 2)

            out_mosaic = Path(tmp) / "mosaic.tif"
            res = tile_mosaic_raw_tifs(found, out_mosaic)
            self.assertEqual(res, out_mosaic)
            with rasterio.open(out_mosaic) as src:
                self.assertEqual(src.count, 2)
                self.assertEqual(src.width, 8)
                self.assertEqual(src.height, 4)
                self.assertEqual(list(src.descriptions), ["sand_0_5", "clay_0_5"])

    def test_eecu_dry_run_estimator_baseline_and_savings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            legacy_13 = [
                "POLARIS",
                "DEM_GLO30",
                "JRC_Water",
                "SMAP_L4",
                "ERA5_Land",
                "Daymet_V4",
                "MODIS_MOD11A1",
                "MODIS_MYD11A1",
                "MODIS_MCD43A4",
                "MODIS_MCD43A4_SWIR",
                "SMAP_L4_Fluxes",
                "ERA5_Land_Fluxes",
                "Sentinel1_SAR",
            ]
            opt_10 = [
                "POLARIS",
                "DEM_GLO30",
                "JRC_Water",
                "SMAP_L4_ALL",
                "ERA5_Land_ALL",
                "Daymet_V4",
                "MODIS_MOD11A1",
                "MODIS_MYD11A1",
                "MODIS_MCD43A4_ALL",
                "Sentinel1_SAR",
            ]
            cfg_leg = _make_cfg(
                Path(tmp) / "leg",
                start="2015-03-31",
                end="2025-12-31",
                enabled=legacy_13,
                bbox=(-98.8, 35.8, -95.7, 37.3),
                grid_shape=(167, 278),
            )
            cfg_opt = _make_cfg(
                Path(tmp) / "opt",
                start="2015-03-31",
                end="2025-12-31",
                enabled=opt_10,
                gee_extra={"polaris_scale_m": 90, "jrc_pre_reduce": True},
                bbox=(-98.8, 35.8, -95.7, 37.3),
                grid_shape=(167, 278),
            )
            with patch("thesis_sm.data.gee_export.init_gee") as mock_init:
                buf_leg = io.StringIO()
                with redirect_stdout(buf_leg):
                    planned_leg = export_all(cfg_leg, dry_run=True)
                buf_opt = io.StringIO()
                with redirect_stdout(buf_opt):
                    planned_opt = export_all(cfg_opt, dry_run=True)
                mock_init.assert_not_called()

            sum_leg = estimate_eecu_summary(cfg_leg, get_active_sources(cfg_leg), planned_leg)
            sum_opt = estimate_eecu_summary(cfg_opt, get_active_sources(cfg_opt), planned_opt)

            self.assertLess(sum_opt["total_tasks"], sum_leg["total_tasks"])
            self.assertLess(sum_opt["total_rel_eecu"], sum_leg["total_rel_eecu"])
            self.assertIn("GEE EECU Dry-Run Summary", buf_opt.getvalue())
            self.assertIn("TOTAL", buf_opt.getvalue())


if __name__ == "__main__":
    unittest.main()
