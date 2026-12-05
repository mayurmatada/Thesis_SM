"""Unit and end-to-end synthetic smoke tests for the modular Thesis_SM pipeline."""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_transform

from thesis_sm.config import ExtraSatelliteSpec, PipelineConfig, load_config
from thesis_sm.data.compile_dataset import _study_date_series, compile_all, verify_compiled_dataset
from thesis_sm.data.gee_export import export_all
from thesis_sm.data.ground_compile import compile_total_ground
from thesis_sm.data.ground_ismn import compile_ismn_to_parquet
from thesis_sm.data.process_satellite import process_all_satellite
from thesis_sm.grid import MODIS_SINU_R, MasterGrid

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_geotiff(
    path: Path,
    arr: np.ndarray,
    crs: str,
    transform: rasterio.Affine,
    descriptions: list[str] | None = None,
    nodata: float | int | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    count, height, width = arr.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": str(arr.dtype),
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
        if descriptions:
            for idx, desc in enumerate(descriptions, start=1):
                dst.set_band_description(idx, desc)


def _sinusoidal_grid_for_bbox(bbox: tuple[float, float, float, float], res_m: float = 1000.0):
    west, south, east, north = bbox
    lons = [west - 0.1, east + 0.1, west - 0.1, east + 0.1]
    lats = [south - 0.1, south - 0.1, north + 0.1, north + 0.1]
    phi = np.deg2rad(lats)
    lam = np.deg2rad(lons)
    sx = MODIS_SINU_R * lam * np.cos(phi)
    sy = MODIS_SINU_R * phi
    minx, maxx = float(sx.min()), float(sx.max())
    miny, maxy = float(sy.min()), float(sy.max())
    width = max(4, int(np.ceil((maxx - minx) / res_m)))
    height = max(4, int(np.ceil((maxy - miny) / res_m)))
    tf = from_origin(minx, maxy, res_m, res_m)
    sinu_crs = f"+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R={MODIS_SINU_R} +units=m +no_defs"
    return sinu_crs, tf, height, width


class TestPipelineSmoke(unittest.TestCase):
    def test_oklahoma_config_matches_existing_grid(self) -> None:
        cfg = load_config(REPO_ROOT / "configs" / "oklahoma.yaml")
        grid = MasterGrid.from_config(cfg)
        self.assertEqual(grid.crs, "EPSG:32614")
        self.assertEqual((grid.height, grid.width), (167, 278))
        self.assertEqual((grid.origin_x, grid.origin_y), (517000.0, 4134000.0))
        self.assertEqual(grid.padded_shape(cfg.region.unet_pad_multiple), (176, 288))
        self.assertEqual(grid.pad_tuple(cfg.region.unet_pad_multiple), (5, 5, 4, 5))
        _, date_strs = _study_date_series(cfg)
        self.assertEqual(len(date_strs), 3929)
        self.assertEqual(date_strs[0], "2015-03-31")
        self.assertEqual(date_strs[-1], "2025-12-31")

    def test_auto_region_crs_and_grid_and_dry_run(self) -> None:
        cfg = PipelineConfig.model_validate(
            {
                "region": {
                    "name": "Kansas_Test",
                    "bbox": [-99.5, 37.5, -96.5, 39.0],
                    "crs": "auto",
                    "resolution_m": 1000.0,
                    "grid_shape": None,
                },
                "time": {
                    "start_date": "2020-12-28",
                    "end_date": "2021-01-03",
                },
                "datasets": {
                    "extra_sources": [
                        {
                            "name": "ERA5_Precip",
                            "kind": "dynamic",
                            "gee_collection": "ECMWF/ERA5_LAND/HOURLY",
                            "bands": ["total_precipitation_hourly"],
                            "scale": 11132,
                            "batching": "yearly",
                            "hour_range": [12, 12],
                        }
                    ]
                },
            }
        )
        grid = MasterGrid.from_config(cfg)
        self.assertEqual(grid.crs, "EPSG:32614")
        self.assertGreater(grid.height, 100)
        self.assertGreater(grid.width, 200)
        self.assertEqual(cfg.time.years(), [2020, 2021])
        self.assertEqual(cfg.time.year_window(2020), ("2020-12-28", "2021-01-01"))
        self.assertEqual(cfg.time.year_window(2021), ("2021-01-01", "2021-01-04"))

        planned = export_all(cfg, dry_run=True)
        descs = {item["description"] for item in planned}
        self.assertIn("KANS_POLARIS_0_5_30m", descs)
        self.assertIn("KANS_SMAP_L4_2020", descs)
        self.assertIn("KANS_MCD43A4_2020_H2", descs)
        self.assertIn("KANS_MCD43A4_2021_H1", descs)
        self.assertNotIn("KANS_MCD43A4_2020_H1", descs)
        self.assertNotIn("KANS_MCD43A4_2021_H2", descs)
        self.assertIn("KANS_ERA5_Precip_2020", descs)
        self.assertIn("KANS_ERA5_Precip_2021", descs)

    def test_end_to_end_synthetic_region_ismn_only(self) -> None:
        bbox = (-97.05, 38.00, -97.00, 38.05)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = PipelineConfig.model_validate(
                {
                    "data_root": str(tmp_path / "Data"),
                    "checkpoints_root": str(tmp_path / "Checkpoints"),
                    "outputs_root": str(tmp_path / "Outputs"),
                    "region": {
                        "name": "SynthTest",
                        "bbox": list(bbox),
                        "crs": "auto",
                        "resolution_m": 1000.0,
                        "grid_shape": None,
                    },
                    "time": {
                        "start_date": "2020-12-28",
                        "end_date": "2021-01-03",
                        "ismn_match_policy": "nearest",
                    },
                    "datasets": {
                        "extra_sources": [
                            ExtraSatelliteSpec(
                                name="ERA5_Precip",
                                kind="dynamic",
                                gee_collection="ECMWF/ERA5_LAND/HOURLY",
                                bands=["total_precipitation_hourly"],
                                scale=11132,
                                batching="yearly",
                            ).model_dump()
                        ]
                    },
                    "ground": {
                        "primary_networks": "auto",
                        "extra_holdouts": [],
                    },
                    "processing": {
                        "strip_count": 2,
                        "dem_strip_count": 2,
                        "strip_pad": 4,
                        "savgol_window": 5,
                    },
                    "compile": {
                        "block_size_km": 2,
                        "n_folds": 5,
                        "chunk_t": 4,
                    },
                }
            )
            grid = MasterGrid.from_config(cfg)

            # 1. Synthetic static GeoTIFFs covering slightly wider WGS84 box
            w, s, e, n = bbox
            pad = 0.03
            res_deg = 0.002  # ~200m so 45x45 -> 15x15 at 3x3 pooling (exercises pysheds TWI!)
            wgs_w = int(np.ceil((e - w + 2 * pad) / res_deg))
            wgs_h = int(np.ceil((n - s + 2 * pad) / res_deg))
            wgs_tf = from_origin(w - pad, n + pad, res_deg, res_deg)

            jrc_arr = np.zeros((1, wgs_h, wgs_w), dtype="float32")
            jrc_arr[0, :6, :6] = 95.0  # small water patch in NW corner
            _write_geotiff(cfg.raw_sat_dir / "JRC_Water" / "jrc_gsw_occurrence_30m.tif", jrc_arr, "EPSG:4326", wgs_tf)

            yy, xx = np.mgrid[0:wgs_h, 0:wgs_w]
            dem_arr = (300.0 + 1.5 * yy + 0.8 * xx).astype("float32")[None, :, :]
            _write_geotiff(cfg.raw_sat_dir / "DEM_GLO30" / "copernicus_glo30_dem_30m.tif", dem_arr, "EPSG:4326", wgs_tf)

            pol_arr = np.stack(
                [
                    np.full((wgs_h, wgs_w), 40.0, dtype="float32"),
                    np.full((wgs_h, wgs_w), 20.0, dtype="float32"),
                    np.full((wgs_h, wgs_w), 1.38, dtype="float32"),
                    np.full((wgs_h, wgs_w), -1.5, dtype="float32"),
                ],
                axis=0,
            )
            _write_geotiff(cfg.raw_sat_dir / "POLARIS" / "polaris_0_5_30m.tif", pol_arr, "EPSG:4326", wgs_tf)

            # 2. Synthetic dynamic WGS84 GeoTIFFs for 2020 (28,29,30,31) & 2021 (01,02,03)
            dates_2020 = ["2020-12-28", "2020-12-29", "2020-12-30", "2020-12-31"]
            dates_2021 = ["2021-01-01", "2021-01-02", "2021-01-03"]

            def write_dyn_wgs(subdir: str, fname: str, d_list: list[str], var_vals: dict[str, float], dtype="float32"):
                bands = []
                descs = []
                for d_str in d_list:
                    d_tag = d_str.replace("-", "_")
                    for vname, val in var_vals.items():
                        bands.append(np.full((10, 10), val, dtype=dtype))
                        descs.append(f"{d_tag}_{vname}")
                tf_c = from_origin(w - pad, n + pad, (e - w + 2 * pad) / 10, (n - s + 2 * pad) / 10)
                _write_geotiff(cfg.raw_sat_dir / subdir / fname, np.stack(bands, axis=0), "EPSG:4326", tf_c, descs)

            write_dyn_wgs("SMAP_L4", "smap_l4_2020.tif", dates_2020, {"sm_surface": 0.25})
            write_dyn_wgs("SMAP_L4", "smap_l4_2021.tif", dates_2021, {"sm_surface": 0.28})
            write_dyn_wgs("ERA5_Land", "era5_land_2020.tif", dates_2020, {"skin_temperature": 282.0, "snow_cover": 0.0})
            write_dyn_wgs("ERA5_Land", "era5_land_2021.tif", dates_2021, {"skin_temperature": 283.0, "snow_cover": 0.0})
            write_dyn_wgs("ERA5_Precip", "era5_precip_2020.tif", dates_2020, {"total_precipitation_hourly": 0.002})
            write_dyn_wgs("ERA5_Precip", "era5_precip_2021.tif", dates_2021, {"total_precipitation_hourly": 0.0})

            # Daymet: omit 2020-12-31 to verify leap-year Dec 31 midpoint fill!
            daymet_vals = {"prcp": 2.5, "tmax": 12.0, "tmin": 2.0, "srad": 250.0, "vp": 800.0, "swe": 0.0}
            write_dyn_wgs("Daymet_V4", "daymet_v4_2020.tif", dates_2020[:-1], daymet_vals)
            write_dyn_wgs("Daymet_V4", "daymet_v4_2021.tif", dates_2021, daymet_vals)

            # 3. Synthetic MODIS Sinusoidal GeoTIFFs (MOD11A1, MYD11A1, MCD43A4)
            sinu_crs, sinu_tf, sh, sw = _sinusoidal_grid_for_bbox(bbox, res_m=1000.0)

            def write_modis_sinu(subdir: str, fname: str, d_list: list[str], var_vals: dict[str, int], dtype: str):
                bands = []
                descs = []
                for d_str in d_list:
                    d_tag = d_str.replace("-", "_")
                    for vname, val in var_vals.items():
                        bands.append(np.full((sh, sw), val, dtype=dtype))
                        descs.append(f"{d_tag}_{vname}")
                _write_geotiff(cfg.raw_sat_dir / subdir / fname, np.stack(bands, axis=0), sinu_crs, sinu_tf, descs)

            lst_vals = {"LST_Day_1km": 14500, "LST_Night_1km": 13900, "QC_Day": 0, "QC_Night": 0}
            write_modis_sinu("MODIS_MOD11A1", "mod11a1_2020.tif", dates_2020, lst_vals, "int32")
            write_modis_sinu("MODIS_MOD11A1", "mod11a1_2021.tif", dates_2021, lst_vals, "int32")
            write_modis_sinu("MODIS_MYD11A1", "myd11a1_2020.tif", dates_2020, lst_vals, "int32")
            write_modis_sinu("MODIS_MYD11A1", "myd11a1_2021.tif", dates_2021, lst_vals, "int32")

            nbar_vals = {
                "Nadir_Reflectance_Band1": 1000,
                "Nadir_Reflectance_Band2": 3000,
                "Nadir_Reflectance_Band3": 500,
                "BRDF_Albedo_Band_Mandatory_Quality_Band1": 0,
                "BRDF_Albedo_Band_Mandatory_Quality_Band2": 0,
                "BRDF_Albedo_Band_Mandatory_Quality_Band3": 0,
            }
            write_modis_sinu("MODIS_MCD43A4", "mcd43a4_2020_H2.tif", dates_2020, nbar_vals, "int16")
            write_modis_sinu("MODIS_MCD43A4", "mcd43a4_2021_H1.tif", dates_2021, nbar_vals, "int16")

            # 4. Synthetic ISMN .stm files placed inside a guaranteed land pixel near SE corner
            st_lon, st_lat = -97.015, 38.015
            sm_stm = cfg.ismn_raw_dir / "SCAN" / "TestSite1" / "SCAN_SCAN_TestSite1_sm_0.050000_0.050000_Hydraprobe_20201228_20210103.stm"
            ts_stm = cfg.ismn_raw_dir / "SCAN" / "TestSite1" / "SCAN_SCAN_TestSite1_ts_0.050000_0.050000_Hydraprobe_20201228_20210103.stm"
            sm_stm.parent.mkdir(parents=True, exist_ok=True)
            sm_lines = [
                f"SCAN SCAN TestSite1 {st_lat:.4f} {st_lon:.4f} 400.0 0.050000 0.050000 Hydraprobe",
                "2020/12/28 12:00 0.2400 G M",
                "2020/12/29 12:00 0.2500 G M",  # frozen ts below (0.5 C) -> should be masked out!
                "2020/12/30 12:00 0.9900 D01 M",  # bad flag -> should be masked out!
                "2020/12/31 12:00 0.2600 G M",
                "2021/01/01 12:00 0.2700 G M",
                "2021/01/02 12:00 0.2800 G M",
                "2021/01/03 12:00 0.2900 G M",
            ]
            ts_lines = [
                f"SCAN SCAN TestSite1 {st_lat:.4f} {st_lon:.4f} 400.0 0.050000 0.050000 Hydraprobe",
                "2020/12/28 12:00 5.0 G M",
                "2020/12/29 12:00 0.5 G M",
                "2020/12/30 12:00 5.0 G M",
                "2020/12/31 12:00 5.0 G M",
                "2021/01/01 12:00 5.0 G M",
                "2021/01/02 12:00 5.0 G M",
                "2021/01/03 12:00 5.0 G M",
            ]
            sm_stm.write_text("\n".join(sm_lines) + "\n", encoding="utf-8")
            ts_stm.write_text("\n".join(ts_lines) + "\n", encoding="utf-8")

            # 5. Run full local pipeline end-to-end
            process_all_satellite(cfg, overwrite=True)
            compile_ismn_to_parquet(cfg, overwrite=True)
            compile_total_ground(cfg, overwrite=True)
            meta_path = compile_all(cfg, overwrite=True)
            report = verify_compiled_dataset(cfg, check_4b=False)

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["n_days"], 7)
            self.assertIn("total_precipitation_hourly", meta["dynamic_base_names"])
            self.assertIn("total_precipitation_hourly", meta["step_4b_dyn"])
            self.assertEqual(report["valid_ismn_targets"], 5)  # 7 days minus 1 frozen minus 1 bad flag
            self.assertEqual(report["cosmos_rows"], 0)
            self.assertEqual(report["mesonet_rows"], 0)
            self.assertEqual(report["nan_pcts"]["prcp"], 0.0)  # leap-year Dec 31 was filled!
            self.assertEqual(report["nan_pcts"]["LST_Day_1km"], 0.0)
            self.assertEqual(report["nan_pcts"]["NDVI"], 0.0)


if __name__ == "__main__":
    unittest.main()
