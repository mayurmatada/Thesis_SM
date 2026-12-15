"""Tests for configuration validation, YAML loading, and satellite dataset registry."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from thesis_sm.config import (
    ExtraSatelliteSpec,
    GEEConfig,
    PipelineConfig,
    RegionConfig,
    TimeConfig,
    load_config,
)
from thesis_sm.data.registry import (
    BUILTIN_SOURCES,
    get_active_sources,
    get_dynamic_compile_specs,
    spec_to_source,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRegionConfig(unittest.TestCase):
    def test_invalid_bbox_rejected(self) -> None:
        bad_bboxes = [
            (-95.0, 36.0, -96.0, 37.0),  # west > east
            (-98.0, 37.0, -96.0, 36.0),  # south > north
            (-98.0, 36.0, -98.0, 37.0),  # zero width
            (-181.0, 36.0, -96.0, 37.0),  # lon out of range
            (-98.0, -91.0, -96.0, 37.0),  # lat out of range
            (-98.0, 36.0, -96.0, 91.0),  # north > 90
        ]
        for bbox in bad_bboxes:
            with self.subTest(bbox=bbox):
                with self.assertRaises(ValidationError):
                    RegionConfig(name="Bad", bbox=bbox)

    def test_non_positive_resolution_rejected(self) -> None:
        for res in (0.0, -500.0):
            with self.subTest(resolution_m=res):
                with self.assertRaises(ValidationError):
                    RegionConfig(name="Bad", bbox=(-98.0, 36.0, -97.0, 37.0), resolution_m=res)

    def test_resolved_crs_auto_hemispheres_and_explicit(self) -> None:
        # Northern hemisphere, Oklahoma (~-97.25 lon -> UTM zone 14N)
        north = RegionConfig(name="OK", bbox=(-98.8, 35.8, -95.7, 37.3), crs="auto")
        self.assertEqual(north.resolved_crs(), "EPSG:32614")

        # Southern hemisphere, eastern Australia (~147.0 lon -> UTM zone 55S)
        south = RegionConfig(name="Murray", bbox=(146.0, -36.0, 148.0, -34.0), crs="auto")
        self.assertEqual(south.resolved_crs(), "EPSG:32755")

        # Explicit CRS is returned verbatim
        explicit = RegionConfig(name="Custom", bbox=(-98.0, 36.0, -97.0, 37.0), crs="EPSG:5070")
        self.assertEqual(explicit.resolved_crs(), "EPSG:5070")

    def test_resolved_task_prefix(self) -> None:
        self.assertEqual(
            RegionConfig(name="Kansas_West-01", bbox=(-99.0, 37.0, -98.0, 38.0)).resolved_task_prefix(),
            "KANS",
        )
        self.assertEqual(
            RegionConfig(name="Oklahoma", task_prefix="OK", bbox=(-99.0, 37.0, -98.0, 38.0)).resolved_task_prefix(),
            "OK",
        )
        self.assertEqual(
            RegionConfig(name="---", bbox=(-99.0, 37.0, -98.0, 38.0)).resolved_task_prefix(),
            "REG",
        )

    def test_resolved_grid_shape_explicit_vs_auto(self) -> None:
        explicit = RegionConfig(name="OK", bbox=(-98.8, 35.8, -95.7, 37.3), grid_shape=(10, 20))
        self.assertEqual(explicit.resolved_grid_shape(), (10, 20))

        auto_cfg = RegionConfig(name="Small", bbox=(-97.1, 36.0, -97.0, 36.1), resolution_m=1000.0)
        h, w = auto_cfg.resolved_grid_shape()
        self.assertGreaterEqual(h, 10)
        self.assertGreaterEqual(w, 8)

    def test_smap_9km_outward_snap_and_idempotence(self) -> None:
        from thesis_sm.grid import snap_bbox_to_smap_9km

        raw = (-98.8, 35.8, -95.7, 37.3)
        cfg = RegionConfig(name="Snapped", bbox=raw)
        w, s, e, n = cfg.bbox
        self.assertLessEqual(w, raw[0] + 1e-7)
        self.assertLessEqual(s, raw[1] + 1e-7)
        self.assertGreaterEqual(e, raw[2] - 1e-7)
        self.assertGreaterEqual(n, raw[3] - 1e-7)

        # Strictly idempotent
        snapped_twice = snap_bbox_to_smap_9km(cfg.bbox)
        for a, b in zip(cfg.bbox, snapped_twice):
            self.assertAlmostEqual(a, b, places=7)

        # Legacy Oklahoma config preserves exact locked bbox & grid_shape
        ok_cfg = load_config("configs/oklahoma.yaml")
        self.assertFalse(ok_cfg.region.snap_to_smap_9km)
        self.assertEqual(ok_cfg.region.bbox, (-98.8, 35.8, -95.7, 37.3))
        self.assertEqual(ok_cfg.region.resolved_grid_shape(), (167, 278))


class TestTimeConfig(unittest.TestCase):
    def test_invalid_dates_and_times_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            TimeConfig(start_date="2022-01-05", end_date="2022-01-01")
        with self.assertRaises(ValidationError):
            TimeConfig(start_date="2022-01-01", end_date="2022-01-02", target_utc_time="25:00")
        with self.assertRaises(ValidationError):
            TimeConfig(start_date="2022-01-01", end_date="2022-01-02", target_utc_time="12:60")
        with self.assertRaises(ValidationError):
            TimeConfig(start_date="2022-01-01", end_date="2022-01-02", target_utc_time="1230")
        with self.assertRaises(ValidationError):
            TimeConfig(
                start_date="2022-01-01",
                end_date="2022-01-02",
                overpass_window_utc=("14:00", "10:00"),
            )

    def test_year_windows_and_minutes(self) -> None:
        tc = TimeConfig(
            start_date="2020-02-28",
            end_date="2022-03-02",
            target_utc_time="12:30",
            overpass_window_utc=("10:30", "13:30"),
        )
        self.assertEqual(tc.years(), [2020, 2021, 2022])
        self.assertEqual(tc.year_window(2020), ("2020-02-28", "2021-01-01"))
        self.assertEqual(tc.year_window(2021), ("2021-01-01", "2022-01-01"))
        self.assertEqual(tc.year_window(2022), ("2022-01-01", "2022-03-03"))
        self.assertEqual(tc.year_inclusive_range(2020), ("2020-02-28", "2020-12-31"))
        self.assertEqual(tc.year_inclusive_range(2022), ("2022-01-01", "2022-03-02"))
        self.assertEqual(tc.target_minutes_utc(), 750)
        self.assertEqual(tc.overpass_minutes_utc(), (630, 810))

    def test_single_day_window(self) -> None:
        tc = TimeConfig(start_date="2020-02-29", end_date="2020-02-29")
        self.assertEqual(tc.years(), [2020])
        self.assertEqual(tc.year_window(2020), ("2020-02-29", "2020-03-01"))
        self.assertEqual(tc.year_inclusive_range(2020), ("2020-02-29", "2020-02-29"))


class TestPipelineConfigAndYaml(unittest.TestCase):
    def test_oklahoma_and_template_configs_load_with_scientific_invariants(self) -> None:
        ok = load_config(REPO_ROOT / "configs" / "oklahoma.yaml")
        self.assertEqual(ok.compile.log_static_channels, [])
        self.assertIn("COSMOS", ok.ground.excluded_networks)
        self.assertIn("PBO_H2O", ok.ground.excluded_networks)
        self.assertEqual(ok.ground.frozen_temp_thresh_c, 1.5)
        self.assertTrue(any(h.name == "mesonet" for h in ok.ground.extra_holdouts))
        self.assertIn("Mesonet", ok.ground.primary_networks)
        self.assertNotIn("COSMOS", ok.ground.primary_networks)

        tpl = load_config(REPO_ROOT / "configs" / "template_region.yaml")
        self.assertEqual(tpl.compile.log_static_channels, [])
        self.assertEqual(tpl.ground.primary_networks, "auto")
        self.assertEqual(tpl.drive_folder, "Kansas_Example_Satellite_Raw")

    def test_gee_project_id_env_fallback(self) -> None:
        with patch.dict(os.environ, {"GEE_PROJECT_ID": "env-proj"}, clear=False):
            self.assertEqual(GEEConfig(project_id=None).resolved_project_id(), "env-proj")
            self.assertEqual(GEEConfig(project_id="explicit-proj").resolved_project_id(), "explicit-proj")

    def test_gee_phase3c_config_fields_and_validation(self) -> None:
        default_gee = GEEConfig()
        self.assertEqual(default_gee.polaris_scale_m, 30)
        self.assertFalse(default_gee.jrc_pre_reduce)
        self.assertEqual(default_gee.jrc_reduce_scale_m, 250)
        self.assertEqual(default_gee.reuse_raw_dirs, [])

        custom_gee = GEEConfig(
            polaris_scale_m=90,
            jrc_pre_reduce=True,
            jrc_reduce_scale_m=500,
            reuse_raw_dirs=[Path("Data/Oklahoma/Raw_Satellite")],
        )
        self.assertEqual(custom_gee.polaris_scale_m, 90)
        self.assertTrue(custom_gee.jrc_pre_reduce)
        self.assertEqual(custom_gee.jrc_reduce_scale_m, 500)
        self.assertEqual(custom_gee.reuse_raw_dirs, [Path("Data/Oklahoma/Raw_Satellite")])

        with self.assertRaises(ValidationError):
            GEEConfig(polaris_scale_m=0)
        with self.assertRaises(ValidationError):
            GEEConfig(jrc_reduce_scale_m=-10)

    def test_path_properties_and_overrides(self) -> None:
        cfg = PipelineConfig.model_validate(
            {
                "region": {"name": "TestReg", "bbox": [-98.0, 36.0, -97.0, 37.0]},
                "time": {"start_date": "2020-01-01", "end_date": "2020-01-05"},
                "ground": {"ismn_raw_dir": "/custom/ismn"},
                "gee": {"drive_folder": "CustomDrive"},
            }
        )
        self.assertEqual(cfg.ismn_raw_dir, Path("/custom/ismn"))
        self.assertEqual(cfg.drive_folder, "CustomDrive")
        self.assertEqual(cfg.compiled_dir, Path("Data/TestReg/Compiled"))


class TestRegistry(unittest.TestCase):
    def _base_cfg(self, enabled=None, extra_sources=None) -> PipelineConfig:
        payload = {
            "region": {"name": "Reg", "bbox": [-98.0, 36.0, -97.0, 37.0]},
            "time": {"start_date": "2020-01-01", "end_date": "2020-01-05"},
            "datasets": {},
        }
        if enabled is not None:
            payload["datasets"]["enabled"] = enabled
        if extra_sources is not None:
            payload["datasets"]["extra_sources"] = extra_sources
        return PipelineConfig.model_validate(payload)

    def test_unknown_builtin_dataset_raises_key_error(self) -> None:
        cfg = self._base_cfg(enabled=["POLARIS", "NON_EXISTENT_SAT"])
        with self.assertRaises(KeyError):
            get_active_sources(cfg)

    def test_spec_to_source_static_and_dynamic(self) -> None:
        static_spec = ExtraSatelliteSpec(
            name="LandCover",
            kind="static",
            gee_collection="ESA/WorldCover/v200",
            bands=["Map"],
            scale=10,
            resampling="nearest",
        )
        s_src = spec_to_source(static_spec)
        self.assertEqual(s_src.nc_folder, "Static")
        self.assertTrue(s_src.is_extra)
        self.assertEqual(s_src.output_vars, ("Map",))

        dyn_spec = ExtraSatelliteSpec(
            name="ERA5_Wind",
            kind="dynamic",
            gee_collection="ECMWF/ERA5_LAND/HOURLY",
            bands=["u_component", "v_component"],
            scale=11132,
        )
        d_src = spec_to_source(dyn_spec)
        self.assertEqual(d_src.nc_folder, "ERA5_Wind")
        self.assertEqual(d_src.nc_pattern, "era5_wind_1km_{year}.nc")

    def test_dynamic_compile_specs_respect_enabled_and_compile_flag(self) -> None:
        # Only SMAP + MOD11A1 (without MYD11A1) -> MODIS_LST should NOT be compiled
        cfg = self._base_cfg(
            enabled=["SMAP_L4", "MODIS_MOD11A1"],
            extra_sources=[
                {
                    "name": "ExtraIn",
                    "kind": "dynamic",
                    "gee_collection": "X/Y",
                    "bands": ["var_a"],
                    "scale": 1000,
                    "compile_into_base": True,
                },
                {
                    "name": "ExtraOut",
                    "kind": "dynamic",
                    "gee_collection": "X/Y",
                    "bands": ["var_b"],
                    "scale": 1000,
                    "compile_into_base": False,
                },
                {
                    "name": "ExtraStatic",
                    "kind": "static",
                    "gee_collection": "X/Z",
                    "bands": ["st_a"],
                    "scale": 30,
                },
            ],
        )
        specs = get_dynamic_compile_specs(cfg)
        var_names = [s[2] for s in specs]
        self.assertEqual(var_names, ["sm_surface", "dSMAP_1d", "var_a"])

        # Enabling both MOD11A1 and MYD11A1 adds MODIS_LST variables
        cfg_both = self._base_cfg(enabled=["MODIS_MOD11A1", "MODIS_MYD11A1"])
        var_names_both = [s[2] for s in get_dynamic_compile_specs(cfg_both)]
        self.assertEqual(var_names_both, ["LST_Day_1km", "LST_Night_1km", "lst_imputed_mask"])

    def test_all_builtin_sources_have_consistent_metadata(self) -> None:
        for name, src in BUILTIN_SOURCES.items():
            self.assertEqual(src.name, name)
            self.assertGreater(src.scale, 0)
            self.assertTrue(len(src.bands) > 0)
            self.assertTrue(len(src.output_vars) > 0)

    def test_merged_all_sources_and_s1_float_registry(self) -> None:
        self.assertEqual(BUILTIN_SOURCES["Sentinel1_SAR"].gee_collection, "COPERNICUS/S1_GRD_FLOAT")
        for key in ("MODIS_MCD43A4_ALL", "SMAP_L4_ALL", "ERA5_Land_ALL"):
            self.assertIn(key, BUILTIN_SOURCES)
            self.assertTrue(BUILTIN_SOURCES[key].compile_into_base)

        self.assertEqual(len(BUILTIN_SOURCES["MODIS_MCD43A4_ALL"].bands), 10)
        self.assertEqual(len(BUILTIN_SOURCES["SMAP_L4_ALL"].bands), 8)
        self.assertEqual(len(BUILTIN_SOURCES["ERA5_Land_ALL"].bands), 7)

        cfg_all = self._base_cfg(enabled=["SMAP_L4_ALL", "ERA5_Land_ALL", "MODIS_MCD43A4_ALL"])
        var_names = [s[2] for s in get_dynamic_compile_specs(cfg_all)]
        self.assertEqual(
            var_names,
            [
                "sm_surface",
                "dSMAP_1d",
                "NDVI",
                "EVI",
                "NDVI_smooth",
                "EVI_smooth",
                "skin_temperature",
                "snow_cover",
            ],
        )

    def test_ground_ismn_parquet_override(self) -> None:
        default_cfg = PipelineConfig(
            region=RegionConfig(name="TestReg", bbox=(-98.0, 36.0, -97.0, 37.0)),
            time=TimeConfig(start_date="2020-01-01", end_date="2020-01-02"),
        )
        self.assertEqual(
            default_cfg.ismn_parquet,
            default_cfg.ground_dir / "ISMN_ground_data.parquet",
        )

        custom_path = Path("Data/Shared/Ground_SM/ISMN_ground_data.parquet")
        override_cfg = PipelineConfig(
            region=RegionConfig(name="TestReg", bbox=(-98.0, 36.0, -97.0, 37.0)),
            time=TimeConfig(start_date="2020-01-01", end_date="2020-01-02"),
            ground={"ismn_parquet": custom_path, "ismn_raw_dir": Path("Data/Shared/Ground_SM/ISMN")},
        )
        self.assertEqual(override_cfg.ismn_parquet, custom_path)
        self.assertEqual(override_cfg.resolved_ismn_raw_dir(), Path("Data/Shared/Ground_SM/ISMN"))


if __name__ == "__main__":
    unittest.main()
