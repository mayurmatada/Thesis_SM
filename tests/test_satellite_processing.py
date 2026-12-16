"""Unit tests for satellite reprojection, hydro-met derivations, QC masking, and smoothing."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import from_origin

from thesis_sm.config import ExtraSatelliteSpec, PipelineConfig
from thesis_sm.data.process_satellite import (
    _causal_ema_3d,
    fast_linear_interp_3d,
    process_daymet,
    process_extra_source,
    process_modis_lst,
    process_modis_nbar,
    process_polaris,
    process_smap,
    process_water_mask,
)
from thesis_sm.grid import MODIS_GEOREF_TAG, MODIS_SINU_R, MasterGrid


def _write_tif(path: Path, arr: np.ndarray, crs: str, transform: rasterio.Affine, descs=None, nodata=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c, h, w = arr.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=c,
        dtype=str(arr.dtype),
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(arr)
        if descs:
            for idx, d in enumerate(descs, start=1):
                dst.set_band_description(idx, d)


def _sinu_grid_for_bbox(bbox: tuple[float, float, float, float], res_m: float = 1000.0):
    w, s, e, n = bbox
    phi = np.deg2rad([s - 0.05, s - 0.05, n + 0.05, n + 0.05])
    lam = np.deg2rad([w - 0.05, e + 0.05, w - 0.05, e + 0.05])
    sx, sy = MODIS_SINU_R * lam * np.cos(phi), MODIS_SINU_R * phi
    minx, maxx, miny, maxy = float(sx.min()), float(sx.max()), float(sy.min()), float(sy.max())
    width = max(4, int(np.ceil((maxx - minx) / res_m)))
    height = max(4, int(np.ceil((maxy - miny) / res_m)))
    tf = from_origin(minx, maxy, res_m, res_m)
    crs = f"+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R={MODIS_SINU_R} +units=m +no_defs"
    return crs, tf, height, width


def _make_cfg(tmp_path: Path, start="2020-12-30", end="2021-01-02", **overrides) -> tuple[PipelineConfig, MasterGrid]:
    bbox = (-97.04, 38.00, -97.00, 38.04)
    payload = {
        "data_root": str(tmp_path / "Data"),
        "region": {"name": "SatUnit", "bbox": list(bbox), "crs": "auto", "resolution_m": 1000.0},
        "time": {"start_date": start, "end_date": end},
        "processing": {"strip_count": 2, "strip_pad": 2, "savgol_window": 3, "savgol_polyorder": 1},
    }
    payload.update(overrides)
    cfg = PipelineConfig.model_validate(payload)
    grid = MasterGrid.from_config(cfg)
    return cfg, grid


class TestTemporalSmoothingHelpers(unittest.TestCase):
    def test_fast_linear_interp_3d_respects_max_gap_and_edges(self) -> None:
        # Length 9: leading NaN, 2-day gap (<= max_gap=2 -> filled), 4-day gap (> max_gap=2 -> stays NaN)
        arr = np.array([np.nan, 1.0, np.nan, np.nan, 4.0, np.nan, np.nan, np.nan, 8.0], dtype="float32")[:, None, None]
        out = fast_linear_interp_3d(arr, max_gap=2)[:, 0, 0]
        self.assertTrue(np.isnan(out[0]))  # leading edge not extrapolated
        np.testing.assert_allclose(out[1:5], [1.0, 2.0, 3.0, 4.0], rtol=1e-5)
        self.assertTrue(np.isnan(out[5:8]).all())  # 3-day interior gap > max_gap=2 remains NaN
        self.assertAlmostEqual(float(out[8]), 8.0)

    def test_causal_ema_3d_is_strictly_causal_and_forward_fills(self) -> None:
        base = np.array([1.0, np.nan, 3.0, 5.0, 7.0], dtype="float32")[:, None, None]
        altered = base.copy()
        altered[3:, 0, 0] = 999.0  # drastically change future values

        ema_base = _causal_ema_3d(base, window=3)[:, 0, 0]
        ema_alt = _causal_ema_3d(altered, window=3)[:, 0, 0]

        # Causality: t=0,1,2 MUST be bitwise identical despite future perturbation at t>=3
        np.testing.assert_array_equal(ema_base[:3], ema_alt[:3])

        # Exact recurrence with alpha = 2 / (3 + 1) = 0.5 and forward-filled t=1 -> 1.0
        self.assertAlmostEqual(float(ema_base[0]), 1.0, places=5)
        self.assertAlmostEqual(float(ema_base[1]), 1.0, places=5)
        self.assertAlmostEqual(float(ema_base[2]), 0.5 * 3.0 + 0.5 * 1.0, places=5)
        self.assertAlmostEqual(float(ema_base[3]), 0.5 * 5.0 + 0.5 * 2.0, places=5)


class TestSatelliteProcessors(unittest.TestCase):
    def test_water_mask_and_polaris_theta_sat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid = _make_cfg(Path(tmp))
            w, s, e, n = cfg.region.bbox
            tf = from_origin(w - 0.02, n + 0.02, (e - w + 0.04) / 20, (n - s + 0.04) / 20)

            # Left half water (occurrence 95 > 80), right half land (occurrence 0)
            jrc = np.zeros((1, 20, 20), dtype="float32")
            jrc[0, :, :10] = 95.0
            _write_tif(cfg.raw_sat_dir / "JRC_Water" / "jrc_gsw_occurrence_30m.tif", jrc, "EPSG:4326", tf)

            with redirect_stdout(io.StringIO()):
                wmask = process_water_mask(cfg, grid, overwrite=True)
            self.assertTrue(wmask.any())
            self.assertTrue((~wmask).any())

            # POLARIS: bd_0_5 = 1.325 -> theta_sat = 1 - 1.325 / 2.65 = 0.50 on land, NaN on water
            pol = np.stack(
                [
                    np.full((20, 20), 40.0, dtype="float32"),
                    np.full((20, 20), 25.0, dtype="float32"),
                    np.full((20, 20), 1.325, dtype="float32"),
                    np.full((20, 20), -1.2, dtype="float32"),
                ],
                axis=0,
            )
            _write_tif(cfg.raw_sat_dir / "POLARIS" / "polaris_0_5_30m.tif", pol, "EPSG:4326", tf)
            with redirect_stdout(io.StringIO()):
                process_polaris(cfg, grid, wmask, overwrite=True)

            with rasterio.open(cfg.static_dir / "polaris_soil_1km.tif") as src:
                self.assertEqual(src.count, 5)
                self.assertEqual(src.descriptions[4], "theta_sat")
                theta_sat = src.read(5)
            np.testing.assert_allclose(theta_sat[~wmask], 0.50, atol=1e-4)
            self.assertTrue(np.isnan(theta_sat[wmask]).all())

    def test_smap_nodata_and_cross_year_dsmap_continuity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid = _make_cfg(Path(tmp), start="2020-12-30", end="2021-01-02")
            w, s, e, n = cfg.region.bbox
            tf = from_origin(w - 0.02, n + 0.02, (e - w + 0.04) / 6, (n - s + 0.04) / 6)
            wmask = np.zeros((grid.height, grid.width), dtype=bool)

            # 2020: Dec 30 = 0.20, Dec 31 = 0.25
            arr20 = np.stack([np.full((6, 6), 0.20, "float32"), np.full((6, 6), 0.25, "float32")])
            _write_tif(
                cfg.raw_sat_dir / "SMAP_L4" / "smap_l4_2020.tif",
                arr20,
                "EPSG:4326",
                tf,
                ["2020_12_30_sm_surface", "2020_12_31_sm_surface"],
            )
            # 2021: Jan 1 = 0.35 (dSMAP = +0.10 across year boundary!), Jan 2 = -9999 (nodata -> NaN)
            arr21 = np.stack([np.full((6, 6), 0.35, "float32"), np.full((6, 6), -9999.0, "float32")])
            _write_tif(
                cfg.raw_sat_dir / "SMAP_L4" / "smap_l4_2021.tif",
                arr21,
                "EPSG:4326",
                tf,
                ["2021_01_01_sm_surface", "2021_01_02_sm_surface"],
            )

            with redirect_stdout(io.StringIO()):
                process_smap(cfg, grid, wmask, overwrite=True)

            with xr.open_dataset(cfg.proc_sat_dir / "SMAP" / "smap_l4_1km_2020.nc") as ds20:
                self.assertTrue(np.isnan(ds20["dSMAP_1d"].values[0]).all())
                np.testing.assert_allclose(ds20["dSMAP_1d"].values[1], 0.05, atol=1e-5)

            with xr.open_dataset(cfg.proc_sat_dir / "SMAP" / "smap_l4_1km_2021.nc") as ds21:
                np.testing.assert_allclose(ds21["dSMAP_1d"].values[0], 0.10, atol=1e-5)
                self.assertTrue(np.isnan(ds21["sm_surface"].values[1]).all())

            # Re-running with overwrite=False after deleting only 2021 should STILL recover prev_last_smap from 2020!
            (cfg.proc_sat_dir / "SMAP" / "smap_l4_1km_2021.nc").unlink()
            with redirect_stdout(io.StringIO()):
                process_smap(cfg, grid, wmask, overwrite=False)
            with xr.open_dataset(cfg.proc_sat_dir / "SMAP" / "smap_l4_1km_2021.nc") as ds21_resumed:
                np.testing.assert_allclose(ds21_resumed["dSMAP_1d"].values[0], 0.10, atol=1e-5)

    def test_daymet_hydromet_math_and_leap_year_dec31_fill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 2020 is a leap year; Daymet omits 2020-12-31 -> should be midpoint(2020-12-30, 2021-01-01)
            cfg, grid = _make_cfg(Path(tmp), start="2020-12-29", end="2021-01-02")
            w, s, e, n = cfg.region.bbox
            tf = from_origin(w - 0.02, n + 0.02, (e - w + 0.04) / 6, (n - s + 0.04) / 6)
            wmask = np.zeros((grid.height, grid.width), dtype=bool)

            def write_daymet_year(fname: str, day_specs: list[tuple[str, float]]):
                bands, descs = [], []
                for d_str, prcp_val in day_specs:
                    tag = d_str.replace("-", "_")
                    vals = {"prcp": prcp_val, "tmax": 20.0, "tmin": 10.0, "srad": 200.0, "vp": 1000.0, "swe": 0.0}
                    for k, v in vals.items():
                        bands.append(np.full((6, 6), v, dtype="float32"))
                        descs.append(f"{tag}_{k}")
                _write_tif(cfg.raw_sat_dir / "Daymet_V4" / fname, np.stack(bands), "EPSG:4326", tf, descs)

            # 2020: Dec 29 prcp=10.0 (rain), Dec 30 prcp=0.0 (dry), Dec 31 OMITTED
            write_daymet_year("daymet_v4_2020.tif", [("2020-12-29", 10.0), ("2020-12-30", 0.0)])
            # 2021: Jan 1 prcp=4.0 (rain) -> midpoint for Dec 31 = 2.0 (rain!), Jan 2 prcp=0.0 (dry)
            write_daymet_year("daymet_v4_2021.tif", [("2021-01-01", 4.0), ("2021-01-02", 0.0)])

            with redirect_stdout(io.StringIO()):
                process_daymet(cfg, grid, wmask, overwrite=True)

            with xr.open_dataset(cfg.proc_sat_dir / "Daymet" / "daymet_1km_2020.nc") as ds20:
                self.assertEqual(ds20.sizes["time"], 3)
                # Dec 31 midpoint prcp = 0.5 * (0.0 + 4.0) = 2.0
                np.testing.assert_allclose(ds20["prcp"].values[2], 2.0, atol=1e-5)
                # days_since_rain: Dec 29 (10>=1 -> 0), Dec 30 (0<1 -> 1), Dec 31 (2>=1 -> 0)
                np.testing.assert_allclose(ds20["days_since_rain"].values[:, 0, 0], [0.0, 1.0, 0.0], atol=1e-5)
                # API_7d recurrence
                k7 = np.float32(np.exp(-1.0 / 7.0))
                a0 = 10.0
                a1 = k7 * a0 + 0.0
                a2 = k7 * a1 + 2.0
                np.testing.assert_allclose(ds20["API_7d"].values[:, 0, 0], [a0, a1, a2], rtol=1e-5)
                # VPD: t_mean=15 C, e_sat = 0.6108 * exp(17.27*15/252.3), vp=1000 Pa = 1.0 kPa
                exp_vpd = max(0.6108 * np.exp((17.27 * 15.0) / 252.3) - 1.0, 0.0)
                np.testing.assert_allclose(ds20["VPD"].values[0], exp_vpd, rtol=1e-4)
                # APEI = API_14d / (VPD_3d_mean + 0.1)
                np.testing.assert_allclose(
                    ds20["APEI"].values[2, 0, 0],
                    ds20["API_14d"].values[2, 0, 0] / (ds20["VPD_3d_mean"].values[2, 0, 0] + 0.1),
                    rtol=1e-5,
                )

            with xr.open_dataset(cfg.proc_sat_dir / "Daymet" / "daymet_1km_2021.nc") as ds21:
                # prcp_lag1 on Jan 1 must carry over Dec 31's filled prcp (2.0)
                np.testing.assert_allclose(ds21["prcp_lag1"].values[0], 2.0, atol=1e-5)
                # days_since_rain on Jan 1 (4.0>=1 -> 0), Jan 2 (0.0<1 -> 1)
                np.testing.assert_allclose(ds21["days_since_rain"].values[:, 0, 0], [0.0, 1.0], atol=1e-5)

    def test_modis_lst_qc_bitmask_and_terra_aqua_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid = _make_cfg(Path(tmp), start="2020-06-01", end="2020-06-03")
            sinu_crs, sinu_tf, sh, sw = _sinu_grid_for_bbox(cfg.region.bbox)
            wmask = np.zeros((grid.height, grid.width), dtype=bool)
            wmask[0, 0] = True  # one water pixel

            def write_lst(subdir: str, fname: str, day_records: list[tuple[str, int, int]]):
                bands, descs = [], []
                for d_str, lst_dn, qc_val in day_records:
                    tag = d_str.replace("-", "_")
                    for k, v in (
                        ("LST_Day_1km", lst_dn),
                        ("LST_Night_1km", lst_dn - 500),
                        ("QC_Day", qc_val),
                        ("QC_Night", qc_val),
                    ):
                        bands.append(np.full((sh, sw), v, dtype="int32"))
                        descs.append(f"{tag}_{k}")
                _write_tif(cfg.raw_sat_dir / subdir / fname, np.stack(bands), sinu_crs, sinu_tf, descs)

            # Day 1: both good (15000*0.02=300K, 14000*0.02=280K -> mean 290K)
            # Day 2: Terra bad QC (bits 0-1 == 0b10 = 2), Aqua good (14500*0.02=290K -> fallback 290K)
            # Day 3: both bad QC (0b11 = 3) -> NaN, lst_imputed_mask=1 on land, 0 on water
            write_lst("MODIS_MOD11A1", "mod11a1_2020.tif", [("2020-06-01", 15000, 0), ("2020-06-02", 15000, 2), ("2020-06-03", 15000, 3)])
            write_lst("MODIS_MYD11A1", "myd11a1_2020.tif", [("2020-06-01", 14000, 1), ("2020-06-02", 14500, 0), ("2020-06-03", 14500, 3)])

            with redirect_stdout(io.StringIO()):
                process_modis_lst(cfg, grid, wmask, overwrite=True)

            with xr.open_dataset(cfg.proc_sat_dir / "MODIS_LST" / "modis_lst_1km_2020.nc") as ds:
                self.assertEqual(ds.attrs.get("modis_georef"), MODIS_GEOREF_TAG)
                land = ~wmask
                np.testing.assert_allclose(ds["LST_Day_1km"].values[0][land], 290.0, atol=1e-3)
                np.testing.assert_allclose(ds["LST_Day_1km"].values[1][land], 290.0, atol=1e-3)
                self.assertTrue(np.isnan(ds["LST_Day_1km"].values[2][land]).all())
                self.assertTrue(np.isnan(ds["LST_Day_1km"].values[:, 0, 0]).all())  # water pixel always NaN
                # lst_imputed_mask: 0 on clear land days, 1 on cloudy land day, 0 on water
                self.assertEqual(int(ds["lst_imputed_mask"].values[0][land].sum()), 0)
                self.assertEqual(int(ds["lst_imputed_mask"].values[1][land].sum()), 0)
                self.assertTrue((ds["lst_imputed_mask"].values[2][land] == 1).all())
                self.assertEqual(int(ds["lst_imputed_mask"].values[2, 0, 0]), 0)

    def test_modis_nbar_ndvi_evi_and_causal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid = _make_cfg(
                Path(tmp),
                start="2020-06-01",
                end="2020-06-03",
                processing={"savgol_window": 3, "savgol_polyorder": 1, "nbar_causal": True},
            )
            sinu_crs, sinu_tf, sh, sw = _sinu_grid_for_bbox(cfg.region.bbox)
            wmask = np.zeros((grid.height, grid.width), dtype=bool)

            # red=0.1 (1000), nir=0.3 (3000), blue=0.05 (500) -> NDVI = 0.2/0.4 = 0.5
            # EVI = 2.5 * 0.2 / (0.3 + 0.6 - 0.375 + 1.0) = 0.5 / 1.525 = 0.32786885
            bands, descs = [], []
            for d_str in ("2020-06-01", "2020-06-02", "2020-06-03"):
                tag = d_str.replace("-", "_")
                for k, v in (
                    ("Nadir_Reflectance_Band1", 1000),
                    ("Nadir_Reflectance_Band2", 3000),
                    ("Nadir_Reflectance_Band3", 500),
                    ("BRDF_Albedo_Band_Mandatory_Quality_Band1", 0),
                    ("BRDF_Albedo_Band_Mandatory_Quality_Band2", 0),
                    ("BRDF_Albedo_Band_Mandatory_Quality_Band3", 0),
                ):
                    bands.append(np.full((sh, sw), v, dtype="int16"))
                    descs.append(f"{tag}_{k}")
            _write_tif(cfg.raw_sat_dir / "MODIS_MCD43A4" / "mcd43a4_2020_H1.tif", np.stack(bands), sinu_crs, sinu_tf, descs)

            with redirect_stdout(io.StringIO()):
                process_modis_nbar(cfg, grid, wmask, overwrite=True)

            with xr.open_dataset(cfg.proc_sat_dir / "MODIS_NBAR" / "modis_nbar_1km_2020.nc") as ds:
                self.assertEqual(ds.attrs.get("modis_georef"), MODIS_GEOREF_TAG)
                np.testing.assert_allclose(ds["NDVI"].values, 0.5, atol=1e-4)
                np.testing.assert_allclose(ds["EVI"].values, 0.5 / 1.525, atol=1e-4)
                np.testing.assert_allclose(ds["NDVI_smooth"].values, 0.5, atol=1e-4)

    def test_extra_source_static_and_dynamic_nodata_lte(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid = _make_cfg(Path(tmp), start="2020-06-01", end="2020-06-02")
            w, s, e, n = cfg.region.bbox
            tf = from_origin(w - 0.02, n + 0.02, (e - w + 0.04) / 6, (n - s + 0.04) / 6)
            wmask = np.zeros((grid.height, grid.width), dtype=bool)
            wmask[0, 0] = True

            # Extra static source
            st_spec = ExtraSatelliteSpec(
                name="LandCover",
                kind="static",
                gee_collection="ESA/WorldCover/v200",
                bands=["lc_class"],
                scale=30,
                resampling="nearest",
                nodata_lte=-1.0,
            )
            _write_tif(cfg.raw_sat_dir / "LandCover" / "landcover.tif", np.full((1, 6, 6), 40.0, "float32"), "EPSG:4326", tf)
            with redirect_stdout(io.StringIO()):
                process_extra_source(cfg, grid, wmask, st_spec, overwrite=True)
            with rasterio.open(cfg.static_dir / "landcover_1km.tif") as src:
                arr = src.read(1)
                self.assertEqual(src.descriptions[0], "lc_class")
            np.testing.assert_allclose(arr[~wmask], 40.0, atol=1e-4)
            self.assertTrue(np.isnan(arr[0, 0]))

            # Extra dynamic source with nodata_lte=-100
            dyn_spec = ExtraSatelliteSpec(
                name="CustomDyn",
                kind="dynamic",
                gee_collection="CUSTOM/DYN",
                bands=["flux"],
                scale=1000,
                nodata_lte=-100.0,
            )
            dyn_arr = np.stack([np.full((6, 6), 5.0, "float32"), np.full((6, 6), -999.0, "float32")])
            _write_tif(
                cfg.raw_sat_dir / "CustomDyn" / "customdyn_2020.tif",
                dyn_arr,
                "EPSG:4326",
                tf,
                ["2020_06_01_flux", "2020_06_02_flux"],
            )
            with redirect_stdout(io.StringIO()):
                process_extra_source(cfg, grid, wmask, dyn_spec, overwrite=True)
            with xr.open_dataset(cfg.proc_sat_dir / "CustomDyn" / "customdyn_1km_2020.nc") as ds:
                np.testing.assert_allclose(ds["flux"].values[0][~wmask], 5.0, atol=1e-4)
                self.assertTrue(np.isnan(ds["flux"].values[1]).all())

    def test_multi_tile_polaris_daymet_and_modis_nbar_full_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg, grid = _make_cfg(Path(tmp), start="2020-06-01", end="2020-06-01")
            wmask = np.zeros((grid.height, grid.width), dtype=bool)
            w_mid = grid.width // 2
            tf_l = grid.transform
            tf_r = rasterio.Affine(
                grid.transform.a, grid.transform.b, grid.transform.c + w_mid * grid.transform.a,
                grid.transform.d, grid.transform.e, grid.transform.f,
            )

            # 1) POLARIS split into 2 horizontal tiles
            pol_l = np.stack([np.full((grid.height, w_mid), v, dtype="float32") for v in (40.0, 20.0, 1.325, -1.0)])
            pol_r = np.stack([np.full((grid.height, grid.width - w_mid), v, dtype="float32") for v in (30.0, 30.0, 1.59, -1.5)])
            _write_tif(cfg.raw_sat_dir / "POLARIS" / "polaris_0_5_30m-0000000000-0000000000.tif", pol_l, grid.crs, tf_l)
            _write_tif(cfg.raw_sat_dir / "POLARIS" / "polaris_0_5_30m-0000000000-0000016384.tif", pol_r, grid.crs, tf_r)
            with redirect_stdout(io.StringIO()):
                process_polaris(cfg, grid, wmask, overwrite=True)
            with rasterio.open(cfg.static_dir / "polaris_soil_1km.tif") as src:
                sand = src.read(1)
            self.assertTrue(np.isfinite(sand).all())
            np.testing.assert_allclose(sand[:, :w_mid], 40.0, atol=1e-3)
            np.testing.assert_allclose(sand[:, w_mid:], 30.0, atol=1e-3)

            # 2) Daymet split into 2 horizontal tiles
            d_descs = [f"2020_06_01_{v}" for v in ("prcp", "tmax", "tmin", "srad", "vp", "swe")]
            dm_l = np.stack([np.full((grid.height, w_mid), v, dtype="float32") for v in (5.0, 25.0, 12.0, 200.0, 1000.0, 0.0)])
            dm_r = np.stack([np.full((grid.height, grid.width - w_mid), v, dtype="float32") for v in (12.0, 25.0, 12.0, 200.0, 1000.0, 0.0)])
            _write_tif(cfg.raw_sat_dir / "Daymet_V4" / "daymet_v4_2020-0000000000-0000000000.tif", dm_l, grid.crs, tf_l, d_descs)
            _write_tif(cfg.raw_sat_dir / "Daymet_V4" / "daymet_v4_2020-0000000000-0000000768.tif", dm_r, grid.crs, tf_r, d_descs)
            with redirect_stdout(io.StringIO()):
                process_daymet(cfg, grid, wmask, overwrite=True)
            with xr.open_dataset(cfg.proc_sat_dir / "Daymet" / "daymet_1km_2020.nc") as ds_dm:
                prcp = ds_dm["prcp"].values[0]
            self.assertTrue(np.isfinite(prcp).all())
            np.testing.assert_allclose(prcp[:, :w_mid], 5.0, atol=1e-3)
            np.testing.assert_allclose(prcp[:, w_mid:], 12.0, atol=1e-3)

            # 3) MODIS NBAR split into 2 horizontal tiles
            n_descs = [
                "2020_06_01_Nadir_Reflectance_Band1",
                "2020_06_01_Nadir_Reflectance_Band2",
                "2020_06_01_Nadir_Reflectance_Band3",
                "2020_06_01_BRDF_Albedo_Band_Mandatory_Quality_Band1",
                "2020_06_01_BRDF_Albedo_Band_Mandatory_Quality_Band2",
                "2020_06_01_BRDF_Albedo_Band_Mandatory_Quality_Band3",
            ]
            nb_l = np.stack([np.full((grid.height, w_mid), v, dtype="int16") for v in (1000, 3000, 500, 0, 0, 0)])
            nb_r = np.stack([np.full((grid.height, grid.width - w_mid), v, dtype="int16") for v in (1000, 5000, 500, 0, 0, 0)])
            _write_tif(cfg.raw_sat_dir / "MODIS_MCD43A4" / "mcd43a4_2020_H1-0000000000-0000000000.tif", nb_l, grid.crs, tf_l, n_descs)
            _write_tif(cfg.raw_sat_dir / "MODIS_MCD43A4" / "mcd43a4_2020_H1-0000000000-0000001536.tif", nb_r, grid.crs, tf_r, n_descs)
            with redirect_stdout(io.StringIO()):
                process_modis_nbar(cfg, grid, wmask, overwrite=True)
            with xr.open_dataset(cfg.proc_sat_dir / "MODIS_NBAR" / "modis_nbar_1km_2020.nc") as ds_nb:
                ndvi = ds_nb["NDVI"].values[0]
            self.assertTrue(np.isfinite(ndvi).all())
            np.testing.assert_allclose(ndvi[:, :w_mid], 0.5, atol=1e-3)
            np.testing.assert_allclose(ndvi[:, w_mid:], 4.0 / 6.0, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
