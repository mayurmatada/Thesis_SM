"""Tests for MasterGrid, datum-safe MODIS Sinusoidal warping, and io_utils."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling

from thesis_sm.config import PipelineConfig
from thesis_sm.grid import (
    MODIS_GEOREF_ATTRS,
    MODIS_SINU_R,
    MasterGrid,
    check_modis_georef,
    fix_spherical_crs,
    is_sinusoidal,
)
from thesis_sm.io_utils import (
    apply_skew_transform,
    find_raw_tifs,
    index_geotiff_bands,
    is_valid_nc,
    make_xr_dataset,
    parse_resampling,
    save_nc,
)


def _make_test_grid(bbox=(-97.10, 36.00, -97.00, 36.10)) -> MasterGrid:
    cfg = PipelineConfig.model_validate(
        {
            "region": {
                "name": "GridTest",
                "bbox": list(bbox),
                "crs": "EPSG:32614",
                "resolution_m": 1000.0,
                "grid_shape": None,
            },
            "time": {"start_date": "2020-01-01", "end_date": "2020-01-02"},
        }
    )
    return MasterGrid.from_config(cfg)


def _make_sinu_raster_for_grid(grid: MasterGrid, res_m: float = 500.0):
    """Build a Sinusoidal raster covering `grid` where pixel values encode exact WGS84 latitude."""
    west, south, east, north = grid.bbox_wgs84
    lons = np.array([west - 0.15, east + 0.15, west - 0.15, east + 0.15])
    lats = np.array([south - 0.15, south - 0.15, north + 0.15, north + 0.15])
    phi = np.deg2rad(lats)
    lam = np.deg2rad(lons)
    sx = MODIS_SINU_R * lam * np.cos(phi)
    sy = MODIS_SINU_R * phi

    minx, maxx = float(sx.min()), float(sx.max())
    miny, maxy = float(sy.min()), float(sy.max())
    width = int(np.ceil((maxx - minx) / res_m))
    height = int(np.ceil((maxy - miny) / res_m))
    tf = from_origin(minx, maxy, res_m, res_m)
    sinu_crs = CRS.from_proj4(f"+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R={MODIS_SINU_R} +units=m +no_defs")

    # Pixel center coordinates in Sinusoidal meters -> exact spherical lat/lon
    cols = np.arange(width) + 0.5
    rows = np.arange(height) + 0.5
    xs = minx + cols * res_m
    ys = maxy - rows * res_m
    xx, yy = np.meshgrid(xs, ys)
    lat_grid = np.rad2deg(yy / MODIS_SINU_R).astype("float32")
    lon_grid = np.rad2deg(xx / (MODIS_SINU_R * np.cos(yy / MODIS_SINU_R))).astype("float32")
    return sinu_crs, tf, lat_grid, lon_grid


class TestMasterGrid(unittest.TestCase):
    def test_from_tif_roundtrip_matches_from_config(self) -> None:
        grid = _make_test_grid()
        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "master_grid.tif"
            grid.save_master_tif(tif)
            loaded = MasterGrid.from_tif(tif, bbox_wgs84=grid.bbox_wgs84)
            self.assertEqual(loaded.crs, grid.crs)
            self.assertEqual((loaded.height, loaded.width), (grid.height, grid.width))
            self.assertEqual(loaded.transform, grid.transform)
            np.testing.assert_allclose(loaded.x_coords, grid.x_coords)
            np.testing.assert_allclose(loaded.y_coords, grid.y_coords)

            # Also test from_tif when bbox_wgs84 is omitted (auto-computed)
            loaded_auto = MasterGrid.from_tif(tif)
            self.assertLess(loaded_auto.bbox_wgs84[0], loaded_auto.bbox_wgs84[2])
            self.assertLess(loaded_auto.bbox_wgs84[1], loaded_auto.bbox_wgs84[3])

    def test_padding_helpers(self) -> None:
        grid = _make_test_grid()
        h_pad, w_pad = grid.padded_shape(16)
        self.assertEqual(h_pad % 16, 0)
        self.assertEqual(w_pad % 16, 0)
        self.assertGreaterEqual(h_pad, grid.height)
        self.assertGreaterEqual(w_pad, grid.width)

        pl_l, pl_r, pl_t, pl_b = grid.pad_tuple(16)
        self.assertEqual(grid.width + pl_l + pl_r, w_pad)
        self.assertEqual(grid.height + pl_t + pl_b, h_pad)

        # Exact multiple yields zero padding
        cfg_exact = PipelineConfig.model_validate(
            {
                "region": {
                    "name": "Exact",
                    "bbox": [-97.1, 36.0, -97.0, 36.1],
                    "crs": "EPSG:32614",
                    "grid_shape": [32, 48],
                },
                "time": {"start_date": "2020-01-01", "end_date": "2020-01-02"},
            }
        )
        g_exact = MasterGrid.from_config(cfg_exact)
        self.assertEqual(g_exact.padded_shape(16), (32, 48))
        self.assertEqual(g_exact.pad_tuple(16), (0, 0, 0, 0))

    def test_lonlat_to_rowcol_exact_pixel_centers(self) -> None:
        grid = _make_test_grid()
        transformer = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
        test_rows = np.array([0, 1, grid.height // 2, grid.height - 1])
        test_cols = np.array([0, 2, grid.width // 2, grid.width - 1])
        xs = grid.x_coords[test_cols]
        ys = grid.y_coords[test_rows]
        lons, lats = transformer.transform(xs, ys)

        got_rows, got_cols = grid.lonlat_to_rowcol(np.asarray(lons), np.asarray(lats))
        np.testing.assert_array_equal(got_rows, test_rows)
        np.testing.assert_array_equal(got_cols, test_cols)

    def test_crs_helpers(self) -> None:
        sinu = CRS.from_proj4(f"+proj=sinu +lon_0=0 +R={MODIS_SINU_R} +units=m +no_defs")
        self.assertTrue(is_sinusoidal(sinu))
        self.assertFalse(is_sinusoidal(CRS.from_epsg(4326)))
        self.assertFalse(is_sinusoidal(CRS.from_epsg(32614)))
        self.assertFalse(is_sinusoidal(None))

        # fix_spherical_crs adds +nadgrids=@null to bare spherical CRS, leaves WGS84 unchanged
        fixed_sinu = fix_spherical_crs(sinu)
        self.assertIn("nadgrids=@null", fixed_sinu.to_proj4())
        wgs = CRS.from_epsg(4326)
        self.assertEqual(fix_spherical_crs(wgs), wgs)

    def test_sinusoidal_warp_has_no_datum_shift_and_respects_nodata(self) -> None:
        """Critical regression test: MODIS Sinusoidal warp must NOT suffer the ~17.6 km PROJ datum shift."""
        grid = _make_test_grid()
        sinu_crs, sinu_tf, lat_src, lon_src = _make_sinu_raster_for_grid(grid, res_m=500.0)

        # Compute exact expected WGS84 lat/lon at MasterGrid pixel centers
        transformer = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
        xx, yy = np.meshgrid(grid.x_coords, grid.y_coords)
        exp_lon, exp_lat = transformer.transform(xx, yy)

        src_stack = np.stack([lat_src, lon_src], axis=0)
        for mode, tol_deg in (
            (Resampling.bilinear, 0.002),  # < ~200 m (datum shift bug would be ~0.16 deg = 17.6 km!)
            (Resampling.average, 0.003),
            (Resampling.nearest, 0.005),
        ):
            with self.subTest(resampling=mode):
                warped = grid.reproject_batch(src_stack, sinu_crs, sinu_tf, resampling=mode)
                self.assertEqual(warped.shape, (2, grid.height, grid.width))
                self.assertFalse(np.isnan(warped).any())
                max_lat_err = float(np.max(np.abs(warped[0] - exp_lat)))
                max_lon_err = float(np.max(np.abs(warped[1] - exp_lon)))
                self.assertLess(max_lat_err, tol_deg)
                self.assertLess(max_lon_err, tol_deg)

        # Nodata sentinel should be masked out, not averaged into valid values
        const_src = np.full_like(lat_src, 290.0)
        const_src[:, : const_src.shape[1] // 3] = -9999.0
        warped_nd = grid.reproject_2d(
            const_src, sinu_crs, sinu_tf, src_nodata=-9999.0, resampling=Resampling.bilinear
        )
        finite_vals = warped_nd[np.isfinite(warped_nd)]
        self.assertGreater(finite_vals.size, 0)
        np.testing.assert_allclose(finite_vals, 290.0, atol=1e-4)

        # Unsupported resampling raises ValueError
        with self.assertRaises(ValueError):
            grid.reproject_batch(src_stack, sinu_crs, sinu_tf, resampling=Resampling.cubic)

    def test_check_modis_georef(self) -> None:
        grid = _make_test_grid()
        sinu_crs, sinu_tf, lat_src, _ = _make_sinu_raster_for_grid(grid, res_m=1000.0)
        with tempfile.TemporaryDirectory() as tmp:
            wgs_tif = Path(tmp) / "wgs.tif"
            with rasterio.open(
                wgs_tif,
                "w",
                driver="GTiff",
                height=4,
                width=4,
                count=1,
                dtype="float32",
                crs="EPSG:4326",
                transform=from_origin(-98.0, 37.0, 0.01, 0.01),
            ) as dst:
                dst.write(np.ones((1, 4, 4), dtype="float32"))
            res_wgs = check_modis_georef(wgs_tif)
            self.assertFalse(res_wgs["is_sinusoidal"])

            sinu_tif = Path(tmp) / "sinu.tif"
            with rasterio.open(
                sinu_tif,
                "w",
                driver="GTiff",
                height=lat_src.shape[0],
                width=lat_src.shape[1],
                count=1,
                dtype="float32",
                crs=sinu_crs,
                transform=sinu_tf,
            ) as dst:
                dst.write(lat_src[None, :, :])
            res_sinu = check_modis_georef(sinu_tif)
            self.assertTrue(res_sinu["is_sinusoidal"])
            self.assertEqual(len(res_sinu["d_north_m"]), 3)


class TestIoUtils(unittest.TestCase):
    def test_find_raw_tifs_flat_nested_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(find_raw_tifs(root / "does_not_exist", "*.tif"), [])
            (root / "a_2020.tif").write_bytes(b"x")
            sub = root / "SMAP"
            sub.mkdir()
            (sub / "b_2020.tif").write_bytes(b"x")
            found = find_raw_tifs(root, "*2020*.tif")
            self.assertEqual([p.name for p in found], ["b_2020.tif", "a_2020.tif"])

    def test_parse_resampling(self) -> None:
        self.assertEqual(parse_resampling("BILINEAR"), Resampling.bilinear)
        self.assertEqual(parse_resampling("average"), Resampling.average)
        self.assertEqual(parse_resampling("Nearest"), Resampling.nearest)
        with self.assertRaises(ValueError):
            parse_resampling("lanczos")

    def test_index_geotiff_bands_from_descriptions_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "stack.tif"
            descs = [
                "2020_01_01_tmax",
                "2020_01_01_tmax_adj",
                "no_date_here",
                "20200102_tmax",
            ]
            with rasterio.open(
                tif,
                "w",
                driver="GTiff",
                height=2,
                width=2,
                count=len(descs),
                dtype="float32",
                crs="EPSG:4326",
                transform=from_origin(-98.0, 37.0, 0.1, 0.1),
            ) as dst:
                dst.write(np.zeros((len(descs), 2, 2), dtype="float32"))
                for i, d in enumerate(descs, start=1):
                    dst.set_band_description(i, d)

            # Longest-first matching distinguishes tmax_adj from tmax and skips undated bands
            df = index_geotiff_bands(tif, ["tmax", "tmax_adj"])
            self.assertEqual(len(df), 3)
            self.assertEqual(df["band_idx"].tolist(), [1, 2, 4])
            self.assertEqual(df["var"].tolist(), ["tmax", "tmax_adj", "tmax"])
            self.assertEqual(df["date"].tolist(), ["2020-01-01", "2020-01-01", "2020-01-02"])

            # Manifest CSV takes precedence when present and non-empty
            manifest = Path(tmp) / "manifest.csv"
            pd.DataFrame(
                [
                    {"stacked_band_name": "20200102_tmax", "date": "2020-01-02", "band": "tmax"},
                    {"stacked_band_name": "2020_01_01_tmax", "date": "2020-01-01", "band": "tmax"},
                ]
            ).to_csv(manifest, index=False)
            df_m = index_geotiff_bands(tif, ["tmax"], manifest_csv=manifest)
            self.assertEqual(df_m["band_idx"].tolist(), [4, 1])
            self.assertEqual(df_m["date"].tolist(), ["2020-01-02", "2020-01-01"])

    def test_save_nc_and_is_valid_nc(self) -> None:
        grid = _make_test_grid()
        dates = pd.date_range("2020-01-01", periods=3, freq="D")
        ds = make_xr_dataset(
            grid,
            {"LST_Day_1km": np.full((3, grid.height, grid.width), 295.0, dtype="float32")},
            dates,
            attrs=MODIS_GEOREF_ATTRS,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_nc = Path(tmp) / "nested" / "test.nc"
            save_nc(ds, out_nc)
            self.assertTrue(out_nc.exists())
            self.assertFalse(out_nc.with_name(out_nc.name + ".tmp").exists())
            self.assertTrue(is_valid_nc(out_nc, "LST_Day_1km", MODIS_GEOREF_ATTRS))
            self.assertFalse(is_valid_nc(out_nc, "MISSING_VAR", MODIS_GEOREF_ATTRS))
            self.assertFalse(is_valid_nc(out_nc, "LST_Day_1km", {"modis_georef": "wrong"}))

            tiny = Path(tmp) / "tiny.nc"
            tiny.write_bytes(b"corrupt")
            self.assertFalse(is_valid_nc(tiny, "LST_Day_1km"))

    def test_apply_skew_transform(self) -> None:
        arr = np.array([-5.0, 0.0, 1.0, 10.0], dtype="float32")
        out_log1p = apply_skew_transform(arr, "prcp", {"prcp"}, set())
        np.testing.assert_allclose(out_log1p, np.log1p([0.0, 0.0, 1.0, 10.0]), rtol=1e-6)

        out_log = apply_skew_transform(arr, "ksat_0_5", set(), {"ksat_0_5"})
        np.testing.assert_allclose(out_log, np.log([1e-6, 1e-6, 1.0, 10.0]), rtol=1e-6)

        out_raw = apply_skew_transform(arr, "tmax", {"prcp"}, {"ksat_0_5"})
        np.testing.assert_array_equal(out_raw, arr)


if __name__ == "__main__":
    unittest.main()
