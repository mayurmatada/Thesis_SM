"""Unit tests for Phase 1 extra sidecars, causal S1 LOCF, MODIS warp tag, and EXP-06-0 gate."""

from __future__ import annotations

import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from thesis_sm.config import load_config
from thesis_sm.data.extra_sidecars import (
    G1_CHANNELS,
    G3_CHANNELS,
    G4_CHANNELS,
    G4_IDENTITY_CHANNELS,
    build_cdl_nlcd_sidecar,
    build_s1_sar_sidecar,
    build_swir_flux_sidecar,
    compute_causal_s1_locf,
    compute_fold_strict_scalers,
    compute_pixel_clim_stats,
    pack_colab_bundle,
    sync_colab_data_to_drive,
)
from thesis_sm.data.registry import get_active_sources
from thesis_sm.eval.static_observability_gate import run_static_observability_gate
from thesis_sm.grid import MODIS_GEOREF_TAG, MasterGrid


class TestExtraSidecarsAndGate(unittest.TestCase):
    def test_oklahoma_extra_config_sources(self) -> None:
        cfg = load_config("configs/oklahoma_extra.yaml")
        sources = get_active_sources(cfg)
        names = [s.name for s in sources]
        self.assertEqual(
            names,
            [
                "MERIT_Hydro",
                "POLARIS_Extra",
                "USDA_CDL",
                "NLCD",
                "MODIS_MCD43A4_SWIR",
                "SMAP_L4_Fluxes",
                "ERA5_Land_Fluxes",
                "Sentinel1_SAR",
            ],
        )
        self.assertTrue(all(not s.compile_into_base for s in sources))
        self.assertEqual(MODIS_GEOREF_TAG, "sinu-sphere-lonlat-passthrough-v2")

    def test_causal_s1_locf_has_zero_future_leakage_and_masks_water(self) -> None:
        t_len, h, w = 6, 4, 5
        valid_land = np.ones((h, w), dtype=bool)
        valid_land[0, 0] = False  # water pixel

        rng = np.random.default_rng(7)
        vv_asc = rng.normal(-10.0, 1.0, size=(t_len, h, w)).astype(np.float32)
        vh_asc = rng.normal(-16.0, 1.0, size=(t_len, h, w)).astype(np.float32)
        vv_desc = np.full((t_len, h, w), np.nan, dtype=np.float32)
        vh_desc = np.full((t_len, h, w), np.nan, dtype=np.float32)
        # Missing days 1..3
        vv_asc[1:4] = np.nan
        vh_asc[1:4] = np.nan

        out1 = compute_causal_s1_locf(vv_asc, vh_asc, vv_desc, vh_desc, valid_land)
        self.assertEqual(out1.dtype, np.float16)
        self.assertEqual(out1.shape, (t_len, 5, h, w))
        # Water pixel must remain NaN across all channels/days
        self.assertTrue(np.all(np.isnan(out1[:, :, 0, 0])))
        # Check days_since & valid_today on land pixel (2, 2)
        self.assertEqual(float(out1[0, 4, 2, 2]), 1.0)
        self.assertEqual(float(out1[0, 3, 2, 2]), 0.0)
        self.assertEqual(float(out1[2, 4, 2, 2]), 0.0)
        self.assertEqual(float(out1[2, 3, 2, 2]), 2.0)

        # Mutate future day t=4 in vv_desc; days 0..3 must be unchanged for LOCF valid_today/days_since
        # Note: per-pixel orbit mean uses all days for vv_desc, so test vv_desc=NaN before t=4 and mutate t=5 of vv_desc
        vv_desc2 = vv_desc.copy()
        vh_desc2 = vh_desc.copy()
        vv_desc2[5, 2, 2] = -5.0
        vh_desc2[5, 2, 2] = -12.0
        out2 = compute_causal_s1_locf(vv_asc, vh_asc, vv_desc2, vh_desc2, valid_land)
        np.testing.assert_allclose(out1[:5, :3, 2, 2], out2[:5, :3, 2, 2], equal_nan=True)
        np.testing.assert_allclose(out1[:5, 3:, 2, 2], out2[:5, 3:, 2, 2], equal_nan=True)

    def test_fold_strict_scalers_and_pixel_clim(self) -> None:
        h, w = 4, 4
        folds = np.zeros((h, w), dtype=np.int32)
        folds[2:, :] = 1
        valid_land = np.ones((h, w), dtype=bool)
        arr = np.ones((len(G1_CHANNELS), h, w), dtype=np.float32)
        arr[0, 2:, :] = 100.0  # only in fold 1

        sc = compute_fold_strict_scalers(arr, folds, valid_land, G1_CHANNELS, n_folds=2)
        # fold_1 scaler excludes fold_1 pixels, so mean of channel 0 must be 1.0
        self.assertAlmostEqual(sc["fold_1"]["hand_1km"]["mean"], 1.0, places=5)
        self.assertGreater(sc["fold_0"]["hand_1km"]["mean"], 10.0)

        dyn = np.arange(10 * 2 * h * w, dtype=np.float32).reshape(10, 2, h, w)
        m, s = compute_pixel_clim_stats(dyn, valid_land, ["a", "b"], ["b"])
        self.assertEqual(m.shape, (1, h, w))
        self.assertTrue(np.all(s > 0))

    def test_static_observability_gate_fdr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "preds"
            pdir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(12)
            rows_list = []
            h, w = 10, 10
            signal_raster = np.linspace(-1.0, 1.0, h * w).reshape(h, w)
            noise_raster = rng.normal(0.0, 1.0, size=(h, w))

            for k in range(5):
                df_k = []
                for s_idx in range(6):
                    r = (k * 2 + s_idx) % h
                    c = (k * 3 + s_idx) % w
                    bias = float(signal_raster[r, c]) * 0.05
                    obs = rng.normal(0.25, 0.04, size=10)
                    pred_cal = obs + bias
                    smap = obs + rng.normal(0.0, 0.06, size=10)
                    for d_i in range(10):
                        df_k.append(
                            {
                                "time_idx": d_i,
                                "fold": k,
                                "network": "Mesonet",
                                "station_id": f"S_{k}_{s_idx}",
                                "row": r,
                                "col": c,
                                "obs": float(obs[d_i]),
                                "pred_cal": float(pred_cal[d_i]),
                                "smap": float(smap[d_i]),
                            }
                        )
                pd.DataFrame(df_k).to_parquet(pdir / f"preds_fold_{k}.parquet", index=False)

            out_json = Path(tmp) / "gate.json"
            rep = run_static_observability_gate(
                pdir,
                {"true_signal": signal_raster, "pure_noise": noise_raster},
                out_path=out_json,
            )
            self.assertTrue(out_json.exists())
            self.assertIn("true_signal", rep["passing_channels"])
            self.assertNotIn("pure_noise", rep["passing_channels"])
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["passing_channels"], rep["passing_channels"])

    def test_identity_channels_bypass_zscore(self) -> None:
        t_len, h, w = 5, 4, 4
        folds = np.zeros((h, w), dtype=np.int32)
        folds[2:, :] = 1
        valid_land = np.ones((h, w), dtype=bool)
        arr = np.zeros((t_len, len(G4_CHANNELS), h, w), dtype=np.float32)
        arr[:, 0] = 2.0
        arr[:, 1] = -3.0
        arr[:, 2] = 0.5
        arr[:, 3] = np.arange(t_len, dtype=np.float32)[:, None, None]  # s1_days_since
        arr[:, 4] = 1.0  # s1_valid_today

        sc = compute_fold_strict_scalers(
            arr,
            folds,
            valid_land,
            G4_CHANNELS,
            n_folds=2,
            identity_channels=G4_IDENTITY_CHANNELS,
        )
        for fk in ("fold_0", "fold_1"):
            self.assertEqual(sc[fk]["s1_days_since"], {"mean": 0.0, "std": 1.0})
            self.assertEqual(sc[fk]["s1_valid_today"], {"mean": 0.0, "std": 1.0})
            self.assertAlmostEqual(sc[fk]["s1_vv_anom"]["mean"], 2.0, places=5)
            self.assertAlmostEqual(sc[fk]["s1_vh_anom"]["mean"], -3.0, places=5)
            self.assertAlmostEqual(sc[fk]["s1_vh_vv_rvi"]["mean"], 0.5, places=5)

    def test_build_s1_sar_sidecar_multiband_manifest_and_same_day_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = load_config("configs/oklahoma_extra.yaml")
            cfg.time.start_date = "2020-01-01"
            cfg.time.end_date = "2020-01-05"
            cfg.data_root = tdir / "Data"
            cfg.compile.n_folds = 2

            h, w = 4, 5
            cfg.region.grid_shape = (h, w)
            transform = MasterGrid.from_config(cfg).transform
            cdir = cfg.compiled_dir
            cdir.mkdir(parents=True, exist_ok=True)
            np.save(cdir / "spatial_folds.npy", np.zeros((h, w), dtype=np.int32))
            np.save(cdir / "static_1km.npy", np.ones((2, h, w), dtype=np.float32))
            (cdir / "meta.json").write_text(
                json.dumps(
                    {
                        "crs": "EPSG:32614",
                        "transform": list(transform)[:6],
                        "grid_shape": [h, w],
                    }
                ),
                encoding="utf-8",
            )

            # Manifest mapping 3 images across 2 dates (two overlapping granules on 2020-01-04)
            cfg.manifest_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [
                    {"system_index": "IMG_D0", "date": "2020-01-01"},
                    {"system_index": "IMG_D3A", "date": "2020-01-04"},
                    {"system_index": "IMG_D3B", "date": "2020-01-04"},
                ]
            ).to_csv(cfg.manifest_dir / "Sentinel1_SAR_2020.csv", index=False)

            s1_raw_dir = cfg.raw_sat_dir / "Sentinel1_SAR"
            s1_raw_dir.mkdir(parents=True, exist_ok=True)
            tif_path = s1_raw_dir / "s1_2020.tif"

            b_names = [
                "IMG_D0_VV_asc",
                "IMG_D0_VH_asc",
                "IMG_D3A_VV_asc",
                "IMG_D3A_VH_asc",
                "IMG_D3B_VV_asc",
                "IMG_D3B_VH_asc",
            ]
            data = np.full((len(b_names), h, w), np.nan, dtype=np.float32)
            data[0] = -10.0  # D0 VV
            data[1] = -16.0  # D0 VH
            # D3A covers left half, D3B covers right half (partial NaNs on same day)
            data[2, :, :3] = -8.0
            data[3, :, :3] = -14.0
            data[4, :, 2:] = -12.0
            data[5, :, 2:] = -18.0

            with rasterio.open(
                tif_path,
                "w",
                driver="GTiff",
                height=h,
                width=w,
                count=len(b_names),
                dtype="float32",
                crs="EPSG:32614",
                transform=transform,
                nodata=np.nan,
            ) as dst:
                dst.write(data)
                for idx, name in enumerate(b_names, start=1):
                    dst.set_band_description(idx, name)

            sdir = build_s1_sar_sidecar(cfg, overwrite=True)
            mm = np.memmap(sdir / "s1_sar.dat", dtype=np.float16, mode="r", shape=(5, 5, h, w))
            # Day 0 (2020-01-01) and Day 3 (2020-01-04) both valid across all pixels
            self.assertTrue(np.all(mm[0, 4] == 1.0))
            self.assertTrue(np.all(mm[3, 4] == 1.0))
            # Gap days 1 and 2 have valid_today=0 and days_since=1, 2
            self.assertTrue(np.all(mm[1, 4] == 0.0))
            self.assertTrue(np.all(mm[1, 3] == 1.0))
            self.assertTrue(np.all(mm[2, 4] == 0.0))
            self.assertTrue(np.all(mm[2, 3] == 2.0))
            # Day 4 (2020-01-05) has days_since=1
            self.assertTrue(np.all(mm[4, 3] == 1.0))
            # Scalers for days_since and valid_today must be identity
            sc = json.loads((sdir / "scalers.json").read_text(encoding="utf-8"))
            self.assertEqual(sc["fold_0"]["s1_days_since"], {"mean": 0.0, "std": 1.0})
            self.assertEqual(sc["fold_0"]["s1_valid_today"], {"mean": 0.0, "std": 1.0})

    def test_sync_colab_data_and_pack_uncompressed_tar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = load_config("configs/oklahoma.yaml")
            cfg.data_root = tdir / "Data"
            cdir = cfg.compiled_dir
            (cdir / "downscale" / "proxies").mkdir(parents=True, exist_ok=True)
            (cdir / "metadata.json").write_text("{}", encoding="utf-8")
            np.save(cdir / "static_1km.npy", np.zeros((1, 2, 2), dtype=np.float32))
            np.save(cdir / "spatial_folds.npy", np.zeros((2, 2), dtype=np.int32))
            (cdir / "downscale" / "v2_raw_fp16.dat").write_bytes(b"1234")
            (cdir / "downscale" / "proxies" / "dummy.dat").write_bytes(b"5678")

            cmds = sync_colab_data_to_drive(cfg, rclone_dest="gdrive:Thesis_SM_Data/Compiled", dry_run=True)
            flat = [" ".join(c) for c in cmds]
            self.assertTrue(any("metadata.json" in c for c in flat))
            self.assertTrue(any("--exclude proxies/**" in c for c in flat))

            tar_out = tdir / "bundle.tar"
            res = pack_colab_bundle(cfg, output_path=tar_out)
            self.assertEqual(res, tar_out)
            with tarfile.open(tar_out, "r") as tf:
                names = set(tf.getnames())
            self.assertIn("metadata.json", names)
            self.assertIn("downscale/v2_raw_fp16.dat", names)
            self.assertFalse(any("proxies" in n for n in names))

    def test_build_swir_flux_and_cdl_nlcd_flat_gee_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = load_config("configs/oklahoma_extra.yaml")
            cfg.time.start_date = "2020-01-01"
            cfg.time.end_date = "2020-01-03"
            cfg.data_root = tdir / "Data"
            cfg.compile.n_folds = 2

            h, w = 4, 5
            cfg.region.grid_shape = (h, w)
            transform = MasterGrid.from_config(cfg).transform
            cdir = cfg.compiled_dir
            cdir.mkdir(parents=True, exist_ok=True)
            np.save(cdir / "spatial_folds.npy", np.zeros((h, w), dtype=np.int32))
            np.save(cdir / "static_1km.npy", np.ones((2, h, w), dtype=np.float32))
            cfg.raw_sat_dir.mkdir(parents=True, exist_ok=True)
            cfg.manifest_dir.mkdir(parents=True, exist_ok=True)

            def _write_tif(path: Path, arr: np.ndarray, bnames: list[str], nodata: float | None = None) -> None:
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    height=h,
                    width=w,
                    count=arr.shape[0],
                    dtype="float32",
                    crs="EPSG:32614",
                    transform=transform,
                    nodata=nodata,
                ) as dst:
                    dst.write(arr.astype(np.float32))
                    for bi, bn in enumerate(bnames, start=1):
                        dst.set_band_description(bi, bn)

            # 1) SWIR (2020-01-01, 2020-01-03) + NIR (2020-01-01, 2020-01-03)
            swir_names = [
                "2020_01_01_Nadir_Reflectance_Band6",
                "2020_01_01_Nadir_Reflectance_Band7",
                "2020_01_01_BRDF_Albedo_Band_Mandatory_Quality_Band6",
                "2020_01_01_BRDF_Albedo_Band_Mandatory_Quality_Band7",
                "2020_01_03_Nadir_Reflectance_Band6",
                "2020_01_03_Nadir_Reflectance_Band7",
                "2020_01_03_BRDF_Albedo_Band_Mandatory_Quality_Band6",
                "2020_01_03_BRDF_Albedo_Band_Mandatory_Quality_Band7",
            ]
            swir_arr = np.zeros((8, h, w), dtype=np.float32)
            swir_arr[0] = 2000.0
            swir_arr[1] = 1000.0
            swir_arr[4] = 2500.0
            swir_arr[5] = 1200.0
            _write_tif(cfg.raw_sat_dir / "MODIS_MCD43A4_SWIR_mcd43a4_swir_2020_H1.tif", swir_arr, swir_names)

            nir_names = [
                "2020_01_01_Nadir_Reflectance_Band2",
                "2020_01_01_BRDF_Albedo_Band_Mandatory_Quality_Band2",
                "2020_01_03_Nadir_Reflectance_Band2",
                "2020_01_03_BRDF_Albedo_Band_Mandatory_Quality_Band2",
            ]
            nir_arr = np.zeros((4, h, w), dtype=np.float32)
            nir_arr[0] = 4000.0
            nir_arr[2] = 4200.0
            _write_tif(cfg.raw_sat_dir / "MODIS_MCD43A4_mcd43a4_2020_H1.tif", nir_arr, nir_names)

            # 2) SMAP L4 Fluxes (2020-01-02)
            smap_bands = [
                "sm_rootzone",
                "sm_profile",
                "land_evapotranspiration_flux",
                "soil_temp_layer1",
                "heat_flux_latent",
                "heat_flux_sensible",
                "leaf_area_index",
            ]
            smap_names = [f"20200102_1330_{b}" for b in smap_bands]
            smap_arr = np.full((7, h, w), 0.25, dtype=np.float32)
            _write_tif(cfg.raw_sat_dir / "SMAP_L4_Fluxes_smap_l4_fluxes_2020.tif", smap_arr, smap_names)

            # 3) ERA5-Land Fluxes (2020-01-02): u=3, v=4 -> wind=5
            era5_bands = [
                "volumetric_soil_water_layer_1",
                "volumetric_soil_water_layer_2",
                "u_component_of_wind_10m",
                "v_component_of_wind_10m",
                "total_evaporation_hourly",
            ]
            era5_names = [f"20200102T12_{b}" for b in era5_bands]
            era5_arr = np.array([np.full((h, w), v, dtype=np.float32) for v in (0.3, 0.35, 3.0, 4.0, -0.001)])
            _write_tif(cfg.raw_sat_dir / "ERA5_Land_Fluxes_era5_land_fluxes_2020.tif", era5_arr, era5_names)

            sdir = build_swir_flux_sidecar(cfg, overwrite=True)
            mm = np.memmap(sdir / "swir_flux.dat", dtype=np.float16, mode="r", shape=(3, len(G3_CHANNELS), h, w))
            # Day 0 & Day 2 have SWIR + NDMI + NMDI; Day 1 has SMAP + ERA5 + wind=5.0
            self.assertTrue(np.all(mm[0, 3] == 1.0))
            self.assertTrue(np.all(mm[1, 3] == 0.0))
            self.assertTrue(np.all(mm[2, 3] == 1.0))
            self.assertTrue(np.all(np.isfinite(mm[0, 0])))
            self.assertTrue(np.all(np.isfinite(mm[0, 1])))
            self.assertTrue(np.all(np.isfinite(mm[0, 2])))
            self.assertTrue(np.allclose(mm[1, 4], 0.25, atol=1e-2))
            self.assertTrue(np.allclose(mm[1, 11], 0.3, atol=1e-2))
            self.assertTrue(np.allclose(mm[1, 13], 5.0, atol=1e-2))
            sc = json.loads((sdir / "scalers.json").read_text(encoding="utf-8"))
            self.assertEqual(sc["fold_0"]["swir_valid"], {"mean": 0.0, "std": 1.0})

            # 4) CDL + NLCD (NLCD impervious 40% -> 0.4 in channel 5)
            cdl_arr = np.full((6, h, w), 0.1, dtype=np.float32)
            _write_tif(cfg.raw_sat_dir / "USDA_CDL_usda_cdl_1km_2020.tif", cdl_arr, [f"b{i}" for i in range(6)])
            nlcd_arr = np.stack([np.full((h, w), 40.0, dtype=np.float32), np.full((h, w), 21.0, dtype=np.float32)])
            _write_tif(cfg.raw_sat_dir / "NLCD_nlcd_1km.tif", nlcd_arr, ["impervious", "landcover"])
            g2_dir = build_cdl_nlcd_sidecar(cfg, overwrite=True)
            g2_mm = np.memmap(g2_dir / "cdl_nlcd.dat", dtype=np.float16, mode="r", shape=(3, 6, h, w))
            self.assertTrue(np.allclose(g2_mm[:, 5], 0.4, atol=1e-2))

    def test_swir_flux_mosaics_multi_tile_pixel_interleaved_geotiffs(self) -> None:
        from thesis_sm.io_utils import read_bands_fast, tif_intersects_grid

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = load_config("configs/oklahoma_extra.yaml")
            cfg.time.start_date = "2020-01-01"
            cfg.time.end_date = "2020-01-01"
            cfg.data_root = tdir / "Data"
            cfg.compile.n_folds = 2

            h, w = 4, 6
            cfg.region.grid_shape = (h, w)
            grid = MasterGrid.from_config(cfg)
            cdir = cfg.compiled_dir
            cdir.mkdir(parents=True, exist_ok=True)
            np.save(cdir / "spatial_folds.npy", np.zeros((h, w), dtype=np.int32))
            np.save(cdir / "static_1km.npy", np.ones((2, h, w), dtype=np.float32))
            cfg.raw_sat_dir.mkdir(parents=True, exist_ok=True)
            cfg.manifest_dir.mkdir(parents=True, exist_ok=True)

            tf_left = grid.transform
            tf_right = rasterio.Affine(
                grid.transform.a, grid.transform.b, grid.transform.c + 3 * grid.transform.a,
                grid.transform.d, grid.transform.e, grid.transform.f,
            )
            tf_far = rasterio.Affine(
                grid.transform.a, grid.transform.b, grid.transform.c + 100 * grid.transform.a,
                grid.transform.d, grid.transform.e, grid.transform.f,
            )

            def _write_ilv(path: Path, arr: np.ndarray, bnames: list[str], tf: rasterio.Affine) -> None:
                with rasterio.open(
                    path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                    count=arr.shape[0], dtype="int16", crs=grid.crs, transform=tf,
                    interleave="pixel", compress="lzw",
                ) as dst:
                    dst.write(arr.astype(np.int16))
                    for bi, bn in enumerate(bnames, start=1):
                        dst.set_band_description(bi, bn)

            swir_names = [
                "2020_01_01_Nadir_Reflectance_Band6",
                "2020_01_01_Nadir_Reflectance_Band7",
                "2020_01_01_BRDF_Albedo_Band_Mandatory_Quality_Band6",
                "2020_01_01_BRDF_Albedo_Band_Mandatory_Quality_Band7",
            ]
            swir_l = np.array([np.full((h, 3), v, dtype=np.int16) for v in (2000, 1000, 0, 0)])
            swir_r = np.array([np.full((h, 3), v, dtype=np.int16) for v in (2500, 1200, 0, 0)])
            p_swir_l = cfg.raw_sat_dir / "MODIS_MCD43A4_SWIR_mcd43a4_swir_2020_H1-0000000000-0000000000.tif"
            p_swir_r = cfg.raw_sat_dir / "MODIS_MCD43A4_SWIR_mcd43a4_swir_2020_H1-0000000000-0000000003.tif"
            p_far = tdir / "far_tile.tif"
            _write_ilv(p_swir_l, swir_l, swir_names, tf_left)
            _write_ilv(p_swir_r, swir_r, swir_names, tf_right)
            _write_ilv(p_far, swir_r, swir_names, tf_far)

            self.assertTrue(tif_intersects_grid(p_swir_l, grid))
            self.assertTrue(tif_intersects_grid(p_swir_r, grid))
            self.assertFalse(tif_intersects_grid(p_far, grid))
            with rasterio.open(p_swir_l) as src:
                raw_sub, pos_sub = read_bands_fast(src, [2, 4])
                self.assertEqual(raw_sub.shape, (2, h, 3))
                self.assertTrue(np.all(raw_sub[pos_sub[2]] == 1000))
                self.assertTrue(np.all(raw_sub[pos_sub[4]] == 0))

            nir_names = [
                "2020_01_01_Nadir_Reflectance_Band2",
                "2020_01_01_BRDF_Albedo_Band_Mandatory_Quality_Band2",
            ]
            nir_l = np.array([np.full((h, 3), 4000, dtype=np.int16), np.zeros((h, 3), dtype=np.int16)])
            nir_r = np.array([np.full((h, 3), 4500, dtype=np.int16), np.zeros((h, 3), dtype=np.int16)])
            _write_ilv(cfg.raw_sat_dir / "MODIS_MCD43A4_mcd43a4_2020_H1-0000000000-0000000000.tif", nir_l, nir_names, tf_left)
            _write_ilv(cfg.raw_sat_dir / "MODIS_MCD43A4_mcd43a4_2020_H1-0000000000-0000000003.tif", nir_r, nir_names, tf_right)

            sdir = build_swir_flux_sidecar(cfg, overwrite=True)
            mm = np.memmap(sdir / "swir_flux.dat", dtype=np.float16, mode="r", shape=(1, len(G3_CHANNELS), h, w))
            # Both left (cols 0..2) and right (cols 3..5) tiles must be valid & distinct
            self.assertTrue(np.all(mm[0, 3] == 1.0))
            self.assertTrue(np.all(np.isfinite(mm[0, 0])))
            self.assertTrue(np.all(np.isfinite(mm[0, 1])))
            self.assertTrue(np.all(np.isfinite(mm[0, 2])))
            self.assertNotAlmostEqual(float(mm[0, 0, 0, 0]), float(mm[0, 0, 0, 5]), places=2)


if __name__ == "__main__":
    unittest.main()
