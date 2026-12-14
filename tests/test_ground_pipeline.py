"""Tests for ISMN parsing, Oklahoma Mesonet VWC/QA derivation, and Total_ground compilation."""

from __future__ import annotations

import datetime as dt
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from thesis_sm.cli import build_parser
from thesis_sm.config import ExtraGroundHoldoutConfig, PipelineConfig
from thesis_sm.data.ground_compile import compile_total_ground
from thesis_sm.data.ground_ismn import (
    compile_ismn_directory,
    compile_ismn_to_parquet,
    compute_modal_cadence,
    extract_ismn_zips,
    parse_ismn_header,
    summarize_stm_file,
)
from thesis_sm.data.ground_mesonet import BAND_ORDER, derive_mesonet_parquet, load_geoinfo


class TestGroundISMN(unittest.TestCase):
    def test_parse_ismn_header_variants_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "ok.stm"
            p1.write_text("ARM ARM E13 36.6050 -97.4850 318.0 0.050000 0.050000 Stevens Hydraprobe II\n", encoding="utf-8")
            h1 = parse_ismn_header(p1)
            self.assertEqual(h1["network"], "ARM")
            self.assertEqual(h1["station"], "E13")
            self.assertAlmostEqual(h1["latitude"], 36.605)
            self.assertAlmostEqual(h1["longitude"], -97.485)
            self.assertEqual(h1["sensor"], "Stevens Hydraprobe II")

            p2 = Path(tmp) / "no_sensor.stm"
            p2.write_text("USCRN USCRN Stillwater 36.12 -97.09 272.0 0.05 0.05\n", encoding="utf-8")
            self.assertEqual(parse_ismn_header(p2)["sensor"], "not specified")

            p_bad = Path(tmp) / "bad.stm"
            p_bad.write_text("TOO SHORT HEADER\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_ismn_header(p_bad)

    def test_summarize_stm_file_counts_stats_and_modal_cadence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stm = Path(tmp) / "ARM_ARM_E13_sm_0.050000_0.050000_Hydraprobe_20200101_20200102.stm"
            lines = [
                "ARM ARM E13 36.6050 -97.4850 318.0 0.050000 0.050000 Hydraprobe",
                "2020/01/01 10:00 0.2000 G M",
                "2020/01/01 11:00 0.3000 G M",
                "2020/01/01 11:00 0.3000 G M",  # duplicate timestamp
                "2020/01/01 10:30 0.2500 D01 M",  # out-of-order + bad flag (still finite/usable for stats)
                "2020/01/01 12:00 0.4000 M M",  # ISMN missing flag 'M'
                "2020/01/01 13:00 not_a_num G M",  # malformed value
                "2020/01/01 14:00 0.5000 G M",
            ]
            stm.write_text("\n".join(lines) + "\n", encoding="utf-8")

            summary = summarize_stm_file(stm)
            self.assertEqual(summary["variable_code"], "sm")
            self.assertEqual(summary["variable"], "Soil moisture")
            self.assertEqual(summary["record_count"], 6)  # 7 rows minus 1 malformed
            self.assertEqual(summary["malformed_count"], 1)
            self.assertEqual(summary["missing_count"], 1)  # flag == 'M'
            self.assertEqual(summary["finite_count"], 5)
            self.assertEqual(summary["good_count"], 4)
            self.assertEqual(summary["duplicate_count"], 1)
            self.assertEqual(summary["out_of_order_count"], 1)
            expected_vals = np.array([0.2, 0.3, 0.3, 0.25, 0.5])
            self.assertAlmostEqual(summary["value_mean"], float(expected_vals.mean()), places=6)
            self.assertAlmostEqual(summary["value_std"], float(expected_vals.std(ddof=1)), places=6)

            cadence = compute_modal_cadence(stm)
            self.assertEqual(cadence, pd.Timedelta(hours=1))

            # Single-record file has no positive diff -> modal cadence is None
            single = Path(tmp) / "single.stm"
            single.write_text(
                "ARM ARM E13 36.6050 -97.4850 318.0 0.05 0.05 Probe\n2020/01/01 12:00 0.2 G M\n",
                encoding="utf-8",
            )
            self.assertIsNone(compute_modal_cadence(single))

    def test_compile_ismn_to_parquet_gaps_and_missing_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig.model_validate(
                {
                    "data_root": str(Path(tmp) / "Data"),
                    "region": {"name": "ISMNTest", "bbox": [-98.0, 36.0, -97.0, 37.0]},
                    "time": {"start_date": "2020-01-01", "end_date": "2020-01-02"},
                }
            )
            with self.assertRaises(FileNotFoundError):
                compile_ismn_to_parquet(cfg, overwrite=True)

            # Hourly series with a 4-hour gap (3 missing records)
            stm = cfg.ismn_raw_dir / "ARM" / "E13" / "ARM_ARM_E13_sm_0.05_0.05_Probe_2020.stm"
            stm.parent.mkdir(parents=True, exist_ok=True)
            stm.write_text(
                "\n".join(
                    [
                        "ARM ARM E13 36.60 -97.48 318.0 0.05 0.05 Probe",
                        "2020/01/01 09:00 0.20 G M",
                        "2020/01/01 10:00 0.21 G M",
                        "2020/01/01 11:00 0.22 G M",
                        "2020/01/01 15:00 0.25 G M",  # 4h elapsed -> gap_before=True, estimated_missing=3
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            out = compile_ismn_to_parquet(cfg, overwrite=True)
            df = pd.read_parquet(out)
            self.assertEqual(len(df), 4)
            self.assertEqual(df["gap_before"].tolist(), [False, False, False, True])
            self.assertEqual(df["estimated_missing_records"].tolist(), [0, 0, 0, 3])
            self.assertAlmostEqual(float(df["expected_interval_seconds"].iloc[0]), 3600.0)

    def test_extract_ismn_zips_idempotent_and_zipslip_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "ISMN"
            raw_dir.mkdir(parents=True, exist_ok=True)
            zip_path = raw_dir / "txson_part.zip"
            stm_rel = "TxSON/S1/TxSON_TxSON_S1_sm_0.05_0.05_Probe_2020.stm"
            stm_body = "TxSON TxSON S1 30.30 -98.70 400.0 0.05 0.05 Probe\n2020/01/01 12:00 0.25 G M\n"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr(stm_rel, stm_body)

            self.assertEqual(extract_ismn_zips(raw_dir), 1)
            self.assertTrue((raw_dir / stm_rel).exists())
            self.assertTrue((raw_dir / "txson_part.zip.extracted").exists())
            # Second call is idempotent
            self.assertEqual(extract_ismn_zips(raw_dir), 0)

            # Unsafe path traversal archive must fail
            evil_zip = raw_dir / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../escape.stm", "bad")
            with self.assertRaises(ValueError):
                extract_ismn_zips(raw_dir)

    def test_compile_ismn_directory_surface_filter_and_backward_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig.model_validate(
                {
                    "data_root": str(Path(tmp) / "Data"),
                    "region": {"name": "SharedTest", "bbox": [-99.0, 30.0, -97.0, 37.0]},
                    "time": {"start_date": "2020-01-01", "end_date": "2020-01-02"},
                }
            )
            raw_dir = cfg.ismn_raw_dir
            (raw_dir / "TxSON" / "S1").mkdir(parents=True, exist_ok=True)
            files = {
                "TxSON_TxSON_S1_sm_0.05_0.05_Probe_2020.stm": "TxSON TxSON S1 30.3 -98.7 400.0 0.05 0.05 Probe\n2020/01/01 12:00 0.20 G M\n",
                "TxSON_TxSON_S1_ts_0.05_0.10_Probe_2020.stm": "TxSON TxSON S1 30.3 -98.7 400.0 0.05 0.10 Probe\n2020/01/01 12:00 18.5 G M\n",
                "TxSON_TxSON_S1_sm_0.50_0.50_Probe_2020.stm": "TxSON TxSON S1 30.3 -98.7 400.0 0.50 0.50 Probe\n2020/01/01 12:00 0.35 G M\n",
                "TxSON_TxSON_S1_p_0.00_0.00_Gauge_2020.stm": "TxSON TxSON S1 30.3 -98.7 400.0 0.00 0.00 Gauge\n2020/01/01 12:00 0.00 G M\n",
            }
            for name, content in files.items():
                (raw_dir / "TxSON" / "S1" / name).write_text(content, encoding="utf-8")

            surface_out = Path(tmp) / "shared_surface.parquet"
            compile_ismn_directory(
                raw_dir,
                surface_out,
                dataset_label="Shared",
                variables=("sm", "ts"),
                max_depth_to_m=0.15,
                workers=2,
                overwrite=True,
            )
            df_surf = pd.read_parquet(surface_out)
            self.assertEqual(len(df_surf), 2)
            self.assertEqual(set(df_surf["variable_code"].tolist()), {"sm", "ts"})
            self.assertTrue((df_surf["depth_to_m"] <= 0.15).all())

            # Backward compatibility: compile_ismn_to_parquet keeps all variables & depths
            full_out = compile_ismn_to_parquet(cfg, overwrite=True)
            df_full = pd.read_parquet(full_out)
            self.assertEqual(len(df_full), 4)
            self.assertEqual(set(df_full["variable_code"].tolist()), {"sm", "ts", "p"})

            # CLI standalone mode (--raw-dir --out --surface-only --extract-zips)
            cli_raw = Path(tmp) / "CLI_ISMN"
            cli_raw.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(cli_raw / "bundle.zip", "w") as zf:
                for name, content in files.items():
                    zf.writestr(f"TxSON/S1/{name}", content)
            cli_out = Path(tmp) / "cli_out.parquet"
            parser = build_parser()
            args = parser.parse_args(
                [
                    "compile-ismn",
                    "--raw-dir",
                    str(cli_raw),
                    "--out",
                    str(cli_out),
                    "--surface-only",
                    "--extract-zips",
                    "--workers",
                    "2",
                ]
            )
            args.func(args)
            df_cli = pd.read_parquet(cli_out)
            self.assertEqual(len(df_cli), 2)
            self.assertEqual(set(df_cli["variable_code"].tolist()), {"sm", "ts"})

            bad_args = parser.parse_args(["compile-ismn"])
            with self.assertRaises(ValueError):
                bad_args.func(bad_args)


class TestGroundMesonet(unittest.TestCase):
    def test_load_geoinfo_skips_preamble_and_errors_without_stid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geo_csv = Path(tmp) / "geoinfo.csv"
            geo_csv.write_text(
                "Oklahoma Mesonet Metadata File\nGenerated 2020\nstid,nlat,elon,elev,wcr05,wcs05,a05,n05\n stil ,36.12,-97.09,272,0.05,0.45,0.01,1.5\n",
                encoding="utf-8",
            )
            geo = load_geoinfo(geo_csv)
            self.assertEqual(geo["STID"].tolist(), ["STIL"])

            bad_csv = Path(tmp) / "bad.csv"
            bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
            with self.assertRaises(KeyError):
                load_geoinfo(bad_csv)

    def test_derive_mesonet_parquet_physics_qa_and_sentinels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            geo_csv = tmp_path / "geoinfo.csv"
            geo_csv.write_text(
                "STID,NLAT,ELON,ELEV,CDIV,TEXT5,WCR05,WCS05,A05,N05\n"
                "STIL,36.12,-97.09,272,CD5,Silt Loam,0.06,0.45,0.015,1.45\n"
                "BADVG,36.20,-97.20,300,CD5,Clay,0.06,0.45,0.015,0.95\n",  # N05 <= 1.0 -> invalid VG
                encoding="utf-8",
            )

            def make_row(stid, stnm, date_s, tr05, ts05, tair=20.0, relh=50.0, wspd=4.0, wdir=90.0):
                row = {c: 0.0 for c in BAND_ORDER}
                row.update(
                    {
                        "DATE": date_s,
                        "STID": stid,
                        "STNM": stnm,
                        "TIME": "12:30",
                        "RELH": relh,
                        "TAIR": tair,
                        "WSPD": wspd,
                        "WDIR": wdir,
                        "TS05": ts05,
                        "TS25": 15.0,
                        "TS60": 15.0,
                        "TR05": tr05,
                        "TR25": 2.5,
                        "TR60": 2.5,
                    }
                )
                return row

            raw_df = pd.DataFrame(
                [
                    make_row("STIL", 1, "2020-06-01", tr05=2.5, ts05=18.0),  # valid
                    make_row("STIL", 1, "2020-06-02", tr05=2.5, ts05=1.0),  # frozen (< 1.25 C) -> QA fail
                    make_row("STIL", 1, "2020-06-03", tr05=4.5, ts05=18.0),  # TR out of [1.0, 4.1] -> QA fail
                    make_row("STIL", 1, "2020-06-04", tr05=-996.0, ts05=18.0),  # sentinel <= -994 -> NaN & QA fail
                    make_row("BADVG", 2, "2020-06-01", tr05=2.5, ts05=18.0),  # valid QA, invalid VG -> VWC NaN
                ]
            )
            raw_pq = tmp_path / "raw_meso.parquet"
            out_pq = tmp_path / "derived_meso.parquet"
            raw_df.to_parquet(raw_pq, index=False)

            derive_mesonet_parquet(raw_pq, geo_csv, out_pq, overwrite=True)
            res = pd.read_parquet(out_pq)

            # VG raw columns dropped
            self.assertNotIn("WCR05", res.columns)
            self.assertNotIn("N05", res.columns)

            valid_row = res[(res["STID"] == "STIL") & (res["DATE"] == dt.date(2020, 6, 1))].iloc[0]
            self.assertTrue(bool(valid_row["SM_QA_PASS_05"]))
            exp_fwi = (3.96 - 2.5) / (3.96 - 1.38)
            exp_mp = -2083.0 / (1.0 + np.exp(-3.35 * (2.5 - 3.17)))
            exp_vwc = 0.06 + (0.45 - 0.06) / ((1.0 + (0.015 * (-exp_mp)) ** 1.45) ** (1.0 - 1.0 / 1.45))
            self.assertAlmostEqual(float(valid_row["FWI_05"]), exp_fwi, places=5)
            self.assertAlmostEqual(float(valid_row["MP_05_kPa"]), exp_mp, places=2)
            self.assertAlmostEqual(float(valid_row["VWC_05"]), exp_vwc, places=5)
            # Wind from East (90 deg) -> U = -4.0, V = 0.0
            self.assertAlmostEqual(float(valid_row["U_10M_ms"]), -4.0, places=5)
            self.assertAlmostEqual(float(valid_row["V_10M_ms"]), 0.0, places=5)
            # VPD at 20 C, 50% RH
            es = 0.6108 * np.exp((17.27 * 20.0) / 257.3)
            self.assertAlmostEqual(float(valid_row["VPD_kPa"]), es * 0.5, places=4)

            # Frozen, out-of-range TR, and sentinel rows must fail QA and have NaN VWC_05
            for d in (dt.date(2020, 6, 2), dt.date(2020, 6, 3), dt.date(2020, 6, 4)):
                r = res[(res["STID"] == "STIL") & (res["DATE"] == d)].iloc[0]
                self.assertFalse(bool(r["SM_QA_PASS_05"]))
                self.assertTrue(np.isnan(r["VWC_05"]))

            # Invalid VG parameters -> QA passes, MP valid, VWC_05 is NaN
            bad_vg = res[res["STID"] == "BADVG"].iloc[0]
            self.assertTrue(bool(bad_vg["SM_QA_PASS_05"]))
            self.assertTrue(np.isfinite(bad_vg["MP_05_kPa"]))
            self.assertTrue(np.isnan(bad_vg["VWC_05"]))


class TestGroundCompile(unittest.TestCase):
    def _write_ismn_stm(self, root: Path, net: str, st: str, var: str, lat: float, lon: float, d_from: float, d_to: float, rows: list[str]) -> None:
        p = root / net / st / f"{net}_{net}_{st}_{var}_{d_from:.6f}_{d_to:.6f}_Probe_2020.stm"
        p.parent.mkdir(parents=True, exist_ok=True)
        header = f"{net} {net} {st} {lat:.4f} {lon:.4f} 300.0 {d_from:.6f} {d_to:.6f} Probe"
        p.write_text("\n".join([header] + rows) + "\n", encoding="utf-8")

    def test_nearest_vs_window_mean_roles_dead_nodes_and_frozen_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = PipelineConfig.model_validate(
                {
                    "data_root": str(tmp_path / "Data"),
                    "region": {"name": "GrdTest", "bbox": [-98.0, 36.0, -97.0, 37.0]},
                    "time": {
                        "start_date": "2020-06-01",
                        "end_date": "2020-06-02",
                        "target_utc_time": "12:30",
                        "overpass_window_utc": ["10:30", "13:30"],
                        "ismn_match_policy": "nearest",
                    },
                    "ground": {
                        "primary_networks": "auto",
                        "cosmos_networks": ["COSMOS"],
                        "excluded_networks": ["BADNET"],
                        "dead_stations": {"SOILSCAPE": ["Node104"]},
                        "frozen_temp_thresh_c": 1.5,
                        "sm_valid_range": [0.0, 0.70],
                    },
                }
            )

            # 1. Surface ARM station with multiple hourly observations on 2020-06-01
            self._write_ismn_stm(
                cfg.ismn_raw_dir, "ARM", "E13", "sm", 36.5, -97.5, 0.05, 0.05,
                [
                    "2020/06/01 09:00 0.10 G M",  # outside window
                    "2020/06/01 11:00 0.20 G M",  # inside window
                    "2020/06/01 12:00 0.30 G M",  # closest to 12:30 (-30 min)
                    "2020/06/01 13:00 0.40 D01 M",  # inside window, bad flag
                    "2020/06/02 12:30 0.85 G M",  # > sm_valid_range upper bound (0.70)
                ],
            )
            self._write_ismn_stm(
                cfg.ismn_raw_dir, "ARM", "E13", "ts", 36.5, -97.5, 0.05, 0.05,
                ["2020/06/01 12:00 10.0 G M", "2020/06/02 12:30 10.0 G M"],
            )
            # 2. Deeper sensor (0.20 m) -> ismn_deeper_other
            self._write_ismn_stm(
                cfg.ismn_raw_dir, "ARM", "E13", "sm", 36.5, -97.5, 0.20, 0.20,
                ["2020/06/01 12:30 0.35 G M"],
            )
            # 3. COSMOS station -> ismn_cosmos_benchmark
            self._write_ismn_stm(
                cfg.ismn_raw_dir, "COSMOS", "C01", "sm", 36.4, -97.4, 0.0, 0.25,
                ["2020/06/01 12:30 0.22 G M"],
            )
            # 4. Excluded network -> ismn_excluded
            self._write_ismn_stm(
                cfg.ismn_raw_dir, "BADNET", "B01", "sm", 36.4, -97.4, 0.05, 0.05,
                ["2020/06/01 12:30 0.22 G M"],
            )
            # 5. Dead node (case-insensitive match on node104 vs Node104)
            self._write_ismn_stm(
                cfg.ismn_raw_dir, "SOILSCAPE", "node104", "sm", 36.3, -97.3, 0.05, 0.05,
                ["2020/06/01 12:30 0.25 G M"],
            )
            # 6. Out-of-bbox station
            self._write_ismn_stm(
                cfg.ismn_raw_dir, "ARM", "OUTSIDE", "sm", 40.0, -97.5, 0.05, 0.05,
                ["2020/06/01 12:30 0.25 G M"],
            )

            compile_ismn_to_parquet(cfg, overwrite=True)
            total_path = compile_total_ground(cfg, overwrite=True)
            df = pl.read_parquet(total_path)

            # Check nearest policy chose 12:00 (0.30) for ARM E13 0.05m on 2020-06-01
            e13_d1 = df.filter(
                (pl.col("station_id") == "E13")
                & (pl.col("depth_from_m") < 0.1)
                & (pl.col("date") == dt.date(2020, 6, 1))
            )
            self.assertEqual(e13_d1.height, 1)
            self.assertAlmostEqual(float(e13_d1["soil_moisture"][0]), 0.30, places=5)
            self.assertEqual(e13_d1["dataset_role"][0], "ismn_surface_train_eval")
            self.assertTrue(bool(e13_d1["is_valid_surface"][0]))

            # Day 2 SM=0.85 exceeds 0.70 -> is_valid_surface=False
            e13_d2 = df.filter(
                (pl.col("station_id") == "E13")
                & (pl.col("depth_from_m") < 0.1)
                & (pl.col("date") == dt.date(2020, 6, 2))
            )
            self.assertFalse(bool(e13_d2["is_valid_surface"][0]))

            # Roles
            self.assertEqual(df.filter(pl.col("depth_from_m") > 0.15)["dataset_role"][0], "ismn_deeper_other")
            self.assertEqual(df.filter(pl.col("network") == "COSMOS")["dataset_role"][0], "ismn_cosmos_benchmark")
            self.assertEqual(df.filter(pl.col("network") == "BADNET")["dataset_role"][0], "ismn_excluded")

            # Dead node flagged and invalid
            dead = df.filter(pl.col("station_id") == "node104")
            self.assertTrue(bool(dead["is_dead_node"][0]))
            self.assertFalse(bool(dead["is_valid_surface"][0]))

            # Out-of-bbox station flagged
            outside = df.filter(pl.col("station_id") == "OUTSIDE")
            self.assertFalse(bool(outside["in_bounding_box"][0]))

            # Now test window_mean policy: should average ONLY good observations in [10:30, 13:30] -> mean(0.20, 0.30) = 0.25
            cfg_wm = cfg.model_copy(deep=True)
            cfg_wm.time.ismn_match_policy = "window_mean"
            total_wm = compile_total_ground(cfg_wm, overwrite=True)
            df_wm = pl.read_parquet(total_wm)
            e13_wm = df_wm.filter(
                (pl.col("station_id") == "E13")
                & (pl.col("depth_from_m") < 0.1)
                & (pl.col("date") == dt.date(2020, 6, 1))
            )
            self.assertAlmostEqual(float(e13_wm["soil_moisture"][0]), 0.25, places=5)

    def test_required_missing_holdout_raises_while_optional_skips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = PipelineConfig.model_validate(
                {
                    "data_root": str(tmp_path / "Data"),
                    "region": {"name": "HoldTest", "bbox": [-98.0, 36.0, -97.0, 37.0]},
                    "time": {"start_date": "2020-06-01", "end_date": "2020-06-01"},
                    "ground": {
                        "extra_holdouts": [
                            ExtraGroundHoldoutConfig(
                                name="mesonet",
                                kind="oklahoma_mesonet",
                                derived_parquet=tmp_path / "missing_meso.parquet",
                                optional=True,
                            ).model_dump()
                        ]
                    },
                }
            )
            self._write_ismn_stm(
                cfg.ismn_raw_dir, "ARM", "E13", "sm", 36.5, -97.5, 0.05, 0.05, ["2020/06/01 12:30 0.25 G M"]
            )
            compile_ismn_to_parquet(cfg, overwrite=True)
            # Optional missing holdout skips cleanly
            compile_total_ground(cfg, overwrite=True)

            # Required missing holdout raises FileNotFoundError
            cfg.ground.extra_holdouts[0].optional = False
            with self.assertRaises(FileNotFoundError):
                compile_total_ground(cfg, overwrite=True)


if __name__ == "__main__":
    unittest.main()
