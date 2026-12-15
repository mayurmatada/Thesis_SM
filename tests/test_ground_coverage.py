"""Unit tests for Phase 2 ground coverage audit & candidate bbox planner."""

from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path

import polars as pl

from thesis_sm.cli import build_parser
from thesis_sm.data.ground_coverage import (
    NORTHERN_OK_REF_BBOX,
    evaluate_candidate_bbox,
    load_shared_ground_catalog,
    parse_bbox_spec,
    render_coverage_report,
)


def _write_synthetic_parquets(root: Path) -> tuple[Path, Path, Path]:
    ismn_path = root / "ISMN_ground_data.parquet"
    ok_path = root / "mesonet_soil_moisture_derived.parquet"
    txm_path = root / "texmesonet_5cm.parquet"

    ismn_df = pl.DataFrame(
        {
            "network": ["USCRN", "USCRN", "TxSON", "PBO_H2O", "COSMOS", "USCRN"],
            "station": ["ST1", "ST1", "TX1", "PBO1", "COS1", "ST_DEEP"],
            "latitude": [36.5, 36.5, 30.4, 36.4, 36.3, 36.6],
            "longitude": [-97.5, -97.5, -98.7, -97.4, -97.3, -97.6],
            "depth_from_m": [0.05, 0.05, 0.05, 0.0, 0.0, 0.50],
            "depth_to_m": [0.05, 0.05, 0.05, 0.05, 0.30, 0.50],
            "sensor": ["HydraProbe", "HydraProbe", "CS655", "GPS", "COSMOS", "HydraProbe"],
            "variable_code": ["sm", "sm", "sm", "sm", "sm", "sm"],
            "timestamp": [
                dt.datetime(2020, 6, 1, 12, 0, tzinfo=dt.timezone.utc),
                dt.datetime(2021, 6, 2, 12, 0, tzinfo=dt.timezone.utc),
                dt.datetime(2021, 7, 1, 12, 0, tzinfo=dt.timezone.utc),
                dt.datetime(2020, 6, 1, 12, 0, tzinfo=dt.timezone.utc),
                dt.datetime(2020, 6, 1, 12, 0, tzinfo=dt.timezone.utc),
                dt.datetime(2020, 6, 1, 12, 0, tzinfo=dt.timezone.utc),
            ],
            "value": [0.25, 0.30, 0.20, 0.22, 0.21, 0.24],
            "ismn_flag": ["G", "G", "G", "G", "G", "G"],
        }
    )
    ismn_df.write_parquet(ismn_path)

    ok_df = pl.DataFrame(
        {
            "DATE": [dt.date(2019, 5, 1), dt.date(2019, 5, 2), dt.date(2019, 5, 3)],
            "STID": ["ACME", "ACME", "BAD_QA"],
            "NLAT": [34.8, 34.8, 36.1],
            "ELON": [-98.0, -98.0, -97.0],
            "VWC_05": [0.28, 0.29, 0.25],
            "SM_QA_PASS_05": [True, True, False],
        }
    )
    ok_df.write_parquet(ok_path)

    txm_df = pl.DataFrame(
        {
            "network": ["TWDB", "WTM", "TWDB"],
            "station_id": ["TW1", "WT1", "TW_BAD"],
            "latitude": [33.1, 33.5, 33.2],
            "longitude": [-97.8, -101.8, -97.9],
            "sensor": ["CS655", "WTM_Dielectric", "CS655"],
            "timestamp": [
                dt.datetime(2022, 4, 1, 12, 30, tzinfo=dt.timezone.utc),
                dt.datetime(2022, 4, 2, 12, 30, tzinfo=dt.timezone.utc),
                dt.datetime(2022, 4, 3, 12, 30, tzinfo=dt.timezone.utc),
            ],
            "soil_moisture": [0.18, 0.15, 1.50],
            "qa_pass": [True, True, True],
        }
    )
    txm_df.write_parquet(txm_path)
    return ismn_path, ok_path, txm_path


class TestGroundCoverage(unittest.TestCase):
    def test_load_catalog_filters_excluded_and_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ismn_p, ok_p, txm_p = _write_synthetic_parquets(Path(tmp))
            cat = load_shared_ground_catalog(ismn_p, ok_p, txm_p)

            nets = set(cat["network"].to_list())
            self.assertEqual(nets, {"USCRN", "TxSON", "Mesonet", "TWDB", "WTM"})
            self.assertNotIn("PBO_H2O", nets)
            self.assertNotIn("COSMOS", nets)

            st_ids = set(cat["station_id"].to_list())
            self.assertNotIn("ST_DEEP", st_ids)
            self.assertNotIn("BAD_QA", st_ids)
            self.assertNotIn("TW_BAD", st_ids)

            acme = cat.filter((pl.col("network") == "Mesonet") & (pl.col("station_id") == "ACME"))
            self.assertEqual(acme.height, 1)
            self.assertEqual(acme["n_valid_days"][0], 2)
            self.assertEqual(acme["years_active"].to_list()[0], [2019])

    def test_load_catalog_missing_files_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "does_not_exist.parquet"
            cat = load_shared_ground_catalog(p, p, p)
            self.assertEqual(cat.height, 0)
            self.assertIn("yearly_obs", cat.columns)

    def test_evaluate_bbox_blocks_overlap_and_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ismn_p, ok_p, txm_p = _write_synthetic_parquets(Path(tmp))
            cat = load_shared_ground_catalog(ismn_p, ok_p, txm_p)

            ev_ref = evaluate_candidate_bbox(cat, NORTHERN_OK_REF_BBOX, snap_to_smap_9km=False)
            self.assertEqual(ev_ref["grid_shape"], (173, 282))
            self.assertAlmostEqual(ev_ref["gee_area_multiplier"], (173 * 282) / (167 * 278), places=2)
            self.assertAlmostEqual(ev_ref["overlap_pct"], 100.0, places=2)
            self.assertEqual(ev_ref["n_stations"], 1)
            self.assertEqual(ev_ref["n_populated_blocks"], 1)
            self.assertTrue(any("10" in w for w in ev_ref["warnings"]))
            self.assertEqual(ev_ref["yearly_station_days"], {2020: 1, 2021: 1})

            ev_snapped = evaluate_candidate_bbox(cat, NORTHERN_OK_REF_BBOX, snap_to_smap_9km=True)
            sw, ss, se, sn = ev_snapped["bbox"]
            rw, rs, re_, rn = NORTHERN_OK_REF_BBOX
            self.assertLessEqual(sw, rw + 1e-7)
            self.assertLessEqual(ss, rs + 1e-7)
            self.assertGreaterEqual(se, re_ - 1e-7)
            self.assertGreaterEqual(sn, rn - 1e-7)
            self.assertGreater(ev_snapped["smap_9km_cells"][0], 0)
            self.assertGreater(ev_snapped["smap_9km_cells"][1], 0)

            ev_tx = evaluate_candidate_bbox(cat, (-102.5, 32.0, -96.0, 35.0))
            self.assertAlmostEqual(ev_tx["overlap_pct"], 0.0, places=2)
            self.assertEqual(ev_tx["stations_by_network"], {"Mesonet": 1, "TWDB": 1, "WTM": 1})
            self.assertEqual(ev_tx["n_populated_blocks"], 3)

    def test_render_report_and_cli_parse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ismn_p, ok_p, txm_p = _write_synthetic_parquets(root)
            cat = load_shared_ground_catalog(ismn_p, ok_p, txm_p)
            out_dir = root / "report"

            summary_p, map_p = render_coverage_report(
                cat,
                {"ref": NORTHERN_OK_REF_BBOX, "tx": (-102.5, 32.0, -96.0, 35.0)},
                out_dir,
            )
            self.assertTrue(summary_p.exists())
            self.assertTrue(map_p.exists())
            self.assertGreater(map_p.stat().st_size, 1000)
            html_p = out_dir / "station_map.html"
            self.assertTrue(html_p.exists())
            html_text = html_p.read_text(encoding="utf-8")
            self.assertIn("snapBBoxOutwardSmap9km", html_text)
            self.assertIn("SMAP 9 km Grid (EPSG:6933)", html_text)
            text = summary_p.read_text(encoding="utf-8")
            self.assertIn("Candidate Bounding Boxes", text)
            self.assertIn("tx", text)

            name, parsed = parse_bbox_spec("txson=-99.2,30.0,-98.2,30.8")
            self.assertEqual(name, "txson")
            self.assertEqual(parsed, (-99.2, 30.0, -98.2, 30.8))
            with self.assertRaises(ValueError):
                parse_bbox_spec("bad_spec")

            parser = build_parser()
            args = parser.parse_args(
                [
                    "audit-ground-coverage",
                    "--shared-dir",
                    str(root),
                    "--bbox",
                    "tx=-102.5,32.0,-96.0,35.0",
                    "--out-dir",
                    str(out_dir),
                ]
            )
            args.func(args)
            self.assertTrue((out_dir / "ground_coverage_summary.md").exists())


if __name__ == "__main__":
    unittest.main()
