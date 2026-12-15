"""Tests for GEE export planning/resumability (fully mocked) and CLI parsing/dispatch."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

from thesis_sm.cli import build_parser, main
from thesis_sm.config import PipelineConfig
from thesis_sm.data.gee_export import (
    _half_year_windows,
    export_all,
    get_existing_gee_tasks,
    save_collection_manifest,
    summarize_tasks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_cfg(tmp_path: Path, start: str = "2020-06-15", end: str = "2020-07-15", enabled=None, extra=None) -> PipelineConfig:
    payload = {
        "data_root": str(tmp_path / "Data"),
        "region": {"name": "MockReg", "bbox": [-98.0, 36.0, -97.0, 37.0]},
        "time": {"start_date": start, "end_date": end},
        "datasets": {},
    }
    if enabled is not None:
        payload["datasets"]["enabled"] = enabled
    if extra is not None:
        payload["datasets"]["extra_sources"] = extra
    return PipelineConfig.model_validate(payload)


class _FakeEECollection:
    def __init__(self, ids: list[str], timestamps_ms: list[int]):
        self._ids = ids
        self._ts = timestamps_ms

    def filterBounds(self, roi):
        return self

    def filter(self, flt):
        return self

    def filterDate(self, s, e):
        return self

    def select(self, bands, *args):
        return self

    def mosaic(self):
        return _FakeEEImage()

    def toBands(self):
        return _FakeEEImage()

    def aggregate_array(self, prop: str):
        val = self._ts if prop == "system:time_start" else self._ids
        return SimpleNamespace(getInfo=lambda: val)


class _FakeEEImage:
    def select(self, *args):
        return self

    def toFloat(self):
        return self

    def toInt32(self):
        return self

    def toInt16(self):
        return self

    def clip(self, roi):
        return self


class TestGeeExport(unittest.TestCase):
    def test_half_year_windows_full_and_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            full = _make_cfg(Path(tmp), "2020-01-01", "2020-12-31")
            self.assertEqual(
                _half_year_windows(full, 2020),
                [("H1", "2020-01-01", "2020-07-01"), ("H2", "2020-07-01", "2021-01-01")],
            )

            h1_only = _make_cfg(Path(tmp), "2020-02-01", "2020-06-30")
            self.assertEqual(_half_year_windows(h1_only, 2020), [("H1", "2020-02-01", "2020-07-01")])

            h2_only = _make_cfg(Path(tmp), "2020-07-01", "2020-09-01")
            self.assertEqual(_half_year_windows(h2_only, 2020), [("H2", "2020-07-01", "2020-09-02")])

    def test_dry_run_skips_existing_disk_files_and_filters_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(
                Path(tmp),
                start="2020-06-20",
                end="2020-07-05",
                enabled=["POLARIS", "SMAP_L4", "MODIS_MCD43A4"],
            )
            # Pretend POLARIS is already downloaded on disk
            pol_tif = cfg.raw_sat_dir / "POLARIS" / "polaris_0_5_30m.tif"
            pol_tif.parent.mkdir(parents=True, exist_ok=True)
            pol_tif.write_bytes(b"fake")

            with redirect_stdout(io.StringIO()):
                planned = export_all(cfg, dry_run=True)

            by_desc = {item["description"]: item["status"] for item in planned}
            self.assertEqual(by_desc["MOCK_POLARIS_0_5_30m"], "skip_disk")
            self.assertEqual(by_desc["MOCK_SMAP_L4_2020"], "dry_run")
            self.assertEqual(by_desc["MOCK_MCD43A4_2020_H1"], "dry_run")
            self.assertEqual(by_desc["MOCK_MCD43A4_2020_H2"], "dry_run")

            # Subset filtering works and unknown dataset raises KeyError
            with redirect_stdout(io.StringIO()):
                subset = export_all(cfg, datasets=["SMAP_L4"], dry_run=True)
            self.assertEqual([p["description"] for p in subset], ["MOCK_SMAP_L4_2020"])

            with self.assertRaises(KeyError):
                export_all(cfg, datasets=["NOT_ENABLED"], dry_run=True)

    def test_get_existing_gee_tasks_and_summarize_tasks(self) -> None:
        t_ready = SimpleNamespace(state="READY", config={"description": "T1"})
        t_run = SimpleNamespace(state="RUNNING", config={"description": "T2"})
        t_done = SimpleNamespace(state="COMPLETED", config={"description": "T3"})
        t_fail = SimpleNamespace(
            state="FAILED",
            config={"description": "T4"},
            status=lambda: {"error_message": "Memory limit exceeded"},
        )
        t_cancel = SimpleNamespace(state="CANCELLED", config={"description": "T5"})

        fake_ee = SimpleNamespace(
            batch=SimpleNamespace(Task=SimpleNamespace(list=lambda: [t_ready, t_run, t_done, t_fail, t_cancel]))
        )
        self.assertEqual(get_existing_gee_tasks(fake_ee), {"T1", "T2", "T3"})

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(Path(tmp))
            with patch("thesis_sm.data.gee_export.init_gee", return_value=fake_ee):
                summary = summarize_tasks(cfg, limit=10)
            self.assertEqual(summary["counts"], {"READY": 1, "RUNNING": 1, "COMPLETED": 1, "FAILED": 1, "CANCELLED": 1})
            self.assertEqual(summary["failed"], [{"description": "T4", "error": "Memory limit exceeded"}])

    def test_export_all_mocked_submit_skip_gee_empty_and_legacy_manifest_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(
                Path(tmp),
                start="2020-07-01",
                end="2020-07-05",
                enabled=["SMAP_L4", "ERA5_Land", "MODIS_MCD43A4"],
            )
            # Pre-create a legacy MCD43A4 manifest missing quality band -> should be unlinked & regenerated
            cfg.manifest_dir.mkdir(parents=True, exist_ok=True)
            legacy_manifest = cfg.manifest_dir / "MODIS_MCD43A4_2020_H2.csv"
            legacy_manifest.write_text("image_idx,system_index,date,band,stacked_band_name\n0,x,2020-07-01,Nadir_Reflectance_Band1,x_b1\n", encoding="utf-8")

            started_tasks: list[str] = []

            def fake_to_drive(**kwargs):
                desc = kwargs["description"]
                task = MagicMock()
                task.start.side_effect = lambda d=desc: started_tasks.append(d)
                return task

            ts_20200701 = int(pd.Timestamp("2020-07-01", tz="UTC").value // 10**6)

            def fake_image_collection(name: str):
                if name == "ECMWF/ERA5_LAND/HOURLY":
                    # Simulate empty collection for ERA5
                    return _FakeEECollection([], [])
                return _FakeEECollection(["2020_07_01"], [ts_20200701])

            existing_task = SimpleNamespace(state="COMPLETED", config={"description": "MOCK_SMAP_L4_2020"})
            fake_ee = SimpleNamespace(
                Geometry=SimpleNamespace(Rectangle=lambda b: b),
                ImageCollection=fake_image_collection,
                Image=SimpleNamespace(cat=lambda bs: _FakeEEImage()),
                Filter=SimpleNamespace(
                    calendarRange=lambda a, b, u: (a, b, u),
                    stringContains=lambda k, v: (k, v),
                ),
                batch=SimpleNamespace(
                    Task=SimpleNamespace(list=lambda: [existing_task]),
                    Export=SimpleNamespace(image=SimpleNamespace(toDrive=fake_to_drive)),
                ),
            )

            with patch("thesis_sm.data.gee_export.init_gee", return_value=fake_ee), redirect_stdout(io.StringIO()):
                planned = export_all(cfg, dry_run=False)

            statuses = {p["description"]: p["status"] for p in planned}
            self.assertEqual(statuses["MOCK_SMAP_L4_2020"], "skip_gee")
            self.assertEqual(statuses["MOCK_ERA5_Land_2020"], "empty")
            self.assertEqual(statuses["MOCK_MCD43A4_2020_H2"], "submitted")
            self.assertEqual(started_tasks, ["MOCK_MCD43A4_2020_H2"])

            # Verify regenerated MCD43A4 manifest now includes quality bands
            manifest_text = legacy_manifest.read_text(encoding="utf-8")
            self.assertIn("BRDF_Albedo_Band_Mandatory_Quality_Band1", manifest_text)

    def test_extra_builders_preserve_projection_and_high_max_pixels(self) -> None:
        reduce_calls: list[dict[str, object]] = []
        image_ctor_args: list[object] = []
        collection_names: list[str] = []
        exp_called = False

        class _TrackingImage:
            def select(self, *args):
                return self

            def eq(self, *args):
                return self

            def remap(self, *args):
                return self

            def rename(self, *args):
                return self

            def multiply(self, *args):
                return self

            def exp(self):
                nonlocal exp_called
                exp_called = True
                return self

            def max(self, *args):
                return self

            def log10(self):
                return self

            def toFloat(self):
                return self

            def clip(self, roi):
                return self

            def copyProperties(self, *args):
                return self

            def set(self, *args):
                return self

            def get(self, key):
                return 1717200000000 if key == "system:time_start" else "ASCENDING"

            def projection(self):
                return "proj_10m"

            def setDefaultProjection(self, proj):
                return self

            def reduceResolution(self, **kwargs):
                reduce_calls.append(kwargs)
                return self

        class _FakeEEString:
            def __init__(self, val: str):
                self._val = str(val)

            def cat(self, suffix: str):
                return _FakeEEString(self._val + str(suffix))

            def __str__(self) -> str:
                return self._val

        class _FakeEEDate:
            def __init__(self, ts):
                self._ts = ts

            def format(self, fmt: str):
                return "2024-06-01"

        class _FakeEEList:
            def __init__(self, items):
                self._items = list(items)

            def distinct(self):
                seen = []
                for x in self._items:
                    if x not in seen:
                        seen.append(x)
                return _FakeEEList(seen)

            def map(self, fn):
                return _FakeEEList([fn(x) for x in self._items])

        class _TrackingCollection(_FakeEECollection):
            def first(self):
                return _TrackingImage()

            def map(self, fn):
                fn(_TrackingImage())
                return self

            def distinct(self, props):
                return self

            def sort(self, prop):
                return self

            def mosaic(self):
                return _TrackingImage()

            def aggregate_array(self, prop: str):
                if prop == "acq_date":
                    return _FakeEEList(["2024-06-01"])
                if prop == "orbitProperties_pass":
                    return SimpleNamespace(getInfo=lambda: ["ASCENDING"])
                return super().aggregate_array(prop)

            def merge(self, other):
                return self

            def toBands(self):
                return _TrackingImage()

        class _TrackingJoin:
            def apply(self, primary, secondary, condition):
                return _TrackingCollection(["2024-06-01_asc"], [1717200000000])

        class _ImageAPI:
            def __call__(self, arg):
                image_ctor_args.append(arg)
                return _TrackingImage()

            @staticmethod
            def cat(bands):
                return _TrackingImage()

        class _ImageCollectionAPI:
            def __call__(self, name: str):
                collection_names.append(name)
                return _TrackingCollection(["2024-06-01_asc"], [1717200000000])

            @staticmethod
            def fromImages(imgs):
                return _TrackingCollection(["2024-06-01_asc"], [1717200000000])

        fake_ee = SimpleNamespace(
            Geometry=SimpleNamespace(Rectangle=lambda b: b),
            ImageCollection=_ImageCollectionAPI(),
            Image=_ImageAPI(),
            Date=lambda ts: _FakeEEDate(ts),
            String=lambda s: _FakeEEString(s),
            Reducer=SimpleNamespace(mean=lambda: "mean", mode=lambda: "mode"),
            Join=SimpleNamespace(saveAll=lambda key: _TrackingJoin()),
            Filter=SimpleNamespace(
                eq=lambda k, v: (k, v),
                equals=lambda **kw: kw,
                listContains=lambda k, v: (k, v),
                calendarRange=lambda a, b, u: (a, b, u),
                stringContains=lambda k, v: (k, v),
            ),
            batch=SimpleNamespace(
                Task=SimpleNamespace(list=lambda: []),
                Export=SimpleNamespace(image=SimpleNamespace(toDrive=lambda **kw: MagicMock())),
            ),
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(
                Path(tmp),
                start="2024-06-01",
                end="2024-06-05",
                enabled=["NLCD", "USDA_CDL", "Sentinel1_SAR"],
            )
            with patch("thesis_sm.data.gee_export.init_gee", return_value=fake_ee), redirect_stdout(io.StringIO()):
                planned = export_all(cfg, dry_run=False)

        self.assertEqual([p["status"] for p in planned], ["submitted", "submitted", "submitted"])
        self.assertIn("USGS/NLCD_RELEASES/2021_REL/NLCD/2021", image_ctor_args)
        self.assertIn("COPERNICUS/S1_GRD_FLOAT", collection_names)
        self.assertFalse(exp_called)
        self.assertNotIn(10, image_ctor_args)
        self.assertGreaterEqual(len(reduce_calls), 4)
        for call in reduce_calls:
            self.assertIn(call.get("maxPixels"), (256, 650))
            self.assertTrue(call.get("bestEffort"))
        self.assertIn(650, [c.get("maxPixels") for c in reduce_calls])
        self.assertIn(256, [c.get("maxPixels") for c in reduce_calls])

    def test_save_collection_manifest_skips_when_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "m.csv"
            pd.DataFrame(
                [
                    {"image_idx": 0, "system_index": "a", "date": "2020-01-01", "band": "b1", "stacked_band_name": "a_b1"},
                    {"image_idx": 1, "system_index": "b", "date": "2020-01-02", "band": "b1", "stacked_band_name": "b_b1"},
                ]
            ).to_csv(csv_path, index=False)
            # Passing None as col proves it never contacts GEE when file already exists
            n = save_collection_manifest(None, csv_path, ["b1"])
            self.assertEqual(n, 2)

    def test_smap_snap_uses_gee_compatible_wkt(self) -> None:
        recorded_exports: list[dict] = []

        class _FakeCol:
            def filterDate(self, *args):
                return self

            def select(self, *args):
                return self

            def filter(self, *args):
                return self

            def aggregate_array(self, prop: str):
                vals = [1717200000000] if prop == "system:time_start" else ["img_0"]
                return SimpleNamespace(getInfo=lambda: vals)

            def toBands(self):
                return SimpleNamespace(toFloat=lambda: "smap_img")

        fake_ee = SimpleNamespace(
            Geometry=SimpleNamespace(Rectangle=lambda b: b),
            ImageCollection=lambda name: _FakeCol(),
            Filter=SimpleNamespace(calendarRange=lambda a, b, u: (a, b, u)),
            batch=SimpleNamespace(
                Task=SimpleNamespace(list=lambda: []),
                Export=SimpleNamespace(
                    image=SimpleNamespace(
                        toDrive=lambda **kw: (recorded_exports.append(kw), MagicMock())[1]
                    )
                ),
            ),
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(
                Path(tmp),
                start="2024-06-01",
                end="2024-06-05",
                enabled=["SMAP_L4", "SMAP_L4_Fluxes"],
            )
            cfg.region.snap_to_smap_9km = True
            with patch("thesis_sm.data.gee_export.init_gee", return_value=fake_ee), redirect_stdout(io.StringIO()):
                planned = export_all(cfg, dry_run=False)

        self.assertEqual([p["status"] for p in planned], ["submitted", "submitted"])
        self.assertEqual(len(recorded_exports), 2)
        for kw in recorded_exports:
            self.assertNotEqual(kw["crs"], "EPSG:6933")
            self.assertTrue(kw["crs"].startswith("PROJCS["))
            self.assertIn('AUTHORITY["EPSG","6933"]', kw["crs"])
            self.assertEqual(len(kw["crsTransform"]), 6)


class TestCLI(unittest.TestCase):
    def test_parser_subcommands_and_flags(self) -> None:
        parser = build_parser()

        args_exp = parser.parse_args(["export-gee", "--config", "c.yaml", "--dry-run", "--reauth", "--datasets", "SMAP_L4", "POLARIS"])
        self.assertEqual(args_exp.command, "export-gee")
        self.assertTrue(args_exp.dry_run)
        self.assertTrue(args_exp.reauth)
        self.assertEqual(args_exp.datasets, ["SMAP_L4", "POLARIS"])

        args_st = parser.parse_args(["status-gee", "--config", "c.yaml", "--reauth"])
        self.assertTrue(args_st.reauth)

        args_ver = parser.parse_args(["verify", "--config", "c.yaml", "--check-4b"])
        self.assertEqual(args_ver.command, "verify")
        self.assertTrue(args_ver.check_4b)

        args_cmp = parser.parse_args(["compile-dataset", "--config", "c.yaml", "--overwrite", "--recompute-scalers-4b"])
        self.assertTrue(args_cmp.overwrite)
        self.assertTrue(args_cmp.recompute_scalers_4b)

        args_sync = parser.parse_args(["sync-drive", "--config", "c.yaml", "--method", "api", "--credentials", "cred.json"])
        self.assertEqual(args_sync.method, "api")
        self.assertEqual(args_sync.credentials, Path("cred.json"))

    def test_cli_info_and_dry_run_execute_cleanly(self) -> None:
        ok_cfg = str(REPO_ROOT / "configs" / "oklahoma.yaml")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["info", "--config", ok_cfg])
        out = buf.getvalue()
        self.assertIn("Oklahoma", out)
        self.assertIn("EPSG:32614", out)
        self.assertIn("167 x 278", out)

        tpl_cfg = str(REPO_ROOT / "configs" / "template_region.yaml")
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            main(["export-gee", "--config", tpl_cfg, "--dry-run", "--datasets", "SMAP_L4"])
        self.assertIn("[DRY-RUN] KANS_SMAP_L4_2018", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
