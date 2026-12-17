from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from thesis_sm.cli import main as cli_main
from thesis_sm.config import PipelineConfig, RegionConfig, TimeConfig
from thesis_sm.data import stream_pipeline as sp


def _make_region_cfg(root: Path, name: str, bbox: list[float]) -> PipelineConfig:
    return PipelineConfig(
        region=RegionConfig(
            name=name,
            bbox=bbox,
            target_crs="EPSG:32614",
            resolution_m=1000,
        ),
        time=TimeConfig(start_date="2020-01-01", end_date="2020-01-03"),
        data_root=root / "Data",
        checkpoints_root=root / "Checkpoints",
        outputs_root=root / "Outputs",
    )


class TestStreamPipeline(unittest.TestCase):
    def test_dry_run_plans_all_stages_without_subprocess_or_disk_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = _make_region_cfg(root, "ParentReg", [-100.0, 34.0, -98.0, 36.0])
            child = _make_region_cfg(root, "ChildReg", [-99.5, 34.5, -98.5, 35.5])
            scratch = root / "scratch_raw"

            with patch("thesis_sm.data.stream_pipeline.subprocess.run") as mock_run:
                res = sp.stream_process_regions(
                    primary_cfg=parent,
                    extra_cfgs=[child],
                    source_remote="gdrive:Parent_Raw",
                    scratch_raw_dir=scratch,
                    sidecar_groups=("G3", "G4"),
                    with_mrms=True,
                    upload_dest="gdrive:Thesis_SM_Regions",
                    dry_run=True,
                )

            mock_run.assert_not_called()
            self.assertTrue(res["dry_run"])
            self.assertEqual(
                res["planned_stages"],
                [
                    "manifests",
                    "static",
                    "daymet",
                    "modis_lst",
                    "smap_era5_nbar_g3",
                    "s1_sar",
                    "compile",
                    "mrms",
                    "upload",
                ],
            )
            self.assertFalse(scratch.exists())
            self.assertFalse((parent.region_dir / "stream_state.json").exists())

            flat_cmds = [" ".join(c) for c in res["rclone_commands"]]
            self.assertTrue(any("--include *.csv" in c for c in flat_cmds))
            self.assertTrue(any("--include *jrc_gsw*" in c for c in flat_cmds))
            self.assertTrue(any("--include *daymet_v4*" in c for c in flat_cmds))
            self.assertTrue(any("--include *mod11a1*" in c for c in flat_cmds))
            self.assertTrue(any("--include *mcd43a4*" in c for c in flat_cmds))
            self.assertTrue(any("--include *sentinel1_sar*" in c for c in flat_cmds))
            self.assertTrue(any("gdrive:Thesis_SM_Regions/ParentReg/Compiled" in c for c in flat_cmds))
            self.assertTrue(any("gdrive:Thesis_SM_Regions/ChildReg/Compiled" in c for c in flat_cmds))
            self.assertTrue(any("--exclude downscale/proxies/**" in c for c in flat_cmds))

    def test_mocked_stream_fanout_cleanup_and_resumability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = _make_region_cfg(root, "ParentReg", [-100.0, 34.0, -98.0, 36.0])
            child = _make_region_cfg(root, "ChildReg", [-99.5, 34.5, -98.5, 35.5])
            scratch = root / "scratch_raw"

            seen_raw_by_region: dict[str, list[str]] = {"ParentReg": [], "ChildReg": []}

            def fake_rclone(cmd: list[str], check: bool = True) -> None:
                self.assertTrue(check)
                if cmd[0] == "rclone" and cmd[1] == "copy":
                    src, dst = cmd[2], cmd[3]
                    if src == "gdrive:Parent_Raw":
                        dst_dir = Path(dst)
                        dst_dir.mkdir(parents=True, exist_ok=True)
                        if "*.csv" in cmd:
                            mdir = dst_dir / "manifests"
                            mdir.mkdir(parents=True, exist_ok=True)
                            (mdir / "Daymet_V4_2020.csv").write_text("band,date\n", encoding="utf-8")
                        if "*jrc_gsw*" in cmd:
                            (dst_dir / "jrc_gsw_occurrence_30m.tif").write_bytes(b"tif")
                            (dst_dir / "copernicus_glo30_dem.tif").write_bytes(b"tif")
                            (dst_dir / "polaris_0_5.tif").write_bytes(b"tif")
                        if "*daymet_v4*" in cmd:
                            (dst_dir / "daymet_v4_2020.tif").write_bytes(b"tif")
                        if "*mod11a1*" in cmd:
                            (dst_dir / "mod11a1_2020.tif").write_bytes(b"tif")
                            (dst_dir / "myd11a1_2020.tif").write_bytes(b"tif")
                        if "*smap_l4*" in cmd:
                            (dst_dir / "smap_l4_all_2020.tif").write_bytes(b"tif")
                            (dst_dir / "era5_land_all_2020.tif").write_bytes(b"tif")
                            sub = dst_dir / "MCD43A4"
                            sub.mkdir(parents=True, exist_ok=True)
                            (sub / "mcd43a4_2020.tif").write_bytes(b"tif")
                        if "*sentinel1_sar*" in cmd:
                            (dst_dir / "sentinel1_sar_2020.tif").write_bytes(b"tif")

            class _FakeGrid:
                height = 2
                width = 2

                @classmethod
                def from_config(cls, cfg: PipelineConfig) -> "_FakeGrid":
                    return cls()

                def save_master_tif(self, path: Path) -> None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"master")

            def _record_raw(cfg: PipelineConfig, tag: str) -> None:
                self.assertTrue((cfg.manifest_dir / "Daymet_V4_2020.csv").exists())
                seen_raw_by_region[cfg.region.name].append(tag)

            def fake_water(cfg: PipelineConfig, grid: object, overwrite: bool = False) -> np.ndarray:
                _record_raw(cfg, "water")
                return np.zeros((2, 2), dtype=bool)

            def fake_compile_all(
                cfg: PipelineConfig,
                overwrite: bool = False,
                prune_processed_nc: bool = False,
            ) -> Path:
                self.assertTrue(prune_processed_nc)
                cfg.compiled_dir.mkdir(parents=True, exist_ok=True)
                (cfg.compiled_dir / "metadata.json").write_text("{}", encoding="utf-8")
                return cfg.compiled_dir / "metadata.json"

            def fake_mrms_ingest(cfg: PipelineConfig, workers: int = 8, overwrite: bool = False) -> dict:
                mrms_dir = cfg.proc_sat_dir / "MRMS"
                mrms_dir.mkdir(parents=True, exist_ok=True)
                (mrms_dir / "mrms_qpe_1km_2020.nc").write_bytes(b"nc")
                return {"years": [2020]}

            patches = [
                patch("thesis_sm.data.stream_pipeline.configure_gdal"),
                patch("thesis_sm.data.stream_pipeline.MasterGrid", _FakeGrid),
                patch("thesis_sm.data.stream_pipeline.process_water_mask", side_effect=fake_water),
                patch("thesis_sm.data.stream_pipeline.process_dem_and_twi"),
                patch("thesis_sm.data.stream_pipeline.process_polaris"),
                patch("thesis_sm.data.stream_pipeline.compile_static_and_folds"),
                patch("thesis_sm.data.stream_pipeline.process_daymet", side_effect=lambda c, g, w, overwrite=False: _record_raw(c, "daymet")),
                patch("thesis_sm.data.stream_pipeline.process_modis_lst", side_effect=lambda c, g, w, overwrite=False: _record_raw(c, "lst")),
                patch("thesis_sm.data.stream_pipeline.process_smap", side_effect=lambda c, g, w, overwrite=False: _record_raw(c, "smap")),
                patch("thesis_sm.data.stream_pipeline.process_era5", side_effect=lambda c, g, w, overwrite=False: _record_raw(c, "era5")),
                patch("thesis_sm.data.stream_pipeline.process_modis_nbar", side_effect=lambda c, g, w, overwrite=False: _record_raw(c, "nbar")),
                patch("thesis_sm.data.stream_pipeline.build_swir_flux_sidecar", side_effect=lambda c, overwrite=False: _record_raw(c, "g3")),
                patch("thesis_sm.data.stream_pipeline.build_s1_sar_sidecar", side_effect=lambda c, overwrite=False: _record_raw(c, "g4")),
                patch("thesis_sm.data.stream_pipeline.compile_total_ground"),
                patch("thesis_sm.data.stream_pipeline.compile_all", side_effect=fake_compile_all),
                patch("thesis_sm.data.stream_pipeline.verify_compiled_dataset"),
                patch("thesis_sm.data.stream_pipeline._ensure_valid_land_mask"),
                patch("thesis_sm.data.stream_pipeline.ingest_mrms_qpe", side_effect=fake_mrms_ingest),
                patch("thesis_sm.data.stream_pipeline.build_mrms_feature_cache"),
                patch("thesis_sm.data.stream_pipeline.verify_mrms_feature_cache"),
            ]
            with ExitStack() as stack:
                mock_run = stack.enter_context(
                    patch("thesis_sm.data.stream_pipeline.subprocess.run", side_effect=fake_rclone)
                )
                for p in patches:
                    stack.enter_context(p)
                res1 = sp.stream_process_regions(
                    primary_cfg=parent,
                    extra_cfgs=[child],
                    source_remote="gdrive:Parent_Raw",
                    scratch_raw_dir=scratch,
                    sidecar_groups=("G3", "G4"),
                    with_mrms=True,
                    prune_intermediate=True,
                    upload_dest="gdrive:Thesis_SM_Regions",
                    overwrite=False,
                )

                self.assertEqual(len(res1["executed_stages"]), 9)
                self.assertEqual(res1["skipped_stages"], [])
                self.assertEqual(seen_raw_by_region["ParentReg"], seen_raw_by_region["ChildReg"])

                # All raw .tif files should be deleted after their stages, while manifests stay.
                self.assertEqual(list(scratch.rglob("*.tif")), [])
                self.assertTrue((scratch / "manifests" / "Daymet_V4_2020.csv").exists())
                # MRMS intermediate NetCDFs should be pruned.
                self.assertEqual(list((parent.proc_sat_dir / "MRMS").glob("*.nc")), [])
                self.assertEqual(list((child.proc_sat_dir / "MRMS").glob("*.nc")), [])
                # Symlinks should be unlinked cleanly.
                self.assertFalse(parent.raw_sat_dir.is_symlink())
                self.assertFalse(child.raw_sat_dir.is_symlink())

                state = json.loads((parent.region_dir / "stream_state.json").read_text(encoding="utf-8"))
                self.assertEqual(len(state["completed_stages"]), 9)
                self.assertIn("ParentReg", state["regions"])
                self.assertIn("ChildReg", state["regions"])

                # Second run without overwrite=True should skip all stages and make 0 subprocess calls.
                mock_run.reset_mock()
                res2 = sp.stream_process_regions(
                    primary_cfg=parent,
                    extra_cfgs=[child],
                    source_remote="gdrive:Parent_Raw",
                    scratch_raw_dir=scratch,
                    sidecar_groups=("G3", "G4"),
                    with_mrms=True,
                    prune_intermediate=True,
                    upload_dest="gdrive:Thesis_SM_Regions",
                    overwrite=False,
                )
                mock_run.assert_not_called()
                self.assertEqual(res2["executed_stages"], [])
                self.assertEqual(len(res2["skipped_stages"]), 9)

    def test_unknown_stage_and_nonempty_raw_dir_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = _make_region_cfg(root, "ParentReg", [-100.0, 34.0, -98.0, 36.0])
            with self.assertRaises(ValueError):
                sp.stream_process_regions(primary_cfg=parent, stages=["bogus_stage"], dry_run=True)

            parent.raw_sat_dir.mkdir(parents=True, exist_ok=True)
            (parent.raw_sat_dir / "existing.tif").write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                sp.stream_process_regions(
                    primary_cfg=parent,
                    scratch_raw_dir=root / "other_scratch",
                    stages=["compile"],
                    with_mrms=False,
                )

    def test_cli_stream_process_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "region.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "region:",
                        "  name: TestCliReg",
                        "  bbox: [-100.0, 34.0, -98.0, 36.0]",
                        "  target_crs: EPSG:32614",
                        "  resolution_m: 1000",
                        "time:",
                        "  start_date: '2020-01-01'",
                        "  end_date: '2020-01-03'",
                    ]
                ),
                encoding="utf-8",
            )
            with patch("thesis_sm.data.stream_pipeline.subprocess.run") as mock_run:
                cli_main(
                    [
                        "stream-process",
                        "--config",
                        str(cfg_path),
                        "--source-remote",
                        "gdrive:TestRaw",
                        "--dry-run",
                    ]
                )
            mock_run.assert_not_called()

    def test_compress_upload_skips_empty_lst_and_streams_zst(self) -> None:
        from thesis_sm.data.stream_pipeline import _is_all_nan_fp16_or_fp32_placeholder, stream_process_regions

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_region_cfg(root, "ParentReg", (-100.0, 34.0, -98.0, 36.0))
            cdir = cfg.compiled_dir
            (cdir / "downscale" / "extra_features" / "mrms_precip").mkdir(parents=True, exist_ok=True)
            (cdir / "downscale" / "proxies").mkdir(parents=True, exist_ok=True)

            # Empty all-NaN lst_recon_4a.dat placeholder -> must be skipped
            lst_p = cdir / "lst_recon_4a.dat"
            np.full((8, 5, 4, 4), np.nan, dtype=np.float16).tofile(lst_p)
            self.assertTrue(_is_all_nan_fp16_or_fp32_placeholder(lst_p))

            # Populated dynamic_base.dat & sidecar -> must be streamed via zstd
            dyn_p = cdir / "dynamic_base.dat"
            np.ones((4, 2, 4, 4), dtype=np.float16).tofile(dyn_p)
            self.assertFalse(_is_all_nan_fp16_or_fp32_placeholder(dyn_p))

            mrms_p = cdir / "downscale" / "extra_features" / "mrms_precip" / "mrms_precip_fp16.dat"
            np.zeros((4, 2, 4, 4), dtype=np.float16).tofile(mrms_p)

            # Proxy dat -> must be ignored
            (cdir / "downscale" / "proxies" / "proxy.dat").write_bytes(b"\x00" * 16)

            uploaded_zst: list[tuple[str, str]] = []

            def _fake_zst(src_path: Path, remote_zst_path: str, zstd_level: int = 3) -> None:
                uploaded_zst.append((src_path.name, remote_zst_path))

            with (
                patch("thesis_sm.data.stream_pipeline.subprocess.run") as mock_run,
                patch("thesis_sm.data.stream_pipeline._stream_upload_zst", side_effect=_fake_zst),
            ):
                stream_process_regions(
                    primary_cfg=cfg,
                    stages=["upload"],
                    upload_dest="gdrive:Thesis_SM_Regions",
                    compress_upload=True,
                )

            mock_run.assert_called_once()
            rclone_cmd = mock_run.call_args[0][0]
            self.assertIn("--exclude", rclone_cmd)
            self.assertIn("*.dat", rclone_cmd)
            self.assertEqual(
                uploaded_zst,
                [
                    ("mrms_precip_fp16.dat", "gdrive:Thesis_SM_Regions/ParentReg/Compiled/downscale/extra_features/mrms_precip/mrms_precip_fp16.dat.zst"),
                    ("dynamic_base.dat", "gdrive:Thesis_SM_Regions/ParentReg/Compiled/dynamic_base.dat.zst"),
                ],
            )

    def test_stream_upload_zst_retries_and_reports_rcat_error(self) -> None:
        import subprocess
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "dynamic_base.dat"
            src.write_bytes(b"abc")

            recorded_cmds: list[list[str]] = []
            rcat_rcs = [1, 0]

            def fake_popen(cmd: list[str], **kwargs):
                recorded_cmds.append(cmd)
                proc = MagicMock()
                if cmd[0] == "zstd":
                    proc.stdout = MagicMock()
                    # Simulate zstd dying with SIGPIPE (-13) when rcat fails on attempt 1
                    proc.poll.return_value = None
                    proc.wait.return_value = -13 if len(rcat_rcs) == 2 else 0
                else:
                    rc = rcat_rcs.pop(0)
                    proc.wait.return_value = rc
                return proc

            with (
                patch("thesis_sm.data.stream_pipeline.subprocess.Popen", side_effect=fake_popen),
                patch("thesis_sm.data.stream_pipeline.time.sleep") as mock_sleep,
            ):
                sp._stream_upload_zst(src, "gdrive:Dest/dynamic_base.dat.zst", max_attempts=3, retry_backoff_sec=5.0)

            mock_sleep.assert_called_once_with(5.0)
            rcat_cmds = [c for c in recorded_cmds if c[0] == "rclone"]
            zstd_cmds = [c for c in recorded_cmds if c[0] == "zstd"]
            self.assertEqual(len(rcat_cmds), 2)
            self.assertIn("--drive-chunk-size=128M", rcat_cmds[0])
            self.assertIn("--tpslimit=2", rcat_cmds[0])
            self.assertIn("--low-level-retries=20", rcat_cmds[0])
            self.assertIn("--stats=15s", rcat_cmds[0])
            self.assertIn("--stats-log-level=NOTICE", rcat_cmds[0])
            self.assertEqual(zstd_cmds[0], ["zstd", "-3", "-T0", "-c"])

            # Exhausted retries must raise CalledProcessError for rclone rcat, not zstd SIGPIPE
            def fake_popen_fail(cmd: list[str], **kwargs):
                proc = MagicMock()
                if cmd[0] == "zstd":
                    proc.stdout = MagicMock()
                    proc.poll.return_value = None
                    proc.wait.return_value = -13
                else:
                    proc.wait.return_value = 1
                return proc

            with (
                patch("thesis_sm.data.stream_pipeline.subprocess.Popen", side_effect=fake_popen_fail),
                patch("thesis_sm.data.stream_pipeline.time.sleep"),
                self.assertRaises(subprocess.CalledProcessError) as ctx,
            ):
                sp._stream_upload_zst(src, "gdrive:Dest/dynamic_base.dat.zst", max_attempts=2, retry_backoff_sec=1.0)
            self.assertEqual(ctx.exception.cmd[0], "rclone")

    def test_upload_stage_resumes_uploaded_zst_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_region_cfg(root, "ParentReg", [-100.0, 34.0, -98.0, 36.0])
            cdir = cfg.compiled_dir
            (cdir / "downscale" / "extra_features" / "mrms_precip").mkdir(parents=True, exist_ok=True)
            np.ones((4, 2, 4, 4), dtype=np.float16).tofile(cdir / "dynamic_base.dat")
            np.zeros((4, 2, 4, 4), dtype=np.float16).tofile(
                cdir / "downscale" / "extra_features" / "mrms_precip" / "mrms_precip_fp16.dat"
            )

            attempts_run1: list[str] = []

            def fail_second(src_path: Path, remote_zst_path: str, zstd_level: int = 3) -> None:
                attempts_run1.append(src_path.name)
                if src_path.name == "dynamic_base.dat":
                    raise RuntimeError("simulated 429")

            with (
                patch("thesis_sm.data.stream_pipeline.subprocess.run"),
                patch("thesis_sm.data.stream_pipeline._stream_upload_zst", side_effect=fail_second),
                self.assertRaises(RuntimeError),
            ):
                sp.stream_process_regions(
                    primary_cfg=cfg,
                    stages=["upload"],
                    upload_dest="gdrive:Thesis_SM_Regions",
                    compress_upload=True,
                )

            self.assertEqual(attempts_run1, ["mrms_precip_fp16.dat", "dynamic_base.dat"])
            state = json.loads((cfg.region_dir / "stream_state.json").read_text(encoding="utf-8"))
            self.assertEqual(
                state["uploaded_zst_files"],
                ["gdrive:Thesis_SM_Regions/ParentReg/Compiled/downscale/extra_features/mrms_precip/mrms_precip_fp16.dat.zst"],
            )

            attempts_run2: list[str] = []

            def succeed_all(src_path: Path, remote_zst_path: str, zstd_level: int = 3) -> None:
                attempts_run2.append(src_path.name)

            with (
                patch("thesis_sm.data.stream_pipeline.subprocess.run"),
                patch("thesis_sm.data.stream_pipeline._stream_upload_zst", side_effect=succeed_all),
            ):
                sp.stream_process_regions(
                    primary_cfg=cfg,
                    stages=["upload"],
                    upload_dest="gdrive:Thesis_SM_Regions",
                    compress_upload=True,
                )

            self.assertEqual(attempts_run2, ["dynamic_base.dat"])

    def test_stream_upload_zst_emits_progress_and_feeds_all_bytes(self) -> None:
        import io
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "dynamic_base.dat"
            payload = b"x" * (1024 * 64)
            src.write_bytes(payload)

            fed_chunks: list[bytes] = []
            eof_event = __import__("threading").Event()

            class _FakeStdin:
                def write(self, data: bytes) -> int:
                    fed_chunks.append(data)
                    return len(data)

                def close(self) -> None:
                    eof_event.set()

            def fake_popen(cmd: list[str], **kwargs):
                proc = MagicMock()
                if cmd[0] == "zstd":
                    proc.stdin = _FakeStdin()
                    proc.stdout = MagicMock()
                    proc.poll.return_value = 0
                    proc.wait.return_value = 0
                else:
                    proc.wait.side_effect = lambda: (eof_event.wait(timeout=2.0), 0)[1]
                return proc

            logged: list[str] = []
            with (
                patch("thesis_sm.data.stream_pipeline.subprocess.Popen", side_effect=fake_popen),
                patch("thesis_sm.data.stream_pipeline._log_progress", side_effect=logged.append),
                patch("sys.stdout", new_callable=io.StringIO),
            ):
                sp._stream_upload_zst(
                    src,
                    "gdrive:Dest/dynamic_base.dat.zst",
                    progress_interval_sec=0.0,
                )

            self.assertEqual(b"".join(fed_chunks), payload)
            self.assertTrue(any("UPLOAD_ZST_PROGRESS" in m and "pct=" in m and "raw=" in m and "rate=" in m and "eta=" in m for m in logged))


if __name__ == "__main__":
    unittest.main()
