from __future__ import annotations

import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import yaml

from thesis_sm.cli import main as cli_main
from thesis_sm.config import GEEConfig, GroundConfig, PipelineConfig, RegionConfig, TimeConfig
from thesis_sm.data.archive_region import archive_region, restore_region


def _make_synthetic_region(root: Path, region_name: str = "TestRegion") -> PipelineConfig:
    data_root = root / "Data"
    ckpt_root = root / "Checkpoints"
    out_root = root / "Outputs"

    cfg = PipelineConfig(
        region=RegionConfig(name=region_name, bbox=(-98.0, 35.0, -97.0, 36.0)),
        time=TimeConfig(start_date="2020-01-01", end_date="2020-12-31"),
        gee=GEEConfig(),
        ground=GroundConfig(),
        data_root=data_root,
        checkpoints_root=ckpt_root,
        outputs_root=out_root,
    )

    # Training core + downscale + excluded intermediates
    (cfg.compiled_dir).mkdir(parents=True, exist_ok=True)
    (cfg.compiled_dir / "metadata.json").write_text('{"grid": [10, 10]}', encoding="utf-8")
    (cfg.compiled_dir / "static_1km.npy").write_bytes(b"STATIC_DATA_123456")
    (cfg.compiled_dir / "spatial_folds.npy").write_bytes(b"FOLDS_DATA_123456")
    (cfg.compiled_dir / "scalers_4a.json").write_text('{"a": 1}', encoding="utf-8")
    (cfg.compiled_dir / "scalers_4b.json").write_text('{"b": 2}', encoding="utf-8")
    (cfg.compiled_dir / "lst_recon_4a.dat").write_bytes(b"LST_RECON_BYTES")
    (cfg.compiled_dir / "dynamic_base.dat").write_bytes(b"REGENERABLE_DYNAMIC_BASE")

    (cfg.downscale_dir / "extra_features" / "mrms_precip").mkdir(parents=True, exist_ok=True)
    (cfg.downscale_dir / "extra_features" / "s1_sar").mkdir(parents=True, exist_ok=True)
    (cfg.downscale_dir / "extra_features" / "swir_flux").mkdir(parents=True, exist_ok=True)
    (cfg.downscale_dir / "extra_features" / "cdl_nlcd").mkdir(parents=True, exist_ok=True)
    (cfg.downscale_dir / "proxies").mkdir(parents=True, exist_ok=True)

    (cfg.downscale_dir / "v2_raw_fp16.dat").write_bytes(b"V2_RAW_FP16")
    (cfg.downscale_dir / "ground_station_obs.parquet").write_bytes(b"PARQUET_OBS")
    (cfg.downscale_dir / "ground_train.dat").write_bytes(b"GROUND_TRAIN")
    (cfg.downscale_dir / "valid_land_mask.npy").write_bytes(b"LAND_MASK")
    (cfg.downscale_dir / "pixel_clim_stats.npz").write_bytes(b"CLIM_STATS")
    (cfg.downscale_dir / "extra_features" / "mrms_precip" / "mrms.dat").write_bytes(b"MRMS_FEAT")
    (cfg.downscale_dir / "extra_features" / "s1_sar" / "sar.dat").write_bytes(b"SAR_FEAT")
    (cfg.downscale_dir / "extra_features" / "swir_flux" / "swir.dat").write_bytes(b"SWIR_FEAT")
    (cfg.downscale_dir / "extra_features" / "cdl_nlcd" / "cdl.dat").write_bytes(b"CDL_EXCLUDED")
    (cfg.downscale_dir / "proxies" / "proxy.dat").write_bytes(b"PROXY_EXCLUDED")

    # Ground files + excluded raw .stm
    (cfg.ground_dir / "ISMN" / "NetA").mkdir(parents=True, exist_ok=True)
    (cfg.ground_dir / "Total_ground.parquet").write_bytes(b"TOTAL_GROUND_PARQUET")
    (cfg.ground_dir / "ISMN_ground_data.parquet").write_bytes(b"ISMN_PARQUET")
    (cfg.ground_dir / "ISMN" / "NetA" / "station1.stm").write_text("2020/01/01 12:00 0.25", encoding="utf-8")

    # Raw satellite + MRMS + excluded processed Daymet
    (cfg.manifest_dir).mkdir(parents=True, exist_ok=True)
    (cfg.raw_sat_dir / "SMAP_L4").mkdir(parents=True, exist_ok=True)
    (cfg.raw_sat_dir / "SMAP_L4" / "smap_2020.tif").write_bytes(b"RAW_SMAP_TIF")
    (cfg.manifest_dir / "gee_manifest.json").write_text('{"tasks": 1}', encoding="utf-8")
    (cfg.proc_sat_dir / "MRMS").mkdir(parents=True, exist_ok=True)
    (cfg.proc_sat_dir / "MRMS" / "mrms_2020.nc").write_bytes(b"MRMS_NC")
    (cfg.proc_sat_dir / "Daymet").mkdir(parents=True, exist_ok=True)
    (cfg.proc_sat_dir / "Daymet" / "daymet_2020.nc").write_bytes(b"DAYMET_EXCLUDED")

    # Checkpoints: champion + legacy
    (ckpt_root / "P5_mega48_mrms_sar_swir_reg").mkdir(parents=True, exist_ok=True)
    (ckpt_root / "P5_mega48_mrms_sar_swir_reg" / "fold0.pt").write_bytes(b"CHAMPION_KEEP_UNPACKED")
    (ckpt_root / "M0_parity").mkdir(parents=True, exist_ok=True)
    (ckpt_root / "M0_parity" / "fold0.pt").write_bytes(b"LEGACY_CKPT")

    return cfg


class TestArchiveRegion(unittest.TestCase):
    def test_roundtrip_pack_verify_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_root = tmp_path / "src"
            arch_dir = tmp_path / "archives"
            restore_root = tmp_path / "restored"

            cfg = _make_synthetic_region(src_root)
            res = archive_region(
                cfg,
                out_dir=arch_dir,
                tiers=("training", "ground", "raw_satellite", "legacy_checkpoints"),
                level=3,
            )

            self.assertFalse(res["dry_run"])
            manifest_path = arch_dir / "manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["bundles"]), 4)

            # Verify default exclusions in training & raw_satellite & ground & legacy_checkpoints
            with tarfile.open(arch_dir / "TestRegion_training_master.tar.zst", "r:zst") as tf:
                names = set(tf.getnames())
            self.assertIn("Data/TestRegion/Compiled/lst_recon_4a.dat", names)
            self.assertIn("Data/TestRegion/Compiled/downscale/extra_features/mrms_precip/mrms.dat", names)
            self.assertNotIn("Data/TestRegion/Compiled/dynamic_base.dat", names)
            self.assertNotIn("Data/TestRegion/Compiled/downscale/proxies/proxy.dat", names)
            self.assertNotIn("Data/TestRegion/Compiled/downscale/extra_features/cdl_nlcd/cdl.dat", names)

            with tarfile.open(arch_dir / "TestRegion_ground_master.tar.zst", "r:zst") as tf:
                g_names = set(tf.getnames())
            self.assertIn("Data/TestRegion/Ground_SM/Total_ground.parquet", g_names)
            self.assertNotIn("Data/TestRegion/Ground_SM/ISMN/NetA/station1.stm", g_names)

            with tarfile.open(arch_dir / "TestRegion_raw_satellite_master.tar.zst", "r:zst") as tf:
                r_names = set(tf.getnames())
            self.assertIn("Data/TestRegion/Satellite/Raw/SMAP_L4/smap_2020.tif", r_names)
            self.assertIn("Data/TestRegion/Satellite/Processed/MRMS/mrms_2020.nc", r_names)
            self.assertNotIn("Data/TestRegion/Satellite/Processed/Daymet/daymet_2020.nc", r_names)

            with tarfile.open(arch_dir / "TestRegion_legacy_checkpoints.tar.zst", "r:zst") as tf:
                c_names = set(tf.getnames())
            self.assertIn("Checkpoints/M0_parity/fold0.pt", c_names)
            self.assertNotIn("Checkpoints/P5_mega48_mrms_sar_swir_reg/fold0.pt", c_names)

            # Source files must remain intact
            self.assertTrue((cfg.compiled_dir / "lst_recon_4a.dat").is_file())
            self.assertTrue((cfg.compiled_dir / "dynamic_base.dat").is_file())

            # Restore all tiers into fresh directory and verify contents
            rest = restore_region(
                arch_dir,
                restore_root,
                tiers=("training", "ground", "raw_satellite", "legacy_checkpoints"),
            )
            self.assertEqual(len(rest["restored"]), 4)
            self.assertEqual(
                (restore_root / "Data/TestRegion/Compiled/lst_recon_4a.dat").read_bytes(),
                b"LST_RECON_BYTES",
            )
            self.assertEqual(
                (restore_root / "Data/TestRegion/Ground_SM/Total_ground.parquet").read_bytes(),
                b"TOTAL_GROUND_PARQUET",
            )
            self.assertEqual(
                (restore_root / "Data/TestRegion/Satellite/Raw/SMAP_L4/smap_2020.tif").read_bytes(),
                b"RAW_SMAP_TIF",
            )
            self.assertEqual(
                (restore_root / "Checkpoints/M0_parity/fold0.pt").read_bytes(),
                b"LEGACY_CKPT",
            )

    def test_tamper_detection_fails_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_root = tmp_path / "src"
            arch_dir = tmp_path / "archives"
            restore_root = tmp_path / "restored"

            cfg = _make_synthetic_region(src_root)
            archive_region(cfg, out_dir=arch_dir, tiers=("training",), level=3)

            bundle = arch_dir / "TestRegion_training_master.tar.zst"
            raw = bytearray(bundle.read_bytes())
            raw[-1] ^= 0xFF
            bundle.write_bytes(bytes(raw))

            with self.assertRaises(ValueError) as ctx:
                restore_region(arch_dir, restore_root, tiers=("training",))
            self.assertIn("SHA-256 verification failed", str(ctx.exception))
            self.assertFalse((restore_root / "Data/TestRegion/Compiled/lst_recon_4a.dat").exists())

    def test_dry_run_and_include_flags_and_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_root = tmp_path / "src"
            arch_dir = tmp_path / "archives"

            cfg = _make_synthetic_region(src_root)
            dry = archive_region(cfg, out_dir=arch_dir, tiers=("training",), dry_run=True)
            self.assertTrue(dry["dry_run"])
            self.assertFalse(arch_dir.exists())

            archive_region(
                cfg,
                out_dir=arch_dir,
                tiers=("training", "ground"),
                include_intermediates=True,
                include_raw_stm=True,
                level=3,
            )
            with tarfile.open(arch_dir / "TestRegion_training_master.tar.zst", "r:zst") as tf:
                names = set(tf.getnames())
            self.assertIn("Data/TestRegion/Compiled/dynamic_base.dat", names)
            self.assertIn("Data/TestRegion/Compiled/downscale/proxies/proxy.dat", names)

            with tarfile.open(arch_dir / "TestRegion_ground_master.tar.zst", "r:zst") as tf:
                g_names = set(tf.getnames())
            self.assertIn("Data/TestRegion/Ground_SM/ISMN/NetA/station1.stm", g_names)

            with self.assertRaises(FileExistsError):
                archive_region(cfg, out_dir=arch_dir, tiers=("training",), overwrite=False)

    def test_cli_archive_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_root = tmp_path / "src"
            arch_dir = tmp_path / "archives"
            restore_root = tmp_path / "restored"

            cfg = _make_synthetic_region(src_root)
            cfg_yaml = tmp_path / "region.yaml"
            cfg_yaml.write_text(
                yaml.safe_dump(
                    {
                        "region": {"name": "TestRegion", "bbox": [-98.0, 35.0, -97.0, 36.0]},
                        "time": {"start_date": "2020-01-01", "end_date": "2020-12-31"},
                        "data_root": str(cfg.data_root),
                        "checkpoints_root": str(cfg.checkpoints_root),
                        "outputs_root": str(cfg.outputs_root),
                    }
                ),
                encoding="utf-8",
            )

            cli_main(
                [
                    "archive-region",
                    "--config",
                    str(cfg_yaml),
                    "--out-dir",
                    str(arch_dir),
                    "--tiers",
                    "training",
                    "ground",
                    "--level",
                    "3",
                ]
            )
            self.assertTrue((arch_dir / "manifest.json").is_file())

            cli_main(
                [
                    "restore-region",
                    "--archive-dir",
                    str(arch_dir),
                    "--target-root",
                    str(restore_root),
                    "--tiers",
                    "training",
                    "--region",
                    "TestRegion",
                ]
            )
            self.assertEqual(
                (restore_root / "Data/TestRegion/Compiled/metadata.json").read_text(encoding="utf-8"),
                '{"grid": [10, 10]}',
            )


if __name__ == "__main__":
    unittest.main()
