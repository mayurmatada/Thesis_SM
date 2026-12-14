"""Targeted unit tests for Phase 5 multi-region rollout configs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from thesis_sm.config import load_config
from thesis_sm.grid import MasterGrid

REPO_ROOT = Path(__file__).resolve().parents[1]
ROLLOUT_CONFIGS = [
    REPO_ROOT / "configs" / "oklahoma_ext.yaml",
    REPO_ROOT / "configs" / "north_texas.yaml",
    REPO_ROOT / "configs" / "txson.yaml",
]
EXPECTED_DATASETS = {
    "POLARIS",
    "DEM_GLO30",
    "JRC_Water",
    "SMAP_L4_ALL",
    "ERA5_Land_ALL",
    "Daymet_V4",
    "MODIS_MOD11A1",
    "MODIS_MYD11A1",
    "MODIS_MCD43A4_ALL",
    "Sentinel1_SAR",
}


class TestRegionRolloutConfigs(unittest.TestCase):
    def test_rollout_configs_load_and_validate_invariants(self) -> None:
        for cfg_path in ROLLOUT_CONFIGS:
            with self.subTest(config=cfg_path.name):
                self.assertTrue(cfg_path.exists(), f"Missing config: {cfg_path}")
                cfg = load_config(cfg_path)

                self.assertEqual(set(cfg.datasets.enabled), EXPECTED_DATASETS)
                self.assertEqual(cfg.gee.polaris_scale_m, 90)
                self.assertTrue(cfg.gee.jrc_pre_reduce)
                self.assertEqual(cfg.compile.log_static_channels, [])

                self.assertEqual(cfg.ground.primary_networks, "auto")
                self.assertIn("PBO_H2O", cfg.ground.excluded_networks)
                self.assertIn("COSMOS", cfg.ground.excluded_networks)
                self.assertEqual(
                    cfg.ismn_parquet.as_posix(),
                    "Data/Shared/Ground_SM/ISMN_ground_data.parquet",
                )

                grid = MasterGrid.from_config(cfg)
                self.assertTrue(grid.crs.startswith("EPSG:326"))
                self.assertGreater(grid.height, 0)
                self.assertGreater(grid.width, 0)

    def test_rollout_configs_isolated_temp_data_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            for cfg_path in ROLLOUT_CONFIGS:
                cfg = load_config(cfg_path)
                cfg.data_root = tmp_root
                self.assertTrue(str(cfg.compiled_dir).startswith(str(tmp_root)))
                self.assertTrue(str(cfg.ground_dir).startswith(str(tmp_root)))


if __name__ == "__main__":
    unittest.main()
