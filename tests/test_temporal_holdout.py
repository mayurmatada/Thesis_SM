"""Tests for the single-year EXP-00 v2 temporal holdout contract."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from thesis_sm.modeling.config import ExperimentConfig, TemporalHoldoutConfig, load_experiment_config
from thesis_sm.modeling.temporal_holdout import temporal_time_indices

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestTemporalHoldout(unittest.TestCase):
    def test_exact_train_test_date_indices(self) -> None:
        cfg = ExperimentConfig()
        train, test = temporal_time_indices(
            ["2015-03-31", "2024-12-31", "2025-01-01", "2025-12-31"],
            cfg,
        )
        np.testing.assert_array_equal(train, [0, 1])
        np.testing.assert_array_equal(test, [2, 3])

    def test_rejects_dates_outside_configured_split(self) -> None:
        cfg = ExperimentConfig()
        with self.assertRaisesRegex(ValueError, "fall outside"):
            temporal_time_indices(["2015-03-31", "2025-01-01", "2026-01-01"], cfg)

    def test_split_rejects_overlap_and_loads_champion_config(self) -> None:
        with self.assertRaisesRegex(ValueError, "ordered, non-overlapping"):
            TemporalHoldoutConfig(
                train_start_date="2015-03-31",
                train_end_date="2025-01-01",
                test_start_date="2025-01-01",
                test_end_date="2025-12-31",
            )

        cfg = load_experiment_config(REPO_ROOT / "configs/exp00_v2_temporal_holdout.yaml")
        self.assertTrue(cfg.v2.use_static_film)
        self.assertTrue(cfg.v2.use_spca)
        self.assertEqual(cfg.v2.spca_mode, "sensor_family")
        self.assertEqual(cfg.temporal_holdout.test_start_date, "2025-01-01")


if __name__ == "__main__":
    unittest.main()
