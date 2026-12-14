"""Unit tests for SPCA sensor_family / sensor_family_v2, region-config wiring, and dynamic network diagnostics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from thesis_sm.cli import build_parser
from thesis_sm.eval.diagnostics import check_promotion_gate
from thesis_sm.eval.exp05a_fullmap_gate import _evaluate_six_gates, _resolve_exp_config
from thesis_sm.modeling.config import (
    ExtraSidecarConfig,
    V2TrainConfig,
    apply_region_config_to_experiment,
    load_experiment_config,
)
from thesis_sm.modeling.sensor_groups import (
    GROUP_SCHEMAS,
    SPCA_MODES,
    build_profile_table,
    compute_obs_weight_matrix,
    encode_obs_profiles,
)


class TestSensorGroupsV2AndRegionWiring(unittest.TestCase):
    def test_sensor_family_5group_backward_compatibility(self) -> None:
        self.assertIn("sensor_family", SPCA_MODES)
        self.assertEqual(
            GROUP_SCHEMAS["sensor_family"],
            ("hydraprobe", "mesonet_csi229l", "arm_smp1", "arm_c229", "soilscape_ec5"),
        )
        names, w_canon = build_profile_table("sensor_family")
        self.assertEqual(w_canon.shape, (8, 5))
        self.assertEqual(len(names), 8)

        nets = ["USCRN", "Mesonet", "ARM", "ARM", "SOILSCAPE", "ARM"]
        sens = ["Hydra-Probe II", "CSI-229L", "SMP1", "229", "EC5", "SMP1+HydraProbe"]
        pids, w_mat, grp_names = encode_obs_profiles(nets, sens, "sensor_family")
        self.assertEqual(grp_names, GROUP_SCHEMAS["sensor_family"])
        self.assertEqual(pids.tolist(), [0, 1, 2, 3, 4, 5])
        w_direct = compute_obs_weight_matrix(nets, sens, "sensor_family")
        np.testing.assert_allclose(w_mat[pids], w_direct, atol=1e-6)

    def test_sensor_family_v2_7group_routing_and_weights(self) -> None:
        self.assertIn("sensor_family_v2", SPCA_MODES)
        self.assertEqual(len(GROUP_SCHEMAS["sensor_family_v2"]), 7)
        self.assertEqual(
            GROUP_SCHEMAS["sensor_family_v2"],
            (
                "hydraprobe",
                "mesonet_csi229l",
                "arm_smp1",
                "arm_c229",
                "soilscape_ec5",
                "cs655_tdr",
                "other_dielectric",
            ),
        )
        names, w_canon = build_profile_table("sensor_family_v2")
        self.assertEqual(len(names), 7)
        np.testing.assert_allclose(w_canon, np.eye(7, dtype=np.float32), atol=1e-6)

        nets = [
            "SCAN",
            "SNOTEL",
            "USCRN",
            "Mesonet",
            "ARM",
            "ARM",
            "SOILSCAPE",
            "TxSON",
            "TWDB",
            "TWDB",
            "WTM",
            "WTM",
            "OTHER",
            "OTHER",
        ]
        sens = [
            "HydraProbe",
            "",
            "Hydra-Probe II",
            "CSI-229L",
            "SMP1",
            "229",
            "EC5",
            "CS655",
            "CS616",
            "",
            "Acclima",
            "",
            "TEROS-12",
            "5TM+CS655",
        ]
        pids, w_mat, grp_names = encode_obs_profiles(nets, sens, "sensor_family_v2")
        self.assertEqual(grp_names, GROUP_SCHEMAS["sensor_family_v2"])
        w_direct = compute_obs_weight_matrix(nets, sens, "sensor_family_v2")
        np.testing.assert_allclose(w_mat[pids], w_direct, atol=1e-6)

        expected_rows = [
            [1, 0, 0, 0, 0, 0, 0],  # SCAN HydraProbe -> 0
            [1, 0, 0, 0, 0, 0, 0],  # SNOTEL "" -> 0
            [1, 0, 0, 0, 0, 0, 0],  # USCRN Hydra-Probe II -> 0
            [0, 1, 0, 0, 0, 0, 0],  # Mesonet CSI-229L -> 1
            [0, 0, 1, 0, 0, 0, 0],  # ARM SMP1 -> 2
            [0, 0, 0, 1, 0, 0, 0],  # ARM 229 -> 3
            [0, 0, 0, 0, 1, 0, 0],  # SOILSCAPE EC5 -> 4
            [0, 0, 0, 0, 0, 1, 0],  # TxSON CS655 -> 5
            [0, 0, 0, 0, 0, 1, 0],  # TWDB CS616 -> 5
            [0, 0, 0, 0, 0, 1, 0],  # TWDB "" -> 5
            [0, 0, 0, 0, 0, 0, 1],  # WTM Acclima -> 6
            [0, 0, 0, 0, 0, 0, 1],  # WTM "" -> 6
            [0, 0, 0, 0, 1, 0, 0],  # OTHER TEROS-12 -> 4
            [0, 0, 0, 0, 0.5, 0.5, 0],  # OTHER 5TM+CS655 -> (4, 5)
        ]
        np.testing.assert_allclose(w_direct, np.asarray(expected_rows, dtype=np.float32), atol=1e-6)

    def test_v2_config_and_cli_accept_sensor_family_v2_and_region_config(self) -> None:
        cfg = V2TrainConfig(use_spca=True, spca_mode="sensor_family_v2", pixel_day_average_loss=True)
        self.assertEqual(cfg.spca_mode, "sensor_family_v2")

        parser = build_parser()
        ns_v2 = parser.parse_args(
            [
                "train-v2",
                "--config",
                "configs/exp00_v2_local_unet.yaml",
                "--spca-mode",
                "sensor_family_v2",
                "--region-config",
                "configs/oklahoma.yaml",
            ]
        )
        self.assertEqual(ns_v2.spca_mode, "sensor_family_v2")
        self.assertEqual(ns_v2.region_config, Path("configs/oklahoma.yaml"))

        ns_br = parser.parse_args(["batch-run", "--region-config", "configs/oklahoma.yaml"])
        self.assertEqual(ns_br.region_config, Path("configs/oklahoma.yaml"))

        ns_e05a = parser.parse_args(["train-exp05a-hybrid", "--region-config", "configs/oklahoma.yaml"])
        self.assertEqual(ns_e05a.region_config, Path("configs/oklahoma.yaml"))
        self.assertIsNone(ns_e05a.downscale_dir)

    def test_apply_region_config_rebases_all_paths_and_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            reg_yaml = tmp_path / "north_texas.yaml"
            reg_yaml.write_text(
                yaml.safe_dump(
                    {
                        "data_root": str(tmp_path / "Data"),
                        "region": {
                            "name": "NorthTexas",
                            "bbox": [-99.0, 32.0, -96.0, 34.0],
                        },
                        "time": {"start_date": "2018-01-01", "end_date": "2024-12-31"},
                    }
                ),
                encoding="utf-8",
            )

            exp_cfg = load_experiment_config("configs/exp00_v2_local_unet.yaml")
            exp_cfg.v2.extra_feature_dir = Path("Data/Oklahoma/Compiled/downscale/extra_features/mrms_precip")
            exp_cfg.v2.extra_sidecars = (
                ExtraSidecarConfig(
                    name="mrms_precip",
                    dir=Path("Data/Oklahoma/Compiled/downscale/extra_features/mrms_precip"),
                ),
                ExtraSidecarConfig(
                    name="swir_only",
                    dir=Path("Data/Oklahoma/Compiled/downscale/extra_features/swir_flux"),
                ),
                ExtraSidecarConfig(
                    name="s1_sar",
                    dir=Path("Data/Oklahoma/Compiled/downscale/extra_features/s1_sar"),
                ),
            )
            apply_region_config_to_experiment(exp_cfg, reg_yaml)

            expected_compiled = tmp_path / "Data" / "NorthTexas" / "Compiled"
            expected_downscale = expected_compiled / "downscale"
            self.assertEqual(exp_cfg.data.compiled_dir, expected_compiled)
            self.assertEqual(exp_cfg.data.downscale_dir, expected_downscale)
            self.assertEqual(exp_cfg.data.proxies_dir, expected_downscale / "proxies")
            self.assertEqual(exp_cfg.v2.extra_feature_dir, expected_downscale / "extra_features" / "mrms_precip")
            self.assertEqual(
                [sc.dir for sc in exp_cfg.v2.extra_sidecars],
                [
                    expected_downscale / "extra_features" / "mrms_precip",
                    expected_downscale / "extra_features" / "swir_flux",
                    expected_downscale / "extra_features" / "s1_sar",
                ],
            )
            for p in (
                exp_cfg.data.compiled_dir,
                exp_cfg.data.downscale_dir,
                *(sc.dir for sc in exp_cfg.v2.extra_sidecars),
            ):
                self.assertNotIn("Oklahoma", str(p))

            # Also verify _resolve_exp_config in exp05a_fullmap_gate rebases P5 sidecars
            gate_cfg = _resolve_exp_config(
                "P5_mega48_mrms_sar_swir_reg",
                Path("configs/colab_pruned_sweep.yaml"),
                expected_compiled,
                expected_downscale,
                region_config=reg_yaml,
            )
            self.assertEqual(gate_cfg.data.downscale_dir, expected_downscale)
            for sc in gate_cfg.v2.extra_sidecars:
                self.assertTrue(str(sc.dir).startswith(str(expected_downscale / "extra_features")))
                self.assertNotIn("Oklahoma", str(sc.dir))

    def test_dynamic_network_diagnostics_non_oklahoma_networks(self) -> None:
        # Verify check_promotion_gate catches regression on TxSON/TWDB/WTM (not just OK networks)
        ref_rep = {
            "overall": {"ubrmse": 0.065, "bias": 0.002},
            "by_fold": {str(f): {"ubrmse": 0.065} for f in range(5)},
            "consistency_9km": {"r2_9km": 0.78},
            "by_network": {"TxSON": {"ubrmse": 0.060}, "TWDB": {"ubrmse": 0.068}, "WTM": {"ubrmse": 0.070}},
        }
        cand_rep = {
            "overall": {"ubrmse": 0.062, "bias": 0.002},
            "by_fold": {str(f): {"ubrmse": 0.062} for f in range(5)},
            "consistency_9km": {"r2_9km": 0.78},
            "by_network": {"TxSON": {"ubrmse": 0.058}, "TWDB": {"ubrmse": 0.065}, "WTM": {"ubrmse": 0.075}},
        }
        gate = check_promotion_gate(cand_rep, ref_rep)
        self.assertFalse(gate["networks_passed"])
        self.assertIn("WTM", gate["network_ubrmse_regressions"])

        # Verify _evaluate_six_gates Gate 5 checks dynamic networks (TxSON/TWDB)
        rng = np.random.default_rng(7)
        rows_ref = []
        rows_new = []
        for f in range(5):
            for net in ("TxSON", "TWDB"):
                for st_i in range(4):
                    obs = 0.20 + 0.05 * rng.standard_normal(10)
                    err_ref = 0.06 * rng.standard_normal(10)
                    err_new = (0.04 if net == "TxSON" else 0.09) * rng.standard_normal(10)
                    for d_i in range(10):
                        rows_ref.append(
                            {
                                "fold": f,
                                "network": net,
                                "station_id": f"{net}_{f}_{st_i}",
                                "row": st_i,
                                "col": f,
                                "time_idx": d_i,
                                "date": f"2022-01-{d_i + 1:02d}",
                                "obs": float(obs[d_i]),
                                "pred_cal": float(obs[d_i] + err_ref[d_i]),
                            }
                        )
                        rows_new.append(
                            {
                                "fold": f,
                                "network": net,
                                "station_id": f"{net}_{f}_{st_i}",
                                "row": st_i,
                                "col": f,
                                "time_idx": d_i,
                                "date": f"2022-01-{d_i + 1:02d}",
                                "obs": float(obs[d_i]),
                                "pred_cal": float(obs[d_i] + err_new[d_i]),
                            }
                        )
        res = _evaluate_six_gates(
            pd.DataFrame(rows_new),
            pd.DataFrame(rows_ref),
            r2_9km_new=0.78,
            champ_ubrmse=0.065,
            champ_bias=0.0,
            champ_r2_9km=0.78,
            n_boot=50,
        )
        g5 = res["gates"]["gate5_network_non_regression"]
        self.assertFalse(g5["pass"])
        self.assertIn("TxSON", g5["networks"])
        self.assertIn("TWDB", g5["networks"])


if __name__ == "__main__":
    unittest.main()
