"""Tests for EXP-02 LocalResAttnUNetTCN, config validation, causality, and smoke training."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from thesis_sm.eval.diagnostics import build_exp02_ablation_report
from thesis_sm.modeling.config import ExperimentConfig, V2TrainConfig, load_experiment_config
from thesis_sm.modeling.dataset import build_v2_raw_fp16_cache
from thesis_sm.modeling.train_v2 import run_v2_experiment
from thesis_sm.models import build_model, list_models
from thesis_sm.models.temporal_unet import (
    CausalTCNBranch,
    LocalResAttnUNetTCN,
    resolve_temporal_channel_indices,
)
from tests.test_exp01_mrms import _build_synthetic_workspace


class TestExp02TemporalUNet(unittest.TestCase):
    def test_registry_and_channel_sets_and_fusion_shapes(self) -> None:
        self.assertIn("local_res_attn_unet_tcn", list_models())
        self.assertEqual(len(resolve_temporal_channel_indices(25, "hydro_core")), 11)
        self.assertEqual(len(resolve_temporal_channel_indices(31, "hydro_core")), 17)
        self.assertEqual(resolve_temporal_channel_indices(25, "smap_only"), (0, 10))
        self.assertEqual(len(resolve_temporal_channel_indices(25, "weather_lst")), 9)
        self.assertEqual(len(resolve_temporal_channel_indices(25, "all")), 25)

        theta_sat = torch.full((2, 1, 24, 24), 0.45)
        x_static = torch.randn(2, 8, 24, 24)
        for fusion in ("dual", "bottleneck", "fullres"):
            for seq_len in (1, 7, 14):
                model = build_model(
                    "local_res_attn_unet_tcn",
                    in_channels=25,
                    channels=(16, 32),
                    temporal_channels=16,
                    temporal_dilations=(1, 2),
                    temporal_fusion=fusion,
                    temporal_channel_set="hydro_core",
                    use_static_film=True,
                    use_spca=True,
                    spca_mode="sensor_family",
                )
                self.assertIsInstance(model, LocalResAttnUNetTCN)
                x = torch.randn(2, 25, seq_len, 24, 24)
                p_phys, p_mp = model(x, theta_sat=theta_sat, x_static=x_static, return_phys_and_mp=True)
                self.assertEqual(p_phys.shape, (2, 1, 24, 24))
                self.assertEqual(p_mp.shape, (2, 1, 24, 24))
                self.assertTrue(torch.all(p_phys >= 0.0))
                self.assertTrue(torch.all(p_phys <= theta_sat + 1e-6))

        # 4D fallback (L=1) and extra MRMS channels (in_channels=31)
        m31 = build_model("local_res_attn_unet_tcn", in_channels=31, channels=(16, 32), temporal_channels=16)
        out_4d = m31(torch.randn(2, 31, 24, 24), theta_sat=theta_sat)
        self.assertEqual(out_4d.shape, (2, 1, 24, 24))

    def test_strict_causality_in_tcn_branch(self) -> None:
        torch.manual_seed(0)
        branch = CausalTCNBranch(in_channels=6, temporal_channels=16, temporal_dilations=(1, 2, 4))
        branch.eval()
        x1 = torch.randn(1, 6, 14, 16, 16)
        x2 = x1.clone()
        # Perturb future frames t > 6; slice at t=6 must remain bit-identical through TCN blocks
        x2[:, :, 7:, :, :] += 5.0

        with torch.no_grad():
            rel_t = torch.linspace(-1.0, 0.0, steps=14).view(1, 1, 14, 1, 1).expand(1, 1, 14, 16, 16)
            h1 = branch.in_proj(torch.cat([x1, rel_t], dim=1))
            h2 = branch.in_proj(torch.cat([x2, rel_t], dim=1))
            for blk in branch.tcn_blocks:
                h1 = blk(h1)
                h2 = blk(h2)
            diff_past = (h1[:, :, :7, :, :] - h2[:, :, :7, :, :]).abs().max().item()
            diff_future = (h1[:, :, 7:, :, :] - h2[:, :, 7:, :, :]).abs().max().item()
        self.assertEqual(diff_past, 0.0)
        self.assertGreater(diff_future, 0.0)

    def test_zero_init_identity_and_gradient_flow(self) -> None:
        torch.manual_seed(7)
        model = LocalResAttnUNetTCN(
            in_channels=25,
            channels=(16, 32),
            temporal_channels=16,
            temporal_dilations=(1, 2),
            temporal_fusion="dual",
            temporal_channel_set="hydro_core",
            use_static_film=True,
            use_spca=True,
            spca_mode="sensor_family",
        )
        model.eval()
        x1 = torch.randn(2, 25, 7, 16, 16)
        x2 = x1.clone()
        x2[:, :, :-1, :, :] += 3.0  # perturb only past frames 0..L-2
        theta_sat = torch.full((2, 1, 16, 16), 0.45)
        x_static = torch.randn(2, 8, 16, 16)

        with torch.no_grad():
            y1 = model(x1, theta_sat=theta_sat, x_static=x_static)
            y2 = model(x2, theta_sat=theta_sat, x_static=x_static)
        self.assertEqual((y1 - y2).abs().max().item(), 0.0)

        # Backward pass must still flow non-zero gradients to zero-init fusion projections
        model.train()
        out = model(x1, theta_sat=theta_sat, x_static=x_static)
        out.mean().backward()
        assert model.temp_to_bottleneck is not None and model.temp_to_skip is not None
        self.assertGreater(model.temp_to_bottleneck.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.temp_to_skip.weight.grad.abs().sum().item(), 0.0)

    def test_exp02_yaml_configs_and_validation(self) -> None:
        cfg_paths = [
            "configs/exp02_tcn_14d_hydro_core.yaml",
            "configs/exp02_tcn_7d_hydro_core.yaml",
            "configs/exp02_tcn_30d_hydro_core.yaml",
            "configs/exp02_tcn_14d_smap_only.yaml",
            "configs/exp02_tcn_14d_weather_lst.yaml",
        ]
        for p in cfg_paths:
            cfg = load_experiment_config(p)
            self.assertEqual(cfg.v2.arch, "local_res_attn_unet_tcn")
            self.assertTrue(cfg.v2.use_static_film)
            self.assertTrue(cfg.v2.use_spca)
            self.assertEqual(cfg.v2.spca_mode, "sensor_family")

        with self.assertRaises(ValueError):
            V2TrainConfig(temporal_fusion="invalid")
        with self.assertRaises(ValueError):
            V2TrainConfig(temporal_channel_set="invalid")

    def test_train_v2_smoke_and_exp02_ablation_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cdir, ddir, _ = _build_synthetic_workspace(root)
            build_v2_raw_fp16_cache(cdir, ddir, chunk_t=4, log_path=root / "fp16.log")

            exp_cfg = ExperimentConfig(name="exp02_smoke_test")
            exp_cfg.data.compiled_dir = cdir
            exp_cfg.data.downscale_dir = ddir
            exp_cfg.data.checkpoints_dir = root / "ckpts"
            exp_cfg.data.outputs_dir = root / "outs"
            exp_cfg.data.mlflow_db = root / "mlflow.db"
            exp_cfg.data.n_folds = 3
            exp_cfg.v2.arch = "local_res_attn_unet_tcn"
            exp_cfg.v2.in_channels = 25
            exp_cfg.v2.seq_len = 7
            exp_cfg.v2.patch_size = 16
            exp_cfg.v2.unet_channels = (16, 32)
            exp_cfg.v2.temporal_channels = 16
            exp_cfg.v2.temporal_dilations = (1, 2)
            exp_cfg.v2.temporal_fusion = "dual"
            exp_cfg.v2.temporal_channel_set = "hydro_core"
            exp_cfg.v2.use_static_film = True
            exp_cfg.v2.use_spca = True
            exp_cfg.v2.spca_mode = "sensor_family"
            exp_cfg.v2.epochs = 1
            exp_cfg.v2.batch_size = 2
            exp_cfg.v2.eval_batch_size = 2
            exp_cfg.v2.inner_val_fold = 1
            exp_cfg.v2.min_pearson_r_9km = 0.0
            exp_cfg.runtime.micro_batch_size = 2
            exp_cfg.runtime.use_amp = False
            exp_cfg.runtime.use_compile = False
            exp_cfg.runtime.use_channels_last = False
            exp_cfg.runtime.progress_log_path = root / "train_prog.log"

            res = run_v2_experiment(
                exp_cfg,
                mode="inner_val",
                fold=0,
                smoke_test=True,
                show_progress=False,
                launch_mlflow_ui=False,
            )
            self.assertTrue(res["completed"])
            self.assertEqual(res["fold"], 0)

            # Verify build_exp02_ablation_report
            ref_dir = root / "ref"
            cand_dir = root / "exp02" / "tcn_14d_hydro_core"
            ref_dir.mkdir(parents=True)
            cand_dir.mkdir(parents=True)
            ref_rep = {
                "overall": {"ubrmse": 0.070, "bias": 0.005, "r": 0.75, "r2": 0.55},
                "by_fold": {f"fold_{k}": {"ubrmse": 0.070} for k in range(5)},
                "by_network": {"Mesonet": {"ubrmse": 0.070}},
                "station_summary": {"non_soilscape": {"median_r_sq": 0.70}},
            }
            cand_rep = {
                "overall": {"ubrmse": 0.067, "bias": 0.004, "r": 0.78, "r2": 0.59},
                "by_fold": {f"fold_{k}": {"ubrmse": 0.067} for k in range(5)},
                "by_network": {"Mesonet": {"ubrmse": 0.067}},
                "station_summary": {"non_soilscape": {"median_r_sq": 0.73}},
            }
            (ref_dir / "eval_report.json").write_text(json.dumps(ref_rep), encoding="utf-8")
            (cand_dir / "eval_report.json").write_text(json.dumps(cand_rep), encoding="utf-8")

            ab = build_exp02_ablation_report(ref_dir, root / "exp02")
            self.assertIn("tcn_14d_hydro_core", ab["variants"])
            self.assertTrue(ab["variants"]["tcn_14d_hydro_core"]["promotion_gate"]["passed"])
            self.assertEqual(ab["variants"]["tcn_14d_hydro_core"]["n_folds_completed"], 5)
            self.assertTrue((root / "exp02" / "exp02_ablation_report.md").exists())

            # Partial-fold (1/5) early-terminated run should compare matched fold and fail gate
            partial_dir = root / "exp02" / "tcn_partial" / "cv5"
            partial_dir.mkdir(parents=True)
            partial_rep = {
                "overall": {"ubrmse": 0.069, "bias": 0.004, "r": 0.76, "r2": 0.56},
                "by_fold": {"fold_0": {"ubrmse": 0.069}},
                "by_network": {"Mesonet": {"ubrmse": 0.069}},
                "station_summary": {"non_soilscape": {"median_r_sq": 0.71}},
            }
            (partial_dir / "eval_report.json").write_text(json.dumps(partial_rep), encoding="utf-8")
            (partial_dir / "summary_cv5_fold_0.json").write_text(json.dumps({"wall_time_s": 1200.0}), encoding="utf-8")
            ab2 = build_exp02_ablation_report(ref_dir, root / "exp02")
            pv = ab2["variants"]["tcn_partial/cv5"]
            self.assertEqual(pv["n_folds_completed"], 1)
            self.assertEqual(pv["status"], "TERMINATED_EARLY (1/5 folds)")
            self.assertAlmostEqual(pv["matched_abs_ubrmse_gain"], 0.001, places=6)
            self.assertEqual(pv["wall_time_s_total"], 1200.0)
            self.assertFalse(pv["promotion_gate"]["passed"])


if __name__ == "__main__":
    unittest.main()
