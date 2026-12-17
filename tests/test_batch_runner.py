"""Unit tests for Phase 4 batch_runner (Fold 0+1 gate, always_run_full, resume, Drive sync)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from thesis_sm.modeling.batch_runner import passes_screen_gate, run_batch_queue


class TestBatchRunner(unittest.TestCase):
    def test_screen_gate_and_always_run_full_and_drive_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            drive_dir = tdir / "drive_sync"
            out_root = tdir / "Outputs"
            ckpt_root = tdir / "Checkpoints"
            lb_path = tdir / "leaderboard.md"

            sweep_cfg = {
                "base_config": "configs/exp00_v2_local_unet.yaml",
                "leaderboard_path": str(lb_path),
                "champion_fold_ubrmse": {0: 0.068, 1: 0.068, 2: 0.068, 3: 0.068, 4: 0.068},
                "experiments": [
                    {
                        "id": "exp_fail_pruned",
                        "outputs_root": str(out_root),
                        "checkpoints_root": str(ckpt_root),
                        "v2": {"arch": "local_res_attn_unet"},
                    },
                    {
                        "id": "exp_fail_always_full",
                        "always_run_full": True,
                        "outputs_root": str(out_root),
                        "checkpoints_root": str(ckpt_root),
                        "v2": {"arch": "mega_sm_net"},
                    },
                    {
                        "id": "exp_pass_full",
                        "outputs_root": str(out_root),
                        "checkpoints_root": str(ckpt_root),
                        "v2": {"arch": "mega_sm_net"},
                    },
                ],
            }
            sweep_path = tdir / "sweep.yaml"
            sweep_path.write_text(yaml.safe_dump(sweep_cfg), encoding="utf-8")

            calls: list[tuple[str, int, bool]] = []

            def fake_fold_runner(exp_cfg: Any, fold: int, mode: str, smoke_test: bool, resume: bool, overwrite: bool, enable_mlflow: bool) -> dict[str, Any]:
                calls.append((exp_cfg.name, fold, resume))
                pdir = exp_cfg.data.outputs_dir
                pdir.mkdir(parents=True, exist_ok=True)
                ub = 0.065 if exp_cfg.name == "exp_pass_full" else 0.072
                df = pd.DataFrame(
                    [
                        {
                            "time_idx": 0,
                            "fold": fold,
                            "network": "Mesonet",
                            "station_id": "M1",
                            "row": fold,
                            "col": 1,
                            "obs": 0.25,
                            "pred_cal": 0.25 + ub,
                            "smap": 0.25 + 0.08,
                        },
                        {
                            "time_idx": 1,
                            "fold": fold,
                            "network": "Mesonet",
                            "station_id": "M1",
                            "row": fold,
                            "col": 1,
                            "obs": 0.25,
                            "pred_cal": 0.25 - ub,
                            "smap": 0.25 - 0.08,
                        },
                    ]
                )
                pp = pdir / f"preds_fold_{fold}.parquet"
                df.to_parquet(pp, index=False)
                return {
                    "completed": True,
                    "fold": fold,
                    "preds_path": str(pp),
                    "final_metrics": {"cal_ubrmse": ub, "cal_bias": 0.0, "r2_9km": 0.80},
                }

            rows = run_batch_queue(
                sweep_path,
                hardware="cpu",
                drive_sync_dir=drive_dir,
                enable_mlflow=False,
                fold_runner=fake_fold_runner,
            )

            status_map = {r["id"]: r["status"] for r in rows}
            self.assertEqual(status_map["exp_fail_pruned"], "pruned_at_screen")
            self.assertEqual(status_map["exp_fail_always_full"], "full_5fold")
            self.assertEqual(status_map["exp_pass_full"], "full_5fold")

            # exp_fail_pruned only ran folds 0, 1; others ran 0..4
            pruned_folds = [f for eid, f, _ in calls if eid == "exp_fail_pruned"]
            full_folds = [f for eid, f, _ in calls if eid == "exp_pass_full"]
            self.assertEqual(pruned_folds, [0, 1])
            self.assertEqual(full_folds, [0, 1, 2, 3, 4])
            self.assertTrue(all(res for _, _, res in calls))

            # Leaderboard & Drive sync
            self.assertTrue(lb_path.exists())
            self.assertTrue((drive_dir / "leaderboard.md").exists())
            lb_text = lb_path.read_text(encoding="utf-8")
            self.assertIn("exp_pass_full", lb_text)
            self.assertIn("within_ubRMSE", lb_text)

    def test_passes_screen_gate_logic(self) -> None:
        self.assertTrue(passes_screen_gate({"final_metrics": {"cal_ubrmse": 0.065}}, {"final_metrics": {"cal_ubrmse": 0.066}}))
        self.assertFalse(passes_screen_gate({"final_metrics": {"cal_ubrmse": 0.065}}, {"final_metrics": {"cal_ubrmse": 0.070}}))

    def test_drive_sync_namespacing_restore_and_static_gate_auto(self) -> None:
        import json
        from thesis_sm.modeling.batch_runner import _apply_experiment_overrides
        from thesis_sm.modeling.config import load_experiment_config
        from thesis_sm.modeling.runtime import restore_fold_from_drive, sync_fold_to_drive

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            drive_dir = tdir / "drive_sync"
            for exp_name, marker in (("exp_a", "A"), ("exp_b", "B")):
                cdir = tdir / "local" / exp_name / "fold_0"
                odir = tdir / "out" / exp_name / "cv5"
                cdir.mkdir(parents=True, exist_ok=True)
                odir.mkdir(parents=True, exist_ok=True)
                (cdir / "best.pt").write_text(marker, encoding="utf-8")
                (odir / "summary.json").write_text(marker, encoding="utf-8")
                sync_fold_to_drive(exp_name, cdir, odir, None, drive_dir)

            self.assertEqual((drive_dir / "Checkpoints" / "exp_a" / "fold_0" / "best.pt").read_text(), "A")
            self.assertEqual((drive_dir / "Checkpoints" / "exp_b" / "fold_0" / "best.pt").read_text(), "B")

            fresh_cdir = tdir / "fresh" / "exp_a" / "fold_0"
            fresh_odir = tdir / "fresh_out" / "exp_a" / "cv5"
            self.assertTrue(restore_fold_from_drive("exp_a", fresh_cdir, fresh_odir, drive_dir))
            self.assertEqual((fresh_cdir / "best.pt").read_text(), "A")
            self.assertEqual((fresh_odir / "summary.json").read_text(), "A")

            # Auto-load passing static channels from gate JSON
            npy_p = tdir / "static_hydro_subsurface.npy"
            npy_p.write_bytes(b"0")
            gate_p = tdir / "static_gate.json"
            gate_p.write_text(json.dumps({"passing_channels": ["hand_1km", "om_0_5"]}), encoding="utf-8")
            base_cfg = load_experiment_config("configs/exp00_v2_local_unet.yaml")
            exp_cfg = _apply_experiment_overrides(
                base_cfg,
                {
                    "id": "test_gate",
                    "v2": {
                        "arch": "mega_sm_net",
                        "extra_static_path": str(npy_p),
                        "extra_static_gate_path": str(gate_p),
                    },
                },
            )
            self.assertEqual(exp_cfg.v2.extra_static_channels, ("hand_1km", "om_0_5"))

    def test_default_v2_tensorboard_and_compile_override_in_batch_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sweep_cfg = {
                "base_config": "configs/exp00_v2_local_unet.yaml",
                "leaderboard_path": str(tdir / "lb.md"),
                "tensorboard_dir": str(tdir / "tb_yaml"),
                "default_v2": {"epochs": 40, "warmup_epochs": 3},
                "experiments": [
                    {
                        "id": "e_default",
                        "screen_only": True,
                        "outputs_root": str(tdir / "out"),
                        "checkpoints_root": str(tdir / "ckpt"),
                        "v2": {"arch": "local_res_attn_unet"},
                    },
                    {
                        "id": "e_override",
                        "screen_only": True,
                        "outputs_root": str(tdir / "out"),
                        "checkpoints_root": str(tdir / "ckpt"),
                        "v2": {"arch": "mega_sm_net", "epochs": 30},
                    },
                ],
            }
            sp = tdir / "sweep.yaml"
            sp.write_text(yaml.safe_dump(sweep_cfg), encoding="utf-8")

            seen: list[tuple[str, int, int, Path | None, bool | None]] = []

            def fake_runner(exp_cfg: Any, fold: int, **kwargs: Any) -> dict[str, Any]:
                if fold == 0:
                    seen.append(
                        (
                            exp_cfg.name,
                            exp_cfg.v2.epochs,
                            exp_cfg.v2.warmup_epochs,
                            exp_cfg.runtime.tensorboard_dir,
                            exp_cfg.runtime.force_compile,
                        )
                    )
                return {"completed": True, "fold": fold, "final_metrics": {"cal_ubrmse": 0.065}}

            run_batch_queue(sp, hardware="cpu", fold_runner=fake_runner, force_compile=False)
            self.assertEqual(seen[0], ("e_default", 40, 3, tdir / "tb_yaml", False))
            self.assertEqual(seen[1], ("e_override", 30, 3, tdir / "tb_yaml", False))

            seen.clear()
            run_batch_queue(sp, hardware="cpu", fold_runner=fake_runner, disable_tensorboard=True)
            self.assertIsNone(seen[0][3])

    def test_nan_fold_metrics_do_not_poison_leaderboard(self) -> None:
        import math
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            lb_path = tdir / "lb.md"
            sp = tdir / "sweep.yaml"
            sp.write_text(
                yaml.safe_dump(
                    {
                        "base_config": "configs/exp00_v2_local_unet.yaml",
                        "leaderboard_path": str(lb_path),
                        "experiments": [{"id": "e_test", "always_full": True}],
                    }
                ),
                encoding="utf-8",
            )

            def fake_runner(exp_cfg, fold, mode, smoke_test, resume, overwrite, enable_mlflow):
                if fold == 4:
                    fm = {"cal_ubrmse": float("nan"), "cal_bias": float("nan"), "r2_9km": float("nan")}
                else:
                    fm = {"cal_ubrmse": 0.06, "cal_bias": 0.01, "r2_9km": 0.80}
                return {"completed": True, "fold": fold, "final_metrics": fm}

            rows = run_batch_queue(sp, hardware="cpu", enable_mlflow=False, fold_runner=fake_runner)
            self.assertEqual(len(rows), 1)
            self.assertTrue(math.isfinite(rows[0]["bias"]))
            self.assertAlmostEqual(rows[0]["bias"], 0.01, places=6)
            self.assertAlmostEqual(rows[0]["r2_9km"], 0.80, places=6)
            self.assertNotIn("nan", lb_path.read_text(encoding="utf-8").lower())


if __name__ == "__main__":
    unittest.main()
