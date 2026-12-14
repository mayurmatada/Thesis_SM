"""Targeted unit tests for Phase 4B (champion P5 template, Step 4A/zstd Colab bundles, region runner)."""

from __future__ import annotations

import ast
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from thesis_sm.cli import main as cli_main
from thesis_sm.config import load_config
from thesis_sm.data.extra_sidecars import (
    STEP4A_BUNDLE_FILES,
    pack_colab_bundle,
    pack_colab_step4a_bundle,
)
from thesis_sm.modeling.batch_runner import _apply_experiment_overrides, run_batch_queue
from thesis_sm.modeling.config import apply_region_config_to_experiment, load_experiment_config


def _write_temp_region_yaml(tdir: Path, name: str = "Test_Region") -> Path:
    raw = yaml.safe_load(Path("configs/template_region.yaml").read_text(encoding="utf-8"))
    raw["region"]["name"] = name
    raw["data_root"] = str(tdir / "Data")
    raw["checkpoints_root"] = str(tdir / "Checkpoints")
    raw["outputs_root"] = str(tdir / "Outputs")
    cfg_path = tdir / f"{name.lower()}.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return cfg_path


class TestPhase4BColab(unittest.TestCase):
    def test_champion_p5_template_schema_and_region_rebasing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            region_yaml = _write_temp_region_yaml(tdir, name="North_Texas_Test")

            tmpl_raw = yaml.safe_load(Path("configs/champion_p5_template.yaml").read_text(encoding="utf-8"))
            self.assertEqual(tmpl_raw["base_config"], "configs/exp00_v2_local_unet.yaml")
            exps = tmpl_raw["experiments"]
            self.assertEqual(len(exps), 1)
            spec = dict(exps[0])
            self.assertEqual(spec["id"], "P5_mega48_mrms_sar_swir_reg")
            self.assertTrue(spec["always_run_full"])

            base_cfg = load_experiment_config(tmpl_raw["base_config"])
            exp_cfg = _apply_experiment_overrides(base_cfg, spec)
            apply_region_config_to_experiment(exp_cfg, region_yaml)

            self.assertEqual(exp_cfg.v2.arch, "mega_sm_net")
            self.assertEqual(exp_cfg.v2.unet_channels, (48, 96))
            self.assertAlmostEqual(exp_cfg.v2.spatial_dropout, 0.20)
            self.assertAlmostEqual(exp_cfg.v2.station_dropout_prob, 0.30)
            self.assertAlmostEqual(exp_cfg.v2.static_dropout, 0.40)
            self.assertAlmostEqual(exp_cfg.v2.weight_decay, 0.005)
            self.assertTrue(exp_cfg.v2.use_static_film)
            self.assertTrue(exp_cfg.v2.use_spca)
            self.assertEqual(exp_cfg.v2.spca_mode, "sensor_family_v2")

            sidecar_names = [sc.name for sc in exp_cfg.v2.extra_sidecars]
            self.assertEqual(sidecar_names, ["mrms_precip", "swir_only", "s1_sar"])
            expected_compiled = tdir / "Data" / "North_Texas_Test" / "Compiled"
            self.assertEqual(exp_cfg.data.compiled_dir, expected_compiled)
            self.assertEqual(exp_cfg.data.downscale_dir, expected_compiled / "downscale")
            for sc in exp_cfg.v2.extra_sidecars:
                self.assertTrue(
                    str(sc.dir).startswith(str(expected_compiled / "downscale" / "extra_features")),
                    f"Sidecar {sc.name} not rebased: {sc.dir}",
                )

            # Verify batch_runner runs all 5 folds unconditionally via always_run_full=True
            spec["outputs_root"] = str(tdir / "Outputs")
            spec["checkpoints_root"] = str(tdir / "Checkpoints")
            local_sweep = {
                "base_config": tmpl_raw["base_config"],
                "leaderboard_path": str(tdir / "lb.md"),
                "champion_fold_ubrmse": tmpl_raw["champion_fold_ubrmse"],
                "default_v2": tmpl_raw["default_v2"],
                "experiments": [spec],
            }
            sweep_p = tdir / "sweep.yaml"
            sweep_p.write_text(yaml.safe_dump(local_sweep, sort_keys=False), encoding="utf-8")

            seen_folds: list[int] = []

            def fake_runner(
                exp_cfg: Any,
                fold: int,
                mode: str,
                smoke_test: bool,
                resume: bool,
                overwrite: bool,
                enable_mlflow: bool,
            ) -> dict[str, Any]:
                seen_folds.append(fold)
                self.assertEqual(exp_cfg.data.compiled_dir, expected_compiled)
                self.assertEqual(exp_cfg.v2.spca_mode, "sensor_family_v2")
                pdir = exp_cfg.data.outputs_dir
                pdir.mkdir(parents=True, exist_ok=True)
                pp = pdir / f"preds_fold_{fold}.parquet"
                pd.DataFrame(
                    [
                        {
                            "time_idx": 0,
                            "fold": fold,
                            "network": "TWDB",
                            "station_id": "S1",
                            "row": fold,
                            "col": 1,
                            "obs": 0.25,
                            "pred_cal": 0.35,
                            "smap": 0.33,
                        },
                        {
                            "time_idx": 1,
                            "fold": fold,
                            "network": "TWDB",
                            "station_id": "S1",
                            "row": fold,
                            "col": 1,
                            "obs": 0.25,
                            "pred_cal": 0.15,
                            "smap": 0.17,
                        },
                    ]
                ).to_parquet(pp, index=False)
                return {
                    "completed": True,
                    "fold": fold,
                    "preds_path": str(pp),
                    "final_metrics": {"cal_ubrmse": 0.10, "cal_bias": 0.0, "r2_9km": 0.78},
                }

            rows = run_batch_queue(
                sweep_p,
                hardware="cpu",
                enable_mlflow=False,
                disable_tensorboard=True,
                fold_runner=fake_runner,
                region_config=region_yaml,
            )
            self.assertEqual(seen_folds, [0, 1, 2, 3, 4])
            self.assertEqual(rows[0]["status"], "full_5fold")

    def test_pack_colab_bundle_uses_stdlib_zstd_without_cli_binary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg_path = _write_temp_region_yaml(tdir, name="Zstd_Test")
            cfg = load_config(cfg_path)
            cdir = cfg.compiled_dir
            (cdir / "downscale" / "proxies").mkdir(parents=True, exist_ok=True)
            (cdir / "metadata.json").write_text("{}", encoding="utf-8")
            np.save(cdir / "static_1km.npy", np.zeros((1, 2, 2), dtype=np.float32))
            np.save(cdir / "spatial_folds.npy", np.zeros((2, 2), dtype=np.int32))
            (cdir / "downscale" / "v2_raw_fp16.dat").write_bytes(b"abcd" * 64)
            (cdir / "downscale" / "proxies" / "skip.dat").write_bytes(b"skip")

            zst_out = tdir / "bundle.tar.zst"
            with patch("thesis_sm.data.extra_sidecars.shutil.which", return_value=None):
                res = pack_colab_bundle(cfg, output_path=zst_out)

            self.assertEqual(res, zst_out)
            self.assertTrue(zst_out.exists())
            with tarfile.open(zst_out, "r:zst") as tf:
                names = set(tf.getnames())
            self.assertIn("metadata.json", names)
            self.assertIn("downscale/v2_raw_fp16.dat", names)
            self.assertFalse(any("proxies" in n for n in names))

    def test_pack_colab_step4a_bundle_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg_path = _write_temp_region_yaml(tdir, name="Step4A_Pack")
            cfg = load_config(cfg_path)
            cdir = cfg.compiled_dir
            (cdir / "downscale").mkdir(parents=True, exist_ok=True)

            # Missing required files must fail clearly
            with self.assertRaises(FileNotFoundError):
                pack_colab_step4a_bundle(cfg)

            (cdir / "metadata.json").write_text('{"n_days": 2}', encoding="utf-8")
            (cdir / "scalers_4a.json").write_text('{"fold_0": {}}', encoding="utf-8")
            np.save(cdir / "static_1km.npy", np.ones((2, 3, 4), dtype=np.float32))
            np.save(cdir / "spatial_folds.npy", np.zeros((3, 4), dtype=np.int32))
            (cdir / "dynamic_base.dat").write_bytes(b"\x00" * 128)
            # Non-Step4A files that must NOT be packed
            (cdir / "lst_recon_4a.dat").write_bytes(b"\x01" * 64)
            (cdir / "ground_ismn_train.dat").write_bytes(b"\x02" * 64)
            (cdir / "downscale" / "v2_raw_fp16.dat").write_bytes(b"\x03" * 64)

            with patch("thesis_sm.data.extra_sidecars.shutil.which", return_value=None):
                cli_main(["pack-colab-step4a", "--config", str(cfg_path), "--zstd-level", "1"])

            expected_out = cfg.region_dir / "colab_step4a_bundle.tar.zst"
            self.assertTrue(expected_out.exists())
            with tarfile.open(expected_out, "r:zst") as tf:
                names = set(tf.getnames())
            self.assertEqual(names, set(STEP4A_BUNDLE_FILES))

    def test_colab_region_runner_notebook_structure(self) -> None:
        nb_path = Path("notebooks/colab/colab_region_runner.ipynb")
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 6)

        all_src = []
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            all_src.append(src)
            cleaned = "\n".join(
                line if not line.lstrip().startswith(("!", "%"))
                else f"{line[: len(line) - len(line.lstrip())]}pass"
                for line in src.splitlines()
            )
            ast.parse(cleaned, filename=f"colab_region_runner_cell_{idx}.py")

        joined = "\n".join(all_src)
        for token in (
            "REGION_CONFIG",
            "train-step4a",
            "configs/champion_p5_template.yaml",
            "train-exp05a-hybrid",
            "thesis_sm.eval.exp05a_fullmap_gate",
            "runtime.unassign()",
        ):
            self.assertIn(token, joined)


if __name__ == "__main__":
    unittest.main()
