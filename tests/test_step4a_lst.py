"""Unit tests for region-portable Step 4A LST Reconstruction (`step4a_lst.py`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from thesis_sm.cli import build_parser
from thesis_sm.config import PipelineConfig
from thesis_sm.modeling.step4a_lst import (
    LST3DayDataset,
    ResidualFlowUNet,
    Step4AContext,
    Step4ATrainConfig,
    _streaming_fold_stats,
    build_train_val_batch_gpu,
    check_gpu_cond,
    compute_pad_tuple,
    compute_step4b_scalers,
    default_step4a_dirs,
    make_fold_gpu,
    resolve_step4a_hardware,
    run_step4a_pipeline,
)


def _build_synthetic_compiled_region(
    root: Path,
    region_name: str = "TestRegion",
    t_len: int = 12,
    h: int = 43,
    w: int = 61,
    n_folds: int = 5,
) -> PipelineConfig:
    """Create a minimal synthetic Compiled/ directory inside `root` for fast Step 4A tests."""
    cfg = PipelineConfig.model_validate(
        {
            "region": {"name": region_name, "bbox": [-99.0, 32.0, -97.0, 33.5]},
            "time": {"start_date": "2020-01-01", "end_date": "2020-01-12"},
            "data_root": str(root / "Data"),
            "checkpoints_root": str(root / "Checkpoints"),
            "outputs_root": str(root / "Outputs"),
        }
    )
    compiled = cfg.compiled_dir
    compiled.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(1234)
    dyn_names = [
        "skin_temperature",
        "snow_cover",
        "srad",
        "tmax",
        "tmin",
        "prcp",
        "NDVI_smooth",
        "EVI_smooth",
        "LST_Day_1km",
        "LST_Night_1km",
        "lst_imputed_mask",
        "sm_surface",
    ]
    step_4a_dyn = dyn_names[:-1]  # 11 channels
    step_4b_dyn = ["sm_surface", "skin_temperature", "prcp", "NDVI_smooth"]
    static_names = ["elevation_1km", "slope_1km", "clay_0_5", "sand_0_5", "water_mask_1km"]
    step_4a_static = ["elevation_1km", "slope_1km", "clay_0_5", "sand_0_5"]
    step_4b_static = ["elevation_1km", "clay_0_5", "sand_0_5"]
    lst_4a_names = ["LST_Day", "LST_Night", "DTR", "lst_uncertainty", "lst_imputed_mask"]

    # Static stack with a small water corner
    static_arr = rng.normal(0.0, 1.0, size=(len(static_names), h, w)).astype(np.float32)
    water_mask = np.zeros((h, w), dtype=np.float32)
    water_mask[:3, :4] = 1.0
    static_arr[static_names.index("water_mask_1km")] = water_mask
    np.save(compiled / "static_1km.npy", static_arr)

    # Spatial folds (-1 on water, 0..n_folds-1 on land)
    folds = np.zeros((h, w), dtype=np.int32)
    for c in range(w):
        folds[:, c] = (c * n_folds) // w
    folds[water_mask > 0] = -1
    np.save(compiled / "spatial_folds.npy", folds)

    # Dynamic memmap
    dyn_mm = np.memmap(
        compiled / "dynamic_base.dat",
        dtype=np.float32,
        mode="w+",
        shape=(t_len, len(dyn_names), h, w),
    )
    skt = 290.0 + rng.normal(0.0, 3.0, size=(t_len, h, w)).astype(np.float32)
    day_lst = skt + 6.0 + rng.normal(0.0, 1.5, size=(t_len, h, w)).astype(np.float32)
    night_lst = skt - 4.0 + rng.normal(0.0, 1.5, size=(t_len, h, w)).astype(np.float32)

    # Inject realistic 25-40% cloud NaNs so cloud-mask pool is populated
    for t in range(t_len):
        cloud_d = rng.random((h, w)) < 0.30
        cloud_n = rng.random((h, w)) < 0.30
        day_lst[t, cloud_d] = np.nan
        night_lst[t, cloud_n] = np.nan

    dyn_mm[:, dyn_names.index("skin_temperature")] = skt
    dyn_mm[:, dyn_names.index("snow_cover")] = 0.0
    dyn_mm[:, dyn_names.index("srad")] = 250.0 + rng.normal(0.0, 20.0, size=(t_len, h, w))
    dyn_mm[:, dyn_names.index("tmax")] = 25.0 + rng.normal(0.0, 2.0, size=(t_len, h, w))
    dyn_mm[:, dyn_names.index("tmin")] = 12.0 + rng.normal(0.0, 2.0, size=(t_len, h, w))
    dyn_mm[:, dyn_names.index("prcp")] = np.abs(rng.normal(1.0, 2.0, size=(t_len, h, w)))
    dyn_mm[:, dyn_names.index("NDVI_smooth")] = 0.5 + rng.normal(0.0, 0.1, size=(t_len, h, w))
    dyn_mm[:, dyn_names.index("EVI_smooth")] = 0.35 + rng.normal(0.0, 0.08, size=(t_len, h, w))
    dyn_mm[:, dyn_names.index("LST_Day_1km")] = day_lst
    dyn_mm[:, dyn_names.index("LST_Night_1km")] = night_lst
    dyn_mm[:, dyn_names.index("lst_imputed_mask")] = 0.0
    dyn_mm[:, dyn_names.index("sm_surface")] = 0.25 + rng.normal(0.0, 0.04, size=(t_len, h, w))
    dyn_mm[:, :, water_mask > 0] = np.nan
    dyn_mm.flush()
    del dyn_mm

    # Fold-strict scalers_4a.json
    scalers_4a = {}
    for f in range(n_folds):
        fold_dict = {}
        for name in step_4a_dyn:
            if name == "lst_imputed_mask":
                fold_dict[name] = {"mean": 0.0, "std": 1.0}
            elif name in ("skin_temperature", "LST_Day_1km", "LST_Night_1km"):
                fold_dict[name] = {"mean": 290.0, "std": 5.0}
            else:
                fold_dict[name] = {"mean": 1.0, "std": 2.0}
        for name in step_4a_static:
            fold_dict[name] = {"mean": 0.0, "std": 1.0}
        scalers_4a[f"fold_{f}"] = fold_dict

    with (compiled / "scalers_4a.json").open("w", encoding="utf-8") as f:
        json.dump(scalers_4a, f, indent=2)

    meta = {
        "region_name": region_name,
        "n_days": t_len,
        "n_folds": n_folds,
        "grid_shape": [h, w],
        "static_names": static_names,
        "dynamic_base_names": dyn_names,
        "lst_recon_4a_names": lst_4a_names,
        "step_4a_dyn": step_4a_dyn,
        "step_4a_static": step_4a_static,
        "step_4b_dyn": step_4b_dyn,
        "step_4b_static": step_4b_static,
        "log1p_channels": ["prcp"],
        "log_static_channels": [],
    }
    with (compiled / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return cfg


class TestStep4ALST(unittest.TestCase):
    def test_dynamic_pad_multiple_16_odd_shapes(self) -> None:
        model = ResidualFlowUNet(cond_ch=12, target_ch=2, base_ch=16, use_ckpt=False, pad_multiple=16)
        model.eval()
        # Verify Oklahoma shape matches legacy (5, 5, 4, 5)
        self.assertEqual(compute_pad_tuple(167, 278, 16), (5, 5, 4, 5))
        self.assertEqual(compute_pad_tuple(32, 48, 16), (0, 0, 0, 0))

        for h, w in [(43, 61), (32, 48), (17, 19), (25, 33)]:
            x_tau = torch.randn(2, 2, h, w)
            tau = torch.tensor([0.1, 0.7], dtype=torch.float32)
            cond = torch.randn(2, 12, h, w)
            with torch.inference_mode():
                out = model(x_tau, tau, cond)
            self.assertEqual(tuple(out.shape), (2, 2, h, w))
            self.assertTrue(torch.isfinite(out).all())

    def test_hardware_profiles_and_default_dirs(self) -> None:
        dev_cpu = torch.device("cpu")
        p_4gb = resolve_step4a_hardware(override="rtx_4gb", device=dev_cpu)
        self.assertEqual(p_4gb.name, "rtx_4gb")
        self.assertEqual(p_4gb.amp_dtype, "fp16")
        self.assertTrue(p_4gb.use_ckpt)
        self.assertEqual(p_4gb.micro_batch_size, 4)

        p_l4 = resolve_step4a_hardware(override="colab_l4", device=dev_cpu)
        self.assertEqual(p_l4.name, "colab_l4")
        self.assertEqual(p_l4.amp_dtype, "bf16")
        self.assertFalse(p_l4.use_ckpt)
        self.assertEqual(p_l4.micro_batch_size, 16)

        p_custom = resolve_step4a_hardware(override="rtx_4gb", batch_size=8, device=dev_cpu)
        self.assertEqual(p_custom.micro_batch_size, 8)
        self.assertEqual(p_custom.grad_accum_steps, 2)

        t_spec = {"start_date": "2020-01-01", "end_date": "2020-01-12"}
        cfg_ok = PipelineConfig.model_validate(
            {"region": {"name": "Oklahoma", "bbox": [-98.8, 35.8, -95.7, 37.3]}, "time": t_spec}
        )
        cfg_tx = PipelineConfig.model_validate(
            {"region": {"name": "NorthTexas", "bbox": [-98.5, 32.0, -96.0, 33.8]}, "time": t_spec}
        )
        self.assertEqual(default_step4a_dirs(cfg_ok)[0].name, "Step4A")
        self.assertEqual(default_step4a_dirs(cfg_tx)[0].name, "Step4A_NorthTexas")

    def test_smoke_run_end_to_end_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = _build_synthetic_compiled_region(tmp_path, region_name="OddGrid", t_len=10, h=43, w=61)
            prog_log = tmp_path / "progress.log"

            # Verify GPU/CPU conditioning parity on odd (43, 61) grid
            ctx = Step4AContext(cfg.compiled_dir, tmp_path / "out_check")
            try:
                err = check_gpu_cond(ctx, fold=0, days=[0, 5, 9], device=torch.device("cpu"))
                self.assertLess(err, 1e-3)
            finally:
                ctx.close()

            train_cfg = Step4ATrainConfig(
                folds=(0,),
                epochs=1,
                batch_size=2,
                hardware="cpu",
                base_ch=16,
                smoke_test=True,
                enable_mlflow=False,
                start_mlflow_ui=False,
                device="cpu",
                progress_log_path=prog_log,
            )
            res = run_step4a_pipeline(cfg, train_cfg)

            self.assertEqual(res["grid_shape"], [43, 61])
            self.assertEqual(len(res["fold_summaries"]), 1)

            lst_path = cfg.compiled_dir / "lst_recon_4a.dat"
            scalers_4b_path = cfg.compiled_dir / "scalers_4b.json"
            self.assertTrue(lst_path.exists())
            self.assertTrue(scalers_4b_path.exists())
            self.assertTrue(prog_log.exists())

            static_arr = np.load(cfg.compiled_dir / "static_1km.npy")
            water_mask = static_arr[-1] > 0
            land_mask = ~water_mask

            lst_mm = np.memmap(lst_path, dtype=np.float32, mode="r", shape=(10, 5, 43, 61))
            try:
                for ch in range(5):
                    land_vals = lst_mm[:, ch][:, land_mask]
                    water_vals = lst_mm[:, ch][:, water_mask]
                    self.assertEqual(int(np.isnan(land_vals).sum()), 0, f"Land NaNs in channel {ch}")
                    self.assertTrue(np.isnan(water_vals).all(), f"Expected NaN on water in channel {ch}")
                # DTR == LST_Day - LST_Night on land
                np.testing.assert_allclose(
                    lst_mm[:, 2][:, land_mask],
                    lst_mm[:, 0][:, land_mask] - lst_mm[:, 1][:, land_mask],
                    atol=1e-4,
                )
            finally:
                del lst_mm

            with scalers_4b_path.open("r", encoding="utf-8") as f:
                sc4b = json.load(f)
            self.assertEqual(len(sc4b), 5)
            for fold_k, ch_dict in sc4b.items():
                self.assertEqual(ch_dict["lst_imputed_mask"], {"mean": 0.0, "std": 1.0})
                for req in ("LST_Day", "LST_Night", "DTR", "lst_uncertainty", "sm_surface", "elevation_1km"):
                    self.assertIn(req, ch_dict, f"Missing {req} in {fold_k}")
                    self.assertTrue(np.isfinite(ch_dict[req]["mean"]))
                    self.assertGreater(ch_dict[req]["std"], 0.0)

            # Verify infer_only mode works cleanly and skips already-completed days
            infer_cfg = Step4ATrainConfig(
                folds=(0,),
                hardware="cpu",
                base_ch=16,
                smoke_test=True,
                infer_only=True,
                enable_mlflow=False,
                start_mlflow_ui=False,
                device="cpu",
                progress_log_path=prog_log,
            )
            res_inf = run_step4a_pipeline(cfg, infer_cfg)
            self.assertEqual(res_inf["fold_summaries"], [])
            self.assertEqual(res_inf["lst_recon_path"], str(lst_path))

    def test_cli_parser_train_step4a(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "train-step4a",
                "--config",
                "configs/oklahoma.yaml",
                "--folds",
                "0",
                "1",
                "--epochs",
                "20",
                "--batch-size",
                "8",
                "--smoke-test",
                "--infer-only",
                "--no-mlflow-ui",
                "--crop-size",
                "256",
                "--tile-overlap",
                "64",
                "--crops-per-day",
                "2",
                "--val-every-epochs",
                "2",
                "--max-val-days",
                "128",
                "--n-unc-samples",
                "3",
                "--unc-steps",
                "2",
                "--mean-draws",
                "1",
            ]
        )
        self.assertEqual(args.command, "train-step4a")
        self.assertEqual(args.folds, [0, 1])
        self.assertEqual(args.epochs, 20)
        self.assertEqual(args.batch_size, "8")
        self.assertTrue(args.smoke_test)
        self.assertTrue(args.infer_only)
        self.assertTrue(args.no_mlflow_ui)
        self.assertEqual(args.crop_size, 256)
        self.assertEqual(args.tile_overlap, 64)
        self.assertEqual(args.crops_per_day, 2)
        self.assertEqual(args.val_every_epochs, 2)
        self.assertEqual(args.max_val_days, 128)
        self.assertEqual(args.n_unc_samples, 3)
        self.assertEqual(args.unc_steps, 2)
        self.assertEqual(args.mean_draws, 1)

    def test_gpu_train_val_cond_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = _build_synthetic_compiled_region(tmp_path, region_name="ParityGrid", t_len=8, h=43, w=61)
            ctx = Step4AContext(cfg.compiled_dir, tmp_path / "out_parity", ram_resident=True)
            try:
                dev = torch.device("cpu")
                fa = make_fold_gpu(ctx, 0, dev)
                for mode in ("train", "val"):
                    ds_cpu = LST3DayDataset(ctx, [0, 3, 7], val_fold=0, mode=mode, seed=42, gpu_cond=False)
                    ds_gpu = LST3DayDataset(ctx, [0, 3, 7], val_fold=0, mode=mode, seed=42, gpu_cond=True)
                    fl_gpu = torch.from_numpy(ds_gpu.fold_land_mask).to(dev)
                    cpu_items = [ds_cpu[i] for i in range(len(ds_cpu))]
                    cond_cpu = torch.stack([x[0] for x in cpu_items])
                    targ_cpu = torch.stack([x[1] for x in cpu_items])
                    mask_cpu = torch.stack([x[2] for x in cpu_items])

                    gpu_items = [ds_gpu[i] for i in range(len(ds_gpu))]
                    win_raw = torch.stack([x[0] for x in gpu_items])
                    cmask = torch.stack([x[1] for x in gpu_items])
                    cond_gpu, targ_gpu, mask_gpu = build_train_val_batch_gpu(ctx, win_raw, cmask, fa, fl_gpu)

                    self.assertLess(float((cond_cpu - cond_gpu).abs().max()), 1e-3)
                    self.assertLess(float((targ_cpu - targ_gpu).abs().max()), 1e-4)
                    self.assertLess(float((mask_cpu - mask_gpu).abs().max()), 1e-6)
            finally:
                ctx.close()

    def test_grid_aware_hardware_scaling(self) -> None:
        dev_cpu = torch.device("cpu")
        p_ok = resolve_step4a_hardware(override="colab_l4", device=dev_cpu, grid_shape=(167, 278))
        self.assertEqual(p_ok.micro_batch_size, 16)
        self.assertEqual(p_ok.eval_batch_size, 24)
        self.assertEqual(p_ok.infer_batch_size, 32)
        self.assertFalse(p_ok.use_ckpt)

        p_fu = resolve_step4a_hardware(override="colab_l4", device=dev_cpu, grid_shape=(600, 800))
        self.assertTrue(p_fu.use_ckpt)
        self.assertLess(p_fu.micro_batch_size, p_ok.micro_batch_size)
        self.assertGreaterEqual(p_fu.micro_batch_size * p_fu.grad_accum_steps, 16)
        self.assertLess(p_fu.eval_batch_size, p_ok.eval_batch_size)
        self.assertLess(p_fu.infer_batch_size, p_ok.infer_batch_size)

    def test_crop_hardware_profile_and_small_grid_bypass(self) -> None:
        from thesis_sm.modeling.step4a_lst import _is_crop_tiling_active

        self.assertFalse(_is_crop_tiling_active(167, 278, 256))
        self.assertTrue(_is_crop_tiling_active(606, 833, 256))
        p_crop = resolve_step4a_hardware(
            override="colab_l4",
            device=torch.device("cpu"),
            grid_shape=(606, 833),
            crop_size=256,
            vram_gb=22.5,
        )
        self.assertFalse(p_crop.use_ckpt)
        self.assertGreaterEqual(p_crop.micro_batch_size, 24)
        self.assertEqual(p_crop.grad_accum_steps, 1)

        p_4gb = resolve_step4a_hardware(
            override="rtx_4gb", device=torch.device("cpu"), grid_shape=(606, 833), crop_size=256, vram_gb=4.0
        )
        self.assertTrue(p_4gb.use_ckpt)
        self.assertLessEqual(p_4gb.micro_batch_size, 8)

        p_12gb = resolve_step4a_hardware(
            override="gpu_12gb", device=torch.device("cpu"), grid_shape=(606, 833), crop_size=256, vram_gb=12.0
        )
        self.assertFalse(p_12gb.use_ckpt)
        self.assertGreaterEqual(p_12gb.micro_batch_size, 12)

        p_a100_40 = resolve_step4a_hardware(
            override="colab_a100_g4", device=torch.device("cpu"), grid_shape=(606, 833), crop_size=256, vram_gb=40.0
        )
        self.assertFalse(p_a100_40.use_ckpt)
        self.assertGreater(p_a100_40.micro_batch_size, p_crop.micro_batch_size)
        self.assertEqual(p_a100_40.grad_accum_steps, 1)

        p_a100_80 = resolve_step4a_hardware(
            override="colab_a100_g4", device=torch.device("cpu"), grid_shape=(606, 833), crop_size=256, vram_gb=80.0
        )
        self.assertEqual(p_a100_80.micro_batch_size, 64)

    def test_slab_crop_batches_exact_coverage_and_shapes(self) -> None:
        from thesis_sm.modeling.step4a_lst import (
            LST3DayDataset,
            Step4AContext,
            build_train_val_batch_gpu,
            iter_slab_crop_batches,
            make_fold_gpu,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = _build_synthetic_compiled_region(tmp_path, region_name="SlabCrop", t_len=12, h=48, w=64)
            ctx = Step4AContext(cfg.compiled_dir, tmp_path / "out_slab", ram_resident=False)
            try:
                ds = LST3DayDataset(
                    ctx, np.arange(12), val_fold=0, mode="train", seed=42, gpu_cond=True, crop_size=32, crops_per_day=2
                )
                batches = list(iter_slab_crop_batches(ds, epoch_seed=123, batch_size=4, slab_days=5, pin_memory=False))
                self.assertEqual(sum(b[0].size(0) for b in batches), len(ds))
                for b in batches[:-1]:
                    self.assertEqual(b[0].size(0), 4)
                dev = torch.device("cpu")
                fa = make_fold_gpu(ctx, 0, dev)
                fl_gpu = torch.from_numpy(ds.fold_land_mask).to(dev)
                cond, res, mask = build_train_val_batch_gpu(ctx, batches[0][0], batches[0][1], fa, fl_gpu, crop_coords=batches[0][2])
                self.assertEqual(tuple(cond.shape[-2:]), (32, 32))
                self.assertTrue(torch.isfinite(cond).all())
                self.assertTrue(torch.isfinite(res).all())
            finally:
                ctx.close()

    def test_crop_train_and_feathered_tiled_inference(self) -> None:
        from thesis_sm.modeling.step4a_lst import _run_tiled_fn

        cond = torch.zeros((2, 4, 80, 100), dtype=torch.float32)
        out = _run_tiled_fn(
            cond,
            tile_h=32,
            tile_w=32,
            overlap=8,
            tile_batch_size=5,
            fn=lambda c: torch.full((c.size(0), 2, c.size(2), c.size(3)), 3.25, dtype=torch.float32),
        )
        self.assertLess(float((out - 3.25).abs().max()), 1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = _build_synthetic_compiled_region(tmp_path, region_name="CropTile", t_len=8, h=48, w=64)
            res = run_step4a_pipeline(
                cfg,
                Step4ATrainConfig(
                    folds=(0,),
                    epochs=1,
                    smoke_test=True,
                    crop_size=32,
                    tile_overlap=8,
                    crops_per_day=2,
                    device="cpu",
                    enable_mlflow=False,
                    start_mlflow_ui=False,
                ),
            )
            self.assertTrue(Path(res["lst_recon_path"]).exists())
            self.assertTrue(Path(res["scalers_4b_path"]).exists())

    def test_single_pass_scalers_4b_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = _build_synthetic_compiled_region(tmp_path, region_name="ScalerParity", t_len=10, h=43, w=61)
            res = run_step4a_pipeline(
                cfg,
                Step4ATrainConfig(
                    folds=(0,),
                    epochs=1,
                    batch_size=2,
                    hardware="cpu",
                    base_ch=16,
                    smoke_test=True,
                    enable_mlflow=False,
                    start_mlflow_ui=False,
                    device="cpu",
                    progress_log_path=tmp_path / "prog.log",
                ),
            )
            self.assertIsNotNone(res["scalers_4b_path"])
            ctx = Step4AContext(cfg.compiled_dir, tmp_path / "out_sc")
            try:
                sc = compute_step4b_scalers(ctx, chunk_t=4)
                for name in ctx.meta["step_4b_dyn"]:
                    ref = _streaming_fold_stats(
                        ctx.dyn_mm_ro,
                        ctx.dyn_names.index(name),
                        name,
                        ctx.folds,
                        ctx.n_folds,
                        ctx.log1p_set,
                        ctx.log_static_set,
                        apply_skew=True,
                        chunk_t=4,
                    )
                    for f in range(ctx.n_folds):
                        self.assertAlmostEqual(sc[f"fold_{f}"][name]["mean"], ref[f]["mean"], places=5)
                        self.assertAlmostEqual(sc[f"fold_{f}"][name]["std"], ref[f]["std"], places=5)
            finally:
                ctx.close()


if __name__ == "__main__":
    unittest.main()
