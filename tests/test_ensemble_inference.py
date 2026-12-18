"""Unit tests for forward-only 5-fold streaming ensemble full-map inference."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from thesis_sm.eval.ensemble_inference import run_ensemble_fullmap_inference
from thesis_sm.modeling.config import load_experiment_config
from thesis_sm.modeling.dataset import (
    FORCING_CHANNELS,
    PIXEL_Z_CHANNELS,
    PixelZGPUInputPreprocessor,
    PixelZTemporalDataset,
    V2_RAW_FP16_DOY_NAME,
    V2_RAW_FP16_META_NAME,
    V2_RAW_FP16_NAME,
)
from thesis_sm.modeling.runtime import EMA
from thesis_sm.modeling.train_v2 import _model_forward_pair, build_v2_model


def _make_synthetic_ensemble_fixture(
    root: Path,
    n_days: int = 6,
    h: int = 18,
    w: int = 18,
    n_folds: int = 3,
) -> tuple[Path, Path, Path, Path, Path]:
    cdir = root / "Compiled"
    ddir = cdir / "downscale"
    ckpt_root = root / "Checkpoints" / "P5_test"
    out_dir = root / "Outputs" / "P5_test"
    cdir.mkdir(parents=True, exist_ok=True)
    ddir.mkdir(parents=True, exist_ok=True)

    dates = [f"2021-06-{d + 1:02d}" for d in range(n_days)]
    static_names = [
        "sand_0_5",
        "clay_0_5",
        "bd_0_5",
        "ksat_0_5",
        "dem_1km",
        "slope_1km",
        "slope_std_1km",
        "twi_1km",
        "theta_sat",
    ]
    (cdir / "metadata.json").write_text(
        json.dumps(
            {
                "n_days": n_days,
                "grid_shape": [h, w],
                "dates": dates,
                "dynamic_base_names": list(PIXEL_Z_CHANNELS),
                "lst_recon_4a_names": [],
                "static_names": static_names,
            }
        ),
        encoding="utf-8",
    )
    (ddir / "metadata.json").write_text(
        json.dumps(
            {
                "n_days": n_days,
                "grid_shape": [h, w],
                "static_channels": static_names[:8],
                "log_static_channels": [],
            }
        ),
        encoding="utf-8",
    )

    folds = np.zeros((h, w), dtype=np.int8)
    for k in range(n_folds):
        folds[k::n_folds, :] = k
    np.save(cdir / "spatial_folds.npy", folds)

    valid_mask = np.ones((h, w), dtype=bool)
    valid_mask[:2, :2] = False  # non-land corner
    np.save(ddir / "valid_land_mask.npy", valid_mask)

    rng = np.random.default_rng(7)
    static_arr = rng.normal(0.3, 0.05, size=(len(static_names), h, w)).astype(np.float32)
    static_arr[8] = 0.4513  # tests float16 ULP-safe porosity clamping
    static_arr[8, 5, 5] = 0.4017
    np.save(cdir / "static_1km.npy", static_arr)

    scalers = {}
    for k in range(n_folds):
        scalers[f"fold_{k}"] = {
            c: {"mean": 0.05 * k, "std": 1.0 + 0.1 * k}
            for c in list(FORCING_CHANNELS) + static_names[:8]
        }
    (ddir / "scalers.json").write_text(json.dumps(scalers), encoding="utf-8")

    np.savez_compressed(
        ddir / "pixel_clim_stats.npz",
        channel_names=np.array(PIXEL_Z_CHANNELS),
        log1p_channels=np.array([]),
        mean=np.zeros((len(PIXEL_Z_CHANNELS), h, w), dtype=np.float32),
        std=np.ones((len(PIXEL_Z_CHANNELS), h, w), dtype=np.float32),
    )

    spatial_ch = list(dict.fromkeys(list(PIXEL_Z_CHANNELS) + [c for c in FORCING_CHANNELS if c not in ("sin_doy", "cos_doy")]))
    raw = rng.normal(0.22, 0.04, size=(n_days, len(spatial_ch), h, w)).astype(np.float16)
    mm = np.memmap(ddir / V2_RAW_FP16_NAME, dtype=np.float16, mode="w+", shape=raw.shape)
    mm[:] = raw[:]
    mm.flush()
    del mm
    np.save(ddir / V2_RAW_FP16_DOY_NAME, np.zeros((n_days, 2), dtype=np.float32))
    (ddir / V2_RAW_FP16_META_NAME).write_text(
        json.dumps({"spatial_channels": spatial_ch, "offsets": [0.0] * len(spatial_ch)}),
        encoding="utf-8",
    )

    # Note: deliberately omit ground_station_obs.parquet to verify load_ground_obs=False
    exp_cfg = load_experiment_config("configs/exp00_v2_local_unet.yaml")
    exp_cfg.v2.arch = "mega_sm_net"
    exp_cfg.v2.unet_channels = (8, 16)
    exp_cfg.v2.norm_groups = 4
    exp_cfg.v2.use_static_film = True
    exp_cfg.v2.use_spca = True
    exp_cfg.v2.spca_mode = "sensor_family_v2"
    exp_cfg.v2.extra_sidecars = []
    exp_cfg.v2.extra_static_path = None
    exp_cfg.v2.extra_static_channels = ()

    for k in range(n_folds):
        torch.manual_seed(100 + k)
        ds_k = PixelZTemporalDataset(
            compiled_dir=cdir,
            downscale_dir=ddir,
            val_fold=k,
            allowed_folds=(k,),
            seq_len=1,
            patch_size=16,
            slab_days=16,
            year_stratified=False,
            spca_mode=exp_cfg.v2.spca_mode,
            load_ground_obs=False,
        )
        model_k = build_v2_model(exp_cfg, device=torch.device("cpu"), in_channels=ds_k.n_channels, dataset=ds_k)
        ema_k = EMA(model_k, decay=0.99)
        with torch.no_grad():
            for p in model_k.parameters():
                p.add_(0.02 * (k + 1))
        fdir = ckpt_root / f"cv5_fold_{k}"
        fdir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model_k.state_dict(),
                "ema_state_dict": ema_k.state_dict(),
                "config": {
                    "v2": {
                        "arch": "mega_sm_net",
                        "in_channels": ds_k.n_channels,
                        "seq_len": 1,
                        "unet_channels": [8, 16],
                        "norm_groups": 4,
                        "pad_multiple": 16,
                        "use_static_film": True,
                        "use_spca": True,
                        "spca_mode": "sensor_family_v2",
                    }
                },
            },
            fdir / "best.pt",
        )

    return cdir, ddir, ckpt_root, out_dir, valid_mask, static_arr[8]


class EnsembleInferenceTests(unittest.TestCase):
    def _compute_reference_mean(
        self,
        cdir: Path,
        ddir: Path,
        ckpt_root: Path,
        n_folds: int,
        n_days: int,
        valid_mask: np.ndarray,
        theta_sat: np.ndarray,
    ) -> np.ndarray:
        exp_cfg = load_experiment_config("configs/exp00_v2_local_unet.yaml")
        exp_cfg.v2.arch = "mega_sm_net"
        exp_cfg.v2.unet_channels = (8, 16)
        exp_cfg.v2.norm_groups = 4
        exp_cfg.v2.use_static_film = True
        exp_cfg.v2.use_spca = True
        exp_cfg.v2.spca_mode = "sensor_family_v2"
        exp_cfg.v2.pad_multiple = 16

        acc = np.zeros((n_days, *valid_mask.shape), dtype=np.float32)
        for k in range(n_folds):
            ds = PixelZTemporalDataset(
                compiled_dir=cdir,
                downscale_dir=ddir,
                val_fold=k,
                allowed_folds=(k,),
                seq_len=1,
                patch_size=16,
                slab_days=16,
                year_stratified=False,
                spca_mode="sensor_family_v2",
                load_ground_obs=False,
            )
            preproc = PixelZGPUInputPreprocessor(ds, device="cpu", channels_last=False, use_amp=False)
            model = build_v2_model(exp_cfg, device=torch.device("cpu"), in_channels=ds.n_channels, dataset=ds)
            ckpt = torch.load(ckpt_root / f"cv5_fold_{k}" / "best.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            ema = EMA(model, decay=0.99)
            ema.load_state_dict(ckpt["ema_state_dict"])
            ema.copy_to(model)
            model.eval()
            with torch.inference_mode():
                for batch in ds.iter_full_grid_batches(np.arange(n_days), batch_size=2):
                    gb = preproc.transform_full_grid_batch(batch["raw_seq"], day_idx=batch["day_idx"])
                    p_phys, _ = _model_forward_pair(model, gb["x_seq"], gb["theta_sat"], gb["x_static"], True)
                    for b_i, d_val in enumerate(batch["day_idx"].tolist()):
                        acc[int(d_val)] += p_phys[b_i, 0].numpy()

        acc /= float(n_folds)
        acc = np.clip(acc, 0.0, theta_sat[None, :, :])
        acc[:, ~valid_mask] = np.nan
        return acc

    def test_streaming_ensemble_matches_exact_mean_fp32_and_fp16(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n_days, n_folds = 6, 3
            cdir, ddir, ckpt_root, out_dir, valid_mask, theta_sat = _make_synthetic_ensemble_fixture(
                root, n_days=n_days, h=18, w=18, n_folds=n_folds
            )
            ref = self._compute_reference_mean(cdir, ddir, ckpt_root, n_folds, n_days, valid_mask, theta_sat)

            for out_dt, atol in (("float32", 1e-5), ("float16", 2e-3)):
                sub_out = out_dir / out_dt
                res = run_ensemble_fullmap_inference(
                    exp_id="exp00_v2",
                    ckpt_root=ckpt_root,
                    out_dir=sub_out,
                    sweep_config=None,
                    compiled_dir=cdir,
                    downscale_dir=ddir,
                    folds=list(range(n_folds)),
                    output_dtype=out_dt,
                    batch_size=2,
                    amp_dtype="fp32",
                    device="cpu",
                )
                mm = np.memmap(res["memmap_path"], dtype=np.dtype(res["dtype"]), mode="r", shape=tuple(res["shape"]))
                arr = np.asarray(mm, dtype=np.float32)
                del mm

                self.assertEqual(res["porosity"]["frac_total_violation"], 0.0)
                self.assertTrue(np.all(np.isnan(arr[:, ~valid_mask])))
                np.testing.assert_allclose(arr[:, valid_mask], ref[:, valid_mask], rtol=0.0, atol=atol)
                self.assertTrue(np.isfinite(res["consistency_9km"]["r2_9km"]))
                self.assertTrue((sub_out / "ensemble_pred_phys_meta.json").exists())
                self.assertTrue((sub_out / "ensemble_mean_map.npy").exists())
                self.assertTrue((sub_out / "ensemble_daily_stats.npz").exists())

    def test_shared_preproc_isolates_non_pz_extra_scalers_per_fold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n_days, h, w, n_folds = 4, 18, 18, 3
            cdir, ddir, ckpt_root, out_dir, valid_mask, theta_sat = _make_synthetic_ensemble_fixture(
                root, n_days=n_days, h=h, w=w, n_folds=n_folds
            )
            sc_dir = ddir / "extra_features" / "mix_sc"
            sc_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(19)
            ch_names = ["pz_ch", "fold_ch"]
            data = rng.normal(1.0, 0.25, size=(n_days, len(ch_names), h, w)).astype(np.float16)
            mm = np.memmap(sc_dir / "mix_sc.dat", dtype=np.float16, mode="w+", shape=data.shape)
            mm[:] = data[:]
            mm.flush()
            del mm
            (sc_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "n_days": n_days,
                        "grid_shape": [h, w],
                        "channel_names": ch_names,
                        "dat_file": "mix_sc.dat",
                        "log1p_channels": [],
                    }
                ),
                encoding="utf-8",
            )
            sc_scalers = {
                f"fold_{k}": {
                    "pz_ch": {"mean": 0.0, "std": 1.0},
                    "fold_ch": {"mean": 0.2 * k, "std": 0.5 + 0.5 * k},
                }
                for k in range(n_folds)
            }
            (sc_dir / "scalers.json").write_text(json.dumps(sc_scalers), encoding="utf-8")
            np.savez_compressed(
                sc_dir / "pixel_clim_stats.npz",
                channel_names=np.array(["pz_ch"]),
                mean=np.full((1, h, w), 0.75, dtype=np.float32),
                std=np.full((1, h, w), 0.5, dtype=np.float32),
            )

            sc_spec = [{"dir": sc_dir, "channels": ch_names, "pixel_z_channels": ["pz_ch"], "modality_group": "extra"}]
            ds0 = PixelZTemporalDataset(
                compiled_dir=cdir, downscale_dir=ddir, val_fold=0, allowed_folds=(0,),
                seq_len=1, patch_size=16, slab_days=16, year_stratified=False,
                extra_sidecars=sc_spec, load_ground_obs=False,
            )
            ds1 = PixelZTemporalDataset(
                compiled_dir=cdir, downscale_dir=ddir, val_fold=1, allowed_folds=(1,),
                seq_len=1, patch_size=16, slab_days=16, year_stratified=False,
                extra_sidecars=sc_spec, load_ground_obs=False,
            )
            p0 = PixelZGPUInputPreprocessor(ds0, device="cpu", channels_last=False, use_amp=False)
            p1_shared = PixelZGPUInputPreprocessor(ds1, device="cpu", channels_last=False, use_amp=False, shared_source=p0)
            p1_solo = PixelZGPUInputPreprocessor(ds1, device="cpu", channels_last=False, use_amp=False)

            batch = next(ds0.iter_full_grid_batches(np.arange(n_days), batch_size=2))
            gb_sh = p1_shared.transform_full_grid_batch(batch["raw_seq"], day_idx=batch["day_idx"])
            gb_so = p1_solo.transform_full_grid_batch(batch["raw_seq"], day_idx=batch["day_idx"])
            torch.testing.assert_close(gb_sh["x_seq"], gb_so["x_seq"], rtol=0.0, atol=1e-6)

            # Also verify optimized shared ensemble helper produces identical x_seq
            from thesis_sm.eval.ensemble_inference import _finalize_fold_x_seq, _prepare_shared_fullgrid_inputs

            shared_in = _prepare_shared_fullgrid_inputs(p0, batch["raw_seq"], batch["day_idx"])
            x1_opt = _finalize_fold_x_seq(p1_shared, shared_in)
            torch.testing.assert_close(x1_opt, gb_so["x_seq"][:, :, 0], rtol=0.0, atol=1e-6)
            torch.testing.assert_close(shared_in["sm_surface"], gb_so["sm_surface"], rtol=0.0, atol=1e-6)

            # Verify GPU streaming 9 km and porosity accumulators match CPU references
            from thesis_sm.eval.baselines import Streaming9kmAccumulator, StreamingPorosityAccumulator
            from thesis_sm.eval.ensemble_inference import _Streaming9kmGPU, _StreamingPorosityGPU

            pred_t = torch.from_numpy(rng.uniform(-0.02, 0.50, size=(2, h, w)).astype(np.float32))
            smap_t = shared_in["sm_surface"][:, 0]
            land_t = torch.from_numpy(valid_mask)
            sat_t = torch.from_numpy(theta_sat).unsqueeze(0)

            cpu9 = Streaming9kmAccumulator(9, 0.5)
            gpu9 = _Streaming9kmGPU(h, w, torch.device("cpu"), 9, 0.5)
            cpu9.update(pred_t.numpy(), smap_t.numpy(), valid_mask)
            gpu9.update(pred_t, smap_t, land_t)
            for k in ("n_blocks", "r2_9km", "rmse_9km", "bias_9km", "pearson_r_9km"):
                self.assertAlmostEqual(float(gpu9.finalize()[k]), float(cpu9.finalize()[k]), places=6)

            cpup = StreamingPorosityAccumulator()
            gpup = _StreamingPorosityGPU(torch.device("cpu"))
            cpup.update(pred_t.numpy(), theta_sat, valid_mask)
            gpup.update(pred_t, sat_t, land_t)
            for k in ("n_valid", "frac_below_zero", "frac_above_sat", "frac_total_violation", "max_undershoot", "max_overshoot"):
                self.assertAlmostEqual(float(gpup.finalize()[k]), float(cpup.finalize()[k]), places=6)


if __name__ == "__main__":
    unittest.main()
