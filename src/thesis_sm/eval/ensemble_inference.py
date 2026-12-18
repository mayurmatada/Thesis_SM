"""Forward-only 5-fold streaming ensemble 1 km physical soil moisture inference."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import yaml

from thesis_sm.eval.baselines import Streaming9kmAccumulator, StreamingPorosityAccumulator
from thesis_sm.modeling.batch_runner import _apply_experiment_overrides
from thesis_sm.modeling.config import (
    ExperimentConfig,
    _rebase_extra_path,
    apply_region_config_to_experiment,
    load_experiment_config,
    resolve_region_data_paths,
)
from thesis_sm.modeling.dataset import PixelZGPUInputPreprocessor, PixelZTemporalDataset
from thesis_sm.modeling.runtime import EMA, amp_autocast, bootstrap_environment, get_device, load_checkpoint
from thesis_sm.modeling.train_v2 import _model_forward_pair, build_v2_model


def _log_progress(plog: Path, msg: str, mode: str = "a") -> None:
    try:
        with plog.open(mode, encoding="utf-8") as fh:
            fh.write(msg + "\n")
            fh.flush()
    except OSError:
        pass


def resolve_ensemble_config(
    exp_id: str,
    sweep_config: str | Path | None,
    compiled_dir: Path,
    downscale_dir: Path,
    region_config: str | Path | None = None,
) -> ExperimentConfig:
    """Resolve `ExperimentConfig` from sweep YAML + optional region config."""
    sc_path = Path(sweep_config) if sweep_config is not None else None
    if sc_path is not None and sc_path.exists():
        raw = yaml.safe_load(sc_path.read_text(encoding="utf-8")) or {}
        base_cfg_path = Path(raw.get("base_config", "configs/exp00_v2_local_unet.yaml"))
        base_cfg = load_experiment_config(base_cfg_path)
        default_v2 = raw.get("default_v2", {}) or {}
        for exp_spec in raw.get("experiments", []) or []:
            if str(exp_spec.get("id")) == str(exp_id):
                merged = copy.deepcopy(exp_spec)
                merged_v2 = dict(default_v2)
                merged_v2.update(exp_spec.get("v2", {}) or {})
                merged["v2"] = merged_v2
                cfg = _apply_experiment_overrides(base_cfg, merged)
                if region_config is not None:
                    apply_region_config_to_experiment(cfg, region_config)
                cfg.data.compiled_dir = compiled_dir
                cfg.data.downscale_dir = downscale_dir
                if region_config is not None or downscale_dir != Path("Data/Oklahoma/Compiled/downscale"):
                    extra_root = downscale_dir / "extra_features"
                    if cfg.v2.extra_feature_dir is not None:
                        cfg.v2.extra_feature_dir = _rebase_extra_path(cfg.v2.extra_feature_dir, extra_root)
                    for sc in cfg.v2.extra_sidecars:
                        sc.dir = _rebase_extra_path(sc.dir, extra_root)
                    if cfg.v2.extra_static_path is not None:
                        cfg.v2.extra_static_path = _rebase_extra_path(cfg.v2.extra_static_path, extra_root)
                return cfg
        if exp_id != "exp00_v2":
            raise KeyError(f"Experiment '{exp_id}' not found in {sc_path}")

    cfg = load_experiment_config("configs/exp00_v2_local_unet.yaml")
    cfg.v2.use_static_film = True
    cfg.v2.use_spca = True
    cfg.v2.spca_mode = "sensor_family"
    if region_config is not None:
        apply_region_config_to_experiment(cfg, region_config)
    cfg.data.compiled_dir = compiled_dir
    cfg.data.downscale_dir = downscale_dir
    return cfg


@dataclass
class FoldInferenceBundle:
    """Loaded fold model (EMA-baked, eval-only) and GPU input preprocessor."""

    fold: int
    cfg: ExperimentConfig
    preproc: PixelZGPUInputPreprocessor
    model: nn.Module
    ckpt_path: Path


def load_fold_inference_bundle(
    fold: int,
    ckpt_root: Path,
    exp_cfg: ExperimentConfig,
    compiled_dir: Path,
    downscale_dir: Path,
    device: torch.device,
    use_amp: bool,
    tag: str = "",
    shared_preproc: PixelZGPUInputPreprocessor | None = None,
    compile_model: bool = False,
) -> tuple[FoldInferenceBundle, PixelZTemporalDataset]:
    """Load `cv5_fold_{fold}{tag}/best.pt` with EMA weights baked in for forward-only inference."""
    ckpt_p = ckpt_root / f"cv5_fold_{fold}{tag}" / "best.pt"
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    ckpt = load_checkpoint(ckpt_p, map_location="cpu")
    cfg_k = copy.deepcopy(exp_cfg)
    ckpt_v2 = (ckpt.get("config") or {}).get("v2") or {}
    extra_root = downscale_dir / "extra_features"
    for attr in (
        "arch",
        "in_channels",
        "seq_len",
        "hidden_channels",
        "unet_channels",
        "temporal_dilations",
        "norm_groups",
        "pad_multiple",
        "temporal_dropout",
        "spatial_dropout",
        "use_static_film",
        "use_spca",
        "spca_mode",
        "static_noise_std",
        "static_dropout",
        "film_mode",
        "use_climate_prior",
        "prior_noise_std",
        "porosity_head_mode",
        "head_temperature",
        "extra_feature_dir",
        "extra_feature_channels",
        "extra_static_path",
        "extra_static_channels",
    ):
        if attr in ckpt_v2:
            val = ckpt_v2[attr]
            if attr in ("unet_channels", "temporal_dilations"):
                val = tuple(int(v) for v in val)
            elif attr in ("extra_feature_channels", "extra_static_channels"):
                val = tuple(str(v) for v in val)
            elif attr in ("extra_feature_dir", "extra_static_path") and val is not None:
                val = _rebase_extra_path(Path(val), extra_root)
            setattr(cfg_k.v2, attr, val)

    eff_seq = 1 if cfg_k.v2.arch in ("local_res_attn_unet", "mega_sm_net") else int(cfg_k.v2.seq_len)
    use_cl = bool(cfg_k.runtime.use_channels_last and device.type == "cuda" and eff_seq == 1)

    ds = PixelZTemporalDataset(
        compiled_dir=compiled_dir,
        downscale_dir=downscale_dir,
        val_fold=fold,
        allowed_folds=(fold,),
        seq_len=eff_seq,
        patch_size=cfg_k.v2.patch_size,
        slab_days=cfg_k.v2.slab_days,
        year_stratified=False,
        spca_mode=cfg_k.v2.spca_mode,
        extra_feature_dir=cfg_k.v2.extra_feature_dir,
        extra_feature_channels=cfg_k.v2.extra_feature_channels,
        extra_sidecars=cfg_k.v2.extra_sidecars,
        extra_static_path=cfg_k.v2.extra_static_path,
        extra_static_channels=cfg_k.v2.extra_static_channels,
        load_ground_obs=False,
    )
    preproc = PixelZGPUInputPreprocessor(
        ds,
        device=device,
        channels_last=use_cl,
        use_amp=use_amp,
        shared_source=shared_preproc,
    )

    model = build_v2_model(cfg_k, device=device, in_channels=ds.n_channels, dataset=ds)
    if use_cl:
        model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    if ckpt.get("ema_state_dict"):
        ema = EMA(model, decay=cfg_k.v2.ema_decay)
        ema.load_state_dict(ckpt["ema_state_dict"])
        ema.copy_to(model)
        del ema
    del ckpt

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if compile_model and device.type == "cuda":
        model = torch.compile(model)

    return FoldInferenceBundle(fold=fold, cfg=cfg_k, preproc=preproc, model=model, ckpt_path=ckpt_p), ds


def _resolve_amp_dtype(amp_dtype: str, device: torch.device) -> tuple[bool, str]:
    if device.type != "cuda":
        return False, "fp32"
    req = str(amp_dtype).strip().lower()
    if req in ("auto", ""):
        if torch.cuda.is_bf16_supported():
            return True, "bf16"
        return True, "fp16"
    if req in ("fp32", "float32", "none", "off"):
        return False, "fp32"
    if req in ("bf16", "bfloat16"):
        return True, "bf16"
    if req in ("fp16", "float16"):
        return True, "fp16"
    raise ValueError(f"Unsupported amp_dtype {amp_dtype!r}")


def _resolve_batch_size(batch_size: int, h: int, w: int, device: torch.device) -> int:
    if int(batch_size) > 0:
        return int(batch_size)
    n_pix = int(h) * int(w)
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        if vram_gb >= 16.0:
            return 16 if n_pix <= 100_000 else (8 if n_pix <= 250_000 else 4)
        return 4 if n_pix <= 100_000 else (2 if n_pix <= 250_000 else 1)
    return 4 if n_pix <= 100_000 else 2


def run_ensemble_fullmap_inference(
    exp_id: str,
    ckpt_root: str | Path,
    out_dir: str | Path,
    sweep_config: str | Path | None = Path("configs/champion_p5_template.yaml"),
    region_config: str | Path | None = None,
    compiled_dir: str | Path | None = None,
    downscale_dir: str | Path | None = None,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    tag: str = "",
    output_dtype: str = "float16",
    batch_size: int = 0,
    amp_dtype: str = "auto",
    device: str = "auto",
    compile_models: bool = False,
    stride: int = 1,
    progress_log_path: str | Path = Path("/tmp/thesis_sm_progress.log"),
) -> dict[str, Any]:
    """Stream 5-fold ensemble 1 km `pred_phys` inference into a single memmap + 9 km/porosity audit."""
    bootstrap_environment()
    t0 = time.perf_counter()

    if region_config is not None:
        rpaths = resolve_region_data_paths(region_config)
        cdir = Path(compiled_dir) if compiled_dir is not None else rpaths["compiled_dir"]
        ddir = Path(downscale_dir) if downscale_dir is not None else rpaths["downscale_dir"]
    else:
        cdir = Path(compiled_dir) if compiled_dir is not None else Path("Data/Oklahoma/Compiled")
        ddir = Path(downscale_dir) if downscale_dir is not None else Path("Data/Oklahoma/Compiled/downscale")

    ckpt_dir = Path(ckpt_root)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    plog = Path(progress_log_path)

    out_dt_str = str(output_dtype).strip().lower()
    if out_dt_str in ("float16", "fp16"):
        out_np_dtype = np.float16
        dtype_tag = "fp16"
    elif out_dt_str in ("float32", "fp32"):
        out_np_dtype = np.float32
        dtype_tag = "fp32"
    else:
        raise ValueError(f"output_dtype must be 'float16' or 'float32', got {output_dtype!r}")

    dev = get_device(None if device in (None, "", "auto") else device)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    use_amp, eff_amp_dtype = _resolve_amp_dtype(amp_dtype, dev)

    exp_cfg = resolve_ensemble_config(
        exp_id=exp_id,
        sweep_config=sweep_config,
        compiled_dir=cdir,
        downscale_dir=ddir,
        region_config=region_config,
    )

    fold_list = [int(f) for f in folds]
    if not fold_list:
        raise ValueError("folds must be non-empty")

    _log_progress(
        plog,
        f"=== Ensemble Full-Map Inference (exp={exp_id}, folds={fold_list}, dev={dev}, amp={eff_amp_dtype}, out={dtype_tag}) ===",
        mode="w",
    )

    bundles: list[FoldInferenceBundle] = []
    ds0: PixelZTemporalDataset | None = None
    shared_preproc: PixelZGPUInputPreprocessor | None = None
    for idx_f, f_id in enumerate(fold_list):
        bundle, ds_k = load_fold_inference_bundle(
            fold=f_id,
            ckpt_root=ckpt_dir,
            exp_cfg=exp_cfg,
            compiled_dir=cdir,
            downscale_dir=ddir,
            device=dev,
            use_amp=use_amp,
            tag=tag,
            shared_preproc=shared_preproc,
            compile_model=compile_models,
        )
        bundles.append(bundle)
        if idx_f == 0:
            ds0 = ds_k
            shared_preproc = bundle.preproc
        else:
            del ds_k

    assert ds0 is not None and shared_preproc is not None
    t_total = int(ds0.n_days)
    h, w = ds0.grid_shape
    eff_bs = _resolve_batch_size(batch_size, h, w, dev)
    target_days = np.arange(0, t_total, max(1, int(stride)), dtype=np.int32)
    n_out_days = int(len(target_days))
    day_to_pos = {int(d): i for i, d in enumerate(target_days.tolist())}

    valid_land_2d = ds0.valid_land_mask
    theta_sat_f32 = ds0.theta_sat.astype(np.float32)
    if out_np_dtype == np.float16:
        sat_f16 = theta_sat_f32.astype(np.float16)
        over = sat_f16.astype(np.float32) > theta_sat_f32
        sat_safe = np.where(over, np.nextafter(sat_f16, np.float16(0.0)), sat_f16)
        theta_sat_clamp_gpu = torch.from_numpy(sat_safe.astype(np.float32)).to(dev).unsqueeze(0)
    else:
        theta_sat_clamp_gpu = shared_preproc.theta_sat[0]  # (1, H, W)

    land_gpu_2d = shared_preproc.valid_land_mask[0, 0]  # (H, W)
    nan_scalar = torch.tensor(float("nan"), dtype=torch.float32, device=dev)

    mm_path = odir / f"ensemble_pred_phys_{dtype_tag}.dat"
    out_mm = np.memmap(mm_path, dtype=out_np_dtype, mode="w+", shape=(n_out_days, h, w))

    acc_9km = Streaming9kmAccumulator(block_size=9, min_valid_frac=0.5)
    acc_por = StreamingPorosityAccumulator()
    pixel_sum = np.zeros((h, w), dtype=np.float64)
    pixel_cnt = np.zeros((h, w), dtype=np.int32)
    daily_pred_mean = np.full(n_out_days, np.nan, dtype=np.float32)
    daily_smap_mean = np.full(n_out_days, np.nan, dtype=np.float32)
    daily_smap_valid_frac = np.zeros(n_out_days, dtype=np.float32)
    n_land = max(1, int(valid_land_2d.sum()))

    inv_k = 1.0 / float(len(bundles))
    done_days = 0
    t_stream0 = time.perf_counter()

    with torch.inference_mode():
        for batch in ds0.iter_full_grid_batches(target_days, batch_size=eff_bs, pin_memory=(dev.type == "cuda")):
            nb = dev.type == "cuda"
            raw_seq_gpu = batch["raw_seq"].to(dev, non_blocking=nb)
            day_idx_gpu = batch["day_idx"].to(dev, non_blocking=nb)
            cur_b = int(raw_seq_gpu.shape[0])

            acc_phys = torch.zeros((cur_b, h, w), dtype=torch.float32, device=dev)
            smap_gpu: torch.Tensor | None = None

            for k_i, bundle in enumerate(bundles):
                gb_k = bundle.preproc.transform_full_grid_batch(raw_seq_gpu, day_idx=day_idx_gpu)
                if k_i == 0:
                    smap_gpu = gb_k["sm_surface"][:, 0]
                with amp_autocast(dev, enabled=use_amp, dtype=eff_amp_dtype):
                    p_phys_k, _ = _model_forward_pair(
                        bundle.model,
                        gb_k["x_seq"],
                        gb_k["theta_sat"],
                        gb_k["x_static"],
                        bundle.cfg.v2.use_static_film,
                        x_prior=gb_k.get("x_prior"),
                        use_climate_prior=bundle.cfg.v2.use_climate_prior,
                    )
                acc_phys.add_(p_phys_k[:, 0].float())

            acc_phys.mul_(inv_k)
            acc_phys.clamp_(min=0.0)
            acc_phys = torch.minimum(acc_phys, theta_sat_clamp_gpu)
            acc_phys = torch.where(land_gpu_2d.unsqueeze(0), acc_phys, nan_scalar)

            pred_np = acc_phys.cpu().numpy()
            assert smap_gpu is not None
            smap_np = smap_gpu.float().cpu().numpy()

            pred_out = pred_np.astype(out_np_dtype)
            pred_f32 = pred_out.astype(np.float32)
            day_list = batch["day_idx"].tolist()
            positions = [day_to_pos[int(d)] for d in day_list]
            if len(positions) > 1 and positions == list(range(positions[0], positions[0] + len(positions))):
                out_mm[positions[0] : positions[0] + len(positions)] = pred_out
            else:
                for b_i, pos in enumerate(positions):
                    out_mm[pos] = pred_out[b_i]

            acc_9km.update(pred_f32, smap_np, valid_land_2d)
            acc_por.update(pred_f32, theta_sat_f32, valid_land_2d)

            fin_p = np.isfinite(pred_f32)
            pixel_sum += np.where(fin_p, pred_f32, 0.0).sum(axis=0, dtype=np.float64)
            pixel_cnt += fin_p.sum(axis=0, dtype=np.int32)

            for b_i, pos in enumerate(positions):
                p_slice = pred_f32[b_i][valid_land_2d]
                s_slice = smap_np[b_i][valid_land_2d]
                p_fin = np.isfinite(p_slice)
                s_fin = np.isfinite(s_slice) & (s_slice > 0.0)
                if np.any(p_fin):
                    daily_pred_mean[pos] = float(np.mean(p_slice[p_fin]))
                if np.any(s_fin):
                    daily_smap_mean[pos] = float(np.mean(s_slice[s_fin]))
                daily_smap_valid_frac[pos] = float(np.sum(s_fin) / n_land)

            done_days += cur_b
            if done_days % max(eff_bs * 10, 64) < eff_bs or done_days == n_out_days:
                elapsed = max(1e-6, time.perf_counter() - t_stream0)
                rate = done_days / elapsed
                eta = (n_out_days - done_days) / max(rate, 1e-6)
                _log_progress(
                    plog,
                    f"[ensemble-infer] [{done_days}/{n_out_days} | {100.0 * done_days / n_out_days:.1f}%] {rate:.2f} days/s | ETA {eta:.1f}s",
                )

    out_mm.flush()
    del out_mm

    mean_map = np.where(valid_land_2d & (pixel_cnt > 0), pixel_sum / np.maximum(pixel_cnt, 1), np.nan).astype(np.float32)
    mean_map_path = odir / "ensemble_mean_map.npy"
    np.save(mean_map_path, mean_map)

    dates_sel = [ds0.dates[int(d)] for d in target_days.tolist()]
    daily_stats_path = odir / "ensemble_daily_stats.npz"
    np.savez_compressed(
        daily_stats_path,
        day_indices=target_days,
        dates=np.asarray(dates_sel),
        daily_pred_mean=daily_pred_mean,
        daily_smap_mean=daily_smap_mean,
        daily_smap_valid_frac=daily_smap_valid_frac,
    )

    c9 = acc_9km.finalize()
    por = acc_por.finalize()
    elapsed_total = float(time.perf_counter() - t0)

    meta_out = {
        "exp_id": exp_id,
        "folds": fold_list,
        "checkpoints": [str(b.ckpt_path) for b in bundles],
        "compiled_dir": str(cdir),
        "downscale_dir": str(ddir),
        "memmap_path": str(mm_path),
        "memmap_file": mm_path.name,
        "mean_map_path": str(mean_map_path),
        "daily_stats_path": str(daily_stats_path),
        "shape": [n_out_days, h, w],
        "dtype": out_np_dtype.__name__,
        "stride": int(stride),
        "amp_dtype": eff_amp_dtype,
        "batch_size": eff_bs,
        "dates": dates_sel,
        "consistency_9km": c9,
        "porosity": por,
        "elapsed_sec": elapsed_total,
    }
    meta_path = odir / "ensemble_pred_phys_meta.json"
    tmp_meta = odir / ".ensemble_pred_phys_meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta_out, indent=2, default=float), encoding="utf-8")
    os.replace(tmp_meta, meta_path)

    _log_progress(
        plog,
        f"[DONE] shape={meta_out['shape']} R2_9km={c9['r2_9km']:.4f} por_viol={por['frac_total_violation']:.6f} elapsed={elapsed_total:.1f}s",
    )
    return meta_out


def _resolve_grid_crs_transform(
    region_config: str | Path | None,
    compiled_dir: Path,
) -> tuple[str, Any]:
    if region_config is not None:
        from thesis_sm.config import load_config
        from thesis_sm.grid import MasterGrid

        grid = MasterGrid.from_config(load_config(region_config))
        return grid.crs, grid.transform

    from rasterio.transform import Affine

    base_meta = json.loads((compiled_dir / "metadata.json").read_text(encoding="utf-8"))
    crs = base_meta.get("crs")
    tf_raw = base_meta.get("transform")
    if crs is None or tf_raw is None:
        raise ValueError("Provide region_config or ensure compiled_dir/metadata.json contains 'crs' and 'transform'.")
    return str(crs), Affine(*tf_raw[:6])


def export_ensemble_geotiffs(
    memmap_path: str | Path,
    meta_path: str | Path,
    out_dir: str | Path,
    day_indices: Sequence[int],
    region_config: str | Path | None = None,
) -> list[Path]:
    """Export selected day indices from the ensemble memmap as LZW-compressed float32 GeoTIFFs."""
    import rasterio

    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    t_n, h, w = (int(v) for v in meta["shape"])
    mm = np.memmap(memmap_path, dtype=np.dtype(meta["dtype"]), mode="r", shape=(t_n, h, w))
    crs, transform = _resolve_grid_crs_transform(region_config, Path(meta["compiled_dir"]))

    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    dates = meta.get("dates") or [f"day_{i:04d}" for i in range(t_n)]
    for idx in day_indices:
        i = int(idx)
        if i < 0 or i >= t_n:
            continue
        arr = np.asarray(mm[i], dtype=np.float32)
        out_tif = odir / f"pred_phys_{dates[i]}.tif"
        with rasterio.open(
            out_tif,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            dtype="float32",
            crs=crs,
            transform=transform,
            nodata=float("nan"),
            compress="lzw",
        ) as dst:
            dst.write(arr, 1)
        written.append(out_tif)
    del mm
    return written


def export_ensemble_netcdf(
    memmap_path: str | Path,
    meta_path: str | Path,
    out_nc_path: str | Path,
    region_config: str | Path | None = None,
    chunk_t: int = 64,
) -> Path:
    """Stream the ensemble memmap into a compressed CF-1.8 NetCDF4 file."""
    import netCDF4 as nc

    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    t_n, h, w = (int(v) for v in meta["shape"])
    mm = np.memmap(memmap_path, dtype=np.dtype(meta["dtype"]), mode="r", shape=(t_n, h, w))
    crs, transform = _resolve_grid_crs_transform(region_config, Path(meta["compiled_dir"]))

    out_nc = Path(out_nc_path)
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    tmp_nc = out_nc.with_name(out_nc.name + ".tmp")

    xs = transform.c + (np.arange(w, dtype=np.float64) + 0.5) * transform.a
    ys = transform.f + (np.arange(h, dtype=np.float64) + 0.5) * transform.e

    with nc.Dataset(tmp_nc, "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.8"
        ds.title = f"Thesis_SM 5-fold Ensemble 1 km Soil Moisture ({meta.get('exp_id', '')})"
        ds.crs = str(crs)
        ds.createDimension("time", t_n)
        ds.createDimension("y", h)
        ds.createDimension("x", w)

        t_var = ds.createVariable("time", "i4", ("time",))
        t_var[:] = np.arange(t_n, dtype=np.int32)
        t_var.units = f"days since {meta['dates'][0]}" if meta.get("dates") else "days"

        y_var = ds.createVariable("y", "f8", ("y",))
        y_var[:] = ys
        x_var = ds.createVariable("x", "f8", ("x",))
        x_var[:] = xs

        sm_var = ds.createVariable(
            "sm_pred_phys",
            "f4",
            ("time", "y", "x"),
            zlib=True,
            complevel=4,
            fill_value=np.float32(np.nan),
        )
        sm_var.units = "m3 m-3"
        sm_var.long_name = "5-fold ensemble 1 km physical surface soil moisture"

        step = max(1, int(chunk_t))
        for t0 in range(0, t_n, step):
            t1 = min(t_n, t0 + step)
            sm_var[t0:t1, :, :] = np.asarray(mm[t0:t1], dtype=np.float32)

    del mm
    os.replace(tmp_nc, out_nc)
    return out_nc


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Forward-only 5-fold streaming ensemble 1 km soil moisture inference")
    ap.add_argument("--exp-id", type=str, default="P5_mega48_mrms_sar_swir_reg")
    ap.add_argument("--ckpt-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sweep-config", type=Path, default=Path("configs/champion_p5_template.yaml"))
    ap.add_argument("--region-config", type=Path, default=None)
    ap.add_argument("--compiled-dir", type=Path, default=None)
    ap.add_argument("--downscale-dir", type=Path, default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--output-dtype", type=str, default="float16", choices=["float16", "float32"])
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--amp-dtype", type=str, default="auto")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--compile-models", action="store_true")
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args(argv)

    res = run_ensemble_fullmap_inference(
        exp_id=args.exp_id,
        ckpt_root=args.ckpt_root,
        out_dir=args.out_dir,
        sweep_config=args.sweep_config,
        region_config=args.region_config,
        compiled_dir=args.compiled_dir,
        downscale_dir=args.downscale_dir,
        folds=args.folds,
        tag=args.tag,
        output_dtype=args.output_dtype,
        batch_size=args.batch_size,
        amp_dtype=args.amp_dtype,
        device=args.device,
        compile_models=args.compile_models,
        stride=args.stride,
    )
    c9 = res["consistency_9km"]
    por = res["porosity"]
    print(f"Saved: {res['memmap_path']} {res['shape']} ({res['dtype']})")
    print(
        f"9 km consistency: R2={c9['r2_9km']:.4f} | r={c9['pearson_r_9km']:.4f} | "
        f"RMSE={c9['rmse_9km']:.5f} | bias={c9['bias_9km']:+.5f}"
    )
    print(f"Porosity violations: {100.0 * por['frac_total_violation']:.4f}%")


if __name__ == "__main__":
    main()
