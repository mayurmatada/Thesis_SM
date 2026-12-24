"""Captum attribution, modality ablation, receptive-field, and internals for MegaSMNet."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from captum.attr import GradientShap, IntegratedGradients, NoiseTunnel

from thesis_sm.eval.ensemble_inference import FoldInferenceBundle, load_fold_inference_bundle, resolve_ensemble_config
from thesis_sm.eval.interpret_exp05a import _rain_state_labels, _season_series, _tercile_labels, classify_feature_family
from thesis_sm.modeling.config import resolve_region_data_paths
from thesis_sm.modeling.dataset import PixelZGPUInputPreprocessor, PixelZTemporalDataset
from thesis_sm.modeling.runtime import bootstrap_environment, get_device
from thesis_sm.models.local_unet import LocalAttentionGate, PostNormDualFiLM, StaticFiLMModulator
from thesis_sm.models.mega_sm_net import MegaSMNet, _S1SARStem

BASE_SUBGROUP_CHANNELS: dict[str, tuple[str, ...]] = {
    "base_smap": ("sm_surface_z", "dSMAP_1d"),
    "base_precip_api": ("prcp", "prcp_lag1", "API_7d", "API_14d", "API_30d", "days_since_rain", "APEI", "API_7d_z", "API_30d_z", "APEI_z"),
    "base_thermal_lst": ("LST_Day_z", "LST_Night_z", "DTR_z", "lst_imputed_mask"),
    "base_veg_opt": ("NDVI_smooth_z", "EVI_smooth_z"),
    "base_meteo": ("VPD_z", "VPD", "VPD_3d_mean", "srad", "tmax"),
    "base_season": ("sin_doy", "cos_doy"),
}


def _log_progress(plog: Path, msg: str, mode: str = "a") -> None:
    try:
        with plog.open(mode, encoding="utf-8") as fh:
            fh.write(msg + "\n")
            fh.flush()
    except OSError:
        pass


def _ubrmse(err: np.ndarray) -> float:
    fin = np.isfinite(err)
    if fin.sum() < 2:
        return float("nan")
    e = err[fin]
    return float(np.sqrt(np.mean((e - np.mean(e)) ** 2)))


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    fin = np.isfinite(y_true) & np.isfinite(y_pred)
    if fin.sum() < 2:
        return float("nan")
    yt = y_true[fin]
    yp = y_pred[fin]
    sst = float(np.sum((yt - np.mean(yt)) ** 2))
    if sst <= 1e-12:
        return float("nan")
    return float(1.0 - np.sum((yt - yp) ** 2) / sst)


class MegaCenterPixelWrapper(nn.Module):
    """FP32 Captum wrapper returning center-pixel `theta_phys` `(B,)` for `(x, x_static)`."""

    def __init__(self, model: MegaSMNet, r_loc: int, c_loc: int) -> None:
        super().__init__()
        self.model = model
        self.r_loc = int(r_loc)
        self.c_loc = int(c_loc)

    def forward(self, x: torch.Tensor, x_static: torch.Tensor, theta_sat: torch.Tensor) -> torch.Tensor:
        out = self.model(
            x.float(),
            theta_sat=theta_sat.float(),
            x_static=x_static.float(),
            return_phys_and_mp=False,
        )
        return out[:, 0, self.r_loc, self.c_loc]


def extract_mega_internals(
    bundles: Sequence[FoldInferenceBundle],
    static_norm_full: torch.Tensor | None = None,
    valid_land_mask: np.ndarray | None = None,
    static_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Extract learned stem gates, S1 tau decay, SPCA params, and Static-FiLM diagnostics."""
    gate_records: list[dict[str, Any]] = []
    tau_records: list[dict[str, Any]] = []
    spca_records: list[dict[str, Any]] = []
    film_sens_records: list[dict[str, Any]] = []

    gamma_l2_sum = None
    beta_l2_sum = None
    n_film_folds = 0
    s_days = [0, 1, 2, 3, 5, 7, 10, 14, 21, 30]

    for b in bundles:
        m = b.model
        for grp, stem in getattr(m, "modality_stems", {}).items():
            if hasattr(stem, "gate"):
                gate_records.append({"fold": int(b.fold), "modality": str(grp), "gate": float(stem.gate.detach().cpu().item())})
            if isinstance(stem, _S1SARStem):
                tau = float((F.softplus(stem.tau_param.detach().cpu().float()) + 0.5).item())
                tau_records.append({"fold": int(b.fold), "tau_days": tau})

        spca = getattr(m, "spca", None)
        if spca is not None and hasattr(spca, "get_group_params"):
            with torch.no_grad():
                scales, shifts = spca.get_group_params()
                sc_np = scales.detach().cpu().numpy()
                sh_np = shifts.detach().cpu().numpy()
                lm_np = spca.learnable_mask.detach().cpu().numpy()
                for gi, gname in enumerate(spca.group_names):
                    spca_records.append(
                        {
                            "fold": int(b.fold),
                            "group": str(gname),
                            "learnable": bool(lm_np[gi]),
                            "scale": float(sc_np[gi]),
                            "shift": float(sh_np[gi]),
                        }
                    )

        film = getattr(m, "static_film", None)
        if film is not None and static_norm_full is not None:
            dev = next(m.parameters()).device
            xs = static_norm_full.to(device=dev, dtype=torch.float32).detach().clone().requires_grad_(True)
            if isinstance(film, StaticFiLMModulator):
                s = xs.clamp(-4.0, 4.0)
                gb = film.net(s)
                gamma, beta = gb.chunk(2, dim=1)
                gamma = film.max_scale * torch.tanh(gamma)
                beta = film.max_scale * torch.tanh(beta)
            elif isinstance(film, PostNormDualFiLM):
                s = xs.clamp(-4.0, 4.0)
                z = film.stem(s)
                gamma = film.max_feat_scale * torch.tanh(film.feat_scale_head(z))
                beta = film.max_mean_offset * torch.tanh(film.mean_offset_head(z))
            else:
                gamma = beta = None

            if gamma is not None and beta is not None:
                g_l2 = torch.linalg.vector_norm(gamma[0], dim=0)
                b_l2 = torch.linalg.vector_norm(beta[0], dim=0)
                if valid_land_mask is not None:
                    lm_t = torch.from_numpy(valid_land_mask).to(dev)
                    g_obj = g_l2[lm_t].mean()
                    b_obj = b_l2[lm_t].mean()
                else:
                    g_obj = g_l2.mean()
                    b_obj = b_l2.mean()
                grad_g = torch.autograd.grad(g_obj, xs, retain_graph=True)[0][0].detach().cpu().numpy()
                grad_b = torch.autograd.grad(b_obj, xs, retain_graph=False)[0][0].detach().cpu().numpy()
                c_s = grad_g.shape[0]
                names_s = list(static_names) if static_names and len(static_names) == c_s else [f"static_{i}" for i in range(c_s)]
                for ci in range(c_s):
                    g_slice = grad_g[ci][valid_land_mask] if valid_land_mask is not None else grad_g[ci]
                    b_slice = grad_b[ci][valid_land_mask] if valid_land_mask is not None else grad_b[ci]
                    film_sens_records.append(
                        {
                            "fold": int(b.fold),
                            "static_channel": names_s[ci],
                            "gamma_sensitivity": float(np.mean(np.abs(g_slice))),
                            "beta_sensitivity": float(np.mean(np.abs(b_slice))),
                        }
                    )
                g_np = g_l2.detach().cpu().numpy()
                b_np = b_l2.detach().cpu().numpy()
                gamma_l2_sum = g_np if gamma_l2_sum is None else gamma_l2_sum + g_np
                beta_l2_sum = b_np if beta_l2_sum is None else beta_l2_sum + b_np
                n_film_folds += 1
                del g_l2, b_l2, g_obj, b_obj, grad_g, grad_b, gamma, beta
            del xs, s
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    tau_vals = [r["tau_days"] for r in tau_records]
    tau_mean = float(np.mean(tau_vals)) if tau_vals else float("nan")
    tau_std = float(np.std(tau_vals)) if tau_vals else float("nan")
    decay_curve = [{"days_since": d, "weight": float(np.exp(-d / tau_mean)) if np.isfinite(tau_mean) else float("nan")} for d in s_days]

    out: dict[str, Any] = {
        "stem_gates": gate_records,
        "s1_tau_folds": tau_records,
        "s1_tau_mean_days": tau_mean,
        "s1_tau_std_days": tau_std,
        "s1_decay_curve": decay_curve,
        "spca_params": spca_records,
        "film_sensitivity": film_sens_records,
    }
    if n_film_folds > 0 and gamma_l2_sum is not None and beta_l2_sum is not None:
        out["film_gamma_l2_map"] = (gamma_l2_sum / n_film_folds).astype(np.float32)
        out["film_beta_l2_map"] = (beta_l2_sum / n_film_folds).astype(np.float32)
    return out


def select_stratified_oof_samples(
    obs_df: pd.DataFrame,
    folds: Sequence[int],
    n_total: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically sample ~n_total OOF station-days stratified by fold, season, and wetness."""
    df = obs_df.copy()
    if "obs" not in df.columns and "soil_moisture" in df.columns:
        df["obs"] = df["soil_moisture"]
    df = df[df["fold"].isin([int(f) for f in folds]) & np.isfinite(df["obs"])].reset_index(drop=True)
    if len(df) <= int(n_total):
        return df

    df["_season"] = _season_series(df["date"]) if "date" in df.columns else "ALL"
    df["_wet"] = _tercile_labels(df["obs"].to_numpy(np.float64), ("Dry", "Normal", "Wet"))
    rng = np.random.default_rng(seed)
    groups = df.groupby(["fold", "_season", "_wet"], sort=False)
    n_grp = max(1, len(groups))
    per_grp = max(1, int(np.ceil(int(n_total) / n_grp)))
    parts = []
    for _, g in groups:
        if len(g) <= per_grp:
            parts.append(g)
        else:
            idx = rng.choice(len(g), size=per_grp, replace=False)
            parts.append(g.iloc[np.sort(idx)])
    out = pd.concat(parts, ignore_index=True)
    if len(out) > int(n_total):
        idx = np.sort(rng.choice(len(out), size=int(n_total), replace=False))
        out = out.iloc[idx].reset_index(drop=True)
    return out.drop(columns=["_season", "_wet"], errors="ignore")


def _extract_patches_for_fold(
    ds: PixelZTemporalDataset,
    preproc: PixelZGPUInputPreprocessor,
    fold_df: pd.DataFrame,
    patch_size: int = 64,
    batch_size: int = 4,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream unique days and crop `(N, C, P, P)` patches centered on each `(row, col)`."""
    p = int(patch_size)
    half = p // 2
    n = len(fold_df)
    c_in = ds.n_channels
    c_st = int(preproc.static_norm.shape[1])

    x_out = torch.empty((n, c_in, p, p), dtype=torch.float32)
    xs_out = torch.empty((n, c_st, p, p), dtype=torch.float32)
    sat_out = torch.empty((n, 1, p, p), dtype=torch.float32)

    t_arr = fold_df["time_idx"].to_numpy(np.int64)
    r_arr = fold_df["row"].to_numpy(np.int64)
    c_arr = fold_df["col"].to_numpy(np.int64)
    uniq_days = np.sort(np.unique(t_arr)).astype(np.int32)

    day_to_rows: dict[int, np.ndarray] = {}
    for d in uniq_days.tolist():
        day_to_rows[int(d)] = np.where(t_arr == int(d))[0]

    nb = device.type == "cuda"
    with torch.no_grad():
        for batch in ds.iter_full_grid_batches(uniq_days, batch_size=batch_size, pin_memory=nb):
            gb = preproc.transform_full_grid_batch(batch["raw_seq"], day_idx=batch["day_idx"])
            x_g = gb["x_seq"].float()
            xs_g = gb["x_static"].float()
            sat_g = gb["theta_sat"].float()

            x_pad = F.pad(x_g, (half, half, half, half), mode="reflect")
            xs_pad = F.pad(xs_g, (half, half, half, half), mode="reflect")
            sat_pad = F.pad(sat_g, (half, half, half, half), mode="reflect")

            b_days = batch["day_idx"].cpu().numpy().tolist()
            for bi, d_val in enumerate(b_days):
                for idx in day_to_rows[int(d_val)]:
                    rr = int(r_arr[idx])
                    cc = int(c_arr[idx])
                    x_out[idx] = x_pad[bi, :, rr : rr + p, cc : cc + p].cpu()
                    xs_out[idx] = xs_pad[bi, :, rr : rr + p, cc : cc + p].cpu()
                    sat_out[idx] = sat_pad[bi, :, rr : rr + p, cc : cc + p].cpu()
            del gb, x_g, xs_g, sat_g, x_pad, xs_pad, sat_pad
    return x_out, xs_out, sat_out


def _run_gradshap_chunked(
    gs: GradientShap,
    xb: torch.Tensor,
    xsb: torch.Tensor,
    satb: torch.Tensor,
    bg_x: torch.Tensor,
    bg_xs: torch.Tensor,
    n_samples: int,
    stdevs: float = 0.05,
    max_effective_batch: int = 24,
) -> torch.Tensor:
    """Run GradientShap in bounded-VRAM micro-batches and sample chunks, returning CPU tensor `(B, C, P, P)`."""
    b_tot = int(xb.shape[0])
    dev = xb.device
    gs_bs = 2 if max_effective_batch >= 16 else 1
    step_n = max(1, int(max_effective_batch) // gs_bs)
    out_chunks: list[torch.Tensor] = []

    for i0 in range(0, b_tot, gs_bs):
        i1 = min(b_tot, i0 + gs_bs)
        xi = xb[i0:i1]
        xsi = xsb[i0:i1]
        sati = satb[i0:i1]
        acc = None
        done_n = 0
        while done_n < int(n_samples):
            cur_n = min(step_n, int(n_samples) - done_n)
            gs_attr = gs.attribute(
                inputs=(xi, xsi),
                baselines=(bg_x.to(dev), bg_xs.to(dev)),
                additional_forward_args=(sati,),
                n_samples=cur_n,
                stdevs=stdevs,
            )
            gx_cpu = gs_attr[0].detach().cpu() * float(cur_n)
            acc = gx_cpu if acc is None else (acc + gx_cpu)
            done_n += cur_n
            del gs_attr, gx_cpu
        assert acc is not None
        out_chunks.append(acc / float(n_samples))
        del xi, xsi, sati, acc
    return torch.cat(out_chunks, dim=0)


def _radial_ring_masks(patch_size: int) -> dict[str, torch.Tensor]:
    half = patch_size // 2
    yy, xx = torch.meshgrid(torch.arange(patch_size), torch.arange(patch_size), indexing="ij")
    dist = torch.sqrt((yy - half).float() ** 2 + (xx - half).float() ** 2)
    return {
        "0_km": dist == 0.0,
        "1_3_km": (dist > 0.0) & (dist <= 3.0),
        "4_9_km": (dist > 3.0) & (dist <= 9.0),
        "10_18_km": (dist > 9.0) & (dist <= 18.0),
        "19_plus_km": dist > 18.0,
    }


def _ablate_group_predictions(
    model: MegaSMNet,
    x: torch.Tensor,
    x_static: torch.Tensor,
    theta_sat: torch.Tensor,
    r_loc: int,
    c_loc: int,
    ablation_kind: str,
    target_key: str | Sequence[int],
    batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """Run forward-only ablation on `(N, C, P, P)` patches and return center-pixel `theta_phys`."""
    n = x.shape[0]
    preds = np.empty(n, dtype=np.float64)
    stem_orig_gate = None
    if ablation_kind == "stem_bypass" and str(target_key) in model.modality_stems:
        stem = model.modality_stems[str(target_key)]
        if hasattr(stem, "gate"):
            stem_orig_gate = stem.gate.detach().clone()
            stem.gate.data.zero_()

    try:
        with torch.no_grad():
            for s0 in range(0, n, batch_size):
                s1 = min(n, s0 + batch_size)
                xb = x[s0:s1].to(device)
                xsb = x_static[s0:s1].to(device)
                satb = theta_sat[s0:s1].to(device)
                if ablation_kind == "input_zero":
                    xb = xb.clone()
                    xb[:, list(target_key), :, :] = 0.0
                elif ablation_kind == "static_film":
                    xsb = None
                out = model(xb.float(), theta_sat=satb.float(), x_static=xsb.float() if xsb is not None else None)
                preds[s0:s1] = out[:, 0, r_loc, c_loc].detach().cpu().numpy()
    finally:
        if stem_orig_gate is not None and str(target_key) in model.modality_stems:
            model.modality_stems[str(target_key)].gate.data.copy_(stem_orig_gate)
    return preds


def run_mega_interpretability(
    exp_id: str,
    ckpt_root: str | Path,
    out_dir: str | Path,
    sweep_config: str | Path | None = Path("configs/champion_p5_template.yaml"),
    region_config: str | Path | None = Path("configs/full_upper.yaml"),
    preds_dir: str | Path | None = None,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    n_samples: int = 1000,
    ig_steps: int = 32,
    gradshap_samples: int = 20,
    noise_tunnel_samples: int = 64,
    patch_size: int = 64,
    n_showcase_dates: int = 4,
    showcase_dates: Sequence[str] | None = None,
    device: str = "auto",
    seed: int = 42,
    progress_log_path: str | Path = Path("/tmp/thesis_sm_progress.log"),
    verbose: bool = True,
) -> dict[str, Any]:
    """Run 5-fold Captum IG/GradientSHAP, modality ablation, RF decay, and internals on MegaSMNet."""
    bootstrap_environment()
    t0 = time.perf_counter()
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    plog = Path(progress_log_path)
    dev = get_device(None if device in (None, "", "auto") else device)
    fold_list = [int(f) for f in folds]

    rpaths = resolve_region_data_paths(region_config) if region_config is not None else {
        "compiled_dir": Path("Data/Full_Upper/Compiled"),
        "downscale_dir": Path("Data/Full_Upper/Compiled/downscale"),
    }
    cdir = rpaths["compiled_dir"]
    ddir = rpaths["downscale_dir"]
    exp_cfg = resolve_ensemble_config(exp_id, sweep_config, cdir, ddir, region_config=region_config)

    _log_progress(plog, f"=== MegaSMNet Captum START | exp={exp_id} | dev={dev} | folds={fold_list} ===", mode="w")
    if verbose:
        print(f"MegaSMNet Captum: exp={exp_id} | dev={dev} | n_samples={n_samples} -> {odir}", flush=True)

    bundles: list[FoldInferenceBundle] = []
    ds0: PixelZTemporalDataset | None = None
    shared_preproc: PixelZGPUInputPreprocessor | None = None
    for i, f_id in enumerate(fold_list):
        b, ds_k = load_fold_inference_bundle(
            fold=f_id,
            ckpt_root=Path(ckpt_root),
            exp_cfg=exp_cfg,
            compiled_dir=cdir,
            downscale_dir=ddir,
            device=dev,
            use_amp=False,
            shared_preproc=shared_preproc,
            compile_model=False,
        )
        bundles.append(b)
        if i == 0:
            ds0 = ds_k
            shared_preproc = b.preproc
        else:
            del ds_k
    assert ds0 is not None and shared_preproc is not None

    # Load OOF station-days (prefer preds_dir parquets if available for rich covariates)
    if preds_dir is not None and Path(preds_dir).is_dir():
        obs_parts = [pd.read_parquet(Path(preds_dir) / f"preds_fold_{k}.parquet") for k in fold_list if (Path(preds_dir) / f"preds_fold_{k}.parquet").exists()]
        obs_df = pd.concat(obs_parts, ignore_index=True)
    else:
        obs_df = pd.read_parquet(ddir / "ground_station_obs.parquet")
    sample_df = select_stratified_oof_samples(obs_df, folds=fold_list, n_total=n_samples, seed=seed)

    # Extract internals
    static_names = list(getattr(ds0, "static_base_names", ()))
    internals = extract_mega_internals(
        bundles,
        static_norm_full=shared_preproc.static_norm,
        valid_land_mask=ds0.valid_land_mask,
        static_names=static_names,
    )
    film_gamma_map = internals.pop("film_gamma_l2_map", None)
    film_beta_map = internals.pop("film_beta_l2_map", None)
    (odir / "mega_internals.json").write_text(json.dumps(internals, indent=2), encoding="utf-8")

    ch_names = list(ds0.channel_names)
    n_ch = len(ch_names)
    ch_families = [classify_feature_family(c) for c in ch_names]
    ring_masks = _radial_ring_masks(patch_size)
    ring_names = list(ring_masks.keys())
    r_loc = patch_size // 2
    c_loc = patch_size // 2

    vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024.0 ** 3) if dev.type == "cuda" else 0.0
    ig_bs = 8 if vram_gb >= 16.0 else 4
    ig_internal_bs = 32 if vram_gb >= 16.0 else 8
    max_gs_eff = 24 if vram_gb >= 16.0 else 8
    nt_bs = 2 if vram_gb >= 16.0 else 1
    extract_bs = 2 if vram_gb >= 16.0 else 1

    ig_abs_sum = np.zeros(n_ch, dtype=np.float64)
    ig_sgn_sum = np.zeros(n_ch, dtype=np.float64)
    gs_abs_sum = np.zeros(n_ch, dtype=np.float64)
    gs_sgn_sum = np.zeros(n_ch, dtype=np.float64)
    nt_abs_sum = np.zeros(n_ch, dtype=np.float64)
    nt_cnt = 0
    total_pts = 0
    ig_deltas: list[float] = []
    rf_acc = {(fam, rn): 0.0 for fam in set(ch_families) for rn in ring_names}
    ablation_rows: list[dict[str, Any]] = []
    regime_acc: dict[tuple[str, str, str], list[float]] = {}

    for f_pos, bundle in enumerate(bundles):
        k = int(bundle.fold)
        fdf = sample_df[sample_df["fold"] == k].reset_index(drop=True)
        if fdf.empty:
            continue
        x_p, xs_p, sat_p = _extract_patches_for_fold(ds0, bundle.preproc, fdf, patch_size=patch_size, batch_size=extract_bs, device=dev)
        n_k = len(fdf)
        total_pts += n_k

        wrapper = MegaCenterPixelWrapper(bundle.model, r_loc=r_loc, c_loc=c_loc).to(dev)
        ig = IntegratedGradients(wrapper)
        gs = GradientShap(wrapper)

        fold_ch_attr = np.zeros((n_k, n_ch), dtype=np.float64)
        for s0 in range(0, n_k, ig_bs):
            s1 = min(n_k, s0 + ig_bs)
            xb = x_p[s0:s1].to(dev)
            xsb = xs_p[s0:s1].to(dev)
            satb = sat_p[s0:s1].to(dev)
            attr_tuple, delta = ig.attribute(
                inputs=(xb, xsb),
                baselines=(torch.zeros_like(xb), torch.zeros_like(xsb)),
                additional_forward_args=(satb,),
                n_steps=int(ig_steps),
                internal_batch_size=ig_internal_bs,
                return_convergence_delta=True,
            )
            ax = attr_tuple[0].detach().cpu()  # (B, C, P, P)
            ig_deltas.extend(np.abs(delta.detach().cpu().numpy()).tolist())
            fold_ch_attr[s0:s1] = ax.sum(dim=(2, 3)).numpy()
            ig_sgn_sum += ax.sum(dim=(0, 2, 3)).numpy()
            ig_abs_sum += ax.abs().sum(dim=(0, 2, 3)).numpy()

            for rn, rmask in ring_masks.items():
                vals = ax[:, :, rmask].abs().sum(dim=(0, 2)).numpy()
                for ci, fam in enumerate(ch_families):
                    rf_acc[(fam, rn)] += float(vals[ci])
            del attr_tuple, delta, ax

            # GradientSHAP with empirical baselines from same fold (bounded VRAM)
            bg_idx = torch.randperm(n_k)[: min(16, n_k)]
            gx = _run_gradshap_chunked(
                gs,
                xb,
                xsb,
                satb,
                x_p[bg_idx],
                xs_p[bg_idx],
                n_samples=int(gradshap_samples),
                stdevs=0.05,
                max_effective_batch=max_gs_eff,
            )
            gs_sgn_sum += gx.sum(dim=(0, 2, 3)).numpy()
            gs_abs_sum += gx.abs().sum(dim=(0, 2, 3)).numpy()
            del xb, xsb, satb, gx
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        # Optional NoiseTunnel on a small subset (bounded VRAM)
        if noise_tunnel_samples > 0:
            nt_take = min(n_k, max(1, int(noise_tunnel_samples) // len(bundles)))
            nt = NoiseTunnel(ig)
            for n0 in range(0, nt_take, nt_bs):
                n1 = min(nt_take, n0 + nt_bs)
                xn = x_p[n0:n1].to(dev)
                xsn = xs_p[n0:n1].to(dev)
                satn = sat_p[n0:n1].to(dev)
                nt_attr = nt.attribute(
                    inputs=(xn, xsn),
                    baselines=(torch.zeros_like(xn), torch.zeros_like(xsn)),
                    additional_forward_args=(satn,),
                    nt_type="smoothgrad",
                    nt_samples=4,
                    nt_samples_batch_size=1,
                    stdevs=0.05,
                    n_steps=max(8, int(ig_steps) // 2),
                    internal_batch_size=min(16, ig_internal_bs),
                )
                nt_abs_sum += nt_attr[0].detach().cpu().abs().sum(dim=(0, 2, 3)).numpy()
                del xn, xsn, satn, nt_attr
            nt_cnt += nt_take
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        # Regime stratification for IG
        obs_arr = fdf["obs"].to_numpy(np.float64)
        clay_arr = fdf["clay_0_5"].to_numpy(np.float64) if "clay_0_5" in fdf.columns else np.full(n_k, np.nan)
        regimes = {
            "season": _season_series(fdf["date"]).to_numpy() if "date" in fdf.columns else np.full(n_k, "Unknown"),
            "wetness": _tercile_labels(obs_arr, ("Dry", "Normal", "Wet")),
            "rain_state": _rain_state_labels(fdf),
            "clay_tercile": _tercile_labels(clay_arr, ("Low Clay", "Mid Clay", "High Clay")),
            "network": fdf["network"].astype(str).to_numpy() if "network" in fdf.columns else np.full(n_k, "Unknown"),
        }
        uniq_fams = sorted(set(ch_families))
        fam_mat = np.column_stack([fold_ch_attr[:, [i for i, f in enumerate(ch_families) if f == fam]].sum(axis=1) for fam in uniq_fams])
        for dim_name, labels_arr in regimes.items():
            for reg_val in np.unique(labels_arr):
                m_reg = labels_arr == reg_val
                cnt_r = int(m_reg.sum())
                if cnt_r == 0:
                    continue
                c_sums = np.abs(fam_mat[m_reg]).sum(axis=0)
                for fi, fam in enumerate(uniq_fams):
                    key = (dim_name, str(reg_val), fam)
                    if key not in regime_acc:
                        regime_acc[key] = [0.0, 0.0]
                    regime_acc[key][0] += float(c_sums[fi])
                    regime_acc[key][1] += float(cnt_r)

        # Modality & subgroup ablation
        pred_full = _ablate_group_predictions(bundle.model, x_p, xs_p, sat_p, r_loc, c_loc, "none", (), ig_internal_bs, dev)
        ub_full = _ubrmse(pred_full - obs_arr)
        r2_full = _r2_score(obs_arr, pred_full)

        ablation_targets: list[tuple[str, str, Any]] = []
        for grp in bundle.model.modality_stems.keys():
            ablation_targets.append((f"stem_bypass:{grp}", "stem_bypass", grp))
        ablation_targets.append(("static_film", "static_film", "static_film"))
        for sub_name, sub_chs in BASE_SUBGROUP_CHANNELS.items():
            idxs = [ch_names.index(c) for c in sub_chs if c in ch_names]
            if idxs:
                ablation_targets.append((sub_name, "input_zero", idxs))

        for label, kind, tgt in ablation_targets:
            pred_abl = _ablate_group_predictions(bundle.model, x_p, xs_p, sat_p, r_loc, c_loc, kind, tgt, ig_internal_bs, dev)
            diff = pred_abl - pred_full
            ablation_rows.append(
                {
                    "fold": k,
                    "ablation": label,
                    "mean_abs_delta_pred": float(np.mean(np.abs(diff))),
                    "mean_signed_delta_pred": float(np.mean(diff)),
                    "ubrmse_full": ub_full,
                    "ubrmse_ablated": _ubrmse(pred_abl - obs_arr),
                    "delta_ubrmse": _ubrmse(pred_abl - obs_arr) - ub_full,
                    "delta_r2": _r2_score(obs_arr, pred_abl) - r2_full,
                }
            )
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3) if dev.type == "cuda" else 0.0
        msg_f = (
            f"[{f_pos + 1}/{len(fold_list)}] fold={k} n={n_k} | "
            f"ig_delta_p95={np.percentile(ig_deltas, 95):.2e} | peak_vram={peak_gb:.2f} GiB | {time.perf_counter() - t0:.1f}s"
        )
        _log_progress(plog, msg_f)
        if verbose:
            print(msg_f, flush=True)
        del x_p, xs_p, sat_p, wrapper, ig, gs
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    denom = max(1, total_pts)
    ch_df = pd.DataFrame(
        {
            "channel": ch_names,
            "family": ch_families,
            "ig_mean_abs": ig_abs_sum / denom,
            "ig_mean_signed": ig_sgn_sum / denom,
            "gradshap_mean_abs": gs_abs_sum / denom,
            "gradshap_mean_signed": gs_sgn_sum / denom,
            "noisetunnel_mean_abs": nt_abs_sum / max(1, nt_cnt),
        }
    ).sort_values("ig_mean_abs", ascending=False, ignore_index=True)
    ch_df["rank"] = np.arange(1, len(ch_df) + 1)
    ch_df.to_csv(odir / "mega_channel_attributions.csv", index=False)

    pd.DataFrame(ablation_rows).to_csv(odir / "mega_modality_ablation.csv", index=False)

    rf_rows = [{"family": fam, "ring": rn, "mean_abs_attr": val / denom} for (fam, rn), val in rf_acc.items()]
    pd.DataFrame(rf_rows).to_csv(odir / "mega_receptive_field.csv", index=False)

    reg_rows = [
        {"dimension": d, "regime": rv, "family": fam, "n_rows": int(nr), "coalition_mean_abs": float(sa / max(1.0, nr))}
        for (d, rv, fam), (sa, nr) in regime_acc.items()
    ]
    reg_df = pd.DataFrame(reg_rows)
    if not reg_df.empty:
        reg_df["coalition_share_pct"] = 100.0 * reg_df["coalition_mean_abs"] / reg_df.groupby(["dimension", "regime"])["coalition_mean_abs"].transform("sum").clip(lower=1e-12)
    reg_df.to_csv(odir / "mega_regime_attributions.csv", index=False)

    # Full-map showcase diagnostics (1 day at a time, forward-only)
    if n_showcase_dates > 0 and ds0.n_days > 0:
        dates_str = [str(d) for d in getattr(ds0, "dates", np.arange(ds0.n_days).astype(str))]
        if showcase_dates:
            sel_idx = [dates_str.index(d) for d in showcase_dates if d in dates_str][: int(n_showcase_dates)]
        else:
            sel_idx = np.linspace(0, ds0.n_days - 1, num=min(int(n_showcase_dates), ds0.n_days), dtype=int).tolist()
        showcase_payload: dict[str, Any] = {"dates": np.array([dates_str[i] for i in sel_idx])}
        if film_gamma_map is not None:
            showcase_payload["film_gamma_l2"] = film_gamma_map
        if film_beta_map is not None:
            showcase_payload["film_beta_l2"] = film_beta_map

        attn_maps: list[torch.Tensor] = []
        hooks = []
        for mod in bundles[0].model.attn_gates:
            if isinstance(mod, LocalAttentionGate):
                def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                    with torch.no_grad():
                        attn_maps.append(_m.psi(F.silu(_m.w_g(inp[0]) + _m.w_x(inp[1])))[0, 0].detach().cpu())
                hooks.append(mod.register_forward_hook(_hook))
        try:
            for si, d_idx in enumerate(sel_idx):
                for batch in ds0.iter_full_grid_batches(np.array([d_idx], dtype=np.int32), batch_size=1, pin_memory=False):
                    gb = shared_preproc.transform_full_grid_batch(batch["raw_seq"], day_idx=batch["day_idx"])
                    attn_maps.clear()
                    with torch.inference_mode():
                        p_full = bundles[0].model(gb["x_seq"].float(), theta_sat=gb["theta_sat"].float(), x_static=gb["x_static"].float())[0, 0].cpu().numpy()
                    showcase_payload[f"d{si}_pred_phys"] = p_full.astype(np.float32)
                    if attn_maps:
                        showcase_payload[f"d{si}_attn_scale0"] = attn_maps[0].numpy().astype(np.float32)
                    if si == 0:
                        for grp_name, out_key in (("mrms_precip", "d0_delta_mrms"), ("s1_sar", "d0_delta_s1_sar"), ("swir_flux", "d0_delta_swir")):
                            if grp_name in bundles[0].model.modality_stems:
                                stem = bundles[0].model.modality_stems[grp_name]
                                orig_g = stem.gate.detach().clone()
                                stem.gate.data.zero_()
                                with torch.inference_mode():
                                    p_abl = bundles[0].model(gb["x_seq"].float(), theta_sat=gb["theta_sat"].float(), x_static=gb["x_static"].float())[0, 0].cpu().numpy()
                                stem.gate.data.copy_(orig_g)
                                showcase_payload[out_key] = (p_full - p_abl).astype(np.float32)
                        with torch.inference_mode():
                            p_nofilm = bundles[0].model(gb["x_seq"].float(), theta_sat=gb["theta_sat"].float(), x_static=None)[0, 0].cpu().numpy()
                        showcase_payload["d0_delta_static_film"] = (p_full - p_nofilm).astype(np.float32)
                    del gb
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
        finally:
            for h in hooks:
                h.remove()
        np.savez_compressed(odir / "mega_showcase_maps.npz", **showcase_payload)

    elapsed = time.perf_counter() - t0
    summary = {
        "exp_id": exp_id,
        "folds": fold_list,
        "n_samples": int(total_pts),
        "ig_steps": int(ig_steps),
        "ig_delta_mean": float(np.mean(ig_deltas)) if ig_deltas else float("nan"),
        "ig_delta_p95": float(np.percentile(ig_deltas, 95)) if ig_deltas else float("nan"),
        "top_10_channels": ch_df[["rank", "channel", "family", "ig_mean_abs", "gradshap_mean_abs"]].head(10).to_dict(orient="records"),
        "elapsed_sec": float(elapsed),
    }
    (odir / "mega_interpretability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _log_progress(plog, f"DONE MegaSMNet Captum | n={total_pts} | {elapsed:.1f}s")
    return summary
