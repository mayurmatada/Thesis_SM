"""Publication-grade interpretability figures for EXP-05A TreeSHAP & MegaSMNet Captum."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from thesis_sm.eval.final_viz import (
    PALETTE,
    SM_CMAP,
    _add_state_borders,
    _build_lonlat_grids,
    _clean_rectangular_extent,
    _grid_extent_lonlat,
    _plot_geo_raster,
    _save,
    apply_pub_style,
)

INTERP_FAMILY_COLORS: dict[str, str] = {
    "SMAP L4": "#6A51A3",
    "MRMS Precip": "#0072B2",
    "Sentinel-1 SAR": "#D55E00",
    "SWIR Optical": "#009E73",
    "Daymet Precip/API": "#56B4E9",
    "Daymet Meteo": "#E69F00",
    "MODIS LST/DTR": "#CC79A7",
    "Optical Veg (NDVI/EVI)": "#2CA02C",
    "ERA5/SMAP Fluxes": "#8C564B",
    "Season (DOY)": "#7A869A",
    "Static Soil/Topo": "#374151",
    "Other": "#9CA3AF",
}


def _fam_color(fam: str) -> str:
    return INTERP_FAMILY_COLORS.get(fam, "#9CA3AF")


def plot_exp05a_suite(
    exp05a_interp_dir: str | Path,
    out_dir: str | Path | None = None,
    region_title: str = "Full Upper",
) -> dict[str, Path]:
    """Generate the 4 EXP-05A TreeSHAP interpretability figures."""
    apply_pub_style()
    idir = Path(exp05a_interp_dir)
    odir = Path(out_dir) if out_dir is not None else idir
    feat_df = pd.read_csv(idir / "feature_shap_global.csv")
    fam_df = pd.read_csv(idir / "family_shap_by_fold.csv")
    rep_df = pd.read_csv(idir / "repr_type_shap.csv")
    reg_df = pd.read_csv(idir / "family_shap_by_regime.csv")
    bee_df = pd.read_parquet(idir / "beeswarm_sample.parquet")

    saved: dict[str, Path] = {}

    # 1. Global Top-25 + Repr Spectrum + Modality Share
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={"width_ratios": [1.45, 1.0]})
    top25 = feat_df.head(25).iloc[::-1]
    colors = [_fam_color(f) for f in top25["family"]]
    axes[0].barh(top25["feature"], top25["mean_abs_shap_hybrid"] * 1000.0, xerr=top25["fold_std_abs_shap"] * 1000.0, color=colors, edgecolor="white", capsize=2)
    axes[0].set_xlabel("Mean |TreeSHAP| (10⁻³ m³/m³, hybrid-weighted)")
    axes[0].set_title(f"{region_title} EXP-05A: Top 25 Features (5-Fold OOF)")

    rep_order = ["raw", "pxanom", "ewm_3d", "ewm_7d", "ewm_14d", "ewm_30d", "ewm_60d", "ewm_90d"]
    rep_sub = rep_df.set_index("repr_type").reindex([r for r in rep_order if r in set(rep_df["repr_type"])]).reset_index()
    axes[1].bar(rep_sub["repr_type"], rep_sub["coalition_share_pct"], color=PALETTE["hybrid"], edgecolor="white")
    axes[1].set_ylabel("Coalition Share (%)")
    axes[1].set_title("Temporal Memory & Anomaly Representation Share")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    p1 = _save(fig, odir, "exp05a_01_global_shap_top25.png")
    plt.close(fig)
    if p1:
        saved["global_top25"] = p1

    # 2. Beeswarm Top-15
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    top15 = feat_df["feature"].head(15).tolist()[::-1]
    rng = np.random.default_rng(0)
    for yi, fname in enumerate(top15):
        xc, sc = f"x__{fname}", f"shap__{fname}"
        if xc not in bee_df.columns or sc not in bee_df.columns:
            continue
        xv = bee_df[xc].to_numpy(np.float64)
        sv = bee_df[sc].to_numpy(np.float64) * 1000.0
        fin = np.isfinite(xv) & np.isfinite(sv)
        if fin.sum() < 5:
            continue
        lo, hi = np.nanpercentile(xv[fin], [2, 98])
        norm_x = np.clip((xv[fin] - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        yj = yi + rng.uniform(-0.22, 0.22, size=int(fin.sum()))
        ax.scatter(sv[fin], yj, c=norm_x, cmap="coolwarm", s=6, alpha=0.55, rasterized=True)
    ax.axvline(0.0, color="#374151", lw=0.9, ls="--")
    ax.set_yticks(range(len(top15)))
    ax.set_yticklabels(top15)
    ax.set_xlabel("TreeSHAP Contribution to Hybrid Prediction (10⁻³ m³/m³)")
    ax.set_title(f"{region_title} EXP-05A: Beeswarm (Top 15 Features)")
    fig.tight_layout()
    p2 = _save(fig, odir, "exp05a_02_beeswarm_and_dependence.png")
    plt.close(fig)
    if p2:
        saved["beeswarm"] = p2

    # 3. Regime Heatmap
    dims = [d for d in ("season", "wetness", "rain_state", "clay_tercile") if d in set(reg_df["dimension"])]
    if dims:
        fig, axes = plt.subplots(1, len(dims), figsize=(4.3 * len(dims), 5.8), sharey=True)
        if len(dims) == 1:
            axes = [axes]
        for ax, dim in zip(axes, dims):
            piv = reg_df[reg_df["dimension"] == dim].pivot(index="family", columns="regime", values="coalition_share_pct").fillna(0.0)
            im = ax.imshow(piv.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(25.0, float(piv.to_numpy().max())))
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels(piv.columns, rotation=30, ha="right", fontsize=8.5)
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels(piv.index, fontsize=8.5)
            ax.set_title(dim.replace("_", " ").title())
            for r_i in range(len(piv.index)):
                for c_i in range(len(piv.columns)):
                    val = piv.iloc[r_i, c_i]
                    ax.text(c_i, r_i, f"{val:.1f}", ha="center", va="center", fontsize=7.5, color="white" if val > 18 else "black")
        fig.suptitle(f"{region_title} EXP-05A: Modality Coalition Share (%) Across Regimes", y=1.02)
        fig.tight_layout()
        p3 = _save(fig, odir, "exp05a_03_regime_heatmap.png")
        plt.close(fig)
        if p3:
            saved["regime_heatmap"] = p3

    # 4. Fold Stability
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fam_agg = fam_df.groupby("family", as_index=False).agg(mean=("coalition_share_pct", "mean"), std=("coalition_share_pct", "std")).sort_values("mean", ascending=True)
    ax.barh(fam_agg["family"], fam_agg["mean"], xerr=fam_agg["std"].fillna(0.0), color=[_fam_color(f) for f in fam_agg["family"]], edgecolor="white", capsize=3)
    ax.set_xlabel("5-Fold Mean Coalition Share (%) ± SD")
    ax.set_title(f"{region_title} EXP-05A: 5-Fold Modality Stability")
    fig.tight_layout()
    p4 = _save(fig, odir, "exp05a_04_fold_stability.png")
    plt.close(fig)
    if p4:
        saved["fold_stability"] = p4

    return saved


def plot_mega_suite(
    mega_interp_dir: str | Path,
    compiled_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    region_title: str = "Full Upper",
) -> dict[str, Path]:
    """Generate the 5 MegaSMNet Captum, ablation, internals, and spatial showcase figures."""
    apply_pub_style()
    mdir = Path(mega_interp_dir)
    odir = Path(out_dir) if out_dir is not None else mdir
    ch_df = pd.read_csv(mdir / "mega_channel_attributions.csv")
    abl_df = pd.read_csv(mdir / "mega_modality_ablation.csv")
    rf_df = pd.read_csv(mdir / "mega_receptive_field.csv")
    internals = json.loads((mdir / "mega_internals.json").read_text(encoding="utf-8"))
    saved: dict[str, Path] = {}

    # 1. Captum IG Top-25 + GradientSHAP cross-check
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    top25 = ch_df.head(25).iloc[::-1]
    axes[0].barh(top25["channel"], top25["ig_mean_abs"] * 1000.0, color=[_fam_color(f) for f in top25["family"]], edgecolor="white")
    axes[0].set_xlabel("Captum Integrated Gradients |Attr| (10⁻³ m³/m³)")
    axes[0].set_title(f"{region_title} MegaSMNet: Top 25 Channels (IG)")

    rho, _ = stats.spearmanr(ch_df["ig_mean_abs"], ch_df["gradshap_mean_abs"])
    axes[1].scatter(ch_df["ig_mean_abs"] * 1000.0, ch_df["gradshap_mean_abs"] * 1000.0, c=[_fam_color(f) for f in ch_df["family"]], s=42, alpha=0.85)
    axes[1].set_xlabel("Integrated Gradients |Attr| (10⁻³)")
    axes[1].set_ylabel("GradientSHAP |Attr| (10⁻³)")
    axes[1].set_title(f"IG vs. GradientSHAP Consistency (Spearman ρ = {rho:.3f})")
    fig.tight_layout()
    p1 = _save(fig, odir, "mega_01_captum_channel_and_modality.png")
    plt.close(fig)
    if p1:
        saved["captum_channels"] = p1

    # 2. Modality Ablation + Receptive Field
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    abl_agg = abl_df.groupby("ablation", as_index=False).agg(mean=("delta_ubrmse", "mean"), std=("delta_ubrmse", "std")).sort_values("mean", ascending=True)
    axes[0].barh(abl_agg["ablation"], abl_agg["mean"] * 1000.0, xerr=abl_agg["std"].fillna(0.0) * 1000.0, color=PALETTE["p5_cal"], edgecolor="white", capsize=2)
    axes[0].axvline(0.0, color="#374151", lw=0.8, ls="--")
    axes[0].set_xlabel("ΔubRMSE on Ablation (10⁻³ m³/m³, positive = degradation)")
    axes[0].set_title(f"{region_title} MegaSMNet: Modality & Subgroup Ablation")

    ring_order = ["0_km", "1_3_km", "4_9_km", "10_18_km", "19_plus_km"]
    top_fams = rf_df.groupby("family")["mean_abs_attr"].sum().sort_values(ascending=False).head(6).index.tolist()
    for fam in top_fams:
        sub = rf_df[rf_df["family"] == fam].set_index("ring").reindex(ring_order)
        axes[1].plot(ring_order, sub["mean_abs_attr"] * 1000.0, marker="o", lw=1.8, label=fam, color=_fam_color(fam))
    axes[1].set_ylabel("Mean |IG Attr| (10⁻³ m³/m³)")
    axes[1].set_title("Spatial Receptive Field Decay by Distance Ring")
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    p2 = _save(fig, odir, "mega_02_modality_ablation_and_rf.png")
    plt.close(fig)
    if p2:
        saved["ablation_rf"] = p2

    # 3. Internals (Stem Gates, S1 Tau, SPCA)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    gates_df = pd.DataFrame(internals.get("stem_gates", []))
    if not gates_df.empty:
        g_agg = gates_df.groupby("modality", as_index=False).agg(mean=("gate", "mean"), std=("gate", "std"))
        axes[0].bar(g_agg["modality"], g_agg["mean"], yerr=g_agg["std"].fillna(0.0), color=PALETTE["p5_cal"], capsize=3)
    axes[0].set_title("Learned Modality Stem Gates")
    axes[0].set_ylabel("Gate Value")

    dc = pd.DataFrame(internals.get("s1_decay_curve", []))
    if not dc.empty:
        axes[1].plot(dc["days_since"], dc["weight"], marker="o", color=PALETTE["hybrid"], lw=2.0)
        tau_m = internals.get("s1_tau_mean_days", float("nan"))
        axes[1].set_title(f"S1 SAR Temporal Decay (τ = {tau_m:.2f} d)")
    axes[1].set_xlabel("Days Since Overpass")
    axes[1].set_ylabel("exp(-Δt / τ)")

    spca_df = pd.DataFrame(internals.get("spca_params", []))
    if not spca_df.empty:
        s_agg = spca_df.groupby("group", as_index=False).agg(scale=("scale", "mean"), shift=("shift", "mean"))
        axes[2].barh(s_agg["group"], s_agg["scale"], color=PALETTE["good"], alpha=0.85)
        axes[2].axvline(1.0, color="#374151", ls="--", lw=0.8)
    axes[2].set_title("SPCA Sensor-Family Scales")
    axes[2].set_xlabel("Learned Scale")
    fig.tight_layout()
    p3 = _save(fig, odir, "mega_03_architecture_internals.png")
    plt.close(fig)
    if p3:
        saved["internals"] = p3

    # 4. Regime Attribution Shifts
    reg_p = mdir / "mega_regime_attributions.csv"
    if reg_p.exists():
        reg_df = pd.read_csv(reg_p)
        dims = [d for d in ("season", "wetness", "rain_state", "clay_tercile") if d in set(reg_df["dimension"])]
        if dims:
            fig, axes = plt.subplots(1, len(dims), figsize=(4.3 * len(dims), 5.6), sharey=True)
            if len(dims) == 1:
                axes = [axes]
            for ax, dim in zip(axes, dims):
                piv = reg_df[reg_df["dimension"] == dim].pivot(index="family", columns="regime", values="coalition_share_pct").fillna(0.0)
                ax.imshow(piv.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(25.0, float(piv.to_numpy().max())))
                ax.set_xticks(range(len(piv.columns)))
                ax.set_xticklabels(piv.columns, rotation=30, ha="right", fontsize=8.5)
                ax.set_yticks(range(len(piv.index)))
                ax.set_yticklabels(piv.index, fontsize=8.5)
                ax.set_title(dim.replace("_", " ").title())
            fig.suptitle(f"{region_title} MegaSMNet: Captum Modality Share (%) Across Regimes", y=1.02)
            fig.tight_layout()
            p4 = _save(fig, odir, "mega_04_regime_attribution_shifts.png")
            plt.close(fig)
            if p4:
                saved["regime_shifts"] = p4

    # 5. Spatial Showcase Maps
    npz_p = mdir / "mega_showcase_maps.npz"
    if npz_p.exists():
        npz = np.load(npz_p, allow_pickle=False)
        keys = ("d0_pred_phys", "d0_attn_scale0", "film_gamma_l2", "d0_delta_mrms", "d0_delta_s1_sar", "d0_delta_swir", "d0_delta_static_film")
        panels = [(k, npz[k]) for k in keys if k in npz]
        if panels:
            ncols = min(4, len(panels))
            nrows = int(np.ceil(len(panels) / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.0 * nrows))
            axes_flat = np.atleast_1d(axes).ravel()
            for ax, (title, arr) in zip(axes_flat, panels):
                if "delta_" in title:
                    vmax = max(1e-4, float(np.nanpercentile(np.abs(arr), 98)))
                    ax.imshow(arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="upper")
                else:
                    ax.imshow(arr, cmap=SM_CMAP if "pred" in title else "magma", origin="upper")
                ax.set_title(title)
                ax.axis("off")
            for ax in axes_flat[len(panels) :]:
                ax.axis("off")
            fig.suptitle(f"{region_title} MegaSMNet: Spatial Showcase & Internals", y=1.02)
            fig.tight_layout()
            p5 = _save(fig, odir, "mega_05_spatial_showcase_maps.png")
            plt.close(fig)
            if p5:
                saved["showcase_maps"] = p5

    return saved


def plot_champion_comparison(
    exp05a_interp_dir: str | Path,
    mega_interp_dir: str | Path,
    out_dir: str | Path,
    region_title: str = "Full Upper",
) -> Path | None:
    """Side-by-side modality attribution comparison: MegaSMNet Captum IG vs EXP-05A TreeSHAP."""
    apply_pub_style()
    fam_exp = pd.read_csv(Path(exp05a_interp_dir) / "family_shap_by_fold.csv").groupby("family", as_index=False)["coalition_share_pct"].mean()
    ch_mega = pd.read_csv(Path(mega_interp_dir) / "mega_channel_attributions.csv")
    fam_mega = ch_mega.groupby("family", as_index=False)["ig_mean_abs"].sum()
    fam_mega["mega_share_pct"] = 100.0 * fam_mega["ig_mean_abs"] / max(1e-12, float(fam_mega["ig_mean_abs"].sum()))

    merged = pd.merge(fam_exp.rename(columns={"coalition_share_pct": "exp05a_pct"}), fam_mega[["family", "mega_share_pct"]], on="family", how="outer").fillna(0.0)
    merged = merged.sort_values("exp05a_pct", ascending=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    y = np.arange(len(merged))
    h = 0.38
    ax.barh(y - h / 2, merged["mega_share_pct"], height=h, color=PALETTE["p5_cal"], label="MegaSMNet (Captum IG)")
    ax.barh(y + h / 2, merged["exp05a_pct"], height=h, color=PALETTE["hybrid"], label="EXP-05A (TreeSHAP)")
    ax.set_yticks(y)
    ax.set_yticklabels(merged["family"])
    ax.set_xlabel("Modality Attribution Share (%)")
    ax.set_title(f"{region_title} Champion: MegaSMNet vs. EXP-05A Modality Drivers")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p = _save(fig, out_dir, "champion_06_mega_vs_exp05a_drivers.png")
    plt.close(fig)
    return p
