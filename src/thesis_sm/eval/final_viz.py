"""Publication-grade final results visualization & error analysis for Thesis_SM.

Supports `TxSON`, `northern_ok_ref` (Oklahoma), and `Full_Upper` (including the
streaming 11-year 1 km 5-fold ensemble cube when present).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyproj
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import stats

# ---------------------------------------------------------------------------
# Style & palette (colorblind-safe Okabe-Ito inspired)
# ---------------------------------------------------------------------------
PALETTE = {
    "obs": "#1B1F23",
    "smap": "#7A869A",
    "p5_phys": "#56B4E9",
    "p5_cal": "#0072B2",
    "hybrid": "#D55E00",
    "good": "#009E73",
    "warn": "#E69F00",
    "bad": "#CC79A7",
    "grid": "#E5E7EB",
    "spine": "#9CA3AF",
}

NETWORK_COLORS = {
    "Mesonet": "#0072B2",
    "TexMesonet": "#009E73",
    "ARM": "#D55E00",
    "USCRN": "#CC79A7",
    "SOILSCAPE": "#E69F00",
    "SCAN": "#56B4E9",
    "TxSON": "#0072B2",
}

NETWORK_MARKERS = {
    "Mesonet": "o",
    "TexMesonet": "s",
    "ARM": "^",
    "USCRN": "D",
    "SOILSCAPE": "v",
    "SCAN": "P",
    "TxSON": "o",
}

FAMILY_COLORS = {
    "MRMS Precip": "#0072B2",
    "Sentinel-1 SAR": "#D55E00",
    "SWIR / Optical": "#009E73",
    "SMAP / ERA5 Flux": "#6A51A3",
    "MODIS LST / DTR": "#E69F00",
    "Daymet / NDVI": "#56B4E9",
    "Other": "#7A869A",
}

SM_CMAP = "YlGnBu"

STATES_JSON = Path(__file__).resolve().parents[1] / "data" / "us_states.json"
_STATES_CACHE: list[dict[str, Any]] | None = None


def apply_pub_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": PALETTE["spine"],
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E5E7EB",
            "savefig.bbox": "tight",
            "savefig.dpi": 180,
        }
    )


def _save(fig: plt.Figure, out_dir: Path | str | None, name: str) -> Path | None:
    if out_dir is None:
        return None
    p = Path(out_dir) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=180, bbox_inches="tight", facecolor="white")
    return p


def _load_states() -> list[dict[str, Any]]:
    global _STATES_CACHE
    if _STATES_CACHE is None and STATES_JSON.exists():
        raw = json.loads(STATES_JSON.read_text(encoding="utf-8"))
        _STATES_CACHE = raw if isinstance(raw, list) else raw.get("states", [])
    return _STATES_CACHE or []


def _grid_transformer(meta: dict[str, Any]) -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(meta["crs"], "EPSG:4326", always_xy=True)


def _pixel_to_lonlat(rows: np.ndarray, cols: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    t = meta["transform"]
    x = t[2] + (np.asarray(cols, dtype=np.float64) + 0.5) * t[0] + (np.asarray(rows, dtype=np.float64) + 0.5) * t[1]
    y = t[5] + (np.asarray(cols, dtype=np.float64) + 0.5) * t[3] + (np.asarray(rows, dtype=np.float64) + 0.5) * t[4]
    tr = _grid_transformer(meta)
    return tr.transform(x, y)


def _grid_extent_lonlat(meta: dict[str, Any]) -> tuple[float, float, float, float]:
    if "bbox_wgs84" in meta and len(meta["bbox_wgs84"]) == 4:
        w, s, e, n = meta["bbox_wgs84"]
        return (float(w), float(e), float(s), float(n))
    h, w = meta["grid_shape"]
    lons, lats = _pixel_to_lonlat(np.array([0, h - 1, 0, h - 1]), np.array([0, 0, w - 1, w - 1]), meta)
    return (float(np.min(lons)), float(np.max(lons)), float(np.min(lats)), float(np.max(lats)))


def _build_lonlat_grids(meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 2D WGS84 (lon, lat) pixel-center grids to eliminate UTM-vs-LonLat tapering."""
    h, w = meta["grid_shape"]
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    lons, lats = _pixel_to_lonlat(rr, cc, meta)
    return lons.astype(np.float32), lats.astype(np.float32)


def _clean_rectangular_extent(
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    mask: np.ndarray,
    fallback: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Compute the largest inscribed WGS84 rectangle so maps have zero UTM-corner tapering."""
    H, W = mask.shape
    r_idx = np.where(mask.sum(axis=1) > 0.5 * W)[0]
    if len(r_idx) < 4:
        return fallback
    top_rows = r_idx[: min(5, len(r_idx))]
    bot_rows = r_idx[-min(5, len(r_idx)) :]
    w_top = float(np.median([lon_grid[r, np.where(mask[r])[0][0]] for r in top_rows]))
    w_bot = float(np.median([lon_grid[r, np.where(mask[r])[0][0]] for r in bot_rows]))
    e_top = float(np.median([lon_grid[r, np.where(mask[r])[0][-1]] for r in top_rows]))
    e_bot = float(np.median([lon_grid[r, np.where(mask[r])[0][-1]] for r in bot_rows]))
    inset = 0.02
    w_in = max(w_top, w_bot) + inset
    e_in = min(e_top, e_bot) - inset
    if w_in >= e_in:
        return fallback

    mid_r = int(r_idx[len(r_idx) // 2])
    c_in = np.where((lon_grid[mid_r] >= w_in) & (lon_grid[mid_r] <= e_in))[0]
    if len(c_in) < 4:
        return fallback
    top_lats = [lat_grid[np.where(mask[:, c])[0][0], c] for c in c_in if mask[:, c].any()]
    bot_lats = [lat_grid[np.where(mask[:, c])[0][-1], c] for c in c_in if mask[:, c].any()]
    if not top_lats or not bot_lats:
        return fallback
    n_in = float(np.percentile(top_lats, 2)) - inset
    s_in = float(np.percentile(bot_lats, 98)) + inset
    if s_in >= n_in:
        return fallback
    return (w_in, e_in, s_in, n_in)


def _plot_geo_raster(
    ax: plt.Axes,
    arr: np.ndarray,
    bundle: dict[str, Any],
    cmap: Any,
    vmin: float | None = None,
    vmax: float | None = None,
    alpha: float = 1.0,
) -> Any:
    """Plot a 2D raster in true WGS84 lon/lat coordinates with clean rectangular framing."""
    return ax.pcolormesh(
        bundle["lon_grid"],
        bundle["lat_grid"],
        arr,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="nearest",
        rasterized=True,
        alpha=alpha,
    )


def _add_state_borders(ax: plt.Axes, extent: tuple[float, float, float, float], color: str = "#374151", lw: float = 0.9, zorder: int = 4) -> None:
    w, e, s, n = extent
    pad = 0.5
    for st in _load_states():
        for ring in st.get("rings", []):
            arr = np.asarray(ring, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] < 2:
                continue
            if arr[:, 0].max() < w - pad or arr[:, 0].min() > e + pad:
                continue
            if arr[:, 1].max() < s - pad or arr[:, 1].min() > n + pad:
                continue
            ax.plot(arr[:, 0], arr[:, 1], color=color, linewidth=lw, alpha=0.85, zorder=zorder)
    ax.set_xlim(w, e)
    ax.set_ylim(s, n)
    ax.set_aspect(1.0 / max(0.3, np.cos(np.deg2rad(0.5 * (s + n)))))


def _classify_feature(name: str) -> str:
    lo = name.lower()
    if "mrms" in lo or lo.startswith("prcp") or lo.startswith("api_") or lo == "apei":
        return "MRMS Precip"
    if lo.startswith("s1_"):
        return "Sentinel-1 SAR"
    if any(k in lo for k in ("optram", "ndmi", "nmdi", "swir")):
        return "SWIR / Optical"
    if any(k in lo for k in ("era5", "sm_rootzone", "sm_profile", "smap", "lh_flux", "sh_flux", "soil_temp")):
        return "SMAP / ERA5 Flux"
    if any(k in lo for k in ("lst_", "dtr")):
        return "MODIS LST / DTR"
    if any(k in lo for k in ("ndvi", "evi", "vpd", "srad", "tmax", "doy")):
        return "Daymet / NDVI"
    return "Other"


def _season_from_month(m: int) -> str:
    if m in (12, 1, 2):
        return "DJF"
    if m in (3, 4, 5):
        return "MAM"
    if m in (6, 7, 8):
        return "JJA"
    return "SON"


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def _core_metrics(obs: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(obs) & np.isfinite(pred)
    y = np.asarray(obs[mask], dtype=np.float64)
    p = np.asarray(pred[mask], dtype=np.float64)
    if y.size < 2:
        return {k: np.nan for k in ("n", "rmse", "ubrmse", "bias", "r", "r2", "kge")}
    err = p - y
    bias = float(np.mean(err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ubrmse = float(np.std(err, ddof=0))
    std_y = float(np.std(y, ddof=0))
    std_p = float(np.std(p, ddof=0))
    r = float(np.corrcoef(y, p)[0, 1]) if (std_y > 1e-12 and std_p > 1e-12) else np.nan
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan
    if np.isfinite(r) and std_y > 1e-12 and abs(np.mean(y)) > 1e-12:
        alpha = std_p / std_y
        beta = np.mean(p) / np.mean(y)
        kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    else:
        kge = np.nan
    return {"n": float(y.size), "rmse": rmse, "ubrmse": ubrmse, "bias": bias, "r": r, "r2": r2, "kge": kge}


def _decomp_metrics(df: pd.DataFrame, pred_col: str, obs_col: str = "obs") -> dict[str, float]:
    sub = df[["station_key", obs_col, pred_col]].dropna()
    if len(sub) < 2:
        return {"ubrmse": np.nan, "within_ubrmse": np.nan, "between_std": np.nan, "st_med_r2": np.nan}
    err = sub[pred_col].to_numpy(np.float64) - sub[obs_col].to_numpy(np.float64)
    ub = float(np.std(err, ddof=0))
    st_mean_err = sub.assign(_err=err).groupby("station_key")["_err"].transform("mean").to_numpy(np.float64)
    within = float(np.std(err - st_mean_err, ddof=0))
    between = float(np.sqrt(max(0.0, ub ** 2 - within ** 2)))
    r2_list = []
    for _, g in sub.groupby("station_key"):
        if len(g) < 30:
            continue
        yy = g[obs_col].to_numpy(np.float64)
        pp = g[pred_col].to_numpy(np.float64)
        ss_tot = float(np.sum((yy - yy.mean()) ** 2))
        if ss_tot > 1e-12:
            r2_list.append(1.0 - float(np.sum((pp - yy) ** 2)) / ss_tot)
    st_med_r2 = float(np.median(r2_list)) if r2_list else np.nan
    return {"ubrmse": ub, "within_ubrmse": within, "between_std": between, "st_med_r2": st_med_r2}


def _parse_lgbm_gain(model_path: Path) -> pd.Series:
    """Parse split/gain feature importance from LightGBM text model without needing train data."""
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(model_path))
    names = booster.feature_name()
    gains = booster.feature_importance(importance_type="gain")
    return pd.Series(gains, index=names, dtype=np.float64)


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------
def load_region_bundle(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load all artifacts for a completed region into a clean dictionary."""
    root = Path(cfg.get("repo_root", ".")).resolve()
    compiled_dir = root / cfg["compiled_dir"]
    exp05a_dir = root / cfg["exp05a_dir"]
    cv5_dir = root / cfg["cv5_dir"]

    meta = json.loads((compiled_dir / "metadata.json").read_text(encoding="utf-8"))
    static_1km = np.load(compiled_dir / "static_1km.npy")
    spatial_folds = np.load(compiled_dir / "spatial_folds.npy")
    ds_dir = compiled_dir / "downscale"
    valid_land_mask = np.load(ds_dir / "valid_land_mask.npy") if (ds_dir / "valid_land_mask.npy").exists() else np.isfinite(static_1km[0])
    pixel_clim = dict(np.load(ds_dir / "pixel_clim_stats.npz")) if (ds_dir / "pixel_clim_stats.npz").exists() else None

    # Load EXP-05A fold parquets (contain obs, smap, pred_phys, pred_cal, mu_unet_pixel, a_unet, a_lgbm, features)
    frames = []
    for k in range(5):
        p = exp05a_dir / f"preds_fold_{k}.parquet"
        if p.exists():
            frames.append(pq.read_table(p).to_pandas())
    if not frames:
        raise FileNotFoundError(f"No preds_fold_*.parquet found in {exp05a_dir}")
    df = pd.concat(frames, ignore_index=True)
    if cfg.get("region_config"):
        from thesis_sm.config import load_config
        from thesis_sm.modeling.exp05a_anomaly_lgbm import filter_dead_stations

        dead_map = load_config(root / cfg["region_config"]).ground.dead_stations
        df = filter_dead_stations(df, dead_map)

    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["season"] = df["month"].map(_season_from_month)
    df["station_key"] = df["network"].astype(str) + ":" + df["station_id"].astype(str)
    if "mu_unet_pixel" in df.columns and "a_unet" in df.columns:
        df["pred_p5_cal"] = df["mu_unet_pixel"].astype(np.float64) + df["a_unet"].astype(np.float64)
    else:
        df["pred_p5_cal"] = df["pred_phys"].astype(np.float64)
    df["lon"], df["lat"] = _pixel_to_lonlat(df["row"].to_numpy(), df["col"].to_numpy(), meta)

    exp05a_report = json.loads((exp05a_dir / "exp05a_report.json").read_text(encoding="utf-8")) if (exp05a_dir / "exp05a_report.json").exists() else {}
    gate_p = exp05a_dir / "full_promotion_gate_report.json"
    if not gate_p.exists() and cfg.get("gate_report_path"):
        gate_p = root / cfg["gate_report_path"]
    gate_report = json.loads(gate_p.read_text(encoding="utf-8")) if gate_p.exists() else {}

    cv5_summaries = {}
    sanity_pngs = {}
    for k in range(5):
        sp = cv5_dir / f"summary_cv5_fold_{k}.json"
        if sp.exists():
            cv5_summaries[k] = json.loads(sp.read_text(encoding="utf-8"))
        mp = cv5_dir / f"sanity_maps_cv5_fold_{k}.png"
        if mp.exists():
            sanity_pngs[k] = mp

    lgbm_imp = []
    for k in range(5):
        lp = exp05a_dir / f"lgbm_fold_{k}.txt"
        if lp.exists():
            lgbm_imp.append(_parse_lgbm_gain(lp).rename(f"fold_{k}"))
    lgbm_imp_df = pd.concat(lgbm_imp, axis=1).fillna(0.0) if lgbm_imp else None

    # Optional ensemble full-map cube
    ensemble = None
    if cfg.get("ensemble_dir"):
        ens_dir = root / cfg["ensemble_dir"]
        meta_p = ens_dir / "ensemble_pred_phys_meta.json"
        if meta_p.exists():
            ens_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            mm_path = ens_dir / "ensemble_pred_phys_fp16.dat"
            if not mm_path.exists() and Path(ens_meta.get("memmap_path", "")).exists():
                mm_path = Path(ens_meta["memmap_path"])
            stats_path = ens_dir / "ensemble_daily_stats.npz"
            mean_path = ens_dir / "ensemble_mean_map.npy"
            ensemble = {
                "dir": ens_dir,
                "meta": ens_meta,
                "memmap_path": mm_path if mm_path.exists() else None,
                "daily_stats": dict(np.load(stats_path, allow_pickle=False)) if stats_path.exists() else None,
                "mean_map": np.load(mean_path) if mean_path.exists() else None,
                "geotiffs": sorted((ens_dir / "geotiffs").glob("*.tif")) if (ens_dir / "geotiffs").exists() else [],
            }

    lon_grid, lat_grid = _build_lonlat_grids(meta)
    clean_extent = _clean_rectangular_extent(lon_grid, lat_grid, valid_land_mask.astype(bool), _grid_extent_lonlat(meta))
    return {
        "region_name": cfg.get("region_name", meta.get("region_name", "Region")),
        "preds_df": df,
        "exp05a_report": exp05a_report,
        "gate_report": gate_report,
        "cv5_summaries": cv5_summaries,
        "sanity_pngs": sanity_pngs,
        "lgbm_imp_df": lgbm_imp_df,
        "metadata": meta,
        "static_1km": static_1km,
        "spatial_folds": spatial_folds,
        "valid_land_mask": valid_land_mask.astype(bool),
        "pixel_clim": pixel_clim,
        "ensemble": ensemble,
        "extent": clean_extent,
        "lon_grid": lon_grid,
        "lat_grid": lat_grid,
    }


# ---------------------------------------------------------------------------
# 1. Scorecard table & Fig 1
# ---------------------------------------------------------------------------
def _per_station_metrics(df: pd.DataFrame, pred_col: str, obs_col: str = "obs", min_obs: int = 30) -> pd.DataFrame:
    """Compute per-station core metrics for stations with >= min_obs valid days."""
    rows = []
    sub = df[["station_key", obs_col, pred_col]].dropna()
    for key, g in sub.groupby("station_key"):
        if len(g) < min_obs:
            continue
        c = _core_metrics(g[obs_col].to_numpy(np.float64), g[pred_col].to_numpy(np.float64))
        rows.append(
            {
                "station_key": key,
                "n_obs": len(g),
                "ubRMSE": c["ubrmse"],
                "RMSE": c["rmse"],
                "Bias": c["bias"],
                "abs_Bias": abs(c["bias"]) if np.isfinite(c["bias"]) else np.nan,
                "Pearson_r": c["r"],
                "R2": c["r2"],
                "KGE": c["kge"],
            }
        )
    return pd.DataFrame(rows)


def compute_station_median_iqr_table(df: pd.DataFrame, min_obs: int = 30) -> pd.DataFrame:
    """Return Median [P25-P75] across stations for each model."""
    models = [
        ("SMAP L4 (9 km)", "smap"),
        ("P5 Neural (phys)", "pred_phys"),
        ("P5 Neural (cal)", "pred_p5_cal"),
        ("EXP-05A Hybrid", "pred_cal"),
    ]
    metric_specs = [
        ("ubRMSE", "{:.4f}"),
        ("RMSE", "{:.4f}"),
        ("abs_Bias", "{:.4f}"),
        ("Pearson_r", "{:.3f}"),
        ("R2", "{:.3f}"),
        ("KGE", "{:.3f}"),
    ]
    rows = []
    for label, col in models:
        sm = _per_station_metrics(df, col, min_obs=min_obs)
        rec: dict[str, Any] = {"Model": label, "Stations": len(sm)}
        for m, fmt in metric_specs:
            vals = sm[m].dropna().to_numpy(np.float64)
            if vals.size == 0:
                rec[m] = "—"
            else:
                q25, q50, q75 = np.percentile(vals, [25, 50, 75])
                rec[m] = f"{fmt.format(q50)} [{fmt.format(q25)}–{fmt.format(q75)}]"
        rows.append(rec)
    return pd.DataFrame(rows)


def compute_scorecard(df: pd.DataFrame, gate_report: dict[str, Any] | None = None, exp05a_report: dict[str, Any] | None = None) -> pd.DataFrame:
    gate_report = gate_report or {}
    models = [
        ("SMAP L4 (9 km)", "smap"),
        ("P5 Neural (phys)", "pred_phys"),
        ("P5 Neural (cal)", "pred_p5_cal"),
        ("EXP-05A Hybrid", "pred_cal"),
    ]
    rows = []
    for label, col in models:
        c = _core_metrics(df["obs"].to_numpy(np.float64), df[col].to_numpy(np.float64))
        d = _decomp_metrics(df, col)
        sm = _per_station_metrics(df, col, min_obs=30)
        r2_9km = np.nan
        if label == "P5 Neural (cal)":
            r2_9km = gate_report.get("r2_9km_unet_only", gate_report.get("summary", {}).get("champ_r2_9km", np.nan))
        elif label == "EXP-05A Hybrid":
            r2_9km = gate_report.get("summary", {}).get("r2_9km", np.nan)
        rows.append(
            {
                "Model": label,
                "N_obs": int(c["n"]),
                "st_med_ubRMSE": float(sm["ubRMSE"].median()) if len(sm) else np.nan,
                "st_med_RMSE": float(sm["RMSE"].median()) if len(sm) else np.nan,
                "st_med_abs_Bias": float(sm["abs_Bias"].median()) if len(sm) else np.nan,
                "st_med_r": float(sm["Pearson_r"].median()) if len(sm) else np.nan,
                "st_med_R2": float(sm["R2"].median()) if len(sm) else np.nan,
                "st_med_KGE": float(sm["KGE"].median()) if len(sm) else np.nan,
                "ubRMSE": c["ubrmse"],
                "within_ubRMSE": d["within_ubrmse"],
                "between_std": d["between_std"],
                "Bias": c["bias"],
                "Pearson_r": c["r"],
                "R2": c["r2"],
                "KGE": c["kge"],
                "R2_9km": r2_9km,
            }
        )
    return pd.DataFrame(rows)


def plot_executive_scorecard(scorecard_df: pd.DataFrame, gate_report: dict[str, Any], exp05a_report: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    fig = plt.figure(figsize=(16.0, 4.8), constrained_layout=True)
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1.28, 1.1, 1.18, 1.25])

    short = ["SMAP L4", "P5 Phys", "P5 Cal", "EXP-05A"]
    x = np.arange(len(short))

    # (a) st_med_ubRMSE vs pooled ubRMSE
    ax = fig.add_subplot(gs[0])
    w = 0.36
    v_med = scorecard_df["st_med_ubRMSE"].to_numpy()
    v_pool = scorecard_df["ubRMSE"].to_numpy()
    b1 = ax.bar(x - w / 2, v_med, width=w, color=PALETTE["hybrid"], label="st_med ubRMSE", edgecolor="white")
    b2 = ax.bar(x + w / 2, v_pool, width=w, color=PALETTE["p5_cal"], alpha=0.82, label="Pooled ubRMSE", edgecolor="white")
    for b, v in zip(b1, v_med):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=15)
    ax.set_ylabel("ubRMSE (m³/m³)")
    ax.set_title("(a) Station-Median & Pooled ubRMSE ↓")
    ax.set_ylim(0, max(np.nanmax(v_med), np.nanmax(v_pool)) * 1.24)
    ax.legend(loc="upper right", fontsize=7.5)

    # (b) Within vs Between stacked MSE share
    ax = fig.add_subplot(gs[1])
    w2 = scorecard_df["within_ubRMSE"].to_numpy() ** 2
    b2_arr = scorecard_df["between_std"].to_numpy() ** 2
    ax.bar(x, w2 * 1e4, color=PALETTE["p5_cal"], width=0.62, label="Within (temporal)")
    ax.bar(x, b2_arr * 1e4, bottom=w2 * 1e4, color=PALETTE["warn"], width=0.62, label="Between (spatial)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=15)
    ax.set_ylabel("MSE (×10⁻⁴ m⁶/m⁶)")
    ax.set_title("(b) ubRMSE² Decomposition")
    ax.legend(loc="upper right", fontsize=7.6)

    # (c) Station-Median R² & KGE
    ax = fig.add_subplot(gs[2])
    r2m = scorecard_df["st_med_R2"].to_numpy()
    kgem = scorecard_df["st_med_KGE"].to_numpy()
    br = ax.bar(x - w / 2, r2m, width=w, color=PALETTE["good"], label="st_med R²")
    ax.bar(x + w / 2, kgem, width=w, color=PALETTE["p5_cal"], label="st_med KGE")
    for b, v in zip(br, r2m):
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.015 if v >= 0 else -0.025), f"{v:.3f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7.4, fontweight="bold")
    ax.axhline(0, color="#6B7280", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=15)
    ax.set_ylabel("Station-Median Score")
    ax.set_title("(c) st_med R² & KGE ↑")
    ax.legend(loc="lower right", fontsize=7.6)

    # (d) 5-Fold ΔubRMSE (Hybrid - P5)
    ax = fig.add_subplot(gs[3])
    fd = exp05a_report.get("fold_deltas", {})
    folds = sorted([int(k) for k in fd.keys()]) if fd else []
    deltas = [fd[str(k)].get("delta_ubrmse", np.nan) for k in folds]
    valid_x = [k for k, d in zip(folds, deltas) if np.isfinite(d)]
    valid_d = [d for d in deltas if np.isfinite(d)]
    bar_c = [PALETTE["good"] if d < 0 else PALETTE["bad"] for d in valid_d]
    if valid_x:
        ax.bar(valid_x, np.array(valid_d) * 1000, color=bar_c, width=0.62, edgecolor="white")
        for k, d in zip(valid_x, valid_d):
            va = "top" if d < 0 else "bottom"
            off = -0.3 if d < 0 else 0.3
            ax.text(k, d * 1000 + off, f"{d*1000:+.2f}", ha="center", va=va, fontsize=8)
    ci = exp05a_report.get("delta_ubrmse_ci95", gate_report.get("summary", {}).get("delta_ubrmse_ci95"))
    if ci and len(ci) == 2 and all(np.isfinite(ci)):
        ax.axhspan(ci[0] * 1000, ci[1] * 1000, color=PALETTE["hybrid"], alpha=0.14, label=f"95% CI [{ci[0]*1000:.2f}, {ci[1]*1000:.2f}]")
        ax.legend(loc="lower right", fontsize=7.5)
    ax.axhline(0, color="#374151", lw=0.9)
    ax.set_xticks(folds if folds else [0, 1, 2, 3, 4])
    ax.set_xticklabels([f"F{k}" for k in (folds if folds else [0, 1, 2, 3, 4])])
    ax.set_ylabel("ΔubRMSE (×10⁻³ m³/m³)")
    ax.set_title("(d) EXP-05A − P5 by Fold ↓")

    fig.suptitle(f"{region_title} — Executive Final Results Scorecard (Station-Median Focus)", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "01_executive_scorecard.png")
    return fig


def plot_st_med_distributions(df: pd.DataFrame, region_title: str, out_dir: Path | str | None = None, min_obs: int = 30) -> plt.Figure:
    """Violin + boxplot distributions across stations for ubRMSE, Pearson r, R², and KGE."""
    models = [
        ("SMAP L4", "smap", PALETTE["smap"]),
        ("P5 Neural", "pred_p5_cal", PALETTE["p5_cal"]),
        ("EXP-05A", "pred_cal", PALETTE["hybrid"]),
    ]
    tables = {lbl: _per_station_metrics(df, col, min_obs=min_obs) for lbl, col, _ in models}
    specs = [
        ("ubRMSE", "(a) Station ubRMSE ↓", None),
        ("Pearson_r", "(b) Station Pearson r ↑", (0.0, 1.02)),
        ("R2", "(c) Station R² ↑", (-0.5, 1.02)),
        ("KGE", "(d) Station KGE ↑", (-0.5, 1.02)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.7), constrained_layout=True)
    for ax, (metric, title, ylim) in zip(axes, specs):
        data = [tables[lbl][metric].dropna().to_numpy(np.float64) for lbl, _, _ in models]
        pos = np.arange(len(models))
        parts = ax.violinplot(data, positions=pos, showmeans=False, showmedians=False, showextrema=False, widths=0.68)
        for body, (_, _, c) in zip(parts["bodies"], models):
            body.set_facecolor(c)
            body.set_alpha(0.32)
            body.set_edgecolor(c)
        bp = ax.boxplot(data, positions=pos, widths=0.22, patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=1.8))
        for patch, (_, _, c) in zip(bp["boxes"], models):
            patch.set_facecolor(c)
            patch.set_alpha(0.9)
        for i, d in enumerate(data):
            if d.size:
                med = float(np.median(d))
                ax.text(i, med, f"  {med:.3f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#111827")
        ax.set_xticks(pos)
        ax.set_xticklabels([lbl for lbl, _, _ in models])
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(*ylim)
            ax.axhline(0, color="#9CA3AF", ls=":", lw=0.8)
    n_st = len(tables["EXP-05A"])
    fig.suptitle(f"{region_title} — Cross-Station Metric Distributions (n={n_st} stations, ≥{min_obs} days)", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "01b_st_med_distributions.png")
    return fig


# ---------------------------------------------------------------------------
# 2. Domain & Folds Map (Fig 2) and Static Covariates (Fig 3)
# ---------------------------------------------------------------------------
def plot_domain_and_folds_map(bundle: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    meta = bundle["metadata"]
    folds = bundle["spatial_folds"].astype(np.float32).copy()
    mask = bundle["valid_land_mask"]
    folds[~mask] = np.nan
    extent = bundle["extent"]
    df = bundle["preds_df"]
    stations = df.groupby(["station_key", "network", "fold"], as_index=False)[["lon", "lat"]].first()

    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    fig.subplots_adjust(right=0.77)
    cmap = mpl.colors.ListedColormap(["#BFDBFE", "#FDE68A", "#BBF7D0", "#FECACA", "#DDD6FE"])
    _plot_geo_raster(ax, folds, bundle, cmap=cmap, vmin=-0.5, vmax=4.5, alpha=0.85)
    _add_state_borders(ax, extent)

    for net, g in stations.groupby("network"):
        ax.scatter(
            g["lon"], g["lat"],
            s=42, c=NETWORK_COLORS.get(net, "#111827"),
            marker=NETWORK_MARKERS.get(net, "o"),
            edgecolors="white", linewidths=0.7,
            label=f"{net} (n={len(g)})", zorder=6,
        )

    fold_patches = [Patch(facecolor=cmap(k), edgecolor="#6B7280", label=f"Fold {k}") for k in range(5)]
    leg1 = ax.legend(
        handles=fold_patches,
        loc="upper left",
        bbox_to_anchor=(1.02, 0.48),
        title="Spatial CV Blocks",
        fontsize=8,
        framealpha=0.92,
    )
    ax.add_artist(leg1)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        title="Ground Networks",
        fontsize=8,
        framealpha=0.92,
    )
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title(f"{region_title} — Domain, 5-Fold Spatial Blocks & {len(stations)} Ground Stations")
    _save(fig, out_dir, "02_domain_and_folds_map.png")
    return fig


def plot_static_covariates_map(bundle: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    meta = bundle["metadata"]
    names = meta.get("static_names", [])
    arr = bundle["static_1km"]
    mask = bundle["valid_land_mask"]
    extent = bundle["extent"]

    wanted = [
        ("sand_0_5", "Sand 0–5 cm (%)", "YlOrBr"),
        ("clay_0_5", "Clay 0–5 cm (%)", "Oranges"),
        ("ksat_0_5", "Ksat log10(cm/hr)", "viridis"),
        ("dem_1km", "Elevation (m)", "terrain"),
        ("slope_1km", "Slope (°)", "magma_r"),
        ("twi_1km", "Topographic Wetness Index", "Blues"),
    ]
    panels = [(n, t, c) for n, t, c in wanted if n in names]
    if not panels:
        panels = [(names[i], names[i], "viridis") for i in range(min(6, len(names)))]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), constrained_layout=True)
    for ax, (name, title, cmap) in zip(axes.ravel(), panels):
        idx = names.index(name)
        layer = np.asarray(arr[idx], dtype=np.float32).copy()
        layer[~mask] = np.nan
        vmin, vmax = np.nanpercentile(layer, [2, 98])
        im = _plot_geo_raster(ax, layer, bundle, cmap=cmap, vmin=vmin, vmax=vmax)
        _add_state_borders(ax, extent, lw=0.7)
        ax.set_title(title)
        ax.set_xlabel("Lon (°)", fontsize=8)
        ax.set_ylabel("Lat (°)", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")

    fig.suptitle(f"{region_title} — 1 km Static Soil & Terrain Covariates", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "03_static_covariates_map.png")
    return fig


# ---------------------------------------------------------------------------
# 3. Density Scatter (Fig 4) & Distributions/Tails (Fig 5)
# ---------------------------------------------------------------------------
def plot_density_scatter_3models(df: pd.DataFrame, region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    models = [
        ("SMAP L4 (9 km)", "smap"),
        ("P5 Neural (cal)", "pred_p5_cal"),
        ("EXP-05A Hybrid", "pred_cal"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), constrained_layout=True, sharex=True, sharey=True)
    lo, hi = 0.0, float(min(0.65, np.nanpercentile(df["obs"], 99.8) * 1.12))
    obs_all = df["obs"].to_numpy(np.float64)

    for ax, (label, col) in zip(axes, models):
        pred = df[col].to_numpy(np.float64)
        m = np.isfinite(obs_all) & np.isfinite(pred)
        hb = ax.hexbin(obs_all[m], pred[m], gridsize=55, cmap="viridis", norm=LogNorm(), extent=(lo, hi, lo, hi), mincnt=1)
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, label="1:1")
        slope, intercept = np.polyfit(obs_all[m], pred[m], 1)
        xs = np.linspace(lo, hi, 100)
        ax.plot(xs, slope * xs + intercept, color=PALETTE["hybrid"], lw=1.4, label=f"Fit: {slope:.2f}x{intercept:+.2f}")
        cm = _core_metrics(obs_all[m], pred[m])
        txt = (
            f"ubRMSE = {cm['ubrmse']:.4f}\n"
            f"Bias   = {cm['bias']:+.4f}\n"
            f"r      = {cm['r']:.3f}\n"
            f"R²     = {cm['r2']:.3f}\n"
            f"n      = {int(cm['n']):,}"
        )
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                family="monospace", bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88, edgecolor="#D1D5DB"))
        ax.set_title(label)
        ax.set_xlabel("Observed 5 cm SM (m³/m³)")
        if ax is axes[0]:
            ax.set_ylabel("Predicted SM (m³/m³)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.legend(loc="lower right", fontsize=8)
        fig.colorbar(hb, ax=ax, shrink=0.78, pad=0.02, label="Count (log)")

    fig.suptitle(f"{region_title} — Observed vs Predicted Density Scatter", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "04_density_scatter_3models.png")
    return fig


def plot_distribution_and_tails(df: pd.DataFrame, region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    obs = df["obs"].dropna().to_numpy(np.float64)
    series = [
        ("Ground Obs", obs, PALETTE["obs"], "-"),
        ("SMAP L4", df["smap"].dropna().to_numpy(np.float64), PALETTE["smap"], "--"),
        ("P5 Neural (cal)", df["pred_p5_cal"].dropna().to_numpy(np.float64), PALETTE["p5_cal"], "-"),
        ("EXP-05A Hybrid", df["pred_cal"].dropna().to_numpy(np.float64), PALETTE["hybrid"], "-"),
    ]

    # (a) KDE
    ax = axes[0]
    xg = np.linspace(0.0, float(np.percentile(obs, 99.7) * 1.1), 250)
    for label, arr, color, ls in series:
        sample = arr if len(arr) <= 50000 else np.random.default_rng(42).choice(arr, 50000, replace=False)
        kde = stats.gaussian_kde(sample)
        ax.plot(xg, kde(xg), color=color, ls=ls, lw=1.8, label=label)
    ax.set_xlabel("Soil Moisture (m³/m³)")
    ax.set_ylabel("Density")
    ax.set_title("(a) Distribution / PDF Overlay")
    ax.legend()

    # (b) Q-Q plot
    ax = axes[1]
    qs = np.linspace(1, 99, 99)
    qo = np.percentile(obs, qs)
    for label, arr, color, ls in series[1:]:
        ax.plot(qo, np.percentile(arr, qs), color=color, ls=ls, lw=1.8, label=label)
    ax.plot([qo.min(), qo.max()], [qo.min(), qo.max()], "k:", lw=1.1)
    ax.set_xlabel("Observed Quantiles (m³/m³)")
    ax.set_ylabel("Predicted Quantiles (m³/m³)")
    ax.set_title("(b) Q-Q Tail Compression Check")
    ax.legend()

    # (c) Conditional bias by obs decile
    ax = axes[2]
    sub = df[["obs", "smap", "pred_p5_cal", "pred_cal"]].dropna().copy()
    sub["decile"] = pd.qcut(sub["obs"], 10, labels=False, duplicates="drop")
    for label, col, color, mk in [
        ("SMAP L4", "smap", PALETTE["smap"], "s"),
        ("P5 Neural (cal)", "pred_p5_cal", PALETTE["p5_cal"], "^"),
        ("EXP-05A Hybrid", "pred_cal", PALETTE["hybrid"], "o"),
    ]:
        grp = sub.groupby("decile", observed=False).apply(
            lambda g: pd.Series({"x": g["obs"].mean(), "bias": (g[col] - g["obs"]).mean()}),
            include_groups=False,
        )
        ax.plot(grp["x"], grp["bias"], color=color, marker=mk, lw=1.7, ms=5, label=label)
    ax.axhline(0, color="#374151", lw=0.9, ls="--")
    ax.set_xlabel("Observed SM Decile Mean (m³/m³)")
    ax.set_ylabel("Conditional Bias (Pred − Obs)")
    ax.set_title("(c) Dry / Wet Conditional Bias")
    ax.legend()

    fig.suptitle(f"{region_title} — Distributions, Tails & Conditional Bias", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "05_distribution_and_tails.png")
    return fig


# ---------------------------------------------------------------------------
# 4. Fold Comparison & Variance Decomposition (Fig 6)
# ---------------------------------------------------------------------------
def plot_error_decomposition_and_folds(df: pd.DataFrame, exp05a_report: dict[str, Any], gate_report: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)

    # (a) Per-fold ubRMSE comparison
    ax = axes[0]
    folds = sorted(df["fold"].dropna().astype(int).unique())
    x = np.arange(len(folds))
    w = 0.26
    for i, (label, col, color) in enumerate([
        ("SMAP L4", "smap", PALETTE["smap"]),
        ("P5 Neural (cal)", "pred_p5_cal", PALETTE["p5_cal"]),
        ("EXP-05A Hybrid", "pred_cal", PALETTE["hybrid"]),
    ]):
        vals = [_core_metrics(df.loc[df["fold"] == k, "obs"].to_numpy(), df.loc[df["fold"] == k, col].to_numpy())["ubrmse"] for k in folds]
        ax.bar(x + (i - 1) * w, vals, width=w, color=color, label=label, edgecolor="white")
    cw = exp05a_report.get("chosen_weights", {})
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {k}\n(w={cw.get(str(k), np.nan):.2f})" if str(k) in cw else f"Fold {k}" for k in folds])
    ax.set_ylabel("ubRMSE (m³/m³)")
    ax.set_title("(a) Per-Fold ubRMSE & Nested-CV Weight w")
    ax.legend()

    # (b) Within vs Between share (%)
    ax = axes[1]
    labels = ["SMAP L4", "P5 Phys", "P5 Cal", "EXP-05A"]
    cols = ["smap", "pred_phys", "pred_p5_cal", "pred_cal"]
    w_pct, b_pct = [], []
    for col in cols:
        d = _decomp_metrics(df, col)
        tot = d["within_ubrmse"] ** 2 + d["between_std"] ** 2
        w_pct.append(100.0 * d["within_ubrmse"] ** 2 / tot if tot > 0 else 0.0)
        b_pct.append(100.0 * d["between_std"] ** 2 / tot if tot > 0 else 0.0)
    xx = np.arange(len(labels))
    ax.bar(xx, w_pct, color=PALETTE["p5_cal"], width=0.58, label="Within-station (temporal)")
    ax.bar(xx, b_pct, bottom=w_pct, color=PALETTE["warn"], width=0.58, label="Between-station (static bias)")
    for i, (wp, bp) in enumerate(zip(w_pct, b_pct)):
        ax.text(i, wp / 2, f"{wp:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax.text(i, wp + bp / 2, f"{bp:.1f}%", ha="center", va="center", color="#111827", fontweight="bold", fontsize=9)
    ax.set_xticks(xx)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Share of ubRMSE² (%)")
    ax.set_ylim(0, 105)
    ax.set_title("(b) Temporal vs Spatial Error Share")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=8.3)

    fig.suptitle(f"{region_title} — Fold Robustness & Error Variance Decomposition", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "06_error_decomposition_and_folds.png")
    return fig


# ---------------------------------------------------------------------------
# 5. Station Improvement Audit (Fig 7) & Spatial Error Maps (Fig 8)
# ---------------------------------------------------------------------------
def _station_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby("station_key"):
        if len(g) < 30:
            continue
        obs = g["obs"].to_numpy(np.float64)
        p5 = _core_metrics(obs, g["pred_p5_cal"].to_numpy(np.float64))
        hyb = _core_metrics(obs, g["pred_cal"].to_numpy(np.float64))
        smap = _core_metrics(obs, g["smap"].to_numpy(np.float64))
        rows.append(
            {
                "station_key": key,
                "network": g["network"].iloc[0],
                "station_id": g["station_id"].iloc[0],
                "fold": int(g["fold"].iloc[0]),
                "lon": float(g["lon"].iloc[0]),
                "lat": float(g["lat"].iloc[0]),
                "clay": float(g["clay_0_5"].mean()) if "clay_0_5" in g.columns else np.nan,
                "n_obs": len(g),
                "ubrmse_smap": smap["ubrmse"],
                "ubrmse_p5": p5["ubrmse"],
                "ubrmse_hybrid": hyb["ubrmse"],
                "delta_ubrmse": hyb["ubrmse"] - p5["ubrmse"],
                "bias_hybrid": hyb["bias"],
                "r_hybrid": hyb["r"],
                "r2_hybrid": hyb["r2"],
            }
        )
    return pd.DataFrame(rows)


def plot_station_improvement_audit(df: pd.DataFrame, region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    st = _station_stats(df)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    # (a) P5 vs Hybrid scatter
    ax = axes[0]
    for net, g in st.groupby("network"):
        ax.scatter(
            g["ubrmse_p5"], g["ubrmse_hybrid"],
            s=45, c=NETWORK_COLORS.get(net, "#0072B2"),
            marker=NETWORK_MARKERS.get(net, "o"),
            edgecolors="white", linewidths=0.6, label=f"{net} ({len(g)})", alpha=0.9,
        )
    lim = [min(st["ubrmse_p5"].min(), st["ubrmse_hybrid"].min()) * 0.9,
           max(st["ubrmse_p5"].max(), st["ubrmse_hybrid"].max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1.0, label="No change")
    n_imp = int((st["delta_ubrmse"] < 0).sum())
    ax.text(0.05, 0.94, f"Improved: {n_imp}/{len(st)} stations\n({100*n_imp/max(1,len(st)):.1f}%)",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=PALETTE["good"]))
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("P5 Neural Station ubRMSE (m³/m³)")
    ax.set_ylabel("EXP-05A Hybrid Station ubRMSE (m³/m³)")
    ax.set_title("(a) Station-by-Station Win Rate")
    ax.legend(loc="lower right", fontsize=8)

    # (b) Sorted ΔubRMSE waterfall
    ax = axes[1]
    st_s = st.sort_values("delta_ubrmse").reset_index(drop=True)
    bar_c = [PALETTE["good"] if d < 0 else PALETTE["bad"] for d in st_s["delta_ubrmse"]]
    ax.bar(np.arange(len(st_s)), st_s["delta_ubrmse"] * 1000, color=bar_c, width=0.82)
    ax.axhline(0, color="#374151", lw=0.9)
    ax.set_xlabel("Stations (sorted best → worst Δ)")
    ax.set_ylabel("ΔubRMSE (Hybrid − P5, ×10⁻³ m³/m³)")
    ax.set_title("(b) Do-No-Harm Station Waterfall")

    fig.suptitle(f"{region_title} — Station-Level Improvement Audit ({len(st)} stations)", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "07_station_improvement_audit.png")
    return fig


def plot_spatial_error_maps(bundle: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    st = _station_stats(bundle["preds_df"])
    extent = bundle["extent"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

    specs = [
        ("ubrmse_hybrid", "(a) Station ubRMSE (m³/m³)", "magma_r", None),
        ("bias_hybrid", "(b) Station Bias (Pred − Obs)", "coolwarm", "div"),
        ("r_hybrid", "(c) Temporal Pearson r", "YlGnBu", None),
    ]
    for ax, (col, title, cmap, mode) in zip(axes, specs):
        _add_state_borders(ax, extent, lw=0.9)
        vals = st[col].to_numpy(np.float64)
        if mode == "div":
            vmax = float(np.nanpercentile(np.abs(vals), 95)) or 0.05
            norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
            sc = ax.scatter(st["lon"], st["lat"], c=vals, cmap=cmap, norm=norm, s=55, edgecolors="#1F2937", linewidths=0.5, zorder=6)
        else:
            vmin, vmax = np.nanpercentile(vals, [5, 95])
            sc = ax.scatter(st["lon"], st["lat"], c=vals, cmap=cmap, vmin=vmin, vmax=vmax, s=55, edgecolors="#1F2937", linewidths=0.5, zorder=6)
        ax.set_title(title)
        ax.set_xlabel("Lon (°)")
        if ax is axes[0]:
            ax.set_ylabel("Lat (°)")
        fig.colorbar(sc, ax=ax, shrink=0.78, pad=0.02)

    fig.suptitle(f"{region_title} — Spatial Error Anatomy (EXP-05A Hybrid)", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "08_spatial_error_maps.png")
    return fig


# ---------------------------------------------------------------------------
# 6. Network & Station Leaderboard (Fig 9)
# ---------------------------------------------------------------------------
def plot_network_and_station_leaderboard(df: pd.DataFrame, region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    st = _station_stats(df)
    n_nets = st["network"].nunique()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True, width_ratios=[1.0, 1.15, 1.15])

    # (a) By network (or by fold if single network)
    ax = axes[0]
    group_col = "network" if n_nets > 1 else "fold"
    groups = sorted(st[group_col].unique())
    data = [st.loc[st[group_col] == g, "ubrmse_hybrid"].dropna().to_numpy() for g in groups]
    bp = ax.boxplot(data, patch_artist=True, widths=0.58)
    for patch, g in zip(bp["boxes"], groups):
        c = NETWORK_COLORS.get(str(g), PALETTE["p5_cal"]) if n_nets > 1 else PALETTE["p5_cal"]
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax.set_xticks(np.arange(1, len(groups) + 1))
    ax.set_xticklabels([f"{g}\n(n={len(d)})" for g, d in zip(groups, data)], rotation=12)
    ax.set_ylabel("Station ubRMSE (m³/m³)")
    ax.set_title("(a) Distribution by Network" if n_nets > 1 else "(a) Distribution by Fold")

    # (b) Worst 10 stations
    ax = axes[1]
    worst = st.nlargest(10, "ubrmse_hybrid").sort_values("ubrmse_hybrid")
    ax.barh(worst["station_key"], worst["ubrmse_hybrid"], color=PALETTE["bad"], alpha=0.88)
    for y, (_, r) in enumerate(worst.iterrows()):
        ax.text(r["ubrmse_hybrid"] + 0.001, y, f"{r['ubrmse_hybrid']:.3f} (n={int(r['n_obs'])})", va="center", fontsize=8)
    ax.set_xlabel("ubRMSE (m³/m³)")
    ax.set_title("(b) Top-10 Worst Stations")

    # (c) Best 10 stations
    ax = axes[2]
    best = st.nsmallest(10, "ubrmse_hybrid").sort_values("ubrmse_hybrid", ascending=False)
    ax.barh(best["station_key"], best["ubrmse_hybrid"], color=PALETTE["good"], alpha=0.88)
    for y, (_, r) in enumerate(best.iterrows()):
        ax.text(r["ubrmse_hybrid"] + 0.0005, y, f"{r['ubrmse_hybrid']:.3f} (n={int(r['n_obs'])})", va="center", fontsize=8)
    ax.set_xlabel("ubRMSE (m³/m³)")
    ax.set_title("(c) Top-10 Best Stations")

    fig.suptitle(f"{region_title} — Network Breakdown & Station Leaderboard (EXP-05A)", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "09_network_and_station_leaderboard.png")
    return fig


# ---------------------------------------------------------------------------
# 7. Temporal: Seasonal & Interannual (Fig 10)
# ---------------------------------------------------------------------------
def plot_temporal_seasonal_interannual(df: pd.DataFrame, region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), constrained_layout=True)
    months = np.arange(1, 13)
    mnames = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]

    # (a) Monthly mean climatology
    ax = axes[0]
    for label, col, color, ls in [
        ("Ground Obs", "obs", PALETTE["obs"], "-"),
        ("SMAP L4", "smap", PALETTE["smap"], "--"),
        ("P5 Neural (cal)", "pred_p5_cal", PALETTE["p5_cal"], "-"),
        ("EXP-05A Hybrid", "pred_cal", PALETTE["hybrid"], "-"),
    ]:
        m = df.groupby("month")[col].mean().reindex(months)
        ax.plot(months, m, color=color, ls=ls, marker="o", ms=3.5, lw=1.8, label=label)
    ax.set_xticks(months)
    ax.set_xticklabels(mnames)
    ax.set_ylabel("Mean SM (m³/m³)")
    ax.set_title("(a) Monthly Climatology")
    ax.legend(fontsize=8)

    # (b) Monthly ubRMSE
    ax = axes[1]
    for label, col, color, ls in [
        ("SMAP L4", "smap", PALETTE["smap"], "--"),
        ("P5 Neural (cal)", "pred_p5_cal", PALETTE["p5_cal"], "-"),
        ("EXP-05A Hybrid", "pred_cal", PALETTE["hybrid"], "-"),
    ]:
        vals = [_core_metrics(df.loc[df["month"] == m, "obs"].to_numpy(), df.loc[df["month"] == m, col].to_numpy())["ubrmse"] for m in months]
        ax.plot(months, vals, color=color, ls=ls, marker="o", ms=3.5, lw=1.8, label=label)
    ax.set_xticks(months)
    ax.set_xticklabels(mnames)
    ax.set_ylabel("ubRMSE (m³/m³)")
    ax.set_title("(b) Seasonal Error Cycle")
    ax.legend(fontsize=8)

    # (c) Interannual ubRMSE
    ax = axes[2]
    years = sorted(df["year"].dropna().astype(int).unique())
    for label, col, color, ls in [
        ("SMAP L4", "smap", PALETTE["smap"], "--"),
        ("P5 Neural (cal)", "pred_p5_cal", PALETTE["p5_cal"], "-"),
        ("EXP-05A Hybrid", "pred_cal", PALETTE["hybrid"], "-"),
    ]:
        vals = [_core_metrics(df.loc[df["year"] == y, "obs"].to_numpy(), df.loc[df["year"] == y, col].to_numpy())["ubrmse"] for y in years]
        ax.plot(years, vals, color=color, ls=ls, marker="o", ms=4, lw=1.8, label=label)
    ax.set_xticks(years)
    ax.set_xticklabels([str(y)[2:] for y in years])
    ax.set_xlabel("Year (20xx)")
    ax.set_ylabel("ubRMSE (m³/m³)")
    ax.set_title("(c) Interannual Error Stability")
    ax.legend(fontsize=8)

    fig.suptitle(f"{region_title} — Seasonal & Interannual Performance", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "10_temporal_seasonal_interannual.png")
    return fig


# ---------------------------------------------------------------------------
# 8. Hydrological Regimes (Fig 11)
# ---------------------------------------------------------------------------
def plot_hydrological_regimes(df: pd.DataFrame, region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), constrained_layout=True)

    def _bar_regime(ax: plt.Axes, sub: pd.DataFrame, grp_col: str, order: list[str], title: str) -> None:
        x = np.arange(len(order))
        w = 0.26
        for i, (label, col, color) in enumerate([
            ("SMAP L4", "smap", PALETTE["smap"]),
            ("P5 Neural", "pred_p5_cal", PALETTE["p5_cal"]),
            ("EXP-05A", "pred_cal", PALETTE["hybrid"]),
        ]):
            vals = []
            for k in order:
                g = sub.loc[sub[grp_col] == k]
                vals.append(_core_metrics(g["obs"].to_numpy(), g[col].to_numpy())["ubrmse"] if len(g) >= 20 else np.nan)
            ax.bar(x + (i - 1) * w, vals, width=w, color=color, label=label, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(order)
        ax.set_ylabel("ubRMSE (m³/m³)")
        ax.set_title(title)
        ax.legend(fontsize=8)

    # (a) Days since rain
    if "days_since_rain" in df.columns:
        bins = [-0.1, 0.5, 2.5, 7.5, 14.5, 1e6]
        labels = ["0d", "1–2d", "3–7d", "8–14d", ">14d"]
        s = df.assign(grp=pd.cut(df["days_since_rain"].clip(lower=0), bins=bins, labels=labels))
        _bar_regime(axes[0, 0], s, "grp", labels, "(a) Error by Drydown Age (days_since_rain)")
    else:
        axes[0, 0].axis("off")

    # (b) Clay quartiles
    if "clay_0_5" in df.columns and df["clay_0_5"].nunique() > 3:
        labels = ["Q1 Low", "Q2", "Q3", "Q4 High"]
        s = df.assign(grp=pd.qcut(df["clay_0_5"], 4, labels=labels, duplicates="drop"))
        _bar_regime(axes[0, 1], s, "grp", [l for l in labels if l in s["grp"].cat.categories], "(b) Error by Soil Clay Quartile")
    else:
        axes[0, 1].axis("off")

    # (c) NDVI quartiles
    if "NDVI_smooth" in df.columns and df["NDVI_smooth"].nunique() > 3:
        labels = ["Q1 Sparse", "Q2", "Q3", "Q4 Dense"]
        s = df.assign(grp=pd.qcut(df["NDVI_smooth"], 4, labels=labels, duplicates="drop"))
        _bar_regime(axes[1, 0], s, "grp", [l for l in labels if l in s["grp"].cat.categories], "(c) Error by Vegetation Density (NDVI)")
    else:
        axes[1, 0].axis("off")

    # (d) Clear vs Gap-filled LST
    if "lst_imputed_mask" in df.columns:
        s = df.assign(grp=np.where(df["lst_imputed_mask"] > 0.5, "Gap-filled LST", "Clear LST"))
        _bar_regime(axes[1, 1], s, "grp", ["Clear LST", "Gap-filled LST"], "(d) Error: Clear vs Imputed MODIS LST")
    else:
        axes[1, 1].axis("off")

    fig.suptitle(f"{region_title} — Stratified Hydrological & Observational Regimes", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "11_hydrological_regimes.png")
    return fig


# ---------------------------------------------------------------------------
# 9. Residual ACF (Fig 12) & Representative Hydrographs (Fig 13)
# ---------------------------------------------------------------------------
def plot_acf_and_hydrographs(df: pd.DataFrame, region_title: str, out_dir: Path | str | None = None) -> tuple[plt.Figure, plt.Figure]:
    # Fig 12: Residual ACF (lags 1..14 days on consecutive dates)
    max_lag = 14
    lags = np.arange(1, max_lag + 1)
    fig_acf, ax = plt.subplots(figsize=(8.5, 4.4))
    sub = df[["station_key", "date", "obs", "smap", "pred_p5_cal", "pred_cal"]].sort_values(["station_key", "date"]).copy()
    for label, col, color, ls in [
        ("SMAP L4", "smap", PALETTE["smap"], "--"),
        ("P5 Neural (cal)", "pred_p5_cal", PALETTE["p5_cal"], "-"),
        ("EXP-05A Hybrid", "pred_cal", PALETTE["hybrid"], "-"),
    ]:
        sub["_err"] = sub[col] - sub["obs"]
        acfs = []
        for lag in lags:
            shifted_err = sub.groupby("station_key")["_err"].shift(lag)
            shifted_dt = sub.groupby("station_key")["date"].shift(lag)
            consec = (sub["date"] - shifted_dt).dt.days == lag
            e1 = sub.loc[consec, "_err"].to_numpy(np.float64)
            e2 = shifted_err.loc[consec].to_numpy(np.float64)
            m = np.isfinite(e1) & np.isfinite(e2)
            acfs.append(float(np.corrcoef(e1[m], e2[m])[0, 1]) if m.sum() > 50 else np.nan)
        ax.plot(lags, acfs, color=color, ls=ls, marker="o", ms=4.5, lw=1.9, label=label)
    ax.axhline(0, color="#374151", lw=0.8)
    ax.set_xticks(lags)
    ax.set_xlabel("Lag (consecutive days)")
    ax.set_ylabel("Residual Autocorrelation (r)")
    ax.set_title(f"{region_title} — Residual Temporal Autocorrelation (ACF)")
    ax.legend()
    _save(fig_acf, out_dir, "12_residual_acf.png")

    # Fig 13: 4 representative station hydrographs (best, 33rd, 67th, worst ubRMSE)
    st = _station_stats(df).sort_values("ubrmse_hybrid").reset_index(drop=True)
    idxs = sorted(set([0, len(st) // 3, (2 * len(st)) // 3, len(st) - 1]))
    picks = st.iloc[idxs]
    prcp_col = "mrms_prcp_24h" if "mrms_prcp_24h" in df.columns else ("daymet_prcp" if "daymet_prcp" in df.columns else None)

    fig_h, axes = plt.subplots(len(picks), 1, figsize=(14.0, 2.9 * len(picks)), constrained_layout=True)
    if len(picks) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, picks.iterrows()):
        g = df.loc[df["station_key"] == row["station_key"]].sort_values("date")
        # Pick the densest 2-year window
        g_yr = g.groupby("year").size().sort_index()
        if len(g_yr) >= 2:
            y0 = int(g_yr.index[np.argmax(g_yr.rolling(2).sum().fillna(0).to_numpy()) - 1])
            g = g.loc[(g["year"] >= y0) & (g["year"] <= y0 + 1)]
        ax.plot(g["date"], g["obs"], color=PALETTE["obs"], lw=1.4, label="Ground Obs")
        ax.plot(g["date"], g["smap"], color=PALETTE["smap"], lw=1.0, ls="--", alpha=0.85, label="SMAP L4")
        ax.plot(g["date"], g["pred_p5_cal"], color=PALETTE["p5_cal"], lw=1.1, alpha=0.75, label="P5 Neural")
        ax.plot(g["date"], g["pred_cal"], color=PALETTE["hybrid"], lw=1.3, label="EXP-05A Hybrid")
        if prcp_col is not None:
            ax2 = ax.twinx()
            pvals = g[prcp_col].fillna(0).clip(lower=0)
            ax2.bar(g["date"], pvals, color="#60A5FA", alpha=0.35, width=1.2)
            ax2.invert_yaxis()
            ax2.set_ylim(max(10.0, float(pvals.max()) * 3.0), 0)
            ax2.set_ylabel("Precip (mm)", color="#2563EB", fontsize=8)
            ax2.tick_params(axis="y", colors="#2563EB", labelsize=8)
            ax2.spines["top"].set_visible(False)
        ax.set_ylabel("SM (m³/m³)")
        ax.set_title(f"{row['station_key']} (Fold {int(row['fold'])}) — ubRMSE={row['ubrmse_hybrid']:.4f}, r={row['r_hybrid']:.3f}, Bias={row['bias_hybrid']:+.4f}")
        ax.legend(loc="lower left", ncol=4, fontsize=7.8)

    fig_h.suptitle(f"{region_title} — Representative Station Hydrographs (Best → Worst)", fontsize=13.5, fontweight="bold")
    _save(fig_h, out_dir, "13_representative_hydrographs.png")
    return fig_acf, fig_h


# ---------------------------------------------------------------------------
# 10. Feature Importance & Anomaly Synergy (Fig 14)
# ---------------------------------------------------------------------------
def plot_feature_importance_and_synergy(bundle: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    imp_df = bundle.get("lgbm_imp_df")
    df = bundle["preds_df"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), constrained_layout=True, width_ratios=[1.35, 1.0])

    # (a) Top 20 LightGBM Gain Importance
    ax = axes[0]
    if imp_df is not None and len(imp_df) > 0:
        mean_imp = imp_df.mean(axis=1)
        std_imp = imp_df.std(axis=1)
        top = mean_imp.nlargest(20).sort_values()
        fams = [_classify_feature(f) for f in top.index]
        colors = [FAMILY_COLORS[fm] for fm in fams]
        ax.barh(top.index, top.values, xerr=std_imp.loc[top.index].values, color=colors, alpha=0.9, ecolor="#374151", capsize=2)
        used = sorted(set(fams))
        handles = [Patch(facecolor=FAMILY_COLORS[fm], label=fm) for fm in used]
        ax.legend(handles=handles, loc="lower right", title="Sensor Family", fontsize=8)
        ax.set_xlabel("Mean Gain Importance across 5 Folds")
        ax.set_title("(a) Top-20 EXP-05A LightGBM Features")
    else:
        ax.text(0.5, 0.5, "LightGBM models not found", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")

    # (b) a_unet vs a_lgbm anomaly complementarity
    ax = axes[1]
    if "a_unet" in df.columns and "a_lgbm" in df.columns:
        sub = df[["a_unet", "a_lgbm"]].dropna()
        hb = ax.hexbin(sub["a_unet"], sub["a_lgbm"], gridsize=50, cmap="magma_r", norm=LogNorm(), mincnt=1)
        r_val = float(np.corrcoef(sub["a_unet"], sub["a_lgbm"])[0, 1])
        ax.axhline(0, color="#6B7280", lw=0.7, ls="--")
        ax.axvline(0, color="#6B7280", lw=0.7, ls="--")
        ax.text(0.05, 0.94, f"r(a_UNet, a_LGBM) = {r_val:.3f}", transform=ax.transAxes, va="top", fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#D1D5DB"))
        ax.set_xlabel("P5 Neural Temporal Anomaly a_unet (m³/m³)")
        ax.set_ylabel("LightGBM Temporal Anomaly a_lgbm (m³/m³)")
        ax.set_title("(b) Neural vs GBDT Anomaly Synergy")
        fig.colorbar(hb, ax=ax, shrink=0.8, pad=0.02, label="Count (log)")
    else:
        ax.axis("off")

    fig.suptitle(f"{region_title} — Feature Attribution & Hybrid Synergy", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "14_feature_importance_and_synergy.png")
    return fig


# ---------------------------------------------------------------------------
# 11. 9 km Consistency & CV5 Sanity Audit (Fig 15)
# ---------------------------------------------------------------------------
def plot_cv5_sanity_and_9km_audit(bundle: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    gate = bundle.get("gate_report", {})
    pc = bundle.get("pixel_clim")
    extent = bundle["extent"]
    mask = bundle["valid_land_mask"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), constrained_layout=True)

    # (a) Fold-level 9 km R²
    ax = axes[0]
    fu = gate.get("fold_unet_r2_9km", {})
    fh = gate.get("fold_r2_9km", {})
    folds = sorted(set([int(k) for k in fu.keys()] + [int(k) for k in fh.keys()]))
    if folds:
        x = np.arange(len(folds))
        w = 0.34
        ax.bar(x - w / 2, [fu.get(str(k), np.nan) for k in folds], width=w, color=PALETTE["p5_cal"], label="P5 Neural (UNet)")
        ax.bar(x + w / 2, [fh.get(str(k), np.nan) for k in folds], width=w, color=PALETTE["hybrid"], label="EXP-05A Hybrid")
        ax.set_xticks(x)
        ax.set_xticklabels([f"F{k}" for k in folds])
        ax.set_ylabel("9 km Consistency R²")
        ax.set_title("(a) 9 km Mass-Balance Consistency")
        ax.set_ylim(0, 1.0)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No 9 km gate report", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")

    # (b) 11-year SMAP L4 Mean map from pixel_clim_stats
    if pc is not None and "channel_names" in pc:
        cnames = [str(c) for c in pc["channel_names"]]
        idx = cnames.index("sm_surface") if "sm_surface" in cnames else 0
        m_arr = np.asarray(pc["mean"][idx], dtype=np.float32).copy()
        s_arr = np.asarray(pc["std"][idx], dtype=np.float32).copy()
        m_arr[~mask] = np.nan
        s_arr[~mask] = np.nan
        im1 = _plot_geo_raster(axes[1], m_arr, bundle, cmap=SM_CMAP, vmin=0.05, vmax=0.42)
        _add_state_borders(axes[1], extent, lw=0.7)
        axes[1].set_title("(b) Input SMAP L4 11-yr Mean")
        axes[1].set_xlabel("Lon (°)")
        fig.colorbar(im1, ax=axes[1], shrink=0.78, pad=0.02, label="m³/m³")

        im2 = _plot_geo_raster(axes[2], s_arr, bundle, cmap="inferno", vmin=0.02, vmax=0.14)
        _add_state_borders(axes[2], extent, lw=0.7)
        axes[2].set_title("(c) Input SMAP L4 11-yr Std")
        axes[2].set_xlabel("Lon (°)")
        fig.colorbar(im2, ax=axes[2], shrink=0.78, pad=0.02, label="m³/m³")
    else:
        axes[1].axis("off")
        axes[2].axis("off")

    fig.suptitle(f"{region_title} — 9 km Consistency & Baseline Climatology", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "15_cv5_sanity_and_9km_audit.png")
    return fig


# ---------------------------------------------------------------------------
# 12. Full-Map 1 km Ensemble Suite (Full_Upper) — Streaming Chunked!
# ---------------------------------------------------------------------------
def _stream_ensemble_summaries(bundle: dict[str, Any]) -> dict[str, Any]:
    ens = bundle["ensemble"]
    meta = ens["meta"]
    shape = tuple(meta["shape"])
    T, H, W = shape
    mm = np.memmap(ens["memmap_path"], dtype=np.dtype(meta["dtype"]), mode="r", shape=shape)
    dates = pd.to_datetime(ens["daily_stats"]["dates"])
    months = dates.month.to_numpy()
    years = dates.year.to_numpy()
    unique_years = sorted([int(y) for y in np.unique(years)])

    sum_all = np.zeros((H, W), dtype=np.float64)
    sum_sq = np.zeros((H, W), dtype=np.float64)
    cnt_all = np.zeros((H, W), dtype=np.int32)

    season_names = ["DJF", "MAM", "JJA", "SON"]
    s_masks = {
        "DJF": np.isin(months, [12, 1, 2]),
        "MAM": np.isin(months, [3, 4, 5]),
        "JJA": np.isin(months, [6, 7, 8]),
        "SON": np.isin(months, [9, 10, 11]),
    }
    s_sum = {s: np.zeros((H, W), dtype=np.float64) for s in season_names}
    s_cnt = {s: np.zeros((H, W), dtype=np.int32) for s in season_names}
    m_sum = {m: np.zeros((H, W), dtype=np.float64) for m in range(1, 13)}
    m_cnt = {m: np.zeros((H, W), dtype=np.int32) for m in range(1, 13)}
    y_sum = {y: np.zeros((H, W), dtype=np.float64) for y in unique_years}
    y_cnt = {y: np.zeros((H, W), dtype=np.int32) for y in unique_years}

    chunk = 128
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        blk = np.asarray(mm[t0:t1], dtype=np.float32)
        fin = np.isfinite(blk)
        safe = np.where(fin, blk, 0.0)
        sum_all += safe.sum(axis=0)
        sum_sq += (safe ** 2).sum(axis=0)
        cnt_all += fin.sum(axis=0)
        for s in season_names:
            sm = s_masks[s][t0:t1]
            if np.any(sm):
                s_sum[s] += safe[sm].sum(axis=0)
                s_cnt[s] += fin[sm].sum(axis=0)
        cm = months[t0:t1]
        for m in np.unique(cm):
            mm_mask = cm == m
            m_sum[int(m)] += safe[mm_mask].sum(axis=0)
            m_cnt[int(m)] += fin[mm_mask].sum(axis=0)
        cy = years[t0:t1]
        for y in np.unique(cy):
            yy_mask = cy == y
            y_sum[int(y)] += safe[yy_mask].sum(axis=0)
            y_cnt[int(y)] += fin[yy_mask].sum(axis=0)

    mean_map = np.where(cnt_all > 0, sum_all / np.maximum(1, cnt_all), np.nan).astype(np.float32)
    var_map = np.where(cnt_all > 1, (sum_sq / np.maximum(1, cnt_all)) - mean_map ** 2, np.nan)
    std_map = np.sqrt(np.clip(var_map, 0.0, None)).astype(np.float32)
    seasons = {s: np.where(s_cnt[s] > 0, s_sum[s] / np.maximum(1, s_cnt[s]), np.nan).astype(np.float32) for s in season_names}
    monthly = {m: np.where(m_cnt[m] > 0, m_sum[m] / np.maximum(1, m_cnt[m]), np.nan).astype(np.float32) for m in range(1, 13)}
    annual = {y: np.where(y_cnt[y] > 0, y_sum[y] / np.maximum(1, y_cnt[y]), np.nan).astype(np.float32) for y in unique_years}

    # P10 / P90 on stride-10 subsample (memory-safe ~1.5 GB max)
    sub_idx = np.arange(0, T, 10)
    sub = np.asarray(mm[sub_idx], dtype=np.float32)
    p10 = np.nanpercentile(sub, 10, axis=0).astype(np.float32)
    p90 = np.nanpercentile(sub, 90, axis=0).astype(np.float32)

    return {"mean": mean_map, "std": std_map, "p10": p10, "p90": p90, "seasons": seasons, "monthly": monthly, "annual": annual, "dates": dates}


def plot_ensemble_climatology_maps(bundle: dict[str, Any], region_title: str, out_dir: Path | str | None = None, stats_cache: dict[str, Any] | None = None) -> tuple[plt.Figure, dict[str, Any]]:
    st = stats_cache if stats_cache is not None else _stream_ensemble_summaries(bundle)
    extent = bundle["extent"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), constrained_layout=True)
    panels = [
        (st["mean"], "(a) 2015–2025 Mean 1 km SM", SM_CMAP, 0.05, 0.42),
        (st["std"], "(b) Temporal Std / Dynamic Range", "inferno", 0.02, 0.13),
        (st["p10"], "(c) P10 Dry Climatology", SM_CMAP, 0.05, 0.42),
        (st["p90"], "(d) P90 Wet Climatology", SM_CMAP, 0.05, 0.42),
    ]
    for ax, (arr, title, cmap, vmin, vmax) in zip(axes.ravel(), panels):
        im = _plot_geo_raster(ax, arr, bundle, cmap=cmap, vmin=vmin, vmax=vmax)
        _add_state_borders(ax, extent, lw=0.9)
        ax.set_title(title)
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02, label="m³/m³")

    fig.suptitle(f"{region_title} — 11-Year 1 km 5-Fold Ensemble Climatology", fontsize=14, fontweight="bold")
    _save(fig, out_dir, "16_ensemble_climatology_maps.png")
    return fig, st


def plot_ensemble_seasonal_and_extremes(bundle: dict[str, Any], stats_cache: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> tuple[plt.Figure, plt.Figure]:
    extent = bundle["extent"]
    ens = bundle["ensemble"]
    dates = stats_cache["dates"]
    pred_m = ens["daily_stats"]["daily_pred_mean"]

    # Fig 17: Seasonal 1 km Mean Maps
    fig_s, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), constrained_layout=True)
    for ax, sname in zip(axes.ravel(), ["DJF", "MAM", "JJA", "SON"]):
        im = _plot_geo_raster(ax, stats_cache["seasons"][sname], bundle, cmap=SM_CMAP, vmin=0.05, vmax=0.42)
        _add_state_borders(ax, extent, lw=0.9)
        ax.set_title(f"{sname} Mean Soil Moisture")
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        fig_s.colorbar(im, ax=ax, shrink=0.82, pad=0.02, label="m³/m³")
    fig_s.suptitle(f"{region_title} — Seasonal 1 km Ensemble Mean Maps", fontsize=14, fontweight="bold")
    _save(fig_s, out_dir, "17_ensemble_seasonal_maps.png")

    # Fig 18: Extremes (Wettest vs Driest day) + Regional 11-yr Time Series
    mm = np.memmap(ens["memmap_path"], dtype=np.dtype(ens["meta"]["dtype"]), mode="r", shape=tuple(ens["meta"]["shape"]))
    t_wet = int(np.nanargmax(pred_m))
    t_dry = int(np.nanargmin(pred_m))
    wet = np.asarray(mm[t_wet], dtype=np.float32)
    dry = np.asarray(mm[t_dry], dtype=np.float32)

    fig_e = plt.figure(figsize=(15.5, 8.6), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig_e, height_ratios=[1.3, 0.85])
    ax_w = fig_e.add_subplot(gs[0, 0])
    imw = _plot_geo_raster(ax_w, wet - stats_cache["mean"], bundle, cmap="RdYlBu", vmin=-0.20, vmax=0.20)
    _add_state_borders(ax_w, extent, lw=0.9)
    ax_w.set_title(f"(a) Wettest Day Anomaly ({dates[t_wet].strftime('%Y-%m-%d')}, mean={pred_m[t_wet]:.3f})")
    fig_e.colorbar(imw, ax=ax_w, shrink=0.82, label="Δ SM vs Mean (m³/m³)")

    ax_d = fig_e.add_subplot(gs[0, 1])
    imd = _plot_geo_raster(ax_d, dry - stats_cache["mean"], bundle, cmap="RdYlBu", vmin=-0.20, vmax=0.20)
    _add_state_borders(ax_d, extent, lw=0.9)
    ax_d.set_title(f"(b) Driest Day Anomaly ({dates[t_dry].strftime('%Y-%m-%d')}, mean={pred_m[t_dry]:.3f})")
    fig_e.colorbar(imd, ax=ax_d, shrink=0.82, label="Δ SM vs Mean (m³/m³)")

    ax_t = fig_e.add_subplot(gs[1, :])
    ax_t.plot(dates, pred_m, color=PALETTE["p5_cal"], lw=0.9, label="Regional 1 km Mean SM")
    ax_t.axhline(float(np.nanmean(pred_m)), color="#6B7280", ls="--", lw=0.9, label="11-yr Mean")
    ax_t.scatter([dates[t_wet]], [pred_m[t_wet]], color=PALETTE["good"], s=60, zorder=6, label="Wettest Day")
    ax_t.scatter([dates[t_dry]], [pred_m[t_dry]], color=PALETTE["hybrid"], s=60, zorder=6, label="Driest Day")
    ax_t.set_ylabel("Mean SM (m³/m³)")
    ax_t.set_title("(c) 2015–2025 Regional Daily Ensemble Soil Moisture Time Series")
    ax_t.legend(ncol=4, loc="upper right", fontsize=8.5)

    fig_e.suptitle(f"{region_title} — Extreme Event Showcase & 11-Year Trajectory", fontsize=14, fontweight="bold")
    _save(fig_e, out_dir, "18_ensemble_extremes_and_timeseries.png")
    return fig_s, fig_e


def plot_ensemble_zoom_in_details(bundle: dict[str, Any], stats_cache: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    """Compare 1 km ensemble mean vs 9 km block-averaged SMAP scale across 3 sub-regions."""
    mean_map = stats_cache["mean"]
    H, W = mean_map.shape
    crops = [
        ("Western Plains", int(0.30 * H), int(0.55 * H), int(0.08 * W), int(0.30 * W)),
        ("Central / Red River", int(0.35 * H), int(0.60 * H), int(0.40 * W), int(0.62 * W)),
        ("Eastern Humid", int(0.18 * H), int(0.43 * H), int(0.70 * W), int(0.92 * W)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2), constrained_layout=True)
    for j, (name, r0, r1, c0, c1) in enumerate(crops):
        sub_1km = mean_map[r0:r1, c0:c1]
        # 9 km block average for scale comparison
        bh, bw = sub_1km.shape[0] // 9, sub_1km.shape[1] // 9
        trimmed = sub_1km[: bh * 9, : bw * 9]
        coarse = np.nanmean(trimmed.reshape(bh, 9, bw, 9), axis=(1, 3))
        coarse_up = np.repeat(np.repeat(coarse, 9, axis=0), 9, axis=1)
        vmin, vmax = np.nanpercentile(sub_1km, [2, 98])

        im0 = axes[0, j].imshow(sub_1km, cmap=SM_CMAP, vmin=vmin, vmax=vmax)
        axes[0, j].set_title(f"{name} — 1 km Downscaled")
        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        fig.colorbar(im0, ax=axes[0, j], shrink=0.82, pad=0.02)

        im1 = axes[1, j].imshow(coarse_up, cmap=SM_CMAP, vmin=vmin, vmax=vmax)
        axes[1, j].set_title(f"{name} — 9 km Block Avg")
        axes[1, j].set_xticks([]); axes[1, j].set_yticks([])
        fig.colorbar(im1, ax=axes[1, j], shrink=0.82, pad=0.02)

    fig.suptitle(f"{region_title} — Fine-Scale Spatial Structure: 1 km vs 9 km Resolution", fontsize=14, fontweight="bold")
    _save(fig, out_dir, "19_ensemble_zoom_in_details.png")
    return fig


# ---------------------------------------------------------------------------
# 13. General Output & Multi-Band Atlases (All 3 Regions)
# ---------------------------------------------------------------------------
def plot_dynamic_bands_atlas(bundle: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    """2x5 geographic atlas of all 10 11-year mean dynamic input bands from pixel_clim_stats.npz."""
    pc = bundle.get("pixel_clim")
    extent = bundle["extent"]
    mask = bundle["valid_land_mask"]
    if pc is None or "channel_names" not in pc:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "pixel_clim_stats.npz not available", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig

    cnames = [str(c) for c in pc["channel_names"]]
    cmap_map = {
        "sm_surface": (SM_CMAP, "SMAP L4 SM (m³/m³)"),
        "API_7d": ("Blues", "API 7d"),
        "API_30d": ("PuBu", "API 30d"),
        "APEI": ("YlGnBu", "APEI"),
        "VPD": ("YlOrRd", "VPD (kPa)"),
        "NDVI_smooth": ("YlGn", "NDVI (smooth)"),
        "EVI_smooth": ("Greens", "EVI (smooth)"),
        "LST_Day": ("inferno", "LST Day (K / °C)"),
        "LST_Night": ("cividis", "LST Night (K / °C)"),
        "DTR": ("magma", "Diurnal Temp Range"),
    }
    n = min(10, len(cnames))
    fig, axes = plt.subplots(2, 5, figsize=(19.0, 7.6), constrained_layout=True)
    for idx, ax in enumerate(axes.ravel()):
        if idx >= n:
            ax.axis("off")
            continue
        name = cnames[idx]
        cmap, label = cmap_map.get(name, ("viridis", name))
        arr = np.asarray(pc["mean"][idx], dtype=np.float32).copy()
        arr[~mask] = np.nan
        vmin, vmax = np.nanpercentile(arr, [2, 98])
        im = _plot_geo_raster(ax, arr, bundle, cmap=cmap, vmin=vmin, vmax=vmax)
        _add_state_borders(ax, extent, lw=0.65)
        ax.set_title(label, fontsize=10)
        ax.tick_params(labelsize=7.5)
        fig.colorbar(im, ax=ax, shrink=0.78, pad=0.02)

    fig.suptitle(f"{region_title} — 11-Year Mean Dynamic Input Bands Atlas", fontsize=14, fontweight="bold")
    _save(fig, out_dir, "20_dynamic_bands_atlas.png")
    return fig


def plot_static_full_atlas(bundle: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    """2x5 geographic atlas of all static 1 km bands in static_1km.npy."""
    names = bundle["metadata"].get("static_names", [])
    arr = bundle["static_1km"]
    mask = bundle["valid_land_mask"]
    extent = bundle["extent"]
    cmap_map = {
        "dem_1km": ("terrain", "Elevation (m)"),
        "slope_1km": ("YlOrRd", "Slope (°)"),
        "slope_std_1km": ("plasma", "Slope Std (°)"),
        "twi_1km": ("PuBu", "TWI"),
        "sand_0_5": ("YlOrBr", "Sand 0–5 cm (%)"),
        "clay_0_5": ("copper_r", "Clay 0–5 cm (%)"),
        "bd_0_5": ("RdPu", "Bulk Density"),
        "ksat_0_5": ("viridis", "Ksat log10(cm/hr)"),
        "theta_sat": ("GnBu", "Porosity θ_sat"),
        "water_mask_1km": ("Blues", "Water Fraction"),
    }
    n = min(10, len(names))
    fig, axes = plt.subplots(2, 5, figsize=(19.0, 7.6), constrained_layout=True)
    for idx, ax in enumerate(axes.ravel()):
        if idx >= n:
            ax.axis("off")
            continue
        name = names[idx]
        cmap, label = cmap_map.get(name, ("viridis", name))
        layer = np.asarray(arr[idx], dtype=np.float32).copy()
        if name != "water_mask_1km":
            layer[~mask] = np.nan
        vmin, vmax = np.nanpercentile(layer, [2, 98]) if np.any(np.isfinite(layer)) else (0.0, 1.0)
        if vmin >= vmax:
            vmin, vmax = vmin - 1e-3, vmax + 1e-3
        im = _plot_geo_raster(ax, layer, bundle, cmap=cmap, vmin=vmin, vmax=vmax)
        _add_state_borders(ax, extent, lw=0.65)
        ax.set_title(label, fontsize=10)
        ax.tick_params(labelsize=7.5)
        fig.colorbar(im, ax=ax, shrink=0.78, pad=0.02)

    fig.suptitle(f"{region_title} — Full 1 km Static Soil, Terrain & Water Atlas", fontsize=14, fontweight="bold")
    _save(fig, out_dir, "21_static_full_atlas.png")
    return fig


def plot_hydroclimate_overview(df: pd.DataFrame, region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    """2x2 general hydro-climate & model output overview."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), constrained_layout=True)
    months = np.arange(1, 13)
    mnames = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    prcp_col = "mrms_prcp_24h" if "mrms_prcp_24h" in df.columns else ("daymet_prcp" if "daymet_prcp" in df.columns else None)

    # (a) Monthly SM + Precip rhythm
    ax = axes[0, 0]
    m_obs = df.groupby("month")["obs"].mean().reindex(months)
    m_hyb = df.groupby("month")["pred_cal"].mean().reindex(months)
    ax.plot(months, m_obs, color=PALETTE["obs"], marker="o", lw=2.0, label="Ground Obs")
    ax.plot(months, m_hyb, color=PALETTE["hybrid"], marker="s", lw=2.0, label="EXP-05A 1 km")
    if prcp_col:
        ax2 = ax.twinx()
        mp = df.groupby("month")[prcp_col].mean().reindex(months).fillna(0)
        ax2.bar(months, mp, color="#60A5FA", alpha=0.35, width=0.55, label="Mean Daily Precip")
        ax2.set_ylabel("Mean Precip (mm/day)", color="#2563EB", fontsize=9)
        ax2.tick_params(axis="y", colors="#2563EB")
        ax2.spines["top"].set_visible(False)
    ax.set_xticks(months)
    ax.set_xticklabels(mnames)
    ax.set_ylabel("Mean SM (m³/m³)")
    ax.set_title("(a) Monthly Soil Moisture & Rainfall Rhythm")
    ax.legend(loc="upper left", fontsize=8.5)

    # (b) NDVI vs SM seasonal hysteresis loop
    ax = axes[0, 1]
    if "NDVI_smooth" in df.columns:
        mn = df.groupby("month")["NDVI_smooth"].mean().reindex(months)
        ms = df.groupby("month")["pred_cal"].mean().reindex(months)
        sc = ax.scatter(mn, ms, c=months, cmap="twilight_shifted", s=95, edgecolors="#111827", linewidths=0.7, zorder=5)
        ax.plot(mn, ms, color="#9CA3AF", lw=1.2, zorder=3)
        for m in months:
            if np.isfinite(mn[m]) and np.isfinite(ms[m]):
                ax.annotate(mnames[m - 1], (mn[m], ms[m]), xytext=(4, 4), textcoords="offset points", fontsize=8)
        fig.colorbar(sc, ax=ax, shrink=0.8, label="Month")
        ax.set_xlabel("Mean NDVI (smooth)")
        ax.set_ylabel("Mean EXP-05A SM (m³/m³)")
        ax.set_title("(b) Vegetation–Moisture Seasonal Hysteresis")
    else:
        ax.axis("off")

    # (c) VPD vs SM seasonal cycle
    ax = axes[1, 0]
    if "VPD" in df.columns:
        mv = df.groupby("month")["VPD"].mean().reindex(months)
        ms = df.groupby("month")["pred_cal"].mean().reindex(months)
        sc = ax.scatter(mv, ms, c=months, cmap="twilight_shifted", s=95, edgecolors="#111827", linewidths=0.7, zorder=5)
        ax.plot(mv, ms, color="#9CA3AF", lw=1.2, zorder=3)
        for m in months:
            if np.isfinite(mv[m]) and np.isfinite(ms[m]):
                ax.annotate(mnames[m - 1], (mv[m], ms[m]), xytext=(4, 4), textcoords="offset points", fontsize=8)
        fig.colorbar(sc, ax=ax, shrink=0.8, label="Month")
        ax.set_xlabel("Mean VPD (kPa)")
        ax.set_ylabel("Mean EXP-05A SM (m³/m³)")
        ax.set_title("(c) Atmospheric Demand (VPD) vs Soil Moisture")
    else:
        ax.axis("off")

    # (d) Annual SM & rainfall timeline
    ax = axes[1, 1]
    years = sorted(df["year"].dropna().astype(int).unique())
    y_obs = df.groupby("year")["obs"].mean().reindex(years)
    y_smap = df.groupby("year")["smap"].mean().reindex(years)
    y_hyb = df.groupby("year")["pred_cal"].mean().reindex(years)
    ax.plot(years, y_obs, color=PALETTE["obs"], marker="o", lw=2.0, label="Ground Obs")
    ax.plot(years, y_smap, color=PALETTE["smap"], marker="^", ls="--", lw=1.7, label="SMAP L4")
    ax.plot(years, y_hyb, color=PALETTE["hybrid"], marker="s", lw=2.0, label="EXP-05A 1 km")
    ax.set_xticks(years)
    ax.set_xticklabels([str(y)[2:] for y in years])
    ax.set_xlabel("Year (20xx)")
    ax.set_ylabel("Annual Mean SM (m³/m³)")
    ax.set_title("(d) Multi-Year Hydrologic Trajectory (2015–2025)")
    ax.legend(fontsize=8.5)

    fig.suptitle(f"{region_title} — General Hydro-Climate & Model Output Overview", fontsize=14, fontweight="bold")
    _save(fig, out_dir, "22_hydroclimate_overview.png")
    return fig


def plot_station_output_climatology_map(bundle: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    """1x3 geographic station maps of Ground Mean SM, EXP-05A Mean SM, and Dynamic Range (P90-P10)."""
    df = bundle["preds_df"]
    extent = bundle["extent"]
    st = df.groupby("station_key").agg(
        lon=("lon", "first"),
        lat=("lat", "first"),
        obs_mean=("obs", "mean"),
        pred_mean=("pred_cal", "mean"),
        pred_range=("pred_cal", lambda s: float(np.nanpercentile(s, 90) - np.nanpercentile(s, 10))),
    ).reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)
    vmin = float(min(st["obs_mean"].min(), st["pred_mean"].min()))
    vmax = float(max(st["obs_mean"].max(), st["pred_mean"].max()))
    specs = [
        ("obs_mean", "(a) Ground Obs Mean SM", SM_CMAP, vmin, vmax),
        ("pred_mean", "(b) EXP-05A 1 km Mean SM", SM_CMAP, vmin, vmax),
        ("pred_range", "(c) Dynamic Range (P90 − P10)", "inferno", float(np.nanpercentile(st["pred_range"], 2)), float(np.nanpercentile(st["pred_range"], 98))),
    ]
    for ax, (col, title, cmap, lo, hi) in zip(axes, specs):
        _add_state_borders(ax, extent, lw=0.9)
        sc = ax.scatter(st["lon"], st["lat"], c=st[col], cmap=cmap, vmin=lo, vmax=hi, s=58, edgecolors="#1F2937", linewidths=0.5, zorder=6)
        ax.set_title(title)
        ax.set_xlabel("Lon (°)")
        if ax is axes[0]:
            ax.set_ylabel("Lat (°)")
        fig.colorbar(sc, ax=ax, shrink=0.78, pad=0.02, label="m³/m³")

    fig.suptitle(f"{region_title} — Observed & Predicted Soil Moisture Climatology Maps", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "23_station_output_climatology_map.png")
    return fig


# ---------------------------------------------------------------------------
# 14. Extra Full-Map 1 km Ensemble Showcase Maps (Full_Upper)
# ---------------------------------------------------------------------------
def plot_ensemble_vs_smap_side_by_side(bundle: dict[str, Any], stats_cache: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    """Compare 9 km SMAP L4 mean vs 1 km Ensemble mean and their spatial difference."""
    extent = bundle["extent"]
    mask = bundle["valid_land_mask"]
    pc = bundle.get("pixel_clim")
    ens_mean = stats_cache["mean"].copy()
    if pc is None or "channel_names" not in pc:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        return fig

    cnames = [str(c) for c in pc["channel_names"]]
    idx = cnames.index("sm_surface") if "sm_surface" in cnames else 0
    smap_mean = np.asarray(pc["mean"][idx], dtype=np.float32).copy()
    smap_mean[~mask] = np.nan
    diff = ens_mean - smap_mean

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), constrained_layout=True)
    im0 = _plot_geo_raster(axes[0], smap_mean, bundle, cmap=SM_CMAP, vmin=0.05, vmax=0.42)
    _add_state_borders(axes[0], extent, lw=0.85)
    axes[0].set_title("(a) Input 9 km SMAP L4 Mean")
    fig.colorbar(im0, ax=axes[0], shrink=0.78, pad=0.02, label="m³/m³")

    im1 = _plot_geo_raster(axes[1], ens_mean, bundle, cmap=SM_CMAP, vmin=0.05, vmax=0.42)
    _add_state_borders(axes[1], extent, lw=0.85)
    axes[1].set_title("(b) 1 km 5-Fold Ensemble Mean")
    fig.colorbar(im1, ax=axes[1], shrink=0.78, pad=0.02, label="m³/m³")

    vlim = float(np.nanpercentile(np.abs(diff), 98)) or 0.08
    im2 = _plot_geo_raster(axes[2], diff, bundle, cmap="RdYlBu", vmin=-vlim, vmax=vlim)
    _add_state_borders(axes[2], extent, lw=0.85)
    axes[2].set_title("(c) Difference (1 km Ensemble − SMAP L4)")
    fig.colorbar(im2, ax=axes[2], shrink=0.78, pad=0.02, label="Δ m³/m³")

    for ax in axes:
        ax.set_xlabel("Lon (°)")
    axes[0].set_ylabel("Lat (°)")
    fig.suptitle(f"{region_title} — 9 km SMAP L4 vs 1 km Downscaled Ensemble Mean", fontsize=14, fontweight="bold")
    _save(fig, out_dir, "24_ensemble_vs_smap_comparison.png")
    return fig


def plot_ensemble_monthly_atlas(bundle: dict[str, Any], stats_cache: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    """3x4 geographic calendar atlas (Jan-Dec) of 1 km downscaled soil moisture."""
    extent = bundle["extent"]
    mnames = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, axes = plt.subplots(3, 4, figsize=(17.5, 11.2), constrained_layout=True)
    im_ref = None
    for m, ax in zip(range(1, 13), axes.ravel()):
        arr = stats_cache["monthly"][m]
        im_ref = _plot_geo_raster(ax, arr, bundle, cmap=SM_CMAP, vmin=0.05, vmax=0.42)
        _add_state_borders(ax, extent, lw=0.65)
        ax.set_title(f"{mnames[m-1]} (mean={np.nanmean(arr):.3f})", fontsize=10.5)
        ax.tick_params(labelsize=7.5)
    fig.colorbar(im_ref, ax=axes, shrink=0.72, pad=0.015, label="1 km Ensemble Soil Moisture (m³/m³)")
    fig.suptitle(f"{region_title} — Monthly 1 km Soil Moisture Calendar Atlas (2015–2025)", fontsize=14.5, fontweight="bold")
    _save(fig, out_dir, "25_ensemble_monthly_atlas.png")
    return fig


def plot_ensemble_annual_gallery(bundle: dict[str, Any], stats_cache: dict[str, Any], region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    """3x4 geographic gallery of annual 1 km soil moisture anomalies (2015-2025)."""
    extent = bundle["extent"]
    mean_all = stats_cache["mean"]
    years = sorted(stats_cache["annual"].keys())
    fig, axes = plt.subplots(3, 4, figsize=(17.5, 11.2), constrained_layout=True)
    im_ref = None
    for ax, y in zip(axes.ravel(), years):
        anom = stats_cache["annual"][y] - mean_all
        im_ref = _plot_geo_raster(ax, anom, bundle, cmap="RdYlBu", vmin=-0.08, vmax=0.08)
        _add_state_borders(ax, extent, lw=0.65)
        ax.set_title(f"{y} (Δ={np.nanmean(anom):+.3f})", fontsize=10.5)
        ax.tick_params(labelsize=7.5)
    for ax in axes.ravel()[len(years):]:
        ax.axis("off")
    if im_ref is not None:
        fig.colorbar(im_ref, ax=axes, shrink=0.72, pad=0.015, label="Annual SM Anomaly vs 11-yr Mean (m³/m³)")
    fig.suptitle(f"{region_title} — Annual 1 km Soil Moisture Anomaly Gallery (Wet vs Drought Years)", fontsize=14.5, fontweight="bold")
    _save(fig, out_dir, "26_ensemble_annual_anomaly_gallery.png")
    return fig


# ---------------------------------------------------------------------------
# 15. Standard Hydrology R² Ladder & Regional Daily CVS Showcase
# ---------------------------------------------------------------------------
def compute_r2_ladder(df: pd.DataFrame, gate_report: dict[str, Any] | None = None) -> pd.DataFrame:
    """Compute standard, transparent hydrology R² definitions across all models."""
    gate_report = gate_report or {}

    def _nse(y: np.ndarray, p: np.ndarray) -> float:
        m = np.isfinite(y) & np.isfinite(p)
        yy, pp = y[m], p[m]
        if yy.size < 2:
            return np.nan
        denom = float(np.sum((yy - yy.mean()) ** 2))
        return float(1.0 - np.sum((pp - yy) ** 2) / denom) if denom > 1e-12 else np.nan

    def _r2p(y: np.ndarray, p: np.ndarray) -> float:
        m = np.isfinite(y) & np.isfinite(p)
        yy, pp = y[m], p[m]
        if yy.size < 2 or np.std(yy) < 1e-12 or np.std(pp) < 1e-12:
            return np.nan
        return float(np.corrcoef(yy, pp)[0, 1] ** 2)

    models = [
        ("SMAP L4 (9 km)", "smap"),
        ("P5 Neural (phys)", "pred_phys"),
        ("P5 Neural (cal)", "pred_p5_cal"),
        ("EXP-05A Hybrid", "pred_cal"),
    ]
    rows = []
    for label, col in models:
        y_all = df["obs"].to_numpy(np.float64)
        p_all = df[col].to_numpy(np.float64)

        st_r2p, st_ubr2 = [], []
        for _, g in df.groupby("station_key"):
            if len(g) < 30:
                continue
            yy = g["obs"].to_numpy(np.float64)
            pp = g[col].to_numpy(np.float64)
            st_r2p.append(_r2p(yy, pp))
            st_ubr2.append(_nse(yy - np.nanmean(yy), pp - np.nanmean(pp)))

        y_anom = (df["obs"] - df.groupby("station_key")["obs"].transform("mean")).to_numpy(np.float64)
        p_anom = (df[col] - df.groupby("station_key")[col].transform("mean")).to_numpy(np.float64)

        daily = df.groupby("date").agg(obs=("obs", "mean"), pred=(col, "mean"), n=("obs", "size"))
        daily = daily[daily["n"] >= 5]
        monthly = df.groupby(df["date"].dt.to_period("M")).agg(obs=("obs", "mean"), pred=(col, "mean"))

        r2_9km = np.nan
        if label == "P5 Neural (cal)":
            r2_9km = gate_report.get("r2_9km_unet_only", gate_report.get("summary", {}).get("champ_r2_9km", np.nan))
        elif label == "EXP-05A Hybrid":
            r2_9km = gate_report.get("summary", {}).get("r2_9km", np.nan)

        rows.append(
            {
                "Model": label,
                "st_med_r2": float(np.nanmedian(st_r2p)) if st_r2p else np.nan,
                "st_med_ubR2": float(np.nanmedian(st_ubr2)) if st_ubr2 else np.nan,
                "pool_ubR2": _nse(y_anom, p_anom),
                "Daily_CVS_NSE": _nse(daily["obs"].to_numpy(np.float64), daily["pred"].to_numpy(np.float64)),
                "Daily_CVS_r2": _r2p(daily["obs"].to_numpy(np.float64), daily["pred"].to_numpy(np.float64)),
                "Monthly_CVS_r2": _r2p(monthly["obs"].to_numpy(np.float64), monthly["pred"].to_numpy(np.float64)),
                "R2_9km": r2_9km,
                "Pooled_NSE": _nse(y_all, p_all),
            }
        )
    return pd.DataFrame(rows)


def plot_r2_ladder_and_cvs(df: pd.DataFrame, r2_df: pd.DataFrame, region_title: str, out_dir: Path | str | None = None) -> plt.Figure:
    """3-panel showcase: R² Ladder bars, Daily CVS scatter, and 2-yr Daily CVS time series."""
    fig = plt.figure(figsize=(16.5, 4.9), constrained_layout=True)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.25, 0.95, 1.35])

    # (a) R² Ladder grouped bars
    ax = fig.add_subplot(gs[0])
    metrics = [
        ("st_med_r2", "st_med\nr²"),
        ("st_med_ubR2", "st_med\nubR²"),
        ("Daily_CVS_NSE", "Daily CVS\nNSE"),
        ("Daily_CVS_r2", "Daily CVS\nr²"),
    ]
    x = np.arange(len(metrics))
    w = 0.26
    for i, (m_label, color) in enumerate([
        ("SMAP L4 (9 km)", PALETTE["smap"]),
        ("P5 Neural (cal)", PALETTE["p5_cal"]),
        ("EXP-05A Hybrid", PALETTE["hybrid"]),
    ]):
        row = r2_df.loc[r2_df["Model"] == m_label]
        if row.empty:
            continue
        vals = [float(row[k].iloc[0]) for k, _ in metrics]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=color, label=m_label, edgecolor="white")
        if m_label == "EXP-05A Hybrid":
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Coefficient of Determination (R² / NSE)")
    ax.set_title("(a) Standard Hydrology R² Ladder ↑")
    ax.legend(loc="lower right", fontsize=7.8)

    # Compute regional daily CVS time series (days with >= 5 active stations)
    daily = df.groupby("date").agg(
        obs=("obs", "mean"),
        smap=("smap", "mean"),
        hybrid=("pred_cal", "mean"),
        n=("obs", "size"),
    ).reset_index()
    daily = daily[daily["n"] >= 5].sort_values("date")

    # (b) Daily CVS scatter (Ground Mean vs EXP-05A Hybrid)
    ax = fig.add_subplot(gs[1])
    lo = float(min(daily["obs"].min(), daily["hybrid"].min())) * 0.92
    hi = float(max(daily["obs"].max(), daily["hybrid"].max())) * 1.05
    ax.scatter(daily["obs"], daily["hybrid"], s=10, alpha=0.45, color=PALETTE["hybrid"], edgecolors="none")
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, label="1:1")
    hyb_row = r2_df.loc[r2_df["Model"] == "EXP-05A Hybrid"].iloc[0]
    ax.text(
        0.05, 0.95,
        f"NSE = {hyb_row['Daily_CVS_NSE']:.3f}\nr²  = {hyb_row['Daily_CVS_r2']:.3f}\ndays = {len(daily):,}",
        transform=ax.transAxes, va="top", fontsize=8.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", alpha=0.9, edgecolor="#D1D5DB"),
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed Regional Mean SM (m³/m³)")
    ax.set_ylabel("EXP-05A Regional Mean SM (m³/m³)")
    ax.set_title("(b) Daily CVS Agreement (≥5 stn)")

    # (c) 2-year zoomed Daily CVS time series
    ax = fig.add_subplot(gs[2])
    d_yr = daily.assign(yr=daily["date"].dt.year).groupby("yr").size().sort_index()
    if len(d_yr) >= 2:
        y0 = int(d_yr.index[np.argmax(d_yr.rolling(2).sum().fillna(0).to_numpy()) - 1])
        d_win = daily[(daily["date"].dt.year >= y0) & (daily["date"].dt.year <= y0 + 1)]
    else:
        d_win = daily
    ax.plot(d_win["date"], d_win["obs"], color=PALETTE["obs"], lw=1.5, label="Ground Mean")
    ax.plot(d_win["date"], d_win["smap"], color=PALETTE["smap"], lw=1.1, ls="--", alpha=0.85, label="SMAP L4")
    ax.plot(d_win["date"], d_win["hybrid"], color=PALETTE["hybrid"], lw=1.4, label="EXP-05A 1 km")
    ax.set_ylabel("Regional Mean SM (m³/m³)")
    ax.set_title("(c) Regional Daily CVS Time Series (2-yr window)")
    ax.legend(loc="lower left", ncol=3, fontsize=7.8)

    fig.suptitle(f"{region_title} — Hydrology R² Ladder & SMAP CVS Validation", fontsize=13.5, fontweight="bold")
    _save(fig, out_dir, "01c_r2_ladder_and_cvs.png")
    return fig
