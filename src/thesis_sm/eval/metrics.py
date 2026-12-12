"""Core soil-moisture evaluation metrics, PSD1/PSD2 added-value diagnostics, and 9 km / porosity checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from thesis_sm.modeling.spatial_ops import aggregate_9km_numpy
from thesis_sm.modeling.sensor_groups import compute_obs_weight_matrix


def compute_core_metrics(pred: np.ndarray, obs: np.ndarray) -> dict[str, float | int]:
    """Compute `n`, `ubrmse`, `rmse`, `bias`, `r`, and `mae` with `ubrmse^2 + bias^2 == rmse^2`."""
    p_arr = np.asarray(pred, dtype=np.float64).ravel()
    y_arr = np.asarray(obs, dtype=np.float64).ravel()
    valid = np.isfinite(p_arr) & np.isfinite(y_arr)
    p = p_arr[valid]
    y = y_arr[valid]
    n = int(p.size)
    if n == 0:
        return {
            "n": 0,
            "ubrmse": float("nan"),
            "rmse": float("nan"),
            "bias": float("nan"),
            "r": float("nan"),
            "r_sq": float("nan"),
            "r2": float("nan"),
            "mae": float("nan"),
        }

    err = p - y
    bias = float(np.mean(err))
    rmse = float(np.sqrt(np.mean(err * err)))
    ubrmse = float(np.std(err, ddof=0))
    mae = float(np.mean(np.abs(err)))

    yc = y - np.mean(y)
    sst = float(np.sum(yc * yc))
    sse = float(np.sum(err * err))
    if sst > 1e-12:
        r2 = float(1.0 - sse / sst)
    elif sse <= 1e-12:
        r2 = 1.0
    else:
        r2 = float("nan")

    if n >= 2:
        pc = p - np.mean(p)
        den = float(np.sqrt(np.sum(pc * pc) * sst))
        r = float(np.sum(pc * yc) / den) if den > 1e-12 else float("nan")
    else:
        r = float("nan")
    r_sq = float(r * r) if np.isfinite(r) else float("nan")

    return {
        "n": n,
        "ubrmse": ubrmse,
        "rmse": rmse,
        "bias": bias,
        "r": r,
        "r_sq": r_sq,
        "r2": r2,
        "mae": mae,
    }


def _to_pandas(df: Any) -> pd.DataFrame:
    if isinstance(df, pd.DataFrame):
        return df
    if hasattr(df, "to_pandas"):
        return df.to_pandas()
    return pd.DataFrame(df)


def compute_pixel_day_average_metrics(
    df: Any,
    pred_col: str = "pred_cal",
    obs_col: str = "obs",
    day_col: str = "time_idx",
    row_col: str = "row",
    col_col: str = "col",
    network_col: str = "network",
    sensor_col: str = "sensor",
    spca_mode: str = "sensor_family",
) -> dict[str, float | int]:
    """Score one pixel-day after averaging observations and predictions within profile, then across profiles."""
    pdf = _to_pandas(df)
    if pdf.empty:
        return compute_core_metrics(np.empty(0), np.empty(0))

    required = (pred_col, obs_col, day_col, row_col, col_col, sensor_col)
    missing = [col for col in required if col not in pdf.columns]
    if missing:
        raise ValueError(f"Pixel-day metrics require columns {missing}")

    pred = pdf[pred_col].to_numpy(dtype=np.float64)
    obs = pdf[obs_col].to_numpy(dtype=np.float64)
    valid = np.isfinite(pred) & np.isfinite(obs)
    if not valid.any():
        return compute_core_metrics(np.empty(0), np.empty(0))
    pdf = pdf.loc[valid].copy()

    networks = pdf[network_col].tolist() if network_col in pdf.columns else [""] * len(pdf)
    weights = compute_obs_weight_matrix(networks, pdf[sensor_col].tolist(), spca_mode)
    pdf["_profile_key"] = [
        ",".join(str(i) for i in np.flatnonzero(row > 0.0))
        for row in weights
    ]

    profile_cols = [day_col, row_col, col_col, "_profile_key"]
    profile_means = (
        pdf.groupby(profile_cols, as_index=False, sort=False)[[obs_col, pred_col]]
        .mean()
    )
    pixel_days = (
        profile_means.groupby([day_col, row_col, col_col], as_index=False, sort=False)[[obs_col, pred_col]]
        .mean()
    )
    return compute_core_metrics(
        pixel_days[pred_col].to_numpy(dtype=np.float64),
        pixel_days[obs_col].to_numpy(dtype=np.float64),
    )


def compute_psd1(
    df: Any,
    pred_col: str = "pred",
    obs_col: str = "obs",
    coarse_col: str = "smap",
    station_col: str = "station_id",
    network_col: str = "network",
    min_obs: int = 10,
) -> dict[str, Any]:
    """Compute Point-Scale Downscaling metric PSD1 (temporal error variance reduction vs. coarse SMAP)."""
    pdf = _to_pandas(df)
    if pdf.empty or coarse_col not in pdf.columns:
        return {"n_stations": 0, "mean": float("nan"), "median": float("nan"), "frac_positive": float("nan"), "per_station": []}

    per_station: list[dict[str, Any]] = []
    group_cols = [network_col, station_col] if network_col in pdf.columns else [station_col]
    for key, grp in pdf.groupby(group_cols, sort=True):
        p = grp[pred_col].to_numpy(dtype=np.float64)
        y = grp[obs_col].to_numpy(dtype=np.float64)
        c = grp[coarse_col].to_numpy(dtype=np.float64)
        ok = np.isfinite(p) & np.isfinite(y) & np.isfinite(c)
        if int(ok.sum()) < min_obs:
            continue
        var_down = float(np.var(p[ok] - y[ok], ddof=0))
        var_coarse = float(np.var(c[ok] - y[ok], ddof=0))
        if var_coarse <= 1e-12:
            continue
        psd1 = 1.0 - (var_down / var_coarse)
        entry: dict[str, Any] = {
            "station_id": str(key[1] if isinstance(key, tuple) else key),
            "n": int(ok.sum()),
            "var_down": var_down,
            "var_coarse": var_coarse,
            "psd1": float(psd1),
        }
        if network_col in pdf.columns and isinstance(key, tuple):
            entry["network"] = str(key[0])
        per_station.append(entry)

    if not per_station:
        return {"n_stations": 0, "mean": float("nan"), "median": float("nan"), "frac_positive": float("nan"), "per_station": []}

    vals = np.array([row["psd1"] for row in per_station], dtype=np.float64)
    return {
        "n_stations": int(vals.size),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "frac_positive": float(np.mean(vals > 0.0)),
        "per_station": per_station,
    }


def compute_psd2(
    df: Any,
    pred_col: str = "pred",
    obs_col: str = "obs",
    coarse_col: str = "smap",
    date_col: str = "date",
    min_stations: int = 5,
) -> dict[str, Any]:
    """Compute Point-Scale Downscaling metric PSD2 (daily spatial Pearson R across active stations)."""
    pdf = _to_pandas(df)
    if pdf.empty or date_col not in pdf.columns:
        return {
            "n_days": 0,
            "mean_r_down": float("nan"),
            "median_r_down": float("nan"),
            "mean_r_coarse": float("nan"),
            "mean_delta_r": float("nan"),
            "frac_improved": float("nan"),
        }

    r_down_list: list[float] = []
    r_coarse_list: list[float] = []
    has_coarse = coarse_col in pdf.columns

    for _, grp in pdf.groupby(date_col, sort=True):
        p = grp[pred_col].to_numpy(dtype=np.float64)
        y = grp[obs_col].to_numpy(dtype=np.float64)
        ok = np.isfinite(p) & np.isfinite(y)
        if has_coarse:
            c = grp[coarse_col].to_numpy(dtype=np.float64)
            ok &= np.isfinite(c)
        if int(ok.sum()) < min_stations:
            continue
        m_down = compute_core_metrics(p[ok], y[ok])
        if not np.isfinite(m_down["r"]):
            continue
        if has_coarse:
            m_coarse = compute_core_metrics(c[ok], y[ok])
            if not np.isfinite(m_coarse["r"]):
                continue
            r_coarse_list.append(float(m_coarse["r"]))
        r_down_list.append(float(m_down["r"]))

    if not r_down_list:
        return {
            "n_days": 0,
            "mean_r_down": float("nan"),
            "median_r_down": float("nan"),
            "mean_r_coarse": float("nan"),
            "mean_delta_r": float("nan"),
            "frac_improved": float("nan"),
        }

    r_down_arr = np.asarray(r_down_list, dtype=np.float64)
    if r_coarse_list:
        r_coarse_arr = np.asarray(r_coarse_list, dtype=np.float64)
        delta_arr = r_down_arr - r_coarse_arr
        mean_r_coarse = float(np.mean(r_coarse_arr))
        mean_delta_r = float(np.mean(delta_arr))
        frac_improved = float(np.mean(delta_arr > 0.0))
    else:
        mean_r_coarse = float("nan")
        mean_delta_r = float("nan")
        frac_improved = float("nan")

    return {
        "n_days": int(r_down_arr.size),
        "mean_r_down": float(np.mean(r_down_arr)),
        "median_r_down": float(np.median(r_down_arr)),
        "mean_r_coarse": mean_r_coarse,
        "mean_delta_r": mean_delta_r,
        "frac_improved": frac_improved,
    }


def compute_9km_consistency(
    pred_1km: np.ndarray,
    smap_1km: np.ndarray,
    valid_mask: np.ndarray,
    block_size: int = 9,
    min_valid_frac: float = 0.5,
) -> dict[str, float | int]:
    """Compare masked 9 km block averages of 1 km predictions against coarse SMAP L4."""
    pred_blk, valid_p = aggregate_9km_numpy(pred_1km, valid_mask, block_size=block_size, min_valid_frac=min_valid_frac)
    smap_blk, valid_s = aggregate_9km_numpy(smap_1km, valid_mask, block_size=block_size, min_valid_frac=min_valid_frac)
    both = valid_p & valid_s & np.isfinite(pred_blk) & np.isfinite(smap_blk)
    p = pred_blk[both].astype(np.float64)
    s = smap_blk[both].astype(np.float64)
    if p.size == 0:
        return {"n_blocks": 0, "r2_9km": float("nan"), "rmse_9km": float("nan"), "bias_9km": float("nan"), "pearson_r_9km": float("nan")}

    err = p - s
    rmse = float(np.sqrt(np.mean(err * err)))
    bias = float(np.mean(err))
    sst = float(np.sum((s - np.mean(s)) ** 2))
    sse = float(np.sum(err * err))
    r2 = float(1.0 - sse / sst) if sst > 1e-12 else (1.0 if sse <= 1e-12 else float("nan"))
    core = compute_core_metrics(p, s)
    return {
        "n_blocks": int(p.size),
        "r2_9km": r2,
        "rmse_9km": rmse,
        "bias_9km": bias,
        "pearson_r_9km": float(core["r"]),
    }


def compute_porosity_violations(
    pred_1km: np.ndarray,
    theta_sat: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float | int]:
    """Compute fraction and magnitude of predictions falling outside physical `[0, theta_sat]` bounds."""
    mask = np.broadcast_to(np.asarray(valid_mask, dtype=bool), pred_1km.shape)
    sat = np.broadcast_to(np.asarray(theta_sat, dtype=np.float32), pred_1km.shape)
    ok = mask & np.isfinite(pred_1km) & np.isfinite(sat)
    n_valid = int(ok.sum())
    if n_valid == 0:
        return {
            "n_valid": 0,
            "frac_below_zero": float("nan"),
            "frac_above_sat": float("nan"),
            "frac_total_violation": float("nan"),
            "max_undershoot": float("nan"),
            "max_overshoot": float("nan"),
        }

    p = pred_1km[ok].astype(np.float64)
    s = sat[ok].astype(np.float64)
    below = p < 0.0
    above = p > s
    return {
        "n_valid": n_valid,
        "frac_below_zero": float(np.mean(below)),
        "frac_above_sat": float(np.mean(above)),
        "frac_total_violation": float(np.mean(below | above)),
        "max_undershoot": float(np.max(np.maximum(0.0, -p))),
        "max_overshoot": float(np.max(np.maximum(0.0, p - s))),
    }
