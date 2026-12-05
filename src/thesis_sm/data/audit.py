"""Gate A audit: verify raw SMAP L4 UTC timestamps and compare ISMN/Mesonet matching policies."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import rasterio

from thesis_sm.config import PipelineConfig, _parse_hhmm_minutes
from thesis_sm.data.compile_dataset import _atomic_write_json, _study_date_series
from thesis_sm.data.downscale_dataset import load_aligned_ground_obs
from thesis_sm.grid import MasterGrid
from thesis_sm.io_utils import find_raw_tifs
from thesis_sm.progress import ProgressTracker

SMAP_BAND_RE = re.compile(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})_")
PRIMARY_POINT_NETWORKS: list[str] = ["ARM", "USCRN", "SOILSCAPE", "Mesonet"]
EXCLUDED_POINT_NETWORKS: list[str] = ["PBO_H2O", "COSMOS"]


def _format_minutes_hhmm(total_minutes: int) -> str:
    wrapped = total_minutes % (24 * 60)
    hh, mm = divmod(wrapped, 60)
    return f"{hh:02d}:{mm:02d}"


def audit_smap_timestamps(cfg: PipelineConfig, tracker: ProgressTracker | None = None) -> dict[str, Any]:
    """Inspect all raw SMAP L4 GeoTIFF band descriptions for UTC timestamps and completeness."""
    tifs = find_raw_tifs(cfg.raw_sat_dir, "*smap_l4_*.tif")
    _, expected_dates = _study_date_series(cfg)
    expected_set = set(expected_dates)

    utc_counts: Counter[str] = Counter()
    date_counts: Counter[str] = Counter()
    total_bands = 0
    unparsed: list[dict[str, Any]] = []

    it = (
        tracker.iter(tifs, desc="Scanning SMAP GeoTIFFs", total=len(tifs), item_label=lambda p: p.name)
        if tracker is not None
        else tifs
    )
    for tif_path in it:
        with rasterio.open(tif_path) as src:
            descs = list(src.descriptions) if any(src.descriptions) else []
            for idx in range(src.count):
                total_bands += 1
                desc = (descs[idx] if idx < len(descs) else "") or ""
                m = SMAP_BAND_RE.search(desc)
                if not m:
                    unparsed.append({"file": tif_path.name, "band": idx + 1, "description": desc})
                    continue
                d_str = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
                hhmm = f"{m.group(4)}:{m.group(5)}"
                date_counts[d_str] += 1
                utc_counts[hhmm] += 1

    if utc_counts:
        verified_center = utc_counts.most_common(1)[0][0]
        c_min = _parse_hhmm_minutes(verified_center)
        verified_window = [_format_minutes_hhmm(c_min - 90), _format_minutes_hhmm(c_min + 90)]
    else:
        verified_center = cfg.time.target_utc_time
        verified_window = list(cfg.time.overpass_window_utc)

    missing_days = sorted(d for d in expected_dates if date_counts.get(d, 0) == 0)
    multi_frame_days = {d: int(c) for d, c in sorted(date_counts.items()) if c > 1}
    extra_days = sorted(d for d in date_counts if d not in expected_set)

    return {
        "n_files": len(tifs),
        "total_bands": int(total_bands),
        "expected_days": len(expected_dates),
        "unique_dates_present": len(date_counts),
        "utc_time_counts": dict(sorted(utc_counts.items())),
        "verified_target_utc_time": verified_center,
        "verified_overpass_window_utc": verified_window,
        "missing_days_count": len(missing_days),
        "missing_days": missing_days,
        "multi_frame_days_count": len(multi_frame_days),
        "multi_frame_days": multi_frame_days,
        "extra_days_count": len(extra_days),
        "unparsed_bands_count": len(unparsed),
        "unparsed_bands_sample": unparsed[:10],
    }


def _policy_metrics(df: pl.DataFrame) -> dict[str, Any]:
    def _stats(sub: pl.DataFrame) -> dict[str, Any]:
        if sub.height == 0:
            return {
                "n_stations": 0,
                "station_days": 0,
                "pixel_days": 0,
                "time_offset_min": {"p5": None, "p50": None, "p95": None, "mean": None},
            }
        offs = sub["minutes_from_target"].to_numpy().astype(np.float64)
        p5, p50, p95 = np.percentile(offs, [5, 50, 95])
        return {
            "n_stations": int(sub.select(["network", "station_id"]).unique().height),
            "station_days": int(sub.height),
            "pixel_days": int(sub.select(["time_idx", "row", "col"]).unique().height),
            "time_offset_min": {
                "p5": round(float(p5), 2),
                "p50": round(float(p50), 2),
                "p95": round(float(p95), 2),
                "mean": round(float(np.mean(offs)), 2),
            },
        }

    by_net: dict[str, Any] = {}
    for net in PRIMARY_POINT_NETWORKS:
        by_net[net] = _stats(df.filter(pl.col("network") == net))

    return {
        "pooled": _stats(df),
        "by_network": by_net,
    }


def _compare_policies(df_near: pl.DataFrame, df_win: pl.DataFrame) -> dict[str, Any]:
    px_near = df_near.group_by(["time_idx", "row", "col"]).agg(
        pl.col("soil_moisture").mean().alias("sm_near")
    )
    px_win = df_win.group_by(["time_idx", "row", "col"]).agg(
        pl.col("soil_moisture").mean().alias("sm_win")
    )
    joined = px_near.join(px_win, on=["time_idx", "row", "col"], how="full", coalesce=True)
    both = joined.filter(pl.col("sm_near").is_not_null() & pl.col("sm_win").is_not_null())
    near_only = joined.filter(pl.col("sm_near").is_not_null() & pl.col("sm_win").is_null()).height
    win_only = joined.filter(pl.col("sm_near").is_null() & pl.col("sm_win").is_not_null()).height

    if both.height > 0:
        diff = (both["sm_win"] - both["sm_near"]).to_numpy().astype(np.float64)
        abs_diff = np.abs(diff)
        mae = round(float(np.mean(abs_diff)), 6)
        p95 = round(float(np.percentile(abs_diff, 95)), 6)
        mean_bias = round(float(np.mean(diff)), 6)
    else:
        mae, p95, mean_bias = None, None, None

    st_near = df_near.select(["time_idx", "network", "station_id", "soil_moisture"]).rename(
        {"soil_moisture": "sm_near"}
    )
    st_win = df_win.select(["time_idx", "network", "station_id", "soil_moisture"]).rename(
        {"soil_moisture": "sm_win"}
    )
    st_joined = st_near.join(st_win, on=["time_idx", "network", "station_id"], how="full", coalesce=True)
    st_both = st_joined.filter(pl.col("sm_near").is_not_null() & pl.col("sm_win").is_not_null())

    by_net_cmp: dict[str, Any] = {}
    for net in PRIMARY_POINT_NETWORKS:
        sub = st_joined.filter(pl.col("network") == net)
        sb = sub.filter(pl.col("sm_near").is_not_null() & pl.col("sm_win").is_not_null())
        if sb.height > 0:
            d_net = (sb["sm_win"] - sb["sm_near"]).to_numpy().astype(np.float64)
            mae_n = round(float(np.mean(np.abs(d_net))), 6)
            p95_n = round(float(np.percentile(np.abs(d_net), 95)), 6)
        else:
            mae_n, p95_n = None, None
        by_net_cmp[net] = {
            "station_days_both": int(sb.height),
            "station_days_nearest_only": int(
                sub.filter(pl.col("sm_near").is_not_null() & pl.col("sm_win").is_null()).height
            ),
            "station_days_window_mean_only": int(
                sub.filter(pl.col("sm_near").is_null() & pl.col("sm_win").is_not_null()).height
            ),
            "mae_diff": mae_n,
            "p95_abs_diff": p95_n,
        }

    return {
        "pixel_days_nearest": int(px_near.height),
        "pixel_days_window_mean": int(px_win.height),
        "pixel_days_both": int(both.height),
        "pixel_days_nearest_only": int(near_only),
        "pixel_days_window_mean_only": int(win_only),
        "mae_diff": mae,
        "p95_abs_diff": p95,
        "mean_diff_wmean_minus_nearest": mean_bias,
        "station_days_both": int(st_both.height),
        "by_network": by_net_cmp,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    smap = report["smap_timestamps"]
    near = report["policies"]["nearest"]
    wmean = report["policies"]["window_mean"]
    cmp = report["comparison"]

    lines = [
        "# Gate A Timestamp & Ground Alignment Audit",
        "",
        f"- **Generated (UTC):** `{report['created_utc']}`",
        f"- **Study Window:** `{report['start_date']}` to `{report['end_date']}` (`{smap['expected_days']}` days)",
        f"- **SMAP Raw Files:** `{smap['n_files']}` | Total bands: `{smap['total_bands']}` | Unique dates: `{smap['unique_dates_present']}`",
        f"- **SMAP UTC Time Counts:** `{smap['utc_time_counts']}`",
        f"- **Verified Target Center / Window:** `{smap['verified_target_utc_time']} UTC` (`{smap['verified_overpass_window_utc'][0]}–{smap['verified_overpass_window_utc'][1]} UTC`)",
        f"- **Missing Days:** `{smap['missing_days_count']}` | **Multi-frame Days:** `{smap['multi_frame_days_count']}`",
        f"- **Primary Networks:** `{report['primary_networks']}` | **Excluded:** `{report['excluded_networks']}`",
        "",
        "## Policy Comparison by Network",
        "",
        "| Network | Policy | Stations | Station-Days | Pixel-Days | Offset P5 / P50 / P95 (min) |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for net in PRIMARY_POINT_NETWORKS + ["POOLED"]:
        for pol_name, pol_obj in (("nearest", near), ("window_mean", wmean)):
            st = pol_obj["pooled"] if net == "POOLED" else pol_obj["by_network"][net]
            off = st["time_offset_min"]
            off_str = f"{off['p5']} / {off['p50']} / {off['p95']}" if off["p50"] is not None else "—"
            lines.append(
                f"| {net} | `{pol_name}` | {st['n_stations']} | {st['station_days']:,} | {st['pixel_days']:,} | {off_str} |"
            )

    lines.extend(
        [
            "",
            "## Pixel-Day Overlap & Value Differences",
            "",
            f"- `nearest` pixel-days: **{cmp['pixel_days_nearest']:,}** | `window_mean` pixel-days: **{cmp['pixel_days_window_mean']:,}**",
            f"- Overlap (`both`): **{cmp['pixel_days_both']:,}** | `nearest`-only: **{cmp['pixel_days_nearest_only']:,}** | `window_mean`-only: **{cmp['pixel_days_window_mean_only']:,}**",
            f"- `MAE(|window_mean - nearest|)`: `{cmp['mae_diff']}` | `P95(|diff|)`: `{cmp['p95_abs_diff']}` | Mean(`window_mean - nearest`): `{cmp['mean_diff_wmean_minus_nearest']}`",
            "",
        ]
    )
    return "\n".join(lines)


def audit_timestamps(
    cfg: PipelineConfig,
    output_json: Path | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Audit raw SMAP L4 timestamps and compare nearest vs window_mean ground matching."""
    status_path = cfg.outputs_root / "progress" / "audit_timestamps.json"
    with ProgressTracker("audit_timestamps", n_stages=3, status_path=status_path, show_progress=show_progress) as tracker:
        tracker.stage(1, "Scanning SMAP L4 raw GeoTIFF timestamps")
        smap = audit_smap_timestamps(cfg, tracker=tracker)
        target_utc = smap["verified_target_utc_time"]
        win_utc = tuple(smap["verified_overpass_window_utc"])

        compiled_dir = cfg.compiled_dir
        meta_path = compiled_dir / "metadata.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            t_len = int(meta["n_days"])
            h, w = map(int, meta["grid_shape"])
            date_strs = list(meta["dates"])
            dyn_names = list(meta["dynamic_base_names"])
            static_names = list(meta["static_names"])
            grid = (
                MasterGrid.from_tif(cfg.static_dir / "master_grid.tif", bbox_wgs84=cfg.region.bbox)
                if (cfg.static_dir / "master_grid.tif").exists()
                else MasterGrid.from_config(cfg)
            )
            static_arr = np.load(compiled_dir / "static_1km.npy")
            water = static_arr[static_names.index("water_mask_1km")] > 0
            folds = np.load(compiled_dir / "spatial_folds.npy")
            valid_land = (~water) & (folds >= 0)
            dyn_mm = np.memmap(
                compiled_dir / "dynamic_base.dat", dtype=np.float32, mode="r", shape=(t_len, len(dyn_names), h, w)
            )
        else:
            grid = MasterGrid.from_config(cfg)
            _, date_strs = _study_date_series(cfg)
            valid_land = np.ones((grid.height, grid.width), dtype=bool)
            folds = np.zeros((grid.height, grid.width), dtype=np.int8)
            dyn_names = []
            dyn_mm = None

        tracker.stage(2, "Aligning ground observations (nearest vs window_mean)", total=2)
        tracker.update(0, total=2, item="nearest", force=True)
        df_near = load_aligned_ground_obs(
            cfg,
            grid,
            date_strs,
            valid_land,
            folds,
            dyn_names,
            dyn_mm,
            networks=PRIMARY_POINT_NETWORKS,
            excluded_networks=EXCLUDED_POINT_NETWORKS,
            target_utc_time=target_utc,
            overpass_window_utc=win_utc,  # type: ignore[arg-type]
            policy="nearest",
            nearest_max_offset_min=90,
        )
        tracker.update(1, total=2, item="window_mean", force=True)
        df_win = load_aligned_ground_obs(
            cfg,
            grid,
            date_strs,
            valid_land,
            folds,
            dyn_names,
            dyn_mm,
            networks=PRIMARY_POINT_NETWORKS,
            excluded_networks=EXCLUDED_POINT_NETWORKS,
            target_utc_time=target_utc,
            overpass_window_utc=win_utc,  # type: ignore[arg-type]
            policy="window_mean",
            nearest_max_offset_min=90,
        )
        tracker.update(2, total=2, item="window_mean", force=True)
        if dyn_mm is not None:
            del dyn_mm

        tracker.stage(3, "Writing timestamp audit JSON & Markdown reports")
        report: dict[str, Any] = {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "region": cfg.region.name,
            "start_date": cfg.time.start_date,
            "end_date": cfg.time.end_date,
            "primary_networks": PRIMARY_POINT_NETWORKS,
            "excluded_networks": EXCLUDED_POINT_NETWORKS,
            "smap_timestamps": smap,
            "policies": {
                "nearest": _policy_metrics(df_near),
                "window_mean": _policy_metrics(df_win),
            },
            "comparison": _compare_policies(df_near, df_win),
        }

        out_json = output_json or (cfg.outputs_root / "downscale" / "timestamp_audit.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out_json, report)

        out_md = out_json.with_suffix(".md")
        tmp_md = out_md.with_name(out_md.name + ".tmp")
        tmp_md.write_text(_render_markdown(report), encoding="utf-8")
        os.replace(tmp_md, out_md)
        tracker.finish("Timestamp audit complete")

    print(
        f"SMAP L4 Audit: files={smap['n_files']}, bands={smap['total_bands']}, "
        f"utc_counts={smap['utc_time_counts']}, missing_days={smap['missing_days_count']}, "
        f"multi_frame_days={smap['multi_frame_days_count']}"
    )
    print(f"Verified target={target_utc} UTC | window={win_utc[0]}..{win_utc[1]} UTC")
    for pol_name in ("nearest", "window_mean"):
        pooled = report["policies"][pol_name]["pooled"]
        off = pooled["time_offset_min"]
        print(
            f"  Policy {pol_name:<11s}: pixel_days={pooled['pixel_days']:,}, station_days={pooled['station_days']:,}, "
            f"offset P5/P50/P95=({off['p5']}, {off['p50']}, {off['p95']}) min"
        )
    print(f"Saved audit reports -> {out_json} and {out_md}")
    return report
