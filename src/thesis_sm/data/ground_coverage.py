"""Ground station coverage audit and bounding-box / date-range planner."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml

from thesis_sm.config import PipelineConfig, RegionConfig, TimeConfig
from thesis_sm.grid import (
    MasterGrid,
    SMAP_EASE2_M09_DX,
    SMAP_EASE2_M09_DY,
    SMAP_EASE2_M09_NCOLS,
    SMAP_EASE2_M09_NROWS,
    SMAP_EASE2_M09_X0,
    SMAP_EASE2_M09_Y0,
    smap_9km_grid_edges,
    snap_bbox_to_smap_9km,
)

NORTHERN_OK_REF_BBOX: tuple[float, float, float, float] = (-98.8, 35.8, -95.7, 37.3)
NORTHERN_OK_GRID_PIXELS: int = 167 * 278  # 46,426 1 km pixels

DEFAULT_CANDIDATE_BBOXES: dict[str, tuple[float, float, float, float]] = {
    "northern_ok_ref": (-98.8, 35.8, -95.7, 37.3),
    "oklahoma_ext": (-100.5, 33.7, -94.5, 37.1),
    "north_texas": (-102.5, 32.0, -96.0, 35.0),
    "txson": (-99.2, 30.0, -98.2, 30.8),
}

CATALOG_SCHEMA: dict[str, pl.DataType] = {
    "network": pl.String,
    "station_id": pl.String,
    "latitude": pl.Float64,
    "longitude": pl.Float64,
    "sensor": pl.String,
    "first_date": pl.Date,
    "last_date": pl.Date,
    "n_valid_days": pl.Int64,
    "years_active": pl.List(pl.Int32),
    "yearly_obs": pl.List(pl.Struct({"year": pl.Int32, "n_days": pl.Int64})),
}


def _empty_catalog() -> pl.DataFrame:
    return pl.DataFrame(schema=CATALOG_SCHEMA)


def _ts_to_date_expr(dtype: pl.DataType, col_name: str = "timestamp") -> pl.Expr:
    if isinstance(dtype, pl.Date):
        return pl.col(col_name)
    if isinstance(dtype, pl.Datetime):
        return pl.col(col_name).dt.date()
    return pl.col(col_name).cast(pl.String).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False)


def _aggregate_daily_to_catalog(daily_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Aggregate deduplicated (network, station_id, date) rows into per-station catalog."""
    station_meta = (
        daily_lf.group_by(["network", "station_id"])
        .agg(
            [
                pl.col("latitude").median().cast(pl.Float64).alias("latitude"),
                pl.col("longitude").median().cast(pl.Float64).alias("longitude"),
                pl.col("sensor")
                .drop_nulls()
                .filter(pl.col("sensor") != "")
                .first()
                .fill_null("unknown")
                .alias("sensor"),
                pl.col("obs_date").min().alias("first_date"),
                pl.col("obs_date").max().alias("last_date"),
                pl.col("obs_date").n_unique().cast(pl.Int64).alias("n_valid_days"),
            ]
        )
    )

    yearly = (
        daily_lf.with_columns(pl.col("obs_date").dt.year().cast(pl.Int32).alias("year"))
        .group_by(["network", "station_id", "year"])
        .agg(pl.col("obs_date").n_unique().cast(pl.Int64).alias("n_days"))
        .sort(["network", "station_id", "year"])
        .group_by(["network", "station_id"])
        .agg(
            [
                pl.col("year").alias("years_active"),
                pl.struct(["year", "n_days"]).alias("yearly_obs"),
            ]
        )
    )

    return station_meta.join(yearly, on=["network", "station_id"], how="left").select(list(CATALOG_SCHEMA.keys()))


def _scan_ismn_catalog(path: Path, excluded: set[str]) -> pl.LazyFrame | None:
    if not path.exists():
        return None
    schema = pl.scan_parquet(path).collect_schema()
    names = set(schema.names())

    station_col = "station" if "station" in names else "station_id"
    val_col = "value" if "value" in names else "soil_moisture"

    select_cols = [
        "network",
        station_col,
        "latitude",
        "longitude",
        "timestamp",
        val_col,
    ]
    for opt in ("sensor", "depth_from_m", "depth_to_m", "variable_code", "ismn_flag"):
        if opt in names:
            select_cols.append(opt)

    lf = pl.scan_parquet(path).select(select_cols)

    filters: list[pl.Expr] = [
        pl.col("network").is_not_null(),
        pl.col(station_col).is_not_null(),
        pl.col("latitude").is_between(-90.0, 90.0),
        pl.col("longitude").is_between(-180.0, 180.0),
        pl.col(val_col).cast(pl.Float64).is_between(0.0, 1.0),
    ]
    if excluded:
        filters.append(~pl.col("network").cast(pl.String).str.strip_chars().is_in(list(excluded)))
    if "variable_code" in names:
        filters.append(pl.col("variable_code").cast(pl.String).str.to_lowercase().str.strip_chars() == "sm")
    if "ismn_flag" in names:
        filters.append(pl.col("ismn_flag").cast(pl.String).str.strip_chars() == "G")
    if "depth_to_m" in names:
        filters.append(pl.col("depth_to_m").cast(pl.Float64) <= 0.15)
    if "depth_from_m" in names:
        filters.append(pl.col("depth_from_m").cast(pl.Float64) >= 0.0)

    sensor_expr = (
        pl.col("sensor").cast(pl.String).str.strip_chars()
        if "sensor" in names
        else pl.lit("ISMN").cast(pl.String)
    )

    daily = (
        lf.filter(pl.all_horizontal(filters))
        .with_columns(
            [
                pl.col("network").cast(pl.String).str.strip_chars().alias("network"),
                pl.col(station_col).cast(pl.String).str.strip_chars().alias("station_id"),
                pl.col("latitude").cast(pl.Float64),
                pl.col("longitude").cast(pl.Float64),
                sensor_expr.alias("sensor"),
                _ts_to_date_expr(schema["timestamp"], "timestamp").alias("obs_date"),
            ]
        )
        .filter(pl.col("obs_date").is_not_null())
        .select(["network", "station_id", "latitude", "longitude", "sensor", "obs_date"])
        .unique(subset=["network", "station_id", "obs_date"])
    )
    return _aggregate_daily_to_catalog(daily)


def _scan_ok_mesonet_catalog(path: Path, excluded: set[str]) -> pl.LazyFrame | None:
    if not path.exists() or "Mesonet" in excluded:
        return None
    schema = pl.scan_parquet(path).collect_schema()
    names = set(schema.names())

    cols = ["DATE", "STID", "NLAT", "ELON", "VWC_05"]
    if "SM_QA_PASS_05" in names:
        cols.append("SM_QA_PASS_05")

    lf = pl.scan_parquet(path).select(cols)
    filters: list[pl.Expr] = [
        pl.col("STID").is_not_null(),
        pl.col("NLAT").is_between(-90.0, 90.0),
        pl.col("ELON").is_between(-180.0, 180.0),
        pl.col("VWC_05").cast(pl.Float64).is_between(0.0, 1.0),
    ]
    if "SM_QA_PASS_05" in names:
        filters.append(pl.col("SM_QA_PASS_05") == True)  # noqa: E712

    daily = (
        lf.filter(pl.all_horizontal(filters))
        .with_columns(
            [
                pl.lit("Mesonet").cast(pl.String).alias("network"),
                pl.col("STID").cast(pl.String).str.strip_chars().alias("station_id"),
                pl.col("NLAT").cast(pl.Float64).alias("latitude"),
                pl.col("ELON").cast(pl.Float64).alias("longitude"),
                pl.lit("CSI-229L").cast(pl.String).alias("sensor"),
                _ts_to_date_expr(schema["DATE"], "DATE").alias("obs_date"),
            ]
        )
        .filter(pl.col("obs_date").is_not_null())
        .select(["network", "station_id", "latitude", "longitude", "sensor", "obs_date"])
        .unique(subset=["network", "station_id", "obs_date"])
    )
    return _aggregate_daily_to_catalog(daily)


def _scan_standardized_catalog(path: Path, excluded: set[str]) -> pl.LazyFrame | None:
    if not path.exists():
        return None
    schema = pl.scan_parquet(path).collect_schema()
    names = set(schema.names())

    cols = ["network", "station_id", "latitude", "longitude", "timestamp", "soil_moisture"]
    for opt in ("sensor", "qa_pass"):
        if opt in names:
            cols.append(opt)

    lf = pl.scan_parquet(path).select(cols)
    filters: list[pl.Expr] = [
        pl.col("network").is_not_null(),
        pl.col("station_id").is_not_null(),
        pl.col("latitude").is_between(-90.0, 90.0),
        pl.col("longitude").is_between(-180.0, 180.0),
        pl.col("soil_moisture").cast(pl.Float64).is_between(0.0, 1.0),
    ]
    if excluded:
        filters.append(~pl.col("network").cast(pl.String).str.strip_chars().is_in(list(excluded)))
    if "qa_pass" in names:
        filters.append(pl.col("qa_pass") == True)  # noqa: E712

    sensor_expr = (
        pl.col("sensor").cast(pl.String).str.strip_chars()
        if "sensor" in names
        else pl.lit("unknown").cast(pl.String)
    )

    daily = (
        lf.filter(pl.all_horizontal(filters))
        .with_columns(
            [
                pl.col("network").cast(pl.String).str.strip_chars().alias("network"),
                pl.col("station_id").cast(pl.String).str.strip_chars().alias("station_id"),
                pl.col("latitude").cast(pl.Float64),
                pl.col("longitude").cast(pl.Float64),
                sensor_expr.alias("sensor"),
                _ts_to_date_expr(schema["timestamp"], "timestamp").alias("obs_date"),
            ]
        )
        .filter(pl.col("obs_date").is_not_null())
        .select(["network", "station_id", "latitude", "longitude", "sensor", "obs_date"])
        .unique(subset=["network", "station_id", "obs_date"])
    )
    return _aggregate_daily_to_catalog(daily)


def _scan_texmesonet_metadata_fallback(path: Path, excluded: set[str]) -> pl.DataFrame | None:
    """Load station coordinates from texmesonet_stations.parquet for stations not yet scraped."""
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    names = set(df.columns)
    required = {"network", "station_id", "latitude", "longitude"}
    if not required.issubset(names):
        return None
    sensor_expr = (
        pl.col("sensor").cast(pl.String).str.strip_chars().fill_null("unknown")
        if "sensor" in names
        else pl.lit("unknown").cast(pl.String)
    )
    out = (
        df.filter(
            pl.col("network").is_not_null()
            & pl.col("station_id").is_not_null()
            & pl.col("latitude").cast(pl.Float64).is_between(-90.0, 90.0)
            & pl.col("longitude").cast(pl.Float64).is_between(-180.0, 180.0)
        )
        .with_columns(
            [
                pl.col("network").cast(pl.String).str.strip_chars().alias("network"),
                pl.col("station_id").cast(pl.String).str.strip_chars().alias("station_id"),
                pl.col("latitude").cast(pl.Float64),
                pl.col("longitude").cast(pl.Float64),
                sensor_expr.alias("sensor"),
                pl.lit(None, dtype=pl.Date).alias("first_date"),
                pl.lit(None, dtype=pl.Date).alias("last_date"),
                pl.lit(0, dtype=pl.Int64).alias("n_valid_days"),
                pl.lit([], dtype=pl.List(pl.Int32)).alias("years_active"),
                pl.lit([], dtype=pl.List(pl.Struct({"year": pl.Int32, "n_days": pl.Int64}))).alias("yearly_obs"),
            ]
        )
        .filter(~pl.col("network").is_in(list(excluded)) if excluded else pl.lit(True))
        .unique(subset=["network", "station_id"])
        .select(list(CATALOG_SCHEMA.keys()))
    )
    return out if out.height > 0 else None


def load_shared_ground_catalog(
    ismn_parquet: Path | None = None,
    ok_mesonet_parquet: Path | None = None,
    texmesonet_parquet: Path | None = None,
    excluded_networks: Sequence[str] = ("PBO_H2O", "COSMOS"),
    texmesonet_stations_parquet: Path | None = None,
) -> pl.DataFrame:
    """Lazily scan available ground Parquets and aggregate per-(network, station_id) coverage."""
    excluded = {str(n).strip() for n in excluded_networks if str(n).strip()}
    frames: list[pl.DataFrame] = []

    for lf in (
        _scan_ismn_catalog(Path(ismn_parquet), excluded) if ismn_parquet is not None else None,
        _scan_ok_mesonet_catalog(Path(ok_mesonet_parquet), excluded) if ok_mesonet_parquet is not None else None,
        _scan_standardized_catalog(Path(texmesonet_parquet), excluded) if texmesonet_parquet is not None else None,
    ):
        if lf is not None:
            df = lf.collect()
            if df.height > 0:
                frames.append(df)

    if texmesonet_stations_parquet is not None:
        meta_df = _scan_texmesonet_metadata_fallback(Path(texmesonet_stations_parquet), excluded)
        if meta_df is not None:
            if frames:
                existing_keys = pl.concat(frames, how="vertical").select(["network", "station_id"]).unique()
                meta_df = meta_df.join(existing_keys, on=["network", "station_id"], how="anti")
            if meta_df.height > 0:
                frames.append(meta_df)

    if not frames:
        return _empty_catalog()

    combined = pl.concat(frames, how="vertical")
    return combined.sort(["network", "station_id"])


def _bbox_overlap_pct(
    bbox: tuple[float, float, float, float],
    ref_bbox: tuple[float, float, float, float],
) -> tuple[float, float]:
    w1, s1, e1, n1 = bbox
    w2, s2, e2, n2 = ref_bbox
    iw = max(0.0, min(e1, e2) - max(w1, w2))
    ih = max(0.0, min(n1, n2) - max(s1, s2))
    inter_area = iw * ih
    cand_area = max(1e-12, (e1 - w1) * (n1 - s1))
    ref_area = max(1e-12, (e2 - w2) * (n2 - s2))
    return (100.0 * inter_area / cand_area, 100.0 * inter_area / ref_area)


def _build_master_grid_for_bbox(
    bbox: tuple[float, float, float, float],
    snap_to_smap_9km: bool = True,
) -> MasterGrid:
    reg = RegionConfig(name="candidate", bbox=bbox, snap_to_smap_9km=snap_to_smap_9km)
    cfg = PipelineConfig(
        region=reg,
        time=TimeConfig(start_date="2020-01-01", end_date="2020-01-02"),
    )
    return MasterGrid.from_config(cfg)


def evaluate_candidate_bbox(
    catalog: pl.DataFrame,
    bbox: tuple[float, float, float, float],
    block_size_km: int = 40,
    ref_bbox: tuple[float, float, float, float] = NORTHERN_OK_REF_BBOX,
    snap_to_smap_9km: bool = True,
) -> dict[str, Any]:
    """Compute grid dimensions, station counts, 40 km CV block count, and GEE multiplier for a bbox."""
    raw_bbox = tuple(float(x) for x in bbox)
    smap_info = smap_9km_grid_edges(raw_bbox)  # type: ignore[arg-type]
    eff_bbox = smap_info["snapped_bbox"] if snap_to_smap_9km else raw_bbox
    west, south, east, north = eff_bbox
    grid = _build_master_grid_for_bbox(eff_bbox, snap_to_smap_9km=snap_to_smap_9km)
    h, w = grid.height, grid.width
    gee_area_multiplier = (h * w) / float(NORTHERN_OK_GRID_PIXELS)
    overlap_cand_pct, overlap_ref_pct = _bbox_overlap_pct((west, south, east, north), ref_bbox)

    in_box = catalog.filter(
        pl.col("longitude").is_between(west, east) & pl.col("latitude").is_between(south, north)
    )

    stations_by_network: dict[str, int] = {}
    yearly_station_days: dict[int, int] = {}
    n_populated_blocks = 0
    total_grid_blocks = int(((h + block_size_km - 1) // block_size_km) * ((w + block_size_km - 1) // block_size_km))
    warnings: list[str] = []

    if in_box.height > 0:
        lons = in_box["longitude"].to_numpy()
        lats = in_box["latitude"].to_numpy()
        rows, cols = grid.lonlat_to_rowcol(lons, lats)
        inside_grid = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        in_box = in_box.filter(pl.Series(inside_grid))
        rows = rows[inside_grid]
        cols = cols[inside_grid]

        if in_box.height > 0:
            block_stride = max(100, (w // block_size_km) + 1)
            block_ids = (rows // block_size_km) * block_stride + (cols // block_size_km)
            n_populated_blocks = int(len(np.unique(block_ids)))

            net_counts = (
                in_box.group_by("network")
                .len()
                .sort("network")
                .iter_rows(named=True)
            )
            stations_by_network = {str(r["network"]): int(r["len"]) for r in net_counts}

            yr_acc: dict[int, int] = defaultdict(int)
            for ylist in in_box["yearly_obs"].to_list():
                if ylist:
                    for item in ylist:
                        yr_acc[int(item["year"])] += int(item["n_days"])
            yearly_station_days = dict(sorted(yr_acc.items()))

    n_stations = int(in_box.height)
    if n_stations == 0:
        warnings.append("No valid stations inside bounding box.")
    elif n_populated_blocks < 10:
        warnings.append(
            f"Only {n_populated_blocks} populated {block_size_km}km spatial CV blocks (< 10 recommended for 5-fold CV)."
        )

    active_years = [yr for yr, cnt in yearly_station_days.items() if cnt > 0]
    if active_years:
        first_date = in_box["first_date"].min()
        last_date = in_box["last_date"].max()
        rec_start = str(first_date) if first_date is not None else f"{min(active_years)}-01-01"
        rec_end = str(last_date) if last_date is not None else f"{max(active_years)}-12-31"
    else:
        rec_start = None
        rec_end = None

    return {
        "raw_bbox": raw_bbox,
        "bbox": (west, south, east, north),
        "snap_to_smap_9km": bool(snap_to_smap_9km),
        "smap_9km_cells": (int(smap_info["n_rows"]), int(smap_info["n_cols"])),
        "crs": grid.crs,
        "grid_shape": (h, w),
        "grid_pixels": int(h * w),
        "gee_area_multiplier": round(gee_area_multiplier, 3),
        "n_stations": n_stations,
        "stations_by_network": stations_by_network,
        "n_populated_blocks": n_populated_blocks,
        "total_grid_blocks": total_grid_blocks,
        "block_size_km": int(block_size_km),
        "overlap_pct": round(overlap_cand_pct, 2),
        "overlap_ref_pct": round(overlap_ref_pct, 2),
        "yearly_station_days": yearly_station_days,
        "recommended_start_date": rec_start,
        "recommended_end_date": rec_end,
        "warnings": warnings,
    }


def render_coverage_report(
    catalog: pl.DataFrame,
    candidate_bboxes: dict[str, tuple[float, float, float, float]],
    out_dir: Path,
    *,
    block_size_km: int = 40,
    ref_bbox: tuple[float, float, float, float] = NORTHERN_OK_REF_BBOX,
    snap_to_smap_9km: bool = True,
) -> tuple[Path, Path]:
    """Write ground_coverage_summary.md, station_map.png, and interactive station_map.html."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    evaluations = {
        name: evaluate_candidate_bbox(
            catalog,
            bbox,
            block_size_km=block_size_km,
            ref_bbox=ref_bbox,
            snap_to_smap_9km=snap_to_smap_9km,
        )
        for name, bbox in candidate_bboxes.items()
    }

    lines: list[str] = [
        "# Ground Station Coverage Audit & BBox Sizing Report",
        "",
        f"Total compiled 5 cm stations (after excluding `PBO_H2O`, `COSMOS`): **{catalog.height}**",
        "",
        "## 1. Network Summary",
        "",
        "| Network | Stations | First Date | Last Date | Total Valid Station-Days |",
        "| :--- | ---: | :--- | :--- | ---: |",
    ]

    if catalog.height > 0:
        net_summary = (
            catalog.group_by("network")
            .agg(
                [
                    pl.len().alias("n_stations"),
                    pl.col("first_date").min().alias("first_date"),
                    pl.col("last_date").max().alias("last_date"),
                    pl.col("n_valid_days").sum().alias("total_valid_days"),
                ]
            )
            .sort("network")
        )
        for row in net_summary.iter_rows(named=True):
            lines.append(
                f"| {row['network']} | {row['n_stations']} | {row['first_date']} | "
                f"{row['last_date']} | {row['total_valid_days']:,} |"
            )
    else:
        lines.append("| *(none)* | 0 | - | - | 0 |")

    lines.extend(
        [
            "",
            "## 2. Candidate Bounding Boxes (Snapped Outward to SMAP 9 km `EPSG:6933` Edges)"
            if snap_to_smap_9km
            else "## 2. Candidate Bounding Boxes",
            "",
            "| Candidate | Snapped BBox `[W, S, E, N]` | SMAP 9 km (`R×C`) | CRS | Grid `(H, W)` | GEE Area vs N.OK | Stations | 40 km Blocks | Overlap (Cand / N.OK) | Active Span | Warnings |",
            "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )

    for name, ev in evaluations.items():
        h, w = ev["grid_shape"]
        sr, sc = ev["smap_9km_cells"]
        bbox_str = "[" + ", ".join(f"{v:.4f}" for v in ev["bbox"]) + "]"
        span = (
            f"{ev['recommended_start_date']} .. {ev['recommended_end_date']}"
            if ev["recommended_start_date"]
            else "none"
        )
        warn_str = "; ".join(ev["warnings"]) if ev["warnings"] else "OK"
        lines.append(
            f"| `{name}` | `{bbox_str}` | `{sr}x{sc}` | `{ev['crs']}` | `{h}x{w}` | "
            f"{ev['gee_area_multiplier']:.2f}x | {ev['n_stations']} | "
            f"{ev['n_populated_blocks']} | {ev['overlap_pct']:.1f}% / {ev['overlap_ref_pct']:.1f}% | "
            f"{span} | {warn_str} |"
        )

    lines.extend(
        [
            "",
            "> **Zero-Duplicate-EECU Options for Candidates Overlapping Northern OK (`35.8–37.3°N`):**",
            "> 1. Export only the non-overlapping sub-box (e.g., Southern/Central OK `33.7–35.8°N`, 0% overlap with Northern OK).",
            "> 2. Or set `gee.reuse_raw_dirs` to include `Data/Oklahoma/Raw_Satellite` and mosaic existing Northern OK raw tiles with `tile_mosaic_raw_tifs`.",
            "",
            "## 3. Per-Candidate Network & Yearly Station-Day Breakdown",
            "",
        ]
    )
    for name, ev in evaluations.items():
        lines.append(f"### `{name}`")
        if ev["stations_by_network"]:
            net_str = ", ".join(f"{k}: {v}" for k, v in ev["stations_by_network"].items())
        else:
            net_str = "none"
        lines.append(f"- **Networks:** {net_str}")
        if ev["yearly_station_days"]:
            lines.append("")
            lines.append("| Year | Active Station-Days |")
            lines.append("| ---: | ---: |")
            for yr, cnt in ev["yearly_station_days"].items():
                lines.append(f"| {yr} | {cnt:,} |")
        else:
            lines.append("- **Yearly station-days:** none")
        lines.append("")

    summary_path = out_dir / "ground_coverage_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    snapped_candidates = {name: ev["bbox"] for name, ev in evaluations.items()}
    map_path = out_dir / "station_map.png"
    _plot_station_map(catalog, snapped_candidates, ref_bbox, map_path)

    html_path = out_dir / "station_map.html"
    _render_interactive_station_map(catalog, evaluations, ref_bbox, html_path)
    return summary_path, map_path


def _load_us_states(
    bbox: tuple[float, float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Load simplified US state boundary rings from bundled us_states.json."""
    states_path = Path(__file__).with_name("us_states.json")
    if not states_path.exists():
        return []
    raw = json.loads(states_path.read_text(encoding="utf-8"))
    if bbox is None:
        return raw
    bw, bs, be, bn = bbox
    filtered: list[dict[str, Any]] = []
    for st in raw:
        rings = st.get("rings") or []
        xs = [pt[0] for ring in rings for pt in ring]
        ys = [pt[1] for ring in rings for pt in ring]
        if not xs or not ys:
            continue
        if max(xs) >= bw and min(xs) <= be and max(ys) >= bs and min(ys) <= bn:
            filtered.append(st)
    return filtered


def _load_config_bboxes(configs_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load region bounding boxes saved in configs/*.yaml."""
    if configs_dir is None:
        cwd_cfg = Path.cwd() / "configs"
        repo_cfg = Path(__file__).resolve().parents[3] / "configs"
        configs_dir = cwd_cfg if cwd_cfg.is_dir() else repo_cfg
    if not configs_dir.is_dir():
        return []
    boxes: list[dict[str, Any]] = []
    for path in sorted(configs_dir.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        region = data.get("region")
        if not isinstance(region, dict):
            continue
        raw = region.get("bbox")
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            continue
        try:
            rb = [round(float(x), 6) for x in raw]
        except (TypeError, ValueError):
            continue
        if rb[0] >= rb[2] or rb[1] >= rb[3]:
            continue
        snap_flag = bool(region.get("snap_to_smap_9km", True))
        if snap_flag:
            snapped = snap_bbox_to_smap_9km((rb[0], rb[1], rb[2], rb[3]))
            sb = [round(float(x), 6) for x in snapped]
        else:
            sb = list(rb)
        boxes.append(
            {
                "file": path.name,
                "name": str(region.get("name") or path.stem),
                "raw_bbox": rb,
                "bbox": sb,
            }
        )
    return boxes


def _render_interactive_station_map(
    catalog: pl.DataFrame,
    evaluations: dict[str, dict[str, Any]],
    ref_bbox: tuple[float, float, float, float],
    out_path: Path,
) -> Path:
    """Write a standalone interactive Leaflet HTML map with ground stations, SMAP 9 km grid, and live bbox snapper."""
    stations_payload: list[dict[str, Any]] = []
    if catalog.height > 0:
        for row in catalog.iter_rows(named=True):
            stations_payload.append(
                {
                    "net": str(row["network"]),
                    "id": str(row["station_id"]),
                    "lat": round(float(row["latitude"]), 6),
                    "lon": round(float(row["longitude"]), 6),
                    "sensor": str(row["sensor"] or "unknown"),
                    "first": str(row["first_date"]) if row["first_date"] is not None else None,
                    "last": str(row["last_date"]) if row["last_date"] is not None else None,
                    "days": int(row["n_valid_days"] or 0),
                }
            )

    candidates_payload: list[dict[str, Any]] = []
    all_lons: list[float] = [ref_bbox[0], ref_bbox[2]]
    all_lats: list[float] = [ref_bbox[1], ref_bbox[3]]
    for name, ev in evaluations.items():
        b = ev["bbox"]
        rb = ev.get("raw_bbox", b)
        all_lons.extend([b[0], b[2]])
        all_lats.extend([b[1], b[3]])
        candidates_payload.append(
            {
                "name": name,
                "raw_bbox": [round(float(x), 6) for x in rb],
                "bbox": [round(float(x), 6) for x in b],
                "smap_cells": list(ev.get("smap_9km_cells", (0, 0))),
                "grid_shape": list(ev["grid_shape"]),
                "gee_mult": float(ev["gee_area_multiplier"]),
                "n_stations": int(ev["n_stations"]),
                "blocks": int(ev["n_populated_blocks"]),
                "overlap_pct": float(ev["overlap_pct"]),
                "networks": ev["stations_by_network"],
                "span": (
                    f"{ev['recommended_start_date']} .. {ev['recommended_end_date']}"
                    if ev["recommended_start_date"]
                    else "none"
                ),
            }
        )

    if stations_payload:
        s_lons = [s["lon"] for s in stations_payload]
        s_lats = [s["lat"] for s in stations_payload]
        # Bound grid overlay reasonably around stations + candidates (cap span to keep SVG snappy)
        grid_w = max(-130.0, min(min(all_lons), float(np.percentile(s_lons, 1))) - 0.5)
        grid_e = min(-65.0, max(max(all_lons), float(np.percentile(s_lons, 99))) + 0.5)
        grid_s = max(20.0, min(min(all_lats), float(np.percentile(s_lats, 1))) - 0.5)
        grid_n = min(55.0, max(max(all_lats), float(np.percentile(s_lats, 99))) + 0.5)
    else:
        grid_w, grid_s, grid_e, grid_n = min(all_lons) - 0.5, min(all_lats) - 0.5, max(all_lons) + 0.5, max(all_lats) + 0.5

    if grid_w >= grid_e or grid_s >= grid_n:
        grid_w, grid_s, grid_e, grid_n = (-104.0, 29.0, -93.5, 38.0)

    smap_grid = smap_9km_grid_edges((grid_w, grid_s, grid_e, grid_n))
    states_payload = _load_us_states((grid_w - 4.0, grid_s - 4.0, grid_e + 4.0, grid_n + 4.0))
    config_boxes_payload = _load_config_bboxes()
    payload = {
        "stations": stations_payload,
        "candidates": candidates_payload,
        "config_boxes": config_boxes_payload,
        "states": states_payload,
        "ref_bbox": [round(float(x), 6) for x in ref_bbox],
        "smap_grid": {
            "lon_edges": [round(x, 6) for x in smap_grid["lon_edges"]],
            "lat_edges": [round(y, 6) for y in smap_grid["lat_edges"]],
        },
        "smap_const": {
            "x0": SMAP_EASE2_M09_X0,
            "y0": SMAP_EASE2_M09_Y0,
            "dx": SMAP_EASE2_M09_DX,
            "dy": SMAP_EASE2_M09_DY,
            "ncols": SMAP_EASE2_M09_NCOLS,
            "nrows": SMAP_EASE2_M09_NROWS,
            "nok_pixels": NORTHERN_OK_GRID_PIXELS,
        },
    }
    data_json = json.dumps(payload, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Thesis_SM — Offline Ground Stations &amp; SMAP 9 km BBox Planner</title>
<style>
  html, body {{ height: 100%; margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0b1120; }}
  #app {{ display: flex; height: 100%; width: 100%; }}
  #map-wrap {{ position: relative; flex: 1 1 auto; height: 100%; overflow: hidden; background: #0f172a; }}
  #map-canvas {{ display: block; width: 100%; height: 100%; cursor: default; }}
  #map-canvas.draw-mode {{ cursor: crosshair; }}
  #tooltip {{
    position: absolute; pointer-events: none; display: none; z-index: 10;
    background: rgba(17, 24, 39, 0.95); color: #f9fafb; border: 1px solid #4b5563;
    border-radius: 6px; padding: 6px 9px; font-size: 12px; line-height: 1.35;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.45); max-width: 280px;
  }}
  #coords-hud {{
    position: absolute; left: 12px; bottom: 10px; pointer-events: none;
    background: rgba(15, 23, 42, 0.85); color: #94a3b8; border: 1px solid #334155;
    border-radius: 5px; padding: 3px 8px; font-family: monospace; font-size: 11px;
  }}
  #panel {{
    width: 340px; max-width: 40vw; height: 100%; overflow-y: auto;
    background: #111827; color: #e5e7eb; padding: 14px 16px; box-sizing: border-box;
    border-left: 1px solid #374151; font-size: 13px;
  }}
  h2 {{ margin: 0 0 6px; font-size: 16px; color: #f9fafb; }}
  h3 {{ margin: 14px 0 6px; font-size: 13px; color: #93c5fd; text-transform: uppercase; letter-spacing: 0.04em; }}
  .muted {{ color: #9ca3af; font-size: 12px; }}
  .btn {{
    display: inline-block; padding: 6px 10px; margin: 4px 4px 4px 0; border-radius: 6px;
    border: 1px solid #4b5563; background: #1f2937; color: #f9fafb; cursor: pointer; font-size: 12px;
  }}
  .btn:hover {{ background: #374151; }}
  .btn.active {{ background: #2563eb; border-color: #3b82f6; }}
  .card {{ background: #1f2937; border: 1px solid #374151; border-radius: 8px; padding: 10px; margin-top: 8px; }}
  code {{ background: #0f172a; color: #38bdf8; padding: 2px 5px; border-radius: 4px; font-size: 12px; word-break: break-all; }}
  input[type="text"] {{
    width: 100%; box-sizing: border-box; padding: 6px 8px; border-radius: 6px;
    border: 1px solid #4b5563; background: #0f172a; color: #f9fafb; font-family: monospace; font-size: 12px;
  }}
  .legend-row {{ display: flex; align-items: center; justify-content: space-between; margin: 4px 0; font-size: 12px; }}
  .legend-row label {{ display: flex; align-items: center; cursor: pointer; gap: 6px; }}
  .swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; border: 1px solid #fff; }}
</style>
</head>
<body>
<div id="app">
  <div id="map-wrap">
    <canvas id="map-canvas"></canvas>
    <div id="tooltip"></div>
    <div id="coords-hud">Offline Canvas • SMAP 9 km Grid (EPSG:6933)</div>
  </div>
  <div id="panel">
    <h2>Ground Stations &amp; SMAP 9 km Planner</h2>
    <div class="muted">100% offline view (no map tiles required). Click <b>Draw BBox</b> (or hold <b>Shift + Drag</b>) to draw any rectangle; it snaps <b>outward</b> on all 4 sides to exact SMAP L4 9 km (<code>EPSG:6933</code>) pixel edges.</div>
    <div style="margin-top:8px;">
      <button id="btn-draw" class="btn">Draw BBox</button>
      <button id="btn-clear" class="btn">Clear Custom</button>
      <button id="btn-fit" class="btn">Fit All</button>
    </div>

    <h3>Manual BBox (W, S, E, N)</h3>
    <div style="display:flex; gap:6px;">
      <input id="manual-bbox" type="text" placeholder="-100.5, 31.5, -95.5, 34.5" />
      <button id="btn-snap-manual" class="btn" style="margin:0; white-space:nowrap;">Snap</button>
    </div>

    <h3>Custom Snapped Selection</h3>
    <div id="custom-info" class="card muted">No custom box drawn yet.</div>

    <h3>Layers &amp; Networks</h3>
    <div id="net-legend" class="card"></div>

    <h3>Saved Config BBoxes (configs/)</h3>
    <div id="config-list"></div>

    <h3>Candidate BBoxes</h3>
    <div id="cand-list"></div>
  </div>
</div>

<script>
const DATA = {data_json};
const C = DATA.smap_const;

// Exact WGS84 <-> NSIDC EASE-Grid 2.0 Global (EPSG:6933) cylindrical equal-area math
const WGS84_A = 6378137.0;
const WGS84_F = 1.0 / 298.257223563;
const WGS84_E2 = 2.0 * WGS84_F - WGS84_F * WGS84_F;
const WGS84_E = Math.sqrt(WGS84_E2);
const LAT_TS = 30.0 * Math.PI / 180.0;
const K0 = Math.cos(LAT_TS) / Math.sqrt(1.0 - WGS84_E2 * Math.sin(LAT_TS) * Math.sin(LAT_TS));
function qOfPhi(phi) {{
  const s = Math.sin(phi);
  const es = WGS84_E * s;
  return (1.0 - WGS84_E2) * (s / (1.0 - es * es) - (1.0 / (2.0 * WGS84_E)) * Math.log((1.0 - es) / (1.0 + es)));
}}
const Q_POLE = qOfPhi(Math.PI / 2.0);
function wgs84ToEase2(lonDeg, latDeg) {{
  const lam = lonDeg * Math.PI / 180.0;
  const phi = Math.max(-85.0, Math.min(85.0, latDeg)) * Math.PI / 180.0;
  return [WGS84_A * K0 * lam, (WGS84_A * qOfPhi(phi)) / (2.0 * K0)];
}}
function ease2ToWgs84(x, y) {{
  const lonDeg = (x / (WGS84_A * K0)) * 180.0 / Math.PI;
  const q = (2.0 * K0 * y) / WGS84_A;
  let phi = Math.asin(Math.max(-1.0, Math.min(1.0, q / Q_POLE)));
  for (let i = 0; i < 6; i++) {{
    const s = Math.sin(phi), c = Math.cos(phi);
    const denom = 1.0 - WGS84_E2 * s * s;
    const dq = 2.0 * (1.0 - WGS84_E2) * c / (denom * denom);
    phi -= (qOfPhi(phi) - q) / dq;
  }}
  return [lonDeg, phi * 180.0 / Math.PI];
}}
function snapBBoxOutwardSmap9km(w, s, e, n) {{
  const eps = 1e-6;
  const p1 = wgs84ToEase2(w, s), p2 = wgs84ToEase2(e, n);
  const xmin = Math.min(p1[0], p2[0]), xmax = Math.max(p1[0], p2[0]);
  const ymin = Math.min(p1[1], p2[1]), ymax = Math.max(p1[1], p2[1]);
  const colMin = Math.max(0, Math.min(C.ncols - 1, Math.floor((xmin - C.x0) / C.dx + eps)));
  const colMax = Math.max(colMin + 1, Math.min(C.ncols, Math.ceil((xmax - C.x0) / C.dx - eps)));
  const rowMin = Math.max(0, Math.min(C.nrows - 1, Math.floor((C.y0 - ymax) / C.dy + eps)));
  const rowMax = Math.max(rowMin + 1, Math.min(C.nrows, Math.ceil((C.y0 - ymin) / C.dy - eps)));
  const xMinS = C.x0 + colMin * C.dx, xMaxS = C.x0 + colMax * C.dx;
  const yMaxS = C.y0 - rowMin * C.dy, yMinS = C.y0 - rowMax * C.dy;
  const sw = ease2ToWgs84(xMinS, yMinS), ne = ease2ToWgs84(xMaxS, yMaxS);
  return {{
    bbox: [sw[0], sw[1], ne[0], ne[1]],
    smapRows: rowMax - rowMin,
    smapCols: colMax - colMin,
  }};
}}

const PALETTE = ["#ef4444","#3b82f6","#10b981","#f59e0b","#a855f7","#06b6d4","#ec4899","#84cc16","#f97316","#14b8a6"];
const BOX_COLS = ["#f87171","#4ade80","#c084fc","#fb923c","#22d3ee"];
const netNames = [...new Set(DATA.stations.map(s => s.net))].sort();
const netColors = {{}};
const visibleNets = {{}};
netNames.forEach((net, i) => {{
  netColors[net] = PALETTE[i % PALETTE.length];
  visibleNets[net] = true;
}});

let showStates = true;
let showSmapGrid = true;
let showCandBoxes = true;
let showConfigBoxes = true;
const visibleCandBoxes = {{}};
const visibleConfigBoxes = {{}};
let customSelection = null; // {{ raw: [w,s,e,n], snapped: [w,s,e,n] }}
let drawMode = false, dragging = false, startPx = null, currPx = null;
let editingHandle = null; // 'nw'|'ne'|'sw'|'se'|'n'|'s'|'w'|'e'|null

// Build Legend & Candidate List
const legendEl = document.getElementById("net-legend");
function addLayerToggle(labelHtml, checked, onChange) {{
  const row = document.createElement("div");
  row.className = "legend-row";
  const lbl = document.createElement("label");
  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.checked = checked;
  cb.onchange = () => {{ onChange(cb.checked); draw(); }};
  lbl.appendChild(cb);
  const span = document.createElement("span");
  span.innerHTML = labelHtml;
  lbl.appendChild(span);
  row.appendChild(lbl);
  legendEl.appendChild(row);
  return row;
}}
addLayerToggle("<b>US States</b>", true, v => {{ showStates = v; }});
addLayerToggle("<b>SMAP 9 km Grid (EPSG:6933)</b>", true, v => {{ showSmapGrid = v; }});
addLayerToggle("<b>Candidate BBoxes</b>", true, v => {{ showCandBoxes = v; }});
addLayerToggle("<b>Saved Config BBoxes (configs/)</b>", true, v => {{ showConfigBoxes = v; }});
netNames.forEach(net => {{
  const cnt = DATA.stations.filter(s => s.net === net).length;
  const row = addLayerToggle(`<span class="swatch" style="background:${{netColors[net]}}"></span>${{net}}`, true, v => {{ visibleNets[net] = v; }});
  const countSpan = document.createElement("span");
  countSpan.className = "muted";
  countSpan.textContent = cnt;
  row.appendChild(countSpan);
}});
if (!netNames.length) {{
  const emptyMsg = document.createElement("div");
  emptyMsg.className = "muted";
  emptyMsg.textContent = "No stations found in shared ground parquets.";
  legendEl.appendChild(emptyMsg);
}}

const candListEl = document.getElementById("cand-list");
DATA.candidates.forEach((c, idx) => {{
  visibleCandBoxes[idx] = true;
  const col = BOX_COLS[idx % BOX_COLS.length];
  const b = c.bbox;
  const div = document.createElement("div");
  div.className = "card";
  div.innerHTML = `<div style="display:flex; justify-content:space-between; align-items:center;">
      <span><b style="color:${{col}}">${{c.name}}</b> — ${{c.n_stations}} stn, ${{c.blocks}} blocks, ${{c.gee_mult.toFixed(2)}}x N.OK</span>
      <label class="muted" style="display:flex; align-items:center; gap:4px; cursor:pointer;"><input type="checkbox" checked onchange="visibleCandBoxes[${{idx}}]=this.checked; draw();" />Show</label>
    </div>
    <span class="muted">SMAP 9 km: ${{c.smap_cells[0]}}×${{c.smap_cells[1]}} | 1 km: ${{c.grid_shape[0]}}×${{c.grid_shape[1]}}</span><br/>
    <code>[${{b.map(v => v.toFixed(4)).join(", ")}}]</code>
    <div style="margin-top:6px;">
      <button class="btn" onclick="downloadYaml('${{c.name}}', [${{b.map(v => Number(v.toFixed(6))).join(',')}}])">Save YAML</button>
    </div>`;
  candListEl.appendChild(div);
}});

const configListEl = document.getElementById("config-list");
const configBoxes = DATA.config_boxes || [];
if (!configBoxes.length) {{
  const emptyCfg = document.createElement("div");
  emptyCfg.className = "card muted";
  emptyCfg.textContent = "No bounding boxes found in configs/*.yaml.";
  configListEl.appendChild(emptyCfg);
}} else {{
  configBoxes.forEach((c, idx) => {{
    visibleConfigBoxes[idx] = true;
    const b = c.bbox;
    const div = document.createElement("div");
    div.className = "card";
    div.innerHTML = `<div style="display:flex; justify-content:space-between; align-items:center;">
        <span><b style="color:#fbbf24">${{c.file}}</b> <span class="muted">(${{c.name}})</span></span>
        <label class="muted" style="display:flex; align-items:center; gap:4px; cursor:pointer;"><input type="checkbox" checked onchange="visibleConfigBoxes[${{idx}}]=this.checked; draw();" />Show</label>
      </div>
      <code>[${{b.map(v => v.toFixed(4)).join(", ")}}]</code>
      <div style="margin-top:6px;">
        <button class="btn" onclick="loadConfigBox(${{idx}})">Load &amp; Edit</button>
      </div>`;
    configListEl.appendChild(div);
  }});
}}
function loadConfigBox(idx) {{
  const c = (DATA.config_boxes || [])[idx];
  if (!c) return;
  const b = c.bbox;
  showCustomSnapped(b[0], b[1], b[2], b[3], c.name);
}}

// Offline Canvas Projection (cos(midLat)-corrected equirectangular)
const canvas = document.getElementById("map-canvas");
const ctx = canvas.getContext("2d");
const tooltip = document.getElementById("tooltip");
const coordsHud = document.getElementById("coords-hud");
let viewBounds = null; // {{ w, s, e, n }}
let proj = null;

function computeAllBounds() {{
  const lons = DATA.stations.map(s => s.lon);
  const lats = DATA.stations.map(s => s.lat);
  [DATA.ref_bbox, ...DATA.candidates.map(c => c.bbox)].forEach(b => {{
    lons.push(b[0], b[2]);
    lats.push(b[1], b[3]);
  }});
  if (!lons.length) return {{ w: -104, s: 29, e: -93.5, n: 38 }};
  const w = Math.min(...lons), e = Math.max(...lons);
  const s = Math.min(...lats), n = Math.max(...lats);
  const padLon = 0.25;
  const padLat = 0.15;
  return {{ w: w - padLon, s: s - padLat, e: e + padLon, n: n + padLat }};
}}

function updateProjection() {{
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const W = rect.width, H = rect.height;
  const pad = 14;
  const b = viewBounds || computeAllBounds();
  const midLat = 0.5 * (b.s + b.n);
  const cosLat = Math.max(0.2, Math.cos(midLat * Math.PI / 180.0));
  const spanX = (b.e - b.w) * cosLat;
  const spanY = (b.n - b.s);
  const scale = Math.min((W - 2 * pad) / Math.max(1e-6, spanX), (H - 2 * pad) / Math.max(1e-6, spanY));
  const drawW = spanX * scale, drawH = spanY * scale;
  const ox = (W - drawW) * 0.5, oy = (H - drawH) * 0.5;
  proj = {{ W, H, ox, oy, drawW, drawH, scale, cosLat, b }};
}}

function llToPx(lat, lon) {{
  const x = proj.ox + (lon - proj.b.w) * proj.cosLat * proj.scale;
  const y = proj.oy + (proj.b.n - lat) * proj.scale;
  return [x, y];
}}
function pxToLl(x, y) {{
  const lon = proj.b.w + (x - proj.ox) / (proj.cosLat * proj.scale);
  const lat = proj.b.n - (y - proj.oy) / proj.scale;
  return [lat, lon];
}}

function draw() {{
  updateProjection();
  const {{ W, H }} = proj;
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, W, H);

  // 1. Lat/Lon Graticule (1° or 2° step)
  const lonStep = (proj.b.e - proj.b.w) > 10 ? 2 : 1;
  const latStep = (proj.b.n - proj.b.s) > 8 ? 2 : 1;
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b";
  ctx.font = "11px monospace";
  for (let lon = Math.ceil(proj.b.w / lonStep) * lonStep; lon <= proj.b.e; lon += lonStep) {{
    const [x] = llToPx(proj.b.s, lon);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    ctx.fillText(`${{lon.toFixed(0)}}°`, x + 3, H - 8);
  }}
  for (let lat = Math.ceil(proj.b.s / latStep) * latStep; lat <= proj.b.n; lat += latStep) {{
    const [, y] = llToPx(lat, proj.b.w);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    ctx.fillText(`${{lat.toFixed(0)}}°N`, 6, y - 4);
  }}

  // 1b. US State Boundaries (offline vector basemap)
  if (showStates && DATA.states && DATA.states.length) {{
    ctx.save();
    ctx.fillStyle = "#162032";
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1.2;
    DATA.states.forEach(st => {{
      if (!st.rings || !st.rings.length) return;
      ctx.beginPath();
      st.rings.forEach(ring => {{
        ring.forEach((pt, idx) => {{
          const [x, y] = llToPx(pt[1], pt[0]);
          if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.closePath();
      }});
      ctx.fill();
      ctx.stroke();

      // Subtle state label at ring[0] centroid
      const r0 = st.rings[0];
      if (r0 && r0.length) {{
        let sx = 0, sy = 0;
        r0.forEach(pt => {{ sx += pt[0]; sy += pt[1]; }});
        const [cx, cy] = llToPx(sy / r0.length, sx / r0.length);
        if (cx > 15 && cx < W - 15 && cy > 15 && cy < H - 15) {{
          ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
          ctx.font = "bold 11px sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(st.name.toUpperCase(), cx, cy);
          ctx.fillStyle = "#162032";
        }}
      }}
    }});
    ctx.restore();
  }}

  // 2. SMAP 9 km Grid (EPSG:6933)
  if (showSmapGrid) {{
    const gLons = DATA.smap_grid.lon_edges, gLats = DATA.smap_grid.lat_edges;
    if (gLons.length > 1 && gLats.length > 1) {{
      const [x0, yMax] = llToPx(gLats[0], gLons[0]);
      const [x1, yMin] = llToPx(gLats[gLats.length - 1], gLons[gLons.length - 1]);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      gLons.forEach(lon => {{
        const [x] = llToPx(gLats[0], lon);
        ctx.moveTo(x, yMin); ctx.lineTo(x, yMax);
      }});
      gLats.forEach(lat => {{
        const [, y] = llToPx(lat, gLons[0]);
        ctx.moveTo(x0, y); ctx.lineTo(x1, y);
      }});
      ctx.stroke();
    }}
  }}

  // 3. Reference Northern OK & Candidate BBoxes
  if (showCandBoxes) {{
    const rb = DATA.ref_bbox;
    const [rx0, ry1] = llToPx(rb[1], rb[0]);
    const [rx1, ry0] = llToPx(rb[3], rb[2]);
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1.8;
    ctx.strokeRect(rx0, ry0, rx1 - rx0, ry1 - ry0);
    ctx.restore();
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 11px sans-serif";
    ctx.fillText("Northern OK (ref)", rx0 + 4, ry0 - 5);

    DATA.candidates.forEach((c, idx) => {{
      if (!visibleCandBoxes[idx]) return;
      const col = BOX_COLS[idx % BOX_COLS.length];
      const b = c.bbox;
      const [x0, y1] = llToPx(b[1], b[0]);
      const [x1, y0] = llToPx(b[3], b[2]);
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.2;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.fillStyle = col;
      ctx.font = "bold 11px sans-serif";
      ctx.fillText(c.name, x0 + 4, y0 + 13);
    }});
  }}

  // 3b. Saved Config BBoxes (configs/*.yaml)
  if (showConfigBoxes && DATA.config_boxes && DATA.config_boxes.length) {{
    DATA.config_boxes.forEach((c, idx) => {{
      if (!visibleConfigBoxes[idx]) return;
      const b = c.bbox;
      const [x0, y1] = llToPx(b[1], b[0]);
      const [x1, y0] = llToPx(b[3], b[2]);
      ctx.save();
      ctx.setLineDash([8, 4]);
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2.0;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.restore();
      ctx.fillStyle = "#fbbf24";
      ctx.font = "bold 11px sans-serif";
      ctx.fillText(`cfg: ${{c.file}}`, x0 + 4, y1 - 5);
    }});
  }}

  // 4. Stations
  DATA.stations.forEach(s => {{
    if (!visibleNets[s.net]) return;
    const [x, y] = llToPx(s.lat, s.lon);
    const hasObs = s.days > 0;
    ctx.beginPath();
    ctx.arc(x, y, hasObs ? 4.2 : 3.2, 0, Math.PI * 2);
    ctx.fillStyle = netColors[s.net];
    ctx.globalAlpha = hasObs ? 0.9 : 0.45;
    ctx.fill();
    ctx.globalAlpha = 1.0;
    ctx.strokeStyle = "#0b1120";
    ctx.lineWidth = 0.8;
    ctx.stroke();
  }});

  // 5. Custom Snapped Selection
  if (customSelection) {{
    const r = customSelection.raw, b = customSelection.snapped;
    const [rx0, ry1] = llToPx(r[1], r[0]), [rx1, ry0] = llToPx(r[3], r[2]);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#9ca3af";
    ctx.lineWidth = 1.4;
    ctx.strokeRect(rx0, ry0, rx1 - rx0, ry1 - ry0);
    ctx.restore();

    const [sx0, sy1] = llToPx(b[1], b[0]), [sx1, sy0] = llToPx(b[3], b[2]);
    ctx.fillStyle = "rgba(56, 189, 248, 0.12)";
    ctx.fillRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(sx0, sy0, sx1 - sx0, sy1 - sy0);

    // Draw 8 resize handles (corners + edge midpoints)
    const mx = 0.5 * (sx0 + sx1), my = 0.5 * (sy0 + sy1);
    const handles = [[sx0, sy0], [sx1, sy0], [sx0, sy1], [sx1, sy1], [mx, sy0], [mx, sy1], [sx0, my], [sx1, my]];
    ctx.fillStyle = "#f8fafc";
    ctx.strokeStyle = "#0284c7";
    ctx.lineWidth = 1.5;
    handles.forEach(([hx, hy]) => {{
      ctx.fillRect(hx - 4, hy - 4, 8, 8);
      ctx.strokeRect(hx - 4, hy - 4, 8, 8);
    }});
  }}

  // 6. Active Drag Rectangle
  if (dragging && startPx && currPx) {{
    const x0 = Math.min(startPx[0], currPx[0]), y0 = Math.min(startPx[1], currPx[1]);
    const w = Math.abs(currPx[0] - startPx[0]), h = Math.abs(currPx[1] - startPx[1]);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.8;
    ctx.strokeRect(x0, y0, w, h);
    ctx.restore();
  }}
}}

const btnDraw = document.getElementById("btn-draw");
function setDrawMode(on) {{
  drawMode = on;
  btnDraw.classList.toggle("active", on);
  canvas.classList.toggle("draw-mode", on);
}}
btnDraw.onclick = () => setDrawMode(!drawMode);

function toRegionSlug(name) {{
  return (name || "new_region").trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "") || "new_region";
}}
function toRegionDirName(name) {{
  const clean = (name || "New_Region").trim().replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "");
  return clean || "New_Region";
}}
function buildChampionYaml(regionName, bbox) {{
  const dirName = toRegionDirName(regionName);
  const b6 = bbox.map(v => Number(v.toFixed(6)));
  return `# Champion (P5) region configuration generated from station_map.html
# Save to: configs/${{toRegionSlug(regionName)}}.yaml

region:
  name: ${{dirName}}
  task_prefix: null
  bbox: [${{b6.join(", ")}}]
  snap_to_smap_9km: true
  crs: auto
  resolution_m: 1000.0
  grid_shape: null
  unet_pad_multiple: 16

time:
  start_date: "2015-03-31"
  end_date: "2025-12-31"
  target_utc_time: "13:30"
  overpass_window_utc: ["12:00", "15:00"]
  ismn_match_policy: window_mean
  nearest_max_offset_min: 90

gee:
  project_id: thesis-sm
  drive_folder: null
  rclone_remote: gdrive
  max_pixels: 1e13

datasets:
  enabled:
    - POLARIS
    - DEM_GLO30
    - JRC_Water
    - SMAP_L4
    - ERA5_Land
    - Daymet_V4
    - MODIS_MOD11A1
    - MODIS_MYD11A1
    - MODIS_MCD43A4
    - MERIT_Hydro
    - POLARIS_Extra
    - USDA_CDL
    - NLCD
    - MODIS_MCD43A4_SWIR
    - SMAP_L4_Fluxes
    - ERA5_Land_Fluxes
    - Sentinel1_SAR
  extra_sources: []

ground:
  primary_networks: auto
  cosmos_networks: []
  excluded_networks: [PBO_H2O, COSMOS]
  dead_stations:
    SOILSCAPE: [node104, node109, node110, node113]
    ARM: [Tyro]
  surface_max_depth_from_m: 0.05
  surface_max_depth_to_m: 0.10
  frozen_temp_thresh_c: 1.5
  sm_valid_range: [0.0, 0.70]
  extra_holdouts: []

processing:
  nbar_causal: false
  overwrite: false

compile:
  block_size_km: 40
  n_folds: 5
  fold_seed: 42
  chunk_t: 256
  log_static_channels: []
`;
}}
function downloadYaml(regionName, bbox) {{
  const yamlText = buildChampionYaml(regionName, bbox);
  const filename = `${{toRegionSlug(regionName)}}.yaml`;
  const blob = new Blob([yamlText], {{ type: "text/yaml;charset=utf-8" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}}

function showCustomSnapped(w, s, e, n, regionNameOpt) {{
  const prevNameEl = document.getElementById("region-name-input");
  const regionName = regionNameOpt !== undefined ? regionNameOpt : (prevNameEl ? prevNameEl.value : "New_Region");
  const snapped = snapBBoxOutwardSmap9km(w, s, e, n);
  const b = snapped.bbox;
  customSelection = {{ raw: [w, s, e, n], snapped: b }};
  draw();

  const inside = DATA.stations.filter(st => st.lon >= b[0] && st.lon <= b[2] && st.lat >= b[1] && st.lat <= b[3]);
  const byNet = {{}};
  let minDate = null, maxDate = null;
  inside.forEach(st => {{
    byNet[st.net] = (byNet[st.net] || 0) + 1;
    if (st.first && (!minDate || st.first < minDate)) minDate = st.first;
    if (st.last && (!maxDate || st.last > maxDate)) maxDate = st.last;
  }});
  const approxPx = snapped.smapRows * snapped.smapCols * 81;
  const geeMult = approxPx / C.nok_pixels;
  const b6 = b.map(v => Number(v.toFixed(6)));
  const yamlStr = `bbox: [${{b6.join(", ")}}]`;
  const cliStr = `--bbox custom=${{b6.join(",")}}`;
  const netSummary = Object.entries(byNet).sort().map(([k, v]) => `${{k}}: ${{v}}`).join(", ") || "none";
  document.getElementById("manual-bbox").value = b6.join(", ");
  document.getElementById("custom-info").innerHTML = `
    <div><b>SMAP 9 km Cells:</b> ${{snapped.smapRows}} rows × ${{snapped.smapCols}} cols (~${{geeMult.toFixed(2)}}x N.OK)</div>
    <div><b>Stations inside:</b> ${{inside.length}} (${{netSummary}})</div>
    <div><b>Active dates:</b> ${{minDate ? `${{minDate}} .. ${{maxDate}}` : "n/a"}}</div>
    <div style="margin-top:6px;"><code>${{yamlStr}}</code></div>
    <div style="margin-top:8px;">
      <label class="muted" style="display:block; margin-bottom:3px;">Region Name (saves as <code>&lt;name&gt;.yaml</code>)</label>
      <input id="region-name-input" type="text" value="${{regionName}}" placeholder="e.g. North_Texas" />
    </div>
    <div style="margin-top:6px;">
      <button class="btn active" onclick="downloadYaml(document.getElementById('region-name-input').value, [${{b6.join(',')}}])">Save YAML</button>
      <button class="btn" onclick="navigator.clipboard.writeText('${{yamlStr}}')">Copy BBox</button>
      <button class="btn" onclick="navigator.clipboard.writeText('${{cliStr}}')">Copy --bbox</button>
    </div>`;
}}

function canvasPos(ev) {{
  const r = canvas.getBoundingClientRect();
  return [ev.clientX - r.left, ev.clientY - r.top];
}}

function hitTestCustomHandle(pos) {{
  if (!customSelection || !proj) return null;
  const b = customSelection.snapped;
  const [x0, y1] = llToPx(b[1], b[0]);
  const [x1, y0] = llToPx(b[3], b[2]);
  const tol = 8;
  const nearW = Math.abs(pos[0] - x0) <= tol && pos[1] >= y0 - tol && pos[1] <= y1 + tol;
  const nearE = Math.abs(pos[0] - x1) <= tol && pos[1] >= y0 - tol && pos[1] <= y1 + tol;
  const nearN = Math.abs(pos[1] - y0) <= tol && pos[0] >= x0 - tol && pos[0] <= x1 + tol;
  const nearS = Math.abs(pos[1] - y1) <= tol && pos[0] >= x0 - tol && pos[0] <= x1 + tol;
  if (nearN && nearW) return "nw";
  if (nearN && nearE) return "ne";
  if (nearS && nearW) return "sw";
  if (nearS && nearE) return "se";
  if (nearN) return "n";
  if (nearS) return "s";
  if (nearW) return "w";
  if (nearE) return "e";
  return null;
}}
const HANDLE_CURSORS = {{ nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize", n: "ns-resize", s: "ns-resize", w: "ew-resize", e: "ew-resize" }};

canvas.addEventListener("mousedown", ev => {{
  const pos = canvasPos(ev);
  if (!drawMode && !ev.shiftKey) {{
    const h = hitTestCustomHandle(pos);
    if (h) {{
      editingHandle = h;
      customSelection.raw = [...customSelection.snapped];
      return;
    }}
    return;
  }}
  dragging = true;
  startPx = pos;
  currPx = startPx;
  draw();
}});

canvas.addEventListener("mousemove", ev => {{
  const pos = canvasPos(ev);
  const [lat, lon] = pxToLl(pos[0], pos[1]);
  coordsHud.textContent = `Lat: ${{lat.toFixed(4)}}°  Lon: ${{lon.toFixed(4)}}° • Offline SMAP 9 km Grid (EPSG:6933)`;

  if (editingHandle && customSelection) {{
    const r = [...customSelection.raw];
    const minSpan = 0.05;
    if (editingHandle.includes("w")) r[0] = Math.min(lon, r[2] - minSpan);
    if (editingHandle.includes("e")) r[2] = Math.max(lon, r[0] + minSpan);
    if (editingHandle.includes("s")) r[1] = Math.min(lat, r[3] - minSpan);
    if (editingHandle.includes("n")) r[3] = Math.max(lat, r[1] + minSpan);
    customSelection.raw = r;
    customSelection.snapped = snapBBoxOutwardSmap9km(r[0], r[1], r[2], r[3]).bbox;
    tooltip.style.display = "none";
    draw();
    return;
  }}

  if (dragging) {{
    currPx = pos;
    tooltip.style.display = "none";
    draw();
    return;
  }}

  if (!drawMode) {{
    const h = hitTestCustomHandle(pos);
    canvas.style.cursor = h ? HANDLE_CURSORS[h] : "default";
  }}

  // Hover tooltip for nearest station within 9 px
  let best = null, bestD2 = 81;
  DATA.stations.forEach(s => {{
    if (!visibleNets[s.net]) return;
    const [sx, sy] = llToPx(s.lat, s.lon);
    const d2 = (sx - pos[0]) ** 2 + (sy - pos[1]) ** 2;
    if (d2 < bestD2) {{ bestD2 = d2; best = s; }}
  }});
  if (best) {{
    const spanTxt = best.first ? `${{best.first}} .. ${{best.last}} (${{best.days.toLocaleString()}} d)` : "metadata only";
    tooltip.innerHTML = `<b>${{best.net}} : ${{best.id}}</b><br/>Sensor: ${{best.sensor}}<br/>${{best.lat.toFixed(4)}}, ${{best.lon.toFixed(4)}}<br/>${{spanTxt}}`;
    tooltip.style.left = `${{Math.min(proj.W - 220, pos[0] + 12)}}px`;
    tooltip.style.top = `${{Math.max(8, pos[1] - 12)}}px`;
    tooltip.style.display = "block";
  }} else {{
    tooltip.style.display = "none";
  }}
}});

canvas.addEventListener("mouseleave", () => {{ tooltip.style.display = "none"; }});

window.addEventListener("mouseup", ev => {{
  if (editingHandle && customSelection) {{
    editingHandle = null;
    const r = customSelection.raw;
    showCustomSnapped(r[0], r[1], r[2], r[3]);
    return;
  }}
  if (!dragging) return;
  dragging = false;
  const endPx = canvasPos(ev);
  const p1 = pxToLl(startPx[0], startPx[1]);
  const p2 = pxToLl(endPx[0], endPx[1]);
  const w = Math.min(p1[1], p2[1]), e = Math.max(p1[1], p2[1]);
  const s = Math.min(p1[0], p2[0]), n = Math.max(p1[0], p2[0]);
  if (w < e && s < n && (Math.abs(endPx[0] - startPx[0]) > 4 || Math.abs(endPx[1] - startPx[1]) > 4)) {{
    showCustomSnapped(w, s, e, n);
  }} else {{
    draw();
  }}
  setDrawMode(false);
}});

document.getElementById("btn-clear").onclick = () => {{
  customSelection = null;
  document.getElementById("custom-info").innerHTML = '<span class="muted">No custom box drawn yet.</span>';
  draw();
}};
document.getElementById("btn-snap-manual").onclick = () => {{
  const parts = document.getElementById("manual-bbox").value.split(",").map(Number);
  if (parts.length === 4 && parts.every(Number.isFinite) && parts[0] < parts[2] && parts[1] < parts[3]) {{
    showCustomSnapped(parts[0], parts[1], parts[2], parts[3]);
  }} else {{
    alert("Enter 4 numbers: west, south, east, north (with W < E and S < N).");
  }}
}};
document.getElementById("btn-fit").onclick = () => {{
  viewBounds = computeAllBounds();
  draw();
}};
window.addEventListener("resize", draw);
viewBounds = computeAllBounds();
draw();
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def _plot_station_map(
    catalog: pl.DataFrame,
    candidate_bboxes: dict[str, tuple[float, float, float, float]],
    ref_bbox: tuple[float, float, float, float],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 7), dpi=150)

    # US State outlines in background
    all_lons = [ref_bbox[0], ref_bbox[2]]
    all_lats = [ref_bbox[1], ref_bbox[3]]
    for w, s, e, n in candidate_bboxes.values():
        all_lons.extend([w, e])
        all_lats.extend([s, n])
    if catalog.height > 0:
        s_lons = catalog["longitude"].to_numpy()
        s_lats = catalog["latitude"].to_numpy()
        all_lons.extend([float(np.min(s_lons)), float(np.max(s_lons))])
        all_lats.extend([float(np.min(s_lats)), float(np.max(s_lats))])
    gw = max(-130.0, min(all_lons) - 0.5)
    ge = min(-65.0, max(all_lons) + 0.5)
    gs = max(20.0, min(all_lats) - 0.5)
    gn = min(55.0, max(all_lats) + 0.5)

    for st in _load_us_states((gw - 2.0, gs - 2.0, ge + 2.0, gn + 2.0)):
        for ring in st.get("rings", []):
            if len(ring) >= 3:
                poly = mpatches.Polygon(
                    ring,
                    closed=True,
                    facecolor="#f8fafc",
                    edgecolor="#64748b",
                    linewidth=0.8,
                    zorder=0,
                )
                ax.add_patch(poly)

    if catalog.height > 0:
        networks = sorted(catalog["network"].unique().to_list())
        cmap = plt.get_cmap("tab10")
        for idx, net in enumerate(networks):
            sub = catalog.filter(pl.col("network") == net)
            ax.scatter(
                sub["longitude"].to_numpy(),
                sub["latitude"].to_numpy(),
                s=20,
                alpha=0.8,
                color=cmap(idx % 10),
                label=f"{net} ({sub.height})",
                edgecolors="black",
                linewidths=0.3,
            )

    rw, rs, re_, rn = ref_bbox
    ref_rect = mpatches.Rectangle(
        (rw, rs),
        re_ - rw,
        rn - rs,
        fill=False,
        edgecolor="black",
        linestyle="--",
        linewidth=1.5,
        label="Northern OK (ref)",
    )
    ax.add_patch(ref_rect)

    box_colors = ["#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    for idx, (name, (w, s, e, n)) in enumerate(candidate_bboxes.items()):
        col = box_colors[idx % len(box_colors)]
        rect = mpatches.Rectangle(
            (w, s),
            e - w,
            n - s,
            fill=False,
            edgecolor=col,
            linestyle="-",
            linewidth=1.8,
            label=f"bbox: {name}",
        )
        ax.add_patch(rect)
        ax.text(w + 0.08, n - 0.12, name, color=col, fontsize=8, fontweight="bold", va="top")

    # SMAP 9 km grid overlay across map extent
    if gw < ge and gs < gn:
        smap_grid = smap_9km_grid_edges((gw, gs, ge, gn))
        glons = smap_grid["lon_edges"]
        glats = smap_grid["lat_edges"]
        if len(glons) > 1 and len(glats) > 1:
            ax.vlines(glons, glats[0], glats[-1], colors="#64748b", linewidth=0.45, alpha=0.35, zorder=1)
            ax.hlines(glats, glons[0], glons[-1], colors="#64748b", linewidth=0.45, alpha=0.35, zorder=1, label="SMAP 9 km Grid (EPSG:6933)")

    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.set_title("Shared 5 cm Ground Station Coverage & SMAP 9 km Grid (EPSG:6933)")
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def parse_bbox_spec(spec: str) -> tuple[str, tuple[float, float, float, float]]:
    """Parse 'name=W,S,E,N' into (name, (W, S, E, N))."""
    if "=" not in spec:
        raise ValueError(f"Expected 'name=W,S,E,N', got {spec!r}")
    name, coords_str = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Empty bbox name in {spec!r}")
    parts = [float(x.strip()) for x in coords_str.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 coordinates W,S,E,N in {spec!r}")
    w, s, e, n = parts
    if not (w < e and s < n):
        raise ValueError(f"Invalid bbox bounds (require W<E and S<N) in {spec!r}")
    return name, (w, s, e, n)
