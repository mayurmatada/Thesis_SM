"""Ground station coverage audit and bounding-box / date-range planner."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from thesis_sm.config import PipelineConfig, RegionConfig, TimeConfig
from thesis_sm.grid import MasterGrid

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


def load_shared_ground_catalog(
    ismn_parquet: Path | None = None,
    ok_mesonet_parquet: Path | None = None,
    texmesonet_parquet: Path | None = None,
    excluded_networks: Sequence[str] = ("PBO_H2O", "COSMOS"),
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


def _build_master_grid_for_bbox(bbox: tuple[float, float, float, float]) -> MasterGrid:
    reg = RegionConfig(name="candidate", bbox=bbox)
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
) -> dict[str, Any]:
    """Compute grid dimensions, station counts, 40 km CV block count, and GEE multiplier for a bbox."""
    west, south, east, north = (float(x) for x in bbox)
    grid = _build_master_grid_for_bbox((west, south, east, north))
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
        "bbox": (west, south, east, north),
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
) -> tuple[Path, Path]:
    """Write ground_coverage_summary.md and station_map.png for candidate bounding boxes."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    evaluations = {
        name: evaluate_candidate_bbox(catalog, bbox, block_size_km=block_size_km, ref_bbox=ref_bbox)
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
            "## 2. Candidate Bounding Boxes",
            "",
            "| Candidate | BBox `[W, S, E, N]` | CRS | Grid `(H, W)` | GEE Area vs N.OK | Stations | 40 km Blocks | Overlap (Cand / N.OK) | Active Span | Warnings |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )

    for name, ev in evaluations.items():
        h, w = ev["grid_shape"]
        bbox_str = "[" + ", ".join(f"{v:.2f}" for v in ev["bbox"]) + "]"
        span = (
            f"{ev['recommended_start_date']} .. {ev['recommended_end_date']}"
            if ev["recommended_start_date"]
            else "none"
        )
        warn_str = "; ".join(ev["warnings"]) if ev["warnings"] else "OK"
        lines.append(
            f"| `{name}` | `{bbox_str}` | `{ev['crs']}` | `{h}x{w}` | "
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

    map_path = out_dir / "station_map.png"
    _plot_station_map(catalog, candidate_bboxes, ref_bbox, map_path)
    return summary_path, map_path


def _plot_station_map(
    catalog: pl.DataFrame,
    candidate_bboxes: dict[str, tuple[float, float, float, float]],
    ref_bbox: tuple[float, float, float, float],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 7), dpi=150)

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

    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.set_title("Shared 5 cm Ground Station Coverage & Candidate Bounding Boxes")
    ax.grid(True, linestyle=":", alpha=0.5)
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
