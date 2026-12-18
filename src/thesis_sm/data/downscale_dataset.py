"""Downscaling dataset preparation: ground alignment, fold-strict scalers, and integrity checks."""

from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from thesis_sm.config import ExtraGroundHoldoutConfig, PipelineConfig, _parse_hhmm_minutes
from thesis_sm.data.compile_dataset import _atomic_write_json, _streaming_fold_stats
from thesis_sm.data.ground_compile import _collect_streaming, _ts_parse_expr
from thesis_sm.data.ground_mesonet import derive_mesonet_parquet
from thesis_sm.grid import MasterGrid
from thesis_sm.io_utils import (
    apply_skew_transform,
    evict_memmap_pages,
    open_dynamic_base_memmap,
    open_lst_4a_memmap,
)
from thesis_sm.progress import ProgressTracker

LEGACY_PROTECTED_FILES: tuple[str, ...] = (
    "dynamic_base.dat",
    "lst_recon_4a.dat",
    "static_1km.npy",
    "spatial_folds.npy",
    "scalers_4a.json",
    "scalers_4b.json",
    "ground_ismn_train.dat",
    "metadata.json",
)

DOWNSCALE_ARTIFACT_FILES: tuple[str, ...] = (
    "valid_land_mask.npy",
    "ground_train.dat",
    "ground_station_obs.parquet",
    "scalers.json",
    "metadata.json",
)

OBS_SCHEMA: dict[str, pl.DataType] = {
    "time_idx": pl.Int32,
    "date": pl.Date,
    "row": pl.Int32,
    "col": pl.Int32,
    "fold": pl.Int8,
    "network": pl.String,
    "station_id": pl.String,
    "sensor": pl.String,
    "soil_moisture": pl.Float32,
    "soil_temp_c": pl.Float32,
    "minutes_from_target": pl.Float32,
}

_SHA256_MAX_BYTES = 20 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def snapshot_legacy_files(compiled_dir: Path) -> dict[str, dict[str, Any]]:
    """Record size, mtime_ns, and (for files <= 20 MB) sha256 of protected base Compiled/ files."""
    snap: dict[str, dict[str, Any]] = {}
    for fname in LEGACY_PROTECTED_FILES:
        p = compiled_dir / fname
        if not p.exists():
            continue
        st = p.stat()
        entry: dict[str, Any] = {
            "size_bytes": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
        }
        if st.st_size <= _SHA256_MAX_BYTES:
            entry["sha256"] = _sha256_file(p)
        snap[fname] = entry
    return snap


def assert_legacy_files_untouched(compiled_dir: Path, before: dict[str, dict[str, Any]]) -> None:
    """Assert every previously snapshotted base Compiled/ file is byte-for-byte untouched."""
    for fname, expected in before.items():
        p = compiled_dir / fname
        assert p.exists(), f"Protected base file was deleted: {p}"
        st = p.stat()
        assert int(st.st_size) == expected["size_bytes"], (
            f"Protected base file size changed for {fname}: {st.st_size} != {expected['size_bytes']}"
        )
        assert int(st.st_mtime_ns) == expected["mtime_ns"], (
            f"Protected base file mtime changed for {fname}: {st.st_mtime_ns} != {expected['mtime_ns']}"
        )
        if "sha256" in expected:
            actual_hash = _sha256_file(p)
            assert actual_hash == expected["sha256"], (
                f"Protected base file SHA-256 changed for {fname}: {actual_hash} != {expected['sha256']}"
            )


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.stem}.tmp.npy")
    tmp_path.unlink(missing_ok=True)
    np.save(tmp_path, arr)
    os.replace(tmp_path, path)


def _atomic_write_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    df.write_parquet(tmp_path, compression="zstd")
    os.replace(tmp_path, path)


def _load_master_grid(cfg: PipelineConfig) -> MasterGrid:
    master_tif = cfg.static_dir / "master_grid.tif"
    if master_tif.exists():
        return MasterGrid.from_tif(master_tif, bbox_wgs84=cfg.region.bbox)
    return MasterGrid.from_config(cfg)


def _resolve_single_mesonet_holdout(
    holdout: ExtraGroundHoldoutConfig,
    overwrite: bool = False,
) -> Path | None:
    derived = holdout.derived_parquet
    if derived is None:
        return None
    if derived.exists():
        return derived
    if (
        holdout.raw_parquet is not None
        and holdout.geoinfo_csv is not None
        and holdout.raw_parquet.exists()
        and holdout.geoinfo_csv.exists()
    ):
        return derive_mesonet_parquet(
            holdout.raw_parquet, holdout.geoinfo_csv, derived, overwrite=overwrite
        )
    if not holdout.optional:
        raise FileNotFoundError(f"Missing required Mesonet parquet: {derived}")
    return None


def _resolve_mesonet_parquet(cfg: PipelineConfig, overwrite: bool = False) -> Path | None:
    for holdout in cfg.ground.extra_holdouts:
        if holdout.kind == "oklahoma_mesonet" or holdout.name.lower() == "mesonet":
            resolved = _resolve_single_mesonet_holdout(holdout, overwrite=overwrite)
            if resolved is not None:
                return resolved
            return None

    fallback = cfg.ground_dir / "mesonet_soil_moisture_derived.parquet"
    return fallback if fallback.exists() else None


def compute_valid_land_mask(
    cfg: PipelineConfig,
    meta: dict[str, Any],
    static_arr: np.ndarray,
    folds: np.ndarray,
    dyn_mm: np.memmap | np.ndarray,
    tracker: ProgressTracker | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Compute strict valid non-water, non-border-NaN land mask for downscaling."""
    static_names: list[str] = list(meta["static_names"])
    dyn_names: list[str] = list(meta["dynamic_base_names"])
    water_idx = static_names.index("water_mask_1km")
    water_mask = static_arr[water_idx] > 0
    land = (~water_mask) & (folds >= 0)

    invalid = np.zeros_like(land, dtype=bool)
    static_check_names = list(cfg.compile.step_4b_static)
    if "theta_sat" in static_names and "theta_sat" not in static_check_names:
        static_check_names.append("theta_sat")
    for sname in static_check_names:
        sidx = static_names.index(sname)
        invalid |= ~np.isfinite(static_arr[sidx])

    t_len = int(meta["n_days"])
    chunk_t = min(max(1, int(cfg.compile.chunk_t)), 64)
    dyn_check_pairs = [(dyn_names.index(name), name) for name in cfg.compile.step_4b_dyn]
    t_starts = list(range(0, t_len, chunk_t))

    it = (
        tracker.iter(
            t_starts,
            desc="Scanning valid land mask",
            total=len(t_starts),
            item_label=lambda t0: f"days {t0}..{min(t_len, t0 + chunk_t) - 1}",
        )
        if tracker is not None
        else t_starts
    )

    is_mm = isinstance(dyn_mm, np.memmap)
    for t0 in it:
        t1 = min(t_len, t0 + chunk_t)
        blk = dyn_mm[t0:t1]
        for c_idx, cname in dyn_check_pairs:
            if cname == "dSMAP_1d":
                t0_eff = max(1, t0)
                if t0_eff >= t1:
                    continue
                sl = blk[t0_eff - t0 :, c_idx, :, :]
            else:
                sl = blk[:, c_idx, :, :]
            invalid |= np.any(~np.isfinite(sl), axis=0)
        del blk
        if is_mm:
            evict_memmap_pages(dyn_mm, t0, t1)

    valid_land_mask = (land & (~invalid)).astype(bool)
    summary = {
        "total_pixels": int(land.size),
        "water_pixels": int(water_mask.sum()),
        "border_or_shoreline_masked_pixels": int((land & (~valid_land_mask)).sum()),
        "valid_land_pixels": int(valid_land_mask.sum()),
    }
    return valid_land_mask, summary


def _empty_obs_df() -> pl.DataFrame:
    return pl.DataFrame(schema=OBS_SCHEMA)


def _dead_station_filter(dead_stations: dict[str, list[str]], net_col: str, st_col: str) -> pl.Expr:
    expr = pl.lit(False)
    for net, stations in dead_stations.items():
        if stations:
            lowered = [s.lower() for s in stations]
            expr = expr | (
                (pl.col(net_col) == net)
                & pl.col(st_col).cast(pl.String).str.strip_chars().str.to_lowercase().is_in(lowered)
            )
    return expr


def _build_ismn_aligned(
    cfg: PipelineConfig,
    ismn_nets: list[str],
    target_min: int,
    win_start_min: int,
    win_end_min: int,
    policy: str,
    nearest_max_offset_min: int,
) -> pl.DataFrame:
    if not ismn_nets or not cfg.ismn_parquet.exists():
        return pl.DataFrame(
            schema={
                "utc_day": pl.Date,
                "network": pl.String,
                "station_id": pl.String,
                "sensor": pl.String,
                "latitude": pl.Float32,
                "longitude": pl.Float32,
                "soil_moisture": pl.Float32,
                "soil_temp_c": pl.Float32,
                "minutes_from_target": pl.Float32,
            }
        )

    schema = pl.scan_parquet(cfg.ismn_parquet).collect_schema()
    has_file_id = "file_id" in schema.names()
    cols = [
        "network",
        "station",
        "latitude",
        "longitude",
        "depth_from_m",
        "depth_to_m",
        "sensor",
        "variable_code",
        "variable",
        "timestamp",
        "value",
        "ismn_flag",
    ]
    if has_file_id:
        cols.append("file_id")

    west, south, east, north = cfg.region.bbox
    start_dt = cfg.time.start_dt()
    end_dt = cfg.time.end_dt()
    sm_lo, sm_hi = cfg.ground.sm_valid_range
    target_hh, target_mm = divmod(target_min, 60)
    dead_expr = _dead_station_filter(cfg.ground.dead_stations, "network", "station")

    base = (
        pl.scan_parquet(cfg.ismn_parquet)
        .select(cols)
        .with_columns(
            [
                pl.col("network").cast(pl.String).str.strip_chars(),
                pl.col("station").cast(pl.String).str.strip_chars(),
                pl.col("sensor").cast(pl.String).str.strip_chars(),
                _ts_parse_expr(schema["timestamp"]).alias("timestamp"),
                pl.col("variable_code").cast(pl.String).str.to_lowercase().str.strip_chars().alias("_vcode"),
                pl.col("variable").cast(pl.String).str.to_lowercase().str.strip_chars().alias("_vname"),
                pl.col("ismn_flag").cast(pl.String).str.strip_chars().alias("_flag"),
            ]
        )
        .filter(
            pl.col("timestamp").is_not_null()
            & pl.col("network").is_in(ismn_nets)
            & (~dead_expr)
            & (pl.col("_flag") == "G")
            & pl.col("latitude").is_between(south, north)
            & pl.col("longitude").is_between(west, east)
            & pl.col("timestamp").dt.date().is_between(start_dt, end_dt)
        )
        .with_columns(
            [
                pl.col("timestamp").dt.date().alias("utc_day"),
                (
                    pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
                    + pl.col("timestamp").dt.minute().cast(pl.Int32)
                ).alias("_tod_min"),
                (
                    (
                        pl.col("timestamp")
                        - (pl.col("timestamp").dt.truncate("1d") + pl.duration(hours=target_hh, minutes=target_mm))
                    )
                    .dt.total_seconds()
                    .cast(pl.Float32)
                    / 60.0
                ).alias("minutes_from_target"),
            ]
        )
        .with_columns([pl.col("minutes_from_target").abs().alias("_abs_diff")])
    )

    is_sm = pl.col("_vcode").is_in(["sm", "soil_moisture"]) | pl.col("_vname").str.contains("soil moisture")
    is_ts = pl.col("_vcode").is_in(["ts", "soil_temperature"]) | pl.col("_vname").str.contains("soil temperature")

    sm_filtered = base.filter(
        is_sm
        & (pl.col("depth_from_m") <= cfg.ground.surface_max_depth_from_m)
        & (pl.col("depth_to_m") <= cfg.ground.surface_max_depth_to_m)
        & pl.col("value").is_not_null()
        & pl.col("value").is_finite()
        & (pl.col("value") >= sm_lo)
        & (pl.col("value") <= sm_hi)
    )
    ts_filtered = base.filter(
        is_ts
        & (pl.col("depth_from_m") <= 0.10)
        & (pl.col("depth_to_m") <= 0.10)
        & pl.col("value").is_not_null()
        & pl.col("value").is_finite()
    )

    probe_cols = ["network", "station"] + (["file_id"] if has_file_id else []) + [
        "depth_from_m",
        "depth_to_m",
        "sensor",
        "utc_day",
    ]

    if policy == "window_mean":
        sm_probe = (
            sm_filtered.filter((pl.col("_tod_min") >= win_start_min) & (pl.col("_tod_min") <= win_end_min))
            .group_by(probe_cols)
            .agg(
                [
                    pl.col("latitude").first().cast(pl.Float32).alias("latitude"),
                    pl.col("longitude").first().cast(pl.Float32).alias("longitude"),
                    pl.col("value").mean().cast(pl.Float32).alias("probe_sm"),
                    pl.col("minutes_from_target").mean().cast(pl.Float32).alias("probe_min"),
                ]
            )
        )
        ts_daily = (
            ts_filtered.filter((pl.col("_tod_min") >= win_start_min) & (pl.col("_tod_min") <= win_end_min))
            .group_by(["network", "station", "utc_day"])
            .agg(pl.col("value").mean().cast(pl.Float32).alias("soil_temp_c"))
        )
    else:
        sm_probe = (
            sm_filtered.filter(pl.col("_abs_diff") <= float(nearest_max_offset_min))
            .group_by(probe_cols)
            .agg(
                [
                    pl.col("latitude").first().cast(pl.Float32).alias("latitude"),
                    pl.col("longitude").first().cast(pl.Float32).alias("longitude"),
                    pl.col("value")
                    .sort_by(["_abs_diff", "minutes_from_target"], descending=[False, False])
                    .first()
                    .cast(pl.Float32)
                    .alias("probe_sm"),
                    pl.col("minutes_from_target")
                    .sort_by(["_abs_diff", "minutes_from_target"], descending=[False, False])
                    .first()
                    .cast(pl.Float32)
                    .alias("probe_min"),
                ]
            )
        )
        ts_daily = (
            ts_filtered.filter(pl.col("_abs_diff") <= float(nearest_max_offset_min))
            .group_by(["network", "station", "utc_day"])
            .agg(
                pl.col("value")
                .sort_by(["_abs_diff", "depth_from_m", "minutes_from_target"], descending=[False, False, False])
                .first()
                .cast(pl.Float32)
                .alias("soil_temp_c")
            )
        )

    sm_station = sm_probe.group_by(["network", "station", "utc_day"]).agg(
        [
            pl.col("latitude").first().cast(pl.Float32),
            pl.col("longitude").first().cast(pl.Float32),
            pl.col("probe_sm").mean().cast(pl.Float32).alias("soil_moisture"),
            pl.col("probe_min").mean().cast(pl.Float32).alias("minutes_from_target"),
            pl.col("sensor").unique().sort().str.join("+").cast(pl.String).alias("sensor"),
        ]
    )

    joined = sm_station.join(ts_daily, on=["network", "station", "utc_day"], how="left").select(
        [
            pl.col("utc_day").cast(pl.Date),
            pl.col("network").cast(pl.String),
            pl.col("station").cast(pl.String).alias("station_id"),
            pl.col("sensor").cast(pl.String),
            pl.col("latitude").cast(pl.Float32),
            pl.col("longitude").cast(pl.Float32),
            pl.col("soil_moisture").cast(pl.Float32),
            pl.col("soil_temp_c").cast(pl.Float32),
            pl.col("minutes_from_target").cast(pl.Float32),
        ]
    )
    return _collect_streaming(joined)


def _build_mesonet_aligned(
    cfg: PipelineConfig,
    mesonet_parquet: Path,
    target_min: int,
    win_start_min: int,
    win_end_min: int,
    policy: str,
    nearest_max_offset_min: int,
) -> pl.DataFrame:
    west, south, east, north = cfg.region.bbox
    start_dt = cfg.time.start_dt()
    end_dt = cfg.time.end_dt()
    sm_lo, sm_hi = cfg.ground.sm_valid_range
    target_hh, target_mm = divmod(target_min, 60)
    dead_expr = _dead_station_filter(cfg.ground.dead_stations, "network", "station_id")

    ts_expr = (
        (
            pl.col("DATE").cast(pl.Date).dt.strftime("%Y-%m-%d")
            + " "
            + pl.col("TIME").cast(pl.String).str.strip_chars()
        )
        .str.to_datetime("%Y-%m-%d %H:%M", strict=False)
        .dt.replace_time_zone("UTC")
        .cast(pl.Datetime("us", "UTC"))
    )

    meso_lf = (
        pl.scan_parquet(mesonet_parquet)
        .select(["DATE", "TIME", "STID", "NLAT", "ELON", "VWC_05", "TS05", "SM_QA_PASS_05"])
        .with_columns(
            [
                pl.lit("Mesonet").cast(pl.String).alias("network"),
                pl.col("STID").cast(pl.String).str.strip_chars().alias("station_id"),
                ts_expr.alias("timestamp"),
                pl.col("NLAT").cast(pl.Float32).alias("latitude"),
                pl.col("ELON").cast(pl.Float32).alias("longitude"),
                pl.col("VWC_05").cast(pl.Float32).alias("soil_moisture"),
                pl.col("TS05").cast(pl.Float32).alias("soil_temp_c"),
                pl.col("SM_QA_PASS_05").fill_null(False).cast(pl.Boolean).alias("_qa_pass"),
            ]
        )
        .filter(
            pl.col("timestamp").is_not_null()
            & pl.col("_qa_pass")
            & (~dead_expr)
            & pl.col("soil_moisture").is_not_null()
            & pl.col("soil_moisture").is_finite()
            & (pl.col("soil_moisture") >= sm_lo)
            & (pl.col("soil_moisture") <= sm_hi)
            & pl.col("latitude").is_between(south, north)
            & pl.col("longitude").is_between(west, east)
            & pl.col("timestamp").dt.date().is_between(start_dt, end_dt)
        )
        .with_columns(
            [
                pl.col("timestamp").dt.date().alias("utc_day"),
                (
                    pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
                    + pl.col("timestamp").dt.minute().cast(pl.Int32)
                ).alias("_tod_min"),
                (
                    (
                        pl.col("timestamp")
                        - (pl.col("timestamp").dt.truncate("1d") + pl.duration(hours=target_hh, minutes=target_mm))
                    )
                    .dt.total_seconds()
                    .cast(pl.Float32)
                    / 60.0
                ).alias("minutes_from_target"),
            ]
        )
        .with_columns([pl.col("minutes_from_target").abs().alias("_abs_diff")])
    )

    if policy == "window_mean":
        meso_agg = (
            meso_lf.filter((pl.col("_tod_min") >= win_start_min) & (pl.col("_tod_min") <= win_end_min))
            .group_by(["network", "station_id", "utc_day"])
            .agg(
                [
                    pl.lit("CSI-229L").cast(pl.String).alias("sensor"),
                    pl.col("latitude").first().cast(pl.Float32),
                    pl.col("longitude").first().cast(pl.Float32),
                    pl.col("soil_moisture").mean().cast(pl.Float32),
                    pl.col("soil_temp_c").mean().cast(pl.Float32),
                    pl.col("minutes_from_target").mean().cast(pl.Float32),
                ]
            )
        )
    else:
        meso_agg = (
            meso_lf.filter(pl.col("_abs_diff") <= float(nearest_max_offset_min))
            .group_by(["network", "station_id", "utc_day"])
            .agg(
                [
                    pl.lit("CSI-229L").cast(pl.String).alias("sensor"),
                    pl.col("latitude").first().cast(pl.Float32),
                    pl.col("longitude").first().cast(pl.Float32),
                    pl.col("soil_moisture")
                    .sort_by(["_abs_diff", "minutes_from_target"], descending=[False, False])
                    .first()
                    .cast(pl.Float32),
                    pl.col("soil_temp_c")
                    .sort_by(["_abs_diff", "minutes_from_target"], descending=[False, False])
                    .first()
                    .cast(pl.Float32),
                    pl.col("minutes_from_target")
                    .sort_by(["_abs_diff", "minutes_from_target"], descending=[False, False])
                    .first()
                    .cast(pl.Float32),
                ]
            )
        )

    return _collect_streaming(
        meso_agg.select(
            [
                pl.col("utc_day").cast(pl.Date),
                pl.col("network").cast(pl.String),
                pl.col("station_id").cast(pl.String),
                pl.col("sensor").cast(pl.String),
                pl.col("latitude").cast(pl.Float32),
                pl.col("longitude").cast(pl.Float32),
                pl.col("soil_moisture").cast(pl.Float32),
                pl.col("soil_temp_c").cast(pl.Float32),
                pl.col("minutes_from_target").cast(pl.Float32),
            ]
        )
    )


ALIGNED_OBS_SCHEMA: dict[str, pl.DataType] = {
    "utc_day": pl.Date,
    "network": pl.String,
    "station_id": pl.String,
    "sensor": pl.String,
    "latitude": pl.Float32,
    "longitude": pl.Float32,
    "soil_moisture": pl.Float32,
    "soil_temp_c": pl.Float32,
    "minutes_from_target": pl.Float32,
}


def _empty_aligned_df() -> pl.DataFrame:
    return pl.DataFrame(schema=ALIGNED_OBS_SCHEMA)


def _discover_ismn_networks_in_bbox(
    cfg: PipelineConfig,
    excluded_networks: set[str] | None = None,
) -> list[str]:
    """Discover distinct non-excluded ISMN network names within cfg.region.bbox."""
    if not cfg.ismn_parquet.exists():
        return []

    west, south, east, north = cfg.region.bbox
    excl = (
        set(cfg.ground.excluded_networks)
        if excluded_networks is None
        else set(excluded_networks)
    )
    excl |= set(cfg.ground.cosmos_networks)
    excl |= {"PBO_H2O", "COSMOS"}

    lf = (
        pl.scan_parquet(cfg.ismn_parquet)
        .select(["network", "latitude", "longitude"])
        .filter(
            pl.col("network").is_not_null()
            & pl.col("latitude").is_between(south, north)
            & pl.col("longitude").is_between(west, east)
        )
        .select(pl.col("network").cast(pl.String).str.strip_chars().alias("network"))
        .unique()
    )
    nets = _collect_streaming(lf)["network"].to_list()
    return sorted(n for n in nets if n and n not in excl)


def _build_standardized_holdout_aligned(
    cfg: PipelineConfig,
    parquet_path: Path,
    target_min: int,
    win_start_min: int,
    win_end_min: int,
    policy: str,
    nearest_max_offset_min: int,
    allowed_networks: list[str] | set[str] | None = None,
    excluded_networks: set[str] | None = None,
) -> pl.DataFrame:
    """Align any standardized_parquet ground dataset (e.g., TexMesonet) to daily SMAP overpass."""
    if not parquet_path.exists():
        return _empty_aligned_df()
    if allowed_networks is not None and len(allowed_networks) == 0:
        return _empty_aligned_df()

    schema = pl.scan_parquet(parquet_path).collect_schema()
    schema_names = set(schema.names())
    required_cols = {"network", "station_id", "latitude", "longitude", "timestamp", "soil_moisture"}
    missing_cols = sorted(required_cols - schema_names)
    if missing_cols:
        raise KeyError(f"standardized_parquet {parquet_path} missing required columns: {missing_cols}")

    select_cols = list(required_cols)
    for opt_col in ("sensor", "soil_temp_c", "qa_pass", "depth_from_m", "depth_to_m"):
        if opt_col in schema_names:
            select_cols.append(opt_col)

    west, south, east, north = cfg.region.bbox
    start_dt = cfg.time.start_dt()
    end_dt = cfg.time.end_dt()
    sm_lo, sm_hi = cfg.ground.sm_valid_range
    target_hh, target_mm = divmod(target_min, 60)
    dead_expr = _dead_station_filter(cfg.ground.dead_stations, "network", "station_id")

    with_cols: list[pl.Expr] = [
        pl.col("network").cast(pl.String).str.strip_chars().alias("network"),
        pl.col("station_id").cast(pl.String).str.strip_chars().alias("station_id"),
        _ts_parse_expr(schema["timestamp"]).alias("timestamp"),
        pl.col("latitude").cast(pl.Float32).alias("latitude"),
        pl.col("longitude").cast(pl.Float32).alias("longitude"),
        pl.col("soil_moisture").cast(pl.Float32).alias("soil_moisture"),
        (
            pl.col("sensor").cast(pl.String).str.strip_chars().fill_null("unknown").alias("sensor")
            if "sensor" in schema_names
            else pl.lit("unknown").cast(pl.String).alias("sensor")
        ),
        (
            pl.col("soil_temp_c").cast(pl.Float32).fill_nan(None).alias("soil_temp_c")
            if "soil_temp_c" in schema_names
            else pl.lit(None).cast(pl.Float32).alias("soil_temp_c")
        ),
        (
            pl.col("qa_pass").fill_null(False).cast(pl.Boolean).alias("_qa_pass")
            if "qa_pass" in schema_names
            else pl.lit(True).cast(pl.Boolean).alias("_qa_pass")
        ),
    ]

    filter_expr = (
        pl.col("timestamp").is_not_null()
        & pl.col("_qa_pass")
        & pl.col("network").is_not_null()
        & (pl.col("network") != "")
        & (~dead_expr)
        & pl.col("soil_moisture").is_not_null()
        & pl.col("soil_moisture").is_finite()
        & (pl.col("soil_moisture") >= sm_lo)
        & (pl.col("soil_moisture") <= sm_hi)
        & pl.col("latitude").is_between(south, north)
        & pl.col("longitude").is_between(west, east)
        & pl.col("timestamp").dt.date().is_between(start_dt, end_dt)
    )
    if "depth_from_m" in schema_names:
        filter_expr = filter_expr & (
            pl.col("depth_from_m").is_null() | (pl.col("depth_from_m") <= cfg.ground.surface_max_depth_from_m)
        )
    if "depth_to_m" in schema_names:
        filter_expr = filter_expr & (
            pl.col("depth_to_m").is_null() | (pl.col("depth_to_m") <= cfg.ground.surface_max_depth_to_m)
        )
    if allowed_networks is not None:
        filter_expr = filter_expr & pl.col("network").is_in(list(allowed_networks))
    if excluded_networks:
        filter_expr = filter_expr & (~pl.col("network").is_in(list(excluded_networks)))

    std_lf = (
        pl.scan_parquet(parquet_path)
        .select(select_cols)
        .with_columns(with_cols)
        .filter(filter_expr)
        .with_columns(
            [
                pl.col("timestamp").dt.date().alias("utc_day"),
                (
                    pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
                    + pl.col("timestamp").dt.minute().cast(pl.Int32)
                ).alias("_tod_min"),
                (
                    (
                        pl.col("timestamp")
                        - (pl.col("timestamp").dt.truncate("1d") + pl.duration(hours=target_hh, minutes=target_mm))
                    )
                    .dt.total_seconds()
                    .cast(pl.Float32)
                    / 60.0
                ).alias("minutes_from_target"),
            ]
        )
        .with_columns([pl.col("minutes_from_target").abs().alias("_abs_diff")])
    )

    if policy == "window_mean":
        agg_lf = (
            std_lf.filter((pl.col("_tod_min") >= win_start_min) & (pl.col("_tod_min") <= win_end_min))
            .group_by(["network", "station_id", "utc_day"])
            .agg(
                [
                    pl.col("sensor").drop_nulls().unique().sort().str.join("+").cast(pl.String).alias("sensor"),
                    pl.col("latitude").first().cast(pl.Float32),
                    pl.col("longitude").first().cast(pl.Float32),
                    pl.col("soil_moisture").mean().cast(pl.Float32),
                    pl.col("soil_temp_c").mean().cast(pl.Float32),
                    pl.col("minutes_from_target").mean().cast(pl.Float32),
                ]
            )
        )
    else:
        agg_lf = (
            std_lf.filter(pl.col("_abs_diff") <= float(nearest_max_offset_min))
            .group_by(["network", "station_id", "utc_day"])
            .agg(
                [
                    pl.col("sensor")
                    .sort_by(["_abs_diff", "minutes_from_target"], descending=[False, False])
                    .first()
                    .cast(pl.String)
                    .alias("sensor"),
                    pl.col("latitude").first().cast(pl.Float32),
                    pl.col("longitude").first().cast(pl.Float32),
                    pl.col("soil_moisture")
                    .sort_by(["_abs_diff", "minutes_from_target"], descending=[False, False])
                    .first()
                    .cast(pl.Float32),
                    pl.col("soil_temp_c")
                    .sort_by(["_abs_diff", "minutes_from_target"], descending=[False, False])
                    .first()
                    .cast(pl.Float32),
                    pl.col("minutes_from_target")
                    .sort_by(["_abs_diff", "minutes_from_target"], descending=[False, False])
                    .first()
                    .cast(pl.Float32),
                ]
            )
        )

    return _collect_streaming(
        agg_lf.select(
            [
                pl.col("utc_day").cast(pl.Date),
                pl.col("network").cast(pl.String),
                pl.col("station_id").cast(pl.String),
                pl.col("sensor").cast(pl.String),
                pl.col("latitude").cast(pl.Float32),
                pl.col("longitude").cast(pl.Float32),
                pl.col("soil_moisture").cast(pl.Float32),
                pl.col("soil_temp_c").cast(pl.Float32),
                pl.col("minutes_from_target").cast(pl.Float32),
            ]
        )
    )


def load_aligned_ground_obs(
    cfg: PipelineConfig,
    grid: MasterGrid,
    date_strs: list[str],
    valid_land_mask: np.ndarray,
    spatial_folds: np.ndarray,
    dynamic_names: list[str],
    dyn_mm: np.memmap | np.ndarray | None = None,
    *,
    networks: list[str] | None = None,
    excluded_networks: list[str] | None = None,
    target_utc_time: str | None = None,
    overpass_window_utc: tuple[str, str] | None = None,
    policy: str | None = None,
    nearest_max_offset_min: int | None = None,
) -> pl.DataFrame:
    """Load, temporally align, QA/snow/frozen-filter, and grid primary 5 cm ground observations."""
    excl_set = set(cfg.ground.excluded_networks if excluded_networks is None else excluded_networks)
    excl_set |= set(cfg.ground.cosmos_networks)
    excl_set |= {"PBO_H2O", "COSMOS"}

    is_auto = networks is None and cfg.ground.primary_networks == "auto"

    t_utc = target_utc_time or cfg.time.target_utc_time
    win_utc = overpass_window_utc or cfg.time.overpass_window_utc
    pol = policy or cfg.time.ismn_match_policy
    if pol not in ("nearest", "window_mean"):
        raise ValueError(f"Unsupported match policy: {pol!r}")
    max_off = cfg.time.nearest_max_offset_min if nearest_max_offset_min is None else int(nearest_max_offset_min)

    target_min = _parse_hhmm_minutes(t_utc)
    win_start_min = _parse_hhmm_minutes(win_utc[0])
    win_end_min = _parse_hhmm_minutes(win_utc[1])

    frames: list[pl.DataFrame] = []
    if is_auto:
        ismn_nets = _discover_ismn_networks_in_bbox(cfg, excluded_networks=excl_set)
        if ismn_nets:
            ismn_df = _build_ismn_aligned(cfg, ismn_nets, target_min, win_start_min, win_end_min, pol, max_off)
            if ismn_df.height > 0:
                frames.append(ismn_df)

        for holdout in cfg.ground.extra_holdouts:
            if holdout.dataset_role != "primary_train_eval":
                continue
            if holdout.kind == "oklahoma_mesonet":
                if "Mesonet" in excl_set:
                    continue
                meso_path = _resolve_single_mesonet_holdout(holdout, overwrite=False)
                if meso_path is not None and meso_path.exists():
                    meso_df = _build_mesonet_aligned(cfg, meso_path, target_min, win_start_min, win_end_min, pol, max_off)
                    if meso_df.height > 0:
                        frames.append(meso_df)
            elif holdout.kind == "standardized_parquet":
                std_path = holdout.derived_parquet
                if std_path is not None and std_path.exists():
                    std_df = _build_standardized_holdout_aligned(
                        cfg,
                        std_path,
                        target_min,
                        win_start_min,
                        win_end_min,
                        pol,
                        max_off,
                        allowed_networks=None,
                        excluded_networks=excl_set,
                    )
                    if std_df.height > 0:
                        frames.append(std_df)
                elif not holdout.optional:
                    raise FileNotFoundError(
                        f"Missing required standardized holdout parquet ({holdout.name}): {std_path}"
                    )
    else:
        raw_nets = list(networks if networks is not None else cfg.ground.primary_networks)
        active_nets = [n for n in raw_nets if n not in excl_set]

        ismn_nets = [n for n in active_nets if n != "Mesonet"]
        if ismn_nets:
            ismn_df = _build_ismn_aligned(cfg, ismn_nets, target_min, win_start_min, win_end_min, pol, max_off)
            if ismn_df.height > 0:
                frames.append(ismn_df)

        if "Mesonet" in active_nets:
            meso_path = _resolve_mesonet_parquet(cfg, overwrite=False)
            if meso_path is not None and meso_path.exists():
                meso_df = _build_mesonet_aligned(cfg, meso_path, target_min, win_start_min, win_end_min, pol, max_off)
                if meso_df.height > 0:
                    frames.append(meso_df)

        for holdout in cfg.ground.extra_holdouts:
            if holdout.kind != "standardized_parquet":
                continue
            std_path = holdout.derived_parquet
            if std_path is not None and std_path.exists():
                std_df = _build_standardized_holdout_aligned(
                    cfg,
                    std_path,
                    target_min,
                    win_start_min,
                    win_end_min,
                    pol,
                    max_off,
                    allowed_networks=active_nets,
                    excluded_networks=excl_set,
                )
                if std_df.height > 0:
                    frames.append(std_df)
            elif not holdout.optional and holdout.dataset_role == "primary_train_eval":
                raise FileNotFoundError(
                    f"Missing required standardized holdout parquet ({holdout.name}): {std_path}"
                )

    if not frames:
        return _empty_obs_df()

    df = pl.concat(frames, how="vertical")
    date_to_idx = {d: i for i, d in enumerate(date_strs)}
    df = df.with_columns(pl.col("utc_day").dt.strftime("%Y-%m-%d").alias("_date_str")).filter(
        pl.col("_date_str").is_in(date_strs)
    )
    if df.height == 0:
        return _empty_obs_df()

    h, w = grid.height, grid.width
    lons = df["longitude"].to_numpy()
    lats = df["latitude"].to_numpy()
    rows_i, cols_i = grid.lonlat_to_rowcol(lons, lats)
    t_idx_arr = np.array([date_to_idx[d] for d in df["_date_str"].to_list()], dtype=np.int32)

    keep = (rows_i >= 0) & (rows_i < h) & (cols_i >= 0) & (cols_i < w)
    valid_spatial = np.zeros(len(rows_i), dtype=bool)
    valid_spatial[keep] = valid_land_mask[rows_i[keep], cols_i[keep]] & (spatial_folds[rows_i[keep], cols_i[keep]] >= 0)
    keep &= valid_spatial

    soil_temp = df["soil_temp_c"].to_numpy()
    temp_finite = np.isfinite(soil_temp)
    keep[temp_finite] &= soil_temp[temp_finite] >= cfg.ground.frozen_temp_thresh_c

    if dyn_mm is not None and keep.any():
        if "skin_temperature" in dynamic_names:
            skt_idx = dynamic_names.index("skin_temperature")
            need_skt = keep & (~temp_finite)
            if need_skt.any():
                skt = dyn_mm[t_idx_arr[need_skt], skt_idx, rows_i[need_skt], cols_i[need_skt]]
                skt_ok = np.where(np.isfinite(skt), skt >= (273.15 + cfg.ground.frozen_temp_thresh_c), True)
                keep[need_skt] &= skt_ok
        if "swe" in dynamic_names:
            swe_idx = dynamic_names.index("swe")
            swe_vals = dyn_mm[t_idx_arr[keep], swe_idx, rows_i[keep], cols_i[keep]]
            keep[keep] &= ~(np.isfinite(swe_vals) & (swe_vals > 0.0))
        if "snow_cover" in dynamic_names:
            snow_idx = dynamic_names.index("snow_cover")
            snow_vals = dyn_mm[t_idx_arr[keep], snow_idx, rows_i[keep], cols_i[keep]]
            keep[keep] &= ~(np.isfinite(snow_vals) & (snow_vals > 0.0))

    if not keep.any():
        return _empty_obs_df()

    folds_arr = np.full(len(rows_i), -1, dtype=np.int8)
    folds_arr[keep] = spatial_folds[rows_i[keep], cols_i[keep]].astype(np.int8)

    out = (
        df.with_columns(
            [
                pl.Series("time_idx", t_idx_arr, dtype=pl.Int32),
                pl.col("utc_day").cast(pl.Date).alias("date"),
                pl.Series("row", rows_i.astype(np.int32), dtype=pl.Int32),
                pl.Series("col", cols_i.astype(np.int32), dtype=pl.Int32),
                pl.Series("fold", folds_arr, dtype=pl.Int8),
            ]
        )
        .filter(pl.Series(keep))
        .select(list(OBS_SCHEMA.keys()))
        .sort(["time_idx", "network", "station_id"])
    )
    return out


def _summarize_obs_counts(obs_df: pl.DataFrame, n_folds: int) -> dict[str, Any]:
    if obs_df.height == 0:
        return {
            "total_station_obs": 0,
            "total_pixel_days": 0,
            "by_network": {},
            "by_fold": {f"fold_{f}": {"stations": 0, "station_obs": 0, "pixel_days": 0} for f in range(n_folds)},
            "by_fold_network": {},
        }

    total_pd = obs_df.select(["time_idx", "row", "col"]).unique().height

    by_net: dict[str, dict[str, int]] = {}
    for row in (
        obs_df.group_by("network")
        .agg(
            [
                pl.col("station_id").n_unique().alias("stations"),
                pl.len().alias("station_obs"),
                pl.struct(["time_idx", "row", "col"]).n_unique().alias("pixel_days"),
            ]
        )
        .sort("network")
        .to_dicts()
    ):
        by_net[row["network"]] = {
            "stations": int(row["stations"]),
            "station_obs": int(row["station_obs"]),
            "pixel_days": int(row["pixel_days"]),
        }

    by_fold: dict[str, dict[str, int]] = {
        f"fold_{f}": {"stations": 0, "station_obs": 0, "pixel_days": 0} for f in range(n_folds)
    }
    for row in (
        obs_df.group_by("fold")
        .agg(
            [
                pl.struct(["network", "station_id"]).n_unique().alias("stations"),
                pl.len().alias("station_obs"),
                pl.struct(["time_idx", "row", "col"]).n_unique().alias("pixel_days"),
            ]
        )
        .sort("fold")
        .to_dicts()
    ):
        fk = f"fold_{int(row['fold'])}"
        by_fold[fk] = {
            "stations": int(row["stations"]),
            "station_obs": int(row["station_obs"]),
            "pixel_days": int(row["pixel_days"]),
        }

    by_fold_net: dict[str, dict[str, dict[str, int]]] = {f"fold_{f}": {} for f in range(n_folds)}
    for row in (
        obs_df.group_by(["fold", "network"])
        .agg(
            [
                pl.col("station_id").n_unique().alias("stations"),
                pl.len().alias("station_obs"),
                pl.struct(["time_idx", "row", "col"]).n_unique().alias("pixel_days"),
            ]
        )
        .sort(["fold", "network"])
        .to_dicts()
    ):
        fk = f"fold_{int(row['fold'])}"
        by_fold_net[fk][row["network"]] = {
            "stations": int(row["stations"]),
            "station_obs": int(row["station_obs"]),
            "pixel_days": int(row["pixel_days"]),
        }

    return {
        "total_station_obs": int(obs_df.height),
        "total_pixel_days": int(total_pd),
        "by_network": by_net,
        "by_fold": by_fold,
        "by_fold_network": by_fold_net,
    }


def _ensure_v2_raw_fp16_cache(compiled_dir: Path, out_dir: Path, overwrite: bool = False) -> None:
    """Build `downscale/v2_raw_fp16.dat` if base dynamic + Step 4A LST memmaps are present."""
    meta_p = compiled_dir / "metadata.json"
    if not (meta_p.exists() and (compiled_dir / "dynamic_base.dat").exists() and (compiled_dir / "lst_recon_4a.dat").exists()):
        return
    with meta_p.open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    dyn_names = base_meta.get("dynamic_base_names", [])
    if "sin_doy" not in dyn_names or "cos_doy" not in dyn_names:
        return
    from thesis_sm.modeling.dataset import build_v2_raw_fp16_cache
    from thesis_sm.modeling.pixel_climatology import (
        PIXEL_Z_DYN_CHANNELS,
        PIXEL_Z_LST_CHANNELS,
        build_pixel_climatology,
    )

    build_v2_raw_fp16_cache(compiled_dir, out_dir, overwrite=overwrite)
    lst_names = base_meta.get("lst_recon_4a_names", [])
    if (
        (out_dir / "valid_land_mask.npy").exists()
        and all(c in dyn_names for c in PIXEL_Z_DYN_CHANNELS)
        and all(c in lst_names for c in PIXEL_Z_LST_CHANNELS)
    ):
        build_pixel_climatology(compiled_dir, out_dir, overwrite=overwrite)


def prepare_downscale_dataset(
    cfg: PipelineConfig,
    overwrite: bool = False,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Prepare canonical downscaling ground targets, valid mask, fold scalers, and metadata under Compiled/downscale/."""
    compiled_dir = cfg.compiled_dir
    out_dir = cfg.downscale_dir
    if not (compiled_dir / "metadata.json").exists():
        raise FileNotFoundError(f"Missing base metadata.json in {compiled_dir}")

    if not overwrite and all((out_dir / fn).exists() for fn in DOWNSCALE_ARTIFACT_FILES):
        _ensure_v2_raw_fp16_cache(compiled_dir, out_dir, overwrite=False)
        print(f"[SKIP] Downscale dataset artifacts already exist in {out_dir} (use --overwrite to rebuild).")
        with (out_dir / "metadata.json").open("r", encoding="utf-8") as f:
            return json.load(f)

    status_path = cfg.outputs_root / "progress" / "prepare_downscale.json"
    with ProgressTracker("prepare_downscale", n_stages=5, status_path=status_path, show_progress=show_progress) as tracker:
        legacy_before = snapshot_legacy_files(compiled_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        with (compiled_dir / "metadata.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)

        t_len = int(meta["n_days"])
        h, w = map(int, meta["grid_shape"])
        date_strs: list[str] = list(meta["dates"])
        dyn_names: list[str] = list(meta["dynamic_base_names"])
        static_names: list[str] = list(meta["static_names"])
        lst_names: list[str] = list(meta["lst_recon_4a_names"])

        missing_dyn = [c for c in cfg.compile.step_4b_dyn if c not in dyn_names]
        if missing_dyn:
            raise KeyError(f"step_4b_dyn channels missing from dynamic_base_names: {missing_dyn}")
        missing_st = [c for c in cfg.compile.step_4b_static if c not in static_names]
        if missing_st:
            raise KeyError(f"step_4b_static channels missing from static_names: {missing_st}")
        if list(cfg.compile.lst_4a_names) != lst_names:
            raise ValueError(f"lst_4a_names mismatch: {cfg.compile.lst_4a_names} != {lst_names}")

        static_arr = np.load(compiled_dir / "static_1km.npy")
        folds = np.load(compiled_dir / "spatial_folds.npy")
        dyn_mm = open_dynamic_base_memmap(compiled_dir, meta, mode="r")
        grid = _load_master_grid(cfg)

        tracker.stage(1, "Computing valid land mask")
        valid_land_mask, mask_summary = compute_valid_land_mask(cfg, meta, static_arr, folds, dyn_mm, tracker=tracker)
        _atomic_save_npy(out_dir / "valid_land_mask.npy", valid_land_mask)

        tracker.stage(2, "Aligning ground station observations (ISMN + configured holdouts)")
        obs_df = load_aligned_ground_obs(cfg, grid, date_strs, valid_land_mask, folds, dyn_names, dyn_mm)
        if obs_df.height == 0 and not cfg.ismn_parquet.exists():
            raise FileNotFoundError(
                f"Ground alignment produced 0 observations because ISMN parquet is missing: {cfg.ismn_parquet}. "
                f"Stage or symlink Shared_Ground to {cfg.ismn_parquet.parent} before running prepare-downscale."
            )
        _atomic_write_parquet(obs_df, out_dir / "ground_station_obs.parquet")

        tracker.stage(3, "Gridding ground_train.dat memmap")
        pixel_daily = (
            obs_df.group_by(["time_idx", "row", "col"])
            .agg(pl.col("soil_moisture").mean().cast(pl.Float32))
        )
        g_path = out_dir / "ground_train.dat"
        g_tmp = out_dir / "ground_train.dat.tmp"
        g_tmp.unlink(missing_ok=True)
        chunk_t = int(cfg.compile.chunk_t)
        g_mm = np.memmap(g_tmp, dtype=np.float32, mode="w+", shape=(t_len, h, w))
        for t0 in range(0, t_len, chunk_t):
            g_mm[t0 : t0 + chunk_t] = np.nan
        if pixel_daily.height > 0:
            g_mm[
                pixel_daily["time_idx"].to_numpy(),
                pixel_daily["row"].to_numpy(),
                pixel_daily["col"].to_numpy(),
            ] = pixel_daily["soil_moisture"].to_numpy()
        g_mm.flush()
        del g_mm
        os.replace(g_tmp, g_path)

        # Stage 4: Fold-strict scalers across all 30 bands
        folds_valid = np.where(valid_land_mask, folds, -1).astype(np.int8)
        n_folds = int(cfg.compile.n_folds)
        log1p_set = set(cfg.compile.log1p_channels)
        log_static_set = set(cfg.compile.log_static_channels)
        scalers: dict[str, dict[str, dict[str, float]]] = {f"fold_{f}": {} for f in range(n_folds)}

        lst_mm = open_lst_4a_memmap(compiled_dir, meta, mode="r")

        scaler_jobs: list[tuple[str, str]] = (
            [("dyn", name) for name in cfg.compile.step_4b_dyn]
            + [("lst", name) for name in cfg.compile.lst_4a_names]
            + [("static", name) for name in cfg.compile.step_4b_static]
        )
        tracker.stage(4, "Computing fold-strict scalers", total=len(scaler_jobs))

        for kind, name in tracker.iter(
            scaler_jobs, desc="Computing fold scalers", total=len(scaler_jobs), item_label=lambda j: j[1]
        ):
            if kind == "dyn":
                c_idx = dyn_names.index(name)
                stats = _streaming_fold_stats(
                    dyn_mm, c_idx, name, folds_valid, t_len, n_folds, chunk_t, log1p_set, log_static_set, apply_skew=True
                )
                for f in range(n_folds):
                    scalers[f"fold_{f}"][name] = stats[f]
            elif kind == "lst":
                if name == "lst_imputed_mask":
                    for f in range(n_folds):
                        scalers[f"fold_{f}"][name] = {"mean": 0.0, "std": 1.0}
                    continue
                c_idx = lst_names.index(name)
                stats = _streaming_fold_stats(
                    lst_mm, c_idx, name, folds_valid, t_len, n_folds, chunk_t, log1p_set, log_static_set, apply_skew=False
                )
                for f in range(n_folds):
                    scalers[f"fold_{f}"][name] = stats[f]
            else:
                c_idx = static_names.index(name)
                for val_fold in range(n_folds):
                    train_mask = (folds_valid >= 0) & (folds_valid != val_fold)
                    vals = apply_skew_transform(static_arr[c_idx][train_mask], name, log1p_set, log_static_set)
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        scalers[f"fold_{val_fold}"][name] = {"mean": 0.0, "std": 1.0}
                    else:
                        scalers[f"fold_{val_fold}"][name] = {
                            "mean": float(np.mean(vals)),
                            "std": float(max(np.std(vals), 1e-6)),
                        }

        del dyn_mm, lst_mm
        gc.collect()
        _atomic_write_json(out_dir / "scalers.json", scalers)

        tracker.stage(5, "Writing metadata.json & verifying base files")
        obs_summary = _summarize_obs_counts(obs_df, n_folds)
        metadata_ds: dict[str, Any] = {
            "contract_version": "downscale_retrospective",
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "region_name": cfg.region.name,
            "start_date": cfg.time.start_date,
            "end_date": cfg.time.end_date,
            "n_days": t_len,
            "grid_shape": [h, w],
            "unet_padded_shape": list(grid.padded_shape(cfg.region.unet_pad_multiple)),
            "crs": meta["crs"],
            "transform": meta["transform"],
            "target_utc_time": cfg.time.target_utc_time,
            "overpass_window_utc": list(cfg.time.overpass_window_utc),
            "ismn_match_policy": cfg.time.ismn_match_policy,
            "nearest_max_offset_min": int(cfg.time.nearest_max_offset_min),
            "primary_networks": (
                sorted(obs_summary["by_network"].keys())
                if cfg.ground.primary_networks == "auto"
                else list(cfg.ground.primary_networks)
            ),
            "excluded_networks": list(cfg.ground.excluded_networks),
            "dead_stations": cfg.ground.dead_stations,
            "frozen_temp_thresh_c": float(cfg.ground.frozen_temp_thresh_c),
            "sm_valid_range": list(cfg.ground.sm_valid_range),
            "dSMAP_1d_day0_fill": 0.0,
            "valid_land_mask_summary": mask_summary,
            "dynamic_channels": list(cfg.compile.step_4b_dyn),
            "lst_channels": list(cfg.compile.lst_4a_names),
            "static_channels": list(cfg.compile.step_4b_static),
            "log1p_channels": list(cfg.compile.log1p_channels),
            "log_static_channels": list(cfg.compile.log_static_channels),
            "ground_summary": obs_summary,
            "legacy_file_snapshots": legacy_before,
        }
        _atomic_write_json(out_dir / "metadata.json", metadata_ds)
        _ensure_v2_raw_fp16_cache(compiled_dir, out_dir, overwrite=overwrite)
        assert_legacy_files_untouched(compiled_dir, legacy_before)
        tracker.finish("Downscale dataset prepared successfully")

    print(
        f"Prepared downscale dataset -> {out_dir} | Valid land px: {mask_summary['valid_land_pixels']:,} "
        f"(border/shoreline masked: {mask_summary['border_or_shoreline_masked_pixels']}) | "
        f"Obs: {obs_summary['total_station_obs']:,} | Pixel-days: {obs_summary['total_pixel_days']:,}"
    )
    return metadata_ds


def patch_downscale_ground(
    cfg: PipelineConfig,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Live-patch ground_station_obs.parquet, ground_train.dat, and metadata.json without touching scalers or masks."""
    compiled_dir = cfg.compiled_dir
    out_dir = cfg.downscale_dir
    required_files = [
        compiled_dir / "metadata.json",
        compiled_dir / "spatial_folds.npy",
        compiled_dir / "dynamic_base.dat",
        out_dir / "valid_land_mask.npy",
        out_dir / "scalers.json",
        out_dir / "metadata.json",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Cannot patch downscale ground; missing required artifact(s): {missing}")

    status_path = cfg.outputs_root / "progress" / "patch_downscale_ground.json"
    with ProgressTracker("patch_downscale_ground", n_stages=3, status_path=status_path, show_progress=show_progress) as tracker:
        legacy_before = snapshot_legacy_files(compiled_dir)
        with (compiled_dir / "metadata.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        with (out_dir / "metadata.json").open("r", encoding="utf-8") as f:
            existing_meta_ds = json.load(f)

        t_len = int(meta["n_days"])
        h, w = map(int, meta["grid_shape"])
        date_strs: list[str] = list(meta["dates"])
        dyn_names: list[str] = list(meta["dynamic_base_names"])

        valid_land_mask = np.load(out_dir / "valid_land_mask.npy")
        folds = np.load(compiled_dir / "spatial_folds.npy")
        dyn_mm = open_dynamic_base_memmap(compiled_dir, meta, mode="r")
        grid = _load_master_grid(cfg)

        tracker.stage(1, "Aligning ground station observations (ISMN + configured holdouts)")
        obs_df = load_aligned_ground_obs(cfg, grid, date_strs, valid_land_mask, folds, dyn_names, dyn_mm)
        if obs_df.height == 0 and not cfg.ismn_parquet.exists():
            del dyn_mm
            gc.collect()
            raise FileNotFoundError(
                f"Ground alignment produced 0 observations because ISMN parquet is missing: {cfg.ismn_parquet}. "
                f"Stage or symlink Shared_Ground to {cfg.ismn_parquet.parent} before running patch-downscale-ground."
            )
        _atomic_write_parquet(obs_df, out_dir / "ground_station_obs.parquet")

        del dyn_mm
        gc.collect()

        tracker.stage(2, "Gridding ground_train.dat memmap")
        pixel_daily = (
            obs_df.group_by(["time_idx", "row", "col"])
            .agg(pl.col("soil_moisture").mean().cast(pl.Float32))
        )
        g_path = out_dir / "ground_train.dat"
        g_tmp = out_dir / "ground_train.dat.tmp"
        g_tmp.unlink(missing_ok=True)
        chunk_t = int(cfg.compile.chunk_t)
        g_mm = np.memmap(g_tmp, dtype=np.float32, mode="w+", shape=(t_len, h, w))
        for t0 in range(0, t_len, chunk_t):
            g_mm[t0 : t0 + chunk_t] = np.nan
        if pixel_daily.height > 0:
            g_mm[
                pixel_daily["time_idx"].to_numpy(),
                pixel_daily["row"].to_numpy(),
                pixel_daily["col"].to_numpy(),
            ] = pixel_daily["soil_moisture"].to_numpy()
        g_mm.flush()
        del g_mm
        os.replace(g_tmp, g_path)

        tracker.stage(3, "Updating metadata.json")
        obs_summary = _summarize_obs_counts(obs_df, int(cfg.compile.n_folds))
        metadata_ds = dict(existing_meta_ds)
        metadata_ds.update(
            {
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "primary_networks": (
                    sorted(obs_summary["by_network"].keys())
                    if cfg.ground.primary_networks == "auto"
                    else list(cfg.ground.primary_networks)
                ),
                "excluded_networks": list(cfg.ground.excluded_networks),
                "dead_stations": cfg.ground.dead_stations,
                "frozen_temp_thresh_c": float(cfg.ground.frozen_temp_thresh_c),
                "sm_valid_range": list(cfg.ground.sm_valid_range),
                "ground_summary": obs_summary,
                "legacy_file_snapshots": legacy_before,
            }
        )
        _atomic_write_json(out_dir / "metadata.json", metadata_ds)
        assert_legacy_files_untouched(compiled_dir, legacy_before)
        tracker.finish("Patched downscale ground targets successfully")

    print(
        f"Patched downscale ground -> {out_dir} | Networks: {sorted(obs_summary['by_network'].keys())} | "
        f"Obs: {obs_summary['total_station_obs']:,} | Pixel-days: {obs_summary['total_pixel_days']:,}"
    )
    return metadata_ds


def verify_downscale_dataset(
    cfg: PipelineConfig,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run strict downscale dataset integrity, non-leakage, NaN, and base-file protection checks."""
    compiled_dir = cfg.compiled_dir
    out_dir = cfg.downscale_dir
    missing = [f for f in DOWNSCALE_ARTIFACT_FILES if not (out_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing downscale artifacts in {out_dir}: {missing}")

    status_path = cfg.outputs_root / "progress" / "verify_downscale.json"
    with ProgressTracker("verify_downscale", n_stages=4, status_path=status_path, show_progress=show_progress) as tracker:
        tracker.stage(1, "Checking base files and static masks")
        with (compiled_dir / "metadata.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        with (out_dir / "metadata.json").open("r", encoding="utf-8") as f:
            meta_ds = json.load(f)
        with (out_dir / "scalers.json").open("r", encoding="utf-8") as f:
            scalers = json.load(f)

        assert_legacy_files_untouched(compiled_dir, meta_ds["legacy_file_snapshots"])

        t_len = int(meta_ds["n_days"])
        h, w = map(int, meta_ds["grid_shape"])
        chunk_t = int(cfg.compile.chunk_t)
        n_folds = int(cfg.compile.n_folds)

        static_names: list[str] = list(meta["static_names"])
        dyn_names: list[str] = list(meta["dynamic_base_names"])
        lst_names: list[str] = list(meta["lst_recon_4a_names"])

        dyn_channels: list[str] = list(meta_ds["dynamic_channels"])
        lst_channels: list[str] = list(meta_ds["lst_channels"])
        static_channels: list[str] = list(meta_ds["static_channels"])
        assert len(dyn_channels) == 17 and len(lst_channels) == 5 and len(static_channels) == 8, (
            f"Expected 17+5+8=30 bands, got {len(dyn_channels)}+{len(lst_channels)}+{len(static_channels)}"
        )
        assert "NDVI_smooth" in dyn_channels and "EVI_smooth" in dyn_channels, (
            "Downscale dynamic_channels must use NDVI_smooth and EVI_smooth"
        )
        assert meta_ds["log_static_channels"] == [], "Downscale log_static_channels must be empty"

        static_arr = np.load(compiled_dir / "static_1km.npy")
        folds = np.load(compiled_dir / "spatial_folds.npy")
        valid_land = np.load(out_dir / "valid_land_mask.npy").astype(bool)
        water = static_arr[static_names.index("water_mask_1km")] > 0
        assert valid_land.shape == (h, w), f"valid_land_mask shape mismatch: {valid_land.shape}"
        assert not np.any(valid_land & water), "Water pixels leaked into valid_land_mask!"
        assert np.all(folds[valid_land] >= 0), "Invalid fold < 0 inside valid_land_mask!"

        static_checks = list(static_channels) + (["theta_sat"] if "theta_sat" in static_names else [])
        for sname in static_checks:
            vals = static_arr[static_names.index(sname)][valid_land]
            assert np.all(np.isfinite(vals)), f"Non-finite static values on valid_land for {sname}"

        dyn_mm = open_dynamic_base_memmap(compiled_dir, meta, mode="r")
        lst_mm = open_lst_4a_memmap(compiled_dir, meta, mode="r")

        scan_jobs: list[tuple[str, str]] = [("dyn", c) for c in dyn_channels] + [("lst", c) for c in lst_channels]
        tracker.stage(2, "Scanning dynamic & LST channels for NaN/Inf", total=len(scan_jobs))
        dsmap_day0_nans = 0
        for kind, cname in tracker.iter(
            scan_jobs, desc="Verifying channels", total=len(scan_jobs), item_label=lambda j: j[1]
        ):
            if kind == "dyn":
                c_idx = dyn_names.index(cname)
                if cname == "dSMAP_1d":
                    dsmap_day0_nans = int((~np.isfinite(dyn_mm[0, c_idx, :, :][valid_land])).sum())
                    for t0 in range(1, t_len, chunk_t):
                        sl = dyn_mm[t0 : min(t_len, t0 + chunk_t), c_idx, :, :][:, valid_land]
                        assert np.all(np.isfinite(sl)), f"Non-finite dSMAP_1d for t >= 1 on valid_land (t0={t0})"
                else:
                    for t0 in range(0, t_len, chunk_t):
                        sl = dyn_mm[t0 : min(t_len, t0 + chunk_t), c_idx, :, :][:, valid_land]
                        assert np.all(np.isfinite(sl)), f"Non-finite {cname} on valid_land (t0={t0})"
            else:
                c_idx = lst_names.index(cname)
                for t0 in range(0, t_len, chunk_t):
                    sl = lst_mm[t0 : min(t_len, t0 + chunk_t), c_idx, :, :][:, valid_land]
                    assert np.all(np.isfinite(sl)), f"Non-finite LST channel {cname} on valid_land (t0={t0})"

        tracker.stage(3, "Validating fold scalers & raw ksat_0_5")
        expected_30 = set(dyn_channels + lst_channels + static_channels)
        assert set(scalers.keys()) == {f"fold_{f}" for f in range(n_folds)}
        ksat_idx = static_names.index("ksat_0_5")
        folds_valid = np.where(valid_land, folds, -1)
        for f in range(n_folds):
            fk = f"fold_{f}"
            assert set(scalers[fk].keys()) == expected_30, f"Scaler channel mismatch in {fk}"
            for ch, st in scalers[fk].items():
                assert np.isfinite(st["mean"]) and np.isfinite(st["std"]) and st["std"] > 0, f"Bad scaler {fk}/{ch}"
            assert scalers[fk]["lst_imputed_mask"] == {"mean": 0.0, "std": 1.0}

            train_mask = (folds_valid >= 0) & (folds_valid != f)
            raw_ksat = static_arr[ksat_idx][train_mask]
            assert np.isclose(scalers[fk]["ksat_0_5"]["mean"], float(np.mean(raw_ksat)), atol=1e-4), (
                f"ksat_0_5 mean mismatch in {fk}: got {scalers[fk]['ksat_0_5']['mean']} vs raw {np.mean(raw_ksat)}"
            )
            assert np.isclose(scalers[fk]["ksat_0_5"]["std"], float(max(np.std(raw_ksat), 1e-6)), atol=1e-4), (
                f"ksat_0_5 std mismatch in {fk}"
            )

        tracker.stage(4, "Validating ground parquet, memmap, and fold isolation")
        obs_df = pl.read_parquet(out_dir / "ground_station_obs.parquet")
        excluded_all = set(cfg.ground.excluded_networks) | set(cfg.ground.cosmos_networks) | {"PBO_H2O", "COSMOS"}
        obs_nets = set(obs_df["network"].unique().to_list()) if obs_df.height > 0 else set()
        assert not (obs_nets & excluded_all), f"Excluded networks found in downscale obs: {obs_nets & excluded_all}"

        for net, dead_list in cfg.ground.dead_stations.items():
            if dead_list and obs_df.height > 0:
                hits = obs_df.filter(
                    (pl.col("network") == net)
                    & pl.col("station_id").str.to_lowercase().is_in([d.lower() for d in dead_list])
                ).height
                assert hits == 0, f"Found {hits} dead station records for {net}"

        if obs_df.height > 0:
            sm_lo, sm_hi = cfg.ground.sm_valid_range
            sm_vals = obs_df["soil_moisture"].to_numpy()
            assert np.all(np.isfinite(sm_vals)) and sm_vals.min() >= sm_lo and sm_vals.max() <= sm_hi
            non_null_ts = obs_df.filter(pl.col("soil_temp_c").is_not_null())
            if non_null_ts.height > 0:
                assert float(non_null_ts["soil_temp_c"].min()) >= cfg.ground.frozen_temp_thresh_c, (
                    "Found frozen soil observation in ground_station_obs.parquet"
                )

            rows_o = obs_df["row"].to_numpy()
            cols_o = obs_df["col"].to_numpy()
            assert np.all(valid_land[rows_o, cols_o]), "Found parquet obs outside valid_land_mask!"
            assert not np.any(water[rows_o, cols_o]), "Found parquet obs on water pixels!"

            multi_fold = (
                obs_df.group_by(["network", "station_id"])
                .agg(pl.col("fold").n_unique().alias("n_f"))
                .filter(pl.col("n_f") > 1)
            )
            assert multi_fold.height == 0, f"Stations spanning >1 spatial fold: {multi_fold.to_dicts()}"

        g_mm = np.memmap(out_dir / "ground_train.dat", dtype=np.float32, mode="r", shape=(t_len, h, w))
        if water.any():
            for t0 in range(0, t_len, chunk_t):
                assert np.isnan(g_mm[t0 : min(t_len, t0 + chunk_t)][:, water]).all(), (
                    "Found ground targets on water pixels in ground_train.dat!"
                )
        invalid_land = ~valid_land
        if invalid_land.any():
            for t0 in range(0, t_len, chunk_t):
                assert np.isnan(g_mm[t0 : min(t_len, t0 + chunk_t)][:, invalid_land]).all(), (
                    "Found ground targets outside valid_land_mask in ground_train.dat!"
                )

        finite_g_count = sum(
            int(np.isfinite(g_mm[t0 : min(t_len, t0 + chunk_t)]).sum()) for t0 in range(0, t_len, chunk_t)
        )
        pixel_daily = obs_df.group_by(["time_idx", "row", "col"]).agg(pl.col("soil_moisture").mean().cast(pl.Float32))
        assert finite_g_count == pixel_daily.height, (
            f"Pixel-day count mismatch: memmap={finite_g_count} vs parquet={pixel_daily.height}"
        )
        if pixel_daily.height > 0:
            mm_vals = g_mm[
                pixel_daily["time_idx"].to_numpy(),
                pixel_daily["row"].to_numpy(),
                pixel_daily["col"].to_numpy(),
            ]
            assert np.allclose(mm_vals, pixel_daily["soil_moisture"].to_numpy(), atol=1e-5), (
                "Value mismatch between ground_train.dat and ground_station_obs.parquet"
            )

        summary = _summarize_obs_counts(obs_df, n_folds)
        del dyn_mm, lst_mm, g_mm
        gc.collect()
        tracker.finish("Downscale dataset verification passed")

    print(
        f"VERIFY DOWNSCALE PASSED | Valid land px: {int(valid_land.sum()):,} | "
        f"dSMAP_1d Day-0 NaNs: {dsmap_day0_nans:,} (Day>=1 NaNs: 0) | "
        f"Obs: {summary['total_station_obs']:,} | Pixel-days: {summary['total_pixel_days']:,}"
    )
    print("Per-network summary:")
    for net, st in summary["by_network"].items():
        print(f"  - {net:<10s}: stations={st['stations']:>3d}, obs={st['station_obs']:>7,d}, pixel_days={st['pixel_days']:>7,d}")
    print("Per-fold x network breakdown:")
    for fk in sorted(summary["by_fold_network"].keys()):
        f_tot = summary["by_fold"][fk]
        parts = ", ".join(
            f"{n}(st={d['stations']}, pd={d['pixel_days']:,})"
            for n, d in sorted(summary["by_fold_network"][fk].items())
        )
        print(f"  - {fk}: total_st={f_tot['stations']}, total_pd={f_tot['pixel_days']:,} | {parts}")

    return {
        "valid_land_pixels": int(valid_land.sum()),
        "dsmap_1d_day0_nans": dsmap_day0_nans,
        "ground_summary": summary,
        "ksat_0_5_fold0": scalers["fold_0"]["ksat_0_5"],
    }
