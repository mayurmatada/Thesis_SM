"""Polars lazy pipeline compiling ISMN (and optional holdouts) -> Total_ground.parquet."""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl

from thesis_sm.config import PipelineConfig
from thesis_sm.data.ground_mesonet import derive_mesonet_parquet


def _collect_streaming(lf: pl.LazyFrame) -> pl.DataFrame:
    try:
        return lf.collect(engine="streaming")
    except TypeError:
        return lf.collect(streaming=True)


def _ts_parse_expr(schema_dtype: pl.DataType) -> pl.Expr:
    if schema_dtype in (pl.String, pl.Utf8):
        return pl.col("timestamp").str.to_datetime(time_zone="UTC", strict=False)
    if isinstance(schema_dtype, pl.Datetime) and schema_dtype.time_zone is None:
        return pl.col("timestamp").dt.replace_time_zone("UTC").cast(pl.Datetime("us", "UTC"))
    return pl.col("timestamp").dt.convert_time_zone("UTC").cast(pl.Datetime("us", "UTC"))


def _build_ismn_lazy(cfg: PipelineConfig) -> pl.LazyFrame:
    ismn_schema = pl.scan_parquet(cfg.ismn_parquet).collect_schema()
    ismn_cols = [
        "network",
        "station",
        "latitude",
        "longitude",
        "elevation_m",
        "depth_from_m",
        "depth_to_m",
        "sensor",
        "variable_code",
        "variable",
        "timestamp",
        "value",
        "ismn_flag",
        "provider_flag",
        "gap_before",
    ]
    target_min = cfg.time.target_minutes_utc()
    target_hh, target_mm = divmod(target_min, 60)
    win_start_min, win_end_min = cfg.time.overpass_minutes_utc()

    ismn_base = (
        pl.scan_parquet(cfg.ismn_parquet)
        .select(ismn_cols)
        .with_columns(
            [
                pl.col("network").cast(pl.String).str.strip_chars(),
                pl.col("station").cast(pl.String).str.strip_chars(),
                _ts_parse_expr(ismn_schema["timestamp"]).alias("timestamp"),
                pl.col("variable_code").cast(pl.String).str.to_lowercase().str.strip_chars().alias("_vcode"),
                pl.col("variable").cast(pl.String).str.to_lowercase().str.strip_chars().alias("_vname"),
                (pl.col("ismn_flag").cast(pl.String).str.strip_chars() == "G").alias("is_good"),
            ]
        )
        .filter(pl.col("timestamp").is_not_null())
        .with_columns(
            [
                pl.col("timestamp").dt.date().alias("utc_day"),
                (
                    (
                        pl.col("timestamp")
                        - (pl.col("timestamp").dt.truncate("1d") + pl.duration(hours=target_hh, minutes=target_mm))
                    )
                    .dt.total_seconds()
                    .cast(pl.Float32)
                    / 60.0
                ).alias("minutes_from_1230_utc"),
                (
                    pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
                    + pl.col("timestamp").dt.minute().cast(pl.Int32)
                ).alias("_tod_min"),
            ]
        )
        .with_columns([pl.col("minutes_from_1230_utc").abs().alias("abs_diff_target")])
    )

    is_sm_expr = pl.col("_vcode").is_in(["sm", "soil_moisture"]) | pl.col("_vname").str.contains("soil moisture")
    is_ts_expr = pl.col("_vcode").is_in(["ts", "soil_temperature"]) | pl.col("_vname").str.contains("soil temperature")

    if cfg.time.ismn_match_policy == "nearest":
        sm_daily_lf = (
            ismn_base.filter(is_sm_expr)
            .group_by(["network", "station", "depth_from_m", "depth_to_m", "utc_day"])
            .agg(pl.all().sort_by(["abs_diff_target", "is_good"], descending=[False, True]).first())
        )
        ts_daily_lf = (
            ismn_base.filter(is_ts_expr)
            .group_by(["network", "station", "utc_day"])
            .agg(
                pl.col("value")
                .cast(pl.Float32)
                .sort_by(["is_good", "abs_diff_target", "depth_from_m"], descending=[True, False, False])
                .first()
                .alias("soil_temp_c")
            )
        )
    else:
        # Quality-filtered window_mean over overpass_window_utc
        sm_daily_lf = (
            ismn_base.filter(
                is_sm_expr & (pl.col("_tod_min") >= win_start_min) & (pl.col("_tod_min") <= win_end_min)
            )
            .filter(pl.col("is_good"))
            .group_by(["network", "station", "depth_from_m", "depth_to_m", "utc_day"])
            .agg(
                [
                    pl.col("latitude").first(),
                    pl.col("longitude").first(),
                    pl.col("elevation_m").first(),
                    pl.col("minutes_from_1230_utc").mean().cast(pl.Float32).alias("minutes_from_1230_utc"),
                    pl.col("value").mean().cast(pl.Float32).alias("value"),
                    pl.lit(True).alias("is_good"),
                    pl.lit("G").alias("ismn_flag"),
                    pl.col("provider_flag").first(),
                    pl.col("sensor").first(),
                    pl.col("gap_before").any(),
                ]
            )
            .with_columns(
                (pl.col("utc_day").cast(pl.Datetime("us", "UTC")) + pl.duration(hours=target_hh, minutes=target_mm)).alias(
                    "timestamp"
                )
            )
        )
        ts_daily_lf = (
            ismn_base.filter(
                is_ts_expr & (pl.col("_tod_min") >= win_start_min) & (pl.col("_tod_min") <= win_end_min) & pl.col("is_good")
            )
            .group_by(["network", "station", "utc_day"])
            .agg(pl.col("value").mean().cast(pl.Float32).alias("soil_temp_c"))
        )

    ismn_joined_lf = sm_daily_lf.join(ts_daily_lf, on=["network", "station", "utc_day"], how="left")
    is_surface_expr = (pl.col("depth_from_m") <= cfg.ground.surface_max_depth_from_m) & (
        pl.col("depth_to_m") <= cfg.ground.surface_max_depth_to_m
    )

    if cfg.ground.primary_networks == "auto":
        role_expr = (
            pl.when(pl.col("network").is_in(cfg.ground.excluded_networks))
            .then(pl.lit("ismn_excluded"))
            .when(pl.col("network").is_in(cfg.ground.cosmos_networks))
            .then(pl.lit("ismn_cosmos_benchmark"))
            .when(is_surface_expr)
            .then(pl.lit("ismn_surface_train_eval"))
            .otherwise(pl.lit("ismn_deeper_other"))
        )
    else:
        role_expr = (
            pl.when(pl.col("network").is_in(cfg.ground.cosmos_networks))
            .then(pl.lit("ismn_cosmos_benchmark"))
            .when(pl.col("network").is_in(cfg.ground.primary_networks) & is_surface_expr)
            .then(pl.lit("ismn_surface_train_eval"))
            .otherwise(pl.lit("ismn_deeper_other"))
        )

    return ismn_joined_lf.select(
        [
            pl.lit("ISMN").cast(pl.String).alias("source"),
            pl.col("network").cast(pl.String),
            pl.col("station").cast(pl.String).alias("station_id"),
            pl.lit(-1).cast(pl.Int32).alias("station_num"),
            pl.col("latitude").cast(pl.Float32),
            pl.col("longitude").cast(pl.Float32),
            pl.col("elevation_m").cast(pl.Float32),
            pl.col("timestamp"),
            pl.col("minutes_from_1230_utc").cast(pl.Float32),
            pl.col("depth_from_m").cast(pl.Float32),
            pl.col("depth_to_m").cast(pl.Float32),
            pl.col("value").cast(pl.Float32).alias("soil_moisture"),
            pl.col("soil_temp_c").cast(pl.Float32),
            pl.lit(None).cast(pl.Float32).alias("fwi"),
            pl.lit(None).cast(pl.Float32).alias("matric_potential_kpa"),
            pl.col("is_good").cast(pl.Boolean).alias("qa_pass"),
            pl.col("ismn_flag").cast(pl.String).str.strip_chars(),
            pl.col("provider_flag").cast(pl.String).str.strip_chars(),
            pl.col("sensor").cast(pl.String).str.strip_chars(),
            pl.col("gap_before").fill_null(False).cast(pl.Boolean),
            pl.lit(None).cast(pl.String).alias("climate_division"),
            pl.lit(None).cast(pl.String).alias("soil_texture_5cm"),
            pl.lit(None).cast(pl.Float32).alias("tair_c"),
            pl.lit(None).cast(pl.Float32).alias("relh_pct"),
            pl.lit(None).cast(pl.Float32).alias("rain_mm"),
            pl.lit(None).cast(pl.Float32).alias("srad_wm2"),
            pl.lit(None).cast(pl.Float32).alias("vpd_kpa"),
            role_expr.cast(pl.String).alias("dataset_role"),
        ]
    )


def _build_mesonet_lazy(derived_parquet: Path, dataset_role: str, target_min: int) -> pl.LazyFrame:
    target_hh, target_mm = divmod(target_min, 60)
    meso_cols = [
        "DATE",
        "TIME",
        "STID",
        "STNM",
        "NLAT",
        "ELON",
        "ELEV",
        "CDIV",
        "TEXT5",
        "VWC_05",
        "FWI_05",
        "MP_05_kPa",
        "TS05",
        "SM_QA_PASS_05",
        "TAIR",
        "RELH",
        "RAIN",
        "SRAD",
        "VPD_kPa",
    ]
    meso_ts_expr = (
        (pl.col("DATE").cast(pl.String).str.strip_chars() + " " + pl.col("TIME").cast(pl.String).str.strip_chars())
        .str.to_datetime("%Y-%m-%d %H:%M", strict=False)
        .dt.replace_time_zone("UTC")
        .cast(pl.Datetime("us", "UTC"))
    )
    return (
        pl.scan_parquet(derived_parquet)
        .select(meso_cols)
        .with_columns(meso_ts_expr.alias("timestamp"))
        .filter(pl.col("timestamp").is_not_null())
        .select(
            [
                pl.lit("Mesonet").cast(pl.String).alias("source"),
                pl.lit("Mesonet").cast(pl.String).alias("network"),
                pl.col("STID").cast(pl.String).str.strip_chars().alias("station_id"),
                pl.col("STNM").fill_null(-1).cast(pl.Int32).alias("station_num"),
                pl.col("NLAT").cast(pl.Float32).alias("latitude"),
                pl.col("ELON").cast(pl.Float32).alias("longitude"),
                pl.col("ELEV").cast(pl.Float32).alias("elevation_m"),
                pl.col("timestamp"),
                (
                    (
                        pl.col("timestamp")
                        - (pl.col("timestamp").dt.truncate("1d") + pl.duration(hours=target_hh, minutes=target_mm))
                    )
                    .dt.total_seconds()
                    .cast(pl.Float32)
                    / 60.0
                ).alias("minutes_from_1230_utc"),
                pl.lit(0.05).cast(pl.Float32).alias("depth_from_m"),
                pl.lit(0.05).cast(pl.Float32).alias("depth_to_m"),
                pl.col("VWC_05").cast(pl.Float32).alias("soil_moisture"),
                pl.col("TS05").cast(pl.Float32).alias("soil_temp_c"),
                pl.col("FWI_05").cast(pl.Float32).alias("fwi"),
                pl.col("MP_05_kPa").cast(pl.Float32).alias("matric_potential_kpa"),
                pl.col("SM_QA_PASS_05").fill_null(False).cast(pl.Boolean).alias("qa_pass"),
                pl.lit(None).cast(pl.String).alias("ismn_flag"),
                pl.lit(None).cast(pl.String).alias("provider_flag"),
                pl.lit("CSI-229L").cast(pl.String).alias("sensor"),
                pl.lit(False).cast(pl.Boolean).alias("gap_before"),
                pl.col("CDIV").cast(pl.String).alias("climate_division"),
                pl.col("TEXT5").cast(pl.String).alias("soil_texture_5cm"),
                pl.col("TAIR").cast(pl.Float32).alias("tair_c"),
                pl.col("RELH").cast(pl.Float32).alias("relh_pct"),
                pl.col("RAIN").cast(pl.Float32).alias("rain_mm"),
                pl.col("SRAD").cast(pl.Float32).alias("srad_wm2"),
                pl.col("VPD_kPa").cast(pl.Float32).alias("vpd_kpa"),
                pl.lit(dataset_role).cast(pl.String).alias("dataset_role"),
            ]
        )
    )


def compile_total_ground(cfg: PipelineConfig, overwrite: bool = False) -> Path:
    """Combine ISMN (and any configured optional holdouts) -> Total_ground.parquet."""
    out_path = cfg.total_ground_parquet
    if not overwrite and out_path.exists() and out_path.stat().st_size > 0:
        print(f"[SKIP] {out_path} already exists.")
        return out_path
    if not cfg.ismn_parquet.exists():
        raise FileNotFoundError(f"Missing ISMN parquet: {cfg.ismn_parquet}. Run compile-ismn first.")

    lazy_frames: list[pl.LazyFrame] = [_build_ismn_lazy(cfg)]
    target_min = cfg.time.target_minutes_utc()

    for holdout in cfg.ground.extra_holdouts:
        if holdout.kind == "oklahoma_mesonet":
            derived = holdout.derived_parquet
            if derived is None:
                continue
            if not derived.exists():
                if holdout.raw_parquet and holdout.geoinfo_csv and holdout.raw_parquet.exists() and holdout.geoinfo_csv.exists():
                    derive_mesonet_parquet(holdout.raw_parquet, holdout.geoinfo_csv, derived, overwrite=overwrite)
                elif holdout.optional:
                    print(f"[SKIP] Optional holdout {holdout.name!r} files not found.")
                    continue
                else:
                    raise FileNotFoundError(f"Missing required holdout {holdout.name!r}: {derived}")
            lazy_frames.append(_build_mesonet_lazy(derived, holdout.dataset_role, target_min))
        elif holdout.kind == "standardized_parquet":
            if holdout.derived_parquet and holdout.derived_parquet.exists():
                lazy_frames.append(
                    pl.scan_parquet(holdout.derived_parquet).with_columns(
                        pl.lit(holdout.dataset_role).cast(pl.String).alias("dataset_role")
                    )
                )
            elif holdout.optional:
                print(f"[SKIP] Optional holdout {holdout.name!r} not found.")
            else:
                raise FileNotFoundError(f"Missing required holdout {holdout.name!r}: {holdout.derived_parquet}")

    west, south, east, north = cfg.region.bbox
    study_start_lit = (
        pl.lit(f"{cfg.time.start_date} 00:00:00").str.to_datetime(time_zone="UTC").cast(pl.Datetime("us", "UTC"))
    )
    study_end_lit = (
        pl.lit(f"{cfg.time.end_date} 23:59:59").str.to_datetime(time_zone="UTC").cast(pl.Datetime("us", "UTC"))
    )
    win_start_min, win_end_min = cfg.time.overpass_minutes_utc()

    dead_expr = pl.lit(False)
    for net, stations in cfg.ground.dead_stations.items():
        if stations:
            dead_expr = dead_expr | (
                (pl.col("network") == net)
                & pl.col("station_id").str.to_lowercase().is_in([s.lower() for s in stations])
            )

    sm_lo, sm_hi = cfg.ground.sm_valid_range
    tod_min_expr = pl.col("timestamp").dt.hour().cast(pl.Int32) * 60 + pl.col("timestamp").dt.minute().cast(pl.Int32)

    total_lf = (
        pl.concat(lazy_frames, how="vertical")
        .with_columns(
            [
                pl.col("timestamp").dt.date().alias("date"),
                (
                    (pl.col("latitude") >= south)
                    & (pl.col("latitude") <= north)
                    & (pl.col("longitude") >= west)
                    & (pl.col("longitude") <= east)
                ).alias("in_bounding_box"),
                (
                    (pl.col("timestamp") >= study_start_lit) & (pl.col("timestamp") <= study_end_lit)
                ).alias("in_study_window"),
                ((tod_min_expr >= win_start_min) & (tod_min_expr <= win_end_min)).alias("in_smap_overpass_window"),
                (pl.col("soil_temp_c").is_not_null() & (pl.col("soil_temp_c") < cfg.ground.frozen_temp_thresh_c)).alias(
                    "is_frozen"
                ),
                dead_expr.alias("is_dead_node"),
            ]
        )
        .with_columns(
            [
                (
                    pl.col("qa_pass")
                    & (~pl.col("is_frozen"))
                    & (~pl.col("is_dead_node"))
                    & pl.col("soil_moisture").is_not_null()
                    & (pl.col("soil_moisture") >= sm_lo)
                    & (pl.col("soil_moisture") <= sm_hi)
                ).alias("is_valid_surface")
            ]
        )
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        total_lf.sink_parquet(tmp_path, compression="zstd")
    except Exception:
        _collect_streaming(total_lf).write_parquet(tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)

    file_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"Saved: {out_path} ({file_mb:.2f} MB)")
    return out_path
