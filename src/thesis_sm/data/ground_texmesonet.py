"""Public-S3 scraper for TexMesonet (TWDB + WTM) 5 cm soil moisture and temperature."""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import re
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
import requests
from requests.adapters import HTTPAdapter

from thesis_sm.progress import ProgressTracker

S3_BUCKET_URL = "https://s3.amazonaws.com/midgewater.twdb.texas.gov"
HISTORICAL_PREFIX = "texmesonet/Historical Data/"
BY_VARIABLE_PREFIX = f"{HISTORICAL_PREFIX}Raw Data (Tier 0)/ByVariable/"
BY_STATION_PREFIX = f"{HISTORICAL_PREFIX}Raw Data (Tier 0)/ByStation/"

METADATA_KEYS: dict[str, str] = {
    "TWDB": f"{HISTORICAL_PREFIX}TWDB Stations Metadata.csv",
    "WTM": f"{HISTORICAL_PREFIX}WTM Stations Metadata.csv",
}

DEFAULT_SENSORS: dict[str, str] = {
    "TWDB": "CS655",
    "WTM": "WTM_Dielectric",
}

MISSING_SENTINELS = {-999.0, -9999.0, -999.9, -9999.9, 9999.0, -7999.0}
PROGRESS_LOG_PATH = Path("/tmp/thesis_sm_progress.log")

STANDARDIZED_SCHEMA: dict[str, pl.DataType] = {
    "source": pl.String,
    "network": pl.String,
    "station_id": pl.String,
    "station_num": pl.Int32,
    "latitude": pl.Float32,
    "longitude": pl.Float32,
    "elevation_m": pl.Float32,
    "timestamp": pl.Datetime("us", "UTC"),
    "minutes_from_1230_utc": pl.Float32,
    "depth_from_m": pl.Float32,
    "depth_to_m": pl.Float32,
    "soil_moisture": pl.Float32,
    "soil_temp_c": pl.Float32,
    "fwi": pl.Float32,
    "matric_potential_kpa": pl.Float32,
    "qa_pass": pl.Boolean,
    "ismn_flag": pl.String,
    "provider_flag": pl.String,
    "sensor": pl.String,
    "gap_before": pl.Boolean,
    "climate_division": pl.String,
    "soil_texture_5cm": pl.String,
    "tair_c": pl.Float32,
    "relh_pct": pl.Float32,
    "rain_mm": pl.Float32,
    "srad_wm2": pl.Float32,
    "vpd_kpa": pl.Float32,
}


def _http_get_with_retry(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
    max_retries: int = 6,
) -> requests.Response:
    """GET a URL with exponential backoff on transient HTTP/network failures."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code} for {url}", response=resp)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(min(30.0, 1.0 * (2**attempt)))
    assert last_exc is not None
    raise last_exc


def _xml_tag_local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def list_s3_prefix(
    prefix: str,
    delimiter: str | None = "/",
    session: requests.Session | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """List prefixes and objects in the public TexMesonet S3 bucket via ListObjectsV2."""
    own_session = session is None
    sess = session or requests.Session()
    common_prefixes: list[str] = []
    contents: list[dict[str, Any]] = []
    continuation_token: str | None = None

    try:
        while True:
            params: dict[str, str] = {"list-type": "2", "prefix": prefix}
            if delimiter is not None:
                params["delimiter"] = delimiter
            if continuation_token:
                params["continuation-token"] = continuation_token

            resp = _http_get_with_retry(sess, S3_BUCKET_URL, params=params)
            root = ET.fromstring(resp.content)

            is_truncated = False
            next_token: str | None = None

            for elem in root:
                local = _xml_tag_local(elem.tag)
                if local == "CommonPrefixes":
                    for child in elem:
                        if _xml_tag_local(child.tag) == "Prefix" and child.text:
                            common_prefixes.append(child.text)
                elif local == "Contents":
                    item: dict[str, Any] = {}
                    for child in elem:
                        clocal = _xml_tag_local(child.tag)
                        text = child.text or ""
                        if clocal == "Key":
                            item["key"] = text
                        elif clocal == "Size":
                            item["size"] = int(text) if text.isdigit() else 0
                        elif clocal == "ETag":
                            item["etag"] = text.strip('"')
                        elif clocal == "LastModified":
                            item["last_modified"] = text
                    if "key" in item:
                        contents.append(item)
                elif local == "IsTruncated":
                    is_truncated = (elem.text or "").strip().lower() == "true"
                elif local == "NextContinuationToken":
                    next_token = (elem.text or "").strip() or None

            if not is_truncated or not next_token:
                break
            continuation_token = next_token
    finally:
        if own_session:
            sess.close()

    return common_prefixes, contents


def _s3_object_url(key: str) -> str:
    quoted = urllib.parse.quote(key.lstrip("/"), safe="/")
    return f"{S3_BUCKET_URL}/{quoted}"


def _pick_column(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    norm = {re.sub(r"[^a-z0-9]+", "", c.lower()): c for c in columns}
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]+", "", cand.lower())
        if key in norm:
            return norm[key]
    for c in columns:
        low = c.lower()
        for cand in candidates:
            if cand.lower() in low:
                return c
    return None


def _harmonize_metadata_df(raw_df: pd.DataFrame, network: str) -> pd.DataFrame:
    cols = list(raw_df.columns)
    id_col = _pick_column(cols, ["station_id", "stationid", "station code", "code", "stid", "id", "station"])
    name_col = _pick_column(cols, ["station_name", "stationname", "name", "site name", "station"])
    lat_col = _pick_column(cols, ["latitude", "lat", "nlat"])
    lon_col = _pick_column(cols, ["longitude", "lon", "long", "elon"])
    elev_col = _pick_column(cols, ["elevation_m", "elevation (m)", "elevation", "elev", "altitude"])
    sensor_col = _pick_column(cols, ["sensor", "soil sensor", "vwc sensor", "probe", "instrument"])

    if id_col is None and name_col is None:
        raise ValueError(f"Could not find station identifier column in {network} metadata: {cols}")
    if lat_col is None or lon_col is None:
        raise ValueError(f"Could not find latitude/longitude columns in {network} metadata: {cols}")

    station_id = (
        raw_df[id_col].astype("string").str.strip()
        if id_col is not None
        else raw_df[name_col].astype("string").str.strip()
    )
    station_name = (
        raw_df[name_col].astype("string").str.strip()
        if name_col is not None
        else station_id
    )
    station_id = station_id.fillna(station_name)
    station_name = station_name.fillna(station_id)

    elev = pd.to_numeric(raw_df[elev_col], errors="coerce") if elev_col is not None else pd.Series(np.nan, index=raw_df.index)
    if elev_col is not None and re.search(r"\b(ft|feet)\b", elev_col.lower()):
        elev = elev * 0.3048

    if sensor_col is not None:
        sensor = raw_df[sensor_col].astype("string").str.strip()
        sensor = sensor.where(sensor.notna() & (sensor != ""), DEFAULT_SENSORS.get(network, network))
    else:
        sensor = pd.Series(DEFAULT_SENSORS.get(network, network), index=raw_df.index, dtype="string")

    out = pd.DataFrame(
        {
            "network": pd.Series(network, index=raw_df.index, dtype="string"),
            "station_id": station_id.astype("string"),
            "station_name": station_name.astype("string"),
            "latitude": pd.to_numeric(raw_df[lat_col], errors="coerce").astype("float32"),
            "longitude": pd.to_numeric(raw_df[lon_col], errors="coerce").astype("float32"),
            "elevation_m": elev.astype("float32"),
            "sensor": sensor.astype("string"),
        }
    )
    out = out.dropna(subset=["station_id", "latitude", "longitude"]).drop_duplicates(
        subset=["network", "station_id"], keep="first"
    )
    return out.reset_index(drop=True)


def fetch_texmesonet_metadata(
    out_dir: Path,
    networks: Sequence[str] = ("TWDB", "WTM"),
    overwrite: bool = False,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Download and harmonize TWDB & WTM station metadata into Parquet + CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / "texmesonet_stations.parquet"
    csv_path = out_dir / "texmesonet_stations.csv"
    req_nets = [n.upper() for n in networks]

    if not overwrite and pq_path.exists() and pq_path.stat().st_size > 0:
        existing = pd.read_parquet(pq_path)
        if set(req_nets).issubset(set(existing["network"].astype(str).unique())):
            return existing[existing["network"].isin(req_nets)].reset_index(drop=True)

    own_session = session is None
    sess = session or requests.Session()
    frames: list[pd.DataFrame] = []
    try:
        for net in req_nets:
            key = METADATA_KEYS.get(net)
            if key is None:
                raise ValueError(f"Unsupported TexMesonet network {net!r}. Expected one of {list(METADATA_KEYS)}.")
            resp = _http_get_with_retry(sess, _s3_object_url(key))
            raw_df = pd.read_csv(io.BytesIO(resp.content))
            frames.append(_harmonize_metadata_df(raw_df, net))
    finally:
        if own_session:
            sess.close()

    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["network", "station_id", "station_name", "latitude", "longitude", "elevation_m", "sensor"]
    )
    tmp_pq = pq_path.with_name(pq_path.name + ".tmp")
    merged.to_parquet(tmp_pq, index=False, compression="zstd")
    os.replace(tmp_pq, pq_path)
    merged.to_csv(csv_path, index=False)
    return merged


def _match_variable_folder(folders: Sequence[str], kind: str) -> str | None:
    """Find the 5 cm VWC or 5 cm soil temperature folder among ByVariable prefixes."""
    for folder in folders:
        name = folder.rstrip("/").rsplit("/", 1)[-1].lower()
        has_5cm = "5 cm" in name or "5cm" in name or "0.05" in name
        if not has_5cm:
            continue
        if kind == "vwc" and ("volumetric" in name or "vwc" in name or "water content" in name or "moisture" in name):
            return folder
        if kind == "ts" and ("temperature" in name or "temp" in name):
            return folder
    return None


def _detect_csv_schema_hints(columns: Sequence[str], sample_df: pd.DataFrame) -> dict[str, Any]:
    """Infer timestamp timezone, VWC units, and soil temperature units from CSV headers & sample values."""
    ts_col = _pick_column(
        columns,
        ["date_time_utc", "datetime_utc", "timestamp_utc", "utc", "timestamp", "datetime", "date_time", "time", "date"],
    )
    vwc_col = _pick_column(
        columns,
        ["soil volumetric water content 5 cm", "vwc_5cm", "vwc", "soil moisture", "volumetric water content", "sm"],
    )
    ts_temp_col = _pick_column(
        columns,
        ["soil temperature 5 cm", "soil_temp_5cm", "soil temp", "soil temperature", "ts05", "ts"],
    )

    tz_hint = "UTC"
    if ts_col is not None:
        low_ts = ts_col.lower()
        if "cst" in low_ts or "cdt" in low_ts or "central" in low_ts or "local" in low_ts or "america/chicago" in low_ts:
            tz_hint = "America/Chicago"
        elif "utc" in low_ts or "gmt" in low_ts:
            tz_hint = "UTC"
        elif not sample_df.empty and ts_col in sample_df.columns:
            sample_vals = sample_df[ts_col].dropna().astype(str).head(5).tolist()
            if any(re.search(r"(Z|[+-]\d{2}:?\d{2})$", v.strip()) for v in sample_vals):
                tz_hint = "tz_aware"

    vwc_unit = "m3/m3"
    if vwc_col is not None:
        low_v = vwc_col.lower()
        if "%" in low_v or "pct" in low_v or "percent" in low_v:
            vwc_unit = "%"
        elif not sample_df.empty and vwc_col in sample_df.columns:
            vals = pd.to_numeric(sample_df[vwc_col], errors="coerce").dropna()
            vals = vals[~vals.isin(MISSING_SENTINELS)]
            if not vals.empty and float(vals.median()) > 1.5:
                vwc_unit = "%"

    temp_unit = "C"
    if ts_temp_col is not None:
        low_t = ts_temp_col.lower()
        if "f)" in low_t or "degf" in low_t or "°f" in low_t or "fahrenheit" in low_t or low_t.endswith("_f"):
            temp_unit = "F"
        elif "c)" in low_t or "degc" in low_t or "°c" in low_t or "celsius" in low_t or low_t.endswith("_c"):
            temp_unit = "C"

    return {
        "timestamp_col": ts_col,
        "vwc_col": vwc_col,
        "soil_temp_col": ts_temp_col,
        "timezone": tz_hint,
        "vwc_unit": vwc_unit,
        "temp_unit": temp_unit,
    }


def _fetch_sample_csv_head(session: requests.Session, key: str, max_bytes: int = 10240) -> pd.DataFrame:
    resp = _http_get_with_retry(session, _s3_object_url(key), headers={"Range": f"bytes=0-{max_bytes - 1}"})
    raw = resp.content[:max_bytes]
    text = raw.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    if len(lines) > 2 and len(resp.content) >= max_bytes:
        # Drop potentially truncated final line from Range request
        lines = lines[:-1]
    if not lines:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO("\n".join(lines)))


def probe_texmesonet_schema(
    networks: Sequence[str] = ("TWDB", "WTM"),
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Inspect ListObjectsV2 variable folders and sample ~10 KB CSVs to verify columns, TZ, and units."""
    own_session = session is None
    sess = session or requests.Session()
    report: dict[str, Any] = {}
    try:
        for net in [n.upper() for n in networks]:
            var_prefixes, _ = list_s3_prefix(f"{BY_VARIABLE_PREFIX}{net}/", delimiter="/", session=sess)
            vwc_folder = _match_variable_folder(var_prefixes, "vwc")
            ts_folder = _match_variable_folder(var_prefixes, "ts")
            sample_info: dict[str, Any] = {
                "by_variable_folders": var_prefixes,
                "vwc_folder": vwc_folder,
                "soil_temp_folder": ts_folder,
                "samples": {},
            }

            for label, folder in [("vwc", vwc_folder), ("soil_temp", ts_folder)]:
                if folder is None:
                    continue
                _, objs = list_s3_prefix(folder, delimiter=None, session=sess)
                csv_objs = [o for o in objs if o["key"].lower().endswith(".csv")]
                if not csv_objs:
                    continue
                sample_key = csv_objs[0]["key"]
                sample_df = _fetch_sample_csv_head(sess, sample_key)
                hints = _detect_csv_schema_hints(list(sample_df.columns), sample_df)
                sample_info["samples"][label] = {
                    "key": sample_key,
                    "columns": list(sample_df.columns),
                    "n_sample_rows": int(len(sample_df)),
                    **hints,
                }

            if not sample_info["samples"]:
                _, st_objs = list_s3_prefix(f"{BY_STATION_PREFIX}{net}/", delimiter="/", session=sess)
                st_prefixes, _ = list_s3_prefix(f"{BY_STATION_PREFIX}{net}/", delimiter="/", session=sess)
                if st_prefixes:
                    _, objs = list_s3_prefix(st_prefixes[0], delimiter=None, session=sess)
                    csv_objs = [o for o in objs if o["key"].lower().endswith(".csv")]
                    if csv_objs:
                        sample_key = csv_objs[0]["key"]
                        sample_df = _fetch_sample_csv_head(sess, sample_key)
                        hints = _detect_csv_schema_hints(list(sample_df.columns), sample_df)
                        sample_info["samples"]["by_station"] = {
                            "key": sample_key,
                            "columns": list(sample_df.columns),
                            "n_sample_rows": int(len(sample_df)),
                            **hints,
                        }
            report[net] = sample_info
    finally:
        if own_session:
            sess.close()
    return report


def _parse_timestamps_utc(series: pd.Series, tz_hint: str) -> pd.Series:
    if tz_hint == "tz_aware":
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
        return parsed.dt.as_unit("us")

    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.dt.tz is not None:
        return parsed.dt.tz_convert("UTC").dt.as_unit("us")
    if tz_hint == "America/Chicago":
        localized = parsed.dt.tz_localize("America/Chicago", ambiguous="NaT", nonexistent="NaT")
        return localized.dt.tz_convert("UTC").dt.as_unit("us")
    return parsed.dt.tz_localize("UTC").dt.as_unit("us")


def _clean_numeric(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").astype("float64")
    vals = vals.where(~vals.isin(MISSING_SENTINELS), np.nan)
    return vals


def _parse_overpass_window(overpass_window_utc: tuple[str, str] | None) -> tuple[int, int] | None:
    if overpass_window_utc is None:
        return None
    s_hh, s_mm = [int(x) for x in overpass_window_utc[0].split(":")]
    e_hh, e_mm = [int(x) for x in overpass_window_utc[1].split(":")]
    return s_hh * 60 + s_mm, e_hh * 60 + e_mm


def _filter_overpass_window(df: pd.DataFrame, window_mins: tuple[int, int] | None) -> pd.DataFrame:
    if window_mins is None or df.empty:
        return df
    lo, hi = window_mins
    tod = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    return df[(tod >= lo) & (tod <= hi)].copy()


def _parse_by_variable_csv_polars(
    raw_bytes: bytes,
    kind: str,
    network: str,
    window_mins: tuple[int, int] | None,
) -> pl.DataFrame:
    empty_schema: dict[str, pl.DataType] = {
        "network": pl.String,
        "station_id": pl.String,
        "timestamp": pl.Datetime("us", "UTC"),
        kind: pl.Float32,
        "provider_flag": pl.String,
        "_csv_lat": pl.Float32,
        "_csv_lon": pl.Float32,
    }
    head_lines = raw_bytes[:65536].splitlines()[:55]
    if len(head_lines) < 2:
        return pl.DataFrame(schema=empty_schema)

    sample_df = pd.read_csv(io.BytesIO(b"\n".join(head_lines)))
    if sample_df.empty:
        return pl.DataFrame(schema=empty_schema)

    cols = list(sample_df.columns)
    hints = _detect_csv_schema_hints(cols, sample_df)
    ts_col = hints["timestamp_col"]
    st_col = _pick_column(cols, ["station_id", "stationid", "station", "stid", "site", "station_name", "name"])
    flag_col = _pick_column(cols, ["flag", "qc_flag", "qa_flag", "quality", "provider_flag", "status"])
    lat_col = _pick_column(cols, ["latitude", "lat"])
    lon_col = _pick_column(cols, ["longitude", "lon", "lng"])

    if ts_col is None or st_col is None:
        return pl.DataFrame(schema=empty_schema)

    if kind == "soil_moisture":
        val_col = hints["vwc_col"] or _pick_column(cols, ["value", "reading", "measurement", "val"])
    else:
        val_col = hints["soil_temp_col"] or _pick_column(cols, ["value", "reading", "measurement", "val"])

    if val_col is None:
        return pl.DataFrame(schema=empty_schema)

    needed_cols = list(dict.fromkeys(c for c in (st_col, ts_col, val_col, flag_col, lat_col, lon_col) if c is not None))
    schema_overrides = {c: pl.String for c in (st_col, ts_col, flag_col) if c is not None}
    df = pl.read_csv(
        io.BytesIO(raw_bytes),
        columns=needed_cols,
        infer_schema_length=200,
        ignore_errors=True,
        try_parse_dates=False,
        schema_overrides=schema_overrides,
    )
    if df.is_empty():
        return pl.DataFrame(schema=empty_schema)

    ts_raw = pl.col(ts_col).str.strip_chars()
    tz_hint = hints["timezone"]
    sample_ts_vals = sample_df[ts_col].dropna().astype(str).head(5).tolist() if ts_col in sample_df.columns else []
    has_tz_offset = any(re.search(r"(Z|[+-]\d{2}:?\d{2})$", v.strip()) for v in sample_ts_vals)
    if tz_hint == "tz_aware" or has_tz_offset:
        ts_expr = ts_raw.str.to_datetime(time_unit="us", time_zone="UTC", strict=False)
    elif tz_hint == "America/Chicago":
        ts_expr = (
            ts_raw.str.to_datetime(time_unit="us", strict=False)
            .dt.replace_time_zone("America/Chicago", ambiguous="null", non_existent="null")
            .dt.convert_time_zone("UTC")
        )
    else:
        ts_expr = ts_raw.str.to_datetime(time_unit="us", strict=False).dt.replace_time_zone("UTC")

    sentinels = list(MISSING_SENTINELS)
    val_num = pl.col(val_col).cast(pl.Float64, strict=False)
    val_clean = pl.when(val_num.is_in(sentinels)).then(None).otherwise(val_num)
    if kind == "soil_moisture" and hints["vwc_unit"] == "%":
        val_clean = val_clean / 100.0
    elif kind == "soil_temp_c" and hints["temp_unit"] == "F":
        val_clean = (val_clean - 32.0) * (5.0 / 9.0)

    exprs: list[pl.Expr] = [
        pl.lit(network).cast(pl.String).alias("network"),
        pl.col(st_col).cast(pl.String).str.strip_chars().alias("station_id"),
        ts_expr.alias("timestamp"),
        val_clean.cast(pl.Float32).alias(kind),
        (
            pl.col(flag_col).cast(pl.String).str.strip_chars().fill_null("OK").alias("provider_flag")
            if flag_col is not None
            else pl.lit("OK").cast(pl.String).alias("provider_flag")
        ),
        (
            pl.when(pl.col(lat_col).cast(pl.Float64, strict=False).is_in(sentinels))
            .then(None)
            .otherwise(pl.col(lat_col).cast(pl.Float64, strict=False))
            .cast(pl.Float32)
            .alias("_csv_lat")
            if lat_col is not None
            else pl.lit(None, dtype=pl.Float32).alias("_csv_lat")
        ),
        (
            pl.when(pl.col(lon_col).cast(pl.Float64, strict=False).is_in(sentinels))
            .then(None)
            .otherwise(pl.col(lon_col).cast(pl.Float64, strict=False))
            .cast(pl.Float32)
            .alias("_csv_lon")
            if lon_col is not None
            else pl.lit(None, dtype=pl.Float32).alias("_csv_lon")
        ),
    ]

    out = df.select(exprs)
    if out["timestamp"].null_count() == out.height and out.height > 0:
        # Fallback to pandas parser for non-ISO timestamp formats
        fallback_ts = _parse_timestamps_utc(df[ts_col].to_pandas(), tz_hint)
        out = out.with_columns(pl.Series("timestamp", fallback_ts).cast(pl.Datetime("us", "UTC")))

    out = out.filter(pl.col("station_id").is_not_null() & pl.col("timestamp").is_not_null())
    if window_mins is not None and not out.is_empty():
        lo, hi = window_mins
        tod = pl.col("timestamp").dt.hour().cast(pl.Int32) * 60 + pl.col("timestamp").dt.minute().cast(pl.Int32)
        out = out.filter((tod >= lo) & (tod <= hi))
    return out


def _parse_by_variable_csv(
    raw_bytes: bytes,
    kind: str,
    network: str,
    window_mins: tuple[int, int] | None,
) -> pd.DataFrame:
    return _parse_by_variable_csv_polars(raw_bytes, kind, network, window_mins).to_pandas()


def _parse_by_station_csv(
    raw_bytes: bytes,
    station_id_hint: str,
    network: str,
    window_mins: tuple[int, int] | None,
) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw_bytes))
    if df.empty:
        return pd.DataFrame(columns=["network", "station_id", "timestamp", "soil_moisture", "soil_temp_c", "provider_flag"])

    cols = list(df.columns)
    hints = _detect_csv_schema_hints(cols, df.head(50))
    ts_col = hints["timestamp_col"]
    st_col = _pick_column(cols, ["station_id", "stationid", "station", "stid"])
    flag_col = _pick_column(cols, ["flag", "qc_flag", "qa_flag", "quality", "provider_flag", "status"])
    vwc_col = hints["vwc_col"]
    temp_col = hints["soil_temp_col"]

    if ts_col is None or (vwc_col is None and temp_col is None):
        return pd.DataFrame(columns=["network", "station_id", "timestamp", "soil_moisture", "soil_temp_c", "provider_flag"])

    ts_utc = _parse_timestamps_utc(df[ts_col], hints["timezone"])
    if vwc_col is not None:
        sm = _clean_numeric(df[vwc_col])
        if hints["vwc_unit"] == "%":
            sm = sm / 100.0
    else:
        sm = pd.Series(np.nan, index=df.index, dtype="float32")

    if temp_col is not None:
        st = _clean_numeric(df[temp_col])
        if hints["temp_unit"] == "F":
            st = (st - 32.0) * (5.0 / 9.0)
    else:
        st = pd.Series(np.nan, index=df.index, dtype="float32")

    out = pd.DataFrame(
        {
            "network": network,
            "station_id": (
                df[st_col].astype("string").str.strip()
                if st_col is not None
                else pd.Series(station_id_hint, index=df.index, dtype="string")
            ),
            "timestamp": ts_utc,
            "soil_moisture": sm.astype("float32"),
            "soil_temp_c": st.astype("float32"),
            "provider_flag": (
                df[flag_col].astype("string").str.strip().fillna("OK")
                if flag_col is not None
                else pd.Series("OK", index=df.index, dtype="string")
            ),
        }
    )
    out = out.dropna(subset=["station_id", "timestamp"])
    return _filter_overpass_window(out, window_mins)


def _extract_year_month(key: str) -> tuple[int, int] | None:
    m = re.search(r"/(20\d{2})/(\d{2})/[^/]+\.csv$", key)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = re.search(r"_(20\d{2})_(\d{2})\.csv$", key)
    if m2:
        return int(m2.group(1)), int(m2.group(2))
    return None


def _to_standardized_polars_from_pl(df: pl.DataFrame, meta_df: pd.DataFrame) -> pl.DataFrame:
    """Join station metadata in Polars and emit exact standardized_parquet schema."""
    if df.is_empty():
        return pl.DataFrame(schema=STANDARDIZED_SCHEMA)

    meta_cols = [c for c in ("network", "station_id", "station_name", "latitude", "longitude", "elevation_m", "sensor") if c in meta_df.columns]
    meta_pl = pl.from_pandas(meta_df[meta_cols]).with_columns(
        [
            pl.col("network").cast(pl.String),
            pl.col("station_id").cast(pl.String),
            pl.col("latitude").cast(pl.Float32),
            pl.col("longitude").cast(pl.Float32),
            pl.col("elevation_m").cast(pl.Float32),
            pl.col("sensor").cast(pl.String),
        ]
    )

    joined = df.join(
        meta_pl.select(["network", "station_id", "latitude", "longitude", "elevation_m", "sensor"]),
        on=["network", "station_id"],
        how="left",
    )

    if "station_name" in meta_pl.columns:
        name_lookup = (
            meta_pl.filter(pl.col("station_name").is_not_null())
            .with_columns(pl.col("station_name").cast(pl.String).str.strip_chars().str.to_lowercase().alias("_name_key"))
            .unique(subset=["network", "_name_key"], keep="first")
            .select(
                [
                    "network",
                    "_name_key",
                    pl.col("station_id").alias("_meta_station_id"),
                    pl.col("latitude").alias("_meta_lat"),
                    pl.col("longitude").alias("_meta_lon"),
                    pl.col("elevation_m").alias("_meta_elev"),
                    pl.col("sensor").alias("_meta_sensor"),
                ]
            )
        )
        joined = joined.with_columns(
            pl.col("station_id").cast(pl.String).str.strip_chars().str.to_lowercase().alias("_name_key")
        ).join(name_lookup, on=["network", "_name_key"], how="left")

        fill_cond = (pl.col("latitude").is_null() | pl.col("longitude").is_null()) & pl.col("_meta_lat").is_not_null() & pl.col("_meta_lon").is_not_null()
        joined = joined.with_columns(
            [
                pl.when(fill_cond).then(pl.col("_meta_station_id")).otherwise(pl.col("station_id")).alias("station_id"),
                pl.when(fill_cond).then(pl.col("_meta_lat")).otherwise(pl.col("latitude")).alias("latitude"),
                pl.when(fill_cond).then(pl.col("_meta_lon")).otherwise(pl.col("longitude")).alias("longitude"),
                pl.when(fill_cond).then(pl.col("_meta_elev")).otherwise(pl.col("elevation_m")).alias("elevation_m"),
                pl.when(fill_cond).then(pl.col("_meta_sensor")).otherwise(pl.col("sensor")).alias("sensor"),
            ]
        ).drop(["_name_key", "_meta_station_id", "_meta_lat", "_meta_lon", "_meta_elev", "_meta_sensor"])

    if "_csv_lat" in joined.columns and "_csv_lon" in joined.columns:
        csv_cond = (pl.col("latitude").is_null() | pl.col("longitude").is_null()) & pl.col("_csv_lat").is_not_null() & pl.col("_csv_lon").is_not_null()
        default_sensor_expr = (
            pl.when(pl.col("network") == "TWDB")
            .then(pl.lit(DEFAULT_SENSORS["TWDB"]))
            .when(pl.col("network") == "WTM")
            .then(pl.lit(DEFAULT_SENSORS["WTM"]))
            .otherwise(pl.lit("unknown"))
        )
        joined = joined.with_columns(
            [
                pl.when(csv_cond).then(pl.col("_csv_lat")).otherwise(pl.col("latitude")).alias("latitude"),
                pl.when(csv_cond).then(pl.col("_csv_lon")).otherwise(pl.col("longitude")).alias("longitude"),
                pl.when(csv_cond & pl.col("sensor").is_null()).then(default_sensor_expr).otherwise(pl.col("sensor")).alias("sensor"),
            ]
        ).drop(["_csv_lat", "_csv_lon"])

    joined = joined.filter(pl.col("latitude").is_not_null() & pl.col("longitude").is_not_null())
    if joined.is_empty():
        return pl.DataFrame(schema=STANDARDIZED_SCHEMA)

    lf = joined.lazy().with_columns(
        [
            pl.col("timestamp").dt.convert_time_zone("UTC").cast(pl.Datetime("us", "UTC")),
            pl.col("provider_flag").fill_null("OK").cast(pl.String),
        ]
    ).with_columns(
        [
            (
                (
                    pl.col("timestamp")
                    - (pl.col("timestamp").dt.truncate("1d") + pl.duration(hours=12, minutes=30))
                )
                .dt.total_seconds()
                .cast(pl.Float32)
                / 60.0
            ).alias("minutes_from_1230_utc"),
            (
                pl.col("soil_moisture").is_not_null()
                & (pl.col("soil_moisture") >= 0.0)
                & (pl.col("soil_moisture") <= 1.0)
                & (~pl.col("provider_flag").str.to_uppercase().is_in(["BAD", "FAIL", "M", "MISSING", "INVALID"]))
            ).alias("qa_pass"),
        ]
    )

    return lf.select(
        [
            pl.lit("TexMesonet").cast(pl.String).alias("source"),
            pl.col("network").cast(pl.String),
            pl.col("station_id").cast(pl.String),
            pl.lit(-1).cast(pl.Int32).alias("station_num"),
            pl.col("latitude").cast(pl.Float32),
            pl.col("longitude").cast(pl.Float32),
            pl.col("elevation_m").cast(pl.Float32),
            pl.col("timestamp"),
            pl.col("minutes_from_1230_utc").cast(pl.Float32),
            pl.lit(0.05).cast(pl.Float32).alias("depth_from_m"),
            pl.lit(0.05).cast(pl.Float32).alias("depth_to_m"),
            pl.col("soil_moisture").cast(pl.Float32),
            pl.col("soil_temp_c").cast(pl.Float32),
            pl.lit(None).cast(pl.Float32).alias("fwi"),
            pl.lit(None).cast(pl.Float32).alias("matric_potential_kpa"),
            pl.col("qa_pass").cast(pl.Boolean),
            pl.lit(None).cast(pl.String).alias("ismn_flag"),
            pl.col("provider_flag").cast(pl.String),
            pl.col("sensor").fill_null("TexMesonet").cast(pl.String),
            pl.lit(False).cast(pl.Boolean).alias("gap_before"),
            pl.lit(None).cast(pl.String).alias("climate_division"),
            pl.lit(None).cast(pl.String).alias("soil_texture_5cm"),
            pl.lit(None).cast(pl.Float32).alias("tair_c"),
            pl.lit(None).cast(pl.Float32).alias("relh_pct"),
            pl.lit(None).cast(pl.Float32).alias("rain_mm"),
            pl.lit(None).cast(pl.Float32).alias("srad_wm2"),
            pl.lit(None).cast(pl.Float32).alias("vpd_kpa"),
        ]
    ).collect()


def _to_standardized_polars(df: pd.DataFrame | pl.DataFrame, meta_df: pd.DataFrame) -> pl.DataFrame:
    """Join station metadata and emit exact standardized_parquet schema."""
    if isinstance(df, pl.DataFrame):
        return _to_standardized_polars_from_pl(df, meta_df)
    if df.empty:
        return pl.DataFrame(schema=STANDARDIZED_SCHEMA)
    return _to_standardized_polars_from_pl(pl.from_pandas(df), meta_df)

    merged = df.merge(
        meta_df[["network", "station_id", "latitude", "longitude", "elevation_m", "sensor"]],
        on=["network", "station_id"],
        how="left",
    )

    missing_coords = merged["latitude"].isna() | merged["longitude"].isna()
    if missing_coords.any() and "station_name" in meta_df.columns:
        name_lookup = (
            meta_df[["network", "station_id", "station_name", "latitude", "longitude", "elevation_m", "sensor"]]
            .dropna(subset=["station_name"])
            .assign(_name_key=lambda d: d["station_name"].astype("string").str.strip().str.lower())
            .drop_duplicates(subset=["network", "_name_key"], keep="first")
            .rename(
                columns={
                    "station_id": "_meta_station_id",
                    "latitude": "_meta_lat",
                    "longitude": "_meta_lon",
                    "elevation_m": "_meta_elev",
                    "sensor": "_meta_sensor",
                }
            )
        )
        merged["_name_key"] = merged["station_id"].astype("string").str.strip().str.lower()
        merged = merged.merge(
            name_lookup[["network", "_name_key", "_meta_station_id", "_meta_lat", "_meta_lon", "_meta_elev", "_meta_sensor"]],
            on=["network", "_name_key"],
            how="left",
        )
        fill_mask = missing_coords & merged["_meta_lat"].notna() & merged["_meta_lon"].notna()
        if fill_mask.any():
            merged.loc[fill_mask, "station_id"] = merged.loc[fill_mask, "_meta_station_id"]
            merged.loc[fill_mask, "latitude"] = merged.loc[fill_mask, "_meta_lat"]
            merged.loc[fill_mask, "longitude"] = merged.loc[fill_mask, "_meta_lon"]
            merged.loc[fill_mask, "elevation_m"] = merged.loc[fill_mask, "_meta_elev"]
            merged.loc[fill_mask, "sensor"] = merged.loc[fill_mask, "_meta_sensor"]
        merged = merged.drop(
            columns=["_name_key", "_meta_station_id", "_meta_lat", "_meta_lon", "_meta_elev", "_meta_sensor"]
        )

    still_missing = merged["latitude"].isna() | merged["longitude"].isna()
    if still_missing.any() and "_csv_lat" in merged.columns and "_csv_lon" in merged.columns:
        csv_fill = still_missing & merged["_csv_lat"].notna() & merged["_csv_lon"].notna()
        if csv_fill.any():
            merged.loc[csv_fill, "latitude"] = merged.loc[csv_fill, "_csv_lat"]
            merged.loc[csv_fill, "longitude"] = merged.loc[csv_fill, "_csv_lon"]
            merged.loc[csv_fill, "sensor"] = (
                merged.loc[csv_fill, "sensor"]
                .fillna(merged.loc[csv_fill, "network"].map(DEFAULT_SENSORS).fillna("unknown"))
            )

    merged = merged.drop(columns=[c for c in ("_csv_lat", "_csv_lon") if c in merged.columns])
    merged = merged.dropna(subset=["latitude", "longitude"])
    if merged.empty:
        return pl.DataFrame(schema=STANDARDIZED_SCHEMA)

    lf = pl.from_pandas(merged).lazy()
    lf = lf.with_columns(
        [
            pl.col("timestamp").dt.convert_time_zone("UTC").cast(pl.Datetime("us", "UTC")),
            pl.col("provider_flag").fill_null("OK").cast(pl.String),
        ]
    ).with_columns(
        [
            (
                (
                    pl.col("timestamp")
                    - (pl.col("timestamp").dt.truncate("1d") + pl.duration(hours=12, minutes=30))
                )
                .dt.total_seconds()
                .cast(pl.Float32)
                / 60.0
            ).alias("minutes_from_1230_utc"),
            (
                pl.col("soil_moisture").is_not_null()
                & (pl.col("soil_moisture") >= 0.0)
                & (pl.col("soil_moisture") <= 1.0)
                & (~pl.col("provider_flag").str.to_uppercase().is_in(["BAD", "FAIL", "M", "MISSING", "INVALID"]))
            ).alias("qa_pass"),
        ]
    )

    return lf.select(
        [
            pl.lit("TexMesonet").cast(pl.String).alias("source"),
            pl.col("network").cast(pl.String),
            pl.col("station_id").cast(pl.String),
            pl.lit(-1).cast(pl.Int32).alias("station_num"),
            pl.col("latitude").cast(pl.Float32),
            pl.col("longitude").cast(pl.Float32),
            pl.col("elevation_m").cast(pl.Float32),
            pl.col("timestamp"),
            pl.col("minutes_from_1230_utc").cast(pl.Float32),
            pl.lit(0.05).cast(pl.Float32).alias("depth_from_m"),
            pl.lit(0.05).cast(pl.Float32).alias("depth_to_m"),
            pl.col("soil_moisture").cast(pl.Float32),
            pl.col("soil_temp_c").cast(pl.Float32),
            pl.lit(None).cast(pl.Float32).alias("fwi"),
            pl.lit(None).cast(pl.Float32).alias("matric_potential_kpa"),
            pl.col("qa_pass").cast(pl.Boolean),
            pl.lit(None).cast(pl.String).alias("ismn_flag"),
            pl.col("provider_flag").cast(pl.String),
            pl.col("sensor").fill_null("TexMesonet").cast(pl.String),
            pl.lit(False).cast(pl.Boolean).alias("gap_before"),
            pl.lit(None).cast(pl.String).alias("climate_division"),
            pl.lit(None).cast(pl.String).alias("soil_texture_5cm"),
            pl.lit(None).cast(pl.Float32).alias("tair_c"),
            pl.lit(None).cast(pl.Float32).alias("relh_pct"),
            pl.lit(None).cast(pl.Float32).alias("rain_mm"),
            pl.lit(None).cast(pl.Float32).alias("srad_wm2"),
            pl.lit(None).cast(pl.Float32).alias("vpd_kpa"),
        ]
    ).collect()


def _load_manifest(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"completed_keys": {}}


def _save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def scrape_texmesonet_5cm(
    out_dir: Path,
    networks: Sequence[str] = ("TWDB", "WTM"),
    start_date: str = "2016-01-01",
    end_date: str = "2025-12-31",
    overpass_window_utc: tuple[str, str] | None = ("10:00", "16:00"),
    workers: int = 6,
    smoke_test: bool = False,
    overwrite: bool = False,
    session: requests.Session | None = None,
) -> Path:
    """Scrape TexMesonet 5 cm VWC & soil temp from public S3 into standardized Parquet."""
    out_dir = Path(out_dir)
    yearly_dir = out_dir / "yearly"
    yearly_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "texmesonet_5cm.parquet"
    manifest_path = out_dir / "scrape_manifest.json"

    if not overwrite and final_path.exists() and final_path.stat().st_size > 0 and not smoke_test:
        return final_path

    start_ym = (int(start_date[:4]), int(start_date[5:7]))
    end_ym = (int(end_date[:4]), int(end_date[5:7]))
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    window_mins = _parse_overpass_window(overpass_window_utc)

    manifest = {"completed_keys": {}} if overwrite else _load_manifest(manifest_path)
    completed: dict[str, str] = manifest.setdefault("completed_keys", {})

    own_session = session is None
    sess = session or requests.Session()

    with ProgressTracker("scrape_texmesonet", n_stages=4, status_path=PROGRESS_LOG_PATH, show_progress=True) as tracker:
        try:
            tracker.stage(1, "Fetching station metadata")
            req_nets = [n.upper() for n in networks]
            meta_df = fetch_texmesonet_metadata(out_dir, networks=req_nets, overwrite=overwrite, session=sess)

            tracker.stage(2, "Discovering S3 Tier 0 keys")
            # Map (network, year) -> {"vwc": [obj], "ts": [obj], "station": [obj]}
            year_buckets: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = {}

            for net in req_nets:
                var_prefixes, _ = list_s3_prefix(f"{BY_VARIABLE_PREFIX}{net}/", delimiter="/", session=sess)
                vwc_folder = _match_variable_folder(var_prefixes, "vwc")
                ts_folder = _match_variable_folder(var_prefixes, "ts")

                covered_ym_vwc: set[tuple[int, int]] = set()
                if vwc_folder is not None:
                    _, vwc_objs = list_s3_prefix(vwc_folder, delimiter=None, session=sess)
                    for obj in vwc_objs:
                        if not obj["key"].lower().endswith(".csv"):
                            continue
                        ym = _extract_year_month(obj["key"])
                        if ym and start_ym <= ym <= end_ym:
                            covered_ym_vwc.add(ym)
                            year_buckets.setdefault((net, ym[0]), {"vwc": [], "ts": [], "station": []})["vwc"].append(obj)

                if ts_folder is not None:
                    _, ts_objs = list_s3_prefix(ts_folder, delimiter=None, session=sess)
                    for obj in ts_objs:
                        if not obj["key"].lower().endswith(".csv"):
                            continue
                        ym = _extract_year_month(obj["key"])
                        if ym and start_ym <= ym <= end_ym:
                            year_buckets.setdefault((net, ym[0]), {"vwc": [], "ts": [], "station": []})["ts"].append(obj)

                # Fallback to ByStation if ByVariable has no VWC coverage for this network
                if not covered_ym_vwc:
                    _, st_objs = list_s3_prefix(f"{BY_STATION_PREFIX}{net}/", delimiter=None, session=sess)
                    for obj in st_objs:
                        if not obj["key"].lower().endswith(".csv"):
                            continue
                        ym = _extract_year_month(obj["key"])
                        if ym and start_ym <= ym <= end_ym:
                            year_buckets.setdefault((net, ym[0]), {"vwc": [], "ts": [], "station": []})["station"].append(obj)

            sorted_buckets = sorted(year_buckets.items())
            if smoke_test and sorted_buckets:
                # Keep at most 1 year-bucket per network and up to 2 CSVs per kind
                picked: list[tuple[tuple[str, int], dict[str, list[dict[str, Any]]]]] = []
                seen_nets: set[str] = set()
                for (net, yr), kinds in sorted_buckets:
                    if net in seen_nets:
                        continue
                    seen_nets.add(net)
                    picked.append(
                        (
                            (net, yr),
                            {
                                "vwc": kinds["vwc"][:1],
                                "ts": kinds["ts"][:1],
                                "station": kinds["station"][:2],
                            },
                        )
                    )
                sorted_buckets = picked

            tracker.stage(3, "Downloading and parsing yearly buckets", total=len(sorted_buckets))

            thread_local = threading.local()
            created_sessions: list[requests.Session] = []
            sessions_lock = threading.Lock()

            def _get_worker_session() -> requests.Session:
                if not own_session:
                    return sess
                worker_sess = getattr(thread_local, "sess", None)
                if worker_sess is None:
                    worker_sess = requests.Session()
                    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
                    worker_sess.mount("https://", adapter)
                    worker_sess.mount("http://", adapter)
                    thread_local.sess = worker_sess
                    with sessions_lock:
                        created_sessions.append(worker_sess)
                return worker_sess

            def _download_and_parse_one(
                bucket_key: tuple[str, int],
                kind: str,
                obj: dict[str, Any],
            ) -> tuple[tuple[str, int], str, dict[str, Any], pl.DataFrame]:
                net_name = bucket_key[0]
                raw = _http_get_with_retry(_get_worker_session(), _s3_object_url(obj["key"])).content
                if kind == "vwc":
                    parsed = _parse_by_variable_csv_polars(raw, "soil_moisture", net_name, window_mins)
                elif kind == "ts":
                    parsed = _parse_by_variable_csv_polars(raw, "soil_temp_c", net_name, window_mins)
                else:
                    st_hint = obj["key"].split("/")[-4] if len(obj["key"].split("/")) >= 4 else "UNKNOWN"
                    parsed = pl.from_pandas(_parse_by_station_csv(raw, st_hint, net_name, window_mins))
                return bucket_key, kind, obj, parsed

            start_dt_utc = start_ts.to_pydatetime()
            end_dt_utc = end_ts.to_pydatetime()

            def _finalize_bucket(
                bucket_key: tuple[str, int],
                frames_by_kind: dict[str, list[pl.DataFrame]],
                bucket_objs: list[dict[str, Any]],
            ) -> Path:
                net, yr = bucket_key
                yearly_pq = yearly_dir / f"{net}_{yr}.parquet"
                vwc_frames = frames_by_kind["vwc"]
                ts_frames = frames_by_kind["ts"]
                st_frames = frames_by_kind["station"]

                combined_parts: list[pl.DataFrame] = []
                if vwc_frames:
                    vwc_pl = pl.concat(vwc_frames, how="vertical").unique(
                        subset=["network", "station_id", "timestamp"], keep="last"
                    )
                    if ts_frames:
                        ts_pl = pl.concat(ts_frames, how="vertical").unique(
                            subset=["network", "station_id", "timestamp"], keep="last"
                        )
                        joined = vwc_pl.join(
                            ts_pl.select(["network", "station_id", "timestamp", "soil_temp_c"]),
                            on=["network", "station_id", "timestamp"],
                            how="left",
                        )
                    else:
                        joined = vwc_pl.with_columns(pl.lit(None, dtype=pl.Float32).alias("soil_temp_c"))
                    combined_parts.append(joined)

                if st_frames:
                    st_pl = pl.concat(st_frames, how="vertical")
                    if "_csv_lat" not in st_pl.columns:
                        st_pl = st_pl.with_columns(
                            [
                                pl.lit(None, dtype=pl.Float32).alias("_csv_lat"),
                                pl.lit(None, dtype=pl.Float32).alias("_csv_lon"),
                            ]
                        )
                    combined_parts.append(st_pl)

                if combined_parts:
                    yr_pl_raw = pl.concat(combined_parts, how="vertical").filter(
                        (pl.col("timestamp") >= start_dt_utc) & (pl.col("timestamp") <= end_dt_utc)
                    )
                    yr_pl = _to_standardized_polars_from_pl(yr_pl_raw, meta_df)
                else:
                    yr_pl = pl.DataFrame(schema=STANDARDIZED_SCHEMA)

                tmp_yr = yearly_pq.with_name(yearly_pq.name + ".tmp")
                yr_pl.write_parquet(tmp_yr, compression="zstd")
                os.replace(tmp_yr, yearly_pq)
                for o in bucket_objs:
                    completed[o["key"]] = o.get("etag") or str(o.get("size", ""))
                _save_manifest(manifest_path, manifest)
                return yearly_pq

            yearly_paths_map: dict[tuple[str, int], Path] = {}
            pending_tasks: list[tuple[tuple[str, int], str, dict[str, Any]]] = []
            remaining_counts: dict[tuple[str, int], int] = {}
            bucket_frames: dict[tuple[str, int], dict[str, list[pl.DataFrame]]] = {}
            bucket_all_objs: dict[tuple[str, int], list[dict[str, Any]]] = {}
            completed_buckets = 0

            for bucket_key, kinds in sorted_buckets:
                net, yr = bucket_key
                yearly_pq = yearly_dir / f"{net}_{yr}.parquet"
                all_objs = kinds["vwc"] + kinds["ts"] + kinds["station"]
                all_done = (
                    not overwrite
                    and not smoke_test
                    and yearly_pq.exists()
                    and all(completed.get(o["key"]) == (o.get("etag") or str(o.get("size", ""))) for o in all_objs)
                )
                if all_done:
                    yearly_paths_map[bucket_key] = yearly_pq
                    completed_buckets += 1
                    tracker.update(completed_buckets, item=f"{net}_{yr} (cached)", force=True)
                    continue

                bucket_tasks = (
                    [("vwc", o) for o in kinds["vwc"]]
                    + [("ts", o) for o in kinds["ts"]]
                    + [("station", o) for o in kinds["station"]]
                )
                if not bucket_tasks:
                    yearly_paths_map[bucket_key] = _finalize_bucket(
                        bucket_key, {"vwc": [], "ts": [], "station": []}, []
                    )
                    completed_buckets += 1
                    tracker.update(completed_buckets, item=f"{net}_{yr}", force=True)
                    continue

                remaining_counts[bucket_key] = len(bucket_tasks)
                bucket_frames[bucket_key] = {"vwc": [], "ts": [], "station": []}
                bucket_all_objs[bucket_key] = all_objs
                for kind, obj in bucket_tasks:
                    pending_tasks.append((bucket_key, kind, obj))

            try:
                if pending_tasks:
                    if workers > 1 and len(pending_tasks) > 1:
                        max_in_flight = max(workers * 2, 16)
                        task_iter = iter(pending_tasks)
                        in_flight: set[Any] = set()
                        with ThreadPoolExecutor(max_workers=workers) as pool:
                            for _ in range(min(max_in_flight, len(pending_tasks))):
                                bkey, kind, obj = next(task_iter)
                                in_flight.add(pool.submit(_download_and_parse_one, bkey, kind, obj))

                            while in_flight:
                                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                                for fut in done:
                                    bkey, kind, _obj, parsed = fut.result()
                                    if not parsed.is_empty():
                                        bucket_frames[bkey][kind].append(parsed)
                                    remaining_counts[bkey] -= 1
                                    if remaining_counts[bkey] == 0:
                                        yearly_paths_map[bkey] = _finalize_bucket(
                                            bkey, bucket_frames.pop(bkey), bucket_all_objs.pop(bkey)
                                        )
                                        completed_buckets += 1
                                        tracker.update(completed_buckets, item=f"{bkey[0]}_{bkey[1]}", force=True)
                                    try:
                                        nbkey, nkind, nobj = next(task_iter)
                                        in_flight.add(pool.submit(_download_and_parse_one, nbkey, nkind, nobj))
                                    except StopIteration:
                                        pass
                    else:
                        for bkey, kind, obj in pending_tasks:
                            _, _, _, parsed = _download_and_parse_one(bkey, kind, obj)
                            if not parsed.is_empty():
                                bucket_frames[bkey][kind].append(parsed)
                            remaining_counts[bkey] -= 1
                            if remaining_counts[bkey] == 0:
                                yearly_paths_map[bkey] = _finalize_bucket(
                                    bkey, bucket_frames.pop(bkey), bucket_all_objs.pop(bkey)
                                )
                                completed_buckets += 1
                                tracker.update(completed_buckets, item=f"{bkey[0]}_{bkey[1]}", force=True)
            finally:
                for ws in created_sessions:
                    ws.close()

            yearly_paths = [yearly_paths_map[bkey] for bkey, _ in sorted_buckets if bkey in yearly_paths_map]

            tracker.stage(4, "Merging yearly Parquets atomically")
            tmp_final = final_path.with_name(final_path.name + ".tmp")
            if yearly_paths:
                merged_lf = pl.concat([pl.scan_parquet(p) for p in yearly_paths], how="vertical")
                merged_lf.sink_parquet(tmp_final, compression="zstd")
            else:
                pl.DataFrame(schema=STANDARDIZED_SCHEMA).write_parquet(tmp_final, compression="zstd")
            os.replace(tmp_final, final_path)
            tracker.finish(f"Saved {final_path}")
        finally:
            if own_session:
                sess.close()

    return final_path
