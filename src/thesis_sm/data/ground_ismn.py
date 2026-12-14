"""Streaming ISMN `.stm` parser and ZSTD Parquet compiler."""

from __future__ import annotations

import math
import re
import shlex
import zipfile
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from thesis_sm.config import PipelineConfig

VARIABLE_LABELS = {
    "sm": "Soil moisture",
    "ts": "Soil temperature",
    "ta": "Air temperature",
    "p": "Precipitation",
    "tsf": "Soil surface temperature",
    "sst": "Soil surface temperature",
    "swe": "Snow water equivalent",
    "sd": "Snow depth",
    "ss": "Soil suction",
}
VARIABLE_PATTERN = re.compile(r"_(sm|ts|ta|p|tsf|sst|swe|sd|ss)_(-?\d+\.\d+)_(-?\d+\.\d+)_")
TIMESTAMP_COLUMNS = ["date", "time", "value", "ismn_flag", "provider_flag"]


def parse_ismn_header(path: Path) -> dict[str, Any]:
    """Parse the metadata header line of an ISMN `.stm` file."""
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        header_line = stream.readline().strip()
    fields = shlex.split(header_line)
    if len(fields) < 8:
        raise ValueError(f"Invalid ISMN header in {path}: {header_line!r}")
    cse, network, station = fields[:3]
    latitude, longitude, elevation, depth_from, depth_to = map(float, fields[3:8])
    return {
        "cse": cse,
        "network": network,
        "station": station,
        "latitude": latitude,
        "longitude": longitude,
        "elevation_m": elevation,
        "depth_from_m": depth_from,
        "depth_to_m": depth_to,
        "sensor": " ".join(fields[8:]) if len(fields) > 8 else "not specified",
    }


def summarize_stm_file(path: Path) -> dict[str, Any]:
    """Stream-summarize a single `.stm` file without loading all rows into RAM."""
    metadata = parse_ismn_header(path)
    variable_match = VARIABLE_PATTERN.search(path.name)
    variable_code = variable_match.group(1) if variable_match else "unknown"
    ismn_flags: Counter[str] = Counter()
    provider_flags: Counter[str] = Counter()
    malformed_count = record_count = finite_count = good_count = missing_count = 0
    duplicate_count = out_of_order_count = stats_count = 0
    malformed_examples: list[str] = []
    previous_timestamp = None
    first_timestamp = last_timestamp = None
    value_min = value_max = running_mean = running_m2 = 0.0

    reader = pd.read_csv(
        path,
        sep=r"\s+",
        skiprows=1,
        header=None,
        names=TIMESTAMP_COLUMNS,
        dtype={column: "string" for column in TIMESTAMP_COLUMNS},
        engine="c",
        chunksize=100_000,
        on_bad_lines="error",
    )
    for chunk in reader:
        values = pd.to_numeric(chunk["value"], errors="coerce")
        timestamps = pd.to_datetime(
            chunk["date"] + " " + chunk["time"],
            format="%Y/%m/%d %H:%M",
            errors="coerce",
        )
        required_missing = chunk[["date", "time", "value", "ismn_flag"]].isna().any(axis=1)
        malformed = required_missing | timestamps.isna() | values.isna()
        malformed_count += int(malformed.sum())
        if malformed.any() and len(malformed_examples) < 5:
            sample = chunk.loc[malformed].head(5 - len(malformed_examples))
            malformed_examples.extend(sample.astype(str).agg(" ".join, axis=1).tolist())

        valid = ~malformed
        if not valid.any():
            continue
        valid_timestamps = timestamps.loc[valid]
        valid_values = values.loc[valid]
        valid_flags = chunk.loc[valid, "ismn_flag"]
        valid_provider_flags = chunk.loc[valid, "provider_flag"].fillna("not provided")
        record_count += int(valid.sum())
        ismn_flags.update(valid_flags.value_counts().to_dict())
        provider_flags.update(valid_provider_flags.value_counts().to_dict())

        ts_diff = valid_timestamps.diff()
        duplicate_count += int(ts_diff.eq(pd.Timedelta(0)).sum())
        out_of_order_count += int(ts_diff.lt(pd.Timedelta(0)).sum())
        if previous_timestamp is not None:
            duplicate_count += int(valid_timestamps.iloc[0] == previous_timestamp)
            out_of_order_count += int(valid_timestamps.iloc[0] < previous_timestamp)
        previous_timestamp = valid_timestamps.iloc[-1]
        chunk_start, chunk_end = valid_timestamps.min(), valid_timestamps.max()
        first_timestamp = chunk_start if first_timestamp is None else min(first_timestamp, chunk_start)
        last_timestamp = chunk_end if last_timestamp is None else max(last_timestamp, chunk_end)

        finite_values = np.isfinite(valid_values)
        is_missing = (~finite_values) | valid_flags.eq("M").to_numpy()
        missing_count += int(is_missing.sum())
        usable = finite_values & valid_flags.ne("M").to_numpy()
        finite_count += int(usable.sum())
        good_count += int((usable & valid_flags.eq("G").to_numpy()).sum())
        batch = valid_values.to_numpy(dtype=float)[usable]
        if batch.size:
            batch_count = batch.size
            batch_mean = float(batch.mean())
            batch_m2 = float(((batch - batch_mean) ** 2).sum())
            if stats_count == 0:
                value_min, value_max, running_mean, running_m2 = (
                    float(batch.min()),
                    float(batch.max()),
                    batch_mean,
                    batch_m2,
                )
            else:
                delta = batch_mean - running_mean
                combined_count = stats_count + batch_count
                running_m2 += batch_m2 + delta ** 2 * stats_count * batch_count / combined_count
                running_mean += delta * batch_count / combined_count
                value_min = min(value_min, float(batch.min()))
                value_max = max(value_max, float(batch.max()))
            stats_count += batch_count

    metadata.update(
        {
            "path": str(path),
            "filename": path.name,
            "variable_code": variable_code,
            "variable": VARIABLE_LABELS.get(variable_code, "Unknown"),
            "file_size_mb": path.stat().st_size / (1024 ** 2),
            "record_count": record_count,
            "finite_count": finite_count,
            "good_count": good_count,
            "missing_count": missing_count,
            "malformed_count": malformed_count,
            "duplicate_count": duplicate_count,
            "out_of_order_count": out_of_order_count,
            "time_start": first_timestamp,
            "time_end": last_timestamp,
            "value_min": value_min if stats_count else np.nan,
            "value_max": value_max if stats_count else np.nan,
            "value_mean": running_mean if stats_count else np.nan,
            "value_std": math.sqrt(running_m2 / (stats_count - 1)) if stats_count > 1 else np.nan,
            "ismn_flag_counts": dict(ismn_flags),
            "provider_flag_counts": dict(provider_flags),
            "malformed_examples": malformed_examples,
        }
    )
    return metadata


def compute_modal_cadence(path: Path) -> pd.Timedelta | None:
    """Estimate the modal positive sampling interval of an ISMN `.stm` file."""
    diff_counts: Counter[int] = Counter()
    prev_ts = None
    reader = pd.read_csv(
        path,
        sep=r"\s+",
        skiprows=1,
        header=None,
        names=TIMESTAMP_COLUMNS,
        dtype={column: "string" for column in TIMESTAMP_COLUMNS},
        engine="c",
        chunksize=100_000,
        on_bad_lines="error",
    )
    for chunk in reader:
        ts = pd.to_datetime(chunk["date"] + " " + chunk["time"], format="%Y/%m/%d %H:%M", errors="coerce").dropna()
        if ts.empty:
            continue
        diffs = ts.diff().dt.total_seconds()
        if prev_ts is not None:
            diffs.iloc[0] = (ts.iloc[0] - prev_ts).total_seconds()
        prev_ts = ts.iloc[-1]
        pos = diffs[diffs > 0].dropna().astype("int64")
        if not pos.empty:
            diff_counts.update(pos.value_counts().to_dict())
    if not diff_counts:
        return None
    modal_sec = diff_counts.most_common(1)[0][0]
    return pd.Timedelta(seconds=int(modal_sec))


def extract_ismn_zips(raw_dir: Path) -> int:
    """Safely unpack `.zip` archives under ``raw_dir`` with idempotent `.extracted` markers."""
    if not raw_dir.exists():
        return 0

    extracted = 0
    for zip_path in sorted(raw_dir.rglob("*.zip")):
        marker = zip_path.with_name(f"{zip_path.name}.extracted")
        if marker.exists():
            continue

        target_dir = zip_path.parent
        target_root = target_dir.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                member_path = (target_dir / member.filename).resolve()
                if not member_path.is_relative_to(target_root):
                    raise ValueError(f"Unsafe zip entry {member.filename!r} in {zip_path}")
            zf.extractall(target_dir)

        marker.write_text("ok\n", encoding="utf-8")
        extracted += 1
    return extracted


def _matches_ismn_filter(
    path: Path,
    allowed_vars: set[str] | None,
    max_depth_to_m: float | None,
) -> bool:
    """Pre-filter ISMN `.stm` files by variable code and probe depth before reading."""
    if allowed_vars is None and max_depth_to_m is None:
        return True

    match = VARIABLE_PATTERN.search(path.name)
    if match is None:
        if allowed_vars is not None:
            return False
        return parse_ismn_header(path)["depth_to_m"] <= max_depth_to_m  # type: ignore[operator]

    var_code = match.group(1)
    depth_to = float(match.group(3))
    if allowed_vars is not None and var_code not in allowed_vars:
        return False
    if max_depth_to_m is not None and depth_to > max_depth_to_m:
        return False
    return True


def _summarize_and_cadence(path: Path) -> tuple[dict[str, Any], pd.Timedelta | None]:
    """Compute file summary and modal cadence for a single `.stm` file."""
    return summarize_stm_file(path), compute_modal_cadence(path)


def compile_ismn_directory(
    ismn_dir: Path,
    out_path: Path,
    *,
    dataset_label: str = "Shared",
    variables: Sequence[str] | None = ("sm", "ts"),
    max_depth_to_m: float | None = 0.15,
    workers: int = 4,
    overwrite: bool = False,
    chunk_size: int = 100_000,
) -> Path:
    """Scan `.stm` files under ``ismn_dir`` (optionally surface-filtered in parallel) and write ZSTD Parquet."""
    if not overwrite and out_path.exists() and out_path.stat().st_size > 0:
        print(f"[SKIP] {out_path} already exists.")
        return out_path

    all_stm_files = sorted(ismn_dir.rglob("*.stm")) if ismn_dir.exists() else []
    if not all_stm_files:
        raise FileNotFoundError(f"No ISMN .stm files found under {ismn_dir}")

    allowed_vars = {v.lower() for v in variables} if variables is not None else None
    stm_files = [p for p in all_stm_files if _matches_ismn_filter(p, allowed_vars, max_depth_to_m)]
    if not stm_files:
        raise FileNotFoundError(
            f"No matching ISMN .stm files found under {ismn_dir} "
            f"(variables={variables}, max_depth_to_m={max_depth_to_m})"
        )

    max_workers = max(1, int(workers))
    if max_workers == 1 or len(stm_files) == 1:
        results = [_summarize_and_cadence(p) for p in stm_files]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_summarize_and_cadence, stm_files))

    inventory_rows = [r[0] for r in results]
    inventory = pd.DataFrame(inventory_rows)
    cadence_by_path = {str(p): r[1] for p, r in zip(stm_files, results)}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)

    parquet_schema = pa.schema(
        [
            ("file_id", pa.int32()),
            ("record_index", pa.int64()),
            ("source_file", pa.string()),
            ("cse", pa.string()),
            ("network", pa.string()),
            ("station", pa.string()),
            ("latitude", pa.float64()),
            ("longitude", pa.float64()),
            ("elevation_m", pa.float64()),
            ("depth_from_m", pa.float64()),
            ("depth_to_m", pa.float64()),
            ("sensor", pa.string()),
            ("variable_code", pa.string()),
            ("variable", pa.string()),
            ("timestamp", pa.timestamp("ns", tz="UTC")),
            ("value", pa.float64()),
            ("ismn_flag", pa.string()),
            ("provider_flag", pa.string()),
            ("expected_interval_seconds", pa.float64()),
            ("seconds_since_previous", pa.float64()),
            ("gap_before", pa.bool_()),
            ("estimated_missing_records", pa.int32()),
        ],
        metadata={
            b"dataset": f"{dataset_label} ISMN ground observations".encode("utf-8"),
            b"timezone": b"UTC",
        },
    )

    expected_total_records = int(inventory["record_count"].sum())
    written_records = 0

    with pq.ParquetWriter(
        tmp_path,
        parquet_schema,
        compression="zstd",
        compression_level=3,
        use_dictionary=[
            "source_file",
            "cse",
            "network",
            "station",
            "sensor",
            "variable_code",
            "variable",
            "ismn_flag",
            "provider_flag",
        ],
    ) as writer:
        for file_id, row in enumerate(inventory.itertuples(index=False), start=1):
            path = Path(row.path)
            source_file = path.relative_to(ismn_dir).as_posix()
            expected_interval = cadence_by_path[str(path)]
            expected_seconds = expected_interval.total_seconds() if expected_interval else np.nan
            previous_timestamp = None
            record_index = 0

            reader = pd.read_csv(
                path,
                sep=r"\s+",
                skiprows=1,
                header=None,
                names=TIMESTAMP_COLUMNS,
                dtype={column: "string" for column in TIMESTAMP_COLUMNS},
                engine="c",
                chunksize=chunk_size,
                on_bad_lines="error",
            )
            for chunk in reader:
                required = chunk[["date", "time", "value", "ismn_flag"]]
                if required.isna().any(axis=None):
                    raise ValueError(f"Missing required observation fields in {source_file}")
                timestamps = pd.to_datetime(
                    chunk["date"] + " " + chunk["time"],
                    format="%Y/%m/%d %H:%M",
                    errors="raise",
                    utc=True,
                )
                values = pd.to_numeric(chunk["value"], errors="raise").astype("float64")
                elapsed = timestamps.diff().dt.total_seconds()
                if previous_timestamp is not None and not timestamps.empty:
                    elapsed.iloc[0] = (timestamps.iloc[0] - previous_timestamp).total_seconds()
                if not timestamps.empty:
                    previous_timestamp = timestamps.iloc[-1]

                elapsed_values = elapsed.to_numpy(dtype="float64", na_value=np.nan)
                gap_mask = (
                    np.isfinite(elapsed_values) & (elapsed_values > expected_seconds * 1.5)
                    if np.isfinite(expected_seconds)
                    else np.zeros(len(chunk), dtype=bool)
                )
                missing_estimate = np.zeros(len(chunk), dtype="int32")
                if np.isfinite(expected_seconds) and gap_mask.any():
                    missing_estimate[gap_mask] = np.maximum(
                        np.rint(elapsed_values[gap_mask] / expected_seconds).astype("int64") - 1, 0
                    ).astype("int32")

                frame = pd.DataFrame(
                    {
                        "file_id": np.full(len(chunk), file_id, dtype="int32"),
                        "record_index": np.arange(record_index, record_index + len(chunk), dtype="int64"),
                        "source_file": source_file,
                        "cse": row.cse,
                        "network": row.network,
                        "station": row.station,
                        "latitude": row.latitude,
                        "longitude": row.longitude,
                        "elevation_m": row.elevation_m,
                        "depth_from_m": row.depth_from_m,
                        "depth_to_m": row.depth_to_m,
                        "sensor": row.sensor,
                        "variable_code": row.variable_code,
                        "variable": row.variable,
                        "timestamp": timestamps,
                        "value": values,
                        "ismn_flag": chunk["ismn_flag"].astype("string"),
                        "provider_flag": chunk["provider_flag"].astype("string"),
                        "expected_interval_seconds": np.full(len(chunk), expected_seconds, dtype="float64"),
                        "seconds_since_previous": elapsed_values,
                        "gap_before": gap_mask,
                        "estimated_missing_records": missing_estimate,
                    }
                )
                table = pa.Table.from_pandas(frame, schema=parquet_schema, preserve_index=False)
                writer.write_table(table, row_group_size=chunk_size)
                record_index += len(chunk)
                written_records += len(chunk)

    if written_records != expected_total_records:
        raise RuntimeError(
            f"Record count mismatch: expected {expected_total_records:,}, wrote {written_records:,}"
        )
    tmp_path.replace(out_path)
    print(f"Saved {written_records:,} ISMN observations -> {out_path}")
    return out_path


def compile_ismn_to_parquet(
    cfg: PipelineConfig,
    overwrite: bool = False,
    chunk_size: int = 100_000,
) -> Path:
    """Scan all `.stm` files under cfg.ismn_raw_dir and write ISMN_ground_data.parquet."""
    return compile_ismn_directory(
        ismn_dir=cfg.ismn_raw_dir,
        out_path=cfg.ismn_parquet,
        dataset_label=cfg.region.name,
        variables=None,
        max_depth_to_m=None,
        workers=1,
        overwrite=overwrite,
        chunk_size=chunk_size,
    )
