"""NOAA MRMS 1 km QPE ingestion, continuity auditing, and zero-overwrite sidecar compiler."""

from __future__ import annotations

import datetime as dt
import gzip
import json
import os
import random
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import requests
import xarray as xr
from rasterio.errors import NotGeoreferencedWarning
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from tqdm import tqdm

from thesis_sm.config import PipelineConfig
from thesis_sm.eval.diagnostics import _atomic_write_json
from thesis_sm.grid import MasterGrid
from thesis_sm.io_utils import evict_memmap_pages, open_dynamic_base_memmap
from thesis_sm.modeling.runtime import FileProgressLogger

MRMS_WINDOWS_HOURS: tuple[int, ...] = (6, 24, 72)
MRMS_CHANNEL_NAMES: tuple[str, ...] = (
    "mrms_prcp_6h",
    "mrms_valid_6h",
    "mrms_prcp_24h",
    "mrms_valid_24h",
    "mrms_prcp_72h",
    "mrms_valid_72h",
)
MRMS_LOG1P_CHANNELS: frozenset[str] = frozenset(
    {"mrms_prcp_6h", "mrms_prcp_24h", "mrms_prcp_72h"}
)
MRMS_TARGET_CUTOFF_UTC_HOUR: int = 13  # strictly causal <= 13:30 UTC
MRMS_V12_SWITCH_DATE: str = "2020-10-15"
MRMS_SIDECAR_REL_DIR: str = "extra_features/mrms_precip"
MRMS_DAT_NAME: str = "mrms_precip_1km.dat"
MRMS_SCALERS_NAME: str = "mrms_scalers.json"
MRMS_META_NAME: str = "mrms_meta.json"


def default_mrms_processed_dir(cfg: PipelineConfig) -> Path:
    """Return the processed yearly NetCDF directory for MRMS 1 km QPE."""
    return cfg.proc_sat_dir / "MRMS"


def default_mrms_sidecar_dir(downscale_dir: str | Path) -> Path:
    """Return the versioned sidecar directory under `Compiled/downscale/`."""
    return Path(downscale_dir) / MRMS_SIDECAR_REL_DIR


def resolve_mrms_urls(
    date_str: str,
    window_hours: int,
    cutoff_hour: int = MRMS_TARGET_CUTOFF_UTC_HOUR,
) -> list[tuple[str, int, str]]:
    """Return ordered `(url, source_tier, product_label)` candidates for a date and accumulation window."""
    if window_hours not in MRMS_WINDOWS_HOURS:
        raise ValueError(f"Unsupported MRMS window_hours={window_hours}; expected one of {MRMS_WINDOWS_HOURS}")
    d = dt.date.fromisoformat(str(date_str)[:10])
    ymd = d.strftime("%Y%m%d")
    y, m, day = d.year, d.month, d.day
    w_tag = f"{int(window_hours):02d}H"
    hh = f"{int(cutoff_hour):02d}0000"

    if d.isoformat() < MRMS_V12_SWITCH_DATE:
        urls: list[tuple[str, int, str]] = []
        # IEM MTArchive started archiving GaugeCorr_QPE_24H/72H in mid-2018; avoid wasted 404s earlier.
        if not (window_hours in (24, 72) and d.isoformat() < "2018-06-01"):
            urls.append(
                (
                    f"https://mtarchive.geol.iastate.edu/{y:04d}/{m:02d}/{day:02d}/mrms/ncep/"
                    f"GaugeCorr_QPE_{w_tag}/GaugeCorr_QPE_{w_tag}_00.00_{ymd}-{hh}.grib2.gz",
                    1,
                    "v11_gauge_corr_iem",
                )
            )
        urls.append(
            (
                f"https://mtarchive.geol.iastate.edu/{y:04d}/{m:02d}/{day:02d}/mrms/ncep/"
                f"RadarOnly_QPE_{w_tag}/RadarOnly_QPE_{w_tag}_00.00_{ymd}-{hh}.grib2.gz",
                2,
                "v11_radar_only_iem",
            )
        )
        return urls

    return [
        (
            f"https://noaa-mrms-pds.s3.amazonaws.com/CONUS/MultiSensor_QPE_{w_tag}_Pass2_00.00/"
            f"{ymd}/MRMS_MultiSensor_QPE_{w_tag}_Pass2_00.00_{ymd}-{hh}.grib2.gz",
            1,
            "v12_multisensor_pass2_aws",
        ),
        (
            f"https://mtarchive.geol.iastate.edu/{y:04d}/{m:02d}/{day:02d}/mrms/ncep/"
            f"MultiSensor_QPE_{w_tag}_Pass2/MultiSensor_QPE_{w_tag}_Pass2_00.00_{ymd}-{hh}.grib2.gz",
            1,
            "v12_multisensor_pass2_iem",
        ),
        (
            f"https://noaa-mrms-pds.s3.amazonaws.com/CONUS/MultiSensor_QPE_{w_tag}_Pass1_00.00/"
            f"{ymd}/MRMS_MultiSensor_QPE_{w_tag}_Pass1_00.00_{ymd}-{hh}.grib2.gz",
            2,
            "v12_multisensor_pass1_aws",
        ),
        (
            f"https://mtarchive.geol.iastate.edu/{y:04d}/{m:02d}/{day:02d}/mrms/ncep/"
            f"RadarOnly_QPE_{w_tag}/RadarOnly_QPE_{w_tag}_00.00_{ymd}-{hh}.grib2.gz",
            2,
            "v12_radar_only_iem",
        ),
    ]


def resolve_mrms_01h_urls(date_str: str, hour_utc: int) -> list[tuple[str, int, str]]:
    """Return ordered `(url, tier, label)` for hourly `01H` MRMS files on IEM `mtarchive`."""
    d = dt.date.fromisoformat(str(date_str)[:10])
    ymd = d.strftime("%Y%m%d")
    y, m, day = d.year, d.month, d.day
    hh = f"{int(hour_utc):02d}0000"
    return [
        (
            f"https://mtarchive.geol.iastate.edu/{y:04d}/{m:02d}/{day:02d}/mrms/ncep/"
            f"GaugeCorr_QPE_01H/GaugeCorr_QPE_01H_00.00_{ymd}-{hh}.grib2.gz",
            1,
            "v11_gauge_corr_01h_iem",
        ),
        (
            f"https://mtarchive.geol.iastate.edu/{y:04d}/{m:02d}/{day:02d}/mrms/ncep/"
            f"RadarOnly_QPE_01H/RadarOnly_QPE_01H_00.00_{ymd}-{hh}.grib2.gz",
            2,
            "v11_radar_only_01h_iem",
        ),
    ]


def resolve_local_mrms_path(
    source_dir: Path,
    date_str: str,
    window_hours: int,
    cutoff_hour: int = MRMS_TARGET_CUTOFF_UTC_HOUR,
) -> tuple[Path, int, str] | None:
    """Locate an offline MRMS `.grib2` or `.grib2.gz` file in `source_dir` if present."""
    d = dt.date.fromisoformat(str(date_str)[:10])
    ymd = d.strftime("%Y%m%d")
    w_tag = f"{int(window_hours):02d}H"
    hh = f"{int(cutoff_hour):02d}0000"

    if d.isoformat() < MRMS_V12_SWITCH_DATE:
        stems = [
            (f"GaugeCorr_QPE_{w_tag}_00.00_{ymd}-{hh}", 1, "v11_gauge_corr_local"),
            (f"RadarOnly_QPE_{w_tag}_00.00_{ymd}-{hh}", 2, "v11_radar_only_local"),
        ]
    else:
        stems = [
            (f"MRMS_MultiSensor_QPE_{w_tag}_Pass2_00.00_{ymd}-{hh}", 1, "v12_multisensor_pass2_local"),
            (f"MultiSensor_QPE_{w_tag}_Pass2_00.00_{ymd}-{hh}", 1, "v12_multisensor_pass2_local"),
            (f"MRMS_MultiSensor_QPE_{w_tag}_Pass1_00.00_{ymd}-{hh}", 2, "v12_multisensor_pass1_local"),
            (f"RadarOnly_QPE_{w_tag}_00.00_{ymd}-{hh}", 2, "v12_radar_only_local"),
        ]

    subdirs = [
        source_dir,
        source_dir / ymd,
        source_dir / f"{d.year:04d}" / f"{d.month:02d}" / f"{d.day:02d}",
    ]
    for sd in subdirs:
        if not sd.exists():
            continue
        for stem, tier, label in stems:
            for ext in (".grib2.gz", ".grib2"):
                cand = sd / f"{stem}{ext}"
                if cand.exists():
                    return cand, tier, label
    return None


_THREAD_LOCAL = threading.local()


def _get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "thesis-sm-mrms-ingest/1.0"})
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def _download_bytes(url: str, timeout_s: float = 25.0, max_retries: int = 5) -> bytes | None:
    """Download URL bytes via keep-alive session, returning `None` on HTTP 404 and retrying transient failures."""
    sess = _get_http_session()
    for attempt in range(max_retries):
        try:
            resp = sess.get(url, timeout=timeout_s)
            if resp.status_code == 200:
                return resp.content
            if resp.status_code == 404:
                return None
            if resp.status_code in (403, 429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                ra = resp.headers.get("Retry-After")
                try:
                    base_sleep = float(ra) if ra is not None else min(16.0, 1.0 * (2**attempt))
                except ValueError:
                    base_sleep = min(16.0, 1.0 * (2**attempt))
                time.sleep(max(0.5, base_sleep * random.uniform(0.6, 1.4)))
                continue
            return None
        except (requests.RequestException, TimeoutError, OSError):
            if attempt + 1 < max_retries:
                time.sleep(min(16.0, 1.0 * (2**attempt)) * random.uniform(0.6, 1.4))
                continue
            return None
    return None


def _parse_grib_valid_time(tag_val: str | None) -> dt.datetime | None:
    if not tag_val:
        return None
    m = re.search(r"(\d+)", str(tag_val))
    if not m:
        return None
    return dt.datetime.fromtimestamp(int(m.group(1)), tz=dt.timezone.utc)


def read_and_warp_mrms_grib2(
    grib_source: bytes | Path,
    grid: MasterGrid,
    expected_date: str | None = None,
    expected_hour_utc: int | None = MRMS_TARGET_CUTOFF_UTC_HOUR,
    verify_tags: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decompress if needed, verify GRIB2 tags, crop to buffered bbox, and warp to `MasterGrid`."""
    if isinstance(grib_source, (str, Path)):
        raw_bytes = Path(grib_source).read_bytes()
    else:
        raw_bytes = bytes(grib_source)

    if raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
            tf.write(raw_bytes)
            tmp_path = tf.name

        with rasterio.open(tmp_path) as src:
            tags = dict(src.tags(1))
            valid_dt = _parse_grib_valid_time(tags.get("GRIB_VALID_TIME"))
            if verify_tags and valid_dt is not None:
                if expected_date is not None and valid_dt.strftime("%Y-%m-%d") != str(expected_date)[:10]:
                    raise ValueError(
                        f"MRMS GRIB_VALID_TIME date mismatch: got {valid_dt.isoformat()}, expected {expected_date}"
                    )
                if expected_hour_utc is not None and valid_dt.hour != int(expected_hour_utc):
                    raise ValueError(
                        f"MRMS GRIB_VALID_TIME hour mismatch: got {valid_dt.hour:02d} UTC, "
                        f"expected {int(expected_hour_utc):02d} UTC"
                    )

            west, south, east, north = grid.bbox_wgs84
            pad_deg = 0.25
            b_left, b_right = west - pad_deg, east + pad_deg
            b_bottom, b_top = south - pad_deg, north + pad_deg

            # Handle [0, 360] longitude convention used by some CONUS MRMS GRIB2 files
            if src.bounds.right > 180.0 and b_left < 0.0:
                b_left += 360.0
                b_right += 360.0

            win = from_bounds(b_left, b_bottom, b_right, b_top, transform=src.transform)
            win = win.round_offsets().round_lengths()
            col_off = max(0, int(win.col_off))
            row_off = max(0, int(win.row_off))
            w_crop = min(src.width - col_off, int(win.width))
            h_crop = min(src.height - row_off, int(win.height))
            if w_crop <= 0 or h_crop <= 0:
                raise ValueError(f"MRMS crop window outside source bounds {src.bounds}")

            crop_win = rasterio.windows.Window(col_off, row_off, w_crop, h_crop)
            arr = src.read(1, window=crop_win).astype(np.float32)
            crop_tf = src.window_transform(crop_win)
            src_crs = src.crs if src.crs is not None else "EPSG:4326"
            nodata = src.nodata

        # MRMS uses negative sentinels (-3.0 no coverage, -1.0 missing) and >= 9999.0
        bad = (~np.isfinite(arr)) | (arr < 0.0) | (arr >= 9999.0)
        if nodata is not None and np.isfinite(nodata):
            bad |= arr == float(nodata)
        arr = np.where(bad, np.nan, arr).astype(np.float32)

        dst = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            reproject(
                source=arr,
                destination=dst,
                src_transform=crop_tf,
                src_crs=src_crs,
                src_nodata=np.nan,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        dst = np.where(np.isfinite(dst) & (dst >= 0.0), dst, np.nan).astype(np.float32)
        meta_info = {
            "valid_time_utc": valid_dt.isoformat() if valid_dt is not None else None,
            "grib_unit": tags.get("GRIB_UNIT"),
            "grib_comment": tags.get("GRIB_COMMENT"),
        }
        return dst, meta_info
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _fetch_v11_6h_from_01h(
    date_str: str,
    grid: MasterGrid,
    cutoff_hour: int,
) -> tuple[np.ndarray | None, int, str]:
    """Sum 6 hourly `GaugeCorr_QPE_01H` grids ending at `cutoff_hour` UTC (exact `[cutoff-6h, cutoff]`)."""
    acc = np.zeros((grid.height, grid.width), dtype=np.float32)
    valid_all = np.ones((grid.height, grid.width), dtype=bool)
    max_tier = 1
    for h_utc in range(int(cutoff_hour) - 5, int(cutoff_hour) + 1):
        got_h = False
        for url, tier, _ in resolve_mrms_01h_urls(date_str, h_utc):
            raw = _download_bytes(url)
            if raw is None:
                continue
            try:
                arr, _ = read_and_warp_mrms_grib2(
                    raw,
                    grid=grid,
                    expected_date=date_str,
                    expected_hour_utc=h_utc,
                    verify_tags=True,
                )
                fin = np.isfinite(arr)
                valid_all &= fin
                acc += np.where(fin, arr, 0.0)
                max_tier = max(max_tier, int(tier))
                got_h = True
                break
            except Exception:
                continue
        if not got_h:
            return None, 0, "missing_01h_sum"
    out = np.where(valid_all, acc, np.nan).astype(np.float32)
    label = "v11_gauge_corr_01h_sum6_iem" if max_tier == 1 else "v11_radar_fallback_01h_sum6_iem"
    return out, max_tier, label


def _fetch_one_day_window(
    date_str: str,
    window_hours: int,
    grid: MasterGrid,
    cutoff_hour: int,
    source_dir: Path | None,
) -> tuple[np.ndarray | None, int, str]:
    """Fetch and warp a single `(date, window_hours)` field; returns `(arr, tier, label)`."""
    if source_dir is not None:
        hit = resolve_local_mrms_path(source_dir, date_str, window_hours, cutoff_hour=cutoff_hour)
        if hit is not None:
            path, tier, label = hit
            try:
                arr, _ = read_and_warp_mrms_grib2(
                    path,
                    grid=grid,
                    expected_date=date_str,
                    expected_hour_utc=cutoff_hour,
                    verify_tags=True,
                )
                return arr, tier, label
            except Exception:
                return None, 0, "local_error"
        return None, 0, "missing_local"

    # IEM MTArchive never archived GaugeCorr_QPE_06H for MRMS v11; sum 6x GaugeCorr_QPE_01H instead.
    if window_hours == 6 and str(date_str)[:10] < MRMS_V12_SWITCH_DATE:
        return _fetch_v11_6h_from_01h(date_str, grid=grid, cutoff_hour=cutoff_hour)

    # IEM MTArchive did not archive 72H before 2018-06; derived from 3-day 24H sum in build_mrms_feature_cache.
    if window_hours == 72 and str(date_str)[:10] < "2018-06-01":
        return None, 0, "deferred_72h_from_24h"

    for url, tier, label in resolve_mrms_urls(date_str, window_hours, cutoff_hour=cutoff_hour):
        raw = _download_bytes(url)
        if raw is None:
            continue
        try:
            arr, _ = read_and_warp_mrms_grib2(
                raw,
                grid=grid,
                expected_date=date_str,
                expected_hour_utc=cutoff_hour,
                verify_tags=True,
            )
            return arr, tier, label
        except Exception:
            continue
    return None, 0, "missing"


def ingest_mrms_qpe(
    cfg: PipelineConfig,
    start_year: int | None = None,
    end_year: int | None = None,
    workers: int = 4,
    source_dir: str | Path | None = None,
    overwrite: bool = False,
    cutoff_hour: int = MRMS_TARGET_CUTOFF_UTC_HOUR,
    progress_log_path: Path = Path("/tmp/thesis_sm_progress.log"),
) -> dict[str, Any]:
    """Ingest NOAA MRMS 1 km QPE (`06H`, `24H`, `72H` at `13:00 UTC`) into yearly NetCDFs."""
    out_dir = default_mrms_processed_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = MasterGrid.from_config(cfg)
    src_dir_p = Path(source_dir) if source_dir is not None else None

    d0 = pd.Timestamp(cfg.time.start_date)
    d1 = pd.Timestamp(cfg.time.end_date)
    y_start = int(start_year) if start_year is not None else int(d0.year)
    y_end = int(end_year) if end_year is not None else int(d1.year)

    all_dates = pd.date_range(d0, d1, freq="D")
    dates_by_year: dict[int, list[str]] = {}
    for yr in range(y_start, y_end + 1):
        sub = [ts.strftime("%Y-%m-%d") for ts in all_dates if ts.year == yr]
        if sub:
            dates_by_year[yr] = sub

    total_days = sum(len(v) for v in dates_by_year.values())
    done_days = 0
    summary_years: dict[str, Any] = {}

    print(
        f"MRMS 1 km QPE ingest -> {out_dir} | years={y_start}..{y_end} ({total_days} days) | "
        f"cutoff={cutoff_hour:02d}:00 UTC | log={progress_log_path}",
        flush=True,
    )

    with FileProgressLogger("ingest-mrms", total=max(1, total_days), log_path=progress_log_path) as prog:
        for yr, day_list in dates_by_year.items():
            nc_path = out_dir / f"mrms_qpe_1km_{yr}.nc"
            if nc_path.exists() and not overwrite:
                done_days += len(day_list)
                prog.step(done_days, note=f"skip {yr} (exists)")
                summary_years[str(yr)] = {"status": "skipped", "n_days": len(day_list), "path": str(nc_path)}
                continue

            n_t = len(day_list)
            arrays: dict[int, np.ndarray] = {
                w: np.full((n_t, grid.height, grid.width), np.nan, dtype=np.float32)
                for w in MRMS_WINDOWS_HOURS
            }
            tiers: dict[int, np.ndarray] = {
                w: np.zeros(n_t, dtype=np.int8) for w in MRMS_WINDOWS_HOURS
            }

            tasks: list[tuple[int, str, int]] = [
                (t_i, d_str, w_hr)
                for t_i, d_str in enumerate(day_list)
                for w_hr in MRMS_WINDOWS_HOURS
            ]
            day_done_count: dict[int, int] = {t_i: 0 for t_i in range(n_t)}

            # Cap pre-2021 IEM mtarchive years to <=3 workers to avoid per-IP rate limits; keep full workers for AWS S3.
            yr_workers = min(max(1, int(workers)), 3) if int(yr) <= 2020 else max(1, int(workers))
            with ThreadPoolExecutor(max_workers=yr_workers) as ex:
                fut_map = {
                    ex.submit(_fetch_one_day_window, d_str, w_hr, grid, cutoff_hour, src_dir_p): (t_i, d_str, w_hr)
                    for t_i, d_str, w_hr in tasks
                }
                for fut in as_completed(fut_map):
                    t_i, d_str, w_hr = fut_map[fut]
                    arr, tier, _ = fut.result()
                    if arr is not None:
                        arrays[w_hr][t_i] = arr
                    tiers[w_hr][t_i] = int(tier)
                    day_done_count[t_i] += 1
                    if day_done_count[t_i] == len(MRMS_WINDOWS_HOURS):
                        done_days += 1
                        prog.step(done_days, note=f"{d_str} (tier6={tiers[6][t_i]},24={tiers[24][t_i]},72={tiers[72][t_i]})")

            time_coords = pd.to_datetime(day_list)
            ds = xr.Dataset(
                data_vars={
                    f"prcp_{w}h": (("time", "y", "x"), arrays[w])
                    for w in MRMS_WINDOWS_HOURS
                }
                | {
                    f"source_tier_{w}h": (("time",), tiers[w])
                    for w in MRMS_WINDOWS_HOURS
                },
                coords={
                    "time": time_coords,
                    "y": grid.y_coords,
                    "x": grid.x_coords,
                },
                attrs={
                    "crs": grid.crs,
                    "cutoff_utc_hour": int(cutoff_hour),
                    "v12_switch_date": MRMS_V12_SWITCH_DATE,
                    "native_resolution_km": 1.0,
                },
            )
            enc = {
                f"prcp_{w}h": {"zlib": True, "complevel": 1, "dtype": "float32"}
                for w in MRMS_WINDOWS_HOURS
            }
            tmp_nc = nc_path.with_suffix(".tmp.nc")
            ds.to_netcdf(tmp_nc, encoding=enc)
            ds.close()
            os.replace(tmp_nc, nc_path)

            summary_years[str(yr)] = {
                "status": "written",
                "n_days": n_t,
                "path": str(nc_path),
                "missing_days": {
                    f"{w}h": int((tiers[w] == 0).sum()) for w in MRMS_WINDOWS_HOURS
                },
                "fallback_days": {
                    f"{w}h": int((tiers[w] == 2).sum()) for w in MRMS_WINDOWS_HOURS
                },
            }

    return {"out_dir": str(out_dir), "years": summary_years}


def subset_mrms_from_parent_region(
    parent_cfg: PipelineConfig,
    child_cfg: PipelineConfig,
    overwrite: bool = False,
) -> bool:
    """Slice yearly MRMS NetCDFs from an enclosing same-CRS parent region (avoids duplicate HTTP downloads).

    Returns ``True`` if every required child year was populated from ``parent_cfg``, else ``False``.
    """
    parent_dir = default_mrms_processed_dir(parent_cfg)
    if not parent_dir.exists():
        return False
    p_grid = MasterGrid.from_config(parent_cfg)
    c_grid = MasterGrid.from_config(child_cfg)
    if p_grid.crs != c_grid.crs or abs(p_grid.resolution_m - c_grid.resolution_m) > 1e-3:
        return False

    res = float(p_grid.resolution_m)
    col_off_f = (c_grid.origin_x - p_grid.origin_x) / res
    row_off_f = (p_grid.origin_y - c_grid.origin_y) / res
    col_off = int(round(col_off_f))
    row_off = int(round(row_off_f))
    if abs(col_off_f - col_off) > 1e-3 or abs(row_off_f - row_off) > 1e-3:
        return False
    if col_off < 0 or row_off < 0 or col_off + c_grid.width > p_grid.width or row_off + c_grid.height > p_grid.height:
        return False

    d0 = pd.Timestamp(child_cfg.time.start_date)
    d1 = pd.Timestamp(child_cfg.time.end_date)
    years = list(range(int(d0.year), int(d1.year) + 1))
    for yr in years:
        if not (parent_dir / f"mrms_qpe_1km_{yr}.nc").exists():
            return False

    out_dir = default_mrms_processed_dir(child_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    r0, r1 = row_off, row_off + c_grid.height
    c0, c1 = col_off, col_off + c_grid.width
    try:
        for yr in years:
            out_nc = out_dir / f"mrms_qpe_1km_{yr}.nc"
            if out_nc.exists() and not overwrite:
                continue
            src_nc = parent_dir / f"mrms_qpe_1km_{yr}.nc"
            with xr.open_dataset(src_nc) as ds:
                sub = ds.isel(y=slice(r0, r1), x=slice(c0, c1)).load()
            sub = sub.assign_coords(y=c_grid.y_coords, x=c_grid.x_coords)
            enc = {
                f"prcp_{w}h": {"zlib": True, "complevel": 1, "dtype": "float32"}
                for w in MRMS_WINDOWS_HOURS
                if f"prcp_{w}h" in sub.data_vars
            }
            tmp_nc = out_nc.with_suffix(".tmp.nc")
            sub.to_netcdf(tmp_nc, encoding=enc)
            sub.close()
            os.replace(tmp_nc, out_nc)
    except Exception:
        return False
    print(
        f"[MRMS] Sliced {len(years)} yearly NCs for {child_cfg.region.name} from parent {parent_cfg.region.name} "
        f"(rows={r0}:{r1}, cols={c0}:{c1})",
        flush=True,
    )
    return True


def _resolve_compute_device(use_gpu: bool = True) -> tuple[Any, str]:
    """Return `(torch_module_or_None, device_label)` using CUDA when available."""
    if not use_gpu:
        return None, "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return torch, f"cuda:0 ({torch.cuda.get_device_name(0)})"
    except Exception:
        pass
    return None, "cpu"


def _hist_p95(counts: np.ndarray, bin_edges: np.ndarray, overflow_max: float) -> float:
    total = int(counts.sum())
    if total == 0:
        return float("nan")
    target = 0.95 * total
    cdf = np.cumsum(counts)
    idx = int(np.searchsorted(cdf, target, side="left"))
    if idx >= len(bin_edges) - 1:
        return float(overflow_max)
    prev_c = int(cdf[idx - 1]) if idx > 0 else 0
    bin_c = max(1, int(counts[idx]))
    frac = (target - prev_c) / bin_c
    return float(bin_edges[idx] + frac * (bin_edges[idx + 1] - bin_edges[idx]))


def _open_daymet_prcp_source(
    cdir: Path,
    ddir: Path,
    base_meta: dict[str, Any],
    n_days: int,
    h: int,
    w: int,
) -> tuple[np.memmap | None, int, float, str]:
    """Open `prcp` preferentially from compact `v2_raw_fp16.dat` (4x faster) else `dynamic_base.dat`."""
    fp16_dat = ddir / "v2_raw_fp16.dat"
    fp16_meta_p = ddir / "v2_raw_fp16_meta.json"
    if fp16_dat.exists() and fp16_meta_p.exists() and fp16_dat.stat().st_size > 0:
        with fp16_meta_p.open("r", encoding="utf-8") as f:
            fm = json.load(f)
        sp_ch = list(fm.get("spatial_channels", []))
        if "prcp" in sp_ch:
            p_idx = sp_ch.index("prcp")
            offset = float(fm.get("offsets", [0.0] * len(sp_ch))[p_idx])
            mm = np.memmap(fp16_dat, dtype=np.float16, mode="r", shape=(n_days, len(sp_ch), h, w))
            return mm, p_idx, offset, "v2_raw_fp16.dat"

    dyn_names = list(base_meta.get("dynamic_base_names", []))
    dyn_dat = cdir / "dynamic_base.dat"
    if "prcp" in dyn_names and dyn_dat.exists():
        p_idx = dyn_names.index("prcp")
        mm = open_dynamic_base_memmap(cdir, base_meta, mode="r")
        return mm, p_idx, 0.0, "dynamic_base.dat"
    return None, -1, 0.0, "none"


def build_mrms_feature_cache(
    cfg: PipelineConfig,
    compiled_dir: str | Path | None = None,
    downscale_dir: str | Path | None = None,
    mrms_dir: str | Path | None = None,
    overwrite: bool = False,
    progress_log_path: Path = Path("/tmp/thesis_sm_progress.log"),
    chunk_t: int = 256,
    use_gpu: bool = True,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Compile yearly MRMS 1 km NetCDFs into a zero-overwrite fp16 sidecar cache + fold-strict scalers."""
    t_start = time.monotonic()
    cdir = Path(compiled_dir) if compiled_dir is not None else cfg.compiled_dir
    ddir = Path(downscale_dir) if downscale_dir is not None else (cdir / "downscale")
    raw_dir = Path(mrms_dir) if mrms_dir is not None else default_mrms_processed_dir(cfg)
    sidecar_dir = default_mrms_sidecar_dir(ddir)
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    dat_path = sidecar_dir / MRMS_DAT_NAME
    scalers_path = sidecar_dir / MRMS_SCALERS_NAME
    meta_path = sidecar_dir / MRMS_META_NAME

    if (not overwrite) and dat_path.exists() and scalers_path.exists() and meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        print(f"[SKIP] Existing MRMS sidecar cache -> {sidecar_dir}", flush=True)
        return existing

    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    dates: list[str] = list(base_meta["dates"])
    n_days = int(base_meta["n_days"])
    h, w = map(int, base_meta["grid_shape"])
    n_folds = int(cfg.compile.n_folds)

    valid_land = np.load(ddir / "valid_land_mask.npy").astype(bool)
    spatial_folds = np.load(cdir / "spatial_folds.npy").astype(np.int8)
    n_land = int(valid_land.sum())

    torch_mod, dev_label = _resolve_compute_device(use_gpu=use_gpu)
    nc_files = sorted(raw_dir.glob("mrms_qpe_1km_*.nc"))
    if not nc_files:
        raise FileNotFoundError(f"No mrms_qpe_1km_*.nc files found in {raw_dir}")

    print(
        f"Building MRMS sidecar cache -> {sidecar_dir} | {len(nc_files)} yearly NCs | "
        f"shape=({n_days}, {len(MRMS_CHANNEL_NAMES)}, {h}, {w}) | device={dev_label} | log={progress_log_path}",
        flush=True,
    )

    date_to_idx = {d: i for i, d in enumerate(dates)}
    n_ch = len(MRMS_CHANNEL_NAMES)
    eff_chunk_t = min(max(1, int(chunk_t)), 64) if (h * w) > 200_000 else max(1, int(chunk_t))
    tmp_dat = sidecar_dir / f"{MRMS_DAT_NAME}.tmp"
    mm = np.memmap(tmp_dat, dtype=np.float16, mode="w+", shape=(n_days, n_ch, h, w))
    mm_gb = (n_days * n_ch * h * w * 2) / 1e9
    # Initialize in chunks to avoid giant single-allocation page faults
    for t0 in range(0, n_days, eff_chunk_t):
        t1 = min(n_days, t0 + eff_chunk_t)
        mm[t0:t1, 0::2] = np.float16(np.nan)
        mm[t0:t1, 1::2] = np.float16(0.0)
        if mm_gb >= 1.0:
            evict_memmap_pages(mm, t0, t1)

    tier_counts: dict[str, dict[str, int]] = {
        f"{win}h": {"missing": 0, "primary": 0, "fallback": 0} for win in MRMS_WINDOWS_HOURS
    }

    # --- Stage 1/3: Stream yearly NetCDFs directly into fp16 memmap (low RAM) ---
    t_s1 = time.monotonic()
    n_chunks = int(np.ceil(n_days / eff_chunk_t))
    total_steps = len(nc_files) + n_chunks * 2
    step_done = 0

    with FileProgressLogger("build-mrms-features", total=max(1, total_steps), log_path=progress_log_path) as prog:
        nc_iter = tqdm(nc_files, desc="[1/3] Stream NetCDFs -> fp16", disable=not show_progress, unit="yr")
        for nc_p in nc_iter:
            with xr.open_dataset(nc_p) as ds:
                nc_dates = pd.to_datetime(ds["time"].values).strftime("%Y-%m-%d").tolist()
                matched = [(local_i, date_to_idx[d]) for local_i, d in enumerate(nc_dates) if d in date_to_idx]
                if matched:
                    loc_idx = [m[0] for m in matched]
                    glob_idx = np.asarray([m[1] for m in matched], dtype=np.int64)
                    for win in MRMS_WINDOWS_HOURS:
                        arr = ds[f"prcp_{win}h"].values[loc_idx].astype(np.float32)
                        val = np.isfinite(arr) & (arr >= 0.0) & valid_land[None, :, :]
                        clean = np.where(val, np.clip(arr, 0.0, None), np.nan)

                        ch_p = MRMS_CHANNEL_NAMES.index(f"mrms_prcp_{win}h")
                        ch_v = MRMS_CHANNEL_NAMES.index(f"mrms_valid_{win}h")
                        mm[glob_idx, ch_p] = clean.astype(np.float16)
                        mm[glob_idx, ch_v] = val.astype(np.float16)

                        t_var = f"source_tier_{win}h"
                        if t_var in ds:
                            t_vals = ds[t_var].values[loc_idx]
                            tier_counts[f"{win}h"]["missing"] += int((t_vals == 0).sum())
                            tier_counts[f"{win}h"]["primary"] += int((t_vals == 1).sum())
                            tier_counts[f"{win}h"]["fallback"] += int((t_vals == 2).sum())
            step_done += 1
            prog.step(step_done, note=f"stage1 {nc_p.name}")
        print(f"  [1/3] Streamed {len(nc_files)} yearly NCs in {time.monotonic() - t_s1:.1f}s", flush=True)

        # --- Stage 2/3: Chunked 72H derivation from 3 consecutive 24H days ---
        t_s2 = time.monotonic()
        ch_p24 = MRMS_CHANNEL_NAMES.index("mrms_prcp_24h")
        ch_v24 = MRMS_CHANNEL_NAMES.index("mrms_valid_24h")
        ch_p72 = MRMS_CHANNEL_NAMES.index("mrms_prcp_72h")
        ch_v72 = MRMS_CHANNEL_NAMES.index("mrms_valid_72h")
        derived_72h_days = 0

        chunk_starts = list(range(0, n_days, eff_chunk_t))
        for t0 in tqdm(chunk_starts, desc="[2/3] Derive missing 72h", disable=not show_progress, unit="chunk"):
            t1 = min(n_days, t0 + eff_chunk_t)
            lo = max(0, t0 - 2)
            p24_sl = np.asarray(mm[lo:t1, ch_p24], dtype=np.float32)
            v24_sl = np.asarray(mm[lo:t1, ch_v24], dtype=np.float32) > 0.5
            p72_sl = np.asarray(mm[t0:t1, ch_p72], dtype=np.float32)
            v72_sl = np.asarray(mm[t0:t1, ch_v72], dtype=np.float32) > 0.5
            modified = False
            for local_i, t in enumerate(range(t0, t1)):
                if t < 2:
                    continue
                miss72 = (~v72_sl[local_i]) & valid_land
                if not np.any(miss72):
                    continue
                j = t - lo
                ok3 = v24_sl[j] & v24_sl[j - 1] & v24_sl[j - 2] & miss72
                if np.any(ok3):
                    sum3 = p24_sl[j] + p24_sl[j - 1] + p24_sl[j - 2]
                    p72_sl[local_i] = np.where(ok3, sum3, p72_sl[local_i])
                    v72_sl[local_i] = v72_sl[local_i] | ok3
                    derived_72h_days += 1
                    modified = True
            if modified:
                mm[t0:t1, ch_p72] = p72_sl.astype(np.float16)
                mm[t0:t1, ch_v72] = v72_sl.astype(np.float16)
            if mm_gb >= 1.0:
                evict_memmap_pages(mm, t0, t1)
            step_done += 1
            prog.step(step_done, note=f"stage2 days {t0}..{t1 - 1}")
        mm.flush()
        print(f"  [2/3] Derived {derived_72h_days} missing 72h days in {time.monotonic() - t_s2:.1f}s", flush=True)

        # --- Stage 3/3: Single-pass GPU/CPU fold-strict scalers + v11/v12 continuity audit ---
        t_s3 = time.monotonic()
        dates_arr = np.asarray(dates)
        is_v12_day = dates_arr >= MRMS_V12_SWITCH_DATE

        # Per-fold accumulators for O(1)-pass fold-strict log1p mean/std
        fold_cnt = np.zeros((3, n_folds), dtype=np.int64)
        fold_sum = np.zeros((3, n_folds), dtype=np.float64)
        fold_sum2 = np.zeros((3, n_folds), dtype=np.float64)

        # Per-era (0=v11, 1=v12) accumulators for continuity stats + fast 0.05 mm histogram for P95
        hist_edges = np.linspace(0.0, 500.0, 10001, dtype=np.float64)
        era_days = np.zeros(2, dtype=np.int64)
        era_valid_cnt = np.zeros((3, 2), dtype=np.int64)
        era_sum = np.zeros((3, 2), dtype=np.float64)
        era_rain1 = np.zeros((3, 2), dtype=np.int64)
        era_hist = np.zeros((3, 2, len(hist_edges) - 1), dtype=np.int64)
        era_max = np.zeros((3, 2), dtype=np.float64)

        # Daymet 24h correlation accumulators per era
        dm_mm, dm_idx, dm_offset, dm_src = _open_daymet_prcp_source(cdir, ddir, base_meta, n_days, h, w)
        dm_cnt = np.zeros(2, dtype=np.int64)
        dm_sum_m = np.zeros(2, dtype=np.float64)
        dm_sum_d = np.zeros(2, dtype=np.float64)
        dm_sum_mm = np.zeros(2, dtype=np.float64)
        dm_sum_dd = np.zeros(2, dtype=np.float64)
        dm_sum_md = np.zeros(2, dtype=np.float64)

        land_folds = spatial_folds[valid_land]
        fold_land_masks = [land_folds == f_id for f_id in range(n_folds)]
        if torch_mod is not None:
            dev = torch_mod.device("cuda:0")
            t_fold_masks = [torch_mod.from_numpy(m).to(dev) for m in fold_land_masks]
            t_land_idx = torch_mod.from_numpy(np.flatnonzero(valid_land)).to(dev)
        else:
            dev = None
            t_fold_masks = []
            t_land_idx = None

        try:
            for t0 in tqdm(
                chunk_starts,
                desc=f"[3/3] Scalers & continuity ({'GPU' if torch_mod else 'CPU'}, dm={dm_src})",
                disable=not show_progress,
                unit="chunk",
            ):
                t1 = min(n_days, t0 + eff_chunk_t)
                slab = np.asarray(mm[t0:t1], dtype=np.float32)  # (dt, 6, H, W)
                dt_len = t1 - t0
                v12_sl = is_v12_day[t0:t1]
                era_days[0] += int((~v12_sl).sum())
                era_days[1] += int(v12_sl.sum())

                dm_sl = None
                if dm_mm is not None:
                    dm_sl = np.asarray(dm_mm[t0:t1, dm_idx], dtype=np.float32)
                    if dm_offset != 0.0:
                        dm_sl = dm_sl + dm_offset
                    dm_sl = dm_sl.reshape(dt_len, -1)[:, valid_land.ravel()]

                for w_i, win in enumerate(MRMS_WINDOWS_HOURS):
                    p_ch = slab[:, w_i * 2].reshape(dt_len, -1)
                    v_ch = slab[:, w_i * 2 + 1].reshape(dt_len, -1)

                    if torch_mod is not None and dev is not None and t_land_idx is not None:
                        p_gpu = torch_mod.from_numpy(p_ch).to(dev, non_blocking=True).index_select(1, t_land_idx)
                        v_gpu = torch_mod.from_numpy(v_ch).to(dev, non_blocking=True).index_select(1, t_land_idx) > 0.5
                        fin_gpu = v_gpu & torch_mod.isfinite(p_gpu)
                        lp_gpu = torch_mod.where(fin_gpu, torch_mod.log1p(torch_mod.clamp(p_gpu, min=0.0)), 0.0).double()
                        lp2_gpu = lp_gpu * lp_gpu
                        for f_id in range(n_folds):
                            fm = t_fold_masks[f_id]
                            fc = int(fin_gpu[:, fm].sum().item())
                            if fc > 0:
                                fold_cnt[w_i, f_id] += fc
                                fold_sum[w_i, f_id] += float(lp_gpu[:, fm].sum().item())
                                fold_sum2[w_i, f_id] += float(lp2_gpu[:, fm].sum().item())
                        p_land = p_gpu.cpu().numpy()
                        fin_land = fin_gpu.cpu().numpy()
                    else:
                        p_land = p_ch[:, valid_land.ravel()]
                        fin_land = (v_ch[:, valid_land.ravel()] > 0.5) & np.isfinite(p_land)
                        lp_land = np.where(fin_land, np.log1p(np.clip(p_land, 0.0, None)), 0.0).astype(np.float64)
                        for f_id in range(n_folds):
                            fm = fold_land_masks[f_id]
                            fc = int(fin_land[:, fm].sum())
                            if fc > 0:
                                fold_cnt[w_i, f_id] += fc
                                vals_f = lp_land[:, fm]
                                fold_sum[w_i, f_id] += float(vals_f.sum())
                                fold_sum2[w_i, f_id] += float((vals_f * vals_f).sum())

                    # Per-era continuity stats
                    for era_id, emask in ((0, ~v12_sl), (1, v12_sl)):
                        if not np.any(emask):
                            continue
                        p_e = p_land[emask]
                        f_e = fin_land[emask]
                        vals = p_e[f_e]
                        if vals.size > 0:
                            era_valid_cnt[w_i, era_id] += int(vals.size)
                            era_sum[w_i, era_id] += float(vals.astype(np.float64).sum())
                            era_rain1[w_i, era_id] += int((vals >= 1.0).sum())
                            era_max[w_i, era_id] = max(era_max[w_i, era_id], float(vals.max()))
                            h_c, _ = np.histogram(np.clip(vals, 0.0, 499.999), bins=hist_edges)
                            era_hist[w_i, era_id] += h_c
                        if win == 24 and dm_sl is not None:
                            d_e = dm_sl[emask]
                            ok = f_e & np.isfinite(d_e)
                            n_ok = int(ok.sum())
                            if n_ok > 0:
                                mv = p_e[ok].astype(np.float64)
                                dv = d_e[ok].astype(np.float64)
                                dm_cnt[era_id] += n_ok
                                dm_sum_m[era_id] += float(mv.sum())
                                dm_sum_d[era_id] += float(dv.sum())
                                dm_sum_mm[era_id] += float((mv * mv).sum())
                                dm_sum_dd[era_id] += float((dv * dv).sum())
                                dm_sum_md[era_id] += float((mv * dv).sum())

                del slab, dm_sl
                if mm_gb >= 1.0:
                    evict_memmap_pages(mm, t0, t1)
                if dm_mm is not None and isinstance(dm_mm, np.memmap):
                    evict_memmap_pages(dm_mm, t0, t1)
                step_done += 1
                prog.step(step_done, note=f"stage3 days {t0}..{t1 - 1}")
        finally:
            if dm_mm is not None:
                del dm_mm
        print(f"  [3/3] Computed 5-fold scalers & continuity audit in {time.monotonic() - t_s3:.1f}s", flush=True)

    del mm
    os.replace(tmp_dat, dat_path)

    # Assemble exact fold-strict scalers by subtracting val_fold from total
    scalers: dict[str, dict[str, dict[str, float]]] = {}
    for val_fold in range(n_folds):
        fold_sc: dict[str, dict[str, float]] = {}
        for w_i, win in enumerate(MRMS_WINDOWS_HOURS):
            p_name = f"mrms_prcp_{win}h"
            v_name = f"mrms_valid_{win}h"
            tr_c = int(fold_cnt[w_i].sum() - fold_cnt[w_i, val_fold])
            if tr_c > 0:
                tr_s = float(fold_sum[w_i].sum() - fold_sum[w_i, val_fold])
                tr_s2 = float(fold_sum2[w_i].sum() - fold_sum2[w_i, val_fold])
                mean_v = tr_s / tr_c
                var_v = max(0.0, (tr_s2 / tr_c) - (mean_v * mean_v))
                std_v = float(max(1e-6, np.sqrt(var_v)))
            else:
                mean_v, std_v = 0.0, 1.0
            fold_sc[p_name] = {"mean": float(mean_v), "std": std_v}
            fold_sc[v_name] = {"mean": 0.0, "std": 1.0}
        scalers[f"fold_{val_fold}"] = fold_sc
    _atomic_write_json(scalers_path, scalers)

    continuity: dict[str, dict[str, Any]] = {}
    for w_i, win in enumerate(MRMS_WINDOWS_HOURS):
        w_dict: dict[str, Any] = {}
        for era_id, era_name in ((0, "v11_2015_2020"), (1, "v12_2020_2025")):
            nd = int(era_days[era_id])
            if nd == 0:
                w_dict[era_name] = {"n_days": 0}
                continue
            vc = int(era_valid_cnt[w_i, era_id])
            denom = max(1, nd * n_land)
            entry: dict[str, Any] = {
                "n_days": nd,
                "valid_frac": float(vc / denom),
                "mean_mm": float(era_sum[w_i, era_id] / vc) if vc > 0 else float("nan"),
                "p95_mm": _hist_p95(era_hist[w_i, era_id], hist_edges, era_max[w_i, era_id]) if vc > 0 else float("nan"),
                "rain_day_1mm_freq": float(era_rain1[w_i, era_id] / vc) if vc > 0 else float("nan"),
            }
            if win == 24 and dm_cnt[era_id] > 100:
                nc = float(dm_cnt[era_id])
                mm_m = dm_sum_m[era_id] / nc
                dd_m = dm_sum_d[era_id] / nc
                cov = (dm_sum_md[era_id] / nc) - mm_m * dd_m
                vm = max(0.0, (dm_sum_mm[era_id] / nc) - mm_m * mm_m)
                vd = max(0.0, (dm_sum_dd[era_id] / nc) - dd_m * dd_m)
                if vm > 1e-12 and vd > 1e-12:
                    entry["daymet_pearson_r"] = float(cov / np.sqrt(vm * vd))
                entry["mrms_to_daymet_mean_ratio"] = float(mm_m / max(1e-6, dd_m))
            w_dict[era_name] = entry
        continuity[f"{win}h"] = w_dict

    meta_out: dict[str, Any] = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "n_days": n_days,
        "grid_shape": [h, w],
        "dtype": "float16",
        "dat_file": MRMS_DAT_NAME,
        "scalers_file": MRMS_SCALERS_NAME,
        "channel_names": list(MRMS_CHANNEL_NAMES),
        "log1p_channels": sorted(MRMS_LOG1P_CHANNELS),
        "unscaled_channels": [c for c in MRMS_CHANNEL_NAMES if c not in MRMS_LOG1P_CHANNELS],
        "cutoff_utc_hour": MRMS_TARGET_CUTOFF_UTC_HOUR,
        "native_resolution_km": 1.0,
        "v11_product": "GaugeCorr_QPE_{06H,24H,72H}",
        "v12_product": "MultiSensor_QPE_{06H,24H,72H}_Pass2",
        "v12_switch_date": MRMS_V12_SWITCH_DATE,
        "derived_72h_from_24h_days": int(derived_72h_days),
        "source_tier_counts": tier_counts,
        "v11_vs_v12_continuity": continuity,
    }
    _atomic_write_json(meta_path, meta_out)
    print(
        f"Built MRMS sidecar cache -> {sidecar_dir} ({dat_path.stat().st_size / 1e9:.2f} GB) in {time.monotonic() - t_start:.1f}s",
        flush=True,
    )
    return meta_out


def verify_mrms_feature_cache(
    cfg: PipelineConfig,
    compiled_dir: str | Path | None = None,
    downscale_dir: str | Path | None = None,
    chunk_t: int = 256,
    use_gpu: bool = True,
    show_progress: bool = True,
    progress_log_path: Path = Path("/tmp/thesis_sm_progress.log"),
) -> dict[str, Any]:
    """Verify MRMS sidecar memmap, fold-strict scalers, and station-pixel Daymet correlation in one fast pass."""
    t_start = time.monotonic()
    cdir = Path(compiled_dir) if compiled_dir is not None else cfg.compiled_dir
    ddir = Path(downscale_dir) if downscale_dir is not None else (cdir / "downscale")
    sidecar_dir = default_mrms_sidecar_dir(ddir)

    meta_path = sidecar_dir / MRMS_META_NAME
    scalers_path = sidecar_dir / MRMS_SCALERS_NAME
    dat_path = sidecar_dir / MRMS_DAT_NAME
    for p in (meta_path, scalers_path, dat_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing MRMS sidecar artifact: {p}")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    with scalers_path.open("r", encoding="utf-8") as f:
        scalers = json.load(f)

    n_days = int(meta["n_days"])
    h, w = map(int, meta["grid_shape"])
    ch_names = list(meta["channel_names"])
    expected_bytes = n_days * len(ch_names) * h * w * 2
    actual_bytes = dat_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"Size mismatch for {dat_path}: {actual_bytes} != {expected_bytes}")

    torch_mod, dev_label = _resolve_compute_device(use_gpu=use_gpu)
    print(
        f"Verifying MRMS sidecar cache -> {sidecar_dir} ({actual_bytes / 1e9:.2f} GB) | device={dev_label}",
        flush=True,
    )

    mm = np.memmap(dat_path, dtype=np.float16, mode="r", shape=(n_days, len(ch_names), h, w))
    valid_land = np.load(ddir / "valid_land_mask.npy").astype(bool)
    n_land = int(valid_land.sum())
    n_ch = len(ch_names)
    land_flat = np.flatnonzero(valid_land)
    dev = torch_mod.device("cuda:0") if torch_mod is not None else None
    t_land_idx = torch_mod.from_numpy(land_flat).to(dev) if (torch_mod is not None and dev is not None) else None

    ch_fin_cnt = np.zeros(n_ch, dtype=np.int64)
    ch_val_cnt = np.zeros(n_ch, dtype=np.int64)
    ch_sum = np.zeros(n_ch, dtype=np.float64)
    ch_max = np.full(n_ch, -np.inf, dtype=np.float64)

    eff_ver_chunk = min(max(1, int(chunk_t)), 64) if (h * w) > 200_000 else max(1, int(chunk_t))
    chunk_starts = list(range(0, n_days, eff_ver_chunk))
    try:
        with FileProgressLogger("verify-mrms-features", total=len(chunk_starts) + 1, log_path=progress_log_path) as prog:
            for c_i, t0 in enumerate(
                tqdm(chunk_starts, desc=f"[1/2] Scan memmap ({'GPU' if torch_mod else 'CPU'})", disable=not show_progress, unit="chunk"),
                start=1,
            ):
                t1 = min(n_days, t0 + eff_ver_chunk)
                slab = np.asarray(mm[t0:t1], dtype=np.float32).reshape(t1 - t0, n_ch, -1)
                if torch_mod is not None and dev is not None and t_land_idx is not None:
                    sl_gpu = torch_mod.from_numpy(slab).to(dev, non_blocking=True).index_select(2, t_land_idx)
                    for i, cname in enumerate(ch_names):
                        arr = sl_gpu[:, i, :]
                        fin = torch_mod.isfinite(arr)
                        if cname.startswith("mrms_valid_"):
                            bad_bin = fin & (arr != 0.0) & (arr != 1.0)
                            if bool(bad_bin.any().item()):
                                raise ValueError(f"Non-binary values found in {cname}")
                            ch_val_cnt[i] += int((arr > 0.5).sum().item())
                        else:
                            if bool((fin & (arr < 0.0)).any().item()):
                                raise ValueError(f"Negative precipitation values found in {cname}")
                            fc = int(fin.sum().item())
                            if fc > 0:
                                ch_fin_cnt[i] += fc
                                ch_sum[i] += float(torch_mod.where(fin, arr, 0.0).double().sum().item())
                                ch_max[i] = max(ch_max[i], float(torch_mod.where(fin, arr, -1e9).max().item()))
                else:
                    sl_land = slab[:, :, land_flat]
                    for i, cname in enumerate(ch_names):
                        arr = sl_land[:, i, :]
                        fin = np.isfinite(arr)
                        if cname.startswith("mrms_valid_"):
                            if np.any(fin & (arr != 0.0) & (arr != 1.0)):
                                raise ValueError(f"Non-binary values found in {cname}")
                            ch_val_cnt[i] += int((arr > 0.5).sum())
                        else:
                            if np.any(fin & (arr < 0.0)):
                                raise ValueError(f"Negative precipitation values found in {cname}")
                            fc = int(fin.sum())
                            if fc > 0:
                                ch_fin_cnt[i] += fc
                                vals = arr[fin]
                                ch_sum[i] += float(vals.astype(np.float64).sum())
                                ch_max[i] = max(ch_max[i], float(vals.max()))
                del slab
                if actual_bytes >= 1_000_000_000:
                    evict_memmap_pages(mm, t0, t1)
                prog.step(c_i, note=f"days {t0}..{t1 - 1}")

            stats: dict[str, Any] = {}
            denom = max(1, n_days * n_land)
            for i, cname in enumerate(ch_names):
                if cname.startswith("mrms_valid_"):
                    stats[cname] = {"valid_frac": float(ch_val_cnt[i] / denom)}
                else:
                    fc = int(ch_fin_cnt[i])
                    stats[cname] = {
                        "finite_frac": float(fc / denom),
                        "mean_mm": float(ch_sum[i] / fc) if fc > 0 else float("nan"),
                        "max_mm": float(ch_max[i]) if fc > 0 else float("nan"),
                    }

            # Stage 2/2: Station-pixel Daymet correlation
            obs_path = ddir / "ground_station_obs.parquet"
            station_daymet_corr = float("nan")
            if obs_path.exists():
                with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
                    base_meta = json.load(f)
                dm_mm, dm_idx, dm_offset, dm_src = _open_daymet_prcp_source(cdir, ddir, base_meta, n_days, h, w)
                if dm_mm is not None:
                    df_obs = pd.read_parquet(obs_path)
                    t_idx = df_obs["time_idx"].to_numpy(dtype=np.int64)
                    rr = df_obs["row"].to_numpy(dtype=np.int64)
                    cc = df_obs["col"].to_numpy(dtype=np.int64)
                    p24_idx = ch_names.index("mrms_prcp_24h")
                    mrms_st = np.asarray(mm[t_idx, p24_idx, rr, cc], dtype=np.float32)
                    try:
                        dm_st = np.asarray(dm_mm[t_idx, dm_idx, rr, cc], dtype=np.float32) + float(dm_offset)
                    finally:
                        del dm_mm
                    ok = np.isfinite(mrms_st) & np.isfinite(dm_st)
                    if int(ok.sum()) > 10:
                        station_daymet_corr = float(np.corrcoef(mrms_st[ok], dm_st[ok])[0, 1])
                    print(f"  [2/2] Station Daymet 24h r={station_daymet_corr:.4f} (via {dm_src})", flush=True)
            prog.step(len(chunk_starts) + 1, note="station_daymet_corr")
    finally:
        del mm

    report = {
        "verified": True,
        "sidecar_dir": str(sidecar_dir),
        "n_folds_scalers": len(scalers),
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "channel_stats": stats,
        "station_daymet_24h_r": station_daymet_corr,
        "v11_vs_v12_continuity": meta.get("v11_vs_v12_continuity", {}),
    }
    print(json.dumps(report, indent=2), flush=True)
    return report
