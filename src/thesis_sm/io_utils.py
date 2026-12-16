"""Shared GeoTIFF, NetCDF, manifest, and skew-transform helpers."""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.warp import Resampling, transform_bounds

from thesis_sm.grid import MasterGrid, _sinu_params, fix_spherical_crs, is_sinusoidal

DATE_RE = re.compile(r"(\d{4})_?(\d{2})_?(\d{2})")


def configure_gdal(cache_mb: int = 256, num_threads: int = 4) -> None:
    """Apply memory-safe GDAL environment defaults and quiet empty-slice warnings."""
    os.environ["GDAL_CACHEMAX"] = str(cache_mb)
    os.environ["GDAL_NUM_THREADS"] = str(num_threads)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)


def find_raw_tifs(raw_dir: Path, pattern: str) -> list[Path]:
    """Find raw GeoTIFFs whether stored flat in Raw/ or inside dataset subfolders."""
    if not raw_dir.exists():
        return []
    return sorted(raw_dir.rglob(pattern))


def read_bands_fast(
    src: rasterio.DatasetReader,
    band_indices: Sequence[int],
) -> tuple[np.ndarray, dict[int, int]]:
    """Read unique 1-based band indices in a single fast pass.

    On pixel-interleaved GeoTIFFs (e.g. GEE LZW exports), passing a band-index list to
    ``src.read(uniq)`` forces GDAL down its slow per-band ``IRasterIO`` loop (2-3x slower
    per tile and up to N× re-decompression on full rasters). Iterating native blocks with
    ``src.read(window=win)`` (no band list) hits GDAL's fast direct pixel-interleave path
    and decompresses every tile exactly once.
    """
    uniq = sorted({int(b) for b in band_indices})
    if not uniq:
        dtype = src.dtypes[0] if src.count > 0 else np.float32
        return np.empty((0, src.height, src.width), dtype=dtype), {}
    if src.interleaving == rasterio.enums.Interleaving.pixel and len(uniq) > 1:
        raw = np.empty((len(uniq), src.height, src.width), dtype=src.dtypes[0])
        is_all = len(uniq) == src.count and uniq[0] == 1 and uniq[-1] == src.count
        idx0 = None if is_all else np.asarray([b - 1 for b in uniq], dtype=np.intp)
        for _, win in src.block_windows(1):
            r0, r1 = int(win.row_off), int(win.row_off + win.height)
            c0, c1 = int(win.col_off), int(win.col_off + win.width)
            tile = src.read(window=win)
            raw[:, r0:r1, c0:c1] = tile if is_all else tile[idx0]
        return raw, {b: i for i, b in enumerate(uniq)}
    if len(uniq) == src.count and uniq[0] == 1 and uniq[-1] == src.count:
        return src.read(), {b: b - 1 for b in uniq}
    return src.read(uniq), {b: i for i, b in enumerate(uniq)}


def evict_memmap_pages(
    mm: np.memmap,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> None:
    """Flush and advise the OS to drop clean page-cache pages for a memmap slice.

    Prevents multi-tens-of-GB memmap writes (e.g. 59.5 GB ``swir_flux.dat``) from filling
    all system RAM with page cache and pushing active Python buffers into swap.
    """
    try:
        mm.flush()
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
            return
        fname = getattr(mm, "filename", None)
        if not fname:
            return
        row_bytes = int(np.prod(mm.shape[1:])) * mm.dtype.itemsize if mm.ndim > 1 else mm.dtype.itemsize
        end_i = mm.shape[0] if end_idx is None else min(int(end_idx), mm.shape[0])
        start_i = max(0, int(start_idx))
        if end_i <= start_i:
            return
        off = int(getattr(mm, "offset", 0)) + start_i * row_bytes
        length = (end_i - start_i) * row_bytes
        fd = os.open(fname, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, off, length, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def tif_intersects_grid(tif_path: Path, grid: MasterGrid) -> bool:
    """Fast header-only check whether a GeoTIFF's spatial extent overlaps ``grid``."""
    try:
        with rasterio.open(tif_path) as src:
            if src.crs is None:
                return True
            left, bottom, right, top = src.bounds
            if is_sinusoidal(src.crs):
                r_val, lon0 = _sinu_params(src.crs)
                w_lon, s_lat, e_lon, n_lat = grid.bbox_wgs84
                lons = np.linspace(w_lon, e_lon, 5)
                lats = np.linspace(s_lat, n_lat, 5)
                glon, glat = np.meshgrid(lons, lats)
                phi = np.deg2rad(glat)
                lam = np.deg2rad(glon - lon0)
                sx = r_val * lam * np.cos(phi)
                sy = r_val * phi
                pad = max(5000.0, 4.0 * max(abs(src.transform.a), abs(src.transform.e)))
                return not (
                    float(sx.max()) + pad < left
                    or float(sx.min()) - pad > right
                    or float(sy.max()) + pad < bottom
                    or float(sy.min()) - pad > top
                )
            src_crs = fix_spherical_crs(src.crs)
            t_left, t_bottom, t_right, t_top = transform_bounds(
                src_crs, grid.crs, left, bottom, right, top, densify_pts=8
            )
            g_left = grid.origin_x
            g_right = grid.origin_x + grid.width * grid.resolution_m
            g_top = grid.origin_y
            g_bottom = grid.origin_y - grid.height * grid.resolution_m
            pad = max(2.0 * grid.resolution_m, 2.0 * max(abs(src.transform.a), abs(src.transform.e)))
            return not (
                t_right + pad < g_left
                or t_left - pad > g_right
                or t_top + pad < g_bottom
                or t_bottom - pad > g_top
            )
    except Exception:
        return True


def parse_resampling(name: str) -> Resampling:
    mapping = {
        "bilinear": Resampling.bilinear,
        "average": Resampling.average,
        "nearest": Resampling.nearest,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported resampling mode: {name!r}")
    return mapping[key]


def index_geotiff_bands(
    tif_path: Path,
    expected_bands: list[str],
    manifest_csv: Path | None = None,
) -> pd.DataFrame:
    """Return DataFrame(band_idx, date, var) without loading pixel data into RAM."""
    with rasterio.open(tif_path) as src:
        band_names = list(src.descriptions) if any(src.descriptions) else []
        count = src.count

    if manifest_csv is not None and manifest_csv.exists() and manifest_csv.stat().st_size > 0:
        df = pd.read_csv(manifest_csv)
        name_to_idx = {name: i + 1 for i, name in enumerate(band_names)}
        expected_set = set(expected_bands) if expected_bands else None
        rows = []
        for row_idx, row in df.iterrows():
            band_name = str(row["band"])
            b_idx = name_to_idx.get(row["stacked_band_name"], row_idx + 1)
            if expected_set is not None and band_name not in expected_set:
                continue
            rows.append({"band_idx": int(b_idx), "date": str(row["date"]), "var": band_name})
        return pd.DataFrame(rows)

    sorted_bands = sorted(expected_bands, key=len, reverse=True)
    rows = []
    for b_idx in range(1, count + 1):
        desc = band_names[b_idx - 1] if b_idx - 1 < len(band_names) else ""
        m = DATE_RE.search(desc)
        if not m:
            continue
        dt_str = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        var = next((b for b in sorted_bands if desc.endswith(f"_{b}") or desc == b), None)
        if var is not None:
            rows.append({"band_idx": b_idx, "date": dt_str, "var": var})
    return pd.DataFrame(rows)


def make_xr_dataset(
    grid: MasterGrid,
    data_dict: dict[str, np.ndarray],
    dates: pd.DatetimeIndex,
    attrs: dict | None = None,
) -> xr.Dataset:
    data_vars = {k: (("time", "y", "x"), v.astype("float32")) for k, v in data_dict.items()}
    ds = xr.Dataset(
        data_vars=data_vars,
        coords={"time": dates, "y": grid.y_coords, "x": grid.x_coords},
        attrs=dict(attrs or {}),
    )
    ds.attrs["crs"] = grid.crs
    return ds


def is_valid_nc(nc_path: Path, required_var: str, required_attrs: dict | None = None) -> bool:
    """True only if nc_path exists, is non-empty, has required_var and matching attrs."""
    if not nc_path.exists() or nc_path.stat().st_size < 1024:
        return False
    try:
        with xr.open_dataset(nc_path) as ds_chk:
            if required_attrs and any(ds_chk.attrs.get(k) != v for k, v in required_attrs.items()):
                return False
            return required_var in ds_chk.data_vars
    except Exception:
        return False


def save_nc(ds: xr.Dataset, out_path: Path) -> None:
    """Atomically write an xarray Dataset via a .tmp file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    for eng in ("netcdf4", "h5netcdf"):
        try:
            enc = {v: {"zlib": True, "complevel": 1} for v in ds.data_vars}
            ds.to_netcdf(tmp_path, engine=eng, encoding=enc)
            os.replace(tmp_path, out_path)
            return
        except (ImportError, ValueError, ModuleNotFoundError):
            if tmp_path.exists():
                tmp_path.unlink()
            continue
    ds.to_netcdf(tmp_path)
    os.replace(tmp_path, out_path)


def apply_skew_transform(
    arr: np.ndarray,
    name: str,
    log1p_channels: Iterable[str],
    log_static_channels: Iterable[str],
) -> np.ndarray:
    """Apply configured heavy-tail log1p/log transforms before standardization."""
    if name in log1p_channels:
        return np.log1p(np.clip(arr, 0.0, None))
    if name in log_static_channels:
        return np.log(np.clip(arr, 1e-6, None))
    return arr


def resolve_memmap_dtype(meta: dict, key: str, default: str = "float32") -> np.dtype:
    """Resolve numpy dtype from metadata.json key, defaulting to float32 for legacy datasets."""
    return np.dtype(str(meta.get(key, default)))


def open_dynamic_base_memmap(
    compiled_dir: Path | str,
    meta: dict,
    mode: str = "r",
) -> np.memmap:
    """Open Compiled/dynamic_base.dat with the dtype recorded in metadata.json."""
    h, w = int(meta["grid_shape"][0]), int(meta["grid_shape"][1])
    t_len = int(meta["n_days"])
    c_base = len(meta["dynamic_base_names"])
    dtype = resolve_memmap_dtype(meta, "dynamic_base_dtype", "float32")
    return np.memmap(Path(compiled_dir) / "dynamic_base.dat", dtype=dtype, mode=mode, shape=(t_len, c_base, h, w))


def open_lst_4a_memmap(
    compiled_dir: Path | str,
    meta: dict,
    mode: str = "r",
) -> np.memmap:
    """Open Compiled/lst_recon_4a.dat with the dtype recorded in metadata.json."""
    h, w = int(meta["grid_shape"][0]), int(meta["grid_shape"][1])
    t_len = int(meta["n_days"])
    c_lst = len(meta["lst_recon_4a_names"])
    dtype = resolve_memmap_dtype(meta, "lst_recon_4a_dtype", "float32")
    return np.memmap(Path(compiled_dir) / "lst_recon_4a.dat", dtype=dtype, mode=mode, shape=(t_len, c_lst, h, w))
