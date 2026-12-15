"""Shared GeoTIFF, NetCDF, manifest, and skew-transform helpers."""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.warp import Resampling

from thesis_sm.grid import MasterGrid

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
