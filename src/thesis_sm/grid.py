"""Master 1 km grid definition, coordinate projections, and datum-safe MODIS Sinusoidal warp."""

from __future__ import annotations

import math
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS, Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform as warp_transform, transform_bounds

if TYPE_CHECKING:
    from thesis_sm.config import PipelineConfig

try:
    from numba import njit, prange

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False


if _HAS_NUMBA:

    @njit(parallel=True, nogil=True, cache=True)
    def _warp_sinu_avg_numba(
        src_flat: np.ndarray,
        idx: np.ndarray,
        inb: np.ndarray,
        has_nodata: bool,
        nodata_val: float,
        out: np.ndarray,
    ) -> None:
        n_b = src_flat.shape[0]
        n_taps, h, w = idx.shape
        for b in prange(n_b):
            band = src_flat[b]
            for r in range(h):
                for c in range(w):
                    acc = 0.0
                    cnt = 0
                    for t in range(n_taps):
                        if inb[t, r, c]:
                            v = band[idx[t, r, c]]
                            if math.isfinite(v) and (not has_nodata or v != nodata_val):
                                acc += v
                                cnt += 1
                    if cnt > 0:
                        out[b, r, c] = np.float32(acc / cnt)
                    else:
                        out[b, r, c] = np.float32(np.nan)

    @njit(parallel=True, nogil=True, cache=True)
    def _warp_sinu_bilinear_numba(
        src_flat: np.ndarray,
        idx: np.ndarray,
        inb: np.ndarray,
        weights: np.ndarray,
        has_nodata: bool,
        nodata_val: float,
        out: np.ndarray,
    ) -> None:
        n_b = src_flat.shape[0]
        _, h, w = idx.shape
        for b in prange(n_b):
            band = src_flat[b]
            for r in range(h):
                for c in range(w):
                    acc = 0.0
                    wsum = 0.0
                    for t in range(4):
                        if inb[t, r, c]:
                            v = band[idx[t, r, c]]
                            if math.isfinite(v) and (not has_nodata or v != nodata_val):
                                wt = weights[t, r, c]
                                acc += v * wt
                                wsum += wt
                    if wsum > 1e-6:
                        out[b, r, c] = np.float32(acc / wsum)
                    else:
                        out[b, r, c] = np.float32(np.nan)

MODIS_SINU_R = 6371007.181
MODIS_GEOREF_TAG = "sinu-sphere-lonlat-passthrough-v2"
MODIS_GEOREF_ATTRS = {"modis_georef": MODIS_GEOREF_TAG}

# NSIDC EASE-Grid 2.0 Global 9 km (M09 / SMAP L4 SPL4SMGP native grid, EPSG:6933)
SMAP_EASE2_CRS = "EPSG:6933"
# GEE's CRS parser rejects "EPSG:6933"; Export.image.toDrive requires WKT1_GDAL.
SMAP_EASE2_WKT: str = CRS.from_epsg(6933).to_wkt("WKT1_GDAL")
SMAP_EASE2_M09_NCOLS = 3856
SMAP_EASE2_M09_NROWS = 1624
SMAP_EASE2_M09_X0 = -17367530.445161499
SMAP_EASE2_M09_Y0 = 7314540.830638600
SMAP_EASE2_M09_DX = (2.0 * abs(SMAP_EASE2_M09_X0)) / float(SMAP_EASE2_M09_NCOLS)
SMAP_EASE2_M09_DY = (2.0 * abs(SMAP_EASE2_M09_Y0)) / float(SMAP_EASE2_M09_NROWS)
SMAP_EASE2_M09_CRS_TRANSFORM: list[float] = [
    SMAP_EASE2_M09_DX,
    0.0,
    SMAP_EASE2_M09_X0,
    0.0,
    -SMAP_EASE2_M09_DY,
    SMAP_EASE2_M09_Y0,
]

_WGS84_TO_EASE2 = Transformer.from_crs("EPSG:4326", SMAP_EASE2_CRS, always_xy=True)
_EASE2_TO_WGS84 = Transformer.from_crs(SMAP_EASE2_CRS, "EPSG:4326", always_xy=True)


def smap_9km_grid_edges(
    bbox: tuple[float, float, float, float],
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Snap a WGS84 [west, south, east, north] bbox outward to exact SMAP 9 km (EPSG:6933 M09) edges."""
    west, south, east, north = (float(x) for x in bbox)
    if not (west < east and south < north):
        raise ValueError(f"Invalid bbox [west, south, east, north]: {bbox}")

    x_min, y_min = _WGS84_TO_EASE2.transform(west, south)
    x_max, y_max = _WGS84_TO_EASE2.transform(east, north)
    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if y_min > y_max:
        y_min, y_max = y_max, y_min

    col_min = max(0, min(SMAP_EASE2_M09_NCOLS - 1, math.floor((x_min - SMAP_EASE2_M09_X0) / SMAP_EASE2_M09_DX + eps)))
    col_max = max(col_min + 1, min(SMAP_EASE2_M09_NCOLS, math.ceil((x_max - SMAP_EASE2_M09_X0) / SMAP_EASE2_M09_DX - eps)))
    row_min = max(0, min(SMAP_EASE2_M09_NROWS - 1, math.floor((SMAP_EASE2_M09_Y0 - y_max) / SMAP_EASE2_M09_DY + eps)))
    row_max = max(row_min + 1, min(SMAP_EASE2_M09_NROWS, math.ceil((SMAP_EASE2_M09_Y0 - y_min) / SMAP_EASE2_M09_DY - eps)))

    xs = SMAP_EASE2_M09_X0 + np.arange(col_min, col_max + 1, dtype=np.float64) * SMAP_EASE2_M09_DX
    ys = SMAP_EASE2_M09_Y0 - np.arange(row_min, row_max + 1, dtype=np.float64) * SMAP_EASE2_M09_DY

    lon_edges, _ = _EASE2_TO_WGS84.transform(xs, np.zeros_like(xs))
    _, lat_edges = _EASE2_TO_WGS84.transform(np.zeros_like(ys), ys)

    lon_edges_list = [float(v) for v in lon_edges]
    lat_edges_list = sorted(float(v) for v in lat_edges)
    snapped_bbox = (lon_edges_list[0], lat_edges_list[0], lon_edges_list[-1], lat_edges_list[-1])

    return {
        "snapped_bbox": snapped_bbox,
        "lon_edges": lon_edges_list,
        "lat_edges": lat_edges_list,
        "n_cols": int(col_max - col_min),
        "n_rows": int(row_max - row_min),
        "col_range": (int(col_min), int(col_max)),
        "row_range": (int(row_min), int(row_max)),
    }


def snap_bbox_to_smap_9km(
    bbox: tuple[float, float, float, float],
    eps: float = 1e-6,
) -> tuple[float, float, float, float]:
    """Return a WGS84 [west, south, east, north] bbox snapped outward to SMAP 9 km pixel edges."""
    return smap_9km_grid_edges(bbox, eps=eps)["snapped_bbox"]


def is_sinusoidal(crs: Any) -> bool:
    """Return True if a rasterio CRS uses a sinusoidal projection."""
    if crs is None:
        return False
    for getter in (lambda: crs.to_proj4(), lambda: crs.to_wkt()):
        try:
            if "sinu" in getter().lower():
                return True
        except Exception:
            pass
    return False


def fix_spherical_crs(src_crs: Any) -> Any:
    """Best-effort PROJ workaround for non-sinusoidal spherical CRSs."""
    try:
        p4 = src_crs.to_proj4()
        if (
            ("+R=" in p4 or "+b=" in p4)
            and "+datum=" not in p4
            and "+nadgrids=" not in p4
            and "+towgs84=" not in p4
        ):
            if "+R=" in p4:
                return rasterio.crs.CRS.from_proj4(p4 + " +nadgrids=@null +wktext")
    except Exception:
        pass
    return src_crs


def _sinu_params(crs: Any) -> tuple[float, float]:
    """Return (sphere_radius_m, central_meridian_deg) of a sinusoidal CRS."""
    r_val, lon0 = MODIS_SINU_R, 0.0
    try:
        p4 = crs.to_proj4()
        m = re.search(r"\+R=([0-9.]+)", p4) or re.search(r"\+a=([0-9.]+)", p4)
        if m:
            r_val = float(m.group(1))
        m = re.search(r"\+lon_0=(-?[0-9.]+)", p4)
        if m:
            lon0 = float(m.group(1))
    except Exception:
        pass
    return r_val, lon0


@dataclass
class MasterGrid:
    """Target 1 km metric grid with instance-scoped reprojection helpers."""

    crs: str
    resolution_m: float
    height: int
    width: int
    origin_x: float
    origin_y: float
    transform: Affine
    x_coords: np.ndarray
    y_coords: np.ndarray
    bbox_wgs84: tuple[float, float, float, float]
    _sinu_cache: dict = field(default_factory=dict, repr=False, compare=False)
    _sinu_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @classmethod
    def from_config(cls, cfg: PipelineConfig) -> "MasterGrid":
        target_crs = cfg.region.resolved_crs()
        res_m = float(cfg.region.resolution_m)
        bbox = cfg.region.bbox
        minx, miny, maxx, maxy = transform_bounds("EPSG:4326", target_crs, *bbox)

        origin_x = float(np.floor(minx / res_m) * res_m)
        origin_y = float(np.ceil(maxy / res_m) * res_m)
        height, width = cfg.region.resolved_grid_shape()
        tf = from_origin(origin_x, origin_y, res_m, res_m)
        x_coords = origin_x + (np.arange(width) + 0.5) * res_m
        y_coords = origin_y - (np.arange(height) + 0.5) * res_m
        return cls(
            crs=target_crs,
            resolution_m=res_m,
            height=height,
            width=width,
            origin_x=origin_x,
            origin_y=origin_y,
            transform=tf,
            x_coords=x_coords,
            y_coords=y_coords,
            bbox_wgs84=bbox,
        )

    @classmethod
    def from_tif(cls, path: Path, bbox_wgs84: tuple[float, float, float, float] | None = None) -> "MasterGrid":
        with rasterio.open(path) as src:
            crs = src.crs.to_string()
            tf = src.transform
            height, width = src.height, src.width
        res_m = float(abs(tf.a))
        origin_x = float(tf.c)
        origin_y = float(tf.f)
        x_coords = origin_x + (np.arange(width) + 0.5) * res_m
        y_coords = origin_y - (np.arange(height) + 0.5) * res_m
        if bbox_wgs84 is None:
            minx = origin_x
            maxy = origin_y
            maxx = origin_x + width * res_m
            miny = origin_y - height * res_m
            bbox_wgs84 = tuple(transform_bounds(crs, "EPSG:4326", minx, miny, maxx, maxy))  # type: ignore[assignment]
        return cls(
            crs=crs,
            resolution_m=res_m,
            height=height,
            width=width,
            origin_x=origin_x,
            origin_y=origin_y,
            transform=tf,
            x_coords=x_coords,
            y_coords=y_coords,
            bbox_wgs84=bbox_wgs84,
        )

    def padded_shape(self, multiple: int = 16) -> tuple[int, int]:
        h_pad = int(math.ceil(self.height / multiple) * multiple)
        w_pad = int(math.ceil(self.width / multiple) * multiple)
        return h_pad, w_pad

    def pad_tuple(self, multiple: int = 16) -> tuple[int, int, int, int]:
        """Return (pad_left, pad_right, pad_top, pad_bottom) for torch reflection padding."""
        h_pad, w_pad = self.padded_shape(multiple)
        dh = h_pad - self.height
        dw = w_pad - self.width
        return (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2)

    def profile(self, count: int = 1, dtype: str = "float32", nodata: float | int = np.nan) -> dict:
        return {
            "driver": "GTiff",
            "height": self.height,
            "width": self.width,
            "count": count,
            "dtype": dtype,
            "crs": self.crs,
            "transform": self.transform,
            "nodata": nodata,
            "compress": "deflate",
        }

    def save_master_tif(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", **self.profile()) as dst:
            dst.write(np.zeros((1, self.height, self.width), dtype="float32"))

    def lonlat_to_rowcol(self, lons: np.ndarray, lats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project WGS84 (lon, lat) arrays into integer (row, col) grid indices."""
        transformer = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        xs, ys = transformer.transform(lons, lats)
        cols_f, rows_f = ~self.transform * (xs, ys)
        return np.floor(rows_f).astype(np.int32), np.floor(cols_f).astype(np.int32)

    def _master_lonlat(self, n_sub: int) -> tuple[np.ndarray, np.ndarray]:
        key = ("lonlat", n_sub)
        cached = self._sinu_cache.get(key)
        if cached is not None:
            return cached
        with self._sinu_lock:
            cached = self._sinu_cache.get(key)
            if cached is not None:
                return cached
            offs = ((np.arange(n_sub) + 0.5) / n_sub - 0.5) * self.resolution_m
            gx, gy = np.meshgrid(offs, offs)
            dxs, dys = gx.ravel(), gy.ravel()
            shape = (n_sub * n_sub, self.height, self.width)
            xs = np.broadcast_to(self.x_coords[None, None, :] + dxs[:, None, None], shape)
            ys = np.broadcast_to(self.y_coords[None, :, None] + dys[:, None, None], shape)
            lon, lat = warp_transform(self.crs, "EPSG:4326", xs.ravel().tolist(), ys.ravel().tolist())
            res = (np.asarray(lon).reshape(shape), np.asarray(lat).reshape(shape))
            self._sinu_cache[key] = res
            return res

    def _sinu_src_colrow(self, src_transform: Affine, r_val: float, lon0: float, n_sub: int) -> tuple[np.ndarray, np.ndarray]:
        key = ("colrow", tuple(src_transform)[:6], r_val, lon0, n_sub)
        cached = self._sinu_cache.get(key)
        if cached is not None:
            return cached
        lon, lat = self._master_lonlat(n_sub)
        with self._sinu_lock:
            cached = self._sinu_cache.get(key)
            if cached is not None:
                return cached
            for k in [k for k in self._sinu_cache if k[0] == "colrow"][:-5]:
                del self._sinu_cache[k]
            phi, lam = np.deg2rad(lat), np.deg2rad(lon - lon0)
            sx, sy = r_val * lam * np.cos(phi), r_val * phi
            inv = ~src_transform
            res = (inv.a * sx + inv.b * sy + inv.c, inv.d * sx + inv.e * sy + inv.f)
            self._sinu_cache[key] = res
            return res

    def _warp_sinusoidal_exact(
        self,
        src_3d: np.ndarray,
        src_crs: Any,
        src_transform: Affine,
        src_nodata: float | int | None,
        resampling: Resampling,
    ) -> np.ndarray:
        """Datum-safe replacement for GDAL reproject() on MODIS Sinusoidal rasters."""
        r_val, lon0 = _sinu_params(src_crs)
        n_b, sh, sw = src_3d.shape
        out = np.full((n_b, self.height, self.width), np.nan, dtype="float32")

        if resampling in (Resampling.average, Resampling.nearest):
            n_sub = (
                int(np.clip(np.ceil(2.0 * self.resolution_m / abs(src_transform.a)), 2, 8))
                if resampling == Resampling.average
                else 1
            )
            col, row = self._sinu_src_colrow(src_transform, r_val, lon0, n_sub)
            ci, ri = np.floor(col).astype("int64"), np.floor(row).astype("int64")
            inb = (ci >= 0) & (ci < sw) & (ri >= 0) & (ri < sh)
            taps = [(np.where(inb, ri * sw + ci, 0), inb, None)]
        elif resampling == Resampling.bilinear:
            col, row = self._sinu_src_colrow(src_transform, r_val, lon0, 1)
            cc, rr = col[0] - 0.5, row[0] - 0.5
            c0, r0 = np.floor(cc).astype("int64"), np.floor(rr).astype("int64")
            fx, fy = (cc - c0).astype("float32"), (rr - r0).astype("float32")
            taps = []
            for dc, dr, w in (
                (0, 0, (1 - fx) * (1 - fy)),
                (1, 0, fx * (1 - fy)),
                (0, 1, (1 - fx) * fy),
                (1, 1, fx * fy),
            ):
                ci, ri = c0 + dc, r0 + dr
                inb = (ci >= 0) & (ci < sw) & (ri >= 0) & (ri < sh)
                taps.append((np.where(inb, ri * sw + ci, 0), inb, w))
        else:
            raise ValueError(f"Unsupported resampling for sinusoidal warp: {resampling}")

        has_nodata = src_nodata is not None and not np.isnan(src_nodata)
        nodata_val = float(src_nodata) if has_nodata else 0.0

        if _HAS_NUMBA:
            src_flat = np.ascontiguousarray(src_3d, dtype=np.float32).reshape(n_b, sh * sw)
            if resampling == Resampling.bilinear:
                idx_arr = np.ascontiguousarray(np.stack([t[0] for t in taps], axis=0), dtype=np.int64)
                inb_arr = np.ascontiguousarray(np.stack([t[1] for t in taps], axis=0), dtype=np.bool_)
                w_arr = np.ascontiguousarray(np.stack([t[2] for t in taps], axis=0), dtype=np.float32)
                _warp_sinu_bilinear_numba(src_flat, idx_arr, inb_arr, w_arr, has_nodata, nodata_val, out)
            else:
                idx_arr = np.ascontiguousarray(taps[0][0], dtype=np.int64)
                inb_arr = np.ascontiguousarray(taps[0][1], dtype=np.bool_)
                _warp_sinu_avg_numba(src_flat, idx_arr, inb_arr, has_nodata, nodata_val, out)
            return out

        for b in range(n_b):
            band = src_3d[b].astype("float32", copy=False)
            if has_nodata:
                band = np.where(band == nodata_val, np.nan, band)
            flat = band.ravel()
            if resampling == Resampling.bilinear:
                acc = np.zeros((self.height, self.width), dtype="float64")
                wsum = np.zeros((self.height, self.width), dtype="float64")
                for idx, inb, w in taps:
                    v = flat[idx]
                    ok = inb & np.isfinite(v)
                    acc += np.where(ok, v * w, 0.0)
                    wsum += np.where(ok, w, 0.0)
                out[b] = np.where(wsum > 1e-6, acc / np.maximum(wsum, 1e-6), np.nan)
            else:
                idx, inb, _ = taps[0]
                v = flat[idx]
                ok = inb & np.isfinite(v)
                cnt = ok.sum(axis=0)
                out[b] = np.where(
                    cnt > 0,
                    np.where(ok, v, 0.0).sum(axis=0, dtype="float64") / np.maximum(cnt, 1),
                    np.nan,
                )
        return out

    def reproject_batch(
        self,
        src_3d: np.ndarray,
        src_crs: Any,
        src_transform: Affine,
        src_nodata: float | int | None = None,
        resampling: Resampling = Resampling.bilinear,
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Warp (N, H_src, W_src) stack onto master grid (N, H, W)."""
        if is_sinusoidal(src_crs):
            return self._warp_sinusoidal_exact(src_3d, src_crs, src_transform, src_nodata, resampling)
        fixed_crs = fix_spherical_crs(src_crs)
        n_bands = src_3d.shape[0]
        dst = np.full((n_bands, self.height, self.width), np.nan, dtype="float32")
        n_thr = int(num_threads) if num_threads is not None else min(8, os.cpu_count() or 1)
        reproject(
            source=src_3d.astype("float32", copy=False),
            destination=dst,
            src_transform=src_transform,
            src_crs=fixed_crs,
            src_nodata=src_nodata,
            dst_transform=self.transform,
            dst_crs=self.crs,
            dst_nodata=np.nan,
            resampling=resampling,
            num_threads=max(1, n_thr),
            warp_mem_limit=256,
        )
        return dst

    def reproject_2d(
        self,
        src_2d: np.ndarray,
        src_crs: Any,
        src_transform: Affine,
        src_nodata: float | int | None = None,
        resampling: Resampling = Resampling.bilinear,
    ) -> np.ndarray:
        return self.reproject_batch(
            src_2d[None, :, :],
            src_crs,
            src_transform,
            src_nodata=src_nodata,
            resampling=resampling,
        )[0]


def check_modis_georef(tif_path: Path) -> dict[str, Any]:
    """Compare GDAL/PROJ datum shift vs. exact GEE sphere lon/lat pass-through."""
    with rasterio.open(tif_path) as src:
        crs, tf, h, w = src.crs, src.transform, src.height, src.width
    if not is_sinusoidal(crs):
        return {"file": tif_path.name, "is_sinusoidal": False}
    r_val, lon0 = _sinu_params(crs)
    cols, rows = np.array([0.25, 0.5, 0.75]) * w, np.full(3, 0.5 * h)
    xs, ys = tf.a * cols + tf.c, tf.e * rows + tf.f
    phi = ys / r_val
    lon_x = lon0 + np.rad2deg(xs / (r_val * np.cos(phi)))
    lat_x = np.rad2deg(phi)
    lon_g, lat_g = warp_transform(fix_spherical_crs(crs), "EPSG:4326", xs.tolist(), ys.tolist())
    d_north = (np.asarray(lat_g) - lat_x) * 111_000.0
    d_east = (np.asarray(lon_g) - lon_x) * 111_000.0 * np.cos(np.deg2rad(lat_x))
    return {
        "file": tif_path.name,
        "is_sinusoidal": True,
        "crs": crs.to_proj4(),
        "gdal_version": rasterio.__gdal_version__,
        "proj_version": rasterio.__proj_version__,
        "d_north_m": np.round(d_north, 1).tolist(),
        "d_east_m": np.round(d_east, 1).tolist(),
    }
