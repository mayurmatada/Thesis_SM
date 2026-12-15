"""Resumable Google Earth Engine batch export and Google Drive sync."""

from __future__ import annotations

import datetime as dt
import io
import os
import subprocess
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import rasterio
from rasterio.merge import merge as rasterio_merge

from thesis_sm.config import PipelineConfig
from thesis_sm.data.registry import SatelliteSource, get_active_sources
from thesis_sm.grid import SMAP_EASE2_M09_CRS_TRANSFORM, SMAP_EASE2_WKT
from thesis_sm.io_utils import find_raw_tifs


_NORTHERN_OK_PIXELS = 167 * 278  # 46,426 1 km pixels
_NORTHERN_OK_DAYS = 3929  # 2015-03-31 .. 2025-12-31

# Relative EECU weights calibrated so Northern OK legacy 13-source stack (with S1_GRD) = 1.000
_BASE_EECU_WEIGHTS: dict[str, float] = {
    "POLARIS": 0.05,
    "DEM_GLO30": 0.03,
    "JRC_Water": 0.02,
    "SMAP_L4": 0.03,
    "SMAP_L4_Fluxes": 0.03,
    "SMAP_L4_ALL": 0.035,
    "ERA5_Land": 0.03,
    "ERA5_Land_Fluxes": 0.03,
    "ERA5_Land_ALL": 0.035,
    "Daymet_V4": 0.06,
    "MODIS_MOD11A1": 0.06,
    "MODIS_MYD11A1": 0.06,
    "MODIS_MCD43A4": 0.10,
    "MODIS_MCD43A4_SWIR": 0.08,
    "MODIS_MCD43A4_ALL": 0.11,
    "Sentinel1_SAR": 0.18,  # S1_GRD_FLOAT + orbit mosaic (vs 0.42 legacy S1_GRD)
    "MERIT_Hydro": 0.02,
    "POLARIS_Extra": 0.05,
    "USDA_CDL": 0.03,
    "NLCD": 0.01,
}

_NON_MODIS_UTM_SOURCES: frozenset[str] = frozenset(
    {
        "POLARIS",
        "POLARIS_Extra",
        "DEM_GLO30",
        "JRC_Water",
        "MERIT_Hydro",
        "NLCD",
        "USDA_CDL",
        "Daymet_V4",
        "Sentinel1_SAR",
    }
)

_MCD43A4_BAND_NUMS: dict[str, tuple[int, ...]] = {
    "MODIS_MCD43A4": (1, 2, 3),
    "MODIS_MCD43A4_SWIR": (6, 7),
    "MODIS_MCD43A4_ALL": (1, 2, 3, 6, 7),
}


def init_gee(
    project_id: str | None = None,
    authenticate: bool = False,
    force_authenticate: bool = False,
) -> Any:
    """Initialize earthengine-api using existing WSL credentials (or re-auth when requested)."""
    import ee

    if force_authenticate:
        ee.Authenticate(auth_mode="notebook", force=True)
        if project_id:
            ee.Initialize(project=project_id)
        else:
            ee.Initialize()
        return ee

    try:
        if project_id:
            ee.Initialize(project=project_id)
        else:
            ee.Initialize()
        return ee
    except Exception as exc:
        if not authenticate:
            raise RuntimeError(
                f"ee.Initialize(project={project_id!r}) failed: {exc}. "
                "Run `earthengine authenticate --auth_mode=notebook --force` in WSL or pass --reauth."
            ) from exc
        ee.Authenticate(auth_mode="notebook", force=True)
        if project_id:
            ee.Initialize(project=project_id)
        else:
            ee.Initialize()
        return ee


def get_existing_gee_tasks(ee: Any) -> set[str]:
    """Return descriptions of GEE tasks already READY, RUNNING, or COMPLETED."""
    existing: set[str] = set()
    for t in ee.batch.Task.list():
        if t.state in {"READY", "RUNNING", "COMPLETED"}:
            desc = t.config.get("description")
            if desc:
                existing.add(desc)
    return existing


def _resolve_ee_for_manifest(col: Any, ee: Any | None) -> Any | None:
    if ee is not None:
        return ee
    if hasattr(col, "reduceColumns"):
        try:
            import ee as _ee

            return _ee
        except Exception:
            return None
    return None


def save_collection_manifest(
    col: Any,
    out_csv: Path,
    bands: list[str],
    ee: Any | None = None,
) -> int:
    """Write lightweight image IDs and dates to CSV (skips if valid manifest exists)."""
    if out_csv.exists() and out_csv.stat().st_size > 0:
        df_existing = pd.read_csv(out_csv)
        return int(df_existing["image_idx"].nunique()) if not df_existing.empty else 0

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ee_mod = _resolve_ee_for_manifest(col, ee)
    if (
        hasattr(col, "reduceColumns")
        and ee_mod is not None
        and hasattr(getattr(ee_mod, "Reducer", None), "toList")
    ):
        pairs = (
            col.reduceColumns(ee_mod.Reducer.toList(2), ["system:index", "system:time_start"])
            .get("list")
            .getInfo()
            or []
        )
        ids = [p[0] for p in pairs]
        info = [p[1] for p in pairs]
    else:
        info = col.aggregate_array("system:time_start").getInfo()
        ids = col.aggregate_array("system:index").getInfo()
    rows = []
    for idx, (img_id, ts) in enumerate(zip(ids, info)):
        date_str = pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m-%d")
        for b in bands:
            rows.append(
                {
                    "image_idx": idx,
                    "system_index": img_id,
                    "date": date_str,
                    "band": b,
                    "stacked_band_name": f"{img_id}_{b}",
                }
            )
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return len(ids)


def save_s1_sar_manifest(s1_base: Any, out_csv: Path, ee: Any | None = None) -> int:
    """Write Sentinel-1 daily orbit-mosaicked manifest from raw catalog metadata only.

    Queries only `system:time_start` and `orbitProperties_pass` on the unfiltered
    raw S1 collection so interactive `.getInfo()` never evaluates `mosaic`/
    `reduceResolution` image graphs (which trigger GEE user memory limit errors).
    """
    if out_csv.exists() and out_csv.stat().st_size > 0:
        df_existing = pd.read_csv(out_csv)
        return int(df_existing["image_idx"].nunique()) if not df_existing.empty else 0

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ee_mod = _resolve_ee_for_manifest(s1_base, ee)
    if (
        hasattr(s1_base, "reduceColumns")
        and ee_mod is not None
        and hasattr(getattr(ee_mod, "Reducer", None), "toList")
    ):
        pairs = (
            s1_base.reduceColumns(
                ee_mod.Reducer.toList(2), ["system:time_start", "orbitProperties_pass"]
            )
            .get("list")
            .getInfo()
            or []
        )
        ts_list = [p[0] for p in pairs]
        pass_list = [p[1] for p in pairs]
    else:
        ts_list = s1_base.aggregate_array("system:time_start").getInfo() or []
        pass_list = s1_base.aggregate_array("orbitProperties_pass").getInfo() or []
    if not ts_list:
        return 0

    by_orbit: dict[str, set[str]] = {"asc": set(), "desc": set()}
    for ts, orbit_pass in zip(ts_list, pass_list):
        if ts is None or orbit_pass is None:
            continue
        orbit_u = str(orbit_pass).upper()
        if orbit_u == "ASCENDING":
            suffix = "asc"
        elif orbit_u == "DESCENDING":
            suffix = "desc"
        else:
            continue
        date_str = pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m-%d")
        by_orbit[suffix].add(date_str)

    rows: list[dict[str, Any]] = []
    idx = 0
    for merge_prefix, suffix in (("1_", "asc"), ("2_", "desc")):
        for date_str in sorted(by_orbit[suffix]):
            img_id = f"{merge_prefix}{date_str}_{suffix}"
            for pol in ("VV", "VH"):
                rows.append(
                    {
                        "image_idx": idx,
                        "system_index": img_id,
                        "date": date_str,
                        "band": pol,
                        "stacked_band_name": f"{img_id}_{pol}_{suffix}",
                    }
                )
            idx += 1

    if not rows:
        return 0
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return idx


def _cast_ee_image(image: Any, dtype: str) -> Any:
    if dtype == "int32":
        return image.toInt32()
    if dtype == "int16":
        return image.toInt16()
    return image.toFloat()


def _half_year_windows(cfg: PipelineConfig, yr: int) -> list[tuple[str, str, str]]:
    """Return active [(H1|H2, start_iso, end_excl_iso)] clamped to config TimeConfig."""
    s_yr, e_yr = cfg.time.year_window(yr)
    s_dt = dt.date.fromisoformat(s_yr)
    e_dt = dt.date.fromisoformat(e_yr)
    mid = dt.date(yr, 7, 1)

    windows: list[tuple[str, str, str]] = []
    h1_s, h1_e = s_dt, min(e_dt, mid)
    if h1_s < h1_e:
        windows.append(("H1", h1_s.isoformat(), h1_e.isoformat()))
    h2_s, h2_e = max(s_dt, mid), e_dt
    if h2_s < h2_e:
        windows.append(("H2", h2_s.isoformat(), h2_e.isoformat()))
    return windows


def _local_export_exists(raw_dir: Path, file_prefix: str) -> bool:
    stem = Path(file_prefix).name
    return len(find_raw_tifs(raw_dir, f"*{stem}*.tif")) > 0


def find_reusable_raw_tifs(cfg: PipelineConfig, pattern: str) -> list[Path]:
    """Search configured `gee.reuse_raw_dirs` for matching raw GeoTIFFs."""
    seen: dict[str, Path] = {}
    for d in cfg.gee.reuse_raw_dirs:
        p_dir = Path(d)
        if not p_dir.exists():
            continue
        for tif in find_raw_tifs(p_dir, pattern):
            seen[str(tif)] = tif
    return sorted(seen.values())


def tile_mosaic_raw_tifs(
    src_tifs: list[Path],
    out_path: Path,
    overwrite: bool = False,
) -> Path:
    """Mosaic multiple raw GeoTIFF tiles into a single GeoTIFF atomically."""
    if not src_tifs:
        raise ValueError("tile_mosaic_raw_tifs requires at least one source GeoTIFF.")
    if out_path.exists() and not overwrite:
        return out_path

    datasets = [rasterio.open(p) for p in src_tifs]
    try:
        ref_count = datasets[0].count
        ref_crs = datasets[0].crs
        for ds in datasets[1:]:
            if ds.count != ref_count:
                raise ValueError(
                    f"Band count mismatch when mosaicking {ds.name}: {ds.count} != {ref_count}"
                )
            if ds.crs != ref_crs:
                raise ValueError(
                    f"CRS mismatch when mosaicking {ds.name}: {ds.crs} != {ref_crs}"
                )

        mosaic_arr, out_transform = rasterio_merge(datasets)
        profile = datasets[0].profile.copy()
        profile.update(
            {
                "height": mosaic_arr.shape[1],
                "width": mosaic_arr.shape[2],
                "transform": out_transform,
                "compress": "deflate",
            }
        )
        descriptions = datasets[0].descriptions
    finally:
        for ds in datasets:
            ds.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.tif")
    with rasterio.open(tmp_path, "w", **profile) as dst:
        dst.write(mosaic_arr)
        if descriptions and any(descriptions):
            for idx, desc in enumerate(descriptions, start=1):
                if desc is not None:
                    dst.set_band_description(idx, desc)
    os.replace(tmp_path, out_path)
    return out_path


def _build_s1_base_collection(ee: Any, roi: Any, s_date: str, e_date: str) -> Any:
    """Return raw metadata-light COPERNICUS/S1_GRD_FLOAT IW VV+VH collection."""
    return (
        ee.ImageCollection("COPERNICUS/S1_GRD_FLOAT")
        .filterBounds(roi)
        .filterDate(s_date, e_date)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )


def _premask_modis_lst(ee: Any, im: Any) -> Any:
    day = (
        im.select("LST_Day_1km")
        .updateMask(im.select("QC_Day").bitwiseAnd(3).lte(1))
        .unmask(0)
        .toInt16()
    )
    ngt = (
        im.select("LST_Night_1km")
        .updateMask(im.select("QC_Night").bitwiseAnd(3).lte(1))
        .unmask(0)
        .toInt16()
    )
    return ee.Image.cat([day, ngt]).copyProperties(im, ["system:time_start"])


def _premask_mcd43a4(
    ee: Any, im: Any, band_nums: tuple[int, ...], target_scale: int
) -> Any:
    out_bands = []
    for k in band_nums:
        b = im.select(f"Nadir_Reflectance_Band{k}")
        qa = im.select(f"BRDF_Albedo_Band_Mandatory_Quality_Band{k}")
        masked = b.updateMask(qa.lte(1))
        if target_scale >= 900:
            masked = masked.reduceResolution(
                reducer=ee.Reducer.mean(), maxPixels=16, bestEffort=True
            )
        out_bands.append(masked.unmask(0).toInt16().rename(f"Nadir_Reflectance_Band{k}"))
    return ee.Image.cat(out_bands).copyProperties(im, ["system:time_start"])


def _build_s1_sar_collection(
    ee: Any,
    roi: Any,
    s_date: str,
    e_date: str,
    s1_base: Any | None = None,
    max_pixels: int = 256,
) -> Any:
    """Build daily orbit-mosaicked Sentinel-1 1 km dB collection from COPERNICUS/S1_GRD_FLOAT.

    Uses `distinct(['acq_date']).sort('acq_date')` + `ee.Join.saveAll('day_imgs')`
    instead of nested `dates.map(... filter ...)` + `ImageCollection.fromImages(...)`
    to keep both interactive and batch GEE memory usage O(N) with deterministic band order.
    """
    base = s1_base if s1_base is not None else _build_s1_base_collection(ee, roi, s_date, e_date)

    def _mosaic_orbit(col_orbit: Any, pass_suffix: str) -> Any:
        col_dated = col_orbit.map(
            lambda im: im.set("acq_date", ee.Date(im.get("system:time_start")).format("YYYY-MM-dd"))
        )
        distinct_days = col_dated.distinct(["acq_date"]).sort("acq_date")
        joined = ee.Join.saveAll("day_imgs").apply(
            distinct_days,
            col_dated,
            ee.Filter.equals(leftField="acq_date", rightField="acq_date"),
        )

        def _per_day(rep_img: Any) -> Any:
            d_str = ee.String(rep_img.get("acq_date"))
            day_col = ee.ImageCollection.fromImages(rep_img.get("day_imgs"))
            lin_mosaic = (
                day_col.select(["VV", "VH"])
                .mosaic()
                .setDefaultProjection(rep_img.select("VV").projection())
            )
            lin_1km = lin_mosaic.reduceResolution(
                reducer=ee.Reducer.mean(), maxPixels=int(max_pixels), bestEffort=True
            )
            vv_db = lin_1km.select(0).max(1e-6).log10().multiply(10.0).rename(f"VV_{pass_suffix}")
            vh_db = lin_1km.select(1).max(1e-6).log10().multiply(10.0).rename(f"VH_{pass_suffix}")
            return (
                ee.Image.cat([vv_db, vh_db])
                .toFloat()
                .set(
                    {
                        "system:time_start": rep_img.get("system:time_start"),
                        "system:index": d_str.cat(f"_{pass_suffix}"),
                        "orbitProperties_pass": rep_img.get("orbitProperties_pass"),
                    }
                )
            )

        return ee.ImageCollection(joined).map(_per_day)

    s1_asc = _mosaic_orbit(
        base.filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING")), "asc"
    )
    s1_desc = _mosaic_orbit(
        base.filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING")), "desc"
    )
    return s1_asc.merge(s1_desc)


def estimate_eecu_summary(
    cfg: PipelineConfig,
    sources: list[SatelliteSource],
    planned: list[dict[str, Any]],
) -> dict[str, Any]:
    """Estimate relative GEE EECU cost vs Northern Oklahoma (baseline = 1.00x)."""
    h, w = cfg.region.resolved_grid_shape()
    grid_pixels = h * w
    area_ratio = grid_pixels / float(_NORTHERN_OK_PIXELS)
    n_days = max(1, (cfg.time.end_dt() - cfg.time.start_dt()).days + 1)
    time_ratio = n_days / float(_NORTHERN_OK_DAYS)

    by_source: dict[str, list[dict[str, Any]]] = {}
    for item in planned:
        by_source.setdefault(str(item.get("source", "")), []).append(item)

    rows: list[dict[str, Any]] = []
    total_eecu = 0.0
    total_tasks = len(planned)
    total_active_tasks = 0

    for src in sources:
        src_items = by_source.get(src.name, [])
        n_tasks = len(src_items)
        n_active = sum(1 for it in src_items if it.get("status") != "skip_disk")
        total_active_tasks += n_active

        if src.name == "POLARIS":
            export_scale = cfg.gee.polaris_scale_m
            scale_factor = (30.0 / float(export_scale)) ** 2
        elif src.name == "JRC_Water" and cfg.gee.jrc_pre_reduce:
            export_scale = cfg.gee.jrc_reduce_scale_m
            scale_factor = 0.02  # ~50x EECU savings from binary threshold + pre-reduce
        elif src.name == "Sentinel1_SAR":
            export_scale = src.scale
            scale_factor = min(1.0, max(0.25, float(cfg.gee.s1_reduce_max_pixels) / 1024.0))
        elif src.name in {"MODIS_MOD11A1", "MODIS_MYD11A1"}:
            export_scale = src.scale
            scale_factor = 0.5 if cfg.gee.modis_premask_qa else 1.0
        elif src.name in _MCD43A4_BAND_NUMS:
            export_scale = (
                cfg.gee.mcd43a4_scale_m
                if (cfg.gee.modis_premask_qa and cfg.gee.mcd43a4_scale_m >= 900)
                else src.scale
            )
            scale_factor = ((463.0 / float(export_scale)) ** 2) * (
                0.5 if cfg.gee.modis_premask_qa else 1.0
            )
        else:
            export_scale = src.scale
            scale_factor = 1.0

        base_w = _BASE_EECU_WEIGHTS.get(src.name, 0.02)
        if src.name == "Sentinel1_SAR" and src.gee_collection == "COPERNICUS/S1_GRD":
            base_w = 0.42

        dyn_factor = time_ratio if src.kind == "dynamic" else 1.0
        active_frac = (n_active / n_tasks) if n_tasks > 0 else 1.0
        rel_eecu = base_w * area_ratio * dyn_factor * scale_factor * active_frac
        total_eecu += rel_eecu
        rows.append(
            {
                "dataset": src.name,
                "tasks": n_tasks,
                "active_tasks": n_active,
                "scale_m": export_scale,
                "grid_pixels": grid_pixels,
                "rel_eecu": rel_eecu,
            }
        )

    reusable_tifs = find_reusable_raw_tifs(cfg, "*.tif") if cfg.gee.reuse_raw_dirs else []
    return {
        "grid_shape": (h, w),
        "grid_pixels": grid_pixels,
        "area_ratio": area_ratio,
        "n_days": n_days,
        "time_ratio": time_ratio,
        "total_tasks": total_tasks,
        "total_active_tasks": total_active_tasks,
        "total_rel_eecu": total_eecu,
        "reusable_tif_count": len(reusable_tifs),
        "rows": rows,
    }


def format_eecu_table(summary: dict[str, Any]) -> str:
    """Render a compact Markdown/ASCII table for `export-gee --dry-run`."""
    h, w = summary["grid_shape"]
    lines = [
        "",
        f"=== GEE EECU Dry-Run Summary (Grid: {h}x{w} = {summary['grid_pixels']:,} px, "
        f"{summary['n_days']} days, Area={summary['area_ratio']:.2f}x N.OK) ===",
        "| Dataset | Tasks (Active/Total) | Scale (m) | Grid Pixels | Est. EECU vs N.OK |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in summary["rows"]:
        lines.append(
            f"| {r['dataset']} | {r['active_tasks']}/{r['tasks']} | {r['scale_m']} | "
            f"{r['grid_pixels']:,} | {r['rel_eecu']:.3f}x |"
        )
    lines.append(
        f"| **TOTAL** | **{summary['total_active_tasks']}/{summary['total_tasks']}** | - | "
        f"{summary['grid_pixels']:,} | **{summary['total_rel_eecu']:.3f}x** |"
    )
    if summary.get("reusable_tif_count", 0) > 0:
        lines.append(f"Reusable raw GeoTIFFs detected in gee.reuse_raw_dirs: {summary['reusable_tif_count']}")
    return "\n".join(lines)


def export_all(
    cfg: PipelineConfig,
    datasets: list[str] | None = None,
    dry_run: bool = False,
    authenticate: bool = False,
    force_authenticate: bool = False,
) -> list[dict[str, Any]]:
    """Submit (or preview in dry_run mode) resumable GEE Drive exports for configured datasets."""
    sources = get_active_sources(cfg)
    if datasets:
        wanted = set(datasets)
        sources = [s for s in sources if s.name in wanted]
        unknown = wanted - {s.name for s in sources}
        if unknown:
            raise KeyError(f"Requested datasets not active in config: {sorted(unknown)}")

    prefix = cfg.region.resolved_task_prefix()
    ee = None
    roi = None
    existing_tasks: set[str] = set()
    if not dry_run:
        ee = init_gee(
            cfg.gee.resolved_project_id(),
            authenticate=authenticate,
            force_authenticate=force_authenticate,
        )
        roi = ee.Geometry.Rectangle(list(cfg.region.bbox))
        existing_tasks = get_existing_gee_tasks(ee)
        cfg.raw_sat_dir.mkdir(parents=True, exist_ok=True)
        cfg.manifest_dir.mkdir(parents=True, exist_ok=True)
        for src in sources:
            (cfg.raw_sat_dir / src.raw_subdir).mkdir(parents=True, exist_ok=True)

    planned: list[dict[str, Any]] = []

    def handle_task(
        source_name: str,
        image_builder: Any,
        description: str,
        file_prefix: str,
        scale: int,
        manifest_args: tuple[Any, Path, list[str]] | None = None,
        manifest_fn: Any | None = None,
    ) -> None:
        if _local_export_exists(cfg.raw_sat_dir, file_prefix):
            planned.append({"source": source_name, "description": description, "file_prefix": file_prefix, "scale": scale, "status": "skip_disk"})
            print(f"[SKIP - already on disk] {description}")
            return
        if not dry_run and description in existing_tasks:
            planned.append({"source": source_name, "description": description, "file_prefix": file_prefix, "scale": scale, "status": "skip_gee"})
            print(f"[SKIP - already in GEE] {description}")
            return
        if dry_run:
            planned.append({"source": source_name, "description": description, "file_prefix": file_prefix, "scale": scale, "status": "dry_run"})
            print(f"[DRY-RUN] {description} -> {file_prefix} (scale={scale}m)")
            return

        if manifest_fn is not None:
            n_imgs = int(manifest_fn())
            if n_imgs == 0:
                planned.append({"source": source_name, "description": description, "file_prefix": file_prefix, "scale": scale, "status": "empty"})
                print(f"[SKIP - 0 images] {description}")
                return
        elif manifest_args is not None:
            col, out_csv, bands = manifest_args
            n_imgs = save_collection_manifest(col, out_csv, bands, ee=ee)
            if n_imgs == 0:
                planned.append({"source": source_name, "description": description, "file_prefix": file_prefix, "scale": scale, "status": "empty"})
                print(f"[SKIP - 0 images] {description}")
                return

        img = image_builder()
        export_kwargs: dict[str, Any] = {
            "image": img,
            "description": description,
            "folder": cfg.drive_folder,
            "fileNamePrefix": file_prefix,
            "region": roi,
            "fileFormat": "GeoTIFF",
            "maxPixels": cfg.gee.max_pixels,
        }
        if cfg.region.snap_to_smap_9km and source_name in {"SMAP_L4", "SMAP_L4_Fluxes", "SMAP_L4_ALL"}:
            export_kwargs["crs"] = SMAP_EASE2_WKT
            export_kwargs["crsTransform"] = list(SMAP_EASE2_M09_CRS_TRANSFORM)
        else:
            export_kwargs["scale"] = scale
            if cfg.gee.export_in_region_crs and source_name in _NON_MODIS_UTM_SOURCES:
                export_kwargs["crs"] = cfg.region.resolved_crs()
        task = ee.batch.Export.image.toDrive(**export_kwargs)
        task.start()
        existing_tasks.add(description)
        planned.append({"source": source_name, "description": description, "file_prefix": file_prefix, "scale": scale, "status": "submitted"})
        print(f"[SUBMITTED] {description}")

    for src in sources:
        if src.name == "POLARIS":
            pol_scale = cfg.gee.polaris_scale_m
            pol_task_stem = src.task_stem if pol_scale == 30 else f"POLARIS_0_5_{pol_scale}m"
            pol_prefix_stem = src.file_prefix_stem if pol_scale == 30 else f"polaris_0_5_{pol_scale}m"

            def _build_polaris(s: SatelliteSource = src) -> Any:
                bands = []
                for var in s.bands:
                    col = (
                        ee.ImageCollection(f"projects/sat-io/open-datasets/polaris/{var}_mean")
                        .filterBounds(roi)
                        .filter(ee.Filter.stringContains("system:index", "0_5"))
                    )
                    bands.append(col.mosaic().select(["b1"], [f"{var}_0_5"]))
                return ee.Image.cat(bands).toFloat()

            handle_task(
                src.name,
                _build_polaris,
                description=f"{prefix}_{pol_task_stem}",
                file_prefix=f"{src.raw_subdir}/{pol_prefix_stem}",
                scale=pol_scale,
            )
        elif src.name == "DEM_GLO30":
            handle_task(
                src.name,
                lambda: ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(roi).select("DEM").mosaic().toFloat(),
                description=f"{prefix}_{src.task_stem}",
                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}",
                scale=src.scale,
            )
        elif src.name == "JRC_Water":
            if cfg.gee.jrc_pre_reduce:
                jrc_scale = cfg.gee.jrc_reduce_scale_m

                def _build_jrc_pre_reduced() -> Any:
                    return (
                        ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
                        .select("occurrence")
                        .unmask(0)
                        .gte(cfg.processing.water_occurrence_thresh)
                        .toFloat()
                        .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=16384, bestEffort=True)
                        .rename("water_frac")
                    )

                handle_task(
                    src.name,
                    _build_jrc_pre_reduced,
                    description=f"{prefix}_JRC_Water_frac_{jrc_scale}m",
                    file_prefix=f"{src.raw_subdir}/jrc_gsw_water_frac_{jrc_scale}m",
                    scale=jrc_scale,
                )
            else:
                handle_task(
                    src.name,
                    lambda: ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").toFloat(),
                    description=f"{prefix}_{src.task_stem}",
                    file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}",
                    scale=src.scale,
                )
        elif src.name == "MERIT_Hydro":
            handle_task(
                src.name,
                lambda: ee.Image("MERIT/Hydro/v1_0_1").select(["hnd", "upa"]).toFloat(),
                description=f"{prefix}_{src.task_stem}",
                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}",
                scale=src.scale,
            )
        elif src.name == "POLARIS_Extra":
            def _build_polaris_extra() -> Any:
                band_specs = [
                    ("om", "0_5"),
                    ("theta_s", "0_5"),
                    ("theta_r", "0_5"),
                    ("alpha", "0_5"),
                    ("n", "0_5"),
                    ("clay", "5_15"),
                    ("clay", "15_30"),
                ]
                bands = []
                for var, depth in band_specs:
                    col = (
                        ee.ImageCollection(f"projects/sat-io/open-datasets/polaris/{var}_mean")
                        .filterBounds(roi)
                        .filter(ee.Filter.stringContains("system:index", depth))
                    )
                    bands.append(col.mosaic().select(["b1"], [f"{var}_{depth}"]))
                return ee.Image.cat(bands).toFloat()

            handle_task(
                src.name,
                _build_polaris_extra,
                description=f"{prefix}_{src.task_stem}",
                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}",
                scale=src.scale,
            )
        elif src.name == "NLCD":
            def _build_nlcd() -> Any:
                # Load the single 2021 image directly (avoid .mosaic(), which strips default projection)
                # maxPixels=650 steps 30m native (~1,111 px/km^2) up to the 60m pyramid (~278 px/km^2)
                # to avoid GEE "Reprojection output too large (8720x8841 pixels)" on large ROIs.
                img = ee.Image("USGS/NLCD_RELEASES/2021_REL/NLCD/2021")
                imp = img.select("impervious").reduceResolution(
                    reducer=ee.Reducer.mean(),
                    maxPixels=int(cfg.gee.nlcd_reduce_max_pixels),
                    bestEffort=True,
                )
                lc = img.select("landcover").reduceResolution(
                    reducer=ee.Reducer.mode(),
                    maxPixels=int(cfg.gee.nlcd_reduce_max_pixels),
                    bestEffort=True,
                )
                return ee.Image.cat([imp, lc]).toFloat()

            handle_task(
                src.name,
                _build_nlcd,
                description=f"{prefix}_{src.task_stem}",
                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}",
                scale=src.scale,
            )
        elif src.name == "USDA_CDL":
            for yr in cfg.time.years():
                s_date, e_date = cfg.time.year_window(yr)
                if dry_run:
                    handle_task(
                        src.name,
                        None,
                        description=f"{prefix}_{src.task_stem}_{yr}",
                        file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                        scale=src.scale,
                    )
                else:
                    def _build_cdl(y: int = yr, sd: str = s_date, ed: str = e_date) -> Any:
                        # USDA/NASS/CDL is 30m for 2015-2023 and 10m for 2024-2025.
                        # Single-pass remap -> uint8 0/1 masks -> reduceResolution(maxPixels=650, bestEffort=True)
                        # steps 30m years up to the 60m pyramid (~278 px/km^2, avoiding 8720x8841 reprojection OOM)
                        # while keeping 10m years at the 40m pyramid (~625 px/km^2), and casts toFloat() after 1km reduction.
                        cdl_yr = min(max(y, 2015), 2025)
                        col = ee.ImageCollection("USDA/NASS/CDL").filterDate(f"{cdl_yr}-01-01", f"{cdl_yr + 1}-01-01")
                        lc = col.first().select("cropland")
                        codes = [24, 1, 2, 4, 5, 21, 26, 36, 37, 176, 63, 141, 142, 143, 87, 190, 195, 121, 122, 123, 124]
                        groups = [1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6, 6]
                        band_names = [
                            "frac_winter_wheat",
                            "frac_row_crops",
                            "frac_pasture",
                            "frac_forest",
                            "frac_wetland",
                            "frac_urban_imperv",
                        ]
                        return (
                            lc.remap(codes, groups, 0)
                            .eq([1, 2, 3, 4, 5, 6])
                            .rename(band_names)
                            .reduceResolution(
                                reducer=ee.Reducer.mean(),
                                maxPixels=int(cfg.gee.cdl_reduce_max_pixels),
                                bestEffort=True,
                            )
                            .toFloat()
                        )

                    handle_task(
                        src.name,
                        _build_cdl,
                        description=f"{prefix}_{src.task_stem}_{yr}",
                        file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                        scale=src.scale,
                    )
        elif src.name == "Sentinel1_SAR":
            for yr in cfg.time.years():
                s_date, e_date = cfg.time.year_window(yr)
                manifest_csv = cfg.manifest_dir / f"{src.name}_{yr}.csv"
                if dry_run:
                    handle_task(
                        src.name,
                        None,
                        description=f"{prefix}_{src.task_stem}_{yr}",
                        file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                        scale=src.scale,
                    )
                else:
                    s1_base = _build_s1_base_collection(ee, roi, s_date, e_date)
                    handle_task(
                        src.name,
                        lambda b=s1_base, sd=s_date, ed=e_date: _build_s1_sar_collection(
                            ee,
                            roi,
                            sd,
                            ed,
                            s1_base=b,
                            max_pixels=cfg.gee.s1_reduce_max_pixels,
                        )
                        .toBands()
                        .toFloat(),
                        description=f"{prefix}_{src.task_stem}_{yr}",
                        file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                        scale=src.scale,
                        manifest_fn=lambda b=s1_base, p=manifest_csv: save_s1_sar_manifest(b, p, ee=ee),
                    )
        elif src.kind == "static":
            def _build_static(s: SatelliteSource = src) -> Any:
                col = ee.ImageCollection(s.gee_collection).filterBounds(roi).select(list(s.bands))
                return _cast_ee_image(col.mosaic(), s.dtype)

            handle_task(
                src.name,
                _build_static,
                description=f"{prefix}_{src.task_stem}",
                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}",
                scale=src.scale,
            )
        elif src.name in _MCD43A4_BAND_NUMS and cfg.gee.modis_premask_qa and cfg.gee.mcd43a4_scale_m >= 900:
            band_nums = _MCD43A4_BAND_NUMS[src.name]
            out_bands = [f"Nadir_Reflectance_Band{k}" for k in band_nums]
            target_scale = cfg.gee.mcd43a4_scale_m
            for yr in cfg.time.years():
                s_date, e_date = cfg.time.year_window(yr)
                manifest_csv = cfg.manifest_dir / f"{src.name}_{yr}.csv"
                if dry_run:
                    handle_task(
                        src.name,
                        None,
                        description=f"{prefix}_{src.task_stem}_{yr}",
                        file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                        scale=target_scale,
                    )
                else:
                    col_raw = (
                        ee.ImageCollection(src.gee_collection)
                        .filterDate(s_date, e_date)
                        .select(list(src.bands))
                    )
                    handle_task(
                        src.name,
                        lambda c=col_raw, bn=band_nums, ts=target_scale: c.map(
                            lambda im: _premask_mcd43a4(ee, im, bn, ts)
                        )
                        .toBands()
                        .toInt16(),
                        description=f"{prefix}_{src.task_stem}_{yr}",
                        file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                        scale=target_scale,
                        manifest_args=(col_raw, manifest_csv, out_bands),
                    )
        elif src.batching == "half_yearly":
            for yr in cfg.time.years():
                for half_label, s_date, e_date in _half_year_windows(cfg, yr):
                    manifest_csv = cfg.manifest_dir / f"{src.name}_{yr}_{half_label}.csv"
                    if (
                        not cfg.gee.modis_premask_qa
                        and manifest_csv.exists()
                        and src.name in {"MODIS_MCD43A4", "MODIS_MCD43A4_ALL"}
                    ):
                        if "BRDF_Albedo_Band_Mandatory_Quality_Band1" not in manifest_csv.read_text(encoding="utf-8"):
                            manifest_csv.unlink()

                    if dry_run:
                        handle_task(
                            src.name,
                            None,
                            description=f"{prefix}_{src.task_stem}_{yr}_{half_label}",
                            file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}_{half_label}",
                            scale=src.scale,
                        )
                    else:
                        col = (
                            ee.ImageCollection(src.gee_collection)
                            .filterDate(s_date, e_date)
                            .select(list(src.bands))
                        )
                        if src.hour_range is not None:
                            col = col.filter(ee.Filter.calendarRange(src.hour_range[0], src.hour_range[1], "hour"))
                        if src.name in _MCD43A4_BAND_NUMS and cfg.gee.modis_premask_qa:
                            band_nums = _MCD43A4_BAND_NUMS[src.name]
                            out_bands = [f"Nadir_Reflectance_Band{k}" for k in band_nums]
                            handle_task(
                                src.name,
                                lambda c=col, bn=band_nums: c.map(
                                    lambda im: _premask_mcd43a4(ee, im, bn, src.scale)
                                )
                                .toBands()
                                .toInt16(),
                                description=f"{prefix}_{src.task_stem}_{yr}_{half_label}",
                                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}_{half_label}",
                                scale=src.scale,
                                manifest_args=(col, manifest_csv, out_bands),
                            )
                        else:
                            handle_task(
                                src.name,
                                lambda c=col, dt_type=src.dtype: _cast_ee_image(c.toBands(), dt_type),
                                description=f"{prefix}_{src.task_stem}_{yr}_{half_label}",
                                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}_{half_label}",
                                scale=src.scale,
                                manifest_args=(col, manifest_csv, list(src.bands)),
                            )
        else:
            for yr in cfg.time.years():
                s_date, e_date = cfg.time.year_window(yr)
                manifest_csv = cfg.manifest_dir / f"{src.name}_{yr}.csv"
                if dry_run:
                    handle_task(
                        src.name,
                        None,
                        description=f"{prefix}_{src.task_stem}_{yr}",
                        file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                        scale=src.scale,
                    )
                else:
                    col = (
                        ee.ImageCollection(src.gee_collection)
                        .filterDate(s_date, e_date)
                        .select(list(src.bands))
                    )
                    if src.hour_range is not None:
                        col = col.filter(ee.Filter.calendarRange(src.hour_range[0], src.hour_range[1], "hour"))
                    if src.name in {"MODIS_MOD11A1", "MODIS_MYD11A1"} and cfg.gee.modis_premask_qa:
                        out_bands = ["LST_Day_1km", "LST_Night_1km"]
                        handle_task(
                            src.name,
                            lambda c=col: c.map(lambda im: _premask_modis_lst(ee, im)).toBands().toInt16(),
                            description=f"{prefix}_{src.task_stem}_{yr}",
                            file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                            scale=src.scale,
                            manifest_args=(col, manifest_csv, out_bands),
                        )
                    else:
                        handle_task(
                            src.name,
                            lambda c=col, dt_type=src.dtype: _cast_ee_image(c.toBands(), dt_type),
                            description=f"{prefix}_{src.task_stem}_{yr}",
                            file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                            scale=src.scale,
                            manifest_args=(col, manifest_csv, list(src.bands)),
                        )

    if dry_run:
        summary = estimate_eecu_summary(cfg, sources, planned)
        print(format_eecu_table(summary))

    return planned


def summarize_tasks(
    cfg: PipelineConfig,
    limit: int = 120,
    authenticate: bool = False,
    force_authenticate: bool = False,
) -> dict[str, Any]:
    """Summarize recent Earth Engine export task states and any failures."""
    ee = init_gee(
        cfg.gee.resolved_project_id(),
        authenticate=authenticate,
        force_authenticate=force_authenticate,
    )
    tasks = ee.batch.Task.list()[:limit]
    counts: dict[str, int] = {}
    failed: list[dict[str, str]] = []
    for t in tasks:
        counts[t.state] = counts.get(t.state, 0) + 1
        if t.state == "FAILED":
            failed.append(
                {
                    "description": str(t.config.get("description")),
                    "error": str(t.status().get("error_message")),
                }
            )
    return {"counts": counts, "failed": failed}


def sync_drive(
    cfg: PipelineConfig,
    method: Literal["rclone", "api"] = "rclone",
    credentials_json: Path | None = None,
) -> None:
    """Download GEE Drive exports into cfg.raw_sat_dir via rclone or resumable Drive v3 API."""
    cfg.raw_sat_dir.mkdir(parents=True, exist_ok=True)
    if method == "rclone":
        remote = cfg.gee.rclone_remote or "gdrive"
        cmd = [
            "rclone",
            "copy",
            f"{remote}:{cfg.drive_folder}",
            str(cfg.raw_sat_dir),
            "--progress",
            "--transfers",
            "8",
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        return

    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload

    scopes = ["https://www.googleapis.com/auth/drive.readonly"]
    token_path = Path("drive_token.json")
    creds = Credentials.from_authorized_user_file(str(token_path), scopes) if token_path.exists() else None
    if not creds or not creds.valid:
        cred_file = str(credentials_json or Path("credentials.json"))
        flow = InstalledAppFlow.from_client_secrets_file(cred_file, scopes)
        creds = flow.run_local_server(port=0)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    service = build("drive", "v3", credentials=creds)
    q_folder = (
        f"name='{cfg.drive_folder}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    )
    folders = service.files().list(q=q_folder, fields="files(id, name)").execute().get("files", [])
    if not folders:
        raise FileNotFoundError(f"Drive folder {cfg.drive_folder!r} not found.")
    folder_id = folders[0]["id"]

    def walk_and_download(parent_id: str, target_dir: Path) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        page_token = None
        while True:
            resp = (
                service.files()
                .list(
                    q=f"'{parent_id}' in parents and trashed=false",
                    fields="nextPageToken, files(id, name, mimeType, size)",
                    pageToken=page_token,
                )
                .execute()
            )
            for item in resp.get("files", []):
                if item["mimeType"] == "application/vnd.google-apps.folder":
                    walk_and_download(item["id"], target_dir / item["name"])
                    continue
                dest = target_dir / item["name"]
                remote_size = int(item.get("size", 0))
                if dest.exists() and (remote_size == 0 or dest.stat().st_size == remote_size):
                    print(f"[SKIP - complete] {dest.relative_to(cfg.raw_sat_dir)}")
                    continue
                part_path = dest.with_name(dest.name + ".part")
                request = service.files().get_media(fileId=item["id"])
                with io.FileIO(part_path, "wb") as fh:
                    downloader = MediaIoBaseDownload(fh, request, chunksize=50 * 1024 * 1024)
                    done = False
                    while not done:
                        _, done = downloader.next_chunk()
                os.replace(part_path, dest)
                print(f"[DONE] {dest.name}")
            page_token = resp.get("nextPageToken")
            if not page_token:
                break

    walk_and_download(folder_id, cfg.raw_sat_dir)
