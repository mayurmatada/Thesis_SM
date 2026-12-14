"""Resumable Google Earth Engine batch export and Google Drive sync."""

from __future__ import annotations

import datetime as dt
import io
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from thesis_sm.config import PipelineConfig
from thesis_sm.data.registry import SatelliteSource, get_active_sources
from thesis_sm.io_utils import find_raw_tifs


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


def save_collection_manifest(col: Any, out_csv: Path, bands: list[str]) -> int:
    """Write lightweight image IDs and dates to CSV (skips if valid manifest exists)."""
    if out_csv.exists() and out_csv.stat().st_size > 0:
        df_existing = pd.read_csv(out_csv)
        return int(df_existing["image_idx"].nunique()) if not df_existing.empty else 0

    out_csv.parent.mkdir(parents=True, exist_ok=True)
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
        image_builder: Any,
        description: str,
        file_prefix: str,
        scale: int,
        manifest_args: tuple[Any, Path, list[str]] | None = None,
    ) -> None:
        if _local_export_exists(cfg.raw_sat_dir, file_prefix):
            planned.append({"description": description, "file_prefix": file_prefix, "scale": scale, "status": "skip_disk"})
            print(f"[SKIP - already on disk] {description}")
            return
        if not dry_run and description in existing_tasks:
            planned.append({"description": description, "file_prefix": file_prefix, "scale": scale, "status": "skip_gee"})
            print(f"[SKIP - already in GEE] {description}")
            return
        if dry_run:
            planned.append({"description": description, "file_prefix": file_prefix, "scale": scale, "status": "dry_run"})
            print(f"[DRY-RUN] {description} -> {file_prefix} (scale={scale}m)")
            return

        if manifest_args is not None:
            col, out_csv, bands = manifest_args
            n_imgs = save_collection_manifest(col, out_csv, bands)
            if n_imgs == 0:
                planned.append({"description": description, "file_prefix": file_prefix, "scale": scale, "status": "empty"})
                print(f"[SKIP - 0 images] {description}")
                return

        img = image_builder()
        task = ee.batch.Export.image.toDrive(
            image=img.clip(roi),
            description=description,
            folder=cfg.drive_folder,
            fileNamePrefix=file_prefix,
            region=roi,
            scale=scale,
            fileFormat="GeoTIFF",
            maxPixels=cfg.gee.max_pixels,
        )
        task.start()
        existing_tasks.add(description)
        planned.append({"description": description, "file_prefix": file_prefix, "scale": scale, "status": "submitted"})
        print(f"[SUBMITTED] {description}")

    for src in sources:
        if src.name == "POLARIS":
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
                _build_polaris,
                description=f"{prefix}_{src.task_stem}",
                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}",
                scale=src.scale,
            )
        elif src.name == "DEM_GLO30":
            handle_task(
                lambda: ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(roi).select("DEM").mosaic().toFloat(),
                description=f"{prefix}_{src.task_stem}",
                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}",
                scale=src.scale,
            )
        elif src.name == "JRC_Water":
            handle_task(
                lambda: ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").toFloat(),
                description=f"{prefix}_{src.task_stem}",
                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}",
                scale=src.scale,
            )
        elif src.name == "MERIT_Hydro":
            handle_task(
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
                _build_polaris_extra,
                description=f"{prefix}_{src.task_stem}",
                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}",
                scale=src.scale,
            )
        elif src.name == "NLCD":
            def _build_nlcd() -> Any:
                # Load the single 2021 image directly (avoid .mosaic(), which strips default projection)
                img = ee.Image("USGS/NLCD_RELEASES/2021_REL/NLCD/2021")
                imp = img.select("impervious").reduceResolution(
                    reducer=ee.Reducer.mean(), maxPixels=16384, bestEffort=True
                )
                lc = img.select("landcover").reduceResolution(
                    reducer=ee.Reducer.mode(), maxPixels=16384, bestEffort=True
                )
                return ee.Image.cat([imp, lc]).toFloat()

            handle_task(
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
                        None,
                        description=f"{prefix}_{src.task_stem}_{yr}",
                        file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                        scale=src.scale,
                    )
                else:
                    def _build_cdl(y: int = yr, sd: str = s_date, ed: str = e_date) -> Any:
                        cdl_yr = min(max(y, 2015), 2024)
                        col = ee.ImageCollection("USDA/NASS/CDL").filterDate(f"{cdl_yr}-01-01", f"{cdl_yr + 1}-01-01")
                        lc = col.first().select("cropland")
                        masks = [
                            lc.eq(24).rename("frac_winter_wheat"),
                            lc.remap([1, 2, 4, 5, 21, 26], [1, 1, 1, 1, 1, 1], 0).rename("frac_row_crops"),
                            lc.remap([36, 37, 176], [1, 1, 1], 0).rename("frac_pasture"),
                            lc.remap([63, 141, 142, 143], [1, 1, 1, 1], 0).rename("frac_forest"),
                            lc.remap([87, 190, 195], [1, 1, 1], 0).rename("frac_wetland"),
                            lc.remap([121, 122, 123, 124], [1, 1, 1, 1], 0).rename("frac_urban_imperv"),
                        ]
                        return (
                            ee.Image.cat(masks)
                            .toFloat()
                            .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=16384, bestEffort=True)
                        )

                    handle_task(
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
                        None,
                        description=f"{prefix}_{src.task_stem}_{yr}",
                        file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                        scale=src.scale,
                    )
                else:
                    def _to_1km_db(img: Any, pass_suffix: str) -> Any:
                        # Unary dB -> linear conversion preserves native 10 m S1 projection
                        db_to_ln = math.log(10.0) / 10.0
                        vv_lin = img.select("VV").multiply(db_to_ln).exp()
                        vh_lin = img.select("VH").multiply(db_to_ln).exp()
                        # maxPixels=1024 with bestEffort=True steps up from 10 m (10,000 px/km²,
                        # which exceeds GEE's reprojection size cap over the ROI) to the 40 m
                        # pyramid level (625 px/km²) before linear-power averaging to 1 km.
                        lin_1km = ee.Image.cat([vv_lin, vh_lin]).reduceResolution(
                            reducer=ee.Reducer.mean(), maxPixels=1024, bestEffort=True
                        )
                        vv_db = lin_1km.select(0).max(1e-6).log10().multiply(10.0).rename(f"VV_{pass_suffix}")
                        vh_db = lin_1km.select(1).max(1e-6).log10().multiply(10.0).rename(f"VH_{pass_suffix}")
                        return ee.Image.cat([vv_db, vh_db]).toFloat()

                    s1_base = (
                        ee.ImageCollection("COPERNICUS/S1_GRD")
                        .filterBounds(roi)
                        .filterDate(s_date, e_date)
                        .filter(ee.Filter.eq("instrumentMode", "IW"))
                        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
                    )
                    s1_asc = s1_base.filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING")).map(
                        lambda im: _to_1km_db(im, "asc").copyProperties(
                            im, ["system:time_start", "orbitProperties_pass"]
                        )
                    )
                    s1_desc = s1_base.filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING")).map(
                        lambda im: _to_1km_db(im, "desc").copyProperties(
                            im, ["system:time_start", "orbitProperties_pass"]
                        )
                    )
                    s1_merged = s1_asc.merge(s1_desc)
                    handle_task(
                        lambda c=s1_merged: c.toBands().toFloat(),
                        description=f"{prefix}_{src.task_stem}_{yr}",
                        file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                        scale=src.scale,
                        manifest_args=(s1_merged, manifest_csv, ["VV", "VH"]),
                    )
        elif src.kind == "static":
            def _build_static(s: SatelliteSource = src) -> Any:
                col = ee.ImageCollection(s.gee_collection).filterBounds(roi).select(list(s.bands))
                return _cast_ee_image(col.mosaic(), s.dtype)

            handle_task(
                _build_static,
                description=f"{prefix}_{src.task_stem}",
                file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}",
                scale=src.scale,
            )
        elif src.batching == "half_yearly":
            for yr in cfg.time.years():
                for half_label, s_date, e_date in _half_year_windows(cfg, yr):
                    manifest_csv = cfg.manifest_dir / f"{src.name}_{yr}_{half_label}.csv"
                    if manifest_csv.exists() and src.name == "MODIS_MCD43A4":
                        if "BRDF_Albedo_Band_Mandatory_Quality_Band1" not in manifest_csv.read_text(encoding="utf-8"):
                            manifest_csv.unlink()

                    if dry_run:
                        handle_task(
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
                        handle_task(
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
                    handle_task(
                        lambda c=col, dt_type=src.dtype: _cast_ee_image(c.toBands(), dt_type),
                        description=f"{prefix}_{src.task_stem}_{yr}",
                        file_prefix=f"{src.raw_subdir}/{src.file_prefix_stem}_{yr}",
                        scale=src.scale,
                        manifest_args=(col, manifest_csv, list(src.bands)),
                    )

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
