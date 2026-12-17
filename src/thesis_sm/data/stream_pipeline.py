"""Multi-region streaming Drive processor with bounded raw scratch and intermediate pruning."""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Iterator, Sequence

import numpy as np

from thesis_sm.config import PipelineConfig
from thesis_sm.data.compile_dataset import (
    compile_all,
    compile_static_and_folds,
    verify_compiled_dataset,
)
from thesis_sm.data.downscale_dataset import compute_valid_land_mask
from thesis_sm.data.extra_sidecars import build_s1_sar_sidecar, build_swir_flux_sidecar
from thesis_sm.data.ground_compile import compile_total_ground
from thesis_sm.data.mrms_precip import (
    build_mrms_feature_cache,
    default_mrms_processed_dir,
    ingest_mrms_qpe,
    subset_mrms_from_parent_region,
    verify_mrms_feature_cache,
)
from thesis_sm.data.process_satellite import (
    process_daymet,
    process_dem_and_twi,
    process_era5,
    process_modis_lst,
    process_modis_nbar,
    process_polaris,
    process_smap,
    process_water_mask,
)
from thesis_sm.grid import MasterGrid
from thesis_sm.io_utils import configure_gdal, open_dynamic_base_memmap

DEFAULT_STREAM_STAGES: tuple[str, ...] = (
    "manifests",
    "static",
    "daymet",
    "modis_lst",
    "smap_era5_nbar_g3",
    "s1_sar",
    "compile",
    "mrms",
    "upload",
)

_DOWNLOAD_STAGE_PATTERNS: dict[str, tuple[str, ...]] = {
    "manifests": ("*.csv",),
    "static": ("*jrc_gsw*", "*copernicus_glo30_dem*", "*polaris_0_5*"),
    "daymet": ("*daymet_v4*",),
    "modis_lst": ("*mod11a1*", "*myd11a1*"),
    "smap_era5_nbar_g3": ("*smap_l4*", "*era5_land*", "*mcd43a4*"),
    "s1_sar": ("*sentinel1_sar*", "*s1_sar*"),
}

_CLEANUP_TIF_PATTERNS: dict[str, tuple[str, ...]] = {
    "static": ("*jrc_gsw*.tif", "*copernicus_glo30_dem*.tif", "*polaris_0_5*.tif"),
    "daymet": ("*daymet_v4*.tif",),
    "modis_lst": ("*mod11a1*.tif", "*myd11a1*.tif"),
    "smap_era5_nbar_g3": ("*smap_l4*.tif", "*era5_land*.tif", "*mcd43a4*.tif"),
    "s1_sar": ("*sentinel1_sar*.tif", "*s1_sar*.tif"),
}

_PROGRESS_LOG_PATH = Path("/tmp/thesis_sm_progress.log")


def _log_progress(message: str, log_path: Path = _PROGRESS_LOG_PATH) -> None:
    """Append a timestamped line to /tmp/thesis_sm_progress.log without failing on I/O errors."""
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] [stream-process] {message}\n"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        pass


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def _load_stream_state(state_path: Path) -> dict[str, Any]:
    if state_path.exists():
        with state_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data.setdefault("regions", {})
            data.setdefault("completed_stages", [])
            data.setdefault("uploaded_zst_files", [])
            return data
    return {"regions": {}, "completed_stages": [], "uploaded_zst_files": []}


def _stage_already_completed(state: dict[str, Any], stage: str, region_names: Sequence[str]) -> bool:
    if stage not in state.get("completed_stages", []):
        return False
    regions_state = state.get("regions", {})
    return all(stage in regions_state.get(r, {}).get("completed_stages", []) for r in region_names)


def _mark_stage_completed(
    state: dict[str, Any],
    stage: str,
    region_names: Sequence[str],
    elapsed_sec: float,
) -> None:
    if stage not in state["completed_stages"]:
        state["completed_stages"].append(stage)
    for r in region_names:
        r_entry = state["regions"].setdefault(r, {"completed_stages": [], "timings_sec": {}})
        if stage not in r_entry["completed_stages"]:
            r_entry["completed_stages"].append(stage)
        r_entry["timings_sec"][stage] = round(float(elapsed_sec), 3)
    state["updated_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_rclone_download_cmd(
    source_remote: str,
    scratch_raw_dir: Path,
    includes: Sequence[str],
    transfers: int,
) -> list[str]:
    cmd = ["rclone", "copy", source_remote, str(scratch_raw_dir)]
    for pat in includes:
        cmd.extend(["--include", pat])
    cmd.extend(["--transfers", str(int(transfers)), "--fast-list", "--progress"])
    return cmd


def _build_rclone_upload_cmd(
    compiled_dir: Path,
    dest: str,
    transfers: int,
    exclude_dat: bool = False,
) -> list[str]:
    cmd = [
        "rclone",
        "copy",
        str(compiled_dir),
        dest,
        "--exclude",
        "downscale/proxies/**",
        "--exclude",
        "*.zst.tmp",
        "--exclude",
        "*.zst.part*",
    ]
    if exclude_dat:
        cmd.extend(["--exclude", "*.dat"])
    cmd.extend([
        "--transfers",
        str(int(transfers)),
        "--bwlimit=15M",
        "--drive-chunk-size=128M",
        "--tpslimit=4",
        "--tpslimit-burst=4",
        "--drive-pacer-min-sleep=100ms",
        "--low-level-retries=20",
        "--retries=10",
        "--retries-sleep=15s",
        "--fast-list",
        "--stats=15s",
        "--stats-one-line",
        "--stats-log-level=NOTICE",
    ])
    return cmd


def _is_all_nan_fp16_or_fp32_placeholder(path: Path) -> bool:
    """Fast spot-check whether a pre-allocated .dat file (e.g. lst_recon_4a.dat) is all NaNs."""
    try:
        size = path.stat().st_size
        if size == 0:
            return True
        sample_bytes = min(size, 4 * 1024 * 1024)
        offsets = sorted({0, max(0, (size // 2) - (sample_bytes // 2)), max(0, size - sample_bytes)})
        with path.open("rb") as f:
            for off in offsets:
                off_aligned = (off // 4) * 4
                f.seek(off_aligned)
                raw = f.read(sample_bytes)
                if len(raw) >= 2:
                    arr16 = np.frombuffer(raw[: (len(raw) // 2) * 2], dtype=np.float16)
                    arr32 = np.frombuffer(raw[: (len(raw) // 4) * 4], dtype=np.float32)
                    # A genuine all-NaN file is all NaN in its native dtype (fp16 or fp32).
                    if not (np.isnan(arr16).all() or np.isnan(arr32).all()):
                        return False
        return True
    except OSError:
        return False


def _stream_upload_zst(
    src_path: Path,
    remote_zst_path: str,
    zstd_level: int = 3,
    *,
    max_attempts: int = 6,
    retry_backoff_sec: float = 15.0,
    bwlimit: str | None = None,
    split_part_bytes: int = 1024 * 1024 * 1024,
) -> None:
    """Compress ``src_path`` to a temp ``.zst`` file and upload via resumable ``rclone copyto``."""
    raw_bytes = src_path.stat().st_size
    tmp_zst = src_path.with_name(f".{src_path.name}.zst.tmp")
    zstd_cmd = ["zstd", f"-{int(zstd_level)}", "-T0", "-f", str(src_path), "-o", str(tmp_zst)]

    def _make_copyto_cmd(local_file: Path, remote_dest: str) -> list[str]:
        cmd = [
            "rclone",
            "copyto",
            str(local_file),
            remote_dest,
            "--drive-chunk-size=256M",
            "--tpslimit=4",
            "--tpslimit-burst=4",
            "--drive-pacer-min-sleep=100ms",
            "--drive-pacer-burst=50",
            "--low-level-retries=10",
            "--retries=3",
            "--retries-sleep=10s",
            "--stats=15s",
            "--stats-one-line",
            "--stats-log-level=NOTICE",
        ]
        if bwlimit:
            cmd.append(f"--bwlimit={bwlimit}")
        return cmd

    copyto_cmd = _make_copyto_cmd(tmp_zst, remote_zst_path)
    attempts = max(1, int(max_attempts))
    created_parts: list[Path] = []
    try:
        comp_start = f"UPLOAD_ZST_COMPRESS_START file={src_path.name} raw_gb={raw_bytes / 1e9:.2f} -> {tmp_zst.name}"
        print(f"[stream-process] {comp_start}", flush=True)
        _log_progress(comp_start)
        t_comp = time.monotonic()
        subprocess.run(zstd_cmd, check=True)
        zst_bytes = tmp_zst.stat().st_size if tmp_zst.exists() else 0
        comp_done = (
            f"UPLOAD_ZST_COMPRESS_DONE file={src_path.name} raw_gb={raw_bytes / 1e9:.2f} "
            f"zst_gb={zst_bytes / 1e9:.2f} ratio={raw_bytes / max(zst_bytes, 1):.2f}x "
            f"elapsed_s={time.monotonic() - t_comp:.1f}"
        )
        print(f"[stream-process] {comp_done}", flush=True)
        _log_progress(comp_done)

        if split_part_bytes > 0 and zst_bytes > split_part_bytes:
            n_parts = (zst_bytes + split_part_bytes - 1) // split_part_bytes
            split_msg = (
                f"UPLOAD_ZST_SPLIT_START file={src_path.name} "
                f"zst_gb={zst_bytes / 1e9:.2f} parts={n_parts} part_gb={split_part_bytes / 1e9:.2f}"
            )
            print(f"[stream-process] {split_msg}", flush=True)
            _log_progress(split_msg)
            with tmp_zst.open("rb") as f_in:
                for part_idx in range(n_parts):
                    part_path = src_path.with_name(f".{src_path.name}.zst.part{part_idx:03d}")
                    created_parts.append(part_path)
                    remaining = split_part_bytes
                    with part_path.open("wb") as f_out:
                        while remaining > 0:
                            buf = f_in.read(min(8 * 1024 * 1024, remaining))
                            if not buf:
                                break
                            f_out.write(buf)
                            remaining -= len(buf)
                    part_size = part_path.stat().st_size
                    part_remote = f"{remote_zst_path}.part{part_idx:03d}"
                    p_start = (
                        f"UPLOAD_ZST_PART_START [{part_idx + 1}/{n_parts}] file={src_path.name} "
                        f"part=part{part_idx:03d} gb={part_size / 1e9:.2f}"
                    )
                    print(f"[stream-process] {p_start}", flush=True)
                    _log_progress(p_start)
                    t_part = time.monotonic()
                    part_cmd = _make_copyto_cmd(part_path, part_remote)
                    for p_attempt in range(1, attempts + 1):
                        try:
                            subprocess.run(part_cmd, check=True)
                            break
                        except subprocess.CalledProcessError:
                            if p_attempt < attempts:
                                sleep_s = min(120.0, retry_backoff_sec * (2 ** (p_attempt - 1)))
                                p_retry = (
                                    f"UPLOAD_ZST_PART_RETRY [{part_idx + 1}/{n_parts}] file={src_path.name} "
                                    f"attempt={p_attempt}/{attempts} sleep_s={sleep_s:.1f}"
                                )
                                print(f"[stream-process] {p_retry}", flush=True)
                                _log_progress(p_retry)
                                time.sleep(sleep_s)
                                continue
                            raise
                    p_done = (
                        f"UPLOAD_ZST_PART_DONE [{part_idx + 1}/{n_parts}] file={src_path.name} "
                        f"part=part{part_idx:03d} elapsed_s={time.monotonic() - t_part:.1f}"
                    )
                    print(f"[stream-process] {p_done}", flush=True)
                    _log_progress(p_done)
                    part_path.unlink(missing_ok=True)
            return

        for attempt in range(1, attempts + 1):
            try:
                subprocess.run(copyto_cmd, check=True)
                return
            except subprocess.CalledProcessError:
                if attempt < attempts:
                    sleep_s = min(120.0, retry_backoff_sec * (2 ** (attempt - 1)))
                    retry_msg = (
                        f"UPLOAD_ZST_RETRY file={src_path.name} attempt={attempt}/{attempts} "
                        f"sleep_s={sleep_s:.1f}"
                    )
                    print(f"[stream-process] {retry_msg}", flush=True)
                    _log_progress(retry_msg)
                    time.sleep(sleep_s)
                    continue
                raise
    finally:
        tmp_zst.unlink(missing_ok=True)
        for p in created_parts:
            p.unlink(missing_ok=True)


def _cleanup_matching_tifs(scratch_raw_dir: Path, patterns: Sequence[str]) -> int:
    removed = 0
    if not scratch_raw_dir.exists():
        return 0
    seen: set[Path] = set()
    for pat in patterns:
        for p in scratch_raw_dir.rglob(pat):
            if p.is_file() and p not in seen:
                seen.add(p)
                p.unlink()
                removed += 1
    return removed


def _dir_size_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for p in root.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


@contextmanager
def _mount_shared_raw_scratch(
    cfgs: Sequence[PipelineConfig],
    scratch_raw_dir: Path,
) -> Iterator[None]:
    """Temporarily symlink each region's `raw_sat_dir` to `scratch_raw_dir`."""
    scratch_raw_dir.mkdir(parents=True, exist_ok=True)
    scratch_resolved = scratch_raw_dir.resolve()
    created_symlinks: list[Path] = []
    try:
        for cfg in cfgs:
            raw_dir = cfg.raw_sat_dir
            if raw_dir.exists() and raw_dir.resolve() == scratch_resolved:
                continue
            raw_dir.parent.mkdir(parents=True, exist_ok=True)
            if raw_dir.is_symlink():
                raw_dir.unlink()
            elif raw_dir.exists():
                if any(raw_dir.iterdir()):
                    raise FileExistsError(
                        f"Non-empty raw directory exists at {raw_dir}; cannot mount shared scratch {scratch_raw_dir}."
                    )
                raw_dir.rmdir()
            os.symlink(scratch_resolved, raw_dir, target_is_directory=True)
            created_symlinks.append(raw_dir)
        yield
    finally:
        for link_path in created_symlinks:
            if link_path.is_symlink():
                link_path.unlink()


def _load_grid_and_water_mask(cfg: PipelineConfig) -> tuple[MasterGrid, np.ndarray]:
    configure_gdal(cfg.processing.gdal_cache_mb, cfg.processing.gdal_num_threads)
    grid = MasterGrid.from_config(cfg)
    water_mask = process_water_mask(cfg, grid, overwrite=False)
    return grid, water_mask


def _ensure_valid_land_mask(cfg: PipelineConfig) -> Path:
    """Create `Compiled/downscale/valid_land_mask.npy` if missing (required by MRMS sidecar)."""
    cdir = cfg.compiled_dir
    ddir = cdir / "downscale"
    mask_path = ddir / "valid_land_mask.npy"
    if mask_path.exists():
        return mask_path
    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    static_arr = np.load(cdir / "static_1km.npy")
    folds = np.load(cdir / "spatial_folds.npy")
    dyn_mm = open_dynamic_base_memmap(cdir, meta, mode="r")
    valid_land_mask, _ = compute_valid_land_mask(cfg, meta, static_arr, folds, dyn_mm)
    ddir.mkdir(parents=True, exist_ok=True)
    tmp = mask_path.with_name(f".{mask_path.name}.tmp.{os.getpid()}.npy")
    np.save(tmp, valid_land_mask)
    tmp.replace(mask_path)
    return mask_path


def _resolve_stages(
    stages: Sequence[str] | None,
    sidecar_groups: Sequence[str],
    with_mrms: bool,
    upload_dest: str | None,
) -> list[str]:
    groups = {g.upper() for g in sidecar_groups}
    if stages is None:
        selected = [
            s
            for s in DEFAULT_STREAM_STAGES
            if (s != "s1_sar" or "G4" in groups)
            and (s != "mrms" or with_mrms)
            and (s != "upload" or upload_dest is not None)
        ]
        return selected

    unknown = [s for s in stages if s not in DEFAULT_STREAM_STAGES]
    if unknown:
        raise ValueError(f"Unknown stream-process stage(s): {unknown}. Valid: {list(DEFAULT_STREAM_STAGES)}")
    selected = list(dict.fromkeys(stages))
    if any(s in _DOWNLOAD_STAGE_PATTERNS and s != "manifests" for s in selected) and "manifests" not in selected:
        selected.insert(0, "manifests")
    return selected


def stream_process_regions(
    primary_cfg: PipelineConfig,
    extra_cfgs: list[PipelineConfig] | None = None,
    source_remote: str | None = None,
    scratch_raw_dir: Path | None = None,
    stages: list[str] | None = None,
    sidecar_groups: tuple[str, ...] = ("G3", "G4"),
    with_mrms: bool = True,
    mrms_workers: int = 8,
    prune_intermediate: bool = True,
    upload_dest: str | None = None,
    compress_upload: bool = True,
    zstd_level: int = 3,
    rclone_transfers: int = 8,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stream raw GEE GeoTIFFs stage-by-stage from Drive across one or more overlapping regions."""
    all_cfgs = [primary_cfg, *(extra_cfgs or [])]
    region_names = [c.region.name for c in all_cfgs]
    remote_src = source_remote or f"{primary_cfg.gee.rclone_remote or 'gdrive'}:{primary_cfg.drive_folder}"
    scratch_dir = Path(scratch_raw_dir) if scratch_raw_dir is not None else (primary_cfg.region_dir / "_stream_raw_scratch")
    selected_stages = _resolve_stages(stages, sidecar_groups, with_mrms, upload_dest)
    groups_upper = {g.upper() for g in sidecar_groups}

    planned_rclone_cmds: list[list[str]] = []
    for st in selected_stages:
        if st in _DOWNLOAD_STAGE_PATTERNS:
            planned_rclone_cmds.append(
                _build_rclone_download_cmd(remote_src, scratch_dir, _DOWNLOAD_STAGE_PATTERNS[st], rclone_transfers)
            )
        elif st == "upload" and upload_dest:
            for cfg in all_cfgs:
                dest = f"{upload_dest.rstrip('/')}/{cfg.region.name}/Compiled"
                planned_rclone_cmds.append(
                    _build_rclone_upload_cmd(cfg.compiled_dir, dest, rclone_transfers, exclude_dat=compress_upload)
                )

    if dry_run:
        for cmd in planned_rclone_cmds:
            print("[DRY-RUN]", " ".join(cmd))
        return {
            "dry_run": True,
            "source_remote": remote_src,
            "scratch_raw_dir": str(scratch_dir),
            "regions": region_names,
            "planned_stages": selected_stages,
            "rclone_commands": planned_rclone_cmds,
            "cleanup_patterns": {s: list(_CLEANUP_TIF_PATTERNS[s]) for s in selected_stages if s in _CLEANUP_TIF_PATTERNS},
        }

    state_path = primary_cfg.region_dir / "stream_state.json"
    state = _load_stream_state(state_path)
    state["source_remote"] = remote_src
    state["scratch_raw_dir"] = str(scratch_dir)

    executed_stages: list[str] = []
    skipped_stages: list[str] = []
    executed_rclone_cmds: list[list[str]] = []
    cleanup_counts: dict[str, int] = {}

    with _mount_shared_raw_scratch(all_cfgs, scratch_dir):
        for stage in selected_stages:
            if not overwrite and _stage_already_completed(state, stage, region_names):
                print(f"[SKIP] stream stage '{stage}' already completed for {region_names}")
                skipped_stages.append(stage)
                continue

            t0 = time.monotonic()
            print(f"\n=== [stream-process] Stage: {stage} | Regions: {region_names} ===", flush=True)
            _log_progress(f"START stage={stage} regions={','.join(region_names)}")

            if stage == "manifests":
                cmd = _build_rclone_download_cmd(remote_src, scratch_dir, _DOWNLOAD_STAGE_PATTERNS[stage], rclone_transfers)
                subprocess.run(cmd, check=True)
                executed_rclone_cmds.append(cmd)

            elif stage == "static":
                cmd = _build_rclone_download_cmd(remote_src, scratch_dir, _DOWNLOAD_STAGE_PATTERNS[stage], rclone_transfers)
                subprocess.run(cmd, check=True)
                executed_rclone_cmds.append(cmd)
                for cfg in all_cfgs:
                    _log_progress(f"STEP stage=static region={cfg.region.name} op=water_mask+dem_twi+polaris+folds")
                    (cfg.proc_sat_dir / "Static").mkdir(parents=True, exist_ok=True)
                    configure_gdal(cfg.processing.gdal_cache_mb, cfg.processing.gdal_num_threads)
                    grid = MasterGrid.from_config(cfg)
                    grid.save_master_tif(cfg.static_dir / "master_grid.tif")
                    water_mask = process_water_mask(cfg, grid, overwrite=overwrite)
                    process_dem_and_twi(cfg, grid, water_mask, overwrite=overwrite)
                    process_polaris(cfg, grid, water_mask, overwrite=overwrite)
                    compile_static_and_folds(cfg, grid)
                cleanup_counts[stage] = _cleanup_matching_tifs(scratch_dir, _CLEANUP_TIF_PATTERNS[stage])

            elif stage == "daymet":
                cmd = _build_rclone_download_cmd(remote_src, scratch_dir, _DOWNLOAD_STAGE_PATTERNS[stage], rclone_transfers)
                subprocess.run(cmd, check=True)
                executed_rclone_cmds.append(cmd)
                for cfg in all_cfgs:
                    (cfg.proc_sat_dir / "Daymet").mkdir(parents=True, exist_ok=True)
                    grid, water_mask = _load_grid_and_water_mask(cfg)
                    process_daymet(cfg, grid, water_mask, overwrite=overwrite)
                cleanup_counts[stage] = _cleanup_matching_tifs(scratch_dir, _CLEANUP_TIF_PATTERNS[stage])

            elif stage == "modis_lst":
                cmd = _build_rclone_download_cmd(remote_src, scratch_dir, _DOWNLOAD_STAGE_PATTERNS[stage], rclone_transfers)
                subprocess.run(cmd, check=True)
                executed_rclone_cmds.append(cmd)
                for cfg in all_cfgs:
                    (cfg.proc_sat_dir / "MODIS_LST").mkdir(parents=True, exist_ok=True)
                    grid, water_mask = _load_grid_and_water_mask(cfg)
                    process_modis_lst(cfg, grid, water_mask, overwrite=overwrite)
                cleanup_counts[stage] = _cleanup_matching_tifs(scratch_dir, _CLEANUP_TIF_PATTERNS[stage])

            elif stage == "smap_era5_nbar_g3":
                cmd = _build_rclone_download_cmd(remote_src, scratch_dir, _DOWNLOAD_STAGE_PATTERNS[stage], rclone_transfers)
                subprocess.run(cmd, check=True)
                executed_rclone_cmds.append(cmd)
                for cfg in all_cfgs:
                    for folder in ("SMAP", "ERA5_Land", "MODIS_NBAR"):
                        (cfg.proc_sat_dir / folder).mkdir(parents=True, exist_ok=True)
                    grid, water_mask = _load_grid_and_water_mask(cfg)
                    process_smap(cfg, grid, water_mask, overwrite=overwrite)
                    process_era5(cfg, grid, water_mask, overwrite=overwrite)
                    process_modis_nbar(cfg, grid, water_mask, overwrite=overwrite)
                    if "G3" in groups_upper:
                        build_swir_flux_sidecar(cfg, overwrite=overwrite)
                cleanup_counts[stage] = _cleanup_matching_tifs(scratch_dir, _CLEANUP_TIF_PATTERNS[stage])

            elif stage == "s1_sar":
                cmd = _build_rclone_download_cmd(remote_src, scratch_dir, _DOWNLOAD_STAGE_PATTERNS[stage], rclone_transfers)
                subprocess.run(cmd, check=True)
                executed_rclone_cmds.append(cmd)
                for cfg in all_cfgs:
                    build_s1_sar_sidecar(cfg, overwrite=overwrite)
                cleanup_counts[stage] = _cleanup_matching_tifs(scratch_dir, _CLEANUP_TIF_PATTERNS[stage])

            elif stage == "compile":
                for cfg in all_cfgs:
                    _log_progress(f"STEP stage=compile region={cfg.region.name} op=ground+compile_all+verify")
                    compile_total_ground(cfg, overwrite=overwrite)
                    compile_all(cfg, overwrite=overwrite, prune_processed_nc=prune_intermediate)
                    verify_compiled_dataset(cfg, check_4b=False)

            elif stage == "mrms":
                for reg_i, cfg in enumerate(all_cfgs):
                    _log_progress(f"STEP stage=mrms region={cfg.region.name} op=ingest+cache+verify")
                    _ensure_valid_land_mask(cfg)
                    reused = (
                        reg_i > 0
                        and subset_mrms_from_parent_region(all_cfgs[0], cfg, overwrite=overwrite)
                    )
                    if not reused:
                        ingest_mrms_qpe(cfg, workers=mrms_workers, overwrite=overwrite)
                    build_mrms_feature_cache(cfg, overwrite=overwrite)
                    verify_mrms_feature_cache(cfg)
                if prune_intermediate:
                    for cfg in all_cfgs:
                        mrms_dir = default_mrms_processed_dir(cfg)
                        if mrms_dir.exists():
                            for nc_file in mrms_dir.glob("*.nc"):
                                nc_file.unlink()

            elif stage == "upload":
                if not upload_dest:
                    raise ValueError("upload_dest is required for the 'upload' stage.")
                for cfg in all_cfgs:
                    if cfg.compiled_dir.exists():
                        for stale_pat in ("*.zst.tmp", "*.zst.part*"):
                            for stale_p in cfg.compiled_dir.rglob(stale_pat):
                                if stale_p.is_file():
                                    stale_p.unlink(missing_ok=True)
                    dest = f"{upload_dest.rstrip('/')}/{cfg.region.name}/Compiled"
                    n_bytes = _dir_size_bytes(cfg.compiled_dir)
                    cmd = _build_rclone_upload_cmd(
                        cfg.compiled_dir, dest, rclone_transfers, exclude_dat=compress_upload
                    )
                    meta_start = f"UPLOAD_META_START region={cfg.region.name} dest={dest}"
                    print(f"[stream-process] {meta_start}", flush=True)
                    _log_progress(meta_start)
                    t_meta = time.monotonic()
                    subprocess.run(cmd, check=True)
                    meta_done = f"UPLOAD_META_DONE region={cfg.region.name} elapsed_s={time.monotonic() - t_meta:.1f}"
                    print(f"[stream-process] {meta_done}", flush=True)
                    _log_progress(meta_done)
                    executed_rclone_cmds.append(cmd)
                    if compress_upload and cfg.compiled_dir.exists():
                        dat_files = sorted(
                            p
                            for p in cfg.compiled_dir.rglob("*.dat")
                            if p.is_file() and "downscale/proxies/" not in p.relative_to(cfg.compiled_dir).as_posix()
                        )
                        for idx, dat_p in enumerate(dat_files, start=1):
                            rel = dat_p.relative_to(cfg.compiled_dir).as_posix()
                            if dat_p.name == "lst_recon_4a.dat" and _is_all_nan_fp16_or_fp32_placeholder(dat_p):
                                msg = f"UPLOAD_SKIP region={cfg.region.name} file={rel} reason=all_nan_placeholder"
                                print(f"[stream-process] {msg}", flush=True)
                                _log_progress(msg)
                                continue
                            remote_zst = f"{dest}/{rel}.zst"
                            if not overwrite and remote_zst in state.get("uploaded_zst_files", []):
                                skip_msg = (
                                    f"UPLOAD_ZST_SKIP [{idx}/{len(dat_files)}] region={cfg.region.name} "
                                    f"file={rel} reason=already_uploaded"
                                )
                                print(f"[stream-process] {skip_msg}", flush=True)
                                _log_progress(skip_msg)
                                continue
                            raw_gb = dat_p.stat().st_size / 1e9
                            t_up = time.monotonic()
                            start_msg = (
                                f"UPLOAD_ZST_START [{idx}/{len(dat_files)}] region={cfg.region.name} "
                                f"file={rel} raw_gb={raw_gb:.2f} -> {remote_zst}"
                            )
                            print(f"[stream-process] {start_msg}", flush=True)
                            _log_progress(start_msg)
                            _stream_upload_zst(dat_p, remote_zst, zstd_level=zstd_level)
                            uploaded_zst = state.setdefault("uploaded_zst_files", [])
                            if remote_zst not in uploaded_zst:
                                uploaded_zst.append(remote_zst)
                            _atomic_write_json(state_path, state)
                            executed_rclone_cmds.append(["zstd+copyto", str(dat_p), remote_zst])
                            done_msg = (
                                f"UPLOAD_ZST_DONE [{idx}/{len(dat_files)}] region={cfg.region.name} "
                                f"file={rel} elapsed_s={time.monotonic() - t_up:.1f}"
                            )
                            print(f"[stream-process] {done_msg}", flush=True)
                            _log_progress(done_msg)
                    _log_progress(
                        f"UPLOAD region={cfg.region.name} dest={dest} raw_bytes={n_bytes} compress={compress_upload}"
                    )

            elapsed = time.monotonic() - t0
            _mark_stage_completed(state, stage, region_names, elapsed)
            _atomic_write_json(state_path, state)
            executed_stages.append(stage)
            _log_progress(
                f"DONE stage={stage} elapsed_s={elapsed:.1f} removed_tifs={cleanup_counts.get(stage, 0)}"
            )

    return {
        "dry_run": False,
        "source_remote": remote_src,
        "scratch_raw_dir": str(scratch_dir),
        "regions": region_names,
        "executed_stages": executed_stages,
        "skipped_stages": skipped_stages,
        "rclone_commands": executed_rclone_cmds,
        "cleanup_counts": cleanup_counts,
        "state_path": str(state_path),
    }
