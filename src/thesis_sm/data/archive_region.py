"""Verified, self-describing Zstandard region archiver and restorer.

Uses Python 3.14 stdlib ``tarfile`` with ``w:zst`` / ``r:zst`` (``compression.zstd``)
so no external ``zstd`` binary is required. Never deletes source files automatically.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import tarfile
from pathlib import Path
from typing import Iterable, Literal, Sequence

from thesis_sm.config import PipelineConfig

ArchiveTier = Literal["training", "ground", "raw_satellite", "legacy_checkpoints"]
VALID_TIERS: tuple[ArchiveTier, ...] = (
    "training",
    "ground",
    "raw_satellite",
    "legacy_checkpoints",
)
DEFAULT_KEEP_CHECKPOINTS: tuple[str, ...] = ("P5_mega48_mrms_sar_swir_reg",)
_CHUNK_BYTES = 1024 * 1024


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def _iter_files(root: Path) -> list[Path]:
    """Return sorted regular files recursively under ``root`` if it exists."""
    if not root.exists():
        return []
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.is_file())


def _region_arcname(cfg: PipelineConfig, src: Path) -> str:
    """Compute portable archive member path for a file under ``cfg.region_dir``."""
    rel = src.relative_to(cfg.region_dir)
    return (Path(cfg.data_root.name) / cfg.region.name / rel).as_posix()


def _checkpoint_arcname(cfg: PipelineConfig, src: Path) -> str:
    """Compute portable archive member path for a file under ``cfg.checkpoints_root``."""
    rel = src.relative_to(cfg.checkpoints_root)
    return (Path(cfg.checkpoints_root.name) / rel).as_posix()


def _collect_training_entries(
    cfg: PipelineConfig,
    include_intermediates: bool,
) -> list[tuple[Path, str]]:
    """Collect ``training`` tier files: Compiled core, lst_recon_4a, and downscale/."""
    entries: list[tuple[Path, str]] = []
    compiled = cfg.compiled_dir

    core_names = [
        "metadata.json",
        "static_1km.npy",
        "spatial_folds.npy",
        "scalers_4a.json",
        "scalers_4b.json",
        "lst_recon_4a.dat",
    ]
    if include_intermediates:
        core_names.append("dynamic_base.dat")

    for name in core_names:
        p = compiled / name
        if p.is_file():
            entries.append((p, _region_arcname(cfg, p)))

    downscale = cfg.downscale_dir
    if downscale.is_dir():
        for p in sorted(downscale.iterdir()):
            if p.is_file():
                entries.append((p, _region_arcname(cfg, p)))

        extra_dir = downscale / "extra_features"
        if extra_dir.is_dir():
            if include_intermediates:
                for p in _iter_files(extra_dir):
                    entries.append((p, _region_arcname(cfg, p)))
            else:
                for group in ("mrms_precip", "s1_sar", "swir_flux"):
                    for p in _iter_files(extra_dir / group):
                        entries.append((p, _region_arcname(cfg, p)))

        if include_intermediates:
            for p in _iter_files(downscale / "proxies"):
                entries.append((p, _region_arcname(cfg, p)))

    return entries


def _collect_ground_entries(
    cfg: PipelineConfig,
    include_raw_stm: bool,
) -> list[tuple[Path, str]]:
    """Collect ``ground`` tier files: compiled ground Parquets and station metadata."""
    entries: list[tuple[Path, str]] = []
    ground_dir = cfg.ground_dir
    ismn_raw = cfg.ismn_raw_dir.resolve() if cfg.ismn_raw_dir.exists() else None

    for p in _iter_files(ground_dir):
        if not include_raw_stm:
            if ismn_raw is not None and ismn_raw in p.resolve().parents:
                continue
            if p.suffix.lower() == ".stm":
                continue
            if p.suffix.lower() not in {".parquet", ".csv", ".json"}:
                continue
        entries.append((p, _region_arcname(cfg, p)))

    obs_pq = cfg.downscale_dir / "ground_station_obs.parquet"
    if obs_pq.is_file():
        entries.append((obs_pq, _region_arcname(cfg, obs_pq)))

    return entries


def _collect_raw_satellite_entries(
    cfg: PipelineConfig,
    include_intermediates: bool,
) -> list[tuple[Path, str]]:
    """Collect ``raw_satellite`` tier files: Satellite/Raw, Manifests, and MRMS."""
    entries: list[tuple[Path, str]] = []

    for p in _iter_files(cfg.raw_sat_dir):
        entries.append((p, _region_arcname(cfg, p)))

    alt_manifests = cfg.region_dir / "Satellite" / "Manifests"
    if alt_manifests.is_dir():
        for p in _iter_files(alt_manifests):
            entries.append((p, _region_arcname(cfg, p)))

    if include_intermediates:
        for p in _iter_files(cfg.proc_sat_dir):
            entries.append((p, _region_arcname(cfg, p)))
    else:
        for p in _iter_files(cfg.proc_sat_dir / "MRMS"):
            entries.append((p, _region_arcname(cfg, p)))

    return entries


def _collect_legacy_checkpoint_entries(
    cfg: PipelineConfig,
    keep_checkpoints: Sequence[str],
) -> list[tuple[Path, str]]:
    """Collect non-champion checkpoints under ``cfg.checkpoints_root``."""
    entries: list[tuple[Path, str]] = []
    ckpt_root = cfg.checkpoints_root
    if not ckpt_root.is_dir():
        return entries

    keep_set = set(keep_checkpoints)
    for child in sorted(ckpt_root.iterdir()):
        if child.is_dir() and child.name in keep_set:
            continue
        for p in _iter_files(child):
            entries.append((p, _checkpoint_arcname(cfg, p)))
    return entries


def _dedupe_entries(entries: Iterable[tuple[Path, str]]) -> list[tuple[Path, str]]:
    """Deduplicate collected ``(src_path, arcname)`` pairs preserving order."""
    seen: set[str] = set()
    unique: list[tuple[Path, str]] = []
    for src, arcname in entries:
        if arcname not in seen:
            seen.add(arcname)
            unique.append((src, arcname))
    return unique


def collect_tier_entries(
    cfg: PipelineConfig,
    tier: ArchiveTier,
    *,
    include_intermediates: bool = False,
    include_raw_stm: bool = False,
    keep_checkpoints: Sequence[str] = DEFAULT_KEEP_CHECKPOINTS,
) -> list[tuple[Path, str]]:
    """Collect ``(source_path, arcname)`` entries for a single archive tier."""
    if tier == "training":
        raw = _collect_training_entries(cfg, include_intermediates=include_intermediates)
    elif tier == "ground":
        raw = _collect_ground_entries(cfg, include_raw_stm=include_raw_stm)
    elif tier == "raw_satellite":
        raw = _collect_raw_satellite_entries(cfg, include_intermediates=include_intermediates)
    elif tier == "legacy_checkpoints":
        raw = _collect_legacy_checkpoint_entries(cfg, keep_checkpoints=keep_checkpoints)
    else:
        raise ValueError(f"Unsupported archive tier: {tier!r}. Expected one of {VALID_TIERS}.")
    return _dedupe_entries(raw)


def _bundle_filename(region_name: str, tier: ArchiveTier) -> str:
    """Return canonical ``.tar.zst`` filename for ``(region_name, tier)``."""
    suffix = {
        "training": "training_master.tar.zst",
        "ground": "ground_master.tar.zst",
        "raw_satellite": "raw_satellite_master.tar.zst",
        "legacy_checkpoints": "legacy_checkpoints.tar.zst",
    }[tier]
    return f"{region_name}_{suffix}"


def _verify_zst_stream(bundle_path: Path, expected_count: int) -> None:
    """Stream-verify every member of a ``.tar.zst`` archive without retaining data."""
    count = 0
    with tarfile.open(bundle_path, "r:zst") as tf:
        for member in tf:
            count += 1
            if member.isfile():
                fh = tf.extractfile(member)
                if fh is None:
                    raise RuntimeError(f"Failed to open member {member.name!r} in {bundle_path}")
                with fh:
                    while fh.read(_CHUNK_BYTES):
                        pass
    if count != expected_count:
        raise RuntimeError(
            f"Stream verification member count mismatch for {bundle_path}: "
            f"expected {expected_count}, got {count}"
        )


def _load_or_init_manifest(manifest_path: Path, region_name: str) -> dict:
    """Load an existing manifest if present, otherwise initialize a new one."""
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "bundles" in data:
            return data
    return {
        "schema_version": 1,
        "region": region_name,
        "bundles": {},
    }


def archive_region(
    cfg: PipelineConfig,
    out_dir: Path,
    tiers: Sequence[ArchiveTier] = ("training", "ground", "raw_satellite"),
    *,
    level: int = 6,
    include_intermediates: bool = False,
    include_raw_stm: bool = False,
    keep_checkpoints: Sequence[str] = DEFAULT_KEEP_CHECKPOINTS,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict:
    """Pack selected region tiers into verified ``.tar.zst`` master bundles.

    Writes atomically via ``.tmp`` files, runs a full zstd stream verification
    pass, and records SHA-256 + member counts in ``out_dir / "manifest.json"``.
    Never deletes source files.
    """
    out_dir = Path(out_dir)
    if not (1 <= int(level) <= 22):
        raise ValueError(f"Zstd level must be in [1, 22], got {level}")

    plan: list[tuple[ArchiveTier, str, list[tuple[Path, str]]]] = []
    for tier in tiers:
        if tier not in VALID_TIERS:
            raise ValueError(f"Unsupported archive tier: {tier!r}. Expected one of {VALID_TIERS}.")
        entries = collect_tier_entries(
            cfg,
            tier,
            include_intermediates=include_intermediates,
            include_raw_stm=include_raw_stm,
            keep_checkpoints=keep_checkpoints,
        )
        plan.append((tier, _bundle_filename(cfg.region.name, tier), entries))

    summary_bundles: dict[str, dict] = {}
    if dry_run:
        for tier, filename, entries in plan:
            uncompressed = sum(src.stat().st_size for src, _ in entries)
            summary_bundles[filename] = {
                "tier": tier,
                "region": cfg.region.name,
                "member_count": len(entries),
                "uncompressed_bytes": uncompressed,
                "bundle_path": str(out_dir / filename),
                "dry_run": True,
            }
        return {
            "region": cfg.region.name,
            "dry_run": True,
            "out_dir": str(out_dir),
            "bundles": summary_bundles,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = _load_or_init_manifest(manifest_path, cfg.region.name)

    for tier, filename, entries in plan:
        if not entries:
            continue
        bundle_path = out_dir / filename
        if bundle_path.exists() and not overwrite:
            raise FileExistsError(
                f"Archive bundle already exists: {bundle_path}. Pass overwrite=True to replace."
            )

        tmp_path = out_dir / f".{filename}.tmp"
        if tmp_path.exists():
            tmp_path.unlink()

        uncompressed_bytes = 0
        try:
            with tarfile.open(tmp_path, "w:zst", level=int(level)) as tf:
                for src, arcname in entries:
                    uncompressed_bytes += src.stat().st_size
                    tf.add(src, arcname=arcname, recursive=False)
            os.replace(tmp_path, bundle_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

        _verify_zst_stream(bundle_path, expected_count=len(entries))
        sha256 = _sha256_file(bundle_path)
        size_bytes = bundle_path.stat().st_size

        entry_meta = {
            "tier": tier,
            "region": cfg.region.name,
            "filename": filename,
            "sha256": sha256,
            "size_bytes": size_bytes,
            "uncompressed_bytes": uncompressed_bytes,
            "member_count": len(entries),
            "zstd_level": int(level),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "verified": True,
        }
        manifest["bundles"][filename] = entry_meta
        summary_bundles[filename] = entry_meta

    manifest["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    tmp_manifest = out_dir / ".manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    return {
        "region": cfg.region.name,
        "dry_run": False,
        "out_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "bundles": summary_bundles,
    }


def _validate_tar_members(members: Sequence[tarfile.TarInfo]) -> None:
    """Reject any tar member with absolute or parent-traversal paths."""
    for m in members:
        p = Path(m.name)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Unsafe archive member path rejected: {m.name!r}")


def restore_region(
    archive_dir: Path,
    target_root: Path,
    tiers: Sequence[ArchiveTier] = ("training",),
    *,
    region_name: str | None = None,
) -> dict:
    """Verify SHA-256 from ``manifest.json`` and extract selected tiers into ``target_root``."""
    archive_dir = Path(archive_dir)
    target_root = Path(target_root)
    manifest_path = archive_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Archive manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bundles: dict[str, dict] = manifest.get("bundles", {})
    if not bundles:
        raise ValueError(f"Archive manifest contains no bundles: {manifest_path}")

    restored: dict[str, dict] = {}
    target_root.mkdir(parents=True, exist_ok=True)

    for tier in tiers:
        if tier not in VALID_TIERS:
            raise ValueError(f"Unsupported archive tier: {tier!r}. Expected one of {VALID_TIERS}.")

        matches = [
            (fname, meta)
            for fname, meta in bundles.items()
            if meta.get("tier") == tier
            and (region_name is None or meta.get("region") == region_name)
        ]
        if not matches:
            raise FileNotFoundError(
                f"No bundle found in {manifest_path} for tier={tier!r}"
                + (f" and region={region_name!r}" if region_name else "")
            )
        if len(matches) > 1:
            raise ValueError(
                f"Multiple bundles match tier={tier!r} in {manifest_path}; specify region_name."
            )

        filename, meta = matches[0]
        bundle_path = archive_dir / filename
        if not bundle_path.is_file():
            raise FileNotFoundError(f"Archive bundle file missing: {bundle_path}")

        actual_sha = _sha256_file(bundle_path)
        expected_sha = meta.get("sha256")
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 verification failed for {bundle_path}: "
                f"expected {expected_sha}, got {actual_sha}"
            )

        with tarfile.open(bundle_path, "r:zst") as tf:
            members = tf.getmembers()
            _validate_tar_members(members)
            if "member_count" in meta and len(members) != int(meta["member_count"]):
                raise ValueError(
                    f"Member count mismatch for {bundle_path}: "
                    f"expected {meta['member_count']}, got {len(members)}"
                )
            tf.extractall(path=target_root, members=members, filter="data")

        restored[filename] = {
            "tier": tier,
            "region": meta.get("region"),
            "sha256": actual_sha,
            "member_count": len(members),
            "target_root": str(target_root),
        }

    return {
        "archive_dir": str(archive_dir),
        "target_root": str(target_root),
        "restored": restored,
    }
