"""Thread-safe shared memmap Dataset, ThreadPoolExecutor batch streamer, and year-stratified sampler."""

from __future__ import annotations

import gc
import json
import mmap
import os
import queue
import threading
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from thesis_sm.io_utils import apply_skew_transform, open_dynamic_base_memmap, open_lst_4a_memmap
from thesis_sm.modeling.pixel_climatology import (
    PIXEL_Z_CHANNELS,
    default_pixel_clim_path,
    load_pixel_climatology,
)
from thesis_sm.modeling.pixelz_lgbm import FORCING_CHANNELS, FORCING_LOG1P_SET
from thesis_sm.modeling.runtime import get_available_ram_gb
from thesis_sm.modeling.sensor_groups import (
    build_profile_table,
    encode_obs_profiles,
    normalize_spca_mode,
)

_SHARED_RAM_LOCK = threading.Lock()
_SHARED_RAM_CACHE: dict[tuple[str, tuple[int, ...], str, int, int], np.ndarray] = {}
_SHARED_EVAL_PIN_KEY: tuple[int, int, int, int, str, bool] | None = None
_SHARED_EVAL_PIN_SLOTS: list[dict[str, Any]] | None = None


def clear_shared_ram_cache() -> None:
    """Release all process-level shared read-only RAM arrays and reusable pinned eval slots."""
    global _SHARED_EVAL_PIN_KEY, _SHARED_EVAL_PIN_SLOTS
    with _SHARED_RAM_LOCK:
        _SHARED_RAM_CACHE.clear()
        _SHARED_EVAL_PIN_KEY = None
        _SHARED_EVAL_PIN_SLOTS = None
    gc.collect()


def _get_shared_eval_pin_slots(
    bs: int,
    n_raw: int,
    h: int,
    w: int,
    raw_dtype: torch.dtype,
    use_pin: bool,
    n_slots: int = 2,
) -> list[dict[str, Any]]:
    """Reuse page-locked full-grid eval buffers across folds to avoid repeated cudaHostAlloc pauses."""
    global _SHARED_EVAL_PIN_KEY, _SHARED_EVAL_PIN_SLOTS
    key = (int(bs), int(n_raw), int(h), int(w), str(raw_dtype), bool(use_pin))
    with _SHARED_RAM_LOCK:
        if _SHARED_EVAL_PIN_KEY == key and _SHARED_EVAL_PIN_SLOTS is not None:
            return _SHARED_EVAL_PIN_SLOTS
        # Release previous shape's pinned buffers before allocating new ones
        _SHARED_EVAL_PIN_SLOTS = None
        _SHARED_EVAL_PIN_KEY = None
        slots: list[dict[str, Any]] = []
        for _ in range(n_slots):
            raw_buf = torch.empty((bs, 1, n_raw, h, w), dtype=raw_dtype, pin_memory=use_pin)
            slots.append(
                {
                    "raw": raw_buf,
                    "raw_np": raw_buf.numpy(),
                    "event": torch.cuda.Event() if use_pin else None,
                }
            )
        _SHARED_EVAL_PIN_KEY = key
        _SHARED_EVAL_PIN_SLOTS = slots
        return slots


def load_ram_resident_memmap(
    path: Path,
    shape: tuple[int, ...],
    dtype: Any = np.float16,
    min_headroom_gb: float = 4.0,
) -> np.ndarray | np.memmap:
    """Load a read-only `.dat` array into process-shared RAM once, falling back to memmap if RAM is tight."""
    resolved = path.resolve()
    st = resolved.stat()
    dt = np.dtype(dtype)
    key = (str(resolved), tuple(int(s) for s in shape), dt.str, int(st.st_mtime_ns), int(st.st_size))
    with _SHARED_RAM_LOCK:
        cached = _SHARED_RAM_CACHE.get(key)
        if cached is not None:
            return cached
        need_gb = float(st.st_size) / (1024.0 ** 3)
        avail_gb = get_available_ram_gb()
        if avail_gb - need_gb < float(min_headroom_gb):
            return np.memmap(resolved, dtype=dt, mode="r", shape=shape)
        mm = np.memmap(resolved, dtype=dt, mode="r", shape=shape)
        arr = np.asarray(mm, dtype=dt).copy()
        del mm
        arr.flags.writeable = False
        _SHARED_RAM_CACHE[key] = arr
        return arr


def _madvise_memmap_range(mm: np.memmap | None, d0: int, d1: int, advice: int) -> None:
    """Advise the OS kernel on a `[d0, d1)` day slice of a read-only memmap (best-effort no-op elsewhere)."""
    if mm is None or d1 <= d0 or not hasattr(mmap, "MADV_DONTNEED"):
        return
    raw_mmap = getattr(mm, "_mmap", None)
    if raw_mmap is None or not hasattr(raw_mmap, "madvise"):
        return
    try:
        page_sz = int(os.sysconf("SC_PAGE_SIZE"))
        row_bytes = int(mm.strides[0])
        byte_start = int(d0) * row_bytes
        byte_end = int(d1) * row_bytes
        aligned_start = (byte_start // page_sz) * page_sz
        aligned_len = byte_end - aligned_start
        if aligned_len > 0:
            raw_mmap.madvise(advice, aligned_start, aligned_len)
    except (OSError, ValueError, AttributeError):
        pass


def find_active_station_days(
    ground_mm: np.memmap | np.ndarray,
    spatial_mask: np.ndarray,
) -> np.ndarray:
    """Return sorted day indices containing at least one finite ground target inside `spatial_mask`."""
    rr, cc = np.where(np.asarray(spatial_mask, dtype=bool))
    if rr.size == 0:
        return np.empty(0, dtype=np.int32)
    sub = np.asarray(ground_mm[:, rr, cc])
    has_obs = np.any(np.isfinite(sub), axis=1)
    return np.where(has_obs)[0].astype(np.int32)


class YearStratifiedDaySampler:
    """Sample training days with equal expected representation per calendar year (without replacement per epoch)."""

    def __init__(
        self,
        dates: Sequence[str],
        eligible_days: np.ndarray | Sequence[int],
        samples_per_epoch: int | None = None,
        seed: int = 42,
    ) -> None:
        self.eligible_days = np.asarray(eligible_days, dtype=np.int32)
        self.seed = int(seed)
        years = np.array([int(str(dates[int(d)])[:4]) for d in self.eligible_days], dtype=np.int32)
        self.year_buckets: dict[int, np.ndarray] = {}
        for y in np.unique(years):
            self.year_buckets[int(y)] = self.eligible_days[years == y]
        self.years: list[int] = sorted(self.year_buckets.keys())
        self.samples_per_epoch = int(samples_per_epoch) if samples_per_epoch is not None else int(len(self.eligible_days))

    def sample_epoch(self, epoch: int) -> np.ndarray:
        """Return deterministically shuffled, year-balanced day indices for `epoch`."""
        if not self.years or self.samples_per_epoch <= 0:
            return np.empty(0, dtype=np.int32)
        rng = np.random.default_rng(self.seed + 1009 * int(epoch))
        n_years = len(self.years)
        base = self.samples_per_epoch // n_years
        rem = self.samples_per_epoch % n_years
        year_order = rng.permutation(self.years)

        chosen: list[np.ndarray] = []
        for idx, y in enumerate(year_order):
            pool = self.year_buckets[int(y)]
            target_n = base + (1 if idx < rem else 0)
            if target_n <= 0:
                continue
            if target_n <= len(pool):
                take = rng.choice(pool, size=target_n, replace=False)
            else:
                # Exhaust full bucket without replacement, then sample remainder with replacement.
                full = rng.permutation(pool)
                extra = rng.choice(pool, size=target_n - len(pool), replace=True)
                take = np.concatenate([full, extra])
            chosen.append(take.astype(np.int32))

        combined = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int32)
        return rng.permutation(combined).astype(np.int32)


def _collate_items(items: list[Any]) -> Any:
    first = items[0]
    if isinstance(first, dict):
        return {k: torch.stack([it[k] for it in items], dim=0) for k in first}
    if isinstance(first, tuple):
        return tuple(torch.stack(z, dim=0) for z in zip(*items))
    return torch.stack(items, dim=0)


def threaded_batches(
    dataset: Any,
    indices: Iterable[int] | np.ndarray,
    batch_size: int,
    workers: int = 3,
    prefetch: int = 4,
    drop_last: bool = False,
) -> Iterator[Any]:
    """Stream collated batches via `ThreadPoolExecutor` (`num_workers=0`, Python 3.14 safe)."""
    idx_arr = np.asarray(list(indices) if not isinstance(indices, np.ndarray) else indices, dtype=np.int64)
    if idx_arr.size == 0:
        return
    chunks = [idx_arr[i : i + batch_size] for i in range(0, len(idx_arr), batch_size)]
    if drop_last and chunks and len(chunks[-1]) < batch_size:
        chunks = chunks[:-1]
    if not chunks:
        return

    def _build(chunk: np.ndarray) -> Any:
        return _collate_items([dataset[int(i)] for i in chunk])

    it = iter(chunks)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        q: deque[Any] = deque()
        for _ in range(max(1, int(prefetch))):
            chunk = next(it, None)
            if chunk is None:
                break
            q.append(pool.submit(_build, chunk))
        while q:
            fut = q.popleft()
            nxt = next(it, None)
            if nxt is not None:
                q.append(pool.submit(_build, nxt))
            yield fut.result()


class DownscaleDataset:
    """Thread-safe read-only memmap dataset over the 30-band downscale v2 contract."""

    def __init__(
        self,
        compiled_dir: str | Path,
        downscale_dir: str | Path,
        val_fold: int,
        stage: str = "stage2",
        allowed_folds: Sequence[int] | None = None,
        proxy_path: str | Path | None = None,
        proxy_dtype: str = "float32",
        smap_dropout_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        if stage not in ("inputs", "stage1", "stage2"):
            raise ValueError(f"Unsupported stage {stage!r}; expected 'inputs', 'stage1', or 'stage2'")
        if not (0.0 <= smap_dropout_prob <= 1.0):
            raise ValueError(f"smap_dropout_prob must be in [0, 1], got {smap_dropout_prob}")

        self.compiled_dir = Path(compiled_dir)
        self.downscale_dir = Path(downscale_dir)
        self.val_fold = int(val_fold)
        self.stage = stage
        self.smap_dropout_prob = float(smap_dropout_prob)
        self._rng = np.random.default_rng(int(seed) + 7919 * self.val_fold)
        self._rng_lock = threading.Lock()

        with (self.compiled_dir / "metadata.json").open("r", encoding="utf-8") as f:
            self.base_meta = json.load(f)
        with (self.downscale_dir / "metadata.json").open("r", encoding="utf-8") as f:
            self.ds_meta = json.load(f)
        with (self.downscale_dir / "scalers.json").open("r", encoding="utf-8") as f:
            scalers_all = json.load(f)

        fold_key = f"fold_{self.val_fold}"
        if fold_key not in scalers_all:
            raise KeyError(f"Missing {fold_key!r} in {self.downscale_dir / 'scalers.json'}")
        self.fold_scalers: dict[str, dict[str, float]] = scalers_all[fold_key]

        self.n_days = int(self.ds_meta["n_days"])
        self.grid_shape = (int(self.ds_meta["grid_shape"][0]), int(self.ds_meta["grid_shape"][1]))
        self.dates: list[str] = list(self.base_meta["dates"])

        self.dyn_base_names: list[str] = list(self.base_meta["dynamic_base_names"])
        self.lst_base_names: list[str] = list(self.base_meta["lst_recon_4a_names"])
        self.static_base_names: list[str] = list(self.base_meta["static_names"])

        self.dyn_channels: list[str] = list(self.ds_meta["dynamic_channels"])
        self.lst_channels: list[str] = list(self.ds_meta["lst_channels"])
        self.static_channels: list[str] = list(self.ds_meta["static_channels"])
        self.channel_names: list[str] = self.dyn_channels + self.lst_channels + self.static_channels

        self.log1p_set = set(self.ds_meta.get("log1p_channels", []))
        self.log_static_set = set(self.ds_meta.get("log_static_channels", []))
        self.dsmap_day0_fill = float(self.ds_meta.get("dSMAP_1d_day0_fill", 0.0))

        self.dyn_indices = [self.dyn_base_names.index(n) for n in self.dyn_channels]
        self.lst_indices = [self.lst_base_names.index(n) for n in self.lst_channels]
        self.static_indices = [self.static_base_names.index(n) for n in self.static_channels]

        self.sm_surface_base_idx = self.dyn_base_names.index("sm_surface")
        self.sm_surface_out_idx = self.channel_names.index("sm_surface")
        self.dsmap_out_idx = self.channel_names.index("dSMAP_1d") if "dSMAP_1d" in self.channel_names else None
        self.dsmap_local_pos = self.dyn_channels.index("dSMAP_1d") if "dSMAP_1d" in self.dyn_channels else None

        self.valid_land_mask = np.load(self.downscale_dir / "valid_land_mask.npy").astype(bool)
        self.spatial_folds = np.load(self.compiled_dir / "spatial_folds.npy").astype(np.int8)

        n_folds_total = len(scalers_all)
        if allowed_folds is None:
            self.allowed_folds = tuple(f for f in range(n_folds_total) if f != self.val_fold)
        else:
            self.allowed_folds = tuple(int(f) for f in allowed_folds)
        self.fold_mask = self.valid_land_mask & np.isin(self.spatial_folds, self.allowed_folds)

        static_all = np.load(self.compiled_dir / "static_1km.npy").astype(np.float32)
        theta_sat_idx = self.static_base_names.index("theta_sat")
        self.theta_sat = np.where(self.valid_land_mask, static_all[theta_sat_idx], 0.0).astype(np.float32)

        # Precompute standardized static channels once in memory (~1.5 MB).
        h, w = self.grid_shape
        static_norm = np.zeros((len(self.static_channels), h, w), dtype=np.float32)
        for out_i, (b_idx, name) in enumerate(zip(self.static_indices, self.static_channels)):
            arr = static_all[b_idx].astype(np.float32, copy=False)
            arr = apply_skew_transform(arr, name, set(), self.log_static_set)
            sc = self.fold_scalers[name]
            normed = (arr - float(sc["mean"])) / float(sc["std"])
            static_norm[out_i] = np.where(self.valid_land_mask & np.isfinite(normed), normed, 0.0).astype(np.float32)

        self.static_norm = static_norm

        self._dyn_stats = [
            (name, float(self.fold_scalers[name]["mean"]), float(self.fold_scalers[name]["std"]))
            for name in self.dyn_channels
        ]
        self._lst_stats = [
            (name, float(self.fold_scalers[name]["mean"]), float(self.fold_scalers[name]["std"]))
            for name in self.lst_channels
        ]

        self.dyn_mm = open_dynamic_base_memmap(self.compiled_dir, self.base_meta, mode="r")
        self.lst_mm = open_lst_4a_memmap(self.compiled_dir, self.base_meta, mode="r")

        self.ground_mm: np.memmap | None = None
        self.proxy_mm: np.memmap | None = None
        if self.stage == "stage2":
            self.ground_mm = np.memmap(
                self.downscale_dir / "ground_train.dat",
                dtype=np.float32,
                mode="r",
                shape=(self.n_days, h, w),
            )
        elif self.stage == "stage1":
            if proxy_path is None:
                raise ValueError("proxy_path is required when stage='stage1'")
            np_dt = np.float16 if proxy_dtype == "float16" else np.float32
            self.proxy_mm = np.memmap(
                Path(proxy_path),
                dtype=np_dt,
                mode="r",
                shape=(self.n_days, h, w),
            )

        self._land_mask_t = torch.from_numpy(self.valid_land_mask[None, :, :].copy())
        self._fold_mask_t = torch.from_numpy(self.fold_mask[None, :, :].copy())
        self._theta_sat_t = torch.from_numpy(self.theta_sat[None, :, :].copy())

    def __len__(self) -> int:
        return self.n_days

    def active_station_days(self) -> np.ndarray:
        """Return day indices having >= 1 valid ground observation inside `self.fold_mask`."""
        if self.ground_mm is None:
            raise RuntimeError("active_station_days() is only available when stage='stage2'")
        return find_active_station_days(self.ground_mm, self.fold_mask)

    def __getitem__(self, day_idx: int) -> dict[str, torch.Tensor]:
        t = int(day_idx)
        h, w = self.grid_shape
        n_dyn = len(self.dyn_channels)
        n_lst = len(self.lst_channels)
        n_static = len(self.static_channels)
        x = np.zeros((n_dyn + n_lst + n_static, h, w), dtype=np.float32)

        dyn_raw = np.asarray(self.dyn_mm[t, self.dyn_indices, :, :], dtype=np.float32)
        if t == 0 and self.dsmap_local_pos is not None:
            ds_slice = dyn_raw[self.dsmap_local_pos]
            dyn_raw[self.dsmap_local_pos] = np.where(np.isfinite(ds_slice), ds_slice, self.dsmap_day0_fill)

        for i, (name, mean, std) in enumerate(self._dyn_stats):
            arr = apply_skew_transform(dyn_raw[i], name, self.log1p_set, set())
            normed = (arr - mean) / std
            x[i] = np.where(self.valid_land_mask & np.isfinite(normed), normed, 0.0)

        lst_raw = np.asarray(self.lst_mm[t, self.lst_indices, :, :], dtype=np.float32)
        for j, (name, mean, std) in enumerate(self._lst_stats):
            arr = lst_raw[j]
            normed = arr if name == "lst_imputed_mask" else (arr - mean) / std
            x[n_dyn + j] = np.where(self.valid_land_mask & np.isfinite(normed), normed, 0.0)

        x[n_dyn + n_lst :] = self.static_norm

        if self.smap_dropout_prob > 0.0:
            with self._rng_lock:
                do_drop = self._rng.random() < self.smap_dropout_prob
            if do_drop:
                x[self.sm_surface_out_idx] = 0.0
                if self.dsmap_out_idx is not None:
                    x[self.dsmap_out_idx] = 0.0

        sm_raw = np.asarray(self.dyn_mm[t, self.sm_surface_base_idx, :, :], dtype=np.float32)
        sm_clean = np.where(self.valid_land_mask & np.isfinite(sm_raw), sm_raw, 0.0).astype(np.float32)

        sample: dict[str, torch.Tensor] = {
            "day_idx": torch.tensor(t, dtype=torch.int64),
            "x": torch.from_numpy(x),
            "sm_surface": torch.from_numpy(sm_clean[None, :, :]),
            "theta_sat": self._theta_sat_t,
            "land_mask": self._land_mask_t,
            "fold_mask": self._fold_mask_t,
        }

        if self.stage == "stage1" and self.proxy_mm is not None:
            delta_raw = np.asarray(self.proxy_mm[t], dtype=np.float32)
            t_mask = self.fold_mask & np.isfinite(delta_raw)
            t_clean = np.where(t_mask, delta_raw, 0.0).astype(np.float32)
            sample["target_delta"] = torch.from_numpy(t_clean[None, :, :])
            sample["target_mask"] = torch.from_numpy(t_mask[None, :, :])
        elif self.stage == "stage2" and self.ground_mm is not None:
            y_raw = np.asarray(self.ground_mm[t], dtype=np.float32)
            s_mask = self.fold_mask & np.isfinite(y_raw)
            y_clean = np.where(s_mask, y_raw, 0.0).astype(np.float32)
            sample["y_ground"] = torch.from_numpy(y_clean[None, :, :])
            sample["station_mask"] = torch.from_numpy(s_mask[None, :, :])

        return sample


class GPUInputPreprocessor:
    """Perform log1p, fold-strict standardization, masking, and channel stacking on GPU."""

    def __init__(self, ds: DownscaleDataset, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.stage = ds.stage
        h, w = ds.grid_shape

        self.sm_local_pos = ds.dyn_channels.index("sm_surface")
        self._zero_scalar = torch.zeros((), dtype=torch.float32, device=self.device)
        self.valid_land_mask = torch.from_numpy(ds.valid_land_mask.copy()).view(1, 1, h, w).to(device=self.device)
        self.fold_mask = torch.from_numpy(ds.fold_mask.copy()).view(1, 1, h, w).to(device=self.device)
        self.static_norm = torch.from_numpy(ds.static_norm.copy()).unsqueeze(0).to(device=self.device)

        dyn_means = [float(m) for _, m, _ in ds._dyn_stats]
        dyn_inv_stds = [1.0 / float(s) for _, _, s in ds._dyn_stats]
        dyn_log1p = [name in ds.log1p_set for name, _, _ in ds._dyn_stats]
        self.dyn_mean = torch.tensor(dyn_means, dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
        self.dyn_inv_std = torch.tensor(dyn_inv_stds, dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
        self.dyn_log1p_mask = torch.tensor(dyn_log1p, dtype=torch.bool, device=self.device).view(1, -1, 1, 1)

        lst_means = [float(m) for _, m, _ in ds._lst_stats]
        lst_inv_stds = [1.0 / float(s) for _, _, s in ds._lst_stats]
        lst_norm_flags = [name != "lst_imputed_mask" for name, _, _ in ds._lst_stats]
        self.lst_mean = torch.tensor(lst_means, dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
        self.lst_inv_std = torch.tensor(lst_inv_stds, dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
        self.lst_norm_mask = torch.tensor(lst_norm_flags, dtype=torch.bool, device=self.device).view(1, -1, 1, 1)

    @torch.no_grad()
    def transform(
        self,
        dyn_raw: torch.Tensor,
        lst_raw: torch.Tensor,
        target_raw: torch.Tensor | None = None,
        use_channels_last: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Transfer raw CPU tensors asynchronously to `self.device` and build normalized model inputs."""
        non_blocking = self.device.type == "cuda"
        dyn_gpu = dyn_raw.to(device=self.device, non_blocking=non_blocking)
        lst_gpu = lst_raw.to(device=self.device, non_blocking=non_blocking)

        sm_slice = dyn_gpu[:, self.sm_local_pos : self.sm_local_pos + 1]
        sm_surface = torch.where(self.valid_land_mask & torch.isfinite(sm_slice), sm_slice, self._zero_scalar)

        dyn_finite = torch.isfinite(dyn_gpu)
        dyn_pos = torch.where(self.dyn_log1p_mask, torch.log1p(torch.clamp(dyn_gpu, min=0.0)), dyn_gpu)
        dyn_norm = (dyn_pos - self.dyn_mean) * self.dyn_inv_std
        dyn_norm = torch.where(self.valid_land_mask & dyn_finite & torch.isfinite(dyn_norm), dyn_norm, self._zero_scalar)

        lst_finite = torch.isfinite(lst_gpu)
        lst_scaled = (lst_gpu - self.lst_mean) * self.lst_inv_std
        lst_norm = torch.where(self.lst_norm_mask, lst_scaled, lst_gpu)
        lst_norm = torch.where(self.valid_land_mask & lst_finite & torch.isfinite(lst_norm), lst_norm, self._zero_scalar)

        b = int(dyn_gpu.shape[0])
        x = torch.cat([dyn_norm, lst_norm, self.static_norm.expand(b, -1, -1, -1)], dim=1)
        if use_channels_last and x.ndim == 4:
            x = x.contiguous(memory_format=torch.channels_last)

        out: dict[str, torch.Tensor] = {
            "x": x,
            "sm_surface": sm_surface,
        }
        if target_raw is not None:
            t_gpu = target_raw.to(device=self.device, non_blocking=non_blocking)
            t_mask = self.fold_mask & torch.isfinite(t_gpu)
            t_clean = torch.where(t_mask, t_gpu, self._zero_scalar)
            if self.stage == "stage2":
                out["y_ground"] = t_clean
                out["station_mask"] = t_mask
            else:
                out["target_delta"] = t_clean
                out["target_mask"] = t_mask
        return out


def _contiguous_runs(indices: Sequence[int]) -> list[tuple[int, int, int, int]]:
    """Group channel index list into contiguous `(dst_start, dst_end, src_start, src_end)` slice runs."""
    idx_list = [int(i) for i in indices]
    if not idx_list:
        return []
    runs: list[tuple[int, int, int, int]] = []
    dst_start = 0
    src_start = idx_list[0]
    prev_src = idx_list[0]
    for pos in range(1, len(idx_list)):
        cur_src = idx_list[pos]
        if cur_src == prev_src + 1:
            prev_src = cur_src
        else:
            runs.append((dst_start, pos, src_start, prev_src + 1))
            dst_start = pos
            src_start = cur_src
            prev_src = cur_src
    runs.append((dst_start, len(idx_list), src_start, prev_src + 1))
    return runs


@dataclass
class _RawBufferSlot:
    dyn: torch.Tensor
    lst: torch.Tensor
    target: torch.Tensor | None
    dyn_np: np.ndarray
    lst_np: np.ndarray
    target_np: np.ndarray | None
    cuda_event: Any = None


class RawBatchStreamer:
    """Reusable pinned-memory ring buffer & thread pool for multi-epoch `DownscaleDataset` streaming."""

    def __init__(
        self,
        ds: DownscaleDataset,
        batch_size: int,
        workers: int = 6,
        prefetch: int = 8,
        pin_memory: bool = False,
    ) -> None:
        self.ds = ds
        self.batch_size = max(1, int(batch_size))
        self.workers = max(1, int(workers))
        self.prefetch = max(1, int(prefetch))
        self.use_pin = bool(pin_memory and torch.cuda.is_available())

        h, w = ds.grid_shape
        n_dyn = len(ds.dyn_indices)
        n_lst = len(ds.lst_indices)
        self.dyn_runs = _contiguous_runs(ds.dyn_indices)
        self.lst_runs = _contiguous_runs(ds.lst_indices)
        self.target_mm = ds.proxy_mm if ds.stage == "stage1" else (ds.ground_mm if ds.stage == "stage2" else None)
        self.dsmap_pos = ds.dsmap_local_pos
        self.dsmap_fill = ds.dsmap_day0_fill

        ring_size = self.prefetch + 2
        self._free_q: queue.Queue[_RawBufferSlot] = queue.Queue()
        for _ in range(ring_size):
            dyn_t = torch.empty((self.batch_size, n_dyn, h, w), dtype=torch.float32, pin_memory=self.use_pin)
            lst_t = torch.empty((self.batch_size, n_lst, h, w), dtype=torch.float32, pin_memory=self.use_pin)
            tgt_t = (
                torch.empty((self.batch_size, 1, h, w), dtype=torch.float32, pin_memory=self.use_pin)
                if self.target_mm is not None
                else None
            )
            evt = torch.cuda.Event() if self.use_pin else None
            self._free_q.put(
                _RawBufferSlot(
                    dyn=dyn_t,
                    lst=lst_t,
                    target=tgt_t,
                    dyn_np=dyn_t.numpy(),
                    lst_np=lst_t.numpy(),
                    target_np=tgt_t.numpy() if tgt_t is not None else None,
                    cuda_event=evt,
                )
            )
        self._pool: ThreadPoolExecutor | None = None

    def __enter__(self) -> "RawBatchStreamer":
        self._pool = ThreadPoolExecutor(max_workers=self.workers)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        return False

    def _fill_slot(
        self,
        slot: _RawBufferSlot,
        chunk: np.ndarray,
        pad_to_batch_size: bool,
    ) -> tuple[_RawBufferSlot, np.ndarray, int]:
        if slot.cuda_event is not None:
            slot.cuda_event.synchronize()
        actual_b = int(len(chunk))
        for i, day_val in enumerate(chunk):
            t = int(day_val)
            for ds0, ds1, ss0, ss1 in self.dyn_runs:
                slot.dyn_np[i, ds0:ds1] = self.ds.dyn_mm[t, ss0:ss1]
            if t == 0 and self.dsmap_pos is not None:
                ds_slice = slot.dyn_np[i, self.dsmap_pos]
                slot.dyn_np[i, self.dsmap_pos] = np.where(np.isfinite(ds_slice), ds_slice, self.dsmap_fill)
            for ds0, ds1, ss0, ss1 in self.lst_runs:
                slot.lst_np[i, ds0:ds1] = self.ds.lst_mm[t, ss0:ss1]
            if slot.target_np is not None and self.target_mm is not None:
                slot.target_np[i, 0] = self.target_mm[t]
        if pad_to_batch_size and actual_b < self.batch_size:
            slot.dyn_np[actual_b:] = 0.0
            slot.lst_np[actual_b:] = 0.0
            if slot.target_np is not None:
                slot.target_np[actual_b:] = np.nan
        return slot, chunk, actual_b

    def iter_batches(
        self,
        indices: Iterable[int] | np.ndarray,
        drop_last: bool = False,
        pad_to_batch_size: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Yield raw batches for `indices` using the persistent pinned ring buffer and thread pool."""
        idx_arr = np.asarray(list(indices) if not isinstance(indices, np.ndarray) else indices, dtype=np.int64)
        if idx_arr.size == 0:
            return
        bs = self.batch_size
        chunks = [idx_arr[i : i + bs] for i in range(0, len(idx_arr), bs)]
        if drop_last and chunks and len(chunks[-1]) < bs:
            chunks = chunks[:-1]
        if not chunks:
            return

        if self._pool is None:
            with self:
                yield from self.iter_batches(idx_arr, drop_last=drop_last, pad_to_batch_size=pad_to_batch_size)
            return

        it = iter(chunks)
        q: deque[Any] = deque()
        for _ in range(min(self.prefetch, len(chunks))):
            chunk = next(it, None)
            if chunk is None:
                break
            q.append(self._pool.submit(self._fill_slot, self._free_q.get(), chunk, pad_to_batch_size))

        try:
            while q:
                fut = q.popleft()
                slot, chunk, actual_b = fut.result()

                nxt = next(it, None)
                if nxt is not None:
                    q.append(self._pool.submit(self._fill_slot, self._free_q.get(), nxt, pad_to_batch_size))

                if pad_to_batch_size or actual_b == bs:
                    dyn_out = slot.dyn
                    lst_out = slot.lst
                    tgt_out = slot.target
                else:
                    dyn_out = slot.dyn[:actual_b]
                    lst_out = slot.lst[:actual_b]
                    tgt_out = slot.target[:actual_b] if slot.target is not None else None

                batch_dict: dict[str, Any] = {
                    "day_idx": torch.as_tensor(chunk, dtype=torch.int64),
                    "dyn_raw": dyn_out,
                    "lst_raw": lst_out,
                    "target_raw": tgt_out,
                    "actual_batch_size": actual_b,
                }
                try:
                    yield batch_dict
                finally:
                    if slot.cuda_event is not None:
                        slot.cuda_event.record()
                    self._free_q.put(slot)
        finally:
            while q:
                try:
                    s, _, _ = q.popleft().result()
                    self._free_q.put(s)
                except Exception:
                    pass


def raw_threaded_batches(
    ds: DownscaleDataset,
    indices: Iterable[int] | np.ndarray,
    batch_size: int,
    workers: int = 6,
    prefetch: int = 8,
    pin_memory: bool = False,
    drop_last: bool = False,
    pad_to_batch_size: bool = False,
) -> Iterator[dict[str, Any]]:
    """Stream raw memmap slices into a reusable pinned ring buffer via `ThreadPoolExecutor`."""
    idx_arr = np.asarray(list(indices) if not isinstance(indices, np.ndarray) else indices, dtype=np.int64)
    if idx_arr.size == 0:
        return
    bs = max(1, int(batch_size))
    n_chunks = len(range(0, len(idx_arr), bs))
    if drop_last and (len(idx_arr) % bs != 0):
        n_chunks -= 1
    if n_chunks <= 0:
        return
    with RawBatchStreamer(
        ds,
        batch_size=bs,
        workers=workers,
        prefetch=min(max(1, int(prefetch)), n_chunks),
        pin_memory=pin_memory,
    ) as streamer:
        yield from streamer.iter_batches(idx_arr, drop_last=drop_last, pad_to_batch_size=pad_to_batch_size)


MATRIC_SENSOR_TOKENS: tuple[str, ...] = ("229",)


def is_matric_sensor(sensor_series: pd.Series) -> np.ndarray:
    """Return boolean mask `True` for heat-dissipation matric-potential probes (CSI-229L / Campbell-229)."""
    s = sensor_series.astype(str)
    mask = np.zeros(len(s), dtype=bool)
    for tok in MATRIC_SENSOR_TOKENS:
        mask |= s.str.contains(tok, case=False, na=False).to_numpy(dtype=bool)
    return mask


V2_RAW_FP16_NAME = "v2_raw_fp16.dat"
V2_RAW_FP16_DOY_NAME = "v2_raw_fp16_doy.npy"
V2_RAW_FP16_META_NAME = "v2_raw_fp16_meta.json"
V2_RAW_FP16_OFFSETS: dict[str, float] = {
    "LST_Day": 290.0,
    "LST_Night": 285.0,
    "srad": 250.0,
}


def build_v2_raw_fp16_cache(
    compiled_dir: str | Path,
    downscale_dir: str | Path,
    chunk_t: int = 64,
    overwrite: bool = False,
    log_path: str | Path = Path("/tmp/thesis_sm_progress.log"),
) -> Path:
    """Pack the 19 spatial raw v2 channels into one contiguous `float16` memmap + `(T, 2)` DOY array."""
    from thesis_sm.modeling.runtime import FileProgressLogger

    cdir = Path(compiled_dir)
    ddir = Path(downscale_dir)
    ddir.mkdir(parents=True, exist_ok=True)
    dat_path = ddir / V2_RAW_FP16_NAME
    doy_path = ddir / V2_RAW_FP16_DOY_NAME
    meta_path = ddir / V2_RAW_FP16_META_NAME

    if (
        not overwrite
        and dat_path.exists()
        and doy_path.exists()
        and meta_path.exists()
        and dat_path.stat().st_size > 0
    ):
        print(f"[SKIP] Existing v2_raw_fp16 cache -> {dat_path}", flush=True)
        return dat_path

    with (cdir / "metadata.json").open("r", encoding="utf-8") as f:
        base_meta = json.load(f)
    with (ddir / "metadata.json").open("r", encoding="utf-8") as f:
        ds_meta = json.load(f)

    n_days = int(ds_meta["n_days"])
    h, w = int(ds_meta["grid_shape"][0]), int(ds_meta["grid_shape"][1])
    dyn_names: list[str] = list(base_meta["dynamic_base_names"])
    lst_names: list[str] = list(base_meta["lst_recon_4a_names"])
    dsmap_day0_fill = float(ds_meta.get("dSMAP_1d_day0_fill", 0.0))

    needed_set = set(PIXEL_Z_CHANNELS) | set(FORCING_CHANNELS)
    dyn_spatial = [c for c in dyn_names if c in needed_set and c not in ("sin_doy", "cos_doy")]
    dyn_set = set(dyn_spatial)
    lst_spatial = [c for c in lst_names if c in needed_set and c not in dyn_set]
    spatial_channels = dyn_spatial + lst_spatial
    offsets = [float(V2_RAW_FP16_OFFSETS.get(c, 0.0)) for c in spatial_channels]

    dyn_idx = [dyn_names.index(c) for c in dyn_spatial]
    lst_idx = [lst_names.index(c) for c in lst_spatial]
    dyn_runs = _contiguous_runs(dyn_idx)
    lst_runs = _contiguous_runs(lst_idx)
    n_dyn_sp = len(dyn_spatial)
    sin_i = dyn_names.index("sin_doy")
    cos_i = dyn_names.index("cos_doy")
    dsmap_pos = dyn_spatial.index("dSMAP_1d") if "dSMAP_1d" in dyn_spatial else None

    land_mask = np.load(ddir / "valid_land_mask.npy").astype(bool)
    land_rr, land_cc = np.where(land_mask)
    r_ref, c_ref = (int(land_rr[0]), int(land_cc[0])) if len(land_rr) > 0 else (0, 0)

    dyn_mm = open_dynamic_base_memmap(cdir, base_meta, mode="r")
    lst_mm = open_lst_4a_memmap(cdir, base_meta, mode="r")

    tmp_dat = dat_path.with_name(dat_path.name + ".tmp")
    tmp_doy = doy_path.with_name(doy_path.name + ".tmp.npy")
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    for p in (tmp_dat, tmp_doy, tmp_meta):
        p.unlink(missing_ok=True)

    out_mm = np.memmap(tmp_dat, dtype=np.float16, mode="w+", shape=(n_days, len(spatial_channels), h, w))
    doy_arr = np.empty((n_days, 2), dtype=np.float32)
    off_arr = np.asarray(offsets, dtype=np.float32).reshape(1, -1, 1, 1)
    buf = np.empty((chunk_t, len(spatial_channels), h, w), dtype=np.float32)

    print(
        f"Building v2_raw_fp16 cache ({n_days}x{len(spatial_channels)}x{h}x{w}) -> {dat_path} (log: {log_path})",
        flush=True,
    )
    with FileProgressLogger("build_v2_raw_fp16_cache", total=n_days, log_path=log_path) as plog:
        for t0 in range(0, n_days, chunk_t):
            t1 = min(n_days, t0 + chunk_t)
            ct = t1 - t0
            sl = buf[:ct]
            for ds0, ds1, ss0, ss1 in dyn_runs:
                sl[:, ds0:ds1] = dyn_mm[t0:t1, ss0:ss1]
            for ds0, ds1, ss0, ss1 in lst_runs:
                sl[:, n_dyn_sp + ds0 : n_dyn_sp + ds1] = lst_mm[t0:t1, ss0:ss1]
            if t0 == 0 and dsmap_pos is not None:
                d0_sl = sl[0, dsmap_pos]
                sl[0, dsmap_pos] = np.where(np.isfinite(d0_sl), d0_sl, dsmap_day0_fill)
            doy_arr[t0:t1, 0] = dyn_mm[t0:t1, sin_i, r_ref, c_ref]
            doy_arr[t0:t1, 1] = dyn_mm[t0:t1, cos_i, r_ref, c_ref]
            out_mm[t0:t1] = (sl - off_arr).astype(np.float16)
            plog.step(done=t1, note=f"days {t0}..{t1 - 1}")

    out_mm.flush()
    del out_mm, dyn_mm, lst_mm

    np.save(tmp_doy, doy_arr)
    with tmp_meta.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "n_days": n_days,
                "grid_shape": [h, w],
                "dtype": "float16",
                "spatial_channels": spatial_channels,
                "offsets": offsets,
                "doy_channels": ["sin_doy", "cos_doy"],
            },
            f,
            indent=2,
        )

    os.replace(tmp_dat, dat_path)
    os.replace(tmp_doy, doy_path)
    os.replace(tmp_meta, meta_path)
    size_gb = dat_path.stat().st_size / (1024**3)
    print(f"Saved v2_raw_fp16 cache -> {dat_path} ({size_gb:.2f} GiB)", flush=True)
    return dat_path


class PixelZTemporalDataset:
    """Slab-buffered causal temporal memmap dataset with Pixel-Z normalization and sensor-family routing."""

    def __init__(
        self,
        compiled_dir: str | Path,
        downscale_dir: str | Path,
        val_fold: int,
        allowed_folds: Sequence[int] | None = None,
        seq_len: int = 14,
        patch_size: int = 32,
        slab_days: int = 96,
        seed: int = 42,
        year_stratified: bool = True,
        spca_mode: str = "binary",
        extra_feature_dir: str | Path | None = None,
        extra_feature_channels: Sequence[str] = (),
        extra_sidecars: Sequence[Any] = (),
        extra_static_path: str | Path | None = None,
        extra_static_channels: Sequence[str] = (),
        ram_resident: bool = False,
        allowed_time_indices: Sequence[int] | None = None,
        scalers_path: str | Path | None = None,
        pixel_clim_path: str | Path | None = None,
        shared_ram_source: "PixelZTemporalDataset | None" = None,
        load_ground_obs: bool = True,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if patch_size < 16:
            raise ValueError(f"patch_size must be >= 16, got {patch_size}")

        self.compiled_dir = Path(compiled_dir)
        self.downscale_dir = Path(downscale_dir)
        self.val_fold = int(val_fold)
        self.seq_len = int(seq_len)
        self.patch_size = int(patch_size)
        self.slab_days = max(self.seq_len, int(slab_days))
        self.seed = int(seed)
        self.year_stratified = bool(year_stratified)
        self.spca_mode = normalize_spca_mode(spca_mode)

        with (self.compiled_dir / "metadata.json").open("r", encoding="utf-8") as f:
            self.base_meta = json.load(f)
        with (self.downscale_dir / "metadata.json").open("r", encoding="utf-8") as f:
            self.ds_meta = json.load(f)
        scaler_file = Path(scalers_path) if scalers_path is not None else self.downscale_dir / "scalers.json"
        with scaler_file.open("r", encoding="utf-8") as f:
            scalers_all = json.load(f)

        fold_key = f"fold_{self.val_fold}"
        if fold_key not in scalers_all:
            raise KeyError(f"Missing {fold_key!r} in {scaler_file}")
        self.fold_scalers: dict[str, dict[str, float]] = scalers_all[fold_key]

        self.n_days = int(self.ds_meta["n_days"])
        self.grid_shape = (int(self.ds_meta["grid_shape"][0]), int(self.ds_meta["grid_shape"][1]))
        h, w = self.grid_shape
        self.dates: list[str] = list(self.base_meta["dates"])
        if allowed_time_indices is None:
            self.allowed_time_indices: tuple[int, ...] | None = None
        else:
            time_indices = tuple(int(t) for t in allowed_time_indices)
            if not time_indices or any(t < 0 or t >= self.n_days for t in time_indices):
                raise ValueError(f"allowed_time_indices must be non-empty values within [0, {self.n_days})")
            if len(set(time_indices)) != len(time_indices):
                raise ValueError("allowed_time_indices must not contain duplicates")
            self.allowed_time_indices = time_indices
        self.dsmap_day0_fill = float(self.ds_meta.get("dSMAP_1d_day0_fill", 0.0))

        self.dyn_base_names: list[str] = list(self.base_meta["dynamic_base_names"])
        self.lst_base_names: list[str] = list(self.base_meta["lst_recon_4a_names"])
        self.static_base_names: list[str] = list(self.base_meta["static_names"])
        self.static_channels: list[str] = list(self.ds_meta["static_channels"])

        n_folds_total = len(scalers_all)
        if allowed_folds is None:
            self.allowed_folds = tuple(f for f in range(n_folds_total) if f != self.val_fold)
        else:
            self.allowed_folds = tuple(int(f) for f in allowed_folds)

        self.valid_land_mask = np.load(self.downscale_dir / "valid_land_mask.npy").astype(bool)
        self.spatial_folds = np.load(self.compiled_dir / "spatial_folds.npy").astype(np.int8)
        self.fold_mask = self.valid_land_mask & np.isin(self.spatial_folds, self.allowed_folds)

        static_all = np.load(self.compiled_dir / "static_1km.npy").astype(np.float32)
        theta_sat_idx = self.static_base_names.index("theta_sat")
        self.theta_sat = np.where(self.valid_land_mask, static_all[theta_sat_idx], 0.0).astype(np.float32)

        log_static_set = set(self.ds_meta.get("log_static_channels", []))
        static_indices = [self.static_base_names.index(n) for n in self.static_channels]
        static_norm = np.zeros((len(self.static_channels), h, w), dtype=np.float32)
        for out_i, (b_idx, name) in enumerate(zip(static_indices, self.static_channels)):
            arr = apply_skew_transform(static_all[b_idx].astype(np.float32, copy=False), name, set(), log_static_set)
            sc = self.fold_scalers[name]
            normed = (arr - float(sc["mean"])) / float(sc["std"])
            static_norm[out_i] = np.where(self.valid_land_mask & np.isfinite(normed), normed, 0.0).astype(np.float32)

        self.static_norm = static_norm
        if extra_static_path is not None and extra_static_channels:
            est_p = Path(extra_static_path)
            if est_p.is_dir():
                est_p = est_p / "static_hydro_subsurface.npy"
            est_arr = np.load(est_p).astype(np.float32)
            est_meta = json.loads((est_p.parent / "meta.json").read_text(encoding="utf-8"))
            est_scalers = json.loads((est_p.parent / "scalers.json").read_text(encoding="utf-8"))[fold_key]
            if tuple(est_arr.shape[1:]) != (h, w):
                raise ValueError(
                    f"Extra static shape mismatch: got {est_arr.shape[1:]}, expected {(h, w)}"
                )
            est_names = list(est_meta["channel_names"])
            extra_static_norm = np.zeros((len(extra_static_channels), h, w), dtype=np.float32)
            for out_ei, cname_e in enumerate(extra_static_channels):
                c_idx_e = est_names.index(str(cname_e))
                sc_e = est_scalers[str(cname_e)]
                normed_e = (est_arr[c_idx_e] - float(sc_e["mean"])) / max(1e-6, float(sc_e["std"]))
                extra_static_norm[out_ei] = np.where(
                    self.valid_land_mask & np.isfinite(normed_e), normed_e, 0.0
                ).astype(np.float32)
            self.static_norm = np.concatenate([self.static_norm, extra_static_norm], axis=0)
            self.static_channels = list(self.static_channels) + [str(c) for c in extra_static_channels]
        self.n_static_channels = int(self.static_norm.shape[0])

        clim_file = Path(pixel_clim_path) if pixel_clim_path is not None else default_pixel_clim_path(self.downscale_dir)
        clim = load_pixel_climatology(clim_file)
        self.clim_channels = list(clim["channel_names"])
        self.clim_log1p_set = set(clim.get("log1p_channels", ()))
        self.clim_mean = clim["mean"]  # (10, H, W)
        self.clim_std = np.maximum(clim["std"], 1e-5)  # (10, H, W)

        # Leak-free 5-channel regional climate/soil prior:
        # [cm_sm_surface, cm_API_30d, sand_0_5, clay_0_5, twi_1km]
        self.prior_channel_names: tuple[str, ...] = (
            "cm_sm_surface",
            "cm_API_30d",
            "sand_0_5",
            "clay_0_5",
            "twi_1km",
        )
        prior_norm = np.zeros((5, h, w), dtype=np.float32)
        clim_name_to_idx = {c: i for i, c in enumerate(self.clim_channels)}
        for out_p, clim_key in ((0, "sm_surface"), (1, "API_30d")):
            if clim_key in clim_name_to_idx:
                raw_cm = self.clim_mean[clim_name_to_idx[clim_key]].astype(np.float32, copy=False)
                fold_vals = raw_cm[self.fold_mask & np.isfinite(raw_cm)]
                if fold_vals.size < 2:
                    fold_vals = raw_cm[self.valid_land_mask & np.isfinite(raw_cm)]
                if fold_vals.size >= 1:
                    cm_m = float(np.mean(fold_vals, dtype=np.float64))
                    cm_s = max(float(np.std(fold_vals, dtype=np.float64)), 1e-5)
                else:
                    cm_m, cm_s = 0.0, 1.0
                normed = (raw_cm - cm_m) / cm_s
                prior_norm[out_p] = np.where(self.valid_land_mask & np.isfinite(normed), normed, 0.0).astype(np.float32)
        static_name_to_idx = {c: i for i, c in enumerate(self.static_channels)}
        for out_p, st_key in ((2, "sand_0_5"), (3, "clay_0_5"), (4, "twi_1km")):
            if st_key in static_name_to_idx:
                prior_norm[out_p] = static_norm[static_name_to_idx[st_key]]
        self.prior_norm = prior_norm

        # Detect compact contiguous float16 cache under downscale_dir
        fp16_dat = self.downscale_dir / V2_RAW_FP16_NAME
        fp16_doy = self.downscale_dir / V2_RAW_FP16_DOY_NAME
        fp16_meta_p = self.downscale_dir / V2_RAW_FP16_META_NAME
        self.use_fp16_cache = bool(
            fp16_dat.exists() and fp16_doy.exists() and fp16_meta_p.exists() and fp16_dat.stat().st_size > 0
        )

        self.channel_names: list[str] = [f"{c}_z" for c in PIXEL_Z_CHANNELS] + list(FORCING_CHANNELS)
        self.n_channels = len(self.channel_names)

        self.ram_resident = bool(ram_resident)
        if self.use_fp16_cache:
            with fp16_meta_p.open("r", encoding="utf-8") as f:
                fp16_meta = json.load(f)
            self.spatial_channels = list(fp16_meta["spatial_channels"])
            self.raw_offsets = np.asarray(fp16_meta["offsets"], dtype=np.float32)
            self.doy_sin_cos: np.ndarray | None = np.load(fp16_doy).astype(np.float32)
            self.n_raw = len(self.spatial_channels)
            sp_pos = {c: i for i, c in enumerate(self.spatial_channels)}
            self.smap_raw_pos = sp_pos["sm_surface"]
            self.dsmap_raw_pos = sp_pos.get("dSMAP_1d")
            self.needed_dyn = []
            self.needed_lst = []
            self.dyn_runs = []
            self.lst_runs = []
            self.z_src_idx = [sp_pos[c] for c in PIXEL_Z_CHANNELS]
            self.frc_spatial_idx = [i for i, c in enumerate(FORCING_CHANNELS) if c not in ("sin_doy", "cos_doy")]
            self.frc_src_idx = [sp_pos[FORCING_CHANNELS[i]] for i in self.frc_spatial_idx]
            if shared_ram_source is not None and shared_ram_source.use_fp16_cache and shared_ram_source.raw_mm is not None:
                raw_mm_obj: np.memmap | np.ndarray = shared_ram_source.raw_mm
            elif self.ram_resident:
                raw_mm_obj = load_ram_resident_memmap(
                    fp16_dat,
                    shape=(self.n_days, self.n_raw, h, w),
                    dtype=np.float16,
                )
            else:
                raw_mm_obj = np.memmap(
                    fp16_dat,
                    dtype=np.float16,
                    mode="r",
                    shape=(self.n_days, self.n_raw, h, w),
                )
            self.raw_mm: np.memmap | np.ndarray | None = raw_mm_obj
            self.dyn_mm = None
            self.lst_mm = None
        else:
            # Resolve minimal unique raw channels sorted by NATIVE file index (not alphabetically!)
            needed_set = set(PIXEL_Z_CHANNELS) | set(FORCING_CHANNELS)
            self.needed_dyn = [c for c in self.dyn_base_names if c in needed_set]
            dyn_set = set(self.needed_dyn)
            self.needed_lst = [c for c in self.lst_base_names if c in needed_set and c not in dyn_set]
            self.needed_dyn_idx = [self.dyn_base_names.index(c) for c in self.needed_dyn]
            self.needed_lst_idx = [self.lst_base_names.index(c) for c in self.needed_lst]
            self.dyn_runs = _contiguous_runs(self.needed_dyn_idx)
            self.lst_runs = _contiguous_runs(self.needed_lst_idx)
            self.dyn_pos = {c: i for i, c in enumerate(self.needed_dyn)}
            self.lst_pos = {c: i for i, c in enumerate(self.needed_lst)}
            self.n_raw = len(self.needed_dyn) + len(self.needed_lst)
            self.spatial_channels = self.needed_dyn + self.needed_lst
            self.raw_offsets = np.zeros(self.n_raw, dtype=np.float32)
            self.doy_sin_cos = None
            self.dsmap_raw_pos = self.dyn_pos.get("dSMAP_1d")
            self.smap_raw_pos = self.dyn_pos["sm_surface"]
            n_rd = len(self.needed_dyn)
            self.z_src_idx = [
                self.dyn_pos[c] if c in self.dyn_pos else (n_rd + self.lst_pos[c])
                for c in PIXEL_Z_CHANNELS
            ]
            self.frc_spatial_idx = list(range(len(FORCING_CHANNELS)))
            self.frc_src_idx = [
                self.dyn_pos[c] if c in self.dyn_pos else (n_rd + self.lst_pos[c])
                for c in FORCING_CHANNELS
            ]
            self.raw_mm = None
            self.dyn_mm = open_dynamic_base_memmap(self.compiled_dir, self.base_meta, mode="r")
            self.lst_mm = open_lst_4a_memmap(self.compiled_dir, self.base_meta, mode="r")

        self.z_log1p_flags = [c in self.clim_log1p_set for c in PIXEL_Z_CHANNELS]
        self.frc_log1p_flags = [c in FORCING_LOG1P_SET for c in FORCING_CHANNELS]
        self.frc_means = [
            0.0 if c == "lst_imputed_mask" else float(self.fold_scalers[c]["mean"])
            for c in FORCING_CHANNELS
        ]
        self.frc_inv_stds = [
            1.0 if c == "lst_imputed_mask" else (1.0 / max(1e-6, float(self.fold_scalers[c]["std"])))
            for c in FORCING_CHANNELS
        ]

        self.n_base_raw = int(self.n_raw)
        self.extra_feature_dir = Path(extra_feature_dir) if extra_feature_dir is not None else None
        self.extra_feature_channels = tuple(str(c) for c in extra_feature_channels)
        self.extra_mm: np.memmap | np.ndarray | None = None
        self.extra_sel_idx: list[int] = []
        self._extra_slice: slice | None = None
        self.extra_src_idx: list[int] = []
        self.extra_log1p_flags: list[bool] = []
        self.extra_means: list[float] = []
        self.extra_inv_stds: list[float] = []
        self.extra_pz_means: list[np.ndarray | None] = []
        self.extra_pz_inv_stds: list[np.ndarray | None] = []
        self.extra_meta: dict[str, Any] | None = None
        self.sidecar_entries: list[dict[str, Any]] = []
        self.modality_slices: dict[str, slice] = {"base": slice(0, len(self.channel_names))}
        self.modality_channel_names: dict[str, tuple[str, ...]] = {"base": tuple(self.channel_names)}
        self._fg_cache_map: dict[int, int] | None = None
        self._fg_cache_buf: np.ndarray | None = None
        self._fg_pin_slots: dict[tuple[int, bool], list[dict[str, Any]]] = {}

        resolved_sidecars: list[dict[str, Any]] = []
        if extra_sidecars:
            for sc in extra_sidecars:
                sc_dir = Path(sc["dir"] if isinstance(sc, dict) else sc.dir)
                sc_ch = tuple(str(c) for c in (sc["channels"] if isinstance(sc, dict) else sc.channels))
                sc_pz = tuple(str(c) for c in (sc.get("pixel_z_channels", ()) if isinstance(sc, dict) else sc.pixel_z_channels))
                sc_grp = str(sc.get("modality_group", "extra") if isinstance(sc, dict) else sc.modality_group)
                if sc_ch:
                    resolved_sidecars.append(
                        {"dir": sc_dir, "channels": sc_ch, "pixel_z_channels": sc_pz, "modality_group": sc_grp}
                    )
        elif self.extra_feature_channels:
            if self.extra_feature_dir is None:
                raise ValueError("extra_feature_dir must be provided when extra_feature_channels is non-empty")
            resolved_sidecars.append(
                {
                    "dir": self.extra_feature_dir,
                    "channels": self.extra_feature_channels,
                    "pixel_z_channels": (),
                    "modality_group": "extra",
                }
            )

        all_extra_ch: list[str] = []
        for sc_idx, sc in enumerate(resolved_sidecars):
            sc_dir = sc["dir"]
            sc_ch = sc["channels"]
            sc_pz_set = set(sc["pixel_z_channels"])
            sc_grp = sc["modality_group"]

            meta_cand = sc_dir / "mrms_meta.json"
            if not meta_cand.exists():
                meta_cand = sc_dir / "meta.json"
            scalers_cand = sc_dir / "mrms_scalers.json"
            if not scalers_cand.exists():
                scalers_cand = sc_dir / "scalers.json"
            with meta_cand.open("r", encoding="utf-8") as f:
                sc_meta = json.load(f)
            with scalers_cand.open("r", encoding="utf-8") as f:
                sc_scalers = json.load(f)
            if int(sc_meta["n_days"]) != self.n_days or tuple(sc_meta["grid_shape"]) != self.grid_shape:
                raise ValueError(
                    f"Extra feature shape mismatch: got {(sc_meta['n_days'], sc_meta['grid_shape'])}, "
                    f"expected {(self.n_days, self.grid_shape)}"
                )
            if fold_key not in sc_scalers:
                raise KeyError(f"Missing {fold_key!r} in {scalers_cand}")
            sc_all_names = list(sc_meta["channel_names"])
            missing_ch = [c for c in sc_ch if c not in sc_all_names]
            if missing_ch:
                raise ValueError(f"Requested extra channels not found in {meta_cand}: {missing_ch}")

            dat_name = str(sc_meta.get("dat_file", "mrms_precip_1km.dat"))
            sc_sel_idx = [sc_all_names.index(c) for c in sc_ch]
            sc_slice = (
                slice(sc_sel_idx[0], sc_sel_idx[0] + len(sc_sel_idx))
                if sc_sel_idx and sc_sel_idx == list(range(sc_sel_idx[0], sc_sel_idx[0] + len(sc_sel_idx)))
                else None
            )
            src_key = (str(sc_dir.resolve()), dat_name)
            reused_mm: np.memmap | np.ndarray | None = None
            if shared_ram_source is not None:
                for prev_e in getattr(shared_ram_source, "sidecar_entries", []):
                    if prev_e.get("source_key") == src_key:
                        reused_mm = prev_e["mm"]
                        break
            if reused_mm is not None:
                sc_mm_obj: np.memmap | np.ndarray = reused_mm
            elif self.ram_resident:
                sc_mm_obj = load_ram_resident_memmap(
                    sc_dir / dat_name,
                    shape=(self.n_days, len(sc_all_names), h, w),
                    dtype=np.float16,
                )
            else:
                sc_mm_obj = np.memmap(
                    sc_dir / dat_name,
                    dtype=np.float16,
                    mode="r",
                    shape=(self.n_days, len(sc_all_names), h, w),
                )

            pz_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            pz_path = sc_dir / "pixel_clim_stats.npz"
            if sc_pz_set and pz_path.exists():
                pz_npz = np.load(pz_path)
                pz_names = [str(x) for x in pz_npz["channel_names"].tolist()]
                for i_pz, cname_pz in enumerate(pz_names):
                    pz_map[cname_pz] = (
                        pz_npz["mean"][i_pz].astype(np.float32),
                        1.0 / np.maximum(pz_npz["std"][i_pz].astype(np.float32), 1e-5),
                    )

            sc_log1p_set = set(sc_meta.get("log1p_channels", []))
            sc_fold_sc = sc_scalers[fold_key]
            raw_start = self.n_raw
            raw_end = raw_start + len(sc_ch)
            out_start = len(self.channel_names)
            out_end = out_start + len(sc_ch)

            self.sidecar_entries.append(
                {
                    "mm": sc_mm_obj,
                    "source_key": src_key,
                    "sel_idx": sc_sel_idx,
                    "slice": sc_slice,
                    "raw_start": raw_start,
                    "raw_end": raw_end,
                    "meta": sc_meta,
                }
            )
            if sc_idx == 0:
                self.extra_meta = sc_meta
                self.extra_sel_idx = sc_sel_idx
                self._extra_slice = sc_slice
                self.extra_mm = sc_mm_obj

            for c in sc_ch:
                self.extra_log1p_flags.append(c in sc_log1p_set)
                self.extra_means.append(float(sc_fold_sc[c]["mean"]))
                self.extra_inv_stds.append(1.0 / max(1e-6, float(sc_fold_sc[c]["std"])))
                if c in sc_pz_set and c in pz_map:
                    self.extra_pz_means.append(pz_map[c][0])
                    self.extra_pz_inv_stds.append(pz_map[c][1])
                else:
                    self.extra_pz_means.append(None)
                    self.extra_pz_inv_stds.append(None)
                all_extra_ch.append(c)

            self.extra_src_idx.extend(range(raw_start, raw_end))
            self.n_raw = raw_end
            self.raw_offsets = np.concatenate([self.raw_offsets, np.zeros(len(sc_ch), dtype=np.float32)])
            self.channel_names.extend(sc_ch)
            self.n_channels = len(self.channel_names)

            if sc_grp in self.modality_slices:
                prev_sl = self.modality_slices[sc_grp]
                self.modality_slices[sc_grp] = slice(prev_sl.start, out_end)
                self.modality_channel_names[sc_grp] = self.modality_channel_names[sc_grp] + sc_ch
            else:
                self.modality_slices[sc_grp] = slice(out_start, out_end)
                self.modality_channel_names[sc_grp] = sc_ch

        if all_extra_ch:
            self.extra_feature_channels = tuple(all_extra_ch)

        # Build sparse per-day ground observation lookup from ground_station_obs.parquet
        if load_ground_obs:
            obs_path = self.downscale_dir / "ground_station_obs.parquet"
            df_obs = pd.read_parquet(obs_path)
            if "soil_moisture" in df_obs.columns and "obs" not in df_obs.columns:
                df_obs = df_obs.rename(columns={"soil_moisture": "obs"})
            df_sub = df_obs[df_obs["fold"].isin(self.allowed_folds)].copy()
            if self.allowed_time_indices is not None:
                df_sub = df_sub[df_sub["time_idx"].isin(self.allowed_time_indices)]
            if not df_sub.empty:
                ok_land = self.fold_mask[df_sub["row"].to_numpy(np.int64), df_sub["col"].to_numpy(np.int64)]
                df_sub = df_sub[ok_land].reset_index(drop=True)
        else:
            df_sub = pd.DataFrame()

        self.day_obs_all: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.day_obs_diel: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.day_obs_mat: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.day_obs_slots: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        _, default_w = build_profile_table(self.spca_mode)
        self.profile_weights: np.ndarray = default_w
        self.group_names: tuple[str, ...] = build_profile_table("network")[0] if self.spca_mode == "network" else (
            ("dielectric", "matric") if self.spca_mode == "binary" else ("hydraprobe", "mesonet_csi229l", "arm_smp1", "arm_c229", "soilscape_ec5")
        )
        self.num_profiles: int = int(self.profile_weights.shape[0])
        self.seen_group_mask: np.ndarray = np.zeros(self.profile_weights.shape[1], dtype=bool)
        self.max_slots: int = 2
        if not df_sub.empty:
            df_sub["is_matric"] = is_matric_sensor(df_sub["sensor"])
            nets_col = df_sub["network"] if "network" in df_sub.columns else [""] * len(df_sub)
            prof_ids, w_mat, grp_names = encode_obs_profiles(nets_col, df_sub["sensor"], self.spca_mode)
            self.profile_weights = w_mat
            self.group_names = grp_names
            self.num_profiles = int(w_mat.shape[0])
            self.seen_group_mask = np.any(w_mat[prof_ids] > 0.0, axis=0)
            df_sub["profile_id"] = prof_ids

            # Cell-average per (time_idx, row, col) across all stations
            g_all = df_sub.groupby(["time_idx", "row", "col"], as_index=False, sort=False)["obs"].mean()
            for t_val, grp in g_all.groupby("time_idx", sort=False):
                self.day_obs_all[int(t_val)] = (
                    grp["row"].to_numpy(dtype=np.int64),
                    grp["col"].to_numpy(dtype=np.int64),
                    grp["obs"].to_numpy(dtype=np.float32),
                )
            # Cell-average per (time_idx, row, col, is_matric) so co-located ARM/Mesonet stay cleanly separated
            g_fam = df_sub.groupby(["time_idx", "row", "col", "is_matric"], as_index=False, sort=False)["obs"].mean()
            g_d = g_fam[~g_fam["is_matric"]]
            g_m = g_fam[g_fam["is_matric"]]
            for t_val, grp in g_d.groupby("time_idx", sort=False):
                self.day_obs_diel[int(t_val)] = (
                    grp["row"].to_numpy(dtype=np.int64),
                    grp["col"].to_numpy(dtype=np.int64),
                    grp["obs"].to_numpy(dtype=np.float32),
                )
            for t_val, grp in g_m.groupby("time_idx", sort=False):
                self.day_obs_mat[int(t_val)] = (
                    grp["row"].to_numpy(dtype=np.int64),
                    grp["col"].to_numpy(dtype=np.int64),
                    grp["obs"].to_numpy(dtype=np.float32),
                )

            # Multi-group per-(time_idx, row, col, profile_id) slots so co-located profiles never overwrite
            g_prof = (
                df_sub.groupby(["time_idx", "row", "col", "profile_id"], as_index=False, sort=False)["obs"]
                .mean()
                .sort_values(["time_idx", "row", "col", "profile_id"])
                .reset_index(drop=True)
            )
            g_prof["slot_idx"] = g_prof.groupby(["time_idx", "row", "col"], sort=False).cumcount()
            if not g_prof.empty:
                self.max_slots = max(2, int(g_prof["slot_idx"].max()) + 1)
            for t_val, grp in g_prof.groupby("time_idx", sort=False):
                self.day_obs_slots[int(t_val)] = (
                    grp["slot_idx"].to_numpy(dtype=np.int64),
                    grp["row"].to_numpy(dtype=np.int64),
                    grp["col"].to_numpy(dtype=np.int64),
                    grp["obs"].to_numpy(dtype=np.float32),
                    grp["profile_id"].to_numpy(dtype=np.uint8),
                )

        self.active_days = np.asarray(sorted(self.day_obs_all.keys()), dtype=np.int32)

    def attach_full_grid_cache(self, day_to_slot: dict[int, int], grid_buf: np.ndarray) -> None:
        """Attach a shared in-RAM `(N_cached, n_raw, H, W)` full-grid buffer for zero-disk eval/bias passes."""
        self._fg_cache_map = day_to_slot
        self._fg_cache_buf = grid_buf

    def clear_full_grid_cache(self) -> None:
        """Detach any shared in-RAM full-grid buffer."""
        self._fg_cache_map = None
        self._fg_cache_buf = None
        self._fg_pin_slots.clear()

    def _read_raw_days(self, start_day: int, end_day: int) -> np.ndarray:
        """Read consecutive days `[start_day, end_day)` (clamping `< 0` to day `0`) into `(T, n_raw, H, W)`."""
        h, w = self.grid_shape
        t_indices = [max(0, min(self.n_days - 1, d)) for d in range(start_day, end_day)]
        n_base = self.n_base_raw
        if self.use_fp16_cache and self.raw_mm is not None:
            if start_day >= 0 and end_day <= self.n_days and self.extra_mm is None:
                return np.asarray(self.raw_mm[start_day:end_day], dtype=np.float16)
            out_fp16 = np.empty((len(t_indices), self.n_raw, h, w), dtype=np.float16)
            if start_day >= 0 and end_day <= self.n_days:
                out_fp16[:, :n_base] = self.raw_mm[start_day:end_day]
                for entry in self.sidecar_entries:
                    mm_e = entry["mm"]
                    r0_e, r1_e = entry["raw_start"], entry["raw_end"]
                    sl_e = entry["slice"]
                    if sl_e is not None:
                        out_fp16[:, r0_e:r1_e] = mm_e[start_day:end_day, sl_e]
                    else:
                        out_fp16[:, r0_e:r1_e] = mm_e[start_day:end_day][:, entry["sel_idx"]]
            else:
                for i, t in enumerate(t_indices):
                    out_fp16[i, :n_base] = self.raw_mm[t]
                    for entry in self.sidecar_entries:
                        mm_e = entry["mm"]
                        r0_e, r1_e = entry["raw_start"], entry["raw_end"]
                        sl_e = entry["slice"]
                        if sl_e is not None:
                            out_fp16[i, r0_e:r1_e] = mm_e[t, sl_e]
                        else:
                            out_fp16[i, r0_e:r1_e] = mm_e[t, entry["sel_idx"]]
            return out_fp16

        assert self.dyn_mm is not None and self.lst_mm is not None
        n_rd = len(self.needed_dyn)
        out = np.empty((len(t_indices), self.n_raw, h, w), dtype=np.float32)

        # Fast contiguous slice when all indices are inside [0, n_days) and strictly sequential
        if start_day >= 0 and end_day <= self.n_days:
            for ds0, ds1, ss0, ss1 in self.dyn_runs:
                out[:, ds0:ds1] = self.dyn_mm[start_day:end_day, ss0:ss1]
            for ds0, ds1, ss0, ss1 in self.lst_runs:
                out[:, n_rd + ds0 : n_rd + ds1] = self.lst_mm[start_day:end_day, ss0:ss1]
            if self.extra_mm is not None:
                out[:, n_base:] = np.asarray(self.extra_mm[start_day:end_day][:, self.extra_sel_idx], dtype=np.float32)
        else:
            for i, t in enumerate(t_indices):
                for ds0, ds1, ss0, ss1 in self.dyn_runs:
                    out[i, ds0:ds1] = self.dyn_mm[t, ss0:ss1]
                for ds0, ds1, ss0, ss1 in self.lst_runs:
                    out[i, n_rd + ds0 : n_rd + ds1] = self.lst_mm[t, ss0:ss1]
                if self.extra_mm is not None:
                    out[i, n_base:] = np.asarray(self.extra_mm[t, self.extra_sel_idx], dtype=np.float32)

        if self.dsmap_raw_pos is not None:
            for i, t in enumerate(t_indices):
                if t == 0:
                    sl = out[i, self.dsmap_raw_pos]
                    out[i, self.dsmap_raw_pos] = np.where(np.isfinite(sl), sl, self.dsmap_day0_fill)
        return out

    def _read_selected_days_into(self, day_indices: Sequence[int] | np.ndarray, out_buf: np.ndarray) -> None:
        """Read `day_indices` directly into pre-allocated `(len(day_indices), n_raw, H, W)` buffer (zero temp copy)."""
        idx_arr = np.asarray(day_indices, dtype=np.int64)
        n_sel = len(idx_arr)
        if n_sel == 0:
            return
        n_base = self.n_base_raw
        if self.use_fp16_cache and self.raw_mm is not None:
            clamped = np.clip(idx_arr, 0, self.n_days - 1)
            # Fast contiguous slice when days are strictly consecutive (common in full-grid eval)
            is_contig = (n_sel == 1) or bool(np.all(np.diff(clamped) == 1))
            if is_contig:
                d0 = int(clamped[0])
                d1 = d0 + n_sel
                out_buf[:n_sel, :n_base] = self.raw_mm[d0:d1]
                for entry in self.sidecar_entries:
                    mm_e = entry["mm"]
                    r0_e, r1_e = entry["raw_start"], entry["raw_end"]
                    sl_e = entry["slice"]
                    if sl_e is not None:
                        out_buf[:n_sel, r0_e:r1_e] = mm_e[d0:d1, sl_e]
                    else:
                        out_buf[:n_sel, r0_e:r1_e] = mm_e[d0:d1][:, entry["sel_idx"]]
            else:
                np.take(self.raw_mm, clamped, axis=0, out=out_buf[:n_sel, :n_base])
                for entry in self.sidecar_entries:
                    mm_e = entry["mm"]
                    r0_e, r1_e = entry["raw_start"], entry["raw_end"]
                    sl_e = entry["slice"]
                    if sl_e is not None:
                        out_buf[:n_sel, r0_e:r1_e] = mm_e[clamped, sl_e]
                    else:
                        out_buf[:n_sel, r0_e:r1_e] = mm_e[clamped][:, entry["sel_idx"]]
            return

        out_buf[:n_sel] = self._read_selected_days(idx_arr)

    def _read_selected_days(self, day_indices: Sequence[int] | np.ndarray) -> np.ndarray:
        """Read non-contiguous day indices into `(len(day_indices), n_raw, H, W)` (`float16` if cached else `float32`)."""
        h, w = self.grid_shape
        idx_arr = np.asarray(day_indices, dtype=np.int64)
        n_base = self.n_base_raw
        if self.use_fp16_cache and self.raw_mm is not None:
            out_fp16 = np.empty((len(idx_arr), self.n_raw, h, w), dtype=np.float16)
            if len(idx_arr) == 0:
                return out_fp16
            clamped = np.clip(idx_arr, 0, self.n_days - 1)
            out_fp16[:, :n_base] = self.raw_mm[clamped]
            for entry in self.sidecar_entries:
                mm_e = entry["mm"]
                r0_e, r1_e = entry["raw_start"], entry["raw_end"]
                sl_e = entry["slice"]
                if sl_e is not None:
                    out_fp16[:, r0_e:r1_e] = mm_e[clamped, sl_e]
                else:
                    out_fp16[:, r0_e:r1_e] = mm_e[clamped][:, entry["sel_idx"]]
            return out_fp16

        assert self.dyn_mm is not None and self.lst_mm is not None
        n_rd = len(self.needed_dyn)
        out = np.empty((len(idx_arr), self.n_raw, h, w), dtype=np.float32)
        if len(idx_arr) == 0:
            return out
        for i, raw_t in enumerate(idx_arr.tolist()):
            t = max(0, min(self.n_days - 1, int(raw_t)))
            for ds0, ds1, ss0, ss1 in self.dyn_runs:
                out[i, ds0:ds1] = self.dyn_mm[t, ss0:ss1]
            for ds0, ds1, ss0, ss1 in self.lst_runs:
                out[i, n_rd + ds0 : n_rd + ds1] = self.lst_mm[t, ss0:ss1]
            if self.extra_mm is not None:
                out[i, n_base:] = np.asarray(self.extra_mm[t, self.extra_sel_idx], dtype=np.float32)
            if t == 0 and self.dsmap_raw_pos is not None:
                sl = out[i, self.dsmap_raw_pos]
                out[i, self.dsmap_raw_pos] = np.where(np.isfinite(sl), sl, self.dsmap_day0_fill)
        return out

    def _build_day_targets(
        self,
        t: int,
        r0: int = 0,
        c0: int = 0,
        ph: int | None = None,
        pw: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h, w = self.grid_shape
        hh = h if ph is None else int(ph)
        ww = w if pw is None else int(pw)
        r1, c1 = r0 + hh, c0 + ww

        y_all = np.zeros((1, hh, ww), dtype=np.float32)
        m_all = np.zeros((1, hh, ww), dtype=bool)
        y_diel = np.zeros((1, hh, ww), dtype=np.float32)
        m_diel = np.zeros((1, hh, ww), dtype=bool)
        y_mat = np.zeros((1, hh, ww), dtype=np.float32)
        m_mat = np.zeros((1, hh, ww), dtype=bool)

        def _fill(lookup: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]], y_buf: np.ndarray, m_buf: np.ndarray) -> None:
            item = lookup.get(int(t))
            if item is None:
                return
            rr, cc, vals = item
            in_box = (rr >= r0) & (rr < r1) & (cc >= c0) & (cc < c1)
            if np.any(in_box):
                rl = rr[in_box] - r0
                cl = cc[in_box] - c0
                y_buf[0, rl, cl] = vals[in_box]
                m_buf[0, rl, cl] = True

        _fill(self.day_obs_all, y_all, m_all)
        _fill(self.day_obs_diel, y_diel, m_diel)
        _fill(self.day_obs_mat, y_mat, m_mat)
        return y_all, m_all, y_diel, m_diel, y_mat, m_mat

    def _build_day_slot_targets(
        self,
        t: int,
        r0: int = 0,
        c0: int = 0,
        ph: int | None = None,
        pw: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = self.grid_shape
        hh = h if ph is None else int(ph)
        ww = w if pw is None else int(pw)
        r1, c1 = r0 + hh, c0 + ww

        y_slots = np.zeros((self.max_slots, hh, ww), dtype=np.float32)
        m_slots = np.zeros((self.max_slots, hh, ww), dtype=bool)
        p_slots = np.zeros((self.max_slots, hh, ww), dtype=np.uint8)

        item = self.day_obs_slots.get(int(t))
        if item is not None:
            sl_idx, rr, cc, vals, pids = item
            in_box = (rr >= r0) & (rr < r1) & (cc >= c0) & (cc < c1)
            if np.any(in_box):
                sl_b = sl_idx[in_box]
                rl = rr[in_box] - r0
                cl = cc[in_box] - c0
                y_slots[sl_b, rl, cl] = vals[in_box]
                m_slots[sl_b, rl, cl] = True
                p_slots[sl_b, rl, cl] = pids[in_box]
        return y_slots, m_slots, p_slots

    def _fill_day_targets_inplace(
        self,
        t: int,
        r0: int,
        c0: int,
        ph: int,
        pw: int,
        y_all: np.ndarray,
        m_all: np.ndarray,
        y_diel: np.ndarray,
        m_diel: np.ndarray,
        y_mat: np.ndarray,
        m_mat: np.ndarray,
    ) -> None:
        r1, c1 = r0 + ph, c0 + pw
        for lookup, y_buf, m_buf in (
            (self.day_obs_all, y_all, m_all),
            (self.day_obs_diel, y_diel, m_diel),
            (self.day_obs_mat, y_mat, m_mat),
        ):
            item = lookup.get(int(t))
            if item is None:
                continue
            rr, cc, vals = item
            in_box = (rr >= r0) & (rr < r1) & (cc >= c0) & (cc < c1)
            if np.any(in_box):
                rl = rr[in_box] - r0
                cl = cc[in_box] - c0
                y_buf[0, rl, cl] = vals[in_box]
                m_buf[0, rl, cl] = True

    def _fill_day_slot_targets_inplace(
        self,
        t: int,
        r0: int,
        c0: int,
        ph: int,
        pw: int,
        y_slots: np.ndarray,
        m_slots: np.ndarray,
        p_slots: np.ndarray,
    ) -> None:
        item = self.day_obs_slots.get(int(t))
        if item is None:
            return
        r1, c1 = r0 + ph, c0 + pw
        sl_idx, rr, cc, vals, pids = item
        in_box = (rr >= r0) & (rr < r1) & (cc >= c0) & (cc < c1)
        if np.any(in_box):
            sl_b = sl_idx[in_box]
            rl = rr[in_box] - r0
            cl = cc[in_box] - c0
            y_slots[sl_b, rl, cl] = vals[in_box]
            m_slots[sl_b, rl, cl] = True
            p_slots[sl_b, rl, cl] = pids[in_box]

    def iter_train_patch_batches(
        self,
        epoch: int,
        batch_size: int = 16,
        max_days: int | None = None,
        margin: int = 2,
        drop_last: bool = True,
        pin_memory: bool = False,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Yield raw `(B, L, C_raw, P, P)` training patches buffered from sequential temporal slabs."""
        if len(self.active_days) == 0:
            return

        days = self.active_days
        if self.year_stratified:
            sampler = YearStratifiedDaySampler(
                self.dates,
                days,
                samples_per_epoch=len(days),
                seed=self.seed,
            )
            epoch_days = sampler.sample_epoch(epoch)
        else:
            rng0 = np.random.default_rng(self.seed + 1009 * int(epoch))
            epoch_days = rng0.permutation(days).astype(np.int32)

        if max_days is not None and len(epoch_days) > int(max_days):
            epoch_days = epoch_days[: int(max_days)]

        rng = np.random.default_rng(self.seed + 30011 * int(epoch) + 13)
        h, w = self.grid_shape
        p = min(self.patch_size, h, w)
        m_pad = min(int(margin), max(0, (p - 1) // 2))
        bs = max(1, int(batch_size))

        # Partition epoch_days by slab index and shuffle slab order
        slab_buckets: dict[int, list[int]] = {}
        for d in epoch_days.tolist():
            s_id = int(d) // self.slab_days
            slab_buckets.setdefault(s_id, []).append(int(d))
        slab_ids = list(slab_buckets.keys())
        rng.shuffle(slab_ids)

        slab_plans: list[tuple[int, int, int, list[int] | None, dict[int, int] | None, list[tuple[int, int, int]]]] = []
        for s_id in slab_ids:
            s_days = slab_buckets[s_id]
            s0 = s_id * self.slab_days
            s1 = min(self.n_days, s0 + self.slab_days)
            read_start = s0 - (self.seq_len - 1)

            # Build (day_t, r0, c0) items inside this slab (1 random-offset patch per day)
            rng.shuffle(s_days)
            items: list[tuple[int, int, int]] = []
            for t in s_days:
                rr, cc, _ = self.day_obs_all[t]
                pick = int(rng.integers(0, len(rr)))
                rs, cs = int(rr[pick]), int(cc[pick])
                r_lo = max(0, rs - p + 1 + m_pad)
                r_hi = min(h - p, rs - m_pad)
                if r_lo > r_hi:
                    r_lo = max(0, rs - p + 1)
                    r_hi = min(h - p, rs)
                c_lo = max(0, cs - p + 1 + m_pad)
                c_hi = min(w - p, cs - m_pad)
                if c_lo > c_hi:
                    c_lo = max(0, cs - p + 1)
                    c_hi = min(w - p, cs)
                r0 = r_lo if r_lo >= r_hi else int(rng.integers(r_lo, r_hi + 1))
                c0 = c_lo if c_lo >= c_hi else int(rng.integers(c_lo, c_hi + 1))
                items.append((t, r0, c0))

            unique_days = sorted({t for t, _, _ in items})
            if self.seq_len == 1 and len(unique_days) < int(0.75 * max(1, s1 - s0)):
                day_map = {d_val: idx for idx, d_val in enumerate(unique_days)}
                slab_plans.append((read_start, s1, len(unique_days), unique_days, day_map, items))
            else:
                slab_plans.append((read_start, s1, 0, None, None, items))

        def _load_slab(plan: tuple[int, int, int, list[int] | None, dict[int, int] | None, list[tuple[int, int, int]]]) -> np.ndarray:
            r_start, s_end, _, u_days, _, _ = plan
            if u_days is not None:
                return self._read_selected_days(u_days)
            return self._read_raw_days(r_start, s_end)

        if not slab_plans:
            return

        raw_dtype = np.float16 if self.use_fp16_cache else np.float32
        out_q: queue.Queue[dict[str, torch.Tensor] | BaseException | None] = queue.Queue(maxsize=4)
        stop_ev = threading.Event()

        def _put_item(item: dict[str, torch.Tensor] | BaseException | None) -> bool:
            while not stop_ev.is_set():
                try:
                    out_q.put(item, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def _producer() -> None:
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    plan_iter = iter(slab_plans)
                    first_plan = next(plan_iter)
                    next_fut = pool.submit(_load_slab, first_plan)
                    try:
                        cur_plan = first_plan
                        while next_fut is not None and not stop_ev.is_set():
                            raw_slab = next_fut.result()
                            nxt_plan = next(plan_iter, None)
                            next_fut = pool.submit(_load_slab, nxt_plan) if (nxt_plan is not None and not stop_ev.is_set()) else None
                            read_start, _, _, _, day_map, items = cur_plan

                            for b0 in range(0, len(items), bs):
                                if stop_ev.is_set():
                                    break
                                chunk = items[b0 : b0 + bs]
                                if drop_last and len(chunk) < bs:
                                    continue
                                cur_b = len(chunk)
                                raw_b = np.empty((cur_b, self.seq_len, self.n_raw, p, p), dtype=raw_dtype)
                                y_all_b = np.empty((cur_b, 1, p, p), dtype=np.float32)
                                m_all_b = np.empty((cur_b, 1, p, p), dtype=bool)
                                y_d_b = np.empty((cur_b, 1, p, p), dtype=np.float32)
                                m_d_b = np.empty((cur_b, 1, p, p), dtype=bool)
                                y_m_b = np.empty((cur_b, 1, p, p), dtype=np.float32)
                                m_m_b = np.empty((cur_b, 1, p, p), dtype=bool)
                                y_sl_b = np.empty((cur_b, self.max_slots, p, p), dtype=np.float32)
                                m_sl_b = np.empty((cur_b, self.max_slots, p, p), dtype=bool)
                                p_sl_b = np.empty((cur_b, self.max_slots, p, p), dtype=np.uint8)
                                r0_arr = np.empty(cur_b, dtype=np.int64)
                                c0_arr = np.empty(cur_b, dtype=np.int64)
                                t_arr = np.empty(cur_b, dtype=np.int64)

                                for i, (t, r0, c0) in enumerate(chunk):
                                    if day_map is not None:
                                        t_start = day_map[t]
                                        t_end = t_start + 1
                                    else:
                                        t_end = t - read_start + 1
                                        t_start = t_end - self.seq_len
                                    raw_b[i] = raw_slab[t_start:t_end, :, r0 : r0 + p, c0 : c0 + p]
                                    ya, ma, yd, md, ym, mm = self._build_day_targets(t, r0=r0, c0=c0, ph=p, pw=p)
                                    y_all_b[i] = ya
                                    m_all_b[i] = ma
                                    y_d_b[i] = yd
                                    m_d_b[i] = md
                                    y_m_b[i] = ym
                                    m_m_b[i] = mm
                                    ysl, msl, psl = self._build_day_slot_targets(t, r0=r0, c0=c0, ph=p, pw=p)
                                    y_sl_b[i] = ysl
                                    m_sl_b[i] = msl
                                    p_sl_b[i] = psl
                                    r0_arr[i] = r0
                                    c0_arr[i] = c0
                                    t_arr[i] = t

                                raw_t = torch.from_numpy(raw_b)
                                if pin_memory:
                                    raw_t = raw_t.pin_memory()
                                batch_out = {
                                    "day_idx": torch.from_numpy(t_arr),
                                    "r0": torch.from_numpy(r0_arr),
                                    "c0": torch.from_numpy(c0_arr),
                                    "raw_seq": raw_t,
                                    "y_all": torch.from_numpy(y_all_b),
                                    "mask_all": torch.from_numpy(m_all_b),
                                    "y_diel": torch.from_numpy(y_d_b),
                                    "mask_diel": torch.from_numpy(m_d_b),
                                    "y_mat": torch.from_numpy(y_m_b),
                                    "mask_mat": torch.from_numpy(m_m_b),
                                    "y_slots": torch.from_numpy(y_sl_b),
                                    "mask_slots": torch.from_numpy(m_sl_b),
                                    "prof_slots": torch.from_numpy(p_sl_b),
                                }
                                if not _put_item(batch_out):
                                    break
                            del raw_slab
                            if nxt_plan is not None:
                                cur_plan = nxt_plan
                    finally:
                        if next_fut is not None:
                            try:
                                next_fut.result()
                            except Exception:
                                pass
                _put_item(None)
            except BaseException as exc:
                _put_item(exc)

        prod = threading.Thread(target=_producer, daemon=True, name="patch-prefetch")
        prod.start()
        try:
            while True:
                item = out_q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_ev.set()
            while not out_q.empty():
                try:
                    out_q.get_nowait()
                except queue.Empty:
                    break
            prod.join(timeout=2.0)

    def _sample_epoch_patch_items(
        self,
        epoch: int,
        max_days: int | None = None,
        margin: int = 2,
        mix_across_slabs: bool = False,
    ) -> list[tuple[int, int, int]]:
        """Generate `(day_t, r0, c0)` patch coordinates for one epoch deterministically."""
        if len(self.active_days) == 0:
            return []
        days = self.active_days
        if self.year_stratified:
            sampler = YearStratifiedDaySampler(
                self.dates,
                days,
                samples_per_epoch=len(days),
                seed=self.seed,
            )
            epoch_days = sampler.sample_epoch(epoch)
        else:
            rng0 = np.random.default_rng(self.seed + 1009 * int(epoch))
            epoch_days = rng0.permutation(days).astype(np.int32)

        if max_days is not None and len(epoch_days) > int(max_days):
            epoch_days = epoch_days[: int(max_days)]

        rng = np.random.default_rng(self.seed + 30011 * int(epoch) + 13)
        h, w = self.grid_shape
        p = min(self.patch_size, h, w)
        m_pad = min(int(margin), max(0, (p - 1) // 2))

        slab_buckets: dict[int, list[int]] = {}
        for d in epoch_days.tolist():
            s_id = int(d) // self.slab_days
            slab_buckets.setdefault(s_id, []).append(int(d))
        slab_ids = list(slab_buckets.keys())
        rng.shuffle(slab_ids)

        items: list[tuple[int, int, int]] = []
        for s_id in slab_ids:
            s_days = slab_buckets[s_id]
            rng.shuffle(s_days)
            for t in s_days:
                rr, cc, _ = self.day_obs_all[t]
                pick = int(rng.integers(0, len(rr)))
                rs, cs = int(rr[pick]), int(cc[pick])
                r_lo = max(0, rs - p + 1 + m_pad)
                r_hi = min(h - p, rs - m_pad)
                if r_lo > r_hi:
                    r_lo = max(0, rs - p + 1)
                    r_hi = min(h - p, rs)
                c_lo = max(0, cs - p + 1 + m_pad)
                c_hi = min(w - p, cs - m_pad)
                if c_lo > c_hi:
                    c_lo = max(0, cs - p + 1)
                    c_hi = min(w - p, cs)
                r0 = r_lo if r_lo >= r_hi else int(rng.integers(r_lo, r_hi + 1))
                c0 = c_lo if c_lo >= c_hi else int(rng.integers(c_lo, c_hi + 1))
                items.append((t, r0, c0))

        if mix_across_slabs and len(items) > 1:
            perm = rng.permutation(len(items))
            items = [items[i] for i in perm.tolist()]
        return items

    def prefetch_patch_epochs(
        self,
        epochs: Sequence[int],
        max_days: int | None = None,
        margin: int = 2,
        chunk_days: int = 96,
        capture_days_map: dict[int, int] | None = None,
        capture_buf: np.ndarray | None = None,
    ) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Slice `K` independent `seq_len=1` training epochs of `(N, n_raw, P, P)` patches in one sequential sweep."""
        if self.seq_len != 1:
            raise ValueError(f"prefetch_patch_epochs requires seq_len == 1, got {self.seq_len}")
        ep_list = [int(ep) for ep in epochs]
        if not ep_list or len(self.active_days) == 0:
            return []

        h, w = self.grid_shape
        p = min(self.patch_size, h, w)
        patch_dtype = np.float16 if self.use_fp16_cache else np.float32
        do_capture = bool(capture_days_map and capture_buf is not None)

        per_ep_items: list[list[tuple[int, int, int]]] = []
        per_ep_patches: list[np.ndarray] = []
        day_to_targets: dict[int, list[tuple[int, int, int, int]]] = {}

        for ep_local, ep in enumerate(ep_list):
            items = self._sample_epoch_patch_items(ep, max_days=max_days, margin=margin, mix_across_slabs=True)
            per_ep_items.append(items)
            per_ep_patches.append(np.empty((len(items), self.n_raw, p, p), dtype=patch_dtype))
            for item_idx, (t, r0, c0) in enumerate(items):
                day_to_targets.setdefault(t, []).append((ep_local, item_idx, r0, c0))

        needed_day_set = set(day_to_targets.keys())
        if do_capture and capture_days_map is not None:
            needed_day_set.update(capture_days_map.keys())

        if needed_day_set:
            all_needed_days = sorted(needed_day_set)
            min_d, max_d = all_needed_days[0], all_needed_days[-1]
            c_len = max(1, int(chunk_days))
            n_base = self.n_base_raw
            extra_sl = self._extra_slice
            sel_idx = self.extra_sel_idx
            for d0 in range(min_d, max_d + 1, c_len):
                d1 = min(max_d + 1, d0 + c_len)
                # Skip empty chunks
                chunk_days_present = [t for t in range(d0, d1) if t in needed_day_set]
                if not chunk_days_present:
                    continue
                if self.use_fp16_cache and self.raw_mm is not None and len(chunk_days_present) >= int(0.6 * (d1 - d0)):
                    # Slice directly from base and extra memmaps to avoid allocating/copying a merged slab
                    base_slab = np.asarray(self.raw_mm[d0:d1], dtype=np.float16)
                    for t in chunk_days_present:
                        day_grid = base_slab[t - d0]
                        targets = day_to_targets.get(t)
                        if targets is not None:
                            for ep_local, item_idx, r0, c0 in targets:
                                per_ep_patches[ep_local][item_idx, :n_base] = day_grid[:, r0 : r0 + p, c0 : c0 + p]
                        if do_capture and capture_days_map is not None and capture_buf is not None:
                            cap_slot = capture_days_map.get(t)
                            if cap_slot is not None:
                                capture_buf[cap_slot, :n_base] = day_grid
                    del base_slab
                    if isinstance(self.raw_mm, np.memmap):
                        _madvise_memmap_range(self.raw_mm, d0, d1, getattr(mmap, "MADV_DONTNEED", 4))
                    for entry in self.sidecar_entries:
                        mm_e = entry["mm"]
                        r0_e, r1_e = entry["raw_start"], entry["raw_end"]
                        sl_e = entry["slice"]
                        sel_e = entry["sel_idx"]
                        extra_slab = np.asarray(mm_e[d0:d1], dtype=np.float16)
                        for t in chunk_days_present:
                            e_grid = extra_slab[t - d0]
                            e_sel = e_grid[sl_e] if sl_e is not None else e_grid[sel_e]
                            targets = day_to_targets.get(t)
                            if targets is not None:
                                for ep_local, item_idx, r0, c0 in targets:
                                    per_ep_patches[ep_local][item_idx, r0_e:r1_e] = e_sel[:, r0 : r0 + p, c0 : c0 + p]
                            if do_capture and capture_days_map is not None and capture_buf is not None:
                                cap_slot = capture_days_map.get(t)
                                if cap_slot is not None:
                                    capture_buf[cap_slot, r0_e:r1_e] = e_sel
                        del extra_slab
                        if isinstance(mm_e, np.memmap):
                            _madvise_memmap_range(mm_e, d0, d1, getattr(mmap, "MADV_DONTNEED", 4))
                else:
                    slab = self._read_selected_days(chunk_days_present)
                    for idx_d, t in enumerate(chunk_days_present):
                        day_grid = slab[idx_d]
                        targets = day_to_targets.get(t)
                        if targets is not None:
                            for ep_local, item_idx, r0, c0 in targets:
                                per_ep_patches[ep_local][item_idx] = day_grid[:, r0 : r0 + p, c0 : c0 + p]
                        if do_capture and capture_days_map is not None and capture_buf is not None:
                            cap_slot = capture_days_map.get(t)
                            if cap_slot is not None:
                                capture_buf[cap_slot] = day_grid
                    del slab

        results: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for ep, items, patches in zip(ep_list, per_ep_items, per_ep_patches):
            t_arr = np.asarray([it[0] for it in items], dtype=np.int64)
            r0_arr = np.asarray([it[1] for it in items], dtype=np.int64)
            c0_arr = np.asarray([it[2] for it in items], dtype=np.int64)
            results.append((ep, patches, t_arr, r0_arr, c0_arr))
        return results

    def iter_buffered_train_patch_batches(
        self,
        epochs: Sequence[int],
        batch_size: int = 16,
        max_days: int | None = None,
        margin: int = 2,
        drop_last: bool = True,
        pin_memory: bool = False,
        max_ram_gb: float = 1.6,
        capture_days_map: dict[int, int] | None = None,
        capture_buf: np.ndarray | None = None,
        target_mode: str = "all",
        max_epochs_per_block: int | None = None,
        async_batch_prep: bool = True,
    ) -> Iterator[tuple[int, Iterator[dict[str, torch.Tensor]]]]:
        """Yield `(epoch, batch_iterator)` buffering multiple epochs per sequential disk sweep under `max_ram_gb`."""
        t_mode = str(target_mode).strip().lower()
        if t_mode not in ("all", "slots", "binary", "single"):
            raise ValueError(f"Unsupported target_mode {target_mode!r}; expected 'all', 'slots', 'binary', or 'single'")
        need_all = t_mode in ("all", "single")
        need_bin = t_mode in ("all", "binary")
        need_slots = t_mode in ("all", "slots")

        ep_list = [int(ep) for ep in epochs]
        if not ep_list or len(self.active_days) == 0:
            return

        h, w = self.grid_shape
        p = min(self.patch_size, h, w)
        bs = max(1, int(batch_size))
        n_est = min(len(self.active_days), int(max_days)) if max_days is not None else len(self.active_days)
        elem_bytes = 2 if self.use_fp16_cache else 4
        bytes_per_epoch = max(1, n_est * self.n_raw * p * p * elem_bytes)
        k_block = max(1, min(len(ep_list), int((float(max_ram_gb) * (1024**3)) // bytes_per_epoch)))
        if max_epochs_per_block is not None and int(max_epochs_per_block) >= 1:
            k_block = max(1, min(k_block, int(max_epochs_per_block)))
        prefetch_trigger_rem = max(1, k_block // 2)

        use_pin = bool(pin_memory and torch.cuda.is_available())
        raw_dtype = torch.float16 if self.use_fp16_cache else torch.float32
        n_slots = 4 if async_batch_prep else 3
        slots: list[dict[str, Any]] = []
        for _ in range(n_slots):
            raw_t = torch.empty((bs, 1, self.n_raw, p, p), dtype=raw_dtype, pin_memory=use_pin)
            r0_t = torch.empty((bs,), dtype=torch.int64, pin_memory=use_pin)
            c0_t = torch.empty((bs,), dtype=torch.int64, pin_memory=use_pin)
            day_t = torch.empty((bs,), dtype=torch.int64, pin_memory=use_pin)
            sl_dict: dict[str, Any] = {
                "raw": raw_t,
                "raw_np": raw_t.numpy(),
                "r0": r0_t,
                "r0_np": r0_t.numpy(),
                "c0": c0_t,
                "c0_np": c0_t.numpy(),
                "day_idx": day_t,
                "day_idx_np": day_t.numpy(),
                "event": torch.cuda.Event() if use_pin else None,
            }
            if need_all or need_bin:
                ya_t = torch.empty((bs, 1, p, p), dtype=torch.float32, pin_memory=use_pin)
                ma_t = torch.empty((bs, 1, p, p), dtype=torch.bool, pin_memory=use_pin)
                yd_t = torch.empty((bs, 1, p, p), dtype=torch.float32, pin_memory=use_pin)
                md_t = torch.empty((bs, 1, p, p), dtype=torch.bool, pin_memory=use_pin)
                ym_t = torch.empty((bs, 1, p, p), dtype=torch.float32, pin_memory=use_pin)
                mm_t = torch.empty((bs, 1, p, p), dtype=torch.bool, pin_memory=use_pin)
                sl_dict.update(
                    {
                        "y_all": ya_t,
                        "y_all_np": ya_t.numpy(),
                        "mask_all": ma_t,
                        "mask_all_np": ma_t.numpy(),
                        "y_diel": yd_t,
                        "y_diel_np": yd_t.numpy(),
                        "mask_diel": md_t,
                        "mask_diel_np": md_t.numpy(),
                        "y_mat": ym_t,
                        "y_mat_np": ym_t.numpy(),
                        "mask_mat": mm_t,
                        "mask_mat_np": mm_t.numpy(),
                    }
                )
            if need_slots:
                ysl_t = torch.empty((bs, self.max_slots, p, p), dtype=torch.float32, pin_memory=use_pin)
                msl_t = torch.empty((bs, self.max_slots, p, p), dtype=torch.bool, pin_memory=use_pin)
                psl_t = torch.empty((bs, self.max_slots, p, p), dtype=torch.uint8, pin_memory=use_pin)
                sl_dict.update(
                    {
                        "y_slots": ysl_t,
                        "y_slots_np": ysl_t.numpy(),
                        "mask_slots": msl_t,
                        "mask_slots_np": msl_t.numpy(),
                        "prof_slots": psl_t,
                        "prof_slots_np": psl_t.numpy(),
                    }
                )
            slots.append(sl_dict)

        blocks = [ep_list[b_start : b_start + k_block] for b_start in range(0, len(ep_list), k_block)]
        bg_exec = ThreadPoolExecutor(max_workers=1) if len(blocks) > 1 else None
        buffered: list[Any] = []
        try:
            next_fut = (
                bg_exec.submit(
                    self.prefetch_patch_epochs,
                    blocks[0],
                    max_days=max_days,
                    margin=margin,
                    capture_days_map=capture_days_map,
                    capture_buf=capture_buf,
                )
                if bg_exec is not None
                else None
            )
            for b_i in range(len(blocks)):
                if next_fut is not None:
                    buffered = next_fut.result()
                    next_fut = None
                else:
                    buffered = self.prefetch_patch_epochs(
                        blocks[b_i],
                        max_days=max_days,
                        margin=margin,
                        capture_days_map=capture_days_map,
                        capture_buf=capture_buf,
                    )
                has_next = (b_i + 1) < len(blocks)
                while buffered:
                    ep_idx, patches, t_arr, r0_arr, c0_arr = buffered.pop(0)
                    # Trigger background prefetch of the next block once <= half of the current block remains
                    # so disk I/O overlaps GPU compute without doubling peak RAM usage.
                    if bg_exec is not None and has_next and next_fut is None and len(buffered) <= prefetch_trigger_rem:
                        next_fut = bg_exec.submit(
                            self.prefetch_patch_epochs,
                            blocks[b_i + 1],
                            max_days=max_days,
                            margin=margin,
                        )
                    holder = [patches]
                    del patches

                    def _fill_slot_batch(
                        sl: dict[str, Any],
                        _patches: np.ndarray,
                        _t_arr: np.ndarray,
                        _r0_arr: np.ndarray,
                        _c0_arr: np.ndarray,
                        b0: int,
                        cur_b: int,
                    ) -> dict[str, torch.Tensor]:
                        if sl["event"] is not None:
                            sl["event"].synchronize()
                        sl["raw_np"][:cur_b, 0] = _patches[b0 : b0 + cur_b]
                        sl["day_idx_np"][:cur_b] = _t_arr[b0 : b0 + cur_b]
                        sl["r0_np"][:cur_b] = _r0_arr[b0 : b0 + cur_b]
                        sl["c0_np"][:cur_b] = _c0_arr[b0 : b0 + cur_b]
                        if need_all or need_bin:
                            sl["y_all_np"][:cur_b].fill(0.0)
                            sl["mask_all_np"][:cur_b].fill(False)
                            sl["y_diel_np"][:cur_b].fill(0.0)
                            sl["mask_diel_np"][:cur_b].fill(False)
                            sl["y_mat_np"][:cur_b].fill(0.0)
                            sl["mask_mat_np"][:cur_b].fill(False)
                        if need_slots:
                            sl["y_slots_np"][:cur_b].fill(0.0)
                            sl["mask_slots_np"][:cur_b].fill(False)
                            sl["prof_slots_np"][:cur_b].fill(0)
                        for i in range(cur_b):
                            ti = int(_t_arr[b0 + i])
                            r0i = int(_r0_arr[b0 + i])
                            c0i = int(_c0_arr[b0 + i])
                            if need_all or need_bin:
                                self._fill_day_targets_inplace(
                                    ti,
                                    r0i,
                                    c0i,
                                    p,
                                    p,
                                    sl["y_all_np"][i],
                                    sl["mask_all_np"][i],
                                    sl["y_diel_np"][i],
                                    sl["mask_diel_np"][i],
                                    sl["y_mat_np"][i],
                                    sl["mask_mat_np"][i],
                                )
                            if need_slots:
                                self._fill_day_slot_targets_inplace(
                                    ti,
                                    r0i,
                                    c0i,
                                    p,
                                    p,
                                    sl["y_slots_np"][i],
                                    sl["mask_slots_np"][i],
                                    sl["prof_slots_np"][i],
                                )
                        out_b: dict[str, torch.Tensor] = {
                            "day_idx": sl["day_idx"][:cur_b],
                            "r0": sl["r0"][:cur_b],
                            "c0": sl["c0"][:cur_b],
                            "raw_seq": sl["raw"][:cur_b],
                        }
                        if need_all:
                            out_b["y_all"] = sl["y_all"][:cur_b]
                            out_b["mask_all"] = sl["mask_all"][:cur_b]
                        if need_bin:
                            out_b["y_diel"] = sl["y_diel"][:cur_b]
                            out_b["mask_diel"] = sl["mask_diel"][:cur_b]
                            out_b["y_mat"] = sl["y_mat"][:cur_b]
                            out_b["mask_mat"] = sl["mask_mat"][:cur_b]
                        if need_slots:
                            out_b["y_slots"] = sl["y_slots"][:cur_b]
                            out_b["mask_slots"] = sl["mask_slots"][:cur_b]
                            out_b["prof_slots"] = sl["prof_slots"][:cur_b]
                        return out_b

                    def _ep_iter(
                        _holder: list[np.ndarray] = holder,
                        _t_arr: np.ndarray = t_arr,
                        _r0_arr: np.ndarray = r0_arr,
                        _c0_arr: np.ndarray = c0_arr,
                    ) -> Iterator[dict[str, torch.Tensor]]:
                        _patches = _holder[0]
                        n_total = len(_t_arr)
                        use_async = bool(async_batch_prep and (n_total // bs) >= 4)
                        if not use_async:
                            slot_i = 0
                            try:
                                for b0 in range(0, n_total, bs):
                                    cur_b = min(bs, n_total - b0)
                                    if drop_last and cur_b < bs:
                                        continue
                                    sl = slots[slot_i]
                                    slot_i = (slot_i + 1) % n_slots
                                    out_b = _fill_slot_batch(sl, _patches, _t_arr, _r0_arr, _c0_arr, b0, cur_b)
                                    try:
                                        yield out_b
                                    finally:
                                        if sl["event"] is not None:
                                            sl["event"].record()
                            finally:
                                _holder.clear()
                            return

                        free_q: queue.Queue[int | None] = queue.Queue()
                        for s_idx in range(n_slots):
                            free_q.put(s_idx)
                        ready_q: queue.Queue[tuple[int, dict[str, torch.Tensor]] | tuple[str, Any]] = queue.Queue()
                        stop_evt = threading.Event()

                        def _prep_worker() -> None:
                            try:
                                for b0 in range(0, n_total, bs):
                                    if stop_evt.is_set():
                                        break
                                    cur_b = min(bs, n_total - b0)
                                    if drop_last and cur_b < bs:
                                        continue
                                    slot_i_w = free_q.get()
                                    if slot_i_w is None or stop_evt.is_set():
                                        break
                                    out_b_w = _fill_slot_batch(
                                        slots[slot_i_w], _patches, _t_arr, _r0_arr, _c0_arr, b0, cur_b
                                    )
                                    ready_q.put((slot_i_w, out_b_w))
                                ready_q.put(("__DONE__", None))
                            except BaseException as exc:
                                ready_q.put(("__ERR__", exc))

                        worker = threading.Thread(target=_prep_worker, daemon=True)
                        worker.start()
                        try:
                            while True:
                                item = ready_q.get()
                                tag = item[0]
                                if tag == "__DONE__":
                                    break
                                if tag == "__ERR__":
                                    raise item[1]
                                slot_i_c = int(tag)
                                sl_c = slots[slot_i_c]
                                try:
                                    yield item[1]
                                finally:
                                    if sl_c["event"] is not None:
                                        sl_c["event"].record()
                                    free_q.put(slot_i_c)
                        finally:
                            stop_evt.set()
                            free_q.put(None)
                            worker.join(timeout=5.0)
                            _holder.clear()

                    yield ep_idx, _ep_iter()
                    holder.clear()
                    del holder, t_arr, r0_arr, c0_arr
        finally:
            if bg_exec is not None:
                bg_exec.shutdown(wait=True, cancel_futures=True)
            del buffered
            gc.collect()

    def iter_full_grid_batches(
        self,
        days: Sequence[int] | np.ndarray,
        batch_size: int = 4,
        pin_memory: bool = False,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Stream full `(B, L, n_raw, H, W)` sequences sequentially via prefetched reads."""
        sorted_days = np.sort(np.unique(np.asarray(days, dtype=np.int32)))
        if sorted_days.size == 0:
            return
        bs = max(1, int(batch_size))
        use_pin = bool(pin_memory and torch.cuda.is_available())

        if self.seq_len == 1:
            h, w = self.grid_shape
            raw_dtype = torch.float16 if self.use_fp16_cache else torch.float32
            n_slots = 2
            grid_slots = _get_shared_eval_pin_slots(bs, self.n_raw, h, w, raw_dtype, use_pin, n_slots=n_slots)
            slot_i = 0
            chunks = [sorted_days[i : i + bs] for i in range(0, len(sorted_days), bs)]
            fg_map = self._fg_cache_map
            fg_buf = self._fg_cache_buf
            if (
                fg_map is not None
                and fg_buf is not None
                and all(int(d) in fg_map for d in sorted_days.tolist())
            ):
                for ch in chunks:
                    cur_b = len(ch)
                    sl = grid_slots[slot_i]
                    slot_i = (slot_i + 1) % n_slots
                    if sl["event"] is not None:
                        sl["event"].synchronize()
                    slot_ids = [fg_map[int(d)] for d in ch.tolist()]
                    s0 = slot_ids[0]
                    if cur_b > 1 and slot_ids == list(range(s0, s0 + cur_b)):
                        sl["raw_np"][:cur_b, 0] = fg_buf[s0 : s0 + cur_b]
                    else:
                        np.take(fg_buf, slot_ids, axis=0, out=sl["raw_np"][:cur_b, 0])
                    try:
                        yield {
                            "day_idx": torch.as_tensor(ch, dtype=torch.int64),
                            "raw_seq": sl["raw"][:cur_b],
                        }
                    finally:
                        if sl["event"] is not None:
                            sl["event"].record()
                return

            if len(chunks) <= 1:
                for ch in chunks:
                    cur_b = len(ch)
                    sl = grid_slots[0]
                    if sl["event"] is not None:
                        sl["event"].synchronize()
                    self._read_selected_days_into(ch, sl["raw_np"][:cur_b, 0])
                    try:
                        yield {
                            "day_idx": torch.as_tensor(ch, dtype=torch.int64),
                            "raw_seq": sl["raw"][:cur_b],
                        }
                    finally:
                        if sl["event"] is not None:
                            sl["event"].record()
                return

            # True zero-double-copy overlapped background staging directly into pinned eval slots
            free_q: queue.Queue[int | None] = queue.Queue()
            for s_idx in range(n_slots):
                free_q.put(s_idx)
            ready_q: queue.Queue[tuple[int, np.ndarray] | tuple[str, Any]] = queue.Queue()
            stop_evt = threading.Event()

            def _eval_prep_worker() -> None:
                try:
                    for ch in chunks:
                        if stop_evt.is_set():
                            break
                        s_w = free_q.get()
                        if s_w is None or stop_evt.is_set():
                            break
                        sl_w = grid_slots[s_w]
                        if sl_w["event"] is not None:
                            sl_w["event"].synchronize()
                        self._read_selected_days_into(ch, sl_w["raw_np"][: len(ch), 0])
                        ready_q.put((s_w, ch))
                    ready_q.put(("__DONE__", None))
                except BaseException as exc:
                    ready_q.put(("__ERR__", exc))

            worker = threading.Thread(target=_eval_prep_worker, daemon=True)
            worker.start()
            try:
                while True:
                    item = ready_q.get()
                    tag = item[0]
                    if tag == "__DONE__":
                        break
                    if tag == "__ERR__":
                        raise item[1]
                    s_c = int(tag)
                    ch_c = item[1]
                    sl_c = grid_slots[s_c]
                    try:
                        yield {
                            "day_idx": torch.as_tensor(ch_c, dtype=torch.int64),
                            "raw_seq": sl_c["raw"][: len(ch_c)],
                        }
                    finally:
                        if sl_c["event"] is not None:
                            sl_c["event"].record()
                        free_q.put(s_c)
            finally:
                stop_evt.set()
                free_q.put(None)
                worker.join(timeout=5.0)
            return

        slab_buckets: dict[int, list[int]] = {}
        for d in sorted_days.tolist():
            s_id = int(d) // self.slab_days
            slab_buckets.setdefault(s_id, []).append(int(d))

        buf_days: list[int] = []
        buf_seqs: list[np.ndarray] = []

        for s_id in sorted(slab_buckets.keys()):
            s0 = s_id * self.slab_days
            s1 = min(self.n_days, s0 + self.slab_days)
            read_start = s0 - (self.seq_len - 1)
            raw_slab = self._read_raw_days(read_start, s1)  # (T_slab, n_raw, H, W)
            for t_val in slab_buckets[s_id]:
                t_end = t_val - read_start + 1
                t_start = t_end - self.seq_len
                buf_days.append(t_val)
                buf_seqs.append(raw_slab[t_start:t_end].copy())
                if len(buf_days) == bs:
                    yield {
                        "day_idx": torch.as_tensor(buf_days, dtype=torch.int64),
                        "raw_seq": torch.from_numpy(np.stack(buf_seqs, axis=0)),
                    }
                    buf_days.clear()
                    buf_seqs.clear()
            del raw_slab

        if buf_days:
            yield {
                "day_idx": torch.as_tensor(buf_days, dtype=torch.int64),
                "raw_seq": torch.from_numpy(np.stack(buf_seqs, axis=0)),
            }


class PixelZGPUInputPreprocessor:
    """GPU Pixel-Z + forcing normalization, vectorized patch gather, and 3-bit D4 augmentation."""

    def __init__(
        self,
        ds: PixelZTemporalDataset,
        device: torch.device | str,
        channels_last: bool = False,
        use_amp: bool = False,
        shared_source: "PixelZGPUInputPreprocessor | None" = None,
    ) -> None:
        self.device = torch.device(device)
        self.ds = ds
        h, w = ds.grid_shape
        self.patch_size = ds.patch_size
        self.channels_last = bool(channels_last and self.device.type == "cuda")
        self.use_amp = bool(use_amp and self.device.type == "cuda")

        reuse = shared_source if (shared_source is not None and shared_source.device == self.device) else None
        self._zero = reuse._zero if reuse is not None else torch.zeros((), dtype=torch.float32, device=self.device)
        self.valid_land_mask = (
            reuse.valid_land_mask
            if reuse is not None
            else torch.from_numpy(ds.valid_land_mask.copy()).view(1, 1, h, w).to(self.device)
        )
        self.theta_sat = (
            reuse.theta_sat
            if reuse is not None
            else torch.from_numpy(ds.theta_sat.copy()).view(1, 1, h, w).to(self.device)
        )
        self.static_norm = torch.from_numpy(ds.static_norm.copy()).unsqueeze(0).to(self.device)  # (1, 8, H, W)
        self.prior_norm = torch.from_numpy(ds.prior_norm.copy()).unsqueeze(0).to(self.device)  # (1, 5, H, W)
        if self.channels_last:
            self.static_norm_cl = self.static_norm.contiguous(memory_format=torch.channels_last)
            self.prior_norm_cl = self.prior_norm.contiguous(memory_format=torch.channels_last)
        else:
            self.static_norm_cl = self.static_norm
            self.prior_norm_cl = self.prior_norm

        self.clim_mean = (
            reuse.clim_mean
            if reuse is not None
            else torch.from_numpy(ds.clim_mean.copy()).unsqueeze(0).to(self.device)
        )  # (1, 10, H, W)
        self.clim_inv_std = (
            reuse.clim_inv_std
            if reuse is not None
            else torch.from_numpy((1.0 / ds.clim_std).astype(np.float32)).unsqueeze(0).to(self.device)
        )

        has_offsets = bool(np.any(ds.raw_offsets != 0.0))
        if reuse is not None:
            self.raw_offsets = reuse.raw_offsets
        else:
            self.raw_offsets = (
                torch.tensor(ds.raw_offsets, dtype=torch.float32, device=self.device).view(1, -1, 1, 1, 1)
                if has_offsets
                else None
            )

        self.z_src_idx = (
            reuse.z_src_idx if reuse is not None else torch.tensor(ds.z_src_idx, dtype=torch.int64, device=self.device)
        )
        self.z_log1p_mask = (
            reuse.z_log1p_mask
            if reuse is not None
            else torch.tensor(ds.z_log1p_flags, dtype=torch.bool, device=self.device).view(1, -1, 1, 1, 1)
        )

        if ds.doy_sin_cos is not None:
            self.doy_table: torch.Tensor | None = (
                reuse.doy_table if reuse is not None else torch.from_numpy(ds.doy_sin_cos.copy()).to(self.device)
            )
            sp_idx = list(ds.frc_spatial_idx)
            self.frc_src_idx = (
                reuse.frc_src_idx
                if reuse is not None
                else torch.tensor(ds.frc_src_idx, dtype=torch.int64, device=self.device)
            )
            self.frc_log1p_mask = (
                reuse.frc_log1p_mask
                if reuse is not None
                else torch.tensor(
                    [ds.frc_log1p_flags[i] for i in sp_idx], dtype=torch.bool, device=self.device
                ).view(1, -1, 1, 1, 1)
            )
            self.frc_mean = torch.tensor(
                [ds.frc_means[i] for i in sp_idx], dtype=torch.float32, device=self.device
            ).view(1, -1, 1, 1, 1)
            self.frc_inv_std = torch.tensor(
                [ds.frc_inv_stds[i] for i in sp_idx], dtype=torch.float32, device=self.device
            ).view(1, -1, 1, 1, 1)
            self.doy_mean = torch.tensor(
                [ds.frc_means[12], ds.frc_means[13]], dtype=torch.float32, device=self.device
            ).view(1, 2, 1, 1, 1)
            self.doy_inv_std = torch.tensor(
                [ds.frc_inv_stds[12], ds.frc_inv_stds[13]], dtype=torch.float32, device=self.device
            ).view(1, 2, 1, 1, 1)
        else:
            self.doy_table = None
            self.frc_src_idx = (
                reuse.frc_src_idx
                if reuse is not None
                else torch.tensor(ds.frc_src_idx, dtype=torch.int64, device=self.device)
            )
            self.frc_log1p_mask = (
                reuse.frc_log1p_mask
                if reuse is not None
                else torch.tensor(ds.frc_log1p_flags, dtype=torch.bool, device=self.device).view(1, -1, 1, 1, 1)
            )
            self.frc_mean = torch.tensor(ds.frc_means, dtype=torch.float32, device=self.device).view(1, -1, 1, 1, 1)
            self.frc_inv_std = torch.tensor(ds.frc_inv_stds, dtype=torch.float32, device=self.device).view(1, -1, 1, 1, 1)
            self.doy_mean = None
            self.doy_inv_std = None

        self.smap_raw_pos = int(ds.smap_raw_pos)
        self.profile_weights = (
            reuse.profile_weights
            if reuse is not None
            else torch.from_numpy(ds.profile_weights.copy()).to(self.device)
        )
        self._ar_p = (
            reuse._ar_p if reuse is not None else torch.arange(self.patch_size, dtype=torch.int64, device=self.device)
        )

        self.n_extra = len(ds.extra_feature_channels)
        if self.n_extra > 0:
            self.extra_src_idx = (
                reuse.extra_src_idx
                if reuse is not None
                else torch.tensor(ds.extra_src_idx, dtype=torch.int64, device=self.device)
            )
            self.extra_log1p_mask = (
                reuse.extra_log1p_mask
                if reuse is not None
                else torch.tensor(ds.extra_log1p_flags, dtype=torch.bool, device=self.device).view(1, -1, 1, 1, 1)
            )
            self.extra_mean = torch.tensor(ds.extra_means, dtype=torch.float32, device=self.device).view(1, -1, 1, 1, 1)
            self.extra_inv_std = torch.tensor(ds.extra_inv_stds, dtype=torch.float32, device=self.device).view(1, -1, 1, 1, 1)
            pz_m_list = getattr(ds, "extra_pz_means", [])
            pz_i_list = getattr(ds, "extra_pz_inv_stds", [])
            pz_flags = [m is not None for m in pz_m_list]
            self.has_extra_pz = any(pz_flags)
            if self.has_extra_pz:
                self.extra_pz_mask: torch.Tensor | None = torch.tensor(
                    pz_flags, dtype=torch.bool, device=self.device
                ).view(1, -1, 1, 1, 1)
            else:
                self.extra_pz_mask = None
            if reuse is not None and getattr(reuse, "n_extra", 0) == self.n_extra and reuse.has_extra_pz == self.has_extra_pz:
                self.extra_pz_mean = reuse.extra_pz_mean
                self.extra_pz_inv_std = reuse.extra_pz_inv_std
            elif self.has_extra_pz:
                pz_m_full = np.stack(
                    [
                        m if m is not None else np.zeros((h, w), dtype=np.float32)
                        for m in pz_m_list
                    ],
                    axis=0,
                )
                pz_i_full = np.stack(
                    [
                        inv_s if inv_s is not None else np.ones((h, w), dtype=np.float32)
                        for inv_s in pz_i_list
                    ],
                    axis=0,
                )
                self.extra_pz_mean = torch.from_numpy(pz_m_full).unsqueeze(0).to(self.device)  # (1, E, H, W)
                self.extra_pz_inv_std = torch.from_numpy(pz_i_full).unsqueeze(0).to(self.device)
            else:
                self.extra_pz_mean = None
                self.extra_pz_inv_std = None

    def _normalize_extra(
        self,
        raw_cl: torch.Tensor,
        land_5d: torch.Tensor,
        rr: torch.Tensor | None = None,
        cc: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.n_extra == 0:
            return None
        e_raw = raw_cl.index_select(1, self.extra_src_idx)
        e_fin = torch.isfinite(e_raw)
        e_pos = torch.where(self.extra_log1p_mask, torch.log1p(torch.clamp(e_raw, min=0.0)), e_raw)
        if self.has_extra_pz and self.extra_pz_mean is not None and self.extra_pz_inv_std is not None:
            if rr is not None and cc is not None:
                em = self.extra_pz_mean[0, :, rr, cc].permute(1, 0, 2, 3).unsqueeze(2)
                ei = self.extra_pz_inv_std[0, :, rr, cc].permute(1, 0, 2, 3).unsqueeze(2)
            else:
                em = self.extra_pz_mean.unsqueeze(2)
                ei = self.extra_pz_inv_std.unsqueeze(2)
            if self.extra_pz_mask is not None:
                em = torch.where(self.extra_pz_mask, em, self.extra_mean)
                ei = torch.where(self.extra_pz_mask, ei, self.extra_inv_std)
            e_norm = (e_pos - em) * ei
        else:
            e_norm = (e_pos - self.extra_mean) * self.extra_inv_std
        return torch.where(land_5d & e_fin & torch.isfinite(e_norm), e_norm, self._zero)

    def _compute_doy_norm(
        self,
        day_idx: torch.Tensor | None,
        b_sz: int,
        l_len: int,
        hh: int,
        ww: int,
        land_5d: torch.Tensor,
        nb: bool,
    ) -> torch.Tensor:
        assert self.doy_table is not None and self.doy_mean is not None and self.doy_inv_std is not None
        if day_idx is None:
            d_base = torch.zeros((b_sz, 1), dtype=torch.int64, device=self.device)
        else:
            d_base = day_idx.to(self.device, non_blocking=nb).view(b_sz, 1)
        offsets = torch.arange(l_len - 1, -1, -1, dtype=torch.int64, device=self.device).view(1, l_len)
        d_seq = torch.clamp(d_base - offsets, min=0, max=self.doy_table.shape[0] - 1)
        doy_vals = self.doy_table[d_seq].permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)  # (B, 2, L, 1, 1)
        doy_norm = (doy_vals - self.doy_mean) * self.doy_inv_std
        return torch.where(land_5d, doy_norm.expand(-1, -1, -1, hh, ww), self._zero)

    @torch.no_grad()
    def transform_train_patch_batch(
        self,
        batch: dict[str, torch.Tensor],
        running_bias: torch.Tensor | None = None,
        spatial_augment: bool = True,
        station_dropout_prob: float = 0.20,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Normalize `(B, L, n_raw, P, P)` patch batch on GPU with vectorized gather and 3-bit D4 aug."""
        nb = self.device.type == "cuda"
        raw_seq = batch["raw_seq"].to(self.device, non_blocking=nb)  # (B, L, n_raw, P, P)
        raw_cl = raw_seq.permute(0, 2, 1, 3, 4).float()
        if self.raw_offsets is not None:
            raw_cl = raw_cl + self.raw_offsets
        b_sz, _, l_len, p_h, p_w = raw_cl.shape

        r0 = batch["r0"].to(self.device, non_blocking=nb)
        c0 = batch["c0"].to(self.device, non_blocking=nb)
        ar_h = self._ar_p if p_h == self.patch_size else torch.arange(p_h, dtype=torch.int64, device=self.device)
        ar_w = self._ar_p if p_w == self.patch_size else torch.arange(p_w, dtype=torch.int64, device=self.device)
        rr = r0[:, None, None] + ar_h[None, :, None]
        cc = c0[:, None, None] + ar_w[None, None, :]
        rr_map = rr.unsqueeze(1)
        cc_map = cc.unsqueeze(1)

        land_p = self.valid_land_mask[0, 0, rr, cc].unsqueeze(1)
        sat_p = self.theta_sat[0, 0, rr, cc].unsqueeze(1)
        stat_p = self.static_norm[0, :, rr, cc].permute(1, 0, 2, 3)
        prior_p = self.prior_norm[0, :, rr, cc].permute(1, 0, 2, 3)
        cm_p = self.clim_mean[0, :, rr, cc].permute(1, 0, 2, 3).unsqueeze(2)
        ci_p = self.clim_inv_std[0, :, rr, cc].permute(1, 0, 2, 3).unsqueeze(2)

        land_5d = land_p.unsqueeze(2)  # (B, 1, 1, P, P)

        # 1. Pixel-Z channels (10)
        z_raw = raw_cl.index_select(1, self.z_src_idx)
        z_fin = torch.isfinite(z_raw)
        z_pos = torch.where(self.z_log1p_mask, torch.log1p(torch.clamp(z_raw, min=0.0)), z_raw)
        z_norm = (z_pos - cm_p) * ci_p
        z_norm = torch.where(land_5d & z_fin & torch.isfinite(z_norm), z_norm, self._zero)

        # 2. Forcing channels (15)
        f_raw = raw_cl.index_select(1, self.frc_src_idx)
        f_fin = torch.isfinite(f_raw)
        f_pos = torch.where(self.frc_log1p_mask, torch.log1p(torch.clamp(f_raw, min=0.0)), f_raw)
        f_norm_sp = (f_pos - self.frc_mean) * self.frc_inv_std
        f_norm_sp = torch.where(land_5d & f_fin & torch.isfinite(f_norm_sp), f_norm_sp, self._zero)
        if self.doy_table is not None:
            doy_norm = self._compute_doy_norm(batch.get("day_idx"), b_sz, l_len, p_h, p_w, land_5d, nb)
            f_norm = torch.cat([f_norm_sp[:, :12], doy_norm, f_norm_sp[:, 12:]], dim=1)
        else:
            f_norm = f_norm_sp

        e_norm = self._normalize_extra(raw_cl, land_5d, rr=rr, cc=cc)
        x_seq = torch.cat([z_norm, f_norm, e_norm], dim=1) if e_norm is not None else torch.cat([z_norm, f_norm], dim=1)  # (B, C, L, P, P)

        sm_raw_t = raw_cl[:, self.smap_raw_pos : self.smap_raw_pos + 1, -1, :, :]
        sm_surface = torch.where(land_p & torch.isfinite(sm_raw_t), sm_raw_t, self._zero)
        sm_surface_z = z_norm[:, 0:1, -1, :, :]  # sm_surface_z is channel 0 of PIXEL_Z_CHANNELS

        has_all = ("y_all" in batch) and ("mask_all" in batch)
        y_all = batch["y_all"].to(self.device, non_blocking=nb) if has_all else None
        m_all = batch["mask_all"].to(self.device, non_blocking=nb) if has_all else None
        has_bin = ("y_diel" in batch) and ("mask_diel" in batch) and ("y_mat" in batch) and ("mask_mat" in batch)
        y_diel = batch["y_diel"].to(self.device, non_blocking=nb) if has_bin else None
        m_diel = batch["mask_diel"].to(self.device, non_blocking=nb) if has_bin else None
        y_mat = batch["y_mat"].to(self.device, non_blocking=nb) if has_bin else None
        m_mat = batch["mask_mat"].to(self.device, non_blocking=nb) if has_bin else None
        has_slots = ("y_slots" in batch) and ("mask_slots" in batch) and ("prof_slots" in batch)
        y_slots = batch["y_slots"].to(self.device, non_blocking=nb) if has_slots else None
        m_slots = batch["mask_slots"].to(self.device, non_blocking=nb) if has_slots else None
        prof_slots = batch["prof_slots"].to(self.device, non_blocking=nb) if has_slots else None

        rb_p: torch.Tensor | None = None
        if running_bias is not None:
            rb_dev = running_bias.to(self.device, non_blocking=nb)
            if rb_dev.ndim == 3:
                assert prof_slots is not None
                rb_p = rb_dev[prof_slots.long(), rr[:, None, :, :], cc[:, None, :, :]]
            else:
                rb_p = rb_dev[rr, cc].unsqueeze(1)

        if spatial_augment:
            is_sq = p_h == p_w
            fh4 = torch.rand((b_sz, 1, 1, 1), generator=generator, device=self.device) < 0.5
            fw4 = torch.rand((b_sz, 1, 1, 1), generator=generator, device=self.device) < 0.5
            tr4 = (
                (torch.rand((b_sz, 1, 1, 1), generator=generator, device=self.device) < 0.5)
                if is_sq
                else None
            )
            fh5 = fh4.unsqueeze(2)
            fw5 = fw4.unsqueeze(2)
            tr5 = tr4.unsqueeze(2) if tr4 is not None else None

            x_seq = torch.where(fh5, x_seq.flip(-2), x_seq)
            x_seq = torch.where(fw5, x_seq.flip(-1), x_seq)
            if tr5 is not None:
                x_seq = torch.where(tr5, x_seq.transpose(-2, -1), x_seq)

            def _aug4(t: torch.Tensor) -> torch.Tensor:
                t = torch.where(fh4, t.flip(-2), t)
                t = torch.where(fw4, t.flip(-1), t)
                if tr4 is not None:
                    t = torch.where(tr4, t.transpose(-2, -1), t)
                return t

            stat_p = _aug4(stat_p)
            prior_p = _aug4(prior_p)
            sat_p = _aug4(sat_p)
            land_p = _aug4(land_p)
            sm_surface = _aug4(sm_surface)
            sm_surface_z = _aug4(sm_surface_z)
            rr_map = _aug4(rr_map)
            cc_map = _aug4(cc_map)
            if y_all is not None and m_all is not None:
                y_all = _aug4(y_all)
                m_all = _aug4(m_all)
            if y_diel is not None and m_diel is not None and y_mat is not None and m_mat is not None:
                y_diel = _aug4(y_diel)
                m_diel = _aug4(m_diel)
                y_mat = _aug4(y_mat)
                m_mat = _aug4(m_mat)
            if y_slots is not None and m_slots is not None and prof_slots is not None:
                y_slots = _aug4(y_slots)
                m_slots = _aug4(m_slots)
                prof_slots = _aug4(prof_slots)
            if rb_p is not None:
                rb_p = _aug4(rb_p)

        drop_p = float(station_dropout_prob)
        if drop_p > 0.0:
            keep = torch.rand((b_sz, 1, p_h, p_w), generator=generator, device=self.device) >= drop_p
            if m_all is not None:
                m_all_drop = m_all & keep
                m_all = torch.where(m_all_drop.any(), m_all_drop, m_all)
            if m_diel is not None and m_mat is not None:
                m_diel_drop = m_diel & keep
                m_mat_drop = m_mat & keep
                m_diel = torch.where((m_diel_drop | m_mat).any(), m_diel_drop, m_diel)
                m_mat = torch.where((m_diel | m_mat_drop).any(), m_mat_drop, m_mat)
            if m_slots is not None:
                m_slots_drop = m_slots & keep
                m_slots = torch.where(m_slots_drop.any(), m_slots_drop, m_slots)

        if self.channels_last and l_len == 1:
            x_out = x_seq[:, :, 0, :, :].contiguous(memory_format=torch.channels_last)
            stat_out = stat_p.contiguous(memory_format=torch.channels_last)
            prior_out = prior_p.contiguous(memory_format=torch.channels_last)
        else:
            x_out = x_seq
            stat_out = stat_p
            prior_out = prior_p

        out_dict: dict[str, torch.Tensor] = {
            "x_seq": x_out,
            "x_static": stat_out,
            "x_prior": prior_out,
            "theta_sat": sat_p.contiguous(),
            "land_mask": land_p,
            "sm_surface": sm_surface,
            "sm_surface_z": sm_surface_z,
            "grid_row": rr_map,
            "grid_col": cc_map,
        }
        if y_all is not None and m_all is not None:
            out_dict["y_all"] = y_all
            out_dict["mask_all"] = m_all
        if y_diel is not None and m_diel is not None and y_mat is not None and m_mat is not None:
            out_dict["y_diel"] = y_diel
            out_dict["mask_diel"] = m_diel
            out_dict["y_mat"] = y_mat
            out_dict["mask_mat"] = m_mat
        if y_slots is not None and m_slots is not None and prof_slots is not None:
            out_dict["y_slots"] = y_slots
            out_dict["mask_slots"] = m_slots
            out_dict["prof_slots"] = prof_slots
        if rb_p is not None:
            out_dict["running_bias"] = rb_p
        return out_dict

    @torch.no_grad()
    def transform_full_grid_batch(
        self,
        raw_seq: torch.Tensor,
        day_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Normalize full-grid `(B, L, n_raw, H, W)` batch on GPU for validation/inference."""
        nb = self.device.type == "cuda"
        raw_cl = raw_seq.to(self.device, non_blocking=nb).permute(0, 2, 1, 3, 4).float()
        if self.raw_offsets is not None:
            raw_cl = raw_cl + self.raw_offsets
        b_sz, _, l_len, hh, ww = raw_cl.shape
        land_5d = self.valid_land_mask.unsqueeze(2)

        z_raw = raw_cl.index_select(1, self.z_src_idx)
        z_fin = torch.isfinite(z_raw)
        z_pos = torch.where(self.z_log1p_mask, torch.log1p(torch.clamp(z_raw, min=0.0)), z_raw)
        del z_raw
        z_norm = (z_pos - self.clim_mean.unsqueeze(2)) * self.clim_inv_std.unsqueeze(2)
        del z_pos
        z_norm = torch.where(land_5d & z_fin & torch.isfinite(z_norm), z_norm, self._zero)
        del z_fin

        f_raw = raw_cl.index_select(1, self.frc_src_idx)
        f_fin = torch.isfinite(f_raw)
        f_pos = torch.where(self.frc_log1p_mask, torch.log1p(torch.clamp(f_raw, min=0.0)), f_raw)
        del f_raw
        f_norm_sp = (f_pos - self.frc_mean) * self.frc_inv_std
        del f_pos
        f_norm_sp = torch.where(land_5d & f_fin & torch.isfinite(f_norm_sp), f_norm_sp, self._zero)
        del f_fin
        if self.doy_table is not None:
            doy_norm = self._compute_doy_norm(day_idx, b_sz, l_len, hh, ww, land_5d, nb)
            f_norm = torch.cat([f_norm_sp[:, :12], doy_norm, f_norm_sp[:, 12:]], dim=1)
            del doy_norm
        else:
            f_norm = f_norm_sp
        del f_norm_sp

        e_norm = self._normalize_extra(raw_cl, land_5d)
        sm_raw_t = raw_cl[:, self.smap_raw_pos : self.smap_raw_pos + 1, -1, :, :]
        del raw_cl
        sm_surface = torch.where(self.valid_land_mask & torch.isfinite(sm_raw_t), sm_raw_t, self._zero)
        del sm_raw_t

        x_seq = torch.cat([z_norm, f_norm, e_norm], dim=1) if e_norm is not None else torch.cat([z_norm, f_norm], dim=1)
        sm_surface_z = z_norm[:, 0:1, -1, :, :].clone()
        del z_norm, f_norm, e_norm

        if self.channels_last and l_len == 1:
            x_out = x_seq[:, :, 0, :, :].contiguous(memory_format=torch.channels_last)
            stat_out = self.static_norm_cl.expand(b_sz, -1, -1, -1)
            prior_out = self.prior_norm_cl.expand(b_sz, -1, -1, -1)
        elif self.use_amp and l_len > 1:
            x_out = x_seq.to(dtype=torch.float16)
            stat_out = self.static_norm.expand(b_sz, -1, -1, -1)
            prior_out = self.prior_norm.expand(b_sz, -1, -1, -1)
        else:
            x_out = x_seq
            stat_out = self.static_norm.expand(b_sz, -1, -1, -1)
            prior_out = self.prior_norm.expand(b_sz, -1, -1, -1)
        del x_seq

        return {
            "x_seq": x_out,
            "x_static": stat_out,
            "x_prior": prior_out,
            "theta_sat": self.theta_sat.expand(b_sz, -1, -1, -1),
            "land_mask": self.valid_land_mask,
            "sm_surface": sm_surface,
            "sm_surface_z": sm_surface_z,
        }

