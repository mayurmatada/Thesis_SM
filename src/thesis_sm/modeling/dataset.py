"""Thread-safe shared memmap Dataset, ThreadPoolExecutor batch streamer, and year-stratified sampler."""

from __future__ import annotations

import json
import queue
import threading
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from thesis_sm.io_utils import apply_skew_transform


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

        self.dyn_mm = np.memmap(
            self.compiled_dir / "dynamic_base.dat",
            dtype=np.float32,
            mode="r",
            shape=(self.n_days, len(self.dyn_base_names), h, w),
        )
        self.lst_mm = np.memmap(
            self.compiled_dir / "lst_recon_4a.dat",
            dtype=np.float32,
            mode="r",
            shape=(self.n_days, len(self.lst_base_names), h, w),
        )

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


@dataclass
class _RawBufferSlot:
    dyn: torch.Tensor
    lst: torch.Tensor
    target: torch.Tensor | None
    dyn_np: np.ndarray
    lst_np: np.ndarray
    target_np: np.ndarray | None
    cuda_event: Any = None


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
    chunks = [idx_arr[i : i + bs] for i in range(0, len(idx_arr), bs)]
    if drop_last and chunks and len(chunks[-1]) < bs:
        chunks = chunks[:-1]
    if not chunks:
        return

    h, w = ds.grid_shape
    n_dyn = len(ds.dyn_indices)
    n_lst = len(ds.lst_indices)
    dyn_idx = np.asarray(ds.dyn_indices, dtype=np.intp)
    lst_idx = np.asarray(ds.lst_indices, dtype=np.intp)
    target_mm = ds.proxy_mm if ds.stage == "stage1" else (ds.ground_mm if ds.stage == "stage2" else None)
    dsmap_pos = ds.dsmap_local_pos
    dsmap_fill = ds.dsmap_day0_fill

    use_pin = bool(pin_memory and torch.cuda.is_available())
    n_workers = max(1, int(workers))
    n_prefetch = max(1, int(prefetch))
    ring_size = min(len(chunks), n_prefetch + 2)

    free_q: queue.Queue[_RawBufferSlot] = queue.Queue()
    for _ in range(ring_size):
        dyn_t = torch.empty((bs, n_dyn, h, w), dtype=torch.float32, pin_memory=use_pin)
        lst_t = torch.empty((bs, n_lst, h, w), dtype=torch.float32, pin_memory=use_pin)
        tgt_t = torch.empty((bs, 1, h, w), dtype=torch.float32, pin_memory=use_pin) if target_mm is not None else None
        evt = torch.cuda.Event() if use_pin else None
        free_q.put(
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

    def _fill_slot(slot: _RawBufferSlot, chunk: np.ndarray) -> tuple[_RawBufferSlot, np.ndarray, int]:
        if slot.cuda_event is not None:
            slot.cuda_event.synchronize()
        actual_b = int(len(chunk))
        for i, day_val in enumerate(chunk):
            t = int(day_val)
            slot.dyn_np[i] = ds.dyn_mm[t, dyn_idx]
            if t == 0 and dsmap_pos is not None:
                ds_slice = slot.dyn_np[i, dsmap_pos]
                slot.dyn_np[i, dsmap_pos] = np.where(np.isfinite(ds_slice), ds_slice, dsmap_fill)
            slot.lst_np[i] = ds.lst_mm[t, lst_idx]
            if slot.target_np is not None and target_mm is not None:
                slot.target_np[i, 0] = target_mm[t]
        if pad_to_batch_size and actual_b < bs:
            slot.dyn_np[actual_b:] = 0.0
            slot.lst_np[actual_b:] = 0.0
            if slot.target_np is not None:
                slot.target_np[actual_b:] = np.nan
        return slot, chunk, actual_b

    it = iter(chunks)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        q: deque[Any] = deque()
        for _ in range(min(n_prefetch, len(chunks))):
            chunk = next(it, None)
            if chunk is None:
                break
            q.append(pool.submit(_fill_slot, free_q.get(), chunk))

        try:
            while q:
                fut = q.popleft()
                slot, chunk, actual_b = fut.result()

                nxt = next(it, None)
                if nxt is not None:
                    q.append(pool.submit(_fill_slot, free_q.get(), nxt))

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
                    free_q.put(slot)
        finally:
            while q:
                try:
                    s, _, _ = q.popleft().result()
                    free_q.put(s)
                except Exception:
                    pass
