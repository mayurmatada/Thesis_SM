"""Shared geospatial tensor helpers: reflection padding and masked 9 km block aggregation."""

from __future__ import annotations

import math
import threading
from typing import overload

import numpy as np
import torch
import torch.nn.functional as F


_DOMAIN_BLK_CACHE: dict[tuple[int, int, int, str], torch.Tensor] = {}
_DOMAIN_BLK_LOCK = threading.Lock()


def _get_domain_blk_cnt(h: int, w: int, block_size: int, device: torch.device) -> torch.Tensor:
    key = (int(h), int(w), int(block_size), str(device))
    cached = _DOMAIN_BLK_CACHE.get(key)
    if cached is not None:
        return cached
    h_b = int(math.ceil(h / block_size))
    w_b = int(math.ceil(w / block_size))
    pad_h = h_b * block_size - h
    pad_w = w_b * block_size - w
    domain_2d = torch.ones((h, w), device=device, dtype=torch.float32)
    if pad_h > 0 or pad_w > 0:
        domain_2d = F.pad(domain_2d, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
    dom_cnt = domain_2d.reshape(h_b, block_size, w_b, block_size).sum(dim=(-3, -1)).clamp(min=1.0).contiguous()
    with _DOMAIN_BLK_LOCK:
        _DOMAIN_BLK_CACHE[key] = dom_cnt
    return dom_cnt


class Precomputed9kmMask:
    """Pre-padded static 9 km land mask and block denominators on a target device."""

    def __init__(
        self,
        valid_mask: np.ndarray | torch.Tensor,
        block_size: int = 9,
        min_valid_frac: float = 0.5,
        device: torch.device | str = "cpu",
    ) -> None:
        dev = torch.device(device)
        vm = (
            valid_mask.to(device=dev, dtype=torch.bool)
            if isinstance(valid_mask, torch.Tensor)
            else torch.as_tensor(np.asarray(valid_mask, dtype=bool), device=dev, dtype=torch.bool)
        )
        if vm.ndim != 2:
            raise ValueError(f"Expected 2D valid_mask, got shape {tuple(vm.shape)}")
        self.h, self.w = int(vm.shape[0]), int(vm.shape[1])
        self.block_size = int(block_size)
        self.min_valid_frac = float(min_valid_frac)
        self.device = dev
        self.h_b = int(math.ceil(self.h / self.block_size))
        self.w_b = int(math.ceil(self.w / self.block_size))
        self.pad_h = self.h_b * self.block_size - self.h
        self.pad_w = self.w_b * self.block_size - self.w

        self.valid_2d = vm
        vm_pad = F.pad(vm.unsqueeze(0).unsqueeze(0), (0, self.pad_w, 0, self.pad_h), mode="constant", value=False)
        self.valid_pad_4d = vm_pad  # (1, 1, H_b*bs, W_b*bs)
        self.dom_cnt = _get_domain_blk_cnt(self.h, self.w, self.block_size, dev)  # (H_b, W_b)

        val_cnt = (
            vm_pad.to(dtype=torch.float32)
            .reshape(1, 1, self.h_b, self.block_size, self.w_b, self.block_size)
            .sum(dim=(-3, -1))
        )
        self.static_block_valid = ((val_cnt.squeeze(0).squeeze(0) > 0.0) & ((val_cnt.squeeze(0).squeeze(0) / self.dom_cnt) >= self.min_valid_frac)).contiguous()
        self.inv_static_cnt = torch.where(
            val_cnt > 0.0,
            1.0 / val_cnt.clamp(min=1.0),
            torch.zeros_like(val_cnt),
        ).contiguous()

    def aggregate(self, tensor: torch.Tensor, assume_finite: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute masked block mean `(B, ..., H_b, W_b)` and validity mask."""
        t = tensor.float()
        if t.ndim == 2:
            t4 = t.unsqueeze(0).unsqueeze(0)
        elif t.ndim == 3:
            t4 = t.unsqueeze(1)
        elif t.ndim == 4:
            t4 = t
        else:
            raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(t.shape)}")

        if self.pad_h > 0 or self.pad_w > 0:
            t_pad = F.pad(t4, (0, self.pad_w, 0, self.pad_h), mode="constant", value=0.0)
        else:
            t_pad = t4

        if assume_finite:
            clean = torch.where(self.valid_pad_4d, t_pad, torch.zeros((), device=t_pad.device, dtype=torch.float32))
            val_sum = clean.reshape(clean.shape[0], clean.shape[1], self.h_b, self.block_size, self.w_b, self.block_size).sum(dim=(-3, -1))
            mean = val_sum * self.inv_static_cnt
            bv = self.static_block_valid
            mean = torch.where(bv, mean, torch.zeros_like(mean))
            if tensor.ndim == 2:
                return mean.squeeze(0).squeeze(0), bv
            if tensor.ndim == 3:
                return mean.squeeze(1), bv
            return mean, bv

        m = self.valid_pad_4d & torch.isfinite(t_pad)
        clean = torch.where(m, t_pad, torch.zeros((), device=t_pad.device, dtype=torch.float32))
        val_sum = clean.reshape(clean.shape[0], clean.shape[1], self.h_b, self.block_size, self.w_b, self.block_size).sum(dim=(-3, -1))
        val_cnt = m.to(dtype=torch.float32).reshape(clean.shape[0], clean.shape[1], self.h_b, self.block_size, self.w_b, self.block_size).sum(dim=(-3, -1))
        bv_full = (val_cnt > 0.0) & ((val_cnt / self.dom_cnt) >= self.min_valid_frac)
        mean = torch.where(bv_full, val_sum / val_cnt.clamp(min=1.0), torch.zeros_like(val_sum))
        if tensor.ndim == 2:
            return mean.squeeze(0).squeeze(0), bv_full.squeeze(0).squeeze(0)
        if tensor.ndim == 3:
            return mean.squeeze(1), bv_full.any(dim=(0, 1))
        return mean, bv_full.any(dim=(0, 1))


def compute_pad_tuple(height: int, width: int, multiple: int = 16) -> tuple[int, int, int, int]:
    """Return `(pad_left, pad_right, pad_top, pad_bottom)` matching MasterGrid.pad_tuple."""
    if height < 1 or width < 1 or multiple < 1:
        raise ValueError(f"Invalid dimensions for padding: height={height}, width={width}, multiple={multiple}")
    h_pad = int(math.ceil(height / multiple) * multiple)
    w_pad = int(math.ceil(width / multiple) * multiple)
    dh = h_pad - height
    dw = w_pad - width
    return (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2)


def reflection_pad(
    x: torch.Tensor,
    multiple: int = 16,
) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """Reflection-pad a `(C, H, W)` or `(B, C, H, W)` tensor so H and W are divisible by `multiple`."""
    if x.ndim not in (3, 4):
        raise ValueError(f"Expected 3D or 4D tensor for reflection_pad, got shape {tuple(x.shape)}")
    h, w = int(x.shape[-2]), int(x.shape[-1])
    pad_tuple = compute_pad_tuple(h, w, multiple=multiple)
    if pad_tuple == (0, 0, 0, 0):
        return x, pad_tuple
    if x.ndim == 3:
        padded = F.pad(x.unsqueeze(0), pad_tuple, mode="reflect").squeeze(0)
    else:
        padded = F.pad(x, pad_tuple, mode="reflect")
    return padded, pad_tuple


def unpad_tensor(
    x: torch.Tensor,
    orig_shape: tuple[int, int],
    pad_tuple: tuple[int, int, int, int],
) -> torch.Tensor:
    """Slice padded tensor back to exact `orig_shape = (H, W)` (safe even when right/bottom pad is 0)."""
    orig_h, orig_w = int(orig_shape[0]), int(orig_shape[1])
    pad_left, _, pad_top, _ = pad_tuple
    return x[..., pad_top : pad_top + orig_h, pad_left : pad_left + orig_w]


def _prepare_torch_mask(valid_mask: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    mask = valid_mask.to(device=ref.device, dtype=torch.bool)
    if mask.ndim == 2:
        if ref.ndim == 2:
            return mask
        if ref.ndim == 3:
            return mask.unsqueeze(0)
        if ref.ndim == 4:
            return mask.unsqueeze(0).unsqueeze(0)
    if mask.ndim == 3 and ref.ndim == 4:
        return mask.unsqueeze(1)
    if mask.ndim != ref.ndim:
        raise ValueError(f"Cannot align mask shape {tuple(mask.shape)} to tensor shape {tuple(ref.shape)}")
    return mask


def aggregate_9km_torch(
    tensor: torch.Tensor,
    valid_mask: torch.Tensor,
    block_size: int = 9,
    min_valid_frac: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked `block_size x block_size` non-water block average on PyTorch tensors.

    Water / invalid pixels are sanitized via `torch.where` before summing so NaNs never propagate
    through forward values or autograd gradients. Edge remainder blocks normalize by the actual
    in-domain pixel count (`domain_count`), not `block_size**2`.
    """
    if tensor.ndim not in (2, 3, 4):
        raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(tensor.shape)}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    h, w = int(tensor.shape[-2]), int(tensor.shape[-1])
    h_b = int(math.ceil(h / block_size))
    w_b = int(math.ceil(w / block_size))
    pad_h = h_b * block_size - h
    pad_w = w_b * block_size - w

    mask_bool = _prepare_torch_mask(valid_mask, tensor)
    mask_bool = mask_bool & torch.isfinite(tensor)
    clean = torch.where(mask_bool, tensor.float(), torch.zeros_like(tensor, dtype=torch.float32))
    mask_f = mask_bool.to(dtype=torch.float32)

    if pad_h > 0 or pad_w > 0:
        clean = F.pad(clean, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        mask_f = F.pad(mask_f, (0, pad_w, 0, pad_h), mode="constant", value=0.0)

    lead = clean.shape[:-2]
    clean_blk = clean.reshape(*lead, h_b, block_size, w_b, block_size)
    mask_lead = mask_f.shape[:-2]
    mask_blk = mask_f.reshape(*mask_lead, h_b, block_size, w_b, block_size)

    val_sum = clean_blk.sum(dim=(-3, -1))
    val_cnt = mask_blk.sum(dim=(-3, -1))
    dom_cnt = _get_domain_blk_cnt(h, w, block_size, tensor.device)

    valid_frac = val_cnt / dom_cnt
    block_valid = (val_cnt > 0.0) & (valid_frac >= min_valid_frac)
    mean = val_sum / val_cnt.clamp(min=1.0)
    mean = torch.where(block_valid, mean, torch.zeros_like(mean))
    if valid_mask.ndim == 2 and block_valid.ndim > 2:
        block_valid_out = block_valid
        for _ in range(tensor.ndim - 2):
            block_valid_out = block_valid_out.any(dim=0)
    elif valid_mask.ndim == 3 and tensor.ndim == 4:
        block_valid_out = block_valid.any(dim=1)
    else:
        block_valid_out = block_valid
    return mean, block_valid_out


def aggregate_9km_numpy(
    arr: np.ndarray,
    valid_mask: np.ndarray,
    block_size: int = 9,
    min_valid_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Masked `block_size x block_size` non-water block average on NumPy arrays.

    Returns `(block_means_float32, block_valid_bool)` where invalid blocks are `np.nan`.
    """
    if arr.ndim not in (2, 3, 4):
        raise ValueError(f"Expected 2D, 3D, or 4D array, got shape {arr.shape}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    h, w = int(arr.shape[-2]), int(arr.shape[-1])
    h_b = int(math.ceil(h / block_size))
    w_b = int(math.ceil(w / block_size))
    pad_h = h_b * block_size - h
    pad_w = w_b * block_size - w

    mask_arr = np.asarray(valid_mask, dtype=bool)
    if mask_arr.ndim == 2 and arr.ndim > 2:
        mask_bc = np.broadcast_to(mask_arr, arr.shape)
    elif mask_arr.ndim == 3 and arr.ndim == 4:
        mask_bc = np.broadcast_to(mask_arr[:, None, :, :], arr.shape)
    else:
        mask_bc = np.broadcast_to(mask_arr, arr.shape)

    finite_mask = mask_bc & np.isfinite(arr)
    clean = np.where(finite_mask, arr.astype(np.float64, copy=False), 0.0)
    mask_f = finite_mask.astype(np.float64)
    domain_2d = np.ones((h, w), dtype=np.float64)

    if pad_h > 0 or pad_w > 0:
        pad_spec = [(0, 0)] * (arr.ndim - 2) + [(0, pad_h), (0, pad_w)]
        clean = np.pad(clean, pad_spec, mode="constant", constant_values=0.0)
        mask_f = np.pad(mask_f, pad_spec, mode="constant", constant_values=0.0)
        domain_2d = np.pad(domain_2d, [(0, pad_h), (0, pad_w)], mode="constant", constant_values=0.0)

    lead = clean.shape[:-2]
    val_sum = clean.reshape(*lead, h_b, block_size, w_b, block_size).sum(axis=(-3, -1))
    val_cnt = mask_f.reshape(*lead, h_b, block_size, w_b, block_size).sum(axis=(-3, -1))
    dom_cnt = np.maximum(domain_2d.reshape(h_b, block_size, w_b, block_size).sum(axis=(-3, -1)), 1.0)

    valid_frac = val_cnt / dom_cnt
    block_valid_full = (val_cnt > 0.0) & (valid_frac >= min_valid_frac)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(block_valid_full, val_sum / np.maximum(val_cnt, 1.0), np.nan).astype(np.float32)

    if mask_arr.ndim == 2 and arr.ndim > 2:
        # Collapse leading dimensions if valid_mask was spatial-only (2D); note per-element NaNs can still vary.
        block_valid_out = np.any(block_valid_full, axis=tuple(range(arr.ndim - 2)))
    elif mask_arr.ndim == 3 and arr.ndim == 4:
        block_valid_out = np.any(block_valid_full, axis=1)
    else:
        block_valid_out = block_valid_full
    return mean, block_valid_out


@overload
def aggregate_9km(
    data: torch.Tensor,
    valid_mask: torch.Tensor,
    block_size: int = 9,
    min_valid_frac: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def aggregate_9km(
    data: np.ndarray,
    valid_mask: np.ndarray,
    block_size: int = 9,
    min_valid_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]: ...


def aggregate_9km(
    data: torch.Tensor | np.ndarray,
    valid_mask: torch.Tensor | np.ndarray,
    block_size: int = 9,
    min_valid_frac: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[np.ndarray, np.ndarray]:
    """Unified masked `9 x 9` km block average operator for PyTorch tensors and NumPy arrays."""
    if isinstance(data, torch.Tensor):
        vm = valid_mask if isinstance(valid_mask, torch.Tensor) else torch.as_tensor(valid_mask, device=data.device)
        return aggregate_9km_torch(data, vm, block_size=block_size, min_valid_frac=min_valid_frac)
    vm_np = valid_mask.detach().cpu().numpy() if isinstance(valid_mask, torch.Tensor) else np.asarray(valid_mask)
    return aggregate_9km_numpy(np.asarray(data), vm_np, block_size=block_size, min_valid_frac=min_valid_frac)


def broadcast_9km_to_1km_numpy(
    block_arr: np.ndarray,
    orig_shape: tuple[int, int],
    block_size: int = 9,
) -> np.ndarray:
    """Repeat `(..., H_b, W_b)` block grid back to `(..., H, W)` 1 km resolution."""
    h, w = int(orig_shape[0]), int(orig_shape[1])
    up = np.repeat(np.repeat(block_arr, block_size, axis=-2), block_size, axis=-1)
    return up[..., :h, :w]


def broadcast_9km_to_1km_torch(
    block_tensor: torch.Tensor,
    orig_shape: tuple[int, int],
    block_size: int = 9,
) -> torch.Tensor:
    """Repeat `(..., H_b, W_b)` PyTorch block tensor back to `(..., H, W)` 1 km resolution."""
    h, w = int(orig_shape[0]), int(orig_shape[1])
    up = block_tensor.repeat_interleave(block_size, dim=-2).repeat_interleave(block_size, dim=-1)
    return up[..., :h, :w]


def residual_correct_1km_proxy(
    proxy_1km: np.ndarray,
    valid_mask: np.ndarray,
    block_size: int = 9,
) -> np.ndarray:
    """Compute mass-conserving residual `proxy_1km - mean_9km(proxy_1km)` on valid land pixels.

    Uses `min_valid_frac=0.0` so every valid land pixel (even in partial-land coastal/reservoir
    blocks) receives a finite zero-mean block residual; non-valid pixels are `np.nan`.
    """
    mask_2d = np.asarray(valid_mask, dtype=bool)
    block_mean, _ = aggregate_9km_numpy(proxy_1km, mask_2d, block_size=block_size, min_valid_frac=0.0)
    mean_1km = broadcast_9km_to_1km_numpy(block_mean, mask_2d.shape, block_size=block_size)
    mask_bc = np.broadcast_to(mask_2d, proxy_1km.shape) & np.isfinite(proxy_1km) & np.isfinite(mean_1km)
    with np.errstate(invalid="ignore"):
        delta = np.where(mask_bc, proxy_1km - mean_1km, np.nan).astype(np.float32)
    return delta


def block_majority_fold(
    spatial_folds: np.ndarray,
    valid_mask: np.ndarray,
    block_size: int = 9,
    min_valid_frac: float = 0.5,
    n_folds: int = 5,
) -> np.ndarray:
    """Assign each valid `block_size x block_size` block its majority spatial fold (`-1` if invalid)."""
    folds_2d = np.asarray(spatial_folds, dtype=np.int16)
    mask_2d = np.asarray(valid_mask, dtype=bool) & (folds_2d >= 0) & (folds_2d < n_folds)
    h, w = folds_2d.shape
    h_b = int(math.ceil(h / block_size))
    w_b = int(math.ceil(w / block_size))
    pad_h = h_b * block_size - h
    pad_w = w_b * block_size - w

    domain_2d = np.ones((h, w), dtype=np.float64)
    if pad_h > 0 or pad_w > 0:
        folds_pad = np.pad(folds_2d, [(0, pad_h), (0, pad_w)], mode="constant", constant_values=-1)
        mask_pad = np.pad(mask_2d, [(0, pad_h), (0, pad_w)], mode="constant", constant_values=False)
        dom_pad = np.pad(domain_2d, [(0, pad_h), (0, pad_w)], mode="constant", constant_values=0.0)
    else:
        folds_pad = folds_2d
        mask_pad = mask_2d
        dom_pad = domain_2d

    folds_blk = folds_pad.reshape(h_b, block_size, w_b, block_size)
    mask_blk = mask_pad.reshape(h_b, block_size, w_b, block_size)
    dom_cnt = np.maximum(dom_pad.reshape(h_b, block_size, w_b, block_size).sum(axis=(1, 3)), 1.0)
    val_cnt = mask_blk.sum(axis=(1, 3))
    valid_blk = (val_cnt > 0) & ((val_cnt / dom_cnt) >= min_valid_frac)

    counts = np.zeros((n_folds, h_b, w_b), dtype=np.int32)
    for k in range(n_folds):
        counts[k] = (mask_blk & (folds_blk == k)).sum(axis=(1, 3))

    maj = np.argmax(counts, axis=0).astype(np.int8)
    return np.where(valid_blk, maj, np.int8(-1))
