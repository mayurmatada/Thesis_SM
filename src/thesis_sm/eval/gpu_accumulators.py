"""GPU-resident streaming accumulators for 9 km mass conservation and porosity violations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from thesis_sm.modeling.spatial_ops import Precomputed9kmMask


class GPU9kmAccumulator:
    """Zero-sync GPU float64 accumulator matching `Streaming9kmAccumulator` across batches."""

    def __init__(
        self,
        valid_mask: np.ndarray | torch.Tensor,
        block_size: int = 9,
        min_valid_frac: float = 0.5,
        device: torch.device | str = "cpu",
        block_filter: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.block_size = int(block_size)
        self.min_valid_frac = float(min_valid_frac)
        self.mask_op = Precomputed9kmMask(
            valid_mask=valid_mask,
            block_size=self.block_size,
            min_valid_frac=self.min_valid_frac,
            device=self.device,
        )
        if block_filter is not None:
            bf = (
                block_filter.to(device=self.device, dtype=torch.bool)
                if isinstance(block_filter, torch.Tensor)
                else torch.as_tensor(np.asarray(block_filter, dtype=bool), device=self.device, dtype=torch.bool)
            )
            self.block_filter: torch.Tensor | None = bf.view(1, 1, self.mask_op.h_b, self.mask_op.w_b)
        else:
            self.block_filter = None

        self.n_blocks = torch.zeros((), dtype=torch.int64, device=self.device)
        self.sum_s = torch.zeros((), dtype=torch.float64, device=self.device)
        self.sum_s2 = torch.zeros((), dtype=torch.float64, device=self.device)
        self.sum_p = torch.zeros((), dtype=torch.float64, device=self.device)
        self.sum_p2 = torch.zeros((), dtype=torch.float64, device=self.device)
        self.sum_ps = torch.zeros((), dtype=torch.float64, device=self.device)
        self.sum_err = torch.zeros((), dtype=torch.float64, device=self.device)
        self.sum_err2 = torch.zeros((), dtype=torch.float64, device=self.device)

    @staticmethod
    def _to_4d(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 2:
            return t.unsqueeze(0).unsqueeze(0)
        if t.ndim == 3:
            return t.unsqueeze(1)
        if t.ndim == 4:
            return t
        raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(t.shape)}")

    def _agg_per_sample(self, tensor_4d: torch.Tensor, assume_finite: bool) -> tuple[torch.Tensor, torch.Tensor]:
        t = tensor_4d.float()
        if self.mask_op.pad_h > 0 or self.mask_op.pad_w > 0:
            t_pad = F.pad(t, (0, self.mask_op.pad_w, 0, self.mask_op.pad_h), mode="constant", value=0.0)
        else:
            t_pad = t

        b, c = int(t_pad.shape[0]), int(t_pad.shape[1])
        h_b, w_b, bs = self.mask_op.h_b, self.mask_op.w_b, self.block_size
        if assume_finite:
            clean = torch.where(self.mask_op.valid_pad_4d, t_pad, torch.zeros((), device=t_pad.device, dtype=torch.float32))
            val_sum = clean.reshape(b, c, h_b, bs, w_b, bs).sum(dim=(-3, -1))
            mean = val_sum * self.mask_op.inv_static_cnt
            bv = self.mask_op.static_block_valid.view(1, 1, h_b, w_b).expand(b, c, h_b, w_b)
            return mean, bv

        m = self.mask_op.valid_pad_4d & torch.isfinite(t_pad)
        clean = torch.where(m, t_pad, torch.zeros((), device=t_pad.device, dtype=torch.float32))
        val_sum = clean.reshape(b, c, h_b, bs, w_b, bs).sum(dim=(-3, -1))
        val_cnt = m.to(dtype=torch.float32).reshape(b, c, h_b, bs, w_b, bs).sum(dim=(-3, -1))
        bv = (val_cnt > 0.0) & ((val_cnt / self.mask_op.dom_cnt) >= self.min_valid_frac)
        mean = val_sum / val_cnt.clamp(min=1.0)
        return mean, bv

    @torch.no_grad()
    def update(
        self,
        pred_chunk: torch.Tensor,
        smap_chunk: torch.Tensor,
        assume_finite: bool = False,
    ) -> None:
        """Accumulate 9 km block statistics from `(B, 1, H, W)` or `(B, H, W)` GPU/CPU tensors."""
        p4 = self._to_4d(pred_chunk.to(device=self.device))
        s4 = self._to_4d(smap_chunk.to(device=self.device))
        pred_blk, valid_p = self._agg_per_sample(p4, assume_finite=assume_finite)
        smap_blk, valid_s = self._agg_per_sample(s4, assume_finite=assume_finite)

        both = valid_p & valid_s
        if not assume_finite:
            both = both & torch.isfinite(pred_blk) & torch.isfinite(smap_blk)
        if self.block_filter is not None:
            both = both & self.block_filter

        both_f = both.to(dtype=torch.float64)
        p_d = torch.where(both, pred_blk.to(dtype=torch.float64), torch.zeros((), dtype=torch.float64, device=self.device))
        s_d = torch.where(both, smap_blk.to(dtype=torch.float64), torch.zeros((), dtype=torch.float64, device=self.device))
        err = p_d - s_d

        self.n_blocks += both.sum(dtype=torch.int64)
        self.sum_s += s_d.sum()
        self.sum_s2 += (s_d * s_d).sum()
        self.sum_p += p_d.sum()
        self.sum_p2 += (p_d * p_d).sum()
        self.sum_ps += (p_d * s_d).sum()
        self.sum_err += err.sum()
        self.sum_err2 += (err * err).sum()
        del both_f

    def finalize(self) -> dict[str, float | int]:
        """Compute exact `n_blocks`, `r2_9km`, `rmse_9km`, `bias_9km`, and `pearson_r_9km`."""
        n = int(self.n_blocks.item())
        if n == 0:
            return {
                "n_blocks": 0,
                "r2_9km": float("nan"),
                "rmse_9km": float("nan"),
                "bias_9km": float("nan"),
                "pearson_r_9km": float("nan"),
            }

        sum_s = float(self.sum_s.item())
        sum_s2 = float(self.sum_s2.item())
        sum_p = float(self.sum_p.item())
        sum_p2 = float(self.sum_p2.item())
        sum_ps = float(self.sum_ps.item())
        sum_err = float(self.sum_err.item())
        sum_err2 = float(self.sum_err2.item())

        rmse = float(math.sqrt(max(0.0, sum_err2 / n)))
        bias = float(sum_err / n)
        sst = max(0.0, sum_s2 - (sum_s * sum_s) / n)
        sse = max(0.0, sum_err2)
        r2 = float(1.0 - sse / sst) if sst > 1e-12 else (1.0 if sse <= 1e-12 else float("nan"))

        var_p_sum = max(0.0, sum_p2 - (sum_p * sum_p) / n)
        den = math.sqrt(var_p_sum * sst)
        if n >= 2 and den > 1e-12:
            cov_sum = sum_ps - (sum_p * sum_s) / n
            r = float(np.clip(cov_sum / den, -1.0, 1.0))
        else:
            r = float("nan")

        return {
            "n_blocks": n,
            "r2_9km": r2,
            "rmse_9km": rmse,
            "bias_9km": bias,
            "pearson_r_9km": r,
        }


class GPUPorosityAccumulator:
    """Zero-sync GPU accumulator matching `StreamingPorosityAccumulator` across batches."""

    def __init__(
        self,
        theta_sat: np.ndarray | torch.Tensor,
        valid_mask: np.ndarray | torch.Tensor,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        vm = (
            valid_mask.to(device=self.device, dtype=torch.bool)
            if isinstance(valid_mask, torch.Tensor)
            else torch.as_tensor(np.asarray(valid_mask, dtype=bool), device=self.device, dtype=torch.bool)
        )
        sat = (
            theta_sat.to(device=self.device, dtype=torch.float32)
            if isinstance(theta_sat, torch.Tensor)
            else torch.as_tensor(np.asarray(theta_sat, dtype=np.float32), device=self.device, dtype=torch.float32)
        )
        if vm.ndim != 2 or sat.ndim != 2:
            raise ValueError(f"Expected 2D valid_mask and theta_sat, got {tuple(vm.shape)}, {tuple(sat.shape)}")

        h, w = int(vm.shape[0]), int(vm.shape[1])
        self.sat_ok_mask = (vm & torch.isfinite(sat)).view(1, 1, h, w)
        self.sat = torch.where(self.sat_ok_mask, sat.view(1, 1, h, w), torch.zeros((), dtype=torch.float32, device=self.device))

        self.n_valid = torch.zeros((), dtype=torch.int64, device=self.device)
        self.n_below = torch.zeros((), dtype=torch.int64, device=self.device)
        self.n_above = torch.zeros((), dtype=torch.int64, device=self.device)
        self.n_viol = torch.zeros((), dtype=torch.int64, device=self.device)
        self.max_undershoot = torch.zeros((), dtype=torch.float64, device=self.device)
        self.max_overshoot = torch.zeros((), dtype=torch.float64, device=self.device)

    @torch.no_grad()
    def update(self, pred_chunk: torch.Tensor, assume_finite: bool = False) -> None:
        """Accumulate porosity bound violations over `(B, 1, H, W)` or `(B, H, W)` tensors."""
        p = pred_chunk.to(device=self.device, dtype=torch.float32)
        if p.ndim == 2:
            p = p.unsqueeze(0).unsqueeze(0)
        elif p.ndim == 3:
            p = p.unsqueeze(1)
        elif p.ndim != 4:
            raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(p.shape)}")

        ok = self.sat_ok_mask if assume_finite else (self.sat_ok_mask & torch.isfinite(p))
        p_clean = torch.where(ok, p, torch.zeros((), dtype=torch.float32, device=self.device))
        below = ok & (p_clean < 0.0)
        above = ok & (p_clean > self.sat)

        self.n_valid += ok.expand_as(p_clean).sum(dtype=torch.int64)
        self.n_below += below.sum(dtype=torch.int64)
        self.n_above += above.sum(dtype=torch.int64)
        self.n_viol += (below | above).sum(dtype=torch.int64)

        under = torch.where(ok, torch.clamp(-p_clean, min=0.0), torch.zeros((), dtype=torch.float32, device=self.device))
        over = torch.where(ok, torch.clamp(p_clean - self.sat, min=0.0), torch.zeros((), dtype=torch.float32, device=self.device))
        self.max_undershoot = torch.maximum(self.max_undershoot, under.max().to(dtype=torch.float64))
        self.max_overshoot = torch.maximum(self.max_overshoot, over.max().to(dtype=torch.float64))

    def finalize(self) -> dict[str, float | int]:
        """Return exact violation counts, fractions, and maximum over/undershoot."""
        n_valid = int(self.n_valid.item())
        if n_valid == 0:
            return {
                "n_valid": 0,
                "frac_below_zero": float("nan"),
                "frac_above_sat": float("nan"),
                "frac_total_violation": float("nan"),
                "max_undershoot": float("nan"),
                "max_overshoot": float("nan"),
            }
        n_below = int(self.n_below.item())
        n_above = int(self.n_above.item())
        n_viol = int(self.n_viol.item())
        return {
            "n_valid": n_valid,
            "frac_below_zero": float(n_below / n_valid),
            "frac_above_sat": float(n_above / n_valid),
            "frac_total_violation": float(n_viol / n_valid),
            "max_undershoot": float(self.max_undershoot.item()),
            "max_overshoot": float(self.max_overshoot.item()),
        }
