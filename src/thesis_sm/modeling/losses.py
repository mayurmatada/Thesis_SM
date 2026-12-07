"""Stage 1 (Huber + masked SSIM) and Stage 2 (4-component physics/ubRMSE composite) loss functions."""

from __future__ import annotations

import math
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F

from thesis_sm.modeling.spatial_ops import aggregate_9km_torch

_GAUSSIAN_KERNEL_CACHE: dict[tuple[int, float, int, str], torch.Tensor] = {}
_GAUSSIAN_CACHE_LOCK = threading.Lock()


def _gaussian_window_2d(window_size: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
    key = (int(window_size), float(sigma), int(channels), str(device))
    cached = _GAUSSIAN_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - (window_size - 1) / 2.0
    g1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    g2d = g2d / g2d.sum()
    kernel = g2d.view(1, 1, window_size, window_size).expand(channels, 1, window_size, window_size).contiguous()
    with _GAUSSIAN_CACHE_LOCK:
        _GAUSSIAN_KERNEL_CACHE[key] = kernel
    return kernel


def _align_mask(mask: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    m = mask.to(device=ref.device, dtype=torch.bool)
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    return m.expand_as(ref)


def masked_ssim_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 0.5,
) -> torch.Tensor:
    """Compute `1 - SSIM` strictly over `mask == True` pixels using normalized Gaussian convolution."""
    with torch.amp.autocast(device_type=pred.device.type, enabled=False):
        m_bool = _align_mask(mask, pred)
        p = torch.where(m_bool, pred.float(), torch.zeros_like(pred, dtype=torch.float32))
        y = torch.where(m_bool, target.float(), torch.zeros_like(target, dtype=torch.float32))
        m_f = m_bool.to(dtype=torch.float32)

        c = int(p.shape[1])
        pad = window_size // 2
        kernel = _gaussian_window_2d(window_size, sigma=sigma, channels=c, device=p.device)

        w_sum = F.conv2d(m_f, kernel, padding=pad, groups=c).clamp(min=1e-6)
        mu_x = F.conv2d(p, kernel, padding=pad, groups=c) / w_sum
        mu_y = F.conv2d(y, kernel, padding=pad, groups=c) / w_sum

        sigma_x2 = (F.conv2d(p * p, kernel, padding=pad, groups=c) / w_sum - mu_x * mu_x).clamp(min=0.0)
        sigma_y2 = (F.conv2d(y * y, kernel, padding=pad, groups=c) / w_sum - mu_y * mu_y).clamp(min=0.0)
        sigma_xy = F.conv2d(p * y, kernel, padding=pad, groups=c) / w_sum - mu_x * mu_y

        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
        den = ((mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2)).clamp(min=1e-12)
        ssim_map = (num / den).clamp(min=-1.0, max=1.0)

        loss_map = torch.where(m_bool, 1.0 - ssim_map, torch.zeros_like(ssim_map))
        return loss_map.sum() / m_f.sum().clamp(min=1.0)


class Stage1HuberSSIMLoss(nn.Module):
    """Stage 1 masked Huber + weighted masked SSIM loss on `land_mask & train_folds`."""

    def __init__(
        self,
        huber_delta: float = 0.02,
        w_ssim: float = 0.15,
        ssim_window_size: int = 11,
        ssim_sigma: float = 1.5,
        ssim_data_range: float = 0.5,
    ) -> None:
        super().__init__()
        self.huber_delta = float(huber_delta)
        self.w_ssim = float(w_ssim)
        self.ssim_window_size = int(ssim_window_size)
        self.ssim_sigma = float(ssim_sigma)
        self.ssim_data_range = float(ssim_data_range)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            m_bool = _align_mask(mask, pred)
            m_f = m_bool.to(dtype=torch.float32)
            denom = m_f.sum().clamp(min=1.0)
            p = torch.where(m_bool, pred.float(), torch.zeros_like(pred, dtype=torch.float32))
            y = torch.where(m_bool, target.float(), torch.zeros_like(target, dtype=torch.float32))
            huber_elem = F.huber_loss(p, y, reduction="none", delta=self.huber_delta)
            loss_huber = (huber_elem * m_f).sum() / denom
            loss_ssim = (
                masked_ssim_loss(
                    p,
                    y,
                    m_bool,
                    window_size=self.ssim_window_size,
                    sigma=self.ssim_sigma,
                    data_range=self.ssim_data_range,
                )
                if self.w_ssim > 0.0
                else torch.zeros((), device=pred.device, dtype=torch.float32)
            )
            total = loss_huber + self.w_ssim * loss_ssim
            return total, {
                "loss_total": total.detach(),
                "loss_huber": loss_huber.detach(),
                "loss_ssim": loss_ssim.detach(),
            }


class StationRunningBiasTracker(nn.Module):
    """Detached `(H, W)` or `(N_prof, H, W)` per-station-pixel running residual bias for ubRMSE loss."""

    def __init__(
        self,
        grid_shape: tuple[int, int],
        momentum: float = 0.95,
        num_profiles: int | None = None,
    ) -> None:
        super().__init__()
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        self.grid_shape = (int(grid_shape[0]), int(grid_shape[1]))
        self.momentum = float(momentum)
        self.num_profiles = None if num_profiles is None else int(num_profiles)
        buf_shape: tuple[int, ...] = (
            self.grid_shape
            if self.num_profiles is None
            else (self.num_profiles, self.grid_shape[0], self.grid_shape[1])
        )
        self.register_buffer("bias_map", torch.zeros(buf_shape, dtype=torch.float32))
        self.register_buffer("initialized", torch.zeros(buf_shape, dtype=torch.bool))

    @torch.no_grad()
    def reset(self) -> None:
        self.bias_map.zero_()
        self.initialized.zero_()

    @torch.no_grad()
    def set_epoch_biases(self, sum_err_hw: torch.Tensor, count_hw: torch.Tensor) -> None:
        """Initialize exact per-station-pixel running biases from an epoch-start training pass."""
        cnt = count_hw.to(device=self.bias_map.device, dtype=torch.float32)
        err_sum = sum_err_hw.to(device=self.bias_map.device, dtype=torch.float32)
        has_obs = cnt > 0.0
        mean_err = torch.where(has_obs, err_sum / cnt.clamp(min=1.0), torch.zeros_like(err_sum))
        self.bias_map.copy_(mean_err)
        self.initialized.copy_(has_obs)

    @torch.no_grad()
    def update_batch(
        self,
        theta_hat: torch.Tensor,
        y_ground: torch.Tensor,
        station_mask: torch.Tensor,
    ) -> None:
        """EMA-update per-station-pixel biases from a training micro-batch without gradients."""
        m_bool = station_mask.to(device=self.bias_map.device, dtype=torch.bool)
        if m_bool.ndim == 4:
            m_bool = m_bool.squeeze(1)
        pred_3d = theta_hat.detach().to(device=self.bias_map.device, dtype=torch.float32)
        y_3d = y_ground.detach().to(device=self.bias_map.device, dtype=torch.float32)
        if pred_3d.ndim == 4:
            pred_3d = pred_3d.squeeze(1)
        if y_3d.ndim == 4:
            y_3d = y_3d.squeeze(1)

        err = torch.where(m_bool, pred_3d - y_3d, torch.zeros_like(pred_3d))
        cnt = m_bool.to(dtype=torch.float32).sum(dim=0)
        has_obs = cnt > 0.0
        batch_mean = err.sum(dim=0) / cnt.clamp(min=1.0)
        init_update = has_obs & self.initialized
        first_update = has_obs & (~self.initialized)

        updated = torch.where(
            init_update,
            self.momentum * self.bias_map + (1.0 - self.momentum) * batch_mean,
            self.bias_map,
        )
        updated = torch.where(first_update, batch_mean, updated)
        self.bias_map.copy_(updated)
        self.initialized.logical_or_(has_obs)

    def get_bias_map(self, device: torch.device | None = None) -> torch.Tensor:
        out = self.bias_map.detach()
        if device is not None and out.device != device:
            out = out.to(device=device)
        return out


class Stage2CompositeLoss(nn.Module):
    """Stage 2 composite loss: station Huber + 9 km mass + anomaly ubRMSE + porosity bounds + TV/L2."""

    def __init__(
        self,
        huber_delta: float = 0.02,
        lambda_mass: float = 0.5,
        lambda_anom: float = 0.5,
        lambda_bnd: float = 1.0,
        block_size: int = 9,
        min_valid_frac_9km: float = 0.5,
        lambda_station: float = 1.0,
        lambda_tv: float = 0.0,
        lambda_delta: float = 0.0,
    ) -> None:
        super().__init__()
        self.huber_delta = float(huber_delta)
        self.lambda_mass = float(lambda_mass)
        self.lambda_anom = float(lambda_anom)
        self.lambda_bnd = float(lambda_bnd)
        self.block_size = int(block_size)
        self.min_valid_frac_9km = float(min_valid_frac_9km)
        self.lambda_station = float(lambda_station)
        self.lambda_tv = float(lambda_tv)
        self.lambda_delta = float(lambda_delta)

    def forward(
        self,
        theta_hat: torch.Tensor,
        y_ground: torch.Tensor,
        station_mask: torch.Tensor,
        sm_surface: torch.Tensor,
        theta_sat: torch.Tensor,
        land_mask: torch.Tensor,
        running_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.amp.autocast(device_type=theta_hat.device.type, enabled=False):
            pred = theta_hat.float()
            y = y_ground.float()
            smap = sm_surface.float()
            sat = theta_sat.float()

            st_bool = _align_mask(station_mask, pred)
            st_f = st_bool.to(dtype=torch.float32)
            st_denom = st_f.sum().clamp(min=1.0)

            land_bool = _align_mask(land_mask, pred)
            land_f = land_bool.to(dtype=torch.float32)
            land_denom = land_f.sum().clamp(min=1.0)

            # 1. Masked Huber on active training station pixels
            p_st = torch.where(st_bool, pred, torch.zeros_like(pred))
            y_st = torch.where(st_bool, y, torch.zeros_like(y))
            loss_station = (F.huber_loss(p_st, y_st, reduction="none", delta=self.huber_delta) * st_f).sum() / st_denom

            # 2. 9 km mass-conservation consistency against raw SMAP L4
            if self.lambda_mass > 0.0:
                pred_9km, blk_valid = aggregate_9km_torch(
                    pred,
                    land_mask,
                    block_size=self.block_size,
                    min_valid_frac=self.min_valid_frac_9km,
                )
                smap_9km, _ = aggregate_9km_torch(
                    smap,
                    land_mask,
                    block_size=self.block_size,
                    min_valid_frac=self.min_valid_frac_9km,
                )
                blk_bool = _align_mask(blk_valid, pred_9km)
                blk_f = blk_bool.to(dtype=torch.float32)
                loss_mass = (
                    F.huber_loss(pred_9km, smap_9km, reduction="none", delta=self.huber_delta) * blk_f
                ).sum() / blk_f.sum().clamp(min=1.0)
            else:
                loss_mass = torch.zeros((), device=pred.device, dtype=torch.float32)

            # 3. Detached running-bias station-centered anomaly (ubRMSE) term
            if self.lambda_anom > 0.0:
                err_st = p_st - y_st
                if running_bias is not None:
                    eb = running_bias.detach().to(device=pred.device, dtype=torch.float32)
                    if eb.ndim == 2:
                        eb = eb.unsqueeze(0).unsqueeze(0)
                    elif eb.ndim == 3:
                        eb = eb.unsqueeze(1)
                    anom_err = torch.where(st_bool, err_st - eb, torch.zeros_like(err_st))
                else:
                    anom_err = err_st
                loss_anom = (
                    F.huber_loss(anom_err, torch.zeros_like(anom_err), reduction="none", delta=self.huber_delta) * st_f
                ).sum() / st_denom
            else:
                loss_anom = torch.zeros((), device=pred.device, dtype=torch.float32)

            # 4. Physical porosity boundary penalty: 0 inside [0, theta_sat], quadratic outside
            if self.lambda_bnd > 0.0:
                p_land = torch.where(land_bool, pred, torch.zeros_like(pred))
                sat_land = torch.where(land_bool, sat, torch.ones_like(sat))
                bnd_pen = F.relu(p_land - sat_land).pow(2) + F.relu(-p_land).pow(2)
                loss_bnd = (bnd_pen * land_f).sum() / land_denom
            else:
                loss_bnd = torch.zeros((), device=pred.device, dtype=torch.float32)

            # 5. Spatial smoothness (anisotropic L1 TV) & residual L2 magnitude penalties on delta_theta
            if self.lambda_tv > 0.0 or self.lambda_delta > 0.0:
                delta = pred - smap
            else:
                delta = None

            if self.lambda_tv > 0.0 and delta is not None:
                dy_mask = land_bool[..., 1:, :] & land_bool[..., :-1, :]
                dx_mask = land_bool[..., :, 1:] & land_bool[..., :, :-1]
                dy_diff = torch.where(dy_mask, (delta[..., 1:, :] - delta[..., :-1, :]).abs(), torch.zeros_like(delta[..., 1:, :]))
                dx_diff = torch.where(dx_mask, (delta[..., :, 1:] - delta[..., :, :-1]).abs(), torch.zeros_like(delta[..., :, 1:]))
                loss_tv_y = dy_diff.sum() / dy_mask.to(dtype=torch.float32).sum().clamp(min=1.0)
                loss_tv_x = dx_diff.sum() / dx_mask.to(dtype=torch.float32).sum().clamp(min=1.0)
                loss_tv = 0.5 * (loss_tv_y + loss_tv_x)
            else:
                loss_tv = torch.zeros((), device=pred.device, dtype=torch.float32)

            if self.lambda_delta > 0.0 and delta is not None:
                delta_land = torch.where(land_bool, delta, torch.zeros_like(delta))
                loss_delta = (delta_land.pow(2) * land_f).sum() / land_denom
            else:
                loss_delta = torch.zeros((), device=pred.device, dtype=torch.float32)

            total = (
                self.lambda_station * loss_station
                + self.lambda_mass * loss_mass
                + self.lambda_anom * loss_anom
                + self.lambda_bnd * loss_bnd
                + self.lambda_tv * loss_tv
                + self.lambda_delta * loss_delta
            )
            return total, {
                "loss_total": total.detach(),
                "loss_station": loss_station.detach(),
                "loss_mass": loss_mass.detach(),
                "loss_anom": loss_anom.detach(),
                "loss_bnd": loss_bnd.detach(),
                "loss_tv": loss_tv.detach(),
                "loss_delta": loss_delta.detach(),
            }


class EndToEndDownscaleLoss(nn.Module):
    """End-to-end loss for Pixel-Z models: station fit + ubRMSE anomaly + 9 km anomaly-corr + TV + optional raw mass."""

    def __init__(
        self,
        huber_delta: float = 0.04,
        mse_weight: float = 0.5,
        lambda_station: float = 1.0,
        lambda_anom: float = 1.0,
        lambda_9km_corr: float = 0.15,
        lambda_mass_raw: float = 0.0,
        lambda_tv: float = 0.002,
        block_size: int = 9,
        min_valid_frac_9km: float = 0.5,
    ) -> None:
        super().__init__()
        self.huber_delta = float(huber_delta)
        self.mse_weight = float(mse_weight)
        self.lambda_station = float(lambda_station)
        self.lambda_anom = float(lambda_anom)
        self.lambda_9km_corr = float(lambda_9km_corr)
        self.lambda_mass_raw = float(lambda_mass_raw)
        self.lambda_tv = float(lambda_tv)
        self.block_size = int(block_size)
        self.min_valid_frac_9km = float(min_valid_frac_9km)

    def _blend_err_loss(self, err: torch.Tensor, mask_f: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
        hub = F.huber_loss(err, torch.zeros_like(err), reduction="none", delta=self.huber_delta)
        if self.mse_weight > 0.0:
            elem = hub + self.mse_weight * (err * err)
        else:
            elem = hub
        return (elem * mask_f).sum() / denom

    def forward(
        self,
        theta_phys: torch.Tensor,
        theta_mp: torch.Tensor,
        y_all: torch.Tensor,
        mask_all: torch.Tensor,
        y_diel: torch.Tensor,
        mask_diel: torch.Tensor,
        y_mat: torch.Tensor,
        mask_mat: torch.Tensor,
        sm_surface: torch.Tensor,
        sm_surface_z: torch.Tensor,
        land_mask: torch.Tensor,
        use_spca: bool = False,
        running_bias: torch.Tensor | None = None,
        pred_slots: torch.Tensor | None = None,
        y_slots: torch.Tensor | None = None,
        mask_slots: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.amp.autocast(device_type=theta_phys.device.type, enabled=False):
            p_phys = theta_phys.float()
            p_mp = theta_mp.float()
            smap = sm_surface.float()
            smap_z = sm_surface_z.float()
            land_bool = _align_mask(land_mask, p_phys)

            if pred_slots is not None:
                assert y_slots is not None and mask_slots is not None
                ms = mask_slots.to(device=p_phys.device, dtype=torch.bool)
                ms_f = ms.to(dtype=torch.float32)
                st_denom = ms_f.sum().clamp(min=1.0)
                err_s = torch.where(ms, pred_slots.float() - y_slots.float(), torch.zeros_like(pred_slots, dtype=torch.float32))
                loss_station = self._blend_err_loss(err_s, ms_f, st_denom)
                if self.lambda_anom > 0.0:
                    if running_bias is not None:
                        eb = running_bias.detach().to(device=p_phys.device, dtype=torch.float32)
                        if eb.ndim == 2:
                            eb = eb.unsqueeze(0).unsqueeze(0)
                        elif eb.ndim == 3:
                            eb = eb.unsqueeze(1)
                        anom_s = torch.where(ms, err_s - eb, torch.zeros_like(err_s))
                    else:
                        anom_s = err_s
                    loss_anom = self._blend_err_loss(anom_s, ms_f, st_denom)
                else:
                    loss_anom = torch.zeros((), device=p_phys.device, dtype=torch.float32)
            elif use_spca:
                md = _align_mask(mask_diel, p_phys)
                mm = _align_mask(mask_mat, p_phys)
                yd = y_diel.float()
                ym = y_mat.float()
                err_d = torch.where(md, p_phys - yd, torch.zeros_like(p_phys))
                err_m = torch.where(mm, p_mp - ym, torch.zeros_like(p_phys))
                n_d = md.to(dtype=torch.float32).sum()
                n_m = mm.to(dtype=torch.float32).sum()
                tot_n = (n_d + n_m).clamp(min=1.0)
                hub_d = F.huber_loss(err_d, torch.zeros_like(err_d), reduction="none", delta=self.huber_delta)
                hub_m = F.huber_loss(err_m, torch.zeros_like(err_m), reduction="none", delta=self.huber_delta)
                if self.mse_weight > 0.0:
                    hub_d = hub_d + self.mse_weight * (err_d * err_d)
                    hub_m = hub_m + self.mse_weight * (err_m * err_m)
                loss_station = (
                    (hub_d * md.to(dtype=torch.float32)).sum()
                    + (hub_m * mm.to(dtype=torch.float32)).sum()
                ) / tot_n

                if self.lambda_anom > 0.0:
                    if running_bias is not None:
                        eb = running_bias.detach().to(device=p_phys.device, dtype=torch.float32)
                        if eb.ndim == 2:
                            eb = eb.unsqueeze(0).unsqueeze(0)
                        elif eb.ndim == 3:
                            eb = eb.unsqueeze(1)
                        anom_d = torch.where(md, err_d - eb, torch.zeros_like(err_d))
                        anom_m = torch.where(mm, err_m - eb, torch.zeros_like(err_m))
                    else:
                        anom_d, anom_m = err_d, err_m
                    ad_l = F.huber_loss(anom_d, torch.zeros_like(anom_d), reduction="none", delta=self.huber_delta)
                    am_l = F.huber_loss(anom_m, torch.zeros_like(anom_m), reduction="none", delta=self.huber_delta)
                    if self.mse_weight > 0.0:
                        ad_l = ad_l + self.mse_weight * (anom_d * anom_d)
                        am_l = am_l + self.mse_weight * (anom_m * anom_m)
                    loss_anom = (
                        (ad_l * md.to(dtype=torch.float32)).sum()
                        + (am_l * mm.to(dtype=torch.float32)).sum()
                    ) / tot_n
                else:
                    loss_anom = torch.zeros((), device=p_phys.device, dtype=torch.float32)
            else:
                st_bool = _align_mask(mask_all, p_phys)
                st_f = st_bool.to(dtype=torch.float32)
                st_denom = st_f.sum().clamp(min=1.0)
                err_st = torch.where(st_bool, p_phys - y_all.float(), torch.zeros_like(p_phys))
                loss_station = self._blend_err_loss(err_st, st_f, st_denom)
                if self.lambda_anom > 0.0:
                    if running_bias is not None:
                        eb = running_bias.detach().to(device=p_phys.device, dtype=torch.float32)
                        if eb.ndim == 2:
                            eb = eb.unsqueeze(0).unsqueeze(0)
                        elif eb.ndim == 3:
                            eb = eb.unsqueeze(1)
                        anom_err = torch.where(st_bool, err_st - eb, torch.zeros_like(err_st))
                    else:
                        anom_err = err_st
                    loss_anom = self._blend_err_loss(anom_err, st_f, st_denom)
                else:
                    loss_anom = torch.zeros((), device=p_phys.device, dtype=torch.float32)

            # 9 km block aggregations (computed once when either 9 km term is active)
            if self.lambda_9km_corr > 0.0 or self.lambda_mass_raw > 0.0:
                pred_9km, blk_valid = aggregate_9km_torch(
                    p_phys,
                    land_bool,
                    block_size=self.block_size,
                    min_valid_frac=self.min_valid_frac_9km,
                )
                smap_9km, _ = aggregate_9km_torch(
                    smap,
                    land_bool,
                    block_size=self.block_size,
                    min_valid_frac=self.min_valid_frac_9km,
                )
                blk_bool = _align_mask(blk_valid, pred_9km)
            else:
                pred_9km = None
                smap_9km = None
                blk_bool = None

            if self.lambda_9km_corr > 0.0 and pred_9km is not None and smap_9km is not None and blk_bool is not None:
                pv = pred_9km[blk_bool]
                sv = smap_9km[blk_bool]
                if pv.numel() >= 4:
                    p_std = pv.std(unbiased=False)
                    s_std = sv.std(unbiased=False)
                    ok_std = (s_std > 1e-4) & (p_std > 1e-6)
                    p_z = (pv - pv.mean()) / (p_std + 1e-5)
                    s_z = (sv - sv.mean()) / (s_std + 1e-5)
                    cos_sim = (p_z * s_z).mean().clamp(min=-1.0, max=1.0)
                    corr_val = (1.0 - cos_sim) + 0.25 * F.huber_loss(p_z, s_z, reduction="mean", delta=0.5)
                    loss_9km_corr = torch.where(ok_std, corr_val, torch.zeros((), device=p_phys.device, dtype=torch.float32))
                else:
                    loss_9km_corr = torch.zeros((), device=p_phys.device, dtype=torch.float32)
            else:
                loss_9km_corr = torch.zeros((), device=p_phys.device, dtype=torch.float32)

            if self.lambda_mass_raw > 0.0 and pred_9km is not None and smap_9km is not None and blk_bool is not None:
                blk_f = blk_bool.to(dtype=torch.float32)
                loss_mass_raw = (
                    F.huber_loss(pred_9km, smap_9km, reduction="none", delta=0.02) * blk_f
                ).sum() / blk_f.sum().clamp(min=1.0)
            else:
                loss_mass_raw = torch.zeros((), device=p_phys.device, dtype=torch.float32)

            if self.lambda_tv > 0.0:
                dy_mask = land_bool[..., 1:, :] & land_bool[..., :-1, :]
                dx_mask = land_bool[..., :, 1:] & land_bool[..., :, :-1]
                dy_diff = torch.where(
                    dy_mask,
                    (p_phys[..., 1:, :] - p_phys[..., :-1, :]).abs(),
                    torch.zeros_like(p_phys[..., 1:, :]),
                )
                dx_diff = torch.where(
                    dx_mask,
                    (p_phys[..., :, 1:] - p_phys[..., :, :-1]).abs(),
                    torch.zeros_like(p_phys[..., :, 1:]),
                )
                loss_tv = 0.5 * (
                    dy_diff.sum() / dy_mask.to(dtype=torch.float32).sum().clamp(min=1.0)
                    + dx_diff.sum() / dx_mask.to(dtype=torch.float32).sum().clamp(min=1.0)
                )
            else:
                loss_tv = torch.zeros((), device=p_phys.device, dtype=torch.float32)

            total = (
                self.lambda_station * loss_station
                + self.lambda_anom * loss_anom
                + self.lambda_9km_corr * loss_9km_corr
                + self.lambda_mass_raw * loss_mass_raw
                + self.lambda_tv * loss_tv
            )
            return total, {
                "loss_total": total.detach(),
                "loss_station": loss_station.detach(),
                "loss_anom": loss_anom.detach(),
                "loss_9km_corr": loss_9km_corr.detach(),
                "loss_mass_raw": loss_mass_raw.detach(),
                "loss_tv": loss_tv.detach(),
            }
