"""Compact Local Residual Attention U-Net with bounded receptive field, Static-FiLM, and porosity head."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from thesis_sm.modeling.sensor_groups import get_group_names, normalize_spca_mode
from thesis_sm.modeling.spatial_ops import reflection_pad, unpad_tensor
from thesis_sm.models.registry import register_model
from thesis_sm.models.unet import UpBlock, _resolve_norm_groups


class PixelGroupNorm(nn.Module):
    """Per-pixel channel GroupNorm (patch-size & grid-size invariant, strictly causal/local)."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_groups = _resolve_norm_groups(num_channels, num_groups)
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_channels))
        self.bias = nn.Parameter(torch.zeros(self.num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.num_groups
        c = self.num_channels
        if x.ndim == 4:
            b, _, h, w = x.shape
            xg = x.reshape(b, g, c // g, h, w).float()
            w_sh = self.weight.view(1, c, 1, 1).to(dtype=x.dtype)
            b_sh = self.bias.view(1, c, 1, 1).to(dtype=x.dtype)
        elif x.ndim == 5:
            b, _, l, h, w = x.shape
            xg = x.reshape(b, g, c // g, l, h, w).float()
            w_sh = self.weight.view(1, c, 1, 1, 1).to(dtype=x.dtype)
            b_sh = self.bias.view(1, c, 1, 1, 1).to(dtype=x.dtype)
        else:
            raise ValueError(f"PixelGroupNorm expects 4D or 5D tensor, got shape {tuple(x.shape)}")

        mean = xg.mean(dim=2, keepdim=True)
        var = xg.var(dim=2, unbiased=False, keepdim=True)
        x_hat = (xg - mean) * torch.rsqrt(var + self.eps)
        return x_hat.reshape_as(x).to(dtype=x.dtype) * w_sh + b_sh


class LocalResBlock(nn.Module):
    """Residual 3x3 convolutional block with PixelGroupNorm, SiLU, Dropout2d, and 1x1 skip."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = PixelGroupNorm(norm_groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = PixelGroupNorm(norm_groups, out_channels)
        self.drop = nn.Dropout2d(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.drop(F.silu(self.norm2(h)))
        h = self.conv2(h)
        return h + self.skip(x)


class LocalAttentionGate(nn.Module):
    """Oktay additive attention gate with PixelGroupNorm (grid-size invariant)."""

    def __init__(
        self,
        g_channels: int,
        x_channels: int,
        inter_channels: int | None = None,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        f_int = inter_channels if inter_channels is not None else max(8, x_channels // 2)
        self.w_g = nn.Sequential(
            nn.Conv2d(g_channels, f_int, kernel_size=1, bias=True),
            PixelGroupNorm(norm_groups, f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(x_channels, f_int, kernel_size=1, bias=True),
            PixelGroupNorm(norm_groups, f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        attn = self.psi(F.silu(self.w_g(g) + self.w_x(x)))
        return x * attn


class StaticFiLMModulator(nn.Module):
    """Heavily regularized bounded FiLM gate from static soil/terrain descriptors."""

    def __init__(
        self,
        static_channels: int,
        feature_channels: int,
        hidden_dim: int = 16,
        noise_std: float = 0.15,
        dropout: float = 0.30,
        max_scale: float = 0.15,
    ) -> None:
        super().__init__()
        self.static_channels = int(static_channels)
        self.feature_channels = int(feature_channels)
        self.noise_std = float(noise_std)
        self.dropout = nn.Dropout2d(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.max_scale = float(max_scale)
        self.net = nn.Sequential(
            nn.Conv2d(self.static_channels, int(hidden_dim), kernel_size=1),
            PixelGroupNorm(4, int(hidden_dim)),
            nn.SiLU(),
            nn.Conv2d(int(hidden_dim), 2 * self.feature_channels, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, x_static: torch.Tensor | None) -> torch.Tensor:
        if x_static is None:
            return h
        s = x_static.clamp(min=-4.0, max=4.0)
        if self.training:
            if self.noise_std > 0.0:
                s = s + torch.randn_like(s) * self.noise_std
            s = self.dropout(s)
        gb = self.net(s)
        gamma, beta = gb.chunk(2, dim=1)
        gamma = self.max_scale * torch.tanh(gamma)
        beta = self.max_scale * torch.tanh(beta)
        return h * (1.0 + gamma) + beta


class PostNormDualFiLM(nn.Module):
    """Post-norm dual FiLM modulator with feature scaling, output amplitude scale, and mean offset."""

    def __init__(
        self,
        static_channels: int,
        feature_channels: int,
        hidden_dim: int = 16,
        noise_std: float = 0.15,
        dropout: float = 0.30,
        max_feat_scale: float = 0.25,
        max_amp_scale: float = 0.30,
        max_mean_offset: float = 0.25,
    ) -> None:
        super().__init__()
        self.static_channels = int(static_channels)
        self.feature_channels = int(feature_channels)
        self.noise_std = float(noise_std)
        self.dropout = nn.Dropout2d(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.max_feat_scale = float(max_feat_scale)
        self.max_amp_scale = float(max_amp_scale)
        self.max_mean_offset = float(max_mean_offset)

        h_dim = int(hidden_dim)
        self.stem = nn.Sequential(
            nn.Conv2d(self.static_channels, h_dim, kernel_size=1),
            PixelGroupNorm(4, h_dim),
            nn.SiLU(),
        )
        self.feat_scale_head = nn.Conv2d(h_dim, self.feature_channels, kernel_size=1)
        self.amp_scale_head = nn.Conv2d(h_dim, 1, kernel_size=1)
        self.mean_offset_head = nn.Conv2d(h_dim, 1, kernel_size=1)
        for head in (self.feat_scale_head, self.amp_scale_head, self.mean_offset_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        h: torch.Tensor,
        x_static: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | float, torch.Tensor | float]:
        if x_static is None:
            return h, 1.0, 0.0
        s = x_static.clamp(min=-4.0, max=4.0)
        if self.training:
            if self.noise_std > 0.0:
                s = s + torch.randn_like(s) * self.noise_std
            s = self.dropout(s)
        z = self.stem(s)
        feat_gamma = self.max_feat_scale * torch.tanh(self.feat_scale_head(z))
        amp_scale = 1.0 + self.max_amp_scale * torch.tanh(self.amp_scale_head(z))
        mean_offset = self.max_mean_offset * torch.tanh(self.mean_offset_head(z))
        h_mod = h * (1.0 + feat_gamma)
        return h_mod, amp_scale, mean_offset


class LowRankClimateSoilPrior(nn.Module):
    """Heavily regularized low-rank linear/pedotransfer prior for regional aridity & soil texture."""

    def __init__(
        self,
        prior_channels: int = 5,
        noise_std: float = 0.05,
        max_offset: float = 0.50,
    ) -> None:
        super().__init__()
        self.prior_channels = int(prior_channels)
        self.noise_std = float(noise_std)
        self.max_offset = float(max_offset)
        self.linear = nn.Conv2d(self.prior_channels, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x_prior: torch.Tensor) -> torch.Tensor:
        p = x_prior.clamp(min=-4.0, max=4.0)
        if self.training and self.noise_std > 0.0:
            p = p + torch.randn_like(p) * self.noise_std
        raw = self.linear(p)
        return self.max_offset * torch.tanh(raw / self.max_offset)


def apply_porosity_head(
    raw: torch.Tensor,
    theta_sat: torch.Tensor | None = None,
    mode: str = "sigmoid",
    temperature: float = 1.5,
) -> torch.Tensor:
    """Map raw head logits to porosity-bounded volumetric soil moisture."""
    m = str(mode).strip().lower()
    raw_f = raw.float()
    if m == "sigmoid":
        prob = torch.sigmoid(raw_f)
    elif m == "temp_sigmoid":
        prob = torch.sigmoid(raw_f / max(float(temperature), 1e-3))
    elif m == "linear_clamped":
        u = 0.5 + raw_f / max(float(temperature), 1e-3)
        eps = 0.002
        beta = 25.0
        u_lo = eps + F.softplus(beta * (u - eps)) / beta
        prob = (1.0 - eps) - F.softplus(beta * ((1.0 - eps) - u_lo)) / beta
    else:
        raise ValueError(f"Unsupported porosity_head_mode {mode!r}; expected 'sigmoid', 'temp_sigmoid', or 'linear_clamped'")
    if theta_sat is not None:
        return theta_sat.float() * prob
    return prob


class SensorPhysicsAdapter(nn.Module):
    """2-parameter affine calibration adapter for matric-potential probes (CSI-229L / Campbell-229)."""

    def __init__(self) -> None:
        super().__init__()
        self.log_scale_mp = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.shift_mp = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def get_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale = torch.exp(self.log_scale_mp).clamp(min=0.5, max=2.0)
        shift = self.shift_mp.clamp(min=-0.15, max=0.15)
        return scale, shift

    def forward(self, theta_phys: torch.Tensor, theta_sat: torch.Tensor | None = None) -> torch.Tensor:
        scale, shift = self.get_params()
        theta_mp = theta_phys.float() * scale.float() + shift.float()
        if theta_sat is not None:
            sat = theta_sat.float().clamp(min=2e-4)
            return torch.clamp(theta_mp, min=1e-4, max=1.0) if sat.ndim == 0 else torch.minimum(
                torch.maximum(theta_mp, torch.full_like(theta_mp, 1e-4)),
                sat - 1e-4,
            )
        return theta_mp.clamp(min=1e-4, max=0.999)


class MultiGroupSensorAdapter(nn.Module):
    """Multi-group post-physics affine sensor/network adapter with anchor + unseen-group freeze."""

    def __init__(
        self,
        group_names: Sequence[str],
        anchor_idx: int = 0,
        min_scale: float = 0.35,
        max_scale: float = 2.0,
        min_shift: float = -0.20,
        max_shift: float = 0.25,
        spca_mode: str = "sensor_family",
    ) -> None:
        super().__init__()
        names = tuple(str(g) for g in group_names)
        if not names:
            raise ValueError("group_names must be non-empty")
        a_idx = int(anchor_idx)
        if not (0 <= a_idx < len(names)):
            raise ValueError(f"anchor_idx={a_idx} out of range for {len(names)} groups")
        self.group_names = names
        self.anchor_idx = a_idx
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.min_shift = float(min_shift)
        self.max_shift = float(max_shift)
        self.spca_mode = str(spca_mode)

        g = len(self.group_names)
        self.log_scales = nn.Parameter(torch.zeros(g, dtype=torch.float32))
        self.shifts = nn.Parameter(torch.zeros(g, dtype=torch.float32))
        mask = torch.ones(g, dtype=torch.bool)
        mask[self.anchor_idx] = False
        self.register_buffer("learnable_mask", mask)

    @torch.no_grad()
    def set_active_groups(self, seen_mask: Sequence[bool] | torch.Tensor) -> None:
        """Freeze unseen groups (and the anchor group) to identity `(scale=1.0, shift=0.0)`."""
        m = torch.as_tensor(seen_mask, dtype=torch.bool, device=self.learnable_mask.device)
        if m.shape != self.learnable_mask.shape:
            raise ValueError(f"Expected seen_mask shape {tuple(self.learnable_mask.shape)}, got {tuple(m.shape)}")
        m = m.clone()
        m[self.anchor_idx] = False
        self.learnable_mask.copy_(m)

    def get_group_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return bounded `(scales, shifts)` `(G,)` with anchor and unseen groups pinned to identity."""
        raw_scales = torch.exp(self.log_scales.float()).clamp(min=self.min_scale, max=self.max_scale)
        raw_shifts = self.shifts.float().clamp(min=self.min_shift, max=self.max_shift)
        scales = torch.where(self.learnable_mask, raw_scales, torch.ones_like(raw_scales))
        shifts = torch.where(self.learnable_mask, raw_shifts, torch.zeros_like(raw_shifts))
        return scales, shifts

    def apply_profiles(
        self,
        theta_phys: torch.Tensor,
        w_profiles: torch.Tensor,
        prof_slots: torch.Tensor,
        theta_sat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Calibrate `theta_phys` `(B, 1, H, W)` into `(B, S, H, W)` per observation slot profile."""
        scales, shifts = self.get_group_params()
        w_mat = w_profiles.to(device=scales.device, dtype=torch.float32)
        prof_scales = w_mat @ scales
        prof_shifts = w_mat @ shifts
        idx = prof_slots.to(device=scales.device, dtype=torch.long)
        eff_scale = prof_scales[idx]
        eff_shift = prof_shifts[idx]
        pred_cal = theta_phys.float() * eff_scale + eff_shift
        if theta_sat is not None:
            sat = theta_sat.float().clamp(min=2e-4)
            return (
                torch.clamp(pred_cal, min=1e-4, max=1.0)
                if sat.ndim == 0
                else torch.minimum(
                    torch.maximum(pred_cal, torch.full_like(pred_cal, 1e-4)),
                    sat - 1e-4,
                )
            )
        return pred_cal.clamp(min=1e-4, max=0.999)

    def export_params_dict(self) -> dict[str, Any]:
        """Serialize current group parameters and active/anchor metadata for summaries."""
        scales, shifts = self.get_group_params()
        sc_list = scales.detach().cpu().tolist()
        sh_list = shifts.detach().cpu().tolist()
        act_list = self.learnable_mask.detach().cpu().tolist()
        groups_out: dict[str, dict[str, Any]] = {}
        for i, name in enumerate(self.group_names):
            groups_out[name] = {
                "scale": float(sc_list[i]),
                "shift": float(sh_list[i]),
                "is_anchor": bool(i == self.anchor_idx),
                "active": bool(act_list[i]),
            }
        return {
            "spca_mode": self.spca_mode,
            "anchor_group": self.group_names[self.anchor_idx],
            "groups": groups_out,
        }


@register_model("local_res_attn_unet")
class LocalResAttnUNet(nn.Module):
    """Compact 2/3-level Residual Attention U-Net with bounded spatial receptive field and porosity head."""

    def __init__(
        self,
        in_channels: int = 25,
        out_channels: int = 1,
        channels: Sequence[int] = (32, 64),
        norm_groups: int = 8,
        decoder_dropout: float = 0.20,
        pad_multiple: int = 8,
        static_channels: int = 8,
        use_static_film: bool = False,
        use_spca: bool = False,
        spca_mode: str = "binary",
        static_noise_std: float = 0.15,
        static_dropout: float = 0.30,
        film_mode: str = "pre_norm",
        use_climate_prior: bool = False,
        prior_channels: int = 5,
        prior_noise_std: float = 0.05,
        porosity_head_mode: str = "sigmoid",
        head_temperature: float = 1.5,
    ) -> None:
        super().__init__()
        ch = tuple(int(c) for c in channels)
        if len(ch) < 2 or len(ch) > 4:
            raise ValueError(f"LocalResAttnUNet expects 2..4 encoder levels, got {ch}")
        fm = str(film_mode).strip().lower()
        if fm not in ("pre_norm", "post_norm_dual"):
            raise ValueError(f"film_mode must be 'pre_norm' or 'post_norm_dual', got {film_mode!r}")
        pm = str(porosity_head_mode).strip().lower()
        if pm not in ("sigmoid", "linear_clamped", "temp_sigmoid"):
            raise ValueError(
                f"porosity_head_mode must be 'sigmoid', 'linear_clamped', or 'temp_sigmoid', got {porosity_head_mode!r}"
            )
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.channels = ch
        self.norm_groups = int(norm_groups)
        self.decoder_dropout = float(decoder_dropout)
        self.pad_multiple = int(pad_multiple)
        self.static_channels = int(static_channels)
        self.use_static_film = bool(use_static_film)
        self.use_spca = bool(use_spca)
        self.spca_mode = normalize_spca_mode(spca_mode)
        self.film_mode = fm
        self.use_climate_prior = bool(use_climate_prior)
        self.prior_channels = int(prior_channels)
        self.prior_noise_std = float(prior_noise_std)
        self.porosity_head_mode = pm
        self.head_temperature = float(head_temperature)

        self.in_proj = nn.Conv2d(self.in_channels, ch[0], kernel_size=1)
        enc_in = [ch[0]] + list(ch[:-1])
        self.enc_blocks = nn.ModuleList(
            LocalResBlock(ci, co, norm_groups=norm_groups, dropout=0.0) for ci, co in zip(enc_in, ch)
        )
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.bottleneck = LocalResBlock(ch[-1], ch[-1], norm_groups=norm_groups, dropout=decoder_dropout)

        if not self.use_static_film:
            self.static_film: StaticFiLMModulator | PostNormDualFiLM | None = None
        elif self.film_mode == "pre_norm":
            self.static_film = StaticFiLMModulator(
                static_channels=self.static_channels,
                feature_channels=ch[0],
                noise_std=static_noise_std,
                dropout=static_dropout,
            )
        else:
            self.static_film = PostNormDualFiLM(
                static_channels=self.static_channels,
                feature_channels=ch[0],
                noise_std=static_noise_std,
                dropout=static_dropout,
            )

        self.climate_prior: LowRankClimateSoilPrior | None = (
            LowRankClimateSoilPrior(
                prior_channels=self.prior_channels,
                noise_std=self.prior_noise_std,
            )
            if self.use_climate_prior
            else None
        )

        # Decoder mirrors encoder levels in reverse
        self.up_blocks = nn.ModuleList()
        self.attn_gates = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        g_c = ch[-1]
        for s_c in reversed(ch):
            out_c = max(ch[0], s_c // 2) if s_c > ch[0] else ch[0]
            self.up_blocks.append(UpBlock(g_c, g_c))
            self.attn_gates.append(LocalAttentionGate(g_c, s_c, norm_groups=norm_groups))
            self.dec_blocks.append(LocalResBlock(g_c + s_c, out_c, norm_groups=norm_groups, dropout=decoder_dropout))
            g_c = out_c

        self.head_norm = PixelGroupNorm(norm_groups, ch[0])
        self.head_conv = nn.Conv2d(ch[0], self.out_channels, kernel_size=1)
        nn.init.zeros_(self.head_conv.bias)
        nn.init.normal_(self.head_conv.weight, mean=0.0, std=1e-2)

        if not self.use_spca:
            self.spca: SensorPhysicsAdapter | MultiGroupSensorAdapter | None = None
        elif self.spca_mode == "binary":
            self.spca = SensorPhysicsAdapter()
        else:
            self.spca = MultiGroupSensorAdapter(
                group_names=get_group_names(self.spca_mode),
                anchor_idx=0,
                spca_mode=self.spca_mode,
            )

    def _forward_features(self, x_padded: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        h0 = self.in_proj(x_padded)
        h = h0
        for enc in self.enc_blocks:
            h = enc(h)
            skips.append(h)
            h = self.pool(h)

        h = self.bottleneck(h)

        for up, gate, dec, skip in zip(self.up_blocks, self.attn_gates, self.dec_blocks, reversed(skips)):
            h = up(h)
            gated = gate(h, skip)
            h = dec(torch.cat([h, gated], dim=1))
        return h + h0

    def forward(
        self,
        x: torch.Tensor,
        theta_sat: torch.Tensor | None = None,
        x_static: torch.Tensor | None = None,
        x_prior: torch.Tensor | None = None,
        return_phys_and_mp: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict porosity-bounded `theta_phys` (and optional `theta_mp` if `return_phys_and_mp`)."""
        if x.ndim == 5:
            # Accept (B, C, L, H, W) by taking the latest frame t
            x = x[:, :, -1, :, :]
        orig_shape = (int(x.shape[-2]), int(x.shape[-1]))
        x_pad, pad_tuple = reflection_pad(x, multiple=self.pad_multiple)
        feat_pad = self._forward_features(x_pad)
        feat = unpad_tensor(feat_pad, orig_shape=orig_shape, pad_tuple=pad_tuple)

        if self.film_mode == "pre_norm":
            if self.static_film is not None and x_static is not None:
                feat = self.static_film(feat, x_static)
            raw = self.head_conv(F.silu(self.head_norm(feat)))
        else:
            h = F.silu(self.head_norm(feat))
            if self.static_film is not None and x_static is not None:
                h_mod, amp_scale, mean_offset = self.static_film(h, x_static)
                raw = self.head_conv(h_mod) * amp_scale + mean_offset
            else:
                raw = self.head_conv(h)

        if self.climate_prior is not None and x_prior is not None:
            raw = raw + self.climate_prior(x_prior)

        theta_phys = apply_porosity_head(
            raw,
            theta_sat=theta_sat,
            mode=self.porosity_head_mode,
            temperature=self.head_temperature,
        )

        if return_phys_and_mp:
            if isinstance(self.spca, SensorPhysicsAdapter):
                theta_mp = self.spca(theta_phys, theta_sat=theta_sat)
            else:
                theta_mp = theta_phys
            return theta_phys, theta_mp
        return theta_phys

    def count_parameters(self, trainable_only: bool = False) -> int:
        params = (p for p in self.parameters() if (not trainable_only or p.requires_grad))
        return int(sum(p.numel() for p in params))
