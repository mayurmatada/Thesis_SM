"""LocalResAttnUNetTCN: Champion LocalResAttnUNet with Multi-Day Causal Dilated 1D-TCN Branch."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from thesis_sm.modeling.sensor_groups import get_group_names, normalize_spca_mode
from thesis_sm.modeling.spatial_ops import reflection_pad, unpad_tensor
from thesis_sm.models.hydro_st_net import CausalTemporalBlock
from thesis_sm.models.local_unet import (
    LocalAttentionGate,
    LocalResBlock,
    MultiGroupSensorAdapter,
    PixelGroupNorm,
    SensorPhysicsAdapter,
    StaticFiLMModulator,
)
from thesis_sm.models.registry import register_model
from thesis_sm.models.unet import UpBlock

TEMPORAL_FUSION_MODES: tuple[str, ...] = ("dual", "bottleneck", "fullres")
TEMPORAL_CHANNEL_SETS: tuple[str, ...] = ("hydro_core", "smap_only", "weather_lst", "all")

# Base 25-channel layout from PixelZGPUInputPreprocessor:
# 0:sm_surface_z, 1:VPD_z, 2:APEI_z, 3:API_7d_z, 4:API_30d_z, 5:NDVI_smooth_z, 6:EVI_smooth_z,
# 7:LST_Day_z, 8:LST_Night_z, 9:DTR_z, 10:dSMAP_1d, 11:prcp, 12:prcp_lag1, 13:API_7d, 14:API_14d,
# 15:API_30d, 16:days_since_rain, 17:APEI, 18:VPD, 19:VPD_3d_mean, 20:srad, 21:tmax,
# 22:sin_doy, 23:cos_doy, 24:lst_imputed_mask, 25..:extra_features
_HYDRO_CORE_BASE_IDX: tuple[int, ...] = (0, 1, 7, 8, 9, 10, 11, 18, 20, 21, 24)
_SMAP_ONLY_BASE_IDX: tuple[int, ...] = (0, 10)
_WEATHER_LST_BASE_IDX: tuple[int, ...] = (1, 7, 8, 9, 11, 18, 20, 21, 24)


def resolve_temporal_channel_indices(in_channels: int, channel_set: str = "hydro_core") -> tuple[int, ...]:
    """Resolve channel indices for the causal temporal branch given total `in_channels`."""
    n_in = int(in_channels)
    if n_in < 1:
        raise ValueError(f"in_channels must be >= 1, got {n_in}")
    mode = str(channel_set).strip().lower()
    if mode not in TEMPORAL_CHANNEL_SETS:
        raise ValueError(
            f"temporal_channel_set must be one of {TEMPORAL_CHANNEL_SETS}, got {channel_set!r}"
        )

    if mode == "all":
        return tuple(range(n_in))

    extra_idx = tuple(range(25, n_in)) if n_in > 25 else ()
    if mode == "hydro_core":
        raw_idx = _HYDRO_CORE_BASE_IDX + extra_idx
    elif mode == "smap_only":
        raw_idx = _SMAP_ONLY_BASE_IDX
    else:  # weather_lst
        raw_idx = _WEATHER_LST_BASE_IDX + extra_idx

    filtered = tuple(i for i in raw_idx if i < n_in)
    return filtered if filtered else tuple(range(n_in))


class CausalTCNBranch(nn.Module):
    """Causal dilated 1D-TCN over `(B, C_sel, L, H, W)` with relative time encoding and attention pool."""

    def __init__(
        self,
        in_channels: int,
        temporal_channels: int = 32,
        temporal_dilations: Sequence[int] = (1, 2, 4),
        norm_groups: int = 8,
        temporal_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.temporal_channels = int(temporal_channels)
        self.temporal_dilations = tuple(int(d) for d in temporal_dilations)

        c_t = self.temporal_channels
        # +1 for deterministic relative time offset rel_t in [-1.0, 0.0]
        self.in_proj = nn.Conv3d(self.in_channels + 1, c_t, kernel_size=1)
        self.tcn_blocks = nn.ModuleList(
            CausalTemporalBlock(
                c_t,
                c_t,
                kernel_size=3,
                dilation=d,
                norm_groups=norm_groups,
                dropout=temporal_dropout,
            )
            for d in self.temporal_dilations
        )
        self.attn_score = nn.Conv3d(c_t, 1, kernel_size=1)
        self.temp_fuse = nn.Sequential(
            nn.Conv2d(2 * c_t, c_t, kernel_size=1),
            PixelGroupNorm(norm_groups, c_t),
            nn.SiLU(),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Encode `(B, C_sel, L, H, W)` causally into `(B, C_temp, H, W)`."""
        b_sz, _, l_len, h_sz, w_sz = x_seq.shape
        if l_len == 1:
            rel_t = torch.zeros((1, 1, 1, 1, 1), dtype=x_seq.dtype, device=x_seq.device)
        else:
            rel_t = torch.linspace(-1.0, 0.0, steps=l_len, dtype=x_seq.dtype, device=x_seq.device).view(
                1, 1, l_len, 1, 1
            )
        rel_exp = rel_t.expand(b_sz, 1, l_len, h_sz, w_sz)
        h = self.in_proj(torch.cat([x_seq, rel_exp], dim=1))
        for blk in self.tcn_blocks:
            h = blk(h)

        scores = self.attn_score(h)  # (B, 1, L, H, W)
        weights = torch.softmax(scores.float(), dim=2).to(dtype=h.dtype)
        pooled = (h * weights).sum(dim=2)
        last = h[:, :, -1, :, :]
        return self.temp_fuse(torch.cat([last, pooled], dim=1))


@register_model("local_res_attn_unet_tcn")
class LocalResAttnUNetTCN(nn.Module):
    """Champion LocalResAttnUNet augmented with a zero-initialized Causal Dilated 1D-TCN branch."""

    def __init__(
        self,
        in_channels: int = 25,
        out_channels: int = 1,
        channels: Sequence[int] = (32, 64),
        temporal_channels: int = 32,
        temporal_dilations: Sequence[int] = (1, 2, 4),
        temporal_fusion: str = "dual",
        temporal_channel_set: str = "hydro_core",
        norm_groups: int = 8,
        temporal_dropout: float = 0.15,
        decoder_dropout: float = 0.10,
        pad_multiple: int = 8,
        static_channels: int = 8,
        use_static_film: bool = False,
        use_spca: bool = False,
        spca_mode: str = "binary",
        static_noise_std: float = 0.15,
        static_dropout: float = 0.30,
    ) -> None:
        super().__init__()
        ch = tuple(int(c) for c in channels)
        if len(ch) < 2 or len(ch) > 4:
            raise ValueError(f"LocalResAttnUNetTCN expects 2..4 encoder levels, got {ch}")
        fusion = str(temporal_fusion).strip().lower()
        if fusion not in TEMPORAL_FUSION_MODES:
            raise ValueError(f"temporal_fusion must be one of {TEMPORAL_FUSION_MODES}, got {temporal_fusion!r}")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.channels = ch
        self.temporal_channels = int(temporal_channels)
        self.temporal_dilations = tuple(int(d) for d in temporal_dilations)
        self.temporal_fusion = fusion
        self.temporal_channel_set = str(temporal_channel_set).strip().lower()
        self.norm_groups = int(norm_groups)
        self.temporal_dropout = float(temporal_dropout)
        self.decoder_dropout = float(decoder_dropout)
        self.pad_multiple = int(pad_multiple)
        self.static_channels = int(static_channels)
        self.use_static_film = bool(use_static_film)
        self.use_spca = bool(use_spca)
        self.spca_mode = normalize_spca_mode(spca_mode)

        t_idx = resolve_temporal_channel_indices(self.in_channels, self.temporal_channel_set)
        self.register_buffer("temporal_idx", torch.tensor(t_idx, dtype=torch.long), persistent=False)

        self.temporal_branch = CausalTCNBranch(
            in_channels=len(t_idx),
            temporal_channels=self.temporal_channels,
            temporal_dilations=self.temporal_dilations,
            norm_groups=norm_groups,
            temporal_dropout=self.temporal_dropout,
        )

        # Zero-initialized residual injections guarantee exact champion baseline behavior at step 0
        self.temp_to_bottleneck: nn.Conv2d | None = None
        self.temp_to_skip: nn.Conv2d | None = None
        if self.temporal_fusion in ("dual", "bottleneck"):
            self.temp_to_bottleneck = nn.Conv2d(self.temporal_channels, ch[-1], kernel_size=1)
            nn.init.zeros_(self.temp_to_bottleneck.weight)
            nn.init.zeros_(self.temp_to_bottleneck.bias)
        if self.temporal_fusion in ("dual", "fullres"):
            self.temp_to_skip = nn.Conv2d(self.temporal_channels, ch[0], kernel_size=1)
            nn.init.zeros_(self.temp_to_skip.weight)
            nn.init.zeros_(self.temp_to_skip.bias)

        # Spatial U-Net backbone (identical to LocalResAttnUNet)
        self.in_proj = nn.Conv2d(self.in_channels, ch[0], kernel_size=1)
        enc_in = [ch[0]] + list(ch[:-1])
        self.enc_blocks = nn.ModuleList(
            LocalResBlock(ci, co, norm_groups=norm_groups, dropout=0.0) for ci, co in zip(enc_in, ch)
        )
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.bottleneck = LocalResBlock(ch[-1], ch[-1], norm_groups=norm_groups, dropout=decoder_dropout)

        self.static_film = (
            StaticFiLMModulator(
                static_channels=self.static_channels,
                feature_channels=ch[0],
                noise_std=static_noise_std,
                dropout=static_dropout,
            )
            if self.use_static_film
            else None
        )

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

    def _downsample_to_bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        stride = 2 ** len(self.channels)
        x_pad, _ = reflection_pad(x, multiple=self.pad_multiple)
        return F.avg_pool2d(x_pad, kernel_size=stride, stride=stride)

    def _forward_features(
        self,
        x_padded: torch.Tensor,
        temp_bn: torch.Tensor | None = None,
    ) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        h0 = self.in_proj(x_padded)
        h = h0
        for enc in self.enc_blocks:
            h = enc(h)
            skips.append(h)
            h = self.pool(h)

        h = self.bottleneck(h)
        if temp_bn is not None and self.temp_to_bottleneck is not None:
            h = h + self.temp_to_bottleneck(temp_bn)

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
        return_phys_and_mp: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict porosity-bounded `theta_phys` (and optional `theta_mp`) from `(B, C, L, H, W)` or `(B, C, H, W)`."""
        if x.ndim == 4:
            x_seq = x.unsqueeze(2)
        elif x.ndim == 5:
            x_seq = x
        else:
            raise ValueError(f"Expected 4D or 5D input tensor, got shape {tuple(x.shape)}")

        x_t = x_seq[:, :, -1, :, :]
        orig_shape = (int(x_t.shape[-2]), int(x_t.shape[-1]))
        x_pad, pad_tuple = reflection_pad(x_t, multiple=self.pad_multiple)

        x_temp = x_seq.index_select(1, self.temporal_idx)
        temp_1km: torch.Tensor | None = None
        temp_bn: torch.Tensor | None = None

        if self.temporal_fusion == "bottleneck":
            b_sz, c_sel, l_len, h_sz, w_sz = x_temp.shape
            x_flat = x_temp.permute(0, 2, 1, 3, 4).reshape(b_sz * l_len, c_sel, h_sz, w_sz)
            x_bn_flat = self._downsample_to_bottleneck(x_flat)
            _, _, h_bn, w_bn = x_bn_flat.shape
            x_bn_seq = x_bn_flat.reshape(b_sz, l_len, c_sel, h_bn, w_bn).permute(0, 2, 1, 3, 4)
            temp_bn = self.temporal_branch(x_bn_seq)
        else:
            temp_1km = self.temporal_branch(x_temp)
            if self.temporal_fusion == "dual":
                temp_bn = self._downsample_to_bottleneck(temp_1km)

        feat_pad = self._forward_features(x_pad, temp_bn=temp_bn)
        feat = unpad_tensor(feat_pad, orig_shape=orig_shape, pad_tuple=pad_tuple)

        if temp_1km is not None and self.temp_to_skip is not None:
            feat = feat + self.temp_to_skip(temp_1km)

        if self.static_film is not None and x_static is not None:
            feat = self.static_film(feat, x_static)

        logit = self.head_conv(F.silu(self.head_norm(feat)))
        prob = torch.sigmoid(logit.float())
        theta_phys = theta_sat.float() * prob if theta_sat is not None else prob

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
