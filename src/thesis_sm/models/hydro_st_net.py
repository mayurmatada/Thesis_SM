"""HydroSTNet: Causal Dilated 1D-TCN + Bounded-RF Local Spatial Context + Porosity-Bounded Head."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from thesis_sm.modeling.sensor_groups import get_group_names, normalize_spca_mode
from thesis_sm.models.local_unet import (
    LocalResBlock,
    MultiGroupSensorAdapter,
    PixelGroupNorm,
    SensorPhysicsAdapter,
    StaticFiLMModulator,
)
from thesis_sm.models.registry import register_model


class CausalTemporalBlock(nn.Module):
    """Residual causal dilated temporal convolution over `(B, C, L, H, W)` using left-only padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        norm_groups: int = 8,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.left_pad = (int(kernel_size) - 1) * int(dilation)
        self.norm1 = PixelGroupNorm(norm_groups, in_channels)
        self.conv1 = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=(int(kernel_size), 1, 1),
            dilation=(int(dilation), 1, 1),
            padding=0,
        )
        self.norm2 = PixelGroupNorm(norm_groups, out_channels)
        self.drop = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=(int(kernel_size), 1, 1),
            dilation=(int(dilation), 1, 1),
            padding=0,
        )
        self.skip = (
            nn.Conv3d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def _causal_conv(self, conv: nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (0, 0, 0, 0, self.left_pad, 0), mode="constant", value=0.0)
        return conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._causal_conv(self.conv1, F.silu(self.norm1(x)))
        h = self.drop(F.silu(self.norm2(h)))
        h = self._causal_conv(self.conv2, h)
        return h + self.skip(x)


class MultiScaleLocalSpatialBlock(nn.Module):
    """Multi-scale local neighborhood block (1x1 + 3x3 d=1 + 3x3 d=2 -> 5x5 km RF) with PixelGroupNorm."""

    def __init__(
        self,
        channels: int,
        norm_groups: int = 8,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        c = int(channels)
        b_ch = max(8, c // 3)
        self.norm_in = PixelGroupNorm(norm_groups, c)
        self.branch_1x1 = nn.Conv2d(c, b_ch, kernel_size=1)
        self.branch_3x3 = nn.Conv2d(c, b_ch, kernel_size=3, padding=1, padding_mode="reflect")
        self.branch_d2 = nn.Conv2d(c, b_ch, kernel_size=3, padding=2, dilation=2, padding_mode="reflect")
        self.fuse_norm = PixelGroupNorm(norm_groups, 3 * b_ch)
        self.drop = nn.Dropout2d(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.fuse_proj = nn.Conv2d(3 * b_ch, c, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = F.silu(self.norm_in(x))
        cat = torch.cat([self.branch_1x1(h0), self.branch_3x3(h0), self.branch_d2(h0)], dim=1)
        h = self.drop(F.silu(self.fuse_norm(cat)))
        return x + self.fuse_proj(h)


@register_model("hydro_st_net")
class HydroSTNet(nn.Module):
    """Causal Dilated TCN + Bounded-RF Local Spatial Context + Porosity-Bounded Head."""

    def __init__(
        self,
        in_channels: int = 25,
        out_channels: int = 1,
        hidden_channels: int = 64,
        temporal_dilations: Sequence[int] = (1, 2, 4),
        norm_groups: int = 8,
        temporal_dropout: float = 0.15,
        spatial_dropout: float = 0.20,
        static_channels: int = 8,
        use_static_film: bool = False,
        use_spca: bool = False,
        spca_mode: str = "binary",
        static_noise_std: float = 0.15,
        static_dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.hidden_channels = int(hidden_channels)
        self.temporal_dilations = tuple(int(d) for d in temporal_dilations)
        self.norm_groups = int(norm_groups)
        self.static_channels = int(static_channels)
        self.use_static_film = bool(use_static_film)
        self.use_spca = bool(use_spca)
        self.spca_mode = normalize_spca_mode(spca_mode)

        c = self.hidden_channels
        self.in_proj = nn.Conv3d(self.in_channels, c, kernel_size=1)
        self.tcn_blocks = nn.ModuleList(
            CausalTemporalBlock(
                c,
                c,
                kernel_size=3,
                dilation=d,
                norm_groups=norm_groups,
                dropout=temporal_dropout,
            )
            for d in self.temporal_dilations
        )
        self.attn_score = nn.Conv3d(c, 1, kernel_size=1)
        self.temp_fuse = nn.Sequential(
            nn.Conv2d(2 * c, c, kernel_size=1),
            PixelGroupNorm(norm_groups, c),
            nn.SiLU(),
        )

        # Bounded spatial RF: 2 x (3x3+3x3 = 4 px each) + MultiScale (4 px) => total 13x13 km (<= 15 km!)
        self.spatial_blocks = nn.Sequential(
            LocalResBlock(c, c, norm_groups=norm_groups, dropout=spatial_dropout),
            MultiScaleLocalSpatialBlock(c, norm_groups=norm_groups, dropout=spatial_dropout),
            LocalResBlock(c, c, norm_groups=norm_groups, dropout=spatial_dropout),
        )

        self.static_film = (
            StaticFiLMModulator(
                static_channels=self.static_channels,
                feature_channels=c,
                noise_std=static_noise_std,
                dropout=static_dropout,
            )
            if self.use_static_film
            else None
        )

        self.head_norm = PixelGroupNorm(norm_groups, c)
        self.head_conv = nn.Conv2d(c, self.out_channels, kernel_size=1)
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

    def forward(
        self,
        x: torch.Tensor,
        theta_sat: torch.Tensor | None = None,
        x_static: torch.Tensor | None = None,
        return_phys_and_mp: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward pass over `(B, C, L, H, W)` causal sequence (also accepts `(B, C, H, W)` with `L=1`)."""
        if x.ndim == 4:
            x_seq = x.unsqueeze(2)
        elif x.ndim == 5:
            x_seq = x
        else:
            raise ValueError(f"Expected 4D or 5D input tensor, got shape {tuple(x.shape)}")

        h = self.in_proj(x_seq)
        for blk in self.tcn_blocks:
            h = blk(h)

        # Causal attention pool + exact latest frame t
        scores = self.attn_score(h)  # (B, 1, L, H, W)
        weights = torch.softmax(scores.float(), dim=2).to(dtype=h.dtype)
        pooled = (h * weights).sum(dim=2)  # (B, C, H, W)
        last = h[:, :, -1, :, :]  # (B, C, H, W)
        spatial_in = self.temp_fuse(torch.cat([last, pooled], dim=1))

        feat = self.spatial_blocks(spatial_in)
        if self.static_film is not None and x_static is not None:
            feat = self.static_film(feat, x_static)

        logit = self.head_conv(F.silu(self.head_norm(feat)))
        prob = torch.sigmoid(logit.float())
        theta_phys = theta_sat.float() * prob if theta_sat is not None else prob

        if return_phys_and_mp:
            theta_mp = (
                self.spca(theta_phys, theta_sat=theta_sat)
                if isinstance(self.spca, SensorPhysicsAdapter)
                else theta_phys
            )
            return theta_phys, theta_mp
        return theta_phys

    def count_parameters(self, trainable_only: bool = False) -> int:
        params = (p for p in self.parameters() if (not trainable_only or p.requires_grad))
        return int(sum(p.numel() for p in params))
