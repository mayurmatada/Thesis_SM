"""MegaSMNet: Multi-modal Residual Attention U-Net with zero-initialized modality stems & S1 decay."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from thesis_sm.modeling.sensor_groups import get_group_names, normalize_spca_mode
from thesis_sm.modeling.spatial_ops import reflection_pad, unpad_tensor
from thesis_sm.models.local_unet import (
    LocalAttentionGate,
    LocalResBlock,
    LowRankClimateSoilPrior,
    MultiGroupSensorAdapter,
    PixelGroupNorm,
    PostNormDualFiLM,
    SensorPhysicsAdapter,
    StaticFiLMModulator,
    apply_porosity_head,
)
from thesis_sm.models.registry import register_model
from thesis_sm.models.unet import UpBlock


class _SWIRFluxStem(nn.Module):
    """1x1 -> PixelGroupNorm -> SiLU -> 3x3 residual stem for G3 SWIR + flux channels."""

    def __init__(self, in_channels: int, out_channels: int, norm_groups: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            PixelGroupNorm(norm_groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        self.gate = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, x_mod: torch.Tensor) -> torch.Tensor:
        return self.gate * self.net(x_mod)


class _MRMSStem(nn.Module):
    """1x1 -> PixelGroupNorm -> SiLU -> 1x1 residual stem for G0 MRMS precipitation."""

    def __init__(self, in_channels: int, out_channels: int, norm_groups: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            PixelGroupNorm(norm_groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
        )
        self.gate = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, x_mod: torch.Tensor) -> torch.Tensor:
        return self.gate * self.net(x_mod)


class _S1SARStem(nn.Module):
    """Causal Sentinel-1 SAR stem with learned exponential temporal decay `exp(-days_since / tau)`."""

    def __init__(
        self,
        channel_names: Sequence[str],
        out_channels: int,
        norm_groups: int = 8,
        init_tau_days: float = 7.0,
    ) -> None:
        super().__init__()
        names = list(channel_names)
        self.days_idx = names.index("s1_days_since") if "s1_days_since" in names else None
        self.valid_idx = names.index("s1_valid_today") if "s1_valid_today" in names else None
        self.feat_indices = [i for i in range(len(names)) if i not in (self.days_idx, self.valid_idx)]
        in_c = max(1, len(self.feat_indices) + (1 if self.valid_idx is not None else 0))

        # Initialize tau_param such that softplus(tau_param) + 0.5 == init_tau_days
        target = max(0.6, float(init_tau_days) - 0.5)
        init_raw = math.log(math.expm1(target))
        self.tau_param = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))

        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_channels, kernel_size=1),
            PixelGroupNorm(norm_groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
        )
        self.gate = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, x_mod: torch.Tensor) -> torch.Tensor:
        if self.feat_indices:
            feats = x_mod[:, self.feat_indices, :, :]
        else:
            feats = x_mod[:, :1, :, :]
        if self.days_idx is not None:
            tau = F.softplus(self.tau_param.float()) + 0.5
            days = torch.clamp(x_mod[:, self.days_idx : self.days_idx + 1, :, :].float(), min=0.0, max=30.0)
            decay = torch.exp(-days / tau).to(dtype=feats.dtype)
            feats = feats * decay
        if self.valid_idx is not None:
            v = x_mod[:, self.valid_idx : self.valid_idx + 1, :, :]
            feats = torch.cat([feats, v], dim=1)
        return self.gate * self.net(feats)


class _CDLPhenologyStem(nn.Module):
    """Low-capacity 1x1 interaction between CDL crop fractions and base phenology/seasonal signals."""

    def __init__(
        self,
        cdl_channels: int,
        out_channels: int,
        phenology_base_indices: Sequence[int] = (5, 6, 22, 23),
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.phenology_indices = tuple(int(i) for i in phenology_base_indices)
        in_c = int(cdl_channels) + len(self.phenology_indices)
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_channels, kernel_size=1),
            PixelGroupNorm(norm_groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
        )
        self.gate = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, x_cdl: torch.Tensor, x_base: torch.Tensor) -> torch.Tensor:
        valid_idx = [i for i in self.phenology_indices if i < x_base.shape[1]]
        if valid_idx:
            pheno = x_base[:, valid_idx, :, :]
            z = torch.cat([x_cdl, pheno], dim=1)
        else:
            z = x_cdl
        return self.gate * self.net(z)


@register_model("mega_sm_net")
class MegaSMNet(nn.Module):
    """Unified multi-modal Residual Attention U-Net built on the EXP-00 v2 champion."""

    def __init__(
        self,
        in_channels: int = 25,
        base_channels: int = 25,
        out_channels: int = 1,
        channels: Sequence[int] = (48, 96),
        norm_groups: int = 8,
        decoder_dropout: float = 0.15,
        pad_multiple: int = 8,
        static_channels: int = 8,
        use_static_film: bool = True,
        use_spca: bool = True,
        spca_mode: str = "sensor_family",
        static_noise_std: float = 0.15,
        static_dropout: float = 0.30,
        film_mode: str = "pre_norm",
        use_climate_prior: bool = False,
        prior_channels: int = 5,
        prior_noise_std: float = 0.05,
        porosity_head_mode: str = "sigmoid",
        head_temperature: float = 1.5,
        modality_slices: dict[str, tuple[int, int] | slice] | None = None,
        modality_channel_names: dict[str, Sequence[str]] | None = None,
        modality_dropout_probs: dict[str, float] | None = None,
        default_modality_dropout: float = 0.20,
    ) -> None:
        super().__init__()
        ch = tuple(int(c) for c in channels)
        if len(ch) < 2 or len(ch) > 4:
            raise ValueError(f"MegaSMNet expects 2..4 encoder levels, got {ch}")
        self.in_channels = int(in_channels)
        self.base_channels = min(int(base_channels), self.in_channels)
        self.out_channels = int(out_channels)
        self.channels = ch
        self.norm_groups = int(norm_groups)
        self.decoder_dropout = float(decoder_dropout)
        self.pad_multiple = int(pad_multiple)
        self.static_channels = int(static_channels)
        self.use_static_film = bool(use_static_film)
        self.use_spca = bool(use_spca)
        self.spca_mode = normalize_spca_mode(spca_mode)
        self.film_mode = str(film_mode).strip().lower()
        self.use_climate_prior = bool(use_climate_prior)
        self.prior_channels = int(prior_channels)
        self.prior_noise_std = float(prior_noise_std)
        self.porosity_head_mode = str(porosity_head_mode).strip().lower()
        self.head_temperature = float(head_temperature)

        # Base stem identical to LocalResAttnUNet
        self.in_proj = nn.Conv2d(self.base_channels, ch[0], kernel_size=1)

        # Normalize modality slices
        norm_slices: dict[str, tuple[int, int]] = {}
        if modality_slices:
            for k, v in modality_slices.items():
                if isinstance(v, slice):
                    norm_slices[k] = (int(v.start or 0), int(v.stop))
                else:
                    norm_slices[k] = (int(v[0]), int(v[1]))
        else:
            norm_slices["base"] = (0, self.base_channels)
            if self.in_channels > self.base_channels:
                norm_slices["extra"] = (self.base_channels, self.in_channels)
        self.modality_slices = norm_slices
        self.modality_dropout_probs: dict[str, float] = {
            k: float((modality_dropout_probs or {}).get(k, default_modality_dropout))
            for k in self.modality_slices
            if k != "base"
        }

        self.modality_stems = nn.ModuleDict()
        ch_names_map = modality_channel_names or {}
        for grp, (s0, s1) in self.modality_slices.items():
            if grp == "base" or s1 <= s0:
                continue
            grp_c = s1 - s0
            grp_names = list(ch_names_map.get(grp, ()))
            g_low = grp.lower()
            if "swir" in g_low or "flux" in g_low:
                self.modality_stems[grp] = _SWIRFluxStem(grp_c, ch[0], norm_groups=norm_groups)
            elif "s1" in g_low or "sar" in g_low:
                self.modality_stems[grp] = _S1SARStem(grp_names, ch[0], norm_groups=norm_groups)
            elif "cdl" in g_low or "crop" in g_low:
                self.modality_stems[grp] = _CDLPhenologyStem(grp_c, ch[0], norm_groups=norm_groups)
            else:
                self.modality_stems[grp] = _MRMSStem(grp_c, ch[0], norm_groups=norm_groups)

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
            LowRankClimateSoilPrior(prior_channels=self.prior_channels, noise_std=self.prior_noise_std)
            if self.use_climate_prior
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

    def _compute_stem_features(self, x_padded: torch.Tensor) -> torch.Tensor:
        b0, b1 = self.modality_slices["base"]
        x_base = x_padded[:, b0:b1, :, :]
        h0 = self.in_proj(x_base)
        for grp, stem in self.modality_stems.items():
            s0, s1 = self.modality_slices[grp]
            x_mod = x_padded[:, s0:s1, :, :]
            if isinstance(stem, _CDLPhenologyStem):
                res = stem(x_mod, x_base)
            else:
                res = stem(x_mod)
            if self.training:
                drop_p = self.modality_dropout_probs.get(grp, 0.0)
                if drop_p >= 1.0:
                    res = res * 0.0
                elif drop_p > 0.0:
                    keep = (torch.rand((x_padded.shape[0], 1, 1, 1), device=x_padded.device) >= drop_p).to(dtype=res.dtype)
                    res = res * keep
            h0 = h0 + res
        return h0

    def _forward_features(self, x_padded: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        h0 = self._compute_stem_features(x_padded)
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
        if x.ndim == 5:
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
