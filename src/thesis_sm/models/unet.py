"""EXP-00 Reference 32-base Residual Attention U-Net for 9 km -> 1 km SMAP downscaling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from thesis_sm.modeling.spatial_ops import reflection_pad, unpad_tensor
from thesis_sm.models.registry import register_model


def _resolve_norm_groups(num_channels: int, requested_groups: int) -> int:
    limit = min(int(num_channels), max(1, int(requested_groups)))
    for g in range(limit, 0, -1):
        if num_channels % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    """Residual convolutional block with GroupNorm, SiLU, optional spatial Dropout2d, and 1x1 skip."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_groups: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_resolve_norm_groups(in_channels, norm_groups), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_resolve_norm_groups(out_channels, norm_groups), out_channels)
        self.drop = nn.Dropout2d(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.drop(F.silu(self.norm2(h)))
        h = self.conv2(h)
        return h + self.skip(x)


class AdditiveAttentionGate(nn.Module):
    """Oktay et al. (2018) additive attention gate on U-Net skip connections using GroupNorm."""

    def __init__(
        self,
        g_channels: int,
        x_channels: int,
        inter_channels: int | None = None,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        f_int = inter_channels if inter_channels is not None else max(8, x_channels // 2)
        g_int = _resolve_norm_groups(f_int, norm_groups)
        self.w_g = nn.Sequential(
            nn.Conv2d(g_channels, f_int, kernel_size=1, bias=True),
            nn.GroupNorm(g_int, f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(x_channels, f_int, kernel_size=1, bias=True),
            nn.GroupNorm(g_int, f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        attn = self.psi(F.silu(self.w_g(g) + self.w_x(x)))
        return x * attn


class UpBlock(nn.Module):
    """Checkerboard-free 2x bilinear upsampling followed by a 3x3 convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(x)


@register_model("exp00_res_attn_unet")
class Exp00ResAttnUNet(nn.Module):
    """4-level 32-base Residual Attention U-Net predicting 1 km residual delta_theta over SMAP L4."""

    def __init__(
        self,
        in_channels: int = 30,
        out_channels: int = 1,
        channels: Sequence[int] = (32, 64, 128, 256),
        norm_groups: int = 8,
        decoder_dropout: float = 0.15,
        pad_multiple: int = 16,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        ch = tuple(int(c) for c in channels)
        if len(ch) != 4:
            raise ValueError(f"Exp00ResAttnUNet expects 4 encoder channel widths, got {ch}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.channels = ch
        self.norm_groups = int(norm_groups)
        self.decoder_dropout = float(decoder_dropout)
        self.pad_multiple = int(pad_multiple)
        self.activation_checkpointing = bool(activation_checkpointing)

        # 4-level encoder: 176x288 -> 88x144 -> 44x72 -> 22x36 -> 11x18
        self.enc_blocks = nn.ModuleList(
            [
                ResBlock(self.in_channels, ch[0], norm_groups=norm_groups, dropout=0.0),
                ResBlock(ch[0], ch[1], norm_groups=norm_groups, dropout=0.0),
                ResBlock(ch[1], ch[2], norm_groups=norm_groups, dropout=0.0),
                ResBlock(ch[2], ch[3], norm_groups=norm_groups, dropout=0.0),
            ]
        )
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

        # Bottleneck at 11x18
        self.bottleneck = ResBlock(ch[3], ch[3], norm_groups=norm_groups, dropout=0.0)

        # 4-level decoder with additive attention gates on every skip connection
        up_in_ch = [ch[3], ch[2], ch[1], ch[0]]
        skip_ch = [ch[3], ch[2], ch[1], ch[0]]
        dec_out_ch = [ch[2], ch[1], ch[0], ch[0]]

        self.up_blocks = nn.ModuleList()
        self.attn_gates = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for g_c, s_c, out_c in zip(up_in_ch, skip_ch, dec_out_ch):
            self.up_blocks.append(UpBlock(g_c, g_c))
            self.attn_gates.append(AdditiveAttentionGate(g_c, s_c, norm_groups=norm_groups))
            self.dec_blocks.append(ResBlock(g_c + s_c, out_c, norm_groups=norm_groups, dropout=decoder_dropout))

        self.head_norm = nn.GroupNorm(_resolve_norm_groups(ch[0], norm_groups), ch[0])
        self.head_conv = nn.Conv2d(ch[0], self.out_channels, kernel_size=1)
        nn.init.zeros_(self.head_conv.bias)
        nn.init.normal_(self.head_conv.weight, mean=0.0, std=1e-3)

    def _run_block(self, block: nn.Module, *args: torch.Tensor) -> torch.Tensor:
        if self.activation_checkpointing and self.training and any(a.requires_grad for a in args):
            return grad_checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def forward_padded(self, x_padded: torch.Tensor) -> torch.Tensor:
        """Run U-Net encoder-decoder on an already padded tensor divisible by `pad_multiple`."""
        skips: list[torch.Tensor] = []
        h = x_padded
        for enc in self.enc_blocks:
            h = self._run_block(enc, h)
            skips.append(h)
            h = self.pool(h)

        h = self._run_block(self.bottleneck, h)

        for up, gate, dec, skip in zip(self.up_blocks, self.attn_gates, self.dec_blocks, reversed(skips)):
            h = up(h)
            gated_skip = gate(h, skip)
            h = self._run_block(dec, torch.cat([h, gated_skip], dim=1))

        return self.head_conv(F.silu(self.head_norm(h)))

    def predict_residual(self, x: torch.Tensor) -> torch.Tensor:
        """Reflection-pad `(B, C, H, W)` to `pad_multiple`, run U-Net, and unpad to `(B, out_channels, H, W)`."""
        orig_shape = (int(x.shape[-2]), int(x.shape[-1]))
        x_pad, pad_tuple = reflection_pad(x, multiple=self.pad_multiple)
        out_pad = self.forward_padded(x_pad)
        return unpad_tensor(out_pad, orig_shape=orig_shape, pad_tuple=pad_tuple)

    def forward(
        self,
        x: torch.Tensor,
        sm_surface: torch.Tensor | None = None,
        return_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict 1 km soil moisture `sm_surface + delta_theta` when `sm_surface` is given, else `delta_theta`."""
        delta = self.predict_residual(x)
        if sm_surface is None:
            return delta
        theta_hat = sm_surface + delta
        if return_residual:
            return theta_hat, delta
        return theta_hat

    def count_parameters(self, trainable_only: bool = False) -> int:
        params = (p for p in self.parameters() if (not trainable_only or p.requires_grad))
        return int(sum(p.numel() for p in params))

    def get_stage2_param_groups(
        self,
        freeze_encoder_levels: Sequence[int] = (0, 1, 2),
        encoder_deep_lr: float = 1e-6,
        decoder_lr: float = 1e-5,
        weight_decay: float = 1e-4,
        freeze_bottleneck: bool = False,
        freeze_decoder_levels: Sequence[int] = (),
        decoder_dropout_override: float | None = None,
    ) -> list[dict[str, Any]]:
        """Freeze selected encoder/bottleneck/decoder levels and return Stage 2 LR parameter groups."""
        freeze_enc_set = set(int(i) for i in freeze_encoder_levels)
        freeze_dec_set = set(int(i) for i in freeze_decoder_levels)

        if decoder_dropout_override is not None:
            drop_p = float(decoder_dropout_override)
            for dec_blk in self.dec_blocks:
                for mod in dec_blk.modules():
                    if isinstance(mod, nn.Dropout2d):
                        mod.p = drop_p

        deep_params: list[nn.Parameter] = []
        for idx, enc in enumerate(self.enc_blocks):
            is_frozen = idx in freeze_enc_set
            for p in enc.parameters():
                p.requires_grad = not is_frozen
                if not is_frozen:
                    deep_params.append(p)

        for p in self.bottleneck.parameters():
            p.requires_grad = not bool(freeze_bottleneck)
            if not freeze_bottleneck:
                deep_params.append(p)

        dec_params: list[nn.Parameter] = []
        for idx, (up, gate, dec) in enumerate(zip(self.up_blocks, self.attn_gates, self.dec_blocks)):
            is_frozen = idx in freeze_dec_set
            for mod in (up, gate, dec):
                for p in mod.parameters():
                    p.requires_grad = not is_frozen
                    if not is_frozen:
                        dec_params.append(p)

        for mod in (self.head_norm, self.head_conv):
            for p in mod.parameters():
                p.requires_grad = True
                dec_params.append(p)

        groups: list[dict[str, Any]] = []
        if deep_params:
            groups.append({"params": deep_params, "lr": float(encoder_deep_lr), "weight_decay": float(weight_decay)})
        if dec_params:
            groups.append({"params": dec_params, "lr": float(decoder_lr), "weight_decay": float(weight_decay)})
        return groups
