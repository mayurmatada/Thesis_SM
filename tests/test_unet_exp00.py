"""Unit tests for EXP-00 32-base Residual Attention U-Net and model registry."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from thesis_sm.models import Exp00ResAttnUNet, build_model, list_models, register_model


class TestExp00UNet(unittest.TestCase):
    def test_registry_and_error_paths(self) -> None:
        self.assertIn("exp00_res_attn_unet", list_models())
        model = build_model("exp00_res_attn_unet")
        self.assertIsInstance(model, Exp00ResAttnUNet)

        with self.assertRaises(KeyError):
            build_model("nonexistent_architecture")
        with self.assertRaises(ValueError):
            register_model("   ")(nn.Identity)
        with self.assertRaises(ValueError):
            register_model("exp00_res_attn_unet")(nn.Identity)
        with self.assertRaises(ValueError):
            Exp00ResAttnUNet(channels=(32, 64, 128))

        n_params = model.count_parameters()
        self.assertGreater(n_params, 3_500_000)
        self.assertLess(n_params, 5_500_000)

        has_groupnorm = False
        has_dropout2d = False
        for mod in model.modules():
            self.assertNotIsInstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
            self.assertNotIsInstance(mod, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d))
            if isinstance(mod, nn.GroupNorm):
                has_groupnorm = True
            if isinstance(mod, nn.Dropout2d):
                has_dropout2d = True
        self.assertTrue(has_groupnorm)
        self.assertTrue(has_dropout2d)
        self.assertEqual(len(model.attn_gates), 4)

    def test_bottleneck_shape_residual_head_and_activation_checkpointing(self) -> None:
        model = Exp00ResAttnUNet(in_channels=30, out_channels=1, channels=(32, 64, 128, 256))
        bottleneck_shapes: list[tuple[int, ...]] = []
        hook = model.bottleneck.register_forward_hook(lambda _m, _inp, out: bottleneck_shapes.append(tuple(out.shape)))
        try:
            x = torch.randn(2, 30, 167, 278, requires_grad=True)
            smap = torch.full((2, 1, 167, 278), 0.25)

            delta = model(x)
            self.assertEqual(tuple(delta.shape), (2, 1, 167, 278))
            self.assertEqual(bottleneck_shapes[-1], (2, 256, 11, 18))

            theta_hat, delta2 = model(x, sm_surface=smap, return_residual=True)
            self.assertEqual(tuple(theta_hat.shape), (2, 1, 167, 278))
            self.assertTrue(torch.allclose(theta_hat, smap + delta2))
        finally:
            hook.remove()

        # Activation checkpointing matches non-checkpointed eval output and backprops cleanly
        model.eval()
        x_det = torch.randn(1, 30, 32, 32, requires_grad=True)
        with torch.no_grad():
            y_no_ckpt = model(x_det)

        model.train()
        model.activation_checkpointing = True
        # Disable dropout randomness temporarily for deterministic parity check
        for m in model.modules():
            if isinstance(m, nn.Dropout2d):
                m.p = 0.0
        y_ckpt = model(x_det)
        self.assertTrue(torch.allclose(y_ckpt, y_no_ckpt, atol=1e-5))
        y_ckpt.mean().backward()
        self.assertTrue(torch.isfinite(x_det.grad).all())

    def test_stage2_freeze_and_optimizer_step_keeps_frozen_weights_identical(self) -> None:
        model = Exp00ResAttnUNet(in_channels=30, out_channels=1, channels=(32, 64, 128, 256))
        total_params = model.count_parameters(trainable_only=False)
        groups = model.get_stage2_param_groups(
            freeze_encoder_levels=(0, 1, 2),
            encoder_deep_lr=1e-6,
            decoder_lr=1e-5,
            weight_decay=1e-4,
        )
        self.assertEqual(len(groups), 2)
        self.assertAlmostEqual(groups[0]["lr"], 1e-6)
        self.assertAlmostEqual(groups[1]["lr"], 1e-5)

        trainable_params = model.count_parameters(trainable_only=True)
        self.assertLess(trainable_params, total_params)
        for lvl in (0, 1, 2):
            self.assertTrue(all(not p.requires_grad for p in model.enc_blocks[lvl].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.enc_blocks[3].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.bottleneck.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.dec_blocks.parameters()))

        frozen_before = {
            (lvl, name): p.detach().clone()
            for lvl in (0, 1, 2)
            for name, p in model.enc_blocks[lvl].named_parameters()
        }
        head_before = model.head_conv.weight.detach().clone()

        opt = torch.optim.AdamW(groups)
        x = torch.randn(1, 30, 32, 32)
        loss = model(x).pow(2).mean()
        loss.backward()
        opt.step()

        for lvl in (0, 1, 2):
            for name, p in model.enc_blocks[lvl].named_parameters():
                self.assertTrue(torch.equal(p, frozen_before[(lvl, name)]), f"Frozen parameter {(lvl, name)} changed!")
        self.assertFalse(torch.equal(model.head_conv.weight, head_before))

    def test_stage2_freeze_bottleneck_and_decoder_levels_with_dropout_override(self) -> None:
        model = Exp00ResAttnUNet(in_channels=30, out_channels=1, channels=(32, 64, 128, 256))
        groups = model.get_stage2_param_groups(
            freeze_encoder_levels=(0, 1, 2, 3),
            freeze_bottleneck=True,
            freeze_decoder_levels=(0, 1),
            decoder_dropout_override=0.25,
            decoder_lr=3e-5,
            weight_decay=1e-2,
        )
        self.assertEqual(len(groups), 1)
        self.assertAlmostEqual(groups[0]["lr"], 3e-5)
        self.assertAlmostEqual(groups[0]["weight_decay"], 1e-2)
        trainable = model.count_parameters(trainable_only=True)
        self.assertLess(trainable, 150_000)

        for lvl in (0, 1, 2, 3):
            self.assertTrue(all(not p.requires_grad for p in model.enc_blocks[lvl].parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.bottleneck.parameters()))
        for dlvl in (0, 1):
            self.assertTrue(all(not p.requires_grad for p in model.up_blocks[dlvl].parameters()))
            self.assertTrue(all(not p.requires_grad for p in model.attn_gates[dlvl].parameters()))
            self.assertTrue(all(not p.requires_grad for p in model.dec_blocks[dlvl].parameters()))
        for dlvl in (2, 3):
            self.assertTrue(all(p.requires_grad for p in model.dec_blocks[dlvl].parameters()))
        for dec_blk in model.dec_blocks:
            for mod in dec_blk.modules():
                if isinstance(mod, nn.Dropout2d):
                    self.assertAlmostEqual(mod.p, 0.25)

        frozen_dec0 = model.dec_blocks[0].conv1.weight.detach().clone()
        head_w = model.head_conv.weight.detach().clone()
        opt = torch.optim.AdamW(groups)
        loss = model(torch.randn(1, 30, 32, 32)).pow(2).mean()
        loss.backward()
        opt.step()
        self.assertTrue(torch.equal(model.dec_blocks[0].conv1.weight, frozen_dec0))
        self.assertFalse(torch.equal(model.head_conv.weight, head_w))

    def test_channels_last_and_smap_dropout_invariance(self) -> None:
        model = Exp00ResAttnUNet().eval()
        x = torch.randn(1, 30, 167, 278)
        x_cl = x.to(memory_format=torch.channels_last)
        with torch.no_grad():
            y_ref = model(x)
            y_cl = model(x_cl)
        self.assertTrue(torch.allclose(y_ref, y_cl, atol=1e-5))

        x_drop = x.clone()
        x_drop[:, :2] = 0.0
        with torch.no_grad():
            y_drop = model(x_drop)
        self.assertTrue(torch.isfinite(y_drop).all())

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            m_gpu = Exp00ResAttnUNet().to(device=dev, memory_format=torch.channels_last)
            xg = torch.randn(2, 30, 167, 278, device=dev).to(memory_format=torch.channels_last)
            sg = torch.full((2, 1, 167, 278), 0.25, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = m_gpu(xg, sm_surface=sg)
                loss = out.mean()
            loss.backward()
            self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
