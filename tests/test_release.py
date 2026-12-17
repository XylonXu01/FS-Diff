"""Local checkpoint integrity and strict loader tests."""

import unittest

import torch

from data import SCALES
from model.backbone.source_skip import GatedSourceSkip, SourceSkip
from model.detail import DetailHead
from model.runtime import (
    DA_SHA,
    DA_WEIGHTS,
    WEIGHT_DIR,
    build_diffusion,
    load_checkpoint,
    sha256,
)


class ReleaseTests(unittest.TestCase):
    @unittest.skipUnless(DA_WEIGHTS.is_file(), "Local DA-CLIP weights required")
    def test_merged_daclip(self):
        self.assertEqual(DA_WEIGHTS, WEIGHT_DIR / "daclip.pt")
        self.assertEqual(sha256(DA_WEIGHTS), DA_SHA)
        state = torch.load(str(DA_WEIGHTS), map_location="cpu", weights_only=True, mmap=True)
        self.assertEqual(state["visual_control.proj"].shape, (768, 512))
        self.assertTrue(all(torch.is_tensor(v) for v in state.values()))

    def test_zero_dc_and_decoder_gradient(self):
        head = DetailHead()
        feat = torch.randn(3, 64, 16, 16, requires_grad=True)
        clean = torch.zeros(3, 3, 16, 16)
        cond = torch.randn(3, 6, 16, 16)
        ids = torch.arange(3)
        pred = head(cond, clean, ids, feat)
        self.assertLess(pred.mean((2, 3)).abs().max().item(), 1e-6)
        pred.square().mean().backward()
        self.assertGreater(feat.grad.norm().item(), 0.0)

    def test_weight_paths_are_relative(self):
        self.assertFalse(WEIGHT_DIR.is_absolute())
        self.assertFalse(DA_WEIGHTS.is_absolute())

    def test_release_compatibility(self):
        for scale in SCALES:
            with self.subTest(scale=scale):
                path = WEIGHT_DIR / f"x{scale}/best.pt"
                if not path.exists():
                    self.skipTest("Local weights required")
                cp = load_checkpoint(path, expected_scale=scale)
                self.assertEqual(set(cp), {"scale", "model"})
                self.assertTrue(all(torch.is_tensor(v) for v in cp["model"].values()))
                net = build_diffusion(torch.device("cpu"), scale)
                net.load_state_dict(cp["model"], strict=True)
                skip = GatedSourceSkip if scale == 8 else SourceSkip
                self.assertIs(type(net.denoise_fn.source_skip), skip)
                self.assertEqual(any(k.startswith("detail_head.") for k in cp["model"]), scale == 8)
                del net, cp
