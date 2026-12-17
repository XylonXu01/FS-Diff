from __future__ import annotations

import unittest

import numpy as np
import torch
from PIL import Image

from data import MODES, SCALES
from model.backbone.source_skip import SourceSkip
from model.runtime import choose_context
from model.sampling import (
    add_color,
    aligned_inputs,
    starts,
    synthesize_native_inputs,
    tiled_merge,
)


class NativeSize(unittest.TestCase):
    def test_all_scales_and_modes_preserve_exact_original_dimensions(self):
        rgb = Image.new("RGB", (641, 479), color=(80, 155, 90))
        ir = rgb.convert("L")
        for scale in SCALES:
            low = tuple((x + scale - 1) // scale for x in rgb.size)
            for mode in MODES:
                a = ir.resize(low) if mode != "vi-lr" else ir
                b = rgb.resize(low) if mode != "ir-lr" else rgb
                c, d = synthesize_native_inputs(ir, rgb, scale, mode)
                self.assertEqual((a.size, b.size), (c.size, d.size))
                x, y = aligned_inputs(a, b, scale, mode, rgb.size)
                self.assertEqual(x.size, rgb.size)
                self.assertEqual(y.size, rgb.size)
                self.assertEqual(add_color(x, y).size, rgb.size)
            x, y = aligned_inputs(ir.resize(low), rgb.resize(low), scale, "both-lr")
            self.assertEqual(x.size, tuple(o * scale for o in low))
            self.assertEqual(y.size, x.size)

    def test_reject_unaligned_dimensions(self):
        with self.assertRaises(ValueError):
            aligned_inputs(Image.new("L", (100, 90)), Image.new("RGB", (101, 90)), 4, "both-lr")
        with self.assertRaises(ValueError):
            aligned_inputs(Image.new("L", (130, 90)), Image.new("RGB", (500, 360)), 4, "ir-lr")

    def test_tiles_keep_exact_geometry_and_values(self):
        for w, h in [(641, 479), (129, 257), (47, 19), (1, 77), (128, 128)]:
            ref = ((np.indices((h, w)).sum(axis=0) * 3) % 256).astype(np.uint8)
            ir = Image.fromarray(ref)
            result = tiled_merge(
                ir, ir.convert("RGB"), lambda tiles, *_: np.stack([np.array(a) for a, b in tiles]), batch=3
            )
            self.assertEqual(result.shape, (h, w))
            np.testing.assert_array_equal(result.round().astype(np.uint8), ref)
        self.assertEqual(starts(129), [0, 1])
        self.assertEqual(starts(224), [0, 96])

    def test_overlap_alignment_reduces_brightness_bands(self):
        h, w = 249, 347
        grid = np.indices((h, w)).sum(axis=0)
        ref = (40 + grid / 5).astype(np.uint8)
        ir = Image.fromarray(ref)
        vi = ir.convert("RGB")

        def predict(tiles, boxes, _):
            return np.stack(
                [
                    np.asarray(a, dtype=np.float32) + (box[0] // 90 - 1) * 15
                    for (a, _), box in zip(tiles, boxes, strict=True)
                ]
            )

        a = tiled_merge(ir, vi, predict, match_brightness=False)
        b = tiled_merge(ir, vi, predict, match_brightness=True)
        self.assertLess(np.std(b - ref), 0.15 * np.std(a - ref))


class TrainingComponents(unittest.TestCase):
    def test_source_selection_is_per_example(self):
        src = torch.tensor(
            [
                [[1.0, 5.0], [2.0, 2.0]],
                [[1.0, 5.0], [2.0, 2.0]],
                [[1.0, 5.0], [2.0, 2.0]],
                [[1.0, 5.0], [2.0, 2.0]],
            ]
        )
        a, b = choose_context(src, src * 2, torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]]))
        torch.testing.assert_close(a, torch.tensor([[1.0, 5.0], [2.0, 2.0], [2.0, 5.0], [2.0, 5.0]]))
        torch.testing.assert_close(a * 2, b)

    def test_source_skip_starts_exact_and_handles_endpoint_noise(self):
        skip = SourceSkip()
        x = torch.randn(3, 9, 17, 19)
        eps = torch.randn(3, 3, 17, 19, requires_grad=True)
        level = torch.tensor([[0.00004], [0.7], [1.0]])
        self.assertEqual(sum(p.numel() for p in skip.parameters()), 1747)
        output = skip(x, level, eps)
        torch.testing.assert_close(output, eps, atol=0.0, rtol=0.0)
        output.square().mean().backward()
        self.assertTrue(skip.layers[-1].weight.grad.isfinite().all())
        self.assertTrue(skip.layers[-1].weight.grad.abs().sum() > 0)
