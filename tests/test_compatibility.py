"""CPU regressions for the backbone and GPU selection."""

import os
import unittest
from unittest.mock import patch

import torch
from torch import nn

from model.backbone import sequence
from model.backbone.unet import UNet
from model.runtime import selected_gpu


class CompatibilityTests(unittest.TestCase):
    def test_both_vim_keyword_spellings(self):
        def original(dim, *, if_devide_out, **kwargs):
            self.assertTrue(if_devide_out)
            return nn.Identity()

        def revised(dim, *, if_divide_out, **kwargs):
            self.assertTrue(if_divide_out)
            return nn.Identity()

        for mixer in (original, revised):
            with self.subTest(mixer=mixer), patch.object(sequence, "Mamba", mixer):
                block = sequence.create_block(9, if_devide_out=True)
                self.assertIsInstance(block.norm, nn.LayerNorm)

    @torch.inference_mode()
    def test_backbone_forward_and_state_dict(self):
        net = UNet(in_channel=9, image_size=8, attn_res=(), channel_mults=(1,), res_blocks=1).eval()
        original = net.state_dict()
        self.assertFalse(any(k.startswith(("source_skip.", "deg_gate")) for k in original))
        net.load_state_dict(original, strict=True)
        x, time = torch.randn(2, 9, 8, 8), torch.tensor([[0.4], [0.7]])
        image, text = torch.randn(2, 512), torch.randn(2, 512)
        # The selective scan kernel runs on CUDA. Stub just that mixer on CPU.
        with patch.object(net.mamba.mixer, "forward", side_effect=lambda h, **kw: h):
            result = net(x, time, None, image)
            self.assertEqual(result.shape, (2, 3, 8, 8))
            epsilon, features = net(x, time, text, image, return_features=True)
            self.assertTrue(torch.equal(result, epsilon))
            self.assertEqual(features.shape, (2, 32, 8, 8))
            net.enable_degradation_gate(0.0)
            net.enable_source_skip()
            self.assertTrue(torch.equal(result, net(x, time, text, image)))

    def test_first_visible_gpu(self):
        for visible, count in ((None, 1), ("3,1", 2), ("GPU-example", 1)):
            with (
                self.subTest(visible=visible),
                patch.dict(os.environ),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.device_count", return_value=count),
                patch("torch.cuda.set_device") as select,
                patch("torch.set_num_threads"),
            ):
                if visible is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = visible
                self.assertEqual(selected_gpu(), torch.device("cuda:0"))
                select.assert_called_once_with(torch.device("cuda:0"))
                self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), visible)

    def test_no_visible_gpu(self):
        with patch("torch.cuda.is_available", return_value=False), patch("torch.cuda.set_device") as select:
            with self.assertRaisesRegex(RuntimeError, "CUDA-capable GPU"):
                selected_gpu()
            select.assert_not_called()
