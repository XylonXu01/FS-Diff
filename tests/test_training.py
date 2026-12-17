"""CPU coverage for random initialization, paired sampling and differentiable DDIM."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from data import MODES, stable_seed
from data.dataset import TrainingTiles, batches, hard_box, paired_images
from model import loss
from model import training as tr
from model.runtime import atomic_save, configure_scale, load_checkpoint
from model.sampling import ddim, starts


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = nn.Conv2d(9, 3, 1)
        self.features = nn.Conv2d(9, 64, 1)
        self.source_skip = None
        self.calls = []

    def enable_source_skip(self, *, gated=False):
        self.source_skip = nn.Conv2d(9, 3, 1)
        return self.source_skip

    def enable_degradation_gate(self, value):
        self.gate = value

    def forward(self, x, t, return_features=False, **kw):
        self.calls.append(torch.is_grad_enabled())
        eps = self.eps(x) + self.source_skip(x)
        return (eps, self.features(x)) if return_features else eps


def model(scale):
    net = nn.Module()
    net.denoise_fn = Decoder()
    net.num_timesteps = 4000
    net.alphas_cumprod = torch.linspace(0.999999, 0.001, 4000)
    configure_scale(net, scale)
    return net


class Guide:
    def context(self, *args):
        return None, None


class TrainingTests(unittest.TestCase):
    def test_schedules(self):
        for scale, start, count in ((8, 420, 12), (4, 260, 16), (2, 160, 12)):
            net = model(scale)
            self.assertEqual((net.ddim_start, net.ddim_steps), (start, count))
            self.assertEqual(hasattr(net, "detail_head"), scale == 8)
            self.assertEqual(hasattr(net, "dual_prior"), scale == 8)
        with self.assertRaises(ValueError):
            model(3)

    def test_invalid_checkpoint(self):
        weights = {"weight": torch.ones(1)}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            for data in (
                {"scale": 2},
                {"scale": 2, "model": {}},
                {"scale": 3, "model": weights},
                {"scale": 2, "model": weights, "extra": 1},
            ):
                atomic_save(path, data)
                with self.assertRaises(ValueError):
                    load_checkpoint(path)
            atomic_save(path, {"scale": 2, "model": weights})
            with self.assertRaisesRegex(ValueError, "requested"):
                load_checkpoint(path, expected_scale=4)

    def test_spatial_and_loss_scale(self):
        x = torch.randn(3, 1, 32, 32, requires_grad=True)
        y = torch.randn_like(x)
        d = x - y
        ids = torch.arange(3)
        both = ids == 0

        for scale, kernels in ((2, (1, 2)), (4, (2, 4)), (8, (4, 8))):

            def char(x):
                return (x.square() + 1e-6).sqrt().mean((1, 2, 3))

            coarse = (
                sum(
                    F.avg_pool2d(d, k).diff(dim=axis).abs().mean((1, 2, 3))
                    for k in kernels
                    for axis in (2, 3)
                )
                / 4
            )
            low = char(F.avg_pool2d(d, scale)) + 0.5 * char(F.avg_pool2d(d, scale // 2))
            expected = 0.05 * char(d) + 0.08 * coarse + 0.65 * low
            spatial = loss.mode_aware_spatial(x, y, scale, both)
            torch.testing.assert_close(spatial[both], expected[both])
            actual = loss.fusion_terms(x, y, y, ids, scale=scale)
            torch.testing.assert_close(actual["spatial"], spatial)
            if scale == 8:
                torch.testing.assert_close(loss.fusion_terms(x, y, y, ids)["spatial"], spatial)
            grad = torch.autograd.grad(sum(actual.values()).mean(), x)[0]
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_edge_contrast_and_energy_floor(self):
        from model import loss as l

        torch.manual_seed(7)
        y = torch.randn(3, 1, 32, 32) * 0.18
        self.assertTrue((l.edge_loss(y, y) == 0).all())
        self.assertTrue((l.edge_loss(y, y * 0) == 0).all())
        for multiple, sign in ((0.5, -1), (1.5, 1)):
            scale = torch.tensor(multiple, requires_grad=True)
            l.edge_loss(y * scale, y).mean().backward()
            self.assertGreater(float(scale.grad) * sign, 0.0)
        self.assertTrue((l.edge_loss(-y, y) > 1.99).all())
        x = (y * 0.7).requires_grad_(True)
        l.local_std_loss(x, y, both=True).mean().backward()
        self.assertLess(float((x.grad * y).sum()), 0.0)
        self.assertGreater(l.local_std_loss(y, y * 0, both=True).mean(), 0.0)
        pred = torch.full((3, 1, 16), 1e-9, requires_grad=True)
        ref = torch.tensor([0.0, 1e-4, 0.08])[:, None, None].expand_as(pred)
        l.gated_psd(pred, ref).sum().backward()
        self.assertTrue(pred.grad.isfinite().all())
        self.assertLess(float(pred.grad[0].norm()), float(pred.grad[2].norm()))

    def test_training_and_export_for_all_scales(self):
        torch.manual_seed(55)
        batch = {
            "condition": torch.randint(256, (3, 6, 32, 32), dtype=torch.uint8),
            "target": torch.randint(256, (3, 32, 32), dtype=torch.uint8),
            "clip": None,
            "mode": MODES,
            "noise": torch.randn(3, 3, 32, 32),
        }
        for scale in (2, 4, 8):
            with self.subTest(scale=scale), TemporaryDirectory() as tmp:
                net = model(scale)
                opt = tr.optimizer(net)
                params = [p for g in opt.param_groups for p in g["params"]]
                self.assertCountEqual([id(p) for p in params], [id(p) for p in net.parameters()])
                value, norm = tr.update(net, opt, Guide(), batch)
                self.assertTrue(0 < value < float("inf") and 0 < norm < float("inf"))
                modules = [net.intensity_prior, net.denoise_fn.source_skip, net.denoise_fn.eps]
                if scale == 8:
                    modules.extend([net.dual_prior, net.dual_detail, net.detail_head, net.denoise_fn.features])
                for module in modules:
                    self.assertTrue(
                        any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
                    )
                path = Path(tmp) / "model.pt"
                atomic_save(path, tr.export(net))
                cp = load_checkpoint(path, expected_scale=scale)
                self.assertEqual(set(cp), {"scale", "model"})
                self.assertEqual(cp["scale"], scale)
                self.assertTrue(all(torch.is_tensor(v) for v in cp["model"].values()))
                clone = model(scale).eval()
                clone.load_state_dict(cp["model"], strict=True)
                with torch.no_grad():
                    pred = ddim(
                        clone, batch["condition"].float() / 127.5 - 1, None, None, batch["noise"], mode=MODES
                    )
                self.assertTrue(pred.isfinite().all())
                self.assertEqual(len(clone.denoise_fn.calls), clone.ddim_steps)

    def test_batch_schedule(self):
        for size in (1, 5, 64):
            a = list(batches(size, 4, 8, 123))
            self.assertEqual(a, list(batches(size, 4, 8, 123)))
            for batch in a:
                self.assertCountEqual([mode for _, mode, _ in batch], [MODES[0]] * 6 + list(MODES[1:]))
            stream = [sample for batch in a for sample in batch]
            for offset in range(0, len(stream), size):
                indices = [idx for idx, _, _ in stream[offset : offset + size]]
                self.assertEqual(len(indices), len(set(indices)))
            for i in range(size):
                visits = [visit for idx, _, visit in stream if idx == i]
                self.assertEqual(visits, list(range(len(visits))))
        for scale in (2, 4):
            total = 256
            self.assertAlmostEqual(tr.schedule(scale, 1, total), 1 / 64)
            self.assertAlmostEqual(tr.schedule(scale, 64, total), 1)
            self.assertAlmostEqual(tr.schedule(scale, total, total), 0.2)
        for scale in (2, 4, 8):
            self.assertEqual(tr.schedule(scale, 1, 1), 1)

    def test_paired_directory_and_tiles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = Image.fromarray(np.random.default_rng(22).integers(0, 256, (193, 259), dtype=np.uint8))
            for name in ("ir", "vi", "target"):
                (root / name).mkdir()
                img.save(root / name / ("one.jpg" if name == "vi" else "one.png"))
            rows = paired_images(root)
            self.assertEqual(len(rows), 1)
            dataset = TrainingTiles(rows, 8, 88)
            grid = [(x, y, x + 128, y + 128) for y in starts(193) for x in starts(259)]
            order = [hard_box(img, img, stable_seed(88, 0), j) for j in range(len(grid))]
            self.assertCountEqual(grid, order)
            expected = torch.randn(3, img.height, img.width, generator=torch.Generator().manual_seed(88))
            for mode in MODES:
                item = dataset[0, mode, 0]
                self.assertEqual(item["condition"].shape, (6, 128, 128))
                self.assertEqual(item["clip"].shape, (2, 3, 224, 224))
                np.testing.assert_array_equal(item["target"], np.asarray(img.crop(order[0])))
                if mode == "both-lr":
                    x, y, r, b = order[0]
                    torch.testing.assert_close(item["noise"], expected[:, y:b, x:r])
            img.save(root / "ir/extra.png")
            with self.assertRaisesRegex(ValueError, "Missing"):
                paired_images(root)
            img.save(root / "ir/one.jpg")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                paired_images(root)

    def test_reject_wrong_size(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "No training images"):
                paired_images(root)
            for name in ("ir", "vi", "target"):
                (root / name).mkdir()
                Image.new("L", (128, 129 if name == "vi" else 128)).save(root / name / "a.png")
            with self.assertRaisesRegex(ValueError, "aligned"):
                paired_images(root)

    def test_cli_blocks_overwrite_and_removed_options(self):
        import sr

        with TemporaryDirectory() as tmp:
            args = ["sr.py", "--scale", "4", "--steps", "1", "--data", tmp, "--run"]
            for extra in (["model/weight/x4"], [tmp, "--resume"], [tmp, "--eval"]):
                with patch("sys.argv", args + extra), patch("sys.stderr"), patch("model.training.train") as train:
                    with self.assertRaises(SystemExit) as err:
                        sr.main()
                    self.assertEqual(err.exception.code, 2)
                    train.assert_not_called()
