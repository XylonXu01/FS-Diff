from __future__ import annotations

import hashlib
import os
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from data import PATCH, SCALES

WEIGHT_DIR = Path(os.path.relpath(Path(__file__).with_name("weight")))
DA_WEIGHTS = WEIGHT_DIR / "daclip.pt"
DA_SHA = "eef9c9bf36bdddb760219cfddf68f0e8c6c7ef62552e5f7be4bea50baf9c331e"


def selected_gpu():
    """Use the first GPU visible to PyTorch, respecting CUDA_VISIBLE_DEVICES."""
    if not torch.cuda.is_available():
        raise RuntimeError("FS-Diff requires a CUDA-capable GPU visible to PyTorch")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(3)
    return device


def autocast(device, precision):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(4 * 1024 * 1024), b""):
            checksum.update(buf)
    return checksum.hexdigest()


def load_checkpoint(path, expected_scale=None):
    """Read the scale and model tensors without loading executable objects."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or set(state) != {"scale", "model"}:
        raise ValueError("Expected an FS-Diff checkpoint with scale and model")
    scale = state["scale"]
    if type(scale) is not int or scale not in SCALES:
        raise ValueError("Unsupported scale")
    if expected_scale is not None and expected_scale != scale:
        raise ValueError(f"Checkpoint is ×{scale}, CLI requested ×{expected_scale}")
    if not isinstance(state["model"], dict) or not state["model"]:
        raise ValueError("Missing model parameters")
    return state


def configure_scale(net, scale):
    """Install the layers and DDIM schedule for one fusion scale."""
    from .anchor import IntensityPrior

    if type(scale) is not int or scale not in SCALES:
        raise ValueError("Unsupported scale")
    device = next(net.parameters()).device
    net.scale = scale
    net.ddim_start, net.ddim_steps = {2: (160, 12), 4: (260, 16), 8: (420, 12)}[scale]
    net.intensity_prior = IntensityPrior().to(device)
    if scale == 8:
        from .detail import DetailHead, install

        install(net)
        net.detail_head = DetailHead().to(device, memory_format=torch.channels_last)
        net.denoise_fn.enable_degradation_gate(0.1)
    net.denoise_fn.enable_source_skip(gated=scale == 8)


def tensor_image(x, device):
    return x.to(device=device, non_blocking=True, dtype=torch.float32).div_(127.5).sub_(1)


def clip_inputs(x, device, model):
    x = x.to(device=device, non_blocking=True, dtype=torch.float32).div_(255.0)
    return (x - model.image_mean) / model.image_std


class Guidance(nn.Module):
    def __init__(self, device, weights=DA_WEIGHTS):
        super().__init__()
        if sha256(weights) != DA_SHA:
            raise ValueError(f"DA-CLIP weight checksum mismatch: {weights}")
        model = import_module("da-clip.encoder").DaCLIP()
        state = torch.load(str(weights), map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state, strict=True)
        self.clip = model.to(device).requires_grad_(False).eval()
        for name, values in (
            ("image_mean", (0.48145466, 0.4578275, 0.40821073)),
            ("image_std", (0.26862954, 0.26130258, 0.27577711)),
        ):
            v = torch.tensor(values, device=device, dtype=torch.float32)
            self.register_buffer(name, v.view(1, 3, 1, 1), persistent=False)
        with torch.no_grad():
            text = self.clip.clip.encode_prompts()
        self.register_buffer("text", F.normalize(text.float(), dim=-1), persistent=False)
        self.eval()

    def context(self, x, device, precision):
        b, sides = x.shape[:2]
        x = clip_inputs(x.flatten(0, 1), device, self)
        # no_grad, not inference_mode, because UNet needs to save these tensors for backward
        with torch.no_grad(), autocast(device, precision):
            image, degradation = self.clip(x)
        scores = F.normalize(degradation.float(), dim=-1) @ self.text.T
        return choose_context(
            image.float().reshape(b, sides, -1),
            degradation.float().reshape(b, sides, -1),
            scores.reshape(b, sides, 2).argmax(dim=-1),
        )


def choose_context(image, degradation, classes):
    """The classes are 0=clear, 1=blur; preserve the batch dimension."""
    choose_ir = ((classes[:, 0] == 0) & (classes[:, 1] == 1)).unsqueeze(1)
    choose_vi = ((classes[:, 1] == 0) & (classes[:, 0] == 1)).unsqueeze(1)

    def choose(x):
        return torch.where(
            choose_ir, x[:, 0], torch.where(choose_vi, x[:, 1], torch.maximum(x[:, 0], x[:, 1]))
        )

    return choose(image), choose(degradation)


def build_diffusion(device, scale, dropout=0.2):
    """Build the exact diffusion network used by the released checkpoints."""
    from model.backbone.diffusion import GaussianDiffusion
    from model.backbone.unet import UNet

    model = UNet(
        in_channel=9,
        out_channel=3,
        norm_groups=32,
        inner_channel=64,
        channel_mults=[1, 2, 4, 8, 8],
        attn_res=[16],
        res_blocks=2,
        dropout=dropout,
        image_size=PATCH,
    )
    net = GaussianDiffusion(model).to(device)
    if device.type == "cuda":
        net.denoise_fn.to(memory_format=torch.channels_last)
    configure_scale(net, scale)
    return net
