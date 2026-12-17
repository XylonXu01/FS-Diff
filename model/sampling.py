from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image

from data import BICUBIC, MODES, PATCH, SCALES, chw, clip_chw

from .runtime import autocast, tensor_image


def ddim_indices(n_training, n_sampling):
    if not 1 <= n_sampling <= n_training:
        raise ValueError(f"DDIM steps must be between 1 and {n_training}")
    return torch.linspace(n_training - 1, 0, n_sampling).round().to(torch.long).tolist()


def ddim(net, condition, image, degradation, noise, precision="bf16", steps=None, mode=None):
    if condition.ndim != 4 or condition.shape[1] != 6 or noise.shape != condition[:, :3].shape:
        raise ValueError(f"Incompatible condition and noise: {condition.shape} / {noise.shape}")
    x = noise.float()
    alpha = net.alphas_cumprod
    with autocast(x.device, precision):
        mixed_mask = None
        if hasattr(net, "dual_prior"):
            if isinstance(mode, (tuple, list)):
                if len(mode) != len(x) or any(m not in MODES for m in mode):
                    raise ValueError("Expected a valid LR mode per sample")
                mixed_mask = torch.tensor([m == "both-lr" for m in mode], device=x.device).view(-1, 1, 1, 1)
            elif mode not in MODES:
                raise ValueError("Specify the LR mode for the specialized ×8 sampler")
        use_dual = mode == "both-lr" or mixed_mask is not None
        if use_dual and hasattr(net, "dual_prior"):
            from .detail import predict_dual

            prior = predict_dual(net, condition).clamp(-1, 1)
            if mixed_mask is not None:
                prior = torch.where(mixed_mask, prior, net.intensity_prior(condition).clamp(-1, 1))
        else:
            prior = net.intensity_prior(condition).clamp(-1, 1)
        start = net.ddim_start + 1
        count = net.ddim_steps if steps is None else steps
        indices = ddim_indices(start, min(count, start))
        a0 = alpha[indices[0]]
        x = a0.sqrt() * prior + (1.0 - a0).sqrt() * x
        for j, t in enumerate(indices):
            a = alpha[t]
            gamma = a.sqrt()
            sigma = (1.0 - a).sqrt()
            level = gamma.view(1, 1).expand(x.size(0), 1)
            model_input = torch.cat((condition, x), dim=1)
            if x.is_cuda:
                model_input = model_input.contiguous(memory_format=torch.channels_last)
            use_detail = j == len(indices) - 1 and hasattr(net, "detail_head")
            kwargs = {"text_context": degradation, "image_context": image, "return_features": use_detail}
            if net.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                result = checkpoint(net.denoise_fn, model_input, level, use_reentrant=False, **kwargs)
            else:
                result = net.denoise_fn(model_input, level, **kwargs)
            if use_detail:
                eps, feat = result
            else:
                eps = result
            eps = eps.float()
            clean = ((x - sigma * eps) / gamma).clamp_(-1, 1)
            if j == len(indices) - 1:
                if use_detail:
                    modes = mode if isinstance(mode, (tuple, list)) else [mode] * len(x)
                    ids = torch.tensor([MODES.index(m) for m in modes], device=x.device)
                    return net.detail_head(condition, clean, ids, feat)
                return clean
            prev = alpha[indices[j + 1]]
            eps = (x - gamma * clean) / sigma.clamp_min(1.0e-7)
            x = prev.sqrt() * clean + (1.0 - prev).sqrt() * eps


def aligned_inputs(ir, vi, scale, mode, target_size=None):
    """Choose the exact final canvas size and prepare aligned native-size inputs."""
    if scale not in SCALES or mode not in MODES:
        raise ValueError(f"Bad scale or mode: {scale} / {mode}")
    if mode == "both-lr":
        if ir.size != vi.size:
            raise ValueError("In both-lr mode the two input sizes must agree")
        lows = (ir, vi)
        out = tuple(n * scale for n in ir.size) if target_size is None else tuple(target_size)
    else:
        low, high = (ir, vi) if mode == "ir-lr" else (vi, ir)
        lows = (low,)
        out = high.size
        if target_size is not None and tuple(target_size) != out:
            raise ValueError("Original size must match the high-resolution input")
    if min(out) <= 0 or any(abs(a * scale - b) >= scale for low in lows for a, b in zip(low.size, out)):
        raise ValueError(f"Low-resolution input(s) do not agree with scale ×{scale} and target {out}")
    return (
        ir.convert("L").resize(out, BICUBIC) if ir.size != out else ir.convert("L"),
        vi.convert("RGB").resize(out, BICUBIC) if vi.size != out else vi.convert("RGB"),
    )


def synthesize_native_inputs(ir, vi, scale, mode):
    if ir.size != vi.size:
        raise ValueError("Native infrared and visible images must already have matching geometry")
    if scale not in SCALES or mode not in MODES:
        raise ValueError(f"Bad scale or mode: {scale} / {mode}")
    low_size = tuple(math.ceil(n / scale) for n in ir.size)
    return (
        ir.resize(low_size, BICUBIC) if mode != "vi-lr" else ir,
        vi.resize(low_size, BICUBIC) if mode != "ir-lr" else vi,
    )


def starts(length, tile=PATCH, overlap=32):
    if tile < 1 or not 0 <= overlap < tile or length < tile:
        raise ValueError(f"Bad tile/overlap/length: {tile}/{overlap}/{length}")
    coords = list(range(0, length - tile + 1, tile - overlap))
    if coords[-1] != length - tile:
        coords.append(length - tile)
    return coords


def _padded(img, w, h):
    a = np.asarray(img)
    pad = [(0, h - img.height), (0, w - img.width)] + ([(0, 0)] if a.ndim == 3 else [])
    return Image.fromarray(np.pad(a, pad, mode="reflect" if min(img.size) > 1 else "edge"))


def _overlap_offsets(boxes, patches, grid_width, max_offset=40.0):
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr

    rows, cols, entries, target = [], [], [], []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        neighbors = (i + 1 if (i + 1) % grid_width else len(boxes), i + grid_width)
        for j in neighbors:
            if j >= len(boxes):
                continue
            u0, v0, u1, v1 = boxes[j]
            left, top, right, bottom = max(x0, u0), max(y0, v0), min(x1, u1), min(y1, v1)
            if right <= left or bottom <= top:
                continue
            a = patches[i][top - y0 : bottom - y0, left - x0 : right - x0]
            b = patches[j][top - v0 : bottom - v0, left - u0 : right - u0]
            delta = b - a
            center = np.median(delta)
            deviation = np.median(np.abs(delta - center))
            w = 1.0 / (1.0 + float(deviation) / 15.0)
            rows.extend((len(target), len(target)))
            cols.extend((i, j))
            entries.extend((w, -w))
            target.append(float(center) * w)
    if not target:
        return np.zeros(len(boxes), np.float32)
    system = coo_matrix((entries, (rows, cols)), shape=(len(target), len(boxes))).tocsr()
    offsets = lsqr(system, np.asarray(target), damp=0.15, atol=1e-5, btol=1e-5)[0]
    offsets = np.clip(offsets, -max_offset, max_offset)
    return (offsets - offsets.mean()).astype(np.float32)


def tiled_merge(ir, vi, predict, tile=PATCH, overlap=32, batch=4, match_brightness=True):
    if ir.size != vi.size or batch < 1:
        raise ValueError(f"Unaligned input sizes or invalid tile batch: {ir.size}, {vi.size}, {batch}")
    ow, oh = ir.size
    w, h = max(tile, ow), max(tile, oh)
    ir, vi = _padded(ir, w, h), _padded(vi, w, h)
    ys, xs = starts(h, tile, overlap), starts(w, tile, overlap)
    take = [(x, y, x + tile, y + tile) for y in ys for x in xs]
    result, denom = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    taper = np.linspace(0.02, 1.0, overlap, dtype=np.float32)
    patches = []
    for off in range(0, len(take), batch):
        boxes = take[off : off + batch]
        outputs = predict([(ir.crop(b), vi.crop(b)) for b in boxes], boxes, (w, h))
        if outputs.shape != (len(boxes), tile, tile) or not np.isfinite(outputs).all():
            raise ValueError(f"Tiled predictor returned unusable output: {outputs.shape}")
        patches.extend(outputs.astype(np.float32, copy=False))
    offsets = (
        _overlap_offsets(take, patches, len(xs))
        if match_brightness and overlap and len(take) > 1
        else np.zeros(len(take), np.float32)
    )
    for patch, offset, (x0, y0, x1, y1) in zip(patches, offsets, take, strict=True):
        wx = np.ones(tile, np.float32)
        wy = np.ones(tile, np.float32)
        if overlap:
            if x0:
                wx[:overlap] = taper
            if y0:
                wy[:overlap] = taper
            if x1 < w:
                wx[-overlap:] = taper[::-1]
            if y1 < h:
                wy[-overlap:] = taper[::-1]
        weight = wy[:, None] * wx
        result[y0:y1, x0:x1] += (patch + offset) * weight
        denom[y0:y1, x0:x1] += weight
    assert np.all(denom > 0)
    result /= denom
    return result[:oh, :ow]


@torch.inference_mode()
def infer_aligned(
    net,
    guide,
    ir,
    vi,
    device,
    precision,
    seed,
    steps=None,
    batch=4,
    match_brightness=True,
    mode=None,
    *,
    overlap=32,
    native_context=None,
):
    generator = torch.Generator().manual_seed(seed)
    full_noise = None
    net.eval()
    # Embed the native image pair once, and share the context across tiles.
    sources = (ir, vi) if native_context is None else native_context
    z = torch.from_numpy(np.stack([clip_chw(side) for side in sources])[None])
    context = guide.context(z, device, precision)

    def predict(tiles, boxes, padded):
        nonlocal full_noise
        if full_noise is None:
            w, h = padded
            full_noise = torch.randn(3, h, w, generator=generator)
        c = torch.from_numpy(np.stack([np.concatenate((chw(a), chw(b))) for a, b in tiles]))
        image, degradation = (v.expand(len(boxes), -1).contiguous() for v in context)
        noise = torch.stack([full_noise[:, y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]).to(device)
        output = ddim(net, tensor_image(c, device), image, degradation, noise, precision, steps, mode=mode)
        return output.float().mean(dim=1).add_(1).mul_(127.5).cpu().numpy()

    values = tiled_merge(ir, vi, predict, batch=batch, match_brightness=match_brightness, overlap=overlap)
    return Image.fromarray(np.rint(values).clip(0, 255).astype(np.uint8), "L")


def add_color(fused_gray, visible):
    a = visible.convert("RGB").resize(fused_gray.size, BICUBIC).convert("YCbCr")
    _, cb, cr = a.split()
    return Image.merge("YCbCr", (fused_gray.convert("L"), cb, cr)).convert("RGB")


def infer_paths(args):
    from data import open_image

    from .runtime import Guidance, build_diffusion, load_checkpoint, selected_gpu

    checkpoint = load_checkpoint(args.checkpoint, expected_scale=args.scale)
    scale = checkpoint["scale"]
    ir = open_image(args.ir, "L")
    vi = open_image(args.vi, "RGB")
    if args.native_inputs:
        if args.output_size is not None and tuple(args.output_size) != ir.size:
            raise ValueError("--output-size must match the original image in --native-inputs mode")
        args.output_size = ir.size
        ir, vi = synthesize_native_inputs(ir, vi, scale, args.mode)
    native_context = (ir, vi)
    ir, vi = aligned_inputs(ir, vi, scale, args.mode, args.output_size)
    device = selected_gpu()
    net = build_diffusion(device, scale)
    net.load_state_dict(checkpoint["model"], strict=True)
    guide = Guidance(device, args.weights)
    gray = infer_aligned(
        net,
        guide,
        ir,
        vi,
        device,
        args.precision,
        args.seed,
        args.ddim_steps,
        args.tile_batch,
        match_brightness=not args.no_match_tile_brightness,
        mode=args.mode,
        native_context=native_context,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gray.save(args.output)
    if args.color_output:
        args.color_output.parent.mkdir(parents=True, exist_ok=True)
        add_color(gray, vi).save(args.color_output)
    print(f"Saved {gray.width}×{gray.height} to {args.output}", flush=True)
