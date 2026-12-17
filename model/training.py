"""Supervise the deployed DDIM trajectory using paired fusion targets."""

import math

import torch
from torch.utils.data import DataLoader

from data import MODES
from data.dataset import TrainingTiles, batches, paired_images

from .loss import fusion_terms
from .runtime import (
    Guidance,
    atomic_save,
    build_diffusion,
    selected_gpu,
    tensor_image,
)
from .sampling import ddim


def optimizer(net):
    # Base network, source skip and intensity prior rates, respectively.
    base, skip, prior = {2: (2.5e-5, 4e-5, 2.5e-5), 4: (3.5e-5, 5e-5, 3e-5), 8: (6e-6, 8e-6, 6e-6)}[net.scale]
    rates = {"denoise_fn": base, "denoise_fn.source_skip": skip, "intensity_prior": prior}
    if net.scale == 8:
        rates.update(dual_prior=prior, dual_detail=prior, detail_head=3e-5)
    groups = {name: {"params": [], "lr": lr, "initial_lr": lr} for name, lr in rates.items()}
    for name, param in net.named_parameters():
        group = "denoise_fn.source_skip" if name.startswith("denoise_fn.source_skip.") else name.split(".")[0]
        groups[group]["params"].append(param)
    return torch.optim.AdamW(list(groups.values()), fused=next(net.parameters()).is_cuda)


def schedule(scale, step, total):
    if scale == 8:
        return 1.0
    warmup = min(64, max(1, total // 2))
    if step <= warmup:
        return step / warmup
    return 0.6 + 0.4 * math.cos(math.pi * (step - warmup) / (total - warmup))


def update(net, opt, guide, batch):
    device = next(net.parameters()).device
    opt.zero_grad(set_to_none=True)
    cond = tensor_image(batch["condition"], device)
    target = tensor_image(batch["target"], device)[:, None]
    noise = batch["noise"].to(device)
    image, degradation = guide.context(batch["clip"], device, "bf16")
    modes = batch["mode"]
    ids = torch.tensor([MODES.index(m) for m in modes], device=device)
    clean = ddim(net, cond, image, degradation, noise, mode=modes)
    terms = fusion_terms(clean.mean(1, keepdim=True), target, cond[:, :1], ids, net.scale)
    loss = sum(terms.values()).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.5, error_if_nonfinite=True)
    opt.step()
    return loss.item(), norm.item()


def export(net):
    # Match release precision for large weights, keeping the full FP32 schedule.
    state = {
        k: (v.half() if v.ndim >= 2 and v.numel() >= 4096 else v).cpu() for k, v in net.state_dict().items()
    }
    return {"scale": net.scale, "model": state}


def train(args):
    pairs = paired_images(args.data)
    dev = selected_gpu()
    torch.manual_seed(args.seed)
    net = build_diffusion(dev, args.scale, dropout=0.0)
    net.train()
    opt = optimizer(net)
    guide = Guidance(dev)
    data = TrainingTiles(pairs, args.scale, args.seed)
    loader = DataLoader(
        data,
        batch_sampler=batches(len(data), args.steps, args.batch_size, args.seed),
        num_workers=2,
        pin_memory=True,
    )
    args.run.mkdir(exist_ok=True, parents=True)
    for step, batch in enumerate(loader, 1):
        ratio = schedule(net.scale, step, args.steps)
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * ratio
        loss, norm = update(net, opt, guide, batch)
        print(f"Step {step}/{args.steps} loss={loss:.6f} norm={norm:.6f}", flush=True)
        if step % 500 == 0 or step == args.steps:
            atomic_save(args.run / "model.pt", export(net))
            print(f"Saved {args.run / 'model.pt'}", flush=True)
