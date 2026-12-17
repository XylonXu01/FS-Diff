"""Fusion loss terms on normalized luminance, with no auxiliary networks."""

import torch
from torch.nn import functional as F


def mean_sample(x):
    return x.flatten(1).mean(1)


def balanced_psd(pred_log, ref_log):
    # The log derivative amplifies tiny rings. Compensate with reference RMS
    # and explicit band weights, then normalize in the mid band.
    scale = (0.5 * ref_log.detach()).exp()
    rel = scale / scale[..., 4:12].mean(-1, keepdim=True).clamp_min(1e-7)
    band = [0.05, 0.15, 0.60, 0.85] + [1.05] * 7 + [0.95, 0.72, 0.45, 0.34, 0.26]
    weights = rel.clamp(max=1.5) * ref_log.new_tensor(band)
    weights = weights / weights[..., 4:12].mean(-1, keepdim=True).clamp_min(1e-7)
    err = (pred_log - ref_log).abs()
    mid, high = 0.50, 0.30
    deficit = (ref_log[..., 4:11] - pred_log[..., 4:11] - 0.03).relu()
    overshoot = (pred_log[..., 11:] - ref_log[..., 11:] - 0.04).relu()
    err = torch.cat((err[..., :4], err[..., 4:11] + mid * deficit, err[..., 11:] + high * overshoot), dim=-1)
    return mean_sample(weights * err)


def frequency(x, y, *, psd_weight, both):
    with torch.autocast(device_type=x.device.type, enabled=False):
        h, w = x.shape[-2:]
        r = torch.hypot(
            torch.fft.fftfreq(h, device=x.device)[:, None], torch.fft.rfftfreq(w, device=x.device)
        )
        radius = r / r.max().clamp_min(1e-8)
        bins = (radius.flatten() * 16).long().clamp_max(15)
        counts = r.new_zeros(16).scatter_add_(0, bins, torch.ones_like(radius.flatten()))

        def ring_power(magnitude):
            power = magnitude.square().flatten(2)
            summed = power.new_zeros(*power.shape[:2], 16)
            summed.scatter_add_(2, bins.expand_as(power), power)
            # Compare power ratios even in weak high-frequency bands.
            return summed / counts.clamp_min(1)

        a, b = (torch.fft.rfft2(u.float(), norm="ortho").abs() for u in (x, y))
        delta = a.log1p() - b.log1p()
        amp = mean_sample((1 + 4 * radius) * delta.abs())
        if both:
            psd = gated_psd(ring_power(a), ring_power(b))
        else:
            psd = balanced_psd(*((ring_power(t) + 1e-7).log() for t in (a, b)))
        return amp + psd_weight * psd


def low(x, k):
    return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)


def local_std_loss(x, y, *, both):
    def std(u, k):
        v = u.float()
        return ((low(v.square(), k) - low(v, k).square()).clamp_min(0) + 1e-6).sqrt()

    flat = std(y, 7) < 3.5 / 127.5
    texture = (~flat).float()

    def pool(t):
        return F.avg_pool2d(t, 8 if both else 4, ceil_mode=True)

    fraction = pool(texture)

    def regional(k):
        sx, sy = std(x, k), std(y, k)
        snow = mean_sample(flat * 2.5 * (sx - sy).relu())
        px, py = (pool(t * texture) / fraction.clamp_min(1e-6) for t in (sx, sy))
        if both:
            hinge = 0.55 * (0.96 * py - px).relu() + 0.25 * (px - 1.08 * py).relu()
            return snow + mean_sample(fraction * ((px - py).abs() + hinge))
        return snow + mean_sample(fraction * ((px - py).abs() + 0.25 * (px - 1.08 * py).relu()))

    return regional(3) + regional(7)


def mode_aware_spatial(x, y, scale, is_both_lr):
    diff = x - y

    def charbonnier(d):
        return mean_sample((d.square() + 1e-6).sqrt())

    pixel = charbonnier(diff)
    grad = (
        sum(
            mean_sample(z.diff(dim=d).abs())
            for z in (diff, F.avg_pool2d(diff, 2), F.avg_pool2d(diff, 4))
            for d in (2, 3)
        )
        / 6
    )
    low_s = charbonnier(F.avg_pool2d(diff, scale)) + 0.5 * charbonnier(F.avg_pool2d(diff, max(1, scale // 2)))
    single = pixel + 0.75 * grad
    coarse = (
        sum(
            mean_sample(F.avg_pool2d(diff, k).diff(dim=d).abs())
            for k in (max(1, scale // 2), scale)
            for d in (2, 3)
        )
        / 4
    )
    return torch.where(is_both_lr, 0.05 * pixel + 0.08 * coarse + 0.65 * low_s, single + 1.2 * low_s)


SINGLE_FREQUENCY = 0.052
SINGLE_PSD = 0.85
SINGLE_STD = 0.45
BOTH_FREQUENCY, BOTH_PSD = 0.075, 1.05


def gated_psd(power, reference):
    """One reference floor per ring. A dark tile cannot set the batch scale."""
    ref = reference.detach()
    eps = (0.02 * ref.mean(0, keepdim=True)).clamp_min(1e-5)
    rms = ref[..., 4:11].mean(dim=(-2, -1)).sqrt()
    gate = (rms / rms.mean().detach().clamp_min(1e-6)).clamp(0.20, 2.0)
    return gate * balanced_psd((power + eps).log(), (ref + eps).log())


def edge_loss(x, y):
    """Squared vector discrepancy divided by joint gradient energy, per tile."""
    with torch.autocast(device_type=x.device.type, enabled=False):

        def energy(z):
            return sum(mean_sample(z.diff(dim=d).square()) for d in (-2, -1))

        loss = 0.0
        for k in (1, 2, 4):
            f, t = (F.avg_pool2d(z.float(), k) for z in (x, y))
            ref = energy(t)
            weight = (ref / (4 / 127.5) ** 2).clamp(0, 1)
            loss = loss + weight * energy(f - t) / (energy(f) + ref + 1e-8)
        return loss / 3


def fusion_terms(x, y, ir, ids, scale=8):
    """Return actual weighted per-image terms for training."""
    both = ids.eq(0)
    # Compute the reference power floor only across the both-LR stratum.
    freq = x.new_zeros(len(x))
    for mask, is_both in ((both, True), (~both, False)):
        if mask.any():
            weight, psd = (BOTH_FREQUENCY, BOTH_PSD) if is_both else (SINGLE_FREQUENCY, SINGLE_PSD)
            freq[mask] = weight * frequency(x[mask], y[mask], psd_weight=psd, both=is_both)
    diff = x - y
    hot = (ir - low(ir, 15) > 30 / 127.5).float()
    return {
        "spatial": mode_aware_spatial(x, y, scale, both),
        "edge": 0.06 * both * edge_loss(x, y),
        "frequency": freq,
        "local_std": SINGLE_STD
        * torch.where(both, local_std_loss(x, y, both=True), local_std_loss(x, y, both=False)),
        "thermal": mean_sample(hot * (diff - low(diff, 15)).abs()),
        "brightness": 3.8 * mean_sample(diff.relu() * (x - 0.55).relu() / 0.45)
        + 1.5 * mean_sample(diff.relu() * (x - 0.90).relu() / 0.10)
        + 0.25 * diff.mean((1, 2, 3)).abs(),
    }
