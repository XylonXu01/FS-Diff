"""Small optional detail predictor for the dual-LR ×8 sampler."""

import torch
from torch import nn
from torch.nn import functional as F

from model.backbone.source_skip import GatedBlock

from .anchor import IntensityPrior


def mean_filter(x, size):
    return F.avg_pool2d(x, size, stride=1, padding=size // 2, count_include_pad=False)


class DetailResidual(nn.Module):
    """Process local detail on a 4× coarser grid with a wide receptive field."""

    def __init__(self):
        super().__init__()
        width = 64
        self.amplitude = 0.45
        self.stem = nn.Conv2d(51, width, 3, padding=1, padding_mode="replicate")
        self.blocks = nn.Sequential(*(GatedBlock(width, d, depthwise=False) for d in (1, 2, 4, 1)))
        self.mix = nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate")
        self.out = nn.Conv2d(width, 16, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cond, prior):
        vi = 0.299 * cond[:, 3:4] + 0.587 * cond[:, 4:5] + 0.114 * cond[:, 5:6]
        src = torch.cat((cond[:, :1], vi, prior), 1)
        coarse = F.avg_pool2d(src, 4)
        detail = F.pixel_unshuffle(4 * (src - mean_filter(src, 13)), 4)
        z = self.stem(torch.cat((detail, coarse), 1).contiguous(memory_format=torch.channels_last))
        z = z + self.mix(self.blocks(z))
        r = F.pixel_shuffle(self.out(F.silu(z)), 4).float()
        # Limit changes in both local brightness and amplitude.
        return self.amplitude * torch.tanh(r - 0.85 * mean_filter(r, 15))


class DetailHead(nn.Module):
    """Predict a pixel-aligned luminance residual from final decoder features."""

    def __init__(self, width=64, feat_channels=64):
        super().__init__()
        self.feat_norm = nn.GroupNorm(32, feat_channels)
        self.stem = nn.Conv2d(9 + feat_channels, width, 3, padding=1, padding_mode="replicate")
        self.blocks = nn.Sequential(*(GatedBlock(width, d, depthwise=False) for d in (1, 2, 4, 8)))
        self.out = nn.Conv2d(width, 1, 3, padding=1, padding_mode="replicate")
        self.feat_skip = nn.Conv2d(feat_channels, 1, 1, bias=False)
        nn.init.normal_(self.out.weight, std=2e-3)
        nn.init.zeros_(self.out.bias)
        nn.init.normal_(self.feat_skip.weight, std=2e-3)
        # Keep these disabled noise weights for strict loading of published models.
        self.noise_proj = nn.Conv2d(3, width, 1, bias=False)
        self.noise_gate = nn.Conv2d(width, width, 1)

    def forward(self, cond, clean, ids, feat):
        if feat is None:
            raise ValueError("DetailHead requires final-step UNet decoder features")
        luma = clean.mean(1, keepdim=True)
        modes = (ids[:, None] == torch.arange(3, device=ids.device)).to(luma.dtype)
        modes = modes[:, :, None, None].expand(-1, -1, *luma.shape[-2:])
        feat_h = F.silu(self.feat_norm(feat)).to(luma.dtype)
        src = torch.cat((cond[:, :1], cond[:, 3:6], luma, luma - mean_filter(luma, 7), modes, feat_h), 1)
        h = self.stem(src.contiguous(memory_format=torch.channels_last))
        residual = self.out(F.silu(self.blocks(h))).float() + self.feat_skip(feat_h).float()
        raw = 0.65 * torch.tanh(residual - mean_filter(residual, 15))
        delta = raw - raw.mean((-2, -1), keepdim=True)
        return (luma + delta).clamp(-1, 1).expand(-1, 3, -1, -1)


def install(net):
    device = next(net.parameters()).device
    net.dual_prior = IntensityPrior().to(device)
    net.dual_detail = DetailResidual().to(device, memory_format=torch.channels_last)


def predict_dual(net, cond):
    anchor = net.dual_prior(cond)
    return anchor + net.dual_detail(cond, anchor)
