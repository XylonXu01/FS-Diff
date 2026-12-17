"""A small, opt-in correction to the clean-image estimate using the aligned source pair."""

import torch
from torch import nn
from torch.nn import functional as F


class SourceSkip(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(9, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 3, 3, padding=1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, model_input, level, epsilon):
        gamma = level.float().reshape(-1, 1, 1, 1).clamp(0.0, 1.0)
        sigma = (1.0 - gamma.square()).clamp_min(0.0).sqrt()
        with torch.no_grad():
            candidate = (
                (model_input[:, 6:].float() - sigma * epsilon.float()) / gamma.clamp_min(1e-4)
            ).clamp_(-1.0, 1.0)
        source_and_candidate = torch.cat((model_input[:, :6], candidate), dim=1)
        correction = 0.5 * self.layers(source_and_candidate).float().tanh()
        # Converting a clean-image correction to epsilon this way avoids any division by small sigma.
        return epsilon.float() - gamma * sigma * correction


class GatedBlock(nn.Module):
    """Dilated spatial mixing with a local gate and pooled channel attention."""

    def __init__(self, width, dilation, *, depthwise=True):
        super().__init__()
        self.mix = nn.Conv2d(
            width, width, 3, dilation=dilation, padding=dilation, groups=width if depthwise else 1
        )
        self.gates = nn.Conv2d(width, 2 * width, 1)
        # On pooled 1x1 maps, linear layers avoid ambiguous channels-last strides
        # between convolution weights and gradients in fused AdamW.
        self.se = nn.Sequential(
            nn.Linear(width, width // 4), nn.SiLU(), nn.Linear(width // 4, width), nn.Sigmoid()
        )
        self.project = nn.Conv2d(width, width, 1)

    def forward(self, x):
        value, gate = self.gates(self.mix(x)).chunk(2, dim=1)
        value = value * F.silu(gate)
        attention = self.se(value.mean((2, 3)))[:, :, None, None]
        return x + self.project(value * attention)


class GatedSourceSkip(SourceSkip):
    """Add a gated, noise-aware correction to the source skip."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(12, 64, 3, padding=1)
        self.film = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 128))
        self.blocks = nn.Sequential(*(GatedBlock(64, d) for d in (1, 2, 4)))
        self.out = nn.Conv2d(64, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, model_input, level, epsilon):
        base = super().forward(model_input, level, epsilon)
        gamma = level.float().reshape(-1, 1, 1, 1).clamp(0.0, 1.0)
        sigma = (1.0 - gamma.square()).clamp_min(0.0).sqrt()
        with torch.no_grad():
            candidate = ((model_input[:, 6:].float() - sigma * base) / gamma.clamp_min(1e-4)).clamp_(
                -1.0, 1.0
            )
            high = candidate - F.avg_pool2d(candidate, 7, 1, 3, count_include_pad=False)
        h = self.stem(torch.cat((model_input[:, :6], candidate, high), 1))
        scale, shift = self.film(gamma.flatten(1))[:, :, None, None].chunk(2, 1)
        h = self.blocks((1 + scale) * h + shift)
        correction = 0.65 * self.out(h).float().tanh()
        return base - gamma * sigma * correction
