"""Initialize DDIM from the aligned image pair."""

import torch
from torch import nn
from torch.nn import functional as F


class IntensityPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(6, 24, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(24, 1, 3, padding=1, padding_mode="replicate"),
        )

    def forward(self, cond):
        ir = cond[:, :1]
        vi = 0.299 * cond[:, 3:4] + 0.587 * cond[:, 4:5] + 0.114 * cond[:, 5:6]
        src = torch.cat((ir, vi), 1)
        local = F.avg_pool2d(src, 15, stride=1, padding=7, count_include_pad=False)
        features = torch.cat((src, src - local, src.mean((2, 3), keepdim=True).expand_as(src)), 1)
        return 0.5 * (ir + vi) + self.layers(features).float()
