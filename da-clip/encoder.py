"""DA-CLIP ViT-B/32 encoder for FS-Diff. See LICENSE and CITATION.cff."""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps).to(x.dtype)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ln_1 = LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, width // 64)
        self.ln_2 = LayerNorm(width)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", nn.Linear(width, 4 * width)),
                    ("gelu", nn.GELU()),
                    ("c_proj", nn.Linear(4 * width, width)),
                ]
            )
        )

    def forward(self, x, mask=None):
        q = self.ln_1(x)
        x = x + self.attn(q, q, q, need_weights=False, attn_mask=mask)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.resblocks = nn.ModuleList(ResidualAttentionBlock(width) for _ in range(12))

    def forward(self, x, mask=None, control=None):
        for block in self.resblocks:
            x = block(x, mask)
            if control is not None:
                # DA-CLIP applies the control residuals in reverse layer order.
                x += control.pop()
        return x


class ControlTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = Transformer(768)
        self.zero_modules = nn.ModuleList(nn.Linear(768, 768) for _ in range(12))

    def forward(self, x):
        residuals = []
        for block, projection in zip(self.transformer.resblocks, self.zero_modules):
            x = block(x)
            residuals.append(projection(x))
        return x, residuals


class VisionTransformer(nn.Module):
    def __init__(self, controller=False):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 768, 32, stride=32, bias=False)
        self.class_embedding = nn.Parameter(torch.empty(768))
        self.positional_embedding = nn.Parameter(torch.empty(50, 768))
        self.ln_pre = LayerNorm(768)
        self.transformer = ControlTransformer() if controller else Transformer(768)
        self.ln_post = LayerNorm(768)
        self.proj = nn.Parameter(torch.empty(768, 512))

    def forward(self, image, control=None):
        x = self.conv1(image).flatten(2).transpose(1, 2)
        cls = self.class_embedding.to(x.dtype).expand(len(x), 1, -1)
        x = torch.cat((cls, x), dim=1) + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x).transpose(0, 1)
        if control is None:
            x, residuals = self.transformer(x)
            return self.ln_post(x[0]) @ self.proj, residuals
        x = self.transformer(x, control=control)
        return self.ln_post(x[0]) @ self.proj


class CLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = VisionTransformer()
        self.transformer = Transformer(512)
        self.token_embedding = nn.Embedding(49408, 512)
        self.positional_embedding = nn.Parameter(torch.empty(77, 512))
        self.ln_final = LayerNorm(512)
        self.text_projection = nn.Parameter(torch.empty(512, 512))
        self.logit_scale = nn.Parameter(torch.empty(()))

    def encode_prompts(self):
        # Original ViT-B/32 tokens for the only two labels, "Clarity" and "blur".
        tokens = torch.zeros(2, 77, dtype=torch.long, device=self.positional_embedding.device)
        tokens[:, :3] = tokens.new_tensor([[49406, 21323, 49407], [49406, 27976, 49407]])
        x = self.token_embedding(tokens) + self.positional_embedding
        mask = x.new_full((77, 77), float("-inf")).triu_(1)
        x = self.transformer(x.transpose(0, 1), mask)
        return self.ln_final(x.transpose(0, 1))[:, 2] @ self.text_projection


class DaCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.clip = CLIP()
        self.visual = self.clip.visual
        self.visual_control = VisionTransformer(controller=True)
        self.logit_scale = nn.Parameter(torch.empty(()))

    def forward(self, image):
        degradation, control = self.visual_control(image)
        return self.visual(image, control), degradation
