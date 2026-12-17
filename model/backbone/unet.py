import math

import torch
from torch import nn

from .attention import SpatialTransformer
from .sequence import create_block


# PositionalEncoding Source： https://github.com/lmnt-com/wavegrad/blob/master/src/wavegrad/model.py
class PositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype, device=noise_level.device) / count
        encoding = noise_level.unsqueeze(1) * torch.exp(-math.log(1e4) * step.unsqueeze(0))
        encoding = torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding


class FeatureWiseAffine(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.noise_func = nn.Sequential(nn.Linear(in_channels, out_channels))

    def forward(self, x, noise_embed):
        batch = x.shape[0]
        return x + self.noise_func(noise_embed).view(batch, -1, 1, 1)


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


# building block modules


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=32, dropout=0):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, dim),
            Swish(),
            nn.Dropout(dropout) if dropout != 0 else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1),
        )

    def forward(self, x):
        return self.block(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, noise_level_emb_dim=None, dropout=0, norm_groups=32):
        super().__init__()
        self.noise_func = FeatureWiseAffine(noise_level_emb_dim, dim_out)

        self.block1 = Block(dim, dim_out, groups=norm_groups)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb):
        h = self.block1(x)
        h = self.noise_func(h, time_emb)
        h = self.block2(h)
        return h + self.res_conv(x)


class ResnetBlocWithAttn(nn.Module):
    def __init__(
        self,
        dim,
        dim_out,
        *,
        dim_head=32,
        noise_level_emb_dim=None,
        norm_groups=32,
        dropout=0,
        with_attn=False,
        context_dim=512,
    ):
        super().__init__()
        self.with_attn = with_attn
        num_heads_in = dim // dim_head
        self.res_block = ResnetBlock(
            dim, dim_out, noise_level_emb_dim, norm_groups=norm_groups, dropout=dropout
        )
        if with_attn:
            self.attn = SpatialTransformer(dim_out, num_heads_in, dim_head, depth=1, context_dim=context_dim)

    def forward(self, x, time_emb, context=None):
        x = self.res_block(x, time_emb)
        if self.with_attn:
            x = self.attn(x, context)
        return x


class UNet(nn.Module):
    def __init__(
        self,
        in_channel=6,
        out_channel=3,
        inner_channel=32,
        norm_groups=32,
        channel_mults=(1, 2, 4, 8, 8),
        attn_res=(16,),
        res_blocks=3,
        dropout=0,
        image_size=128,
        context_dim=512,
    ):
        super().__init__()
        noise_level_channel = inner_channel
        self.noise_level_mlp = nn.Sequential(
            PositionalEncoding(inner_channel),
            nn.Linear(inner_channel, inner_channel * 4),
            Swish(),
            nn.Linear(inner_channel * 4, inner_channel),
        )
        self.prompt = nn.Parameter(torch.rand(1, inner_channel))
        self.text_mlp = nn.Sequential(
            nn.Linear(context_dim, inner_channel), nn.SiLU(), nn.Linear(inner_channel, inner_channel)
        )
        self.prompt_mlp = nn.Linear(inner_channel, inner_channel)

        num_mults = len(channel_mults)
        pre_channel = inner_channel
        feat_channels = [pre_channel]
        now_res = image_size
        downs = [nn.Conv2d(in_channel, inner_channel, kernel_size=3, padding=1)]
        for ind in range(num_mults):
            is_last = ind == num_mults - 1
            use_attn = now_res in attn_res
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(res_blocks):
                downs.append(
                    ResnetBlocWithAttn(
                        pre_channel,
                        channel_mult,
                        noise_level_emb_dim=noise_level_channel,
                        norm_groups=norm_groups,
                        dropout=dropout,
                        with_attn=use_attn,
                    )
                )
                feat_channels.append(channel_mult)
                pre_channel = channel_mult
            if not is_last:
                downs.append(Downsample(pre_channel))
                feat_channels.append(pre_channel)
                now_res = now_res // 2
        self.downs = nn.ModuleList(downs)

        self.mid = nn.ModuleList(
            [
                ResnetBlocWithAttn(
                    pre_channel,
                    pre_channel,
                    noise_level_emb_dim=noise_level_channel,
                    norm_groups=norm_groups,
                    dropout=dropout,
                    with_attn=True,
                ),
                ResnetBlocWithAttn(
                    pre_channel,
                    pre_channel,
                    noise_level_emb_dim=noise_level_channel,
                    norm_groups=norm_groups,
                    dropout=dropout,
                    with_attn=False,
                ),
            ]
        )

        ups = []
        for ind in reversed(range(num_mults)):
            is_last = ind < 1
            use_attn = now_res in attn_res
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(res_blocks + 1):
                ups.append(
                    ResnetBlocWithAttn(
                        pre_channel + feat_channels.pop(),
                        channel_mult,
                        noise_level_emb_dim=noise_level_channel,
                        norm_groups=norm_groups,
                        dropout=dropout,
                        with_attn=use_attn,
                    )
                )
                pre_channel = channel_mult
            if not is_last:
                ups.append(Upsample(pre_channel))
                now_res = now_res * 2

        self.ups = nn.ModuleList(ups)

        self.final_conv = Block(pre_channel, out_channel, groups=norm_groups)

        self.mamba = create_block(d_model=in_channel)
        self.source_skip = None
        self.deg_gate = None

    def enable_degradation_gate(self, initial=0.0):
        if self.deg_gate is None:
            self.deg_gate = nn.Parameter(self.prompt.new_full((1,), initial))
        return self.deg_gate

    def enable_source_skip(self, *, gated=False):
        from .source_skip import GatedSourceSkip, SourceSkip

        cls = GatedSourceSkip if gated else SourceSkip
        if type(self.source_skip) is not cls:
            p = self.final_conv.block[-1].weight
            self.source_skip = cls().to(device=p.device, dtype=p.dtype, memory_format=torch.channels_last)
        return self.source_skip

    def forward(self, x, time, text_context, image_context, return_features=False):
        source_input = x if self.source_skip is not None else None
        t = self.noise_level_mlp(time)

        if self.deg_gate is not None and text_context is not None:
            scores = torch.softmax(self.text_mlp(text_context.to(t.dtype)), dim=1)
            prompt = (scores.float() * self.prompt.float()).to(self.prompt_mlp.weight.dtype)
            # t has shape [B, 1, C]. Broadcasting [B, C] here would mix samples.
            embedding = self.prompt_mlp(prompt).to(t.dtype).reshape_as(t)
            t = t + self.deg_gate.to(t.dtype) * embedding

        B, C, H, W = x.shape
        x = x.view(B, C, H * W).permute(0, 2, 1)
        hidden_states, residual = self.mamba(x)
        residual = residual.permute(0, 2, 1).view(B, C, H, W)
        hidden_states = hidden_states.permute(0, 2, 1).view(B, C, H, W)
        x = hidden_states + residual
        if image_context.ndim == 2:
            image_context = image_context.unsqueeze(1)
        feats = []
        for layer in self.downs:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t, image_context)
            else:
                x = layer(x)
            feats.append(x)

        for layer in self.mid:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t, image_context)
            else:
                x = layer(x)

        for layer in self.ups:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(torch.cat((x, feats.pop()), dim=1), t, image_context)
            else:
                x = layer(x)

        epsilon = self.final_conv(x)
        out = self.source_skip(source_input, time, epsilon) if source_input is not None else epsilon
        return (out, x) if return_features else out
