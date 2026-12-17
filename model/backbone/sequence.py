# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved. See vim/LICENSE.
from inspect import signature

from mamba_ssm.modules.mamba_simple import Mamba
from torch import nn


class Block(nn.Module):
    """The single pre-normalized Vim block used by the fusion UNet."""

    def __init__(self, dim, divide):
        super().__init__()
        # Both spellings occur in the Vim extension.
        key = "if_divide_out" if "if_divide_out" in signature(Mamba).parameters else "if_devide_out"
        self.mixer = Mamba(dim, bimamba_type="none", **{key: divide})
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.mixer(self.norm(x.to(self.norm.weight.dtype))), x


def create_block(d_model, if_devide_out=False):
    return Block(d_model, if_devide_out)
