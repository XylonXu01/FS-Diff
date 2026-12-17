from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image

PATCH = 128
SCALES = (2, 4, 8)
MODES = ("both-lr", "ir-lr", "vi-lr")
BICUBIC = Image.Resampling.BICUBIC


def stable_seed(*parts):
    return int.from_bytes(hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest(), "big")


def open_image(path, mode):
    with Image.open(path) as img:
        return img.convert(mode)


def chw(im):
    return np.array(im.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1).copy()


def clip_chw(im):
    return chw(im.resize((224, 224), BICUBIC))
