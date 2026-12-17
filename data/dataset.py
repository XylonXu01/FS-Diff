"""Aligned source and target images with reproducible, full-frame degradation."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

from data import MODES, PATCH, chw, clip_chw, open_image, stable_seed
from model.sampling import aligned_inputs, starts, synthesize_native_inputs


def paired_images(root):
    """Match relative stems, allowing e.g. JPEG sources and PNG targets."""
    folders = []
    for name in ("ir", "vi", "target"):
        folder = Path(root) / name
        paths = {}
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {
                ".png",
                ".jpg",
                ".jpeg",
                ".bmp",
                ".tif",
                ".tiff",
            }:
                continue
            key = path.relative_to(folder).with_suffix("")
            if key in paths:
                raise ValueError(f"Duplicate image name: {folder / key}")
            paths[key] = path
        if not paths:
            raise ValueError(f"No training images found in {folder}")
        folders.append(paths)
    pairs = []
    for key in sorted(set().union(*folders)):
        if not all(key in folder for folder in folders):
            raise ValueError(f"Missing ir, vi or target image for {key}")
        paths = tuple(folder[key] for folder in folders)
        sizes = set()
        for path in paths:
            with Image.open(path) as image:
                sizes.add(image.size)
        if len(sizes) != 1 or min(next(iter(sizes))) < PATCH:
            raise ValueError(f"{key}: images must be aligned, equal in size and at least {PATCH}x{PATCH}")
        pairs.append(paths)
    return pairs


def batches(size, steps, batch_size, seed):
    """Shuffle each full pass. Cycle through the three modes in a 6:1:1 ratio."""
    rng = random.Random(seed)
    deck = []
    visits = [0] * size
    modes = [MODES[0]] * 6 + list(MODES[1:])
    for step in range(steps):
        batch = []
        for j in range(batch_size):
            if not deck:
                deck = list(range(size))
                rng.shuffle(deck)
            slot = (step * batch_size + j) % 8
            if slot == 0:
                rng.shuffle(modes)
            index = deck.pop()
            batch.append((index, modes[slot], visits[index]))
            visits[index] += 1
        yield batch


class TrainingTiles(Dataset):
    def __init__(self, pairs, scale, seed):
        self.pairs, self.scale, self.seed = pairs, scale, seed

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, item):
        index, mode, visit = item
        ir_path, vi_path, target_path = self.pairs[index]
        ir, vi = open_image(ir_path, "L"), open_image(vi_path, "RGB")
        target = open_image(target_path, "L")
        native = synthesize_native_inputs(ir, vi, self.scale, mode)
        a, b = aligned_inputs(*native, self.scale, mode, ir.size)
        box = hard_box(target, ir, stable_seed(self.seed, index), visit)
        if mode == "both-lr":
            # Use the same full-frame noise coordinates as native inference.
            x, y, right, bottom = box
            noise = torch.randn(3, ir.height, ir.width, generator=torch.Generator().manual_seed(self.seed))
            noise = noise[:, y:bottom, x:right].clone()
        else:
            generator = torch.Generator().manual_seed(stable_seed(self.seed, index, mode, visit))
            noise = torch.randn(3, PATCH, PATCH, generator=generator)
        return {
            "condition": np.concatenate([chw(a.crop(box)), chw(b.crop(box))]),
            "target": np.asarray(target.crop(box)).copy(),
            "clip": np.stack([clip_chw(z) for z in native]),
            "mode": mode,
            "noise": noise,
        }


def hard_box(target, ir, seed, visit):
    """Weighted random permutation per image and grid cycle, reconstructed from one counter."""
    w, h = target.size
    grid = [(x, y) for y in starts(h) for x in starts(w)]
    cycle, offset = divmod(visit, len(grid))
    x, y = np.array(grid).T

    def distribution(values):
        # Full-resolution integral images include shifted end tiles on odd canvases.
        s = np.pad(values.cumsum(0, dtype=np.float64).cumsum(1), ((1, 0), (1, 0)))
        power = s[y + PATCH, x + PATCH] - s[y, x + PATCH] - s[y + PATCH, x] + s[y, x]
        total = power.sum()
        return power / total if total > 0 else np.full(len(grid), 1.0 / len(grid))

    a = np.pad(np.asarray(target, dtype=np.float32), 1, mode="reflect")
    lap = np.abs(4 * a[1:-1, 1:-1] - a[2:, 1:-1] - a[:-2, 1:-1] - a[1:-1, 2:] - a[1:-1, :-2])
    contrast = np.asarray(ir, dtype=np.float32) - np.asarray(ir.filter(ImageFilter.BoxBlur(7)))
    weights = 0.50 * distribution(lap) + 0.30 * distribution(contrast.clip(min=0)) + 0.20 / len(grid)
    rng = np.random.default_rng(stable_seed(seed, cycle))
    # Exponential races implement probability-proportional sampling without replacement.
    order = np.argsort(rng.exponential(size=len(grid)) / weights)
    left, top = grid[order[offset]]
    return left, top, left + PATCH, top + PATCH
