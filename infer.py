from __future__ import annotations

import argparse
from pathlib import Path

from data import MODES, SCALES


def main():
    parser = argparse.ArgumentParser(description="FS-Diff inference")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None, help="Merged DA-CLIP checkpoint")
    parser.add_argument("--ir", type=Path, required=True)
    parser.add_argument("--vi", type=Path, required=True)
    parser.add_argument("--scale", type=int, choices=SCALES)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument(
        "--native-inputs",
        action="store_true",
        help="Supply two already-aligned original images, synthesize the requested LR inputs and recover the original size",
    )
    parser.add_argument("--output-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--color-output", type=Path)
    parser.add_argument("--ddim-steps", type=int, default=None, help="Defaults to the checkpoint setting")
    parser.add_argument("--tile-batch", type=int, default=4)
    parser.add_argument("--no-match-tile-brightness", action="store_true")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()
    if args.checkpoint is None and args.scale is None:
        parser.error("Specify --scale or --checkpoint")
    from model.runtime import DA_WEIGHTS, WEIGHT_DIR
    from model.sampling import infer_paths

    if args.checkpoint is None:
        args.checkpoint = WEIGHT_DIR / f"x{args.scale}" / "best.pt"
    args.weights = args.weights or DA_WEIGHTS
    infer_paths(args)


if __name__ == "__main__":
    main()
