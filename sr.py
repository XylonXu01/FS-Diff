"""Train an FS-Diff fusion model from scratch for one scale."""

import argparse
from pathlib import Path

from data import SCALES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, choices=SCALES, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Root containing ir/, vi/ and target/")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Empty directory for model.pt")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")
    from model.runtime import WEIGHT_DIR

    run = args.run
    # Resolve symlinks only for the overwrite check.
    protected = run.resolve().is_relative_to(WEIGHT_DIR.resolve())
    if protected or (run.exists() and (not run.is_dir() or any(run.iterdir()))):
        parser.error("Select an empty output directory outside model/weight")

    from model.training import train

    train(args)


if __name__ == "__main__":
    main()
