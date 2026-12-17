#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

scale="${1:-4}"
if (( $# > 1 )) || [[ ! "$scale" =~ ^[248]$ ]]; then
    echo "Usage: bash examples/run.sh [2|4|8]" >&2
    exit 2
fi
for file in model/weight/daclip.pt "model/weight/x$scale/best.pt"; do
    if [[ ! -f "$file" ]]; then
        echo "Missing $file. See the checkpoint paths in README.md." >&2
        exit 1
    fi
done

for scene in window day night; do
    pair="examples/$scene"
    if [[ "$scene" == window ]]; then pair=examples; fi
    out="outputs/x$scale/$scene"
    python infer.py --scale "$scale" --mode both-lr --native-inputs \
        --ir "$pair/ir.png" --vi "$pair/vi.png" \
        --output "$out/gray.png" --color-output "$out/color.png"
done
