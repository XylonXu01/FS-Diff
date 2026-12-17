#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export MAMBA_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_BUILD=TRUE
export PYTHONDONTWRITEBYTECODE=1

python - <<'PY'
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

source = Path("vendor/Vim")
for name in ("causal-conv1d", "mamba-1p1p1"):
    if not (source / name / "setup.py").is_file():
        raise SystemExit(f"Missing {source / name}. See Environment Setup in README.md.")

# Use PyTorch's GPU detection or TORCH_CUDA_ARCH_LIST instead of Vim's fixed targets.
with TemporaryDirectory(dir="vendor") as tmp:
    for name in ("causal-conv1d", "mamba-1p1p1"):
        package = Path(tmp) / name
        shutil.copytree(source / name, package)
        setup = package / "setup.py"
        text = setup.read_text()
        start = text.index('        cc_flag.append("-gencode")')
        end = text.index("    if FORCE_CXX11_ABI:", start)
        setup.write_text(text[:start] + text[end:])
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", str(package)],
            check=True,
        )
PY

python -c 'import causal_conv1d_cuda, selective_scan_cuda, mamba_ssm'
