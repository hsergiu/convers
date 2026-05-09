#!/bin/bash
# Provision a working environment for the hybrid Python+Rust voice agent via uv.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "❌ uv not found. Install with:" >&2
  echo "   curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "❌ cargo (Rust toolchain) not found. Install Rust via https://rustup.rs/ and re-run." >&2
  exit 1
fi

# Resolve and install all optional extras (audio, vad, stt, tts, piper,
# torch, emotion, graph, vision, dev). CUDA wheels for torch come from
# the index pinned in `[tool.uv.sources]` (pyproject.toml).
# pyo3=0.20 caps Python at 3.12.
uv sync --python 3.12 --all-extras

# Build and install the Rust PyO3 extension into the venv. maturin is a
# build dependency (declared in [build-system].requires), but `maturin
# develop` needs it installed in the active venv too.
#
# `env -u CONDA_PREFIX` strips the conda env var so maturin doesn't error
# out with "Both VIRTUAL_ENV and CONDA_PREFIX are set" when the user has
# a conda/miniconda env active (e.g. for `uv` itself, which often lives
# under ~/miniconda3/bin/uv). uv's own VIRTUAL_ENV pointing at .venv is
# the one we want maturin to build into.
uv pip install "maturin>=1.5,<2"
env -u CONDA_PREFIX uv run --no-sync maturin develop --release

uv run --no-sync python - <<'PY'
import torch
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda, "available:", torch.cuda.is_available())
PY

echo "✅ Environment ready!"
echo "Activate with 'source .venv/bin/activate', or just run commands via 'uv run <cmd>'."
echo "Example: uv run python mainv2.py"
