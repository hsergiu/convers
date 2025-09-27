#!/bin/bash
# Provision a working environment for the hybrid Python+Rust voice agent on Python 3.10.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v python3.10 >/dev/null 2>&1; then
  echo "❌ python3.10 not found. Install Python 3.10 and re-run." >&2
  exit 1
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "❌ cargo (Rust toolchain) not found. Install Rust via https://rustup.rs/ and re-run." >&2
  exit 1
fi

VENV_DIR="$SCRIPT_DIR/voice_ai_stable"
if [ -d "$VENV_DIR" ]; then
  echo "ℹ️ Removing existing virtual environment at $VENV_DIR"
  rm -rf "$VENV_DIR"
fi

python3.10 -m venv "$VENV_DIR"
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip setuptools wheel

PYTORCH_INDEX="https://download.pytorch.org/whl/cu124"
PYPI_INDEX="https://pypi.org/simple"

# Install CUDA 12.4 builds of PyTorch together with TTS so pip keeps the GPU wheels
pip install \
  --index-url "$PYTORCH_INDEX" \
  --extra-index-url "$PYPI_INDEX" \
  torch==2.4.0+cu124 \
  torchvision==0.19.0+cu124 \
  torchaudio==2.4.0+cu124 \
  TTS==0.21.3

# Remaining Python dependencies (keep PyTorch index available to avoid downgrades)
pip install \
  --index-url "$PYPI_INDEX" \
  --extra-index-url "$PYTORCH_INDEX" \
  "numpy>=1.24,<1.28" \
  "scipy>=1.11.2,<1.12" \
  "openai-whisper==20231117" \
  "faster-whisper==0.10.0" \
  "silero-vad==5.1.2" \
  "sounddevice==0.4.6" \
  "soundfile==0.12.1" \
  "pygame==2.5.0" \
  "requests==2.31.0" \
  "typing-extensions==4.7.1"

# Ensure CUDA builds stay installed
pip install --no-deps --force-reinstall \
  --index-url "$PYTORCH_INDEX" \
  --extra-index-url "$PYPI_INDEX" \
  torch==2.4.0+cu124 \
  torchvision==0.19.0+cu124 \
  torchaudio==2.4.0+cu124

# Build and install the Rust PyO3 extension into the venv
pip install maturin==1.9.4
maturin develop --release

python - <<'PY'
import torch
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda, "available:", torch.cuda.is_available())
PY

echo "✅ Environment ready!"
echo "Run 'source voice_ai_stable/bin/activate' before 'python mainv2.py'."
