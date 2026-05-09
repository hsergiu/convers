# Setting up and running convers

This document covers everything needed to install convers and run a
session. The README covers what convers is and why; this one covers
how. Two main parts: install (one-time) and run (every session).

If you already installed convers and just want to start it, jump to
[Run](#run).

---

## Prerequisites

### Required

Python 3.11 or 3.12. Python 3.13 will not work today because the
bundled Rust audio extension uses `pyo3 = 0.20`, which caps at 3.12.
If you must use 3.13, set `VOICE_AGENT_FORCE_PYTHON_AUDIO=1` and
accept the higher-latency Python audio path.

### Recommended system packages

| OS | Packages |
|---|---|
| Linux (Debian/Ubuntu) | `sudo apt install build-essential libsndfile1 portaudio19-dev libasound2-dev ffmpeg` |
| Linux (Fedora/RHEL) | `sudo dnf install gcc gcc-c++ libsndfile portaudio-devel alsa-lib-devel ffmpeg` |
| macOS | `brew install portaudio libsndfile ffmpeg` |
| Windows | Use WSL2 + the Linux instructions. Native Windows audio I/O is unsupported. |

### Optional (Rust audio extension)

If you want the Rust audio path (lower latency, cleaner barge-in), you
need the Rust toolchain (1.74+):

    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

If you skip Rust, convers falls back to `sounddevice` for audio I/O.
Higher latency, otherwise identical behaviour.

---

## Install

### Quick install (the 80%-case)

Local-only voice agent with VAD + STT + TTS + local LLM:

    git clone <your-fork>.git convers
    cd convers
    # If you don't have uv:
    #   curl -LsSf https://astral.sh/uv/install.sh | sh
    uv sync --python 3.12 --extra audio --extra vad --extra stt --extra tts

`uv sync` creates `.venv/` automatically, resolves the dependency
graph, writes `uv.lock` for reproducibility, and installs everything.
Run commands inside the env via `uv run <cmd>` or activate
`.venv/bin/activate` the usual way.

### Full install (everything turned on)

    uv sync --all-extras

This pulls in audio, vad, stt, tts, piper, torch, emotion, graph,
vision, browser, and dev. Pick what you need:

| Extra | What you get | When |
|---|---|---|
| `audio` | sounddevice + soundfile + pygame | always |
| `vad` | silero-vad | always |
| `stt` | faster-whisper | always |
| `tts` | coqui-tts | always (or `piper` instead) |
| `piper` | piper-tts | for streaming TTS or non-XTTS languages |
| `torch` | PyTorch (CUDA 12.4 wheels via `[tool.uv.sources]`) | required by Coqui TTS, wav2vec2, vision |
| `emotion` | transformers (wav2vec2 emotion) | optional |
| `graph` | kuzu | optional |
| `vision` | mediapipe + pillow + opencv-python | optional |
| `browser` | fastapi + uvicorn + cryptography | required for the phone-as-mic UI |
| `dev` | pytest + pytest-asyncio | running the test suite |

uv (not pip) is the recommended install path because the project pins
Torch to CUDA 12.4 wheels via `[tool.uv.sources]`. pip needs manual
`--index-url` juggling and a `--no-deps --force-reinstall` dance to
avoid silent CPU-wheel downgrades.

### Build the Rust audio extension

Higher-quality, lower-latency audio than the Python fallback. Skip if
you only care about correctness:

    uv pip install "maturin>=1.5,<2"
    uv run --no-sync maturin develop --release

If you have a conda env active, maturin will refuse with "Both
VIRTUAL_ENV and CONDA_PREFIX are set". Either `conda deactivate` first
or run with `env -u CONDA_PREFIX` prefixed. `setup.sh` handles this
automatically.

### Build llama-server (chat LLM)

convers's chat path uses a standalone `llama-server` from llama.cpp,
built from source. This is the slow step (about 5 minutes) but it
only happens once. The reason for source-building instead of using
Ollama for chat: Ollama does not yet expose `--n-cpu-moe`, and the
default model is a 30B-A3B MoE that needs that flag.

You build llama.cpp against a conda-managed CUDA toolchain so you do
not need `nvidia-cuda-toolkit` system-wide.

    # 1) conda env with the right libs (one-time)
    conda create -n llama python=3.11 -y
    conda activate llama
    conda install -c nvidia cuda-toolkit -y
    conda install -c conda-forge libstdcxx-ng -y
    conda deactivate

    # 2) build llama-server
    git clone --depth=1 https://github.com/ggerganov/llama.cpp ~/llama.cpp
    cd ~/llama.cpp
    cmake -B build -DGGML_CUDA=ON \
        -DCMAKE_PREFIX_PATH="$HOME/miniconda3/envs/llama" \
        -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
    cmake --build build --target llama-server --config Release -j$(nproc)

    # 3) verify
    ~/llama.cpp/build/bin/llama-server --version    # should print CUDA device line

Then pull the default GGUF:

    hf download unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF \
        Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
        --local-dir ~/models/qwen3-30b-a3b-instruct-2507-gguf

`scripts/start_llm_server.sh` resolves the binary and the GGUF from
`$LLAMA_SERVER_BIN` and `$LLAMA_MODEL_PATH` (defaults are
`~/llama.cpp/...` and `~/models/...`). Override either via env var.

### Install Ollama (for the embedder)

The embedder runs under Ollama because the embedder workload does not
need MoE-aware offload.

    # https://ollama.com/download
    curl -fsSL https://ollama.com/install.sh | sh
    ollama pull nomic-embed-text

The agent talks to the Ollama daemon at `http://localhost:11434` for
embedding requests. The daemon usually starts itself on install; if
not, `ollama serve` in a separate terminal.

Do not point the chat path at Ollama for the default config. It will
fail to load the 30B-A3B MoE properly without `--n-cpu-moe`.

---

## Run

### The two-terminal flow

    # Terminal 1
    cd convers
    ./scripts/start_llm_server.sh

Wait for `server is listening on http://127.0.0.1:8080`. Cold load is
30 to 60 seconds; warm restart is about 7 seconds. Stays attached;
Ctrl-C stops it.

    # Terminal 2
    cd convers
    python cli.py

Open the `https://0.0.0.0:8443/` URL it prints. Accept the self-signed
cert. Tap the circle. Talk.

### Marking moments during a session

The browser UI has a "mark moment" button next to the main circle.
Tap it to drop a `user.mark` event into the session's JSONL log
(`voice_agent_data/events/`). Useful when you hit something worth
reviewing later: a hallucination, a barge-in glitch, a great answer,
a latency spike. The event records the audio-context timestamp, so
you can find the matching point in the log when you grep through it.

### Optional: web search via SearXNG

Only SearXNG integration is tested. To enable it, run a SearXNG
container locally and point convers at it:

    # one-time: start a local SearXNG (any standard recipe works)
    docker run --rm -d --name searxng -p 8888:8080 searxng/searxng

    # then in the agent terminal
    export SEARXNG_URL=http://localhost:8888
    python cli.py

Boot log should show `tools enabled: web_search`. Trigger by saying
"search the web for X".

### Optional: speaker verification

Drops voices that are not the registered user (TV, family, podcasts)
before they reach STT. Default `speaker.provider = "null"` accepts
everything. To gate STT on a registered voice:

    pip install -e ".[speaker]"
    sox in.wav -r 16000 -c 1 voice_agent_data/enrollment.wav   # ~30s of you talking
    # set in config/models.json:
    #   "speaker": { "provider": "ecapa", "enabled": true,
    #                "centroid_path": "./voice_agent_data/speaker_centroid.npy" }
    python scripts/enroll_speaker.py voice_agent_data/enrollment.wav
    python cli.py

Conservative on uncertainty: if the model fails to load or the
centroid is missing, the verifier passes everything through, so you
cannot lock yourself out. About 50 to 80 ms of listen-loop blocking
per utterance during verification.

### Optional: non-English language

`--language <code>` plumbs the chosen language to STT and TTS at
once. XTTS-v2 covers 17 languages but not Romanian; use Piper for
Romanian:

    # one-time: download the official ro_RO Piper voice
    mkdir -p voice_agent_data/piper && cd voice_agent_data/piper
    wget https://huggingface.co/rhasspy/piper-voices/resolve/main/ro/ro_RO/mihai/medium/ro_RO-mihai-medium.onnx
    wget https://huggingface.co/rhasspy/piper-voices/resolve/main/ro/ro_RO/mihai/medium/ro_RO-mihai-medium.onnx.json
    cd ../..

    python cli.py --config config/models.ro.json --language ro

`config/models.ro.json` is a complete drop-in profile (multilingual
STT, Piper TTS, `language: ro` everywhere). Boot fails fast with a
clear error if the voice file is missing or you pair an English-only
STT model with a non-English language.

For an XTTS-supported language (Spanish, etc.):

    python cli.py --language es --stt-model medium

---

## Common issues

| Symptom | Fix |
|---|---|
| `ConnectionRefusedError` on first turn | Terminal 1 not running |
| `CUDA out of memory` at LLM load | `LLAMA_CPU_MOE=48 ./scripts/start_llm_server.sh` |
| `libcudart.so.12: cannot open` | `LLAMA_CONDA_ENV=llama` (default; the env must exist) |
| maturin "Both VIRTUAL_ENV and CONDA_PREFIX are set" | `conda deactivate` or `env -u CONDA_PREFIX uv run --no-sync maturin develop --release` |
| Python 3.13 import error on the audio extension | Use 3.11 or 3.12, or set `VOICE_AGENT_FORCE_PYTHON_AUDIO=1` |
| Last 500 ms of every TTS response gets cut | The `_BROWSER_HEAD_START_S` server constant has drifted from `FRESH_HEAD_MS` in `static/index.html`; re-align them |

---

## Environment variables

Most config goes through `config/models.json`. A few env vars exist
for ad-hoc overrides:

- `SEARXNG_URL`, the SearXNG instance for the optional web-search tool.
- `LLAMA_SERVER_BIN`, `LLAMA_MODEL_PATH`, `LLAMA_HOST`, `LLAMA_PORT`,
  `LLAMA_N_CTX`, `LLAMA_CPU_MOE`, `LLAMA_CONDA_ENV`, `LLAMA_EXTRA_ARGS`
  for the LLM launcher; comments at the top of
  `scripts/start_llm_server.sh` enumerate defaults.
- `VOICE_AGENT_FORCE_PYTHON_AUDIO=1` to bypass the Rust audio path.
- `VOICE_AGENT_LOG_LEVEL=DEBUG` to surface chunk energy, ambient
  estimates, and segmentation decisions.
- `VOICE_AGENT_ENERGY_THRESHOLD`, `VOICE_AGENT_ENERGY_MULTIPLIER`,
  `VOICE_AGENT_AMBIENT_ALPHA` to tune the adaptive ambient tracker.
- `VOICE_AGENT_DUPLICATE_WINDOW` (default 2.0 s) for the
  repeat-phrase cool-down.
- `VOICE_AGENT_JOURNAL_ENABLED=1`, `VOICE_AGENT_PROFILE_ENABLED=1` to
  enable post-session reflection (off by default).
- `OLLAMA_KEEP_ALIVE=30s` if VRAM is tight.

The `VOICE_AGENT_*` prefix is legacy from when the Python package was
named `voice_agent`. It still works; future versions may rename to
`CONVERS_*` but the env vars are stable for now.
