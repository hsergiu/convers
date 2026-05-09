# `convers` — Installation & Usage

A modular, plug-n-play voice agent. After the modularization landed across
Phases 0–7, what you install is a tiny core (`numpy + httpx`) plus opt-in
extras for each ML feature. Everything else (memory, recorder, graph,
emotion, vision, tooling, diagnose CLI) is bundled.

This document is the practical guide. For why each piece looks the way it
does, see [`MODULARIZATION_PLAN.md`](./MODULARIZATION_PLAN.md). For the
landscape it sits in, see [`SIMILAR_PROJECTS.md`](./SIMILAR_PROJECTS.md).

---

## 1. Prerequisites

### Required

- **Python 3.11 or 3.12.**
  Python 3.13 will *not* work today — the bundled Rust audio extension
  uses `pyo3 = 0.20`, which caps at Python 3.12. If you must use 3.13,
  set `VOICE_AGENT_FORCE_PYTHON_AUDIO=1` and accept the higher latency
  Python audio path. (When `pyo3` is bumped, this caveat goes away.)

  ```bash
  python3.11 --version    # 3.11.x or 3.12.x
  ```

### Recommended (one-time system packages)

| OS | Packages |
|---|---|
| **Linux (Debian/Ubuntu)** | `sudo apt install build-essential libsndfile1 portaudio19-dev libasound2-dev ffmpeg` |
| **Linux (Fedora/RHEL)** | `sudo dnf install gcc gcc-c++ libsndfile portaudio-devel alsa-lib-devel ffmpeg` |
| **macOS** | `brew install portaudio libsndfile ffmpeg` |
| **Windows** | Use WSL2 + the Linux instructions, or accept that audio I/O won't work without extra setup. |

### Optional (only if you want the Rust audio path)

- **Rust toolchain** (1.74+):
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  ```
- **maturin** (installed via pip in the build step below).

If you skip Rust, the agent falls back to `sounddevice` for audio I/O —
slightly higher latency, otherwise identical behaviour.

### Optional external services

| Service | Purpose | Phase |
|---|---|---|
| **Ollama** | Local LLM daemon | 1 / 3 |
| **DeepSeek / Groq / OpenRouter / OpenAI / etc.** | Remote LLM | 3 |
| **SearxNG** (or a Brave API key) | Web-search tool | 7 |

Set these up only when you actually need them — see [§7](#7-external-services).

---

## 2. Quick install (the 80%-case)

Everything you need to *run* a local-only voice agent (VAD + STT + TTS +
local LLM via Ollama) in one block:

```bash
git clone <your-fork>.git convers
cd convers/v2_proj

# Install uv if you don't have it:
#   curl -LsSf https://astral.sh/uv/install.sh | sh

# Pin to 3.11 or 3.12 (NOT 3.13 — see §1). uv will fetch and manage it.
uv sync --python 3.12 --extra audio --extra vad --extra stt --extra tts
```

`uv sync` creates `.venv/` automatically, resolves the dependency graph,
writes `uv.lock` for reproducibility, and installs everything. To run
commands inside the env: `uv run python mainv2.py` (or the traditional
`source .venv/bin/activate`).

This installs:

- **Core** (`numpy`, `httpx`) — always required.
- **`audio`** — `sounddevice`, `soundfile`, `pygame`. Audio I/O fallback.
- **`vad`** — `silero-vad`.
- **`stt`** — `faster-whisper` (downloads the Whisper weights on first run).
- **`tts`** — `coqui-tts` (the maintained `idiap/coqui-ai-TTS` fork).

The Rust audio extension stays optional — see [§4](#4-build-the-rust-audio-extension-optional).

---

## 3. Full install (everything turned on)

```bash
uv sync --all-extras
```

This pulls in `[audio,vad,stt,tts,piper,torch,emotion,graph,vision,dev]`.
The individual extras and what they unlock:

| Extra | What you get | When to install |
|---|---|---|
| `audio` | sounddevice + soundfile + pygame | Always |
| `vad` | silero-vad | Always |
| `stt` | faster-whisper | Always |
| `tts` | coqui-tts | Always (or `piper` instead) |
| `piper` | piper-tts | Streaming TTS (recommended; see §3.3 / §16.9 of the plan) |
| `torch` | PyTorch | Required by Coqui-TTS / wav2vec2 / Qwen2.5-VL |
| `emotion` | transformers (for wav2vec2 emotion) | Phase 5 emotion provider |
| `graph` | kuzu | Phase 4 graph backend (SQLite default needs no extras) |
| `vision` | mediapipe + pillow + opencv-python | Phase 6 vision module |
| `dev` | pytest + pytest-asyncio | Running the test suite |

**Pick what you need.** A "remote LLM, no vision" setup might be just
`uv sync --extra audio --extra vad --extra stt --extra piper --extra torch --extra emotion --extra dev`.

> **Why uv-not-pip.** The project pins PyTorch/torchvision/torchaudio to
> the CUDA 12.4 wheels via `[tool.uv.sources]` in `pyproject.toml`. uv
> resolves a single coherent graph that respects those pins; pip needs
> manual `--index-url` flag juggling and a `--no-deps --force-reinstall`
> dance to avoid silent CPU-wheel downgrades. If you must use pip, see
> the legacy notes at the bottom of this doc.

---

## 4. Build the Rust audio extension (optional)

Higher-quality / lower-latency audio than the Python fallback. Skip if
you only care about correctness and don't need the streaming barge-in
polish.

```bash
uv pip install "maturin>=1.5,<2"
uv run --no-sync maturin develop --release
```

> **Conda + uv gotcha.** If you have a conda/miniconda env active (uv
> often lives under `~/miniconda3/bin/uv`, so this is common) maturin
> will refuse with *"Both VIRTUAL_ENV and CONDA_PREFIX are set"*. Either
> `conda deactivate` first, or run with `env -u CONDA_PREFIX` prefixed:
>
> ```bash
> env -u CONDA_PREFIX uv run --no-sync maturin develop --release
> ```
>
> `setup.sh` already does this automatically.

Verify:

```bash
python -c "import audio_processor; print('rust audio: ok')"
```

If you skip this step, set `VOICE_AGENT_FORCE_PYTHON_AUDIO=1` to silence
the warning the agent prints on boot.

---

## 5. Verify the install

The fastest sanity check is the diagnose CLI — it lists every registered
provider, confirms each one resolves, and runs a tiny self-test.

```bash
voice_agent diagnose
# or, equivalently:
python -m voice_agent diagnose
```

Expected output (truncated):

```
== Registered providers ==
GROUP      PROVIDER        DEPENDENCY                       STATUS
vad        silero          silero-vad                        OK
stt        faster_whisper  faster-whisper                    OK
tts        coqui           coqui-tts (TTS)                   OK
tts        piper           piper-tts                         OK
llm        ollama          (none — built on httpx)           OK
llm        openai_compat   (none — built on httpx)           OK
llm        routing         (composes other LLM providers)    OK
…
== Self-test ==
  ✓ memory/in_memory roundtrip (1 message)
  ✓ recorder/null returns Segment (0.00s)
  ✓ graph/null neighborhood empty (0 entities)
  self-test elapsed: 0.1 ms
```

Status `OK` for every row means the registry can find the provider
class. `STATUS: LOOKUP-FAIL: <error>` means the provider's library is
missing — install the corresponding extra from the table in §3.

For a smoke test of the contracts and providers:

```bash
pytest tests/ -v
```

---

## 6. Configuration

There are five layers (later wins over earlier):

1. **Built-in defaults** — `voice_agent/config.py:DEFAULT_MODEL_CONFIG_DICT`.
2. **Repo file** — `v2_proj/config/models.json` (auto-loaded if present).
3. **Environment variable** — `VOICE_AGENT_MODEL_CONFIG=/path/to/models.json`.
4. **`-c` / `--config` CLI flag** — explicit file path.
5. **CLI overrides** — `--llm-model`, `--memory-provider`, etc.

### A complete `models.json` example

Save as `v2_proj/config/models.json`. Anything you don't override falls
back to the built-in defaults.

```json
{
  "vad": {
    "provider": "silero",
    "onnx": false
  },
  "stt": {
    "provider": "faster_whisper",
    "model_name": "small.en",
    "device": "cpu",
    "compute_type": "int8"
  },
  "llm": {
    "provider": "routing",
    "routing": {
      "local": "ollama",
      "remote": "openai_compat",
      "think_hard_chars": 200
    },
    "backends": {
      "ollama": {
        "request_url": "http://localhost:11434/api/generate",
        "priority_models": ["qwen2.5:14b-instruct-q4_K_M"]
      },
      "openai_compat": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY"
      }
    }
  },
  "tts": {
    "provider": "piper",
    "model_name": "/path/to/en_US-amy-medium.onnx"
  },
  "memory": {
    "provider": "sqlite",
    "path": "./voice_agent_memory.db",
    "max_chars": 4000
  },
  "recorder": {
    "provider": "auto",
    "enabled": false,
    "root": "./recordings",
    "segment_interval_s": 300
  },
  "graph": {
    "provider": "sqlite",
    "path": "./voice_agent_graph.db",
    "extract": true,
    "inject": true
  },
  "emotion": {
    "provider": "heuristic",
    "inject": true
  },
  "vision": {
    "provider": "null",
    "enabled": false
  },
  "agent": {
    "interrupt_min_duration": 0.8,
    "post_speech_grace": 0.5,
    "record_audio_chunks": false
  },
  "transport": {
    "provider": "local",
    "host": "0.0.0.0",
    "port": 8443,
    "cert_dir": ""
  },
  "event_sink": {
    "provider": "null",
    "path": "./voice_agent_data/events"
  }
}
```

> **Switching to the browser transport**: change `transport.provider` to
> `"browser"` and run with `voice_agent[browser]` installed (the
> `--all-extras` setup.sh path covers it). The agent prints a
> `https://<lan-ip>:<port>/` URL on boot — open it on the phone, accept
> the self-signed cert once. The cert auto-regenerates if your LAN IP
> changes (laptop on a new network).

> **Cross-layer debug timeline (`event_sink`)**: flip
> `event_sink.provider` to `"jsonl"` to capture every meaningful
> boundary (VAD detection, STT, LLM, TTS synth, TTS chunks, transport
> WS, browser audio scheduling, user annotations) into a single
> timestamped JSONL file under `event_sink.path`. Each agent run gets
> its own `session-YYYYMMDD_HHMMSS.jsonl`. The browser page exposes a
> **"mark moment"** button that drops a `user.mark` event into the
> same timeline so you can correlate "I just spoke" against system
> events. POST to `https://<host>:<port>/annotate` with
> `{"label": "...", "data": {...}}` for programmatic annotations.
> Default is `"null"` (no events written) — opt in only when debugging.

### Useful environment variables

| Variable | Default | Purpose |
|---|---|---|
| `VOICE_AGENT_LOG_LEVEL` | `INFO` | `DEBUG` to see per-frame energy + provider chatter |
| `VOICE_AGENT_FORCE_PYTHON_AUDIO` | unset | `1` skips the Rust extension |
| `VOICE_AGENT_MEMORY_CHAR_LIMIT` | `4000` | Working-set memory char budget |
| `VOICE_AGENT_SYSTEM_PROMPT` | empty | Persona prompt prepended to every turn |
| `VOICE_AGENT_ENERGY_THRESHOLD` | `0.015` | RMS threshold for VAD speech |
| `VOICE_AGENT_DUPLICATE_WINDOW` | `2.0` | Drop-duplicate-utterance window in seconds |
| `VOICE_AGENT_STT_DUMP_DIR` | unset | If set, every utterance handed to STT is saved as a `(utt_NNNN.wav, utt_NNNN.txt)` pair under this directory — eval helper for STT accuracy. Distinct from the privacy-floor recorder (§15.6). |
| `DEEPSEEK_API_KEY` | unset | Required when remote LLM is configured |
| `OPENAI_API_KEY` | unset | Same, for OpenAI-compat backend defaults |
| `BRAVE_API_KEY` / `VOICE_AGENT_SEARCH_API_KEY` | unset | Web-search tool |
| `SEARXNG_URL` | unset | Self-hosted SearxNG for web-search |
| `OLLAMA_KEEP_ALIVE` | `5m` | Set to `30s` if VRAM is tight (§16.3 / §12.5.2) |

### CLI overrides

Run `python mainv2.py --help` for the full list. Common ones:

```bash
python mainv2.py --llm-endpoint http://localhost:11434/api/generate \
                 --llm-model qwen2.5:14b-instruct-q4_K_M \
                 --tts-model tts_models/en/jenny/jenny \
                 --memory-provider sqlite \
                 --recorder-enabled \
                 --private    # disables recording for THIS run only
```

---

## 7. External services

### 7.1 Local LLM stack (llama.cpp for chat + Ollama for embeddings)

The current default uses **two separate local services**:

- **Chat LLM**: standalone `llama-server` (built from llama.cpp), serving Qwen3-30B-A3B-Instruct-2507 Q4_K_M with MoE-aware offload (`--n-cpu-moe 48`). 12 GB GPU friendly: ~3 GB GPU residency, ~13 GB experts in CPU RAM. **Why not Ollama for chat?** Ollama doesn't yet expose llama.cpp's `--n-cpu-moe` flag, so a 30B-A3B MoE under Ollama would hit naive layer-offload and run at ~12 tok/s instead of ~30+. See `project_moe_migration` memory and `AGENT_INTERNALS.md` for the full validation history.
- **Embedder**: Ollama daemon serving `nomic-embed-text` (CPU-only). Lightweight, latency-tolerant, used by the memory store for RAG recall. Ollama is the simpler choice here because the embedder does not need MoE offload.

#### 7.1.a Chat LLM — `llama-server`

You'll build llama.cpp from source against a conda-managed CUDA toolchain. The conda dance avoids needing `nvidia-cuda-toolkit` system-wide, but does require care because conda's own `binutils` is incompatible with system glibc on recent Ubuntu/Mint:

```bash
# 1) Conda env with Python, CUDA toolkit, gcc, and a matching binutils set
conda create -n llama python=3.12 -y
conda activate llama
conda install -c nvidia cuda-toolkit -y
conda install -c conda-forge gcc=13 gxx=13 openssl -y

# 2) Pull the GGUF model (~17 GB; one-time)
pip install 'huggingface_hub[cli]'
hf download unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF \
    Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
    --local-dir ~/models/qwen3-30b-a3b-instruct-2507-gguf

# 3) Build llama-server (CUDA, ~5 min)
git clone --depth=1 https://github.com/ggerganov/llama.cpp ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DGGML_CUDA=ON \
  -DCMAKE_C_COMPILER=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc \
  -DCMAKE_CXX_COMPILER=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++ \
  -DCMAKE_CUDA_COMPILER=$CONDA_PREFIX/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc \
  -DCUDAToolkit_ROOT=$CONDA_PREFIX/targets/x86_64-linux \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DOPENSSL_ROOT_DIR=$CONDA_PREFIX
cmake --build build --target llama-server --config Release -j$(nproc)
```

The compute-capability `89` is for RTX 4070 SUPER / 4070 Ti / 4080. For other cards, look up the SM version (e.g. RTX 3090 → `86`, A100 → `80`, RTX 5090 → `90`) and substitute.

Verify:

```bash
~/llama.cpp/build/bin/llama-server --version    # should print CUDA device line
```

Day-to-day startup is via the launcher script — see [`RUN.md`](./RUN.md).

#### 7.1.b Embedder — Ollama with `nomic-embed-text`

```bash
# https://ollama.com/download
curl -fsSL https://ollama.com/install.sh | sh

# Pull the embedding model (CPU only — see options.num_gpu: 0 in
# the agent's embedder calls per AGENT_INTERNALS bug #393)
ollama pull nomic-embed-text
```

The agent talks to the Ollama daemon at `http://localhost:11434` for embedding requests; `config/models.json`'s `memory.embedder.url` points there. The daemon usually starts itself on install; if not, `ollama serve` in a separate terminal.

**Do not** use Ollama for the chat LLM in the current default config — it will fail to load `qwen3-30b-a3b-instruct-2507` properly without `--n-cpu-moe`. See `MODULARIZATION_PLAN.md` §13 for the migration history.

### 7.2 DeepSeek (remote LLM)

```bash
export DEEPSEEK_API_KEY="sk-..."
```

Set in your `.bashrc` / `.zshrc` for persistence. With the routing config
from §6, the agent will pick DeepSeek for "think hard" turns and fall
back to Ollama on network failure.

### 7.3 Piper voice files (recommended TTS)

Browse voices at <https://github.com/rhasspy/piper/blob/master/VOICES.md>.
Download the `.onnx` + `.onnx.json` pair side-by-side, then point `tts.model_name`
at the `.onnx` file.

```bash
mkdir -p ~/.local/share/piper-voices
cd ~/.local/share/piper-voices

# English
curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx
curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json

# Romanian (per §13)
curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/ro/ro_RO/mihai/medium/ro_RO-mihai-medium.onnx
curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/ro/ro_RO/mihai/medium/ro_RO-mihai-medium.onnx.json
```

Then `tts.model_name = "/home/you/.local/share/piper-voices/en_US-amy-medium.onnx"`.

### 7.4 SearxNG (web-search tool, optional)

Enables the web_search tool without paying for Brave. The default
SearxNG image returns 403 on `format=json`, so a tiny `settings.yml`
opt-in is required:

```bash
mkdir -p ../searxng-config    # sibling of v2_proj
cat > ../searxng-config/settings.yml <<EOF
use_default_settings: true
server:
  secret_key: "$(openssl rand -hex 32)"
  limiter: false
search:
  formats: [html, json]
EOF

docker run -d --name searxng -p 8888:8080 \
  -v "$(pwd)/../searxng-config:/etc/searxng" \
  -e BASE_URL=http://localhost:8888 \
  -e INSTANCE_NAME="convers-local" \
  searxng/searxng

export SEARXNG_URL="http://localhost:8888"
```

The agent's `WebSearchTool` picks `SEARXNG_URL` up automatically; if
`BRAVE_API_KEY` is also set, both backends race per request. Results
are split into `reddit` vs `web` buckets for the LLM, with a 30-day
TTL on stored snippets and a 3/turn, 15/session call budget. `--private`
suppresses both ingest and recall of search results.

### 7.5 Vision (Phase 6 — opt-in)

Off by default. When enabled, a camera indicator file appears at
`~/.voice_agent_camera_active` while the camera is open. To enable:

```json
"vision": {
  "provider": "vlm_scene",
  "enabled": true,
  "backend": "openai_compat",
  "model": "gpt-4o-mini",
  "api_key_env": "OPENAI_API_KEY"
}
```

The transformers backend (`backend: "transformers"`, `model: "Qwen/Qwen2.5-VL-3B-Instruct"`)
needs `[vision]` + `[torch]` extras and ~4–6 GB of VRAM.

---

## 8. Running the agent

For day-to-day "I just want to start it" instructions, see [`RUN.md`](./RUN.md) — short, two-terminal walkthrough.

### 8.1 Default — custom orchestration

Two terminals:

```bash
# Terminal 1: start the local LLM server (blocks; Ctrl-C to stop)
cd v2_proj
./scripts/start_llm_server.sh

# Terminal 2: start the agent
cd v2_proj
python mainv2.py
```

The launcher script wraps `~/llama.cpp/build/bin/llama-server` with the convers defaults (Qwen3-30B-A3B-Instruct-2507 Q4_K_M, `--n-cpu-moe 48`, port 8080) and pre-flight-checks the binary + GGUF + CUDA runtime libs before exec'ing. Override paths/port via env vars — the comments at the top of the script enumerate them. The agent (`mainv2.py`) is the path that's been smoke-tested across all phases — custom sync streaming loop with the `_LoopThread` async bridge for providers. See [`ARCHITECTURE.md`](./ARCHITECTURE.md) for the loop's internals.

### 8.2 Diagnose

```bash
voice_agent diagnose
```

Shows registered providers, runs the registry self-test, lists per-stage
latencies (populated as soon as you've run a turn).

---

## 9. Common workflows

### 9.1 Local-only stack (privacy-maximal)

`config/models.json` (paste-ready, lightweight stack):

```json
{
  "stt": { "provider": "faster_whisper", "model_name": "small.en", "device": "cpu", "compute_type": "int8" },
  "llm": { "provider": "llamacpp_openai", "base_url": "http://127.0.0.1:8080/v1", "model": "qwen3-30b-a3b-instruct-2507" },
  "tts": { "provider": "piper", "model_name": "/home/you/voices/en_US-amy-medium.onnx" },
  "memory": { "provider": "sqlite", "path": "./mem.db" }
}
```

Targets: ~1.9 s first-audio (validated 2026-05-06 against the current shipping default — Qwen3-30B-A3B-Instruct-2507 Q4_K_M via `llama-server` with `--n-cpu-moe 48`, GPU peak ~3 GB on a 12 GB card). For a smaller-GPU fallback you can swap `model` to `qwen3:8b` running under Ollama — but you'll lose the MoE quality jump; see `MODULARIZATION_PLAN.md` §13 for tradeoffs.

### 9.2 Remote LLM, local STT/TTS

Same as 9.1 but `llm.provider = "routing"` (config from §6) so the agent
picks DeepSeek for hard turns and Ollama for everything else.

### 9.3 Phone-as-mic (browser, no install — recommended)

The `browser` transport serves a small HTTPS page on your LAN. Open it
on the phone, accept the self-signed cert once, and the phone becomes
the agent's mic + speaker. Audio rides a WebSocket — no app on the
phone, no closed-source webcam shim, no data leaves your network.

```bash
# Install the extra (already in setup.sh's --all-extras path):
uv sync --extra browser   # plus your other extras

# In config/models.json, switch transport.provider:
#   "transport": { "provider": "browser", "port": 8443 }
# Then run as usual:
uv run python mainv2.py
```

The agent prints a banner like `https://192.168.X.Y:8443/`. Open that
URL on the phone, tap "tap to start", and the agent goes live as soon
as the WebSocket connects.

**Caveats:**
- HTTPS is required because `getUserMedia` won't run on insecure
  origins. The transport auto-generates a self-signed cert under
  `~/.voice_agent/browser_certs/`. The phone browser will warn "not
  private" — tap *Advanced → Proceed* once.
- Audio-only for v1. Vision still uses `/dev/video*` (DroidCam / Iriun
  / built-in webcam). Wiring video over the same WebSocket is a planned
  Phase 2 — the protocol already reserves a frame-type byte for it.
- Latency: ~50–100 ms LAN WebSocket on top of the agent's ~900 ms
  first-audio target — comparable to Iriun, better privacy posture.

### 9.4 Phone-as-sensor (DroidCam / Iriun — when you also want video)

Install DroidCam OBS / Iriun / NDI HX Camera on the phone — they appear
as a virtual webcam + mic on the PC. Then run the default
`python mainv2.py` with `transport.provider = "local"` and the existing
audio transport picks them up. This is the §11.3 "Tier 1 prototype this
weekend" recipe and the only path that currently feeds video into the
vision module.

---

## 10. Troubleshooting

### "PyO3 0.20 doesn't support Python 3.13"

Either install Python 3.11/3.12 (recommended), or:

```bash
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release
```

…and accept that you're running an unsupported configuration.

### "no provider named X in group Y"

The corresponding pip extra isn't installed. Run `voice_agent diagnose`
to see which provider's autoload failed; the error message lists the
missing dependency.

### "Connection refused" on Ollama

```bash
# Check the daemon is up:
curl -s http://localhost:11434/api/tags
# If not, start it:
ollama serve
```

### "Mic not found / no audio device"

```bash
# Linux: list audio devices
python -c "import sounddevice as sd; print(sd.query_devices())"
# Force the Python audio path if the Rust extension acts up:
VOICE_AGENT_FORCE_PYTHON_AUDIO=1 python mainv2.py
```

### "Camera not available"

Vision is off by default. Confirm `vision.enabled = true` in the config
*and* the corresponding `[vision]` extra is installed. Check the
indicator file (`~/.voice_agent_camera_active`) appears when the agent
starts — if not, the agent didn't see your opt-in.

### "Transcribe returns empty / garbage"

Whisper Romanian WER is ~10–13 % vs. ~4–5 % for English. If you hit too
many empty transcripts, switch to `model_name: "small"` (multilingual)
or `whisper-large-v3-turbo` (recommended sweet spot per §12.1).

### "TTS says English words with Romanian voice"

The Coqui default `tts_models/en/ljspeech/vits` is **English-only**. Use
the Piper backend with `ro_RO-mihai-medium.onnx` for Romanian — see §7.3
above.

---

## 11. Uninstall / clean state

```bash
# Drop the local memory + graph
rm -f voice_agent_memory.db voice_agent_graph.db

# Drop recordings (off by default, but if you turned it on)
rm -rf recordings/

# Drop the camera indicator (in case the agent crashed mid-turn)
rm -f ~/.voice_agent_camera_active ~/.voice_agent_recording_active
```

The Whisper weights live under `~/.cache/huggingface/`; the Piper voices
under wherever you put them in §7.3. None of those are touched by the
package manager — drop them yourself when you want to reclaim disk.

---

## 12. Where to look next

- **`MODULARIZATION_PLAN.md`** — the full design rationale (§3 module
  specs, §16 committed v1 path).
- **`ARCHITECTURE.md`** — the conversation loop's internals.
- **`SIMILAR_PROJECTS.md`** — landscape audit of OpenClaw, LiveKit,
  OVOS, MacBot, etc.
- **`tests/test_smoke.py`** — the tests are also the most current
  examples of "how to wire each provider".
- **`voice_agent/cli.py`** + `voice_agent diagnose` — easiest way to see
  what's installed and what isn't.
