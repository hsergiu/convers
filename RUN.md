# Running convers

Two terminals, two commands. Setup is a one-time job — see [INSTALL.md](./INSTALL.md).

## 1. LLM server (Terminal 1)

```bash
cd v2_proj
./scripts/start_llm_server.sh
```

Wait for `server is listening on http://127.0.0.1:8080`. Stays attached; Ctrl-C stops it. Cold load 30–60 s; warm ~7 s.

## 2. Agent (Terminal 2)

```bash
cd v2_proj
python mainv2.py
```

Open the `https://0.0.0.0:8443/` URL it prints; accept the self-signed cert.

### Optional: web search

```bash
docker start searxng                         # first time: INSTALL.md §7.4
export SEARXNG_URL=http://localhost:8888     # and/or BRAVE_API_KEY=...
```

Then launch the agent in the same shell. Boot log should show `🛠️ tools enabled: web_search`. Trigger by saying *"search the web for X"* / *"caută pe net…"*.

### Optional: non-English language

`--language <code>` plumbs the chosen language to STT (faster-whisper) and TTS (XTTS) at once. Supported codes are listed in `python mainv2.py --help`; XTTS-v2 covers 17 languages but **not Romanian** — see the `models.ro.json` profile below.

For an XTTS-supported language (e.g. Spanish):

```bash
python mainv2.py --language es --stt-model medium    # multilingual STT model
```

For Romanian (uses Piper TTS, since XTTS-v2 has no `ro`):

```bash
# One-time: download the official ro_RO Piper voice
mkdir -p voice_agent_data/piper && cd voice_agent_data/piper
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/ro/ro_RO/mihai/medium/ro_RO-mihai-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/ro/ro_RO/mihai/medium/ro_RO-mihai-medium.onnx.json
cd ../..

python mainv2.py --config config/models.ro.json --language ro
```

`config/models.ro.json` is a complete drop-in profile: multilingual STT (`medium`), Piper TTS pointing at the downloaded voice, `language: ro` everywhere. Boot fails fast with a clear error if the voice file isn't present or if you pair an English-only STT model with a non-English language.

### Optional: speaker verification (drop TV / spouse / podcast voices pre-STT)

Default `speaker.provider = "null"` accepts every utterance — same as no verification. To gate STT on whether the registered user is the one speaking:

```bash
# 1. Install the speechbrain-backed ECAPA verifier
pip install -e ".[speaker]"

# 2. Record ~30 s of yourself speaking (16-kHz mono WAV).
#    Resample if needed — script REFUSES non-16-kHz to avoid silent corruption.
sox in.wav -r 16000 -c 1 voice_agent_data/enrollment.wav

# 3. Set in config/models.json:
#    "speaker": {
#      "provider": "ecapa",
#      "enabled": true,
#      "centroid_path": "./voice_agent_data/speaker_centroid.npy"
#    }

# 4. One-time enrollment
python scripts/enroll_speaker.py voice_agent_data/enrollment.wav

# 5. Boot — log shows 🎙️ loaded speaker centroid; rejected utterances log
#    "🛂 utterance rejected by speaker verification" and never reach STT.
python mainv2.py
```

**Behavior**: rejected utterances become "ghost events" — no STT, no memory write, no reflection input. Conservative-on-uncertainty: if the model fails to load or the centroid is missing, the verifier passes everything through (you're never locked out of your own agent). Tune `speaker.threshold` (default 0.5) per-deployment — lower (0.45) avoids locking out a cold/raspy voice; higher (0.65) increases TV/podcast rejection.

**Latency caveat**: with `provider: ecapa`, the listen loop blocks ~50–80 ms during verification on each utterance. Documented limitation; mitigation (parallel verification + STT) deferred to a future PR.

## Common issues

| Symptom | Fix |
|---|---|
| `ConnectionRefusedError` on first turn | Terminal 1 not running |
| `CUDA out of memory` at LLM load | `LLAMA_CPU_MOE=48 ./scripts/start_llm_server.sh` |
| `libcudart.so.12: cannot open` | `LLAMA_CONDA_ENV=llama` (default; the env must exist) |

For env-var overrides on the launcher, read the comments at the top of `scripts/start_llm_server.sh`. For runtime invariants and "how to safely change X", see [`AGENT_INTERNALS.md`](./AGENT_INTERNALS.md).
