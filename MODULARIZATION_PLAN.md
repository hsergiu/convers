# Modularization Plan — `convers` Conversational Agent

> Goal: turn the current hybrid Python/Rust voice agent into a **plug-n-play** system where every perceptual stage (VAD, STT, TTS, LLM, memory, graph, voice-emotion, video) is a swappable module with a stable contract, discoverable by config alone.
>
> Audience: the maintainer (you). Assumes familiarity with the current `v2_proj/` codebase.
>
> **Status (May 2026)**: see **§16 Adoption Decisions** for the committed v1 path (vision in v1, dual-LLM routing, recording in v1, single-user). Sections §1–§15 contain the design space that led to those decisions; some are partially superseded — §16 calls out which.
>
> **⚠️ Pipecat substrate: REVERSED.** §16.1 originally adopted Pipecat as the orchestration substrate. That decision was reversed — Pipecat was removed from the project (no extras, no adapter, no CLI). The verified `HybridVoiceAgent` in `voice_agent/agent.py` is the substrate. The Pipecat comparison in §6 / §10 / §11 / §14 remains as design-history context for *why* we evaluated it, but any "we adopt Pipecat" claim downstream is stale; treat such phrasing as describing a path-not-taken. The §16.10 risk list (Frame model fit, version churn, FastAPIWebsocketTransport limitations) gives the rejection rationale.

---

## TL;DR

| | |
|---|---|
| **Where you are now** | ~60% of the way to plug-n-play. `ModelManager` + `ModelConfig` already centralize loading and config; the orchestration loop in `agent.py` is monolithic and the modules talk to each other via concrete classes, not interfaces. VAD/STT/LLM/TTS swap by config; emotion/vision/graph are clean slate. |
| **Total effort** | ~7–10 weeks of focused work for a clean v1 of the 8 modules. See §16.9 for the revised phase plan. |
| **Hardest pieces** | (1) Real-time **video** module (MediaPipe + VLM), (2) **graph** memory with NER/linking that actually improves answers, (3) keeping the **VRAM ceiling** comfortable with local LLM + DeepSeek + VLM all addressable in v1 (§16.3). |
| **Should you rewrite the framework?** | **No.** The §16.1 plan to adopt Pipecat was reversed — Pipecat is removed. The verified `HybridVoiceAgent` in `voice_agent/agent.py` is the orchestration substrate; it streams VAD → STT → LLM → TTS with the Rust `AudioBuffer` for low-latency audio I/O. Revisit substrate choice only if a real driver appears (web/multi-user, native streaming-TTS integration). |
| **Other top wins** | Streaming TTS, streaming STT, echo cancellation, persistent memory, tool-calling, observability/timing per stage. |

---

## 1. Current State (honest assessment)

Reading the actual code (`v2_proj/voice_agent/agent.py`, `models.py`, `config.py`, `src/lib.rs`) and the design docs, here is what you have:

**Strong**
- `ModelManager` (`models.py:63`) is already the right shape for a model-loading service.
- `ModelConfig` dataclasses (`config.py:54–110`) cleanly separate VAD/STT/LLM/TTS settings, with a 5-layer override chain (defaults → file → env → repo file → CLI).
- Concurrent model load via `ThreadPoolExecutor` (`models.py:97`).
- Rust audio + HTTP path is **optional** with graceful Python fallback — preserve this design choice.
- `ConversationMemory` (`memory.py`) is intentionally minimal and easy to replace.
- `agent.py` separates a `_run_streaming_loop` (Rust, real-time) from `_run_blocking_loop` (Python, simple) — this is a good factoring.

**Weak / blocking**
- **No formal interfaces.** `agent.py` calls `self.models.transcribe(...)`, `self.models.speak_to_file(...)`, etc. — concrete methods on a god-object. To swap an STT engine you have to edit `_load_stt`/`_load_tts`. Plug-n-play needs `Protocol` (or ABC) per stage and a registry.
- **`_run_streaming_loop` is 100+ lines of state machine** (energy tracking, segmentation, interruption, TTS gating, dedup) — no separate `AudioSegmenter` / `Turn-Taking` module. This will not scale once you add vision and emotion firing on different cadences.
- **Sync orchestration.** A blocking `while True` works for one sensor but fights you the moment you add a second (video) that produces frames at 30 fps independent of audio chunking.
- **VAD is hard-coded to Silero** (`models.py:_load_vad`). The config has a `provider` field but only one provider exists.
- **LLM module is HTTP-to-Ollama only.** No streaming, no tool-calling, no thinking-mode parsing, no fallback to a non-Ollama backend (vLLM, llama.cpp server, OpenAI-compatible endpoints).
- **No persistence.** Memory dies on restart.
- **No tests** in `v2_proj/`.
- **No telemetry.** You cannot answer "where's the latency?" without adding `time.time()` calls by hand.
- **Echo / self-hearing not solved** (called out in `HEARS_ITSELF.md`).
- **Two stale entry points** (`/main.py`, `/mainv2.py` at repo root) duplicate `v2_proj/mainv2.py`. Delete or archive.

---

## 2. Target Architecture

Single sentence: **a typed event bus connects independent async modules; each module declares the events it consumes and produces; modules are loaded by name from config and discovered via a Python entry-point group.**

```
                                 ┌────────────────────────────────────────────────┐
                                 │                  EVENT BUS                      │
                                 │     (asyncio queues / pub-sub by topic)         │
                                 └────────────────────────────────────────────────┘
                                          ▲    ▲    ▲    ▲    ▲    ▲    ▲    ▲
   audio_in    ───┐                       │    │    │    │    │    │    │    │
   video_in    ───┤  Sensors              │    │    │    │    │    │    │    │
                  ▼                       │    │    │    │    │    │    │    │
   ┌─────────┐ ┌─────────┐ ┌──────────┐   │    │    │    │    │    │    │    │
   │  VAD    │ │   STT   │ │  V-Emot. │───┘    │    │    │    │    │    │    │
   └────┬────┘ └────┬────┘ └────┬─────┘        │    │    │    │    │    │    │
        │           │           │              │    │    │    │    │    │    │
        ▼           ▼           ▼              │    │    │    │    │    │    │
   speech.activity utterance emotion.frame ────┘    │    │    │    │    │    │
                                                    ▼    │    │    │    │    │
                                          ┌──────────────┐    │    │    │    │
                                          │  ORCHEST.    │    │    │    │    │
                                          │  (turn mgmt) │    │    │    │    │
                                          └──────┬───────┘    │    │    │    │
                                                 │            │    │    │    │
                                          ┌──────▼─────┐ ┌────▼────┐ ┌──▼──┐ │
                                          │   MEMORY   │◄┤  GRAPH  │ │ LLM │ │
                                          │  (recent)  │ │ (long)  │ │     │─┘
                                          └────────────┘ └─────────┘ └──┬──┘
                                                                        ▼
                                                                   ┌────────┐
                                                                   │  TTS   │──► audio_out
                                                                   └────────┘

   ┌────────────┐
   │ VID. ANALY │──► visual.context  ──► (consumed by ORCHEST, MEMORY, GRAPH, LLM)
   └────────────┘
```

**Key idea: events not calls.** Modules publish typed events; orchestrator subscribes, decides when a turn is "ready", and drives the LLM. This kills the linear if-this-then-that flow and lets emotion/vision feed in opportunistically.

---

## 3. Module Specs

Each module gets: a Python `Protocol` (the contract), a config schema, a `register()`-time entry point, recommended models for v1, and an **honest difficulty rating** (👶 = trivial, 🏃 = a few days, 🧗 = a week+, 🪨 = multi-week research/integration).

Tip: define all protocols (including the **transport contract from §11.7** that wraps mic/camera/WebRTC/NDI) in `voice_agent/contracts/` so adapters can `pip install convers-tts-elevenlabs` and only depend on the contracts package, not on the whole agent.

### 3.1 VAD module — 🏃

```python
# voice_agent/contracts/vad.py
class VADProvider(Protocol):
    sample_rate: int                          # required input rate
    name: str

    async def setup(self, cfg: dict) -> None: ...
    async def is_speech(self, frame: np.ndarray) -> bool: ...
    async def teardown(self) -> None: ...
```

- **v1 backends**: `silero` (already wired), `webrtcvad` (CPU-cheap fallback), `pyannote-vad` (better but heavier).
- **Refactor work**: extract `_load_vad` from `models.py`, make `SileroVADProvider`, register under `voice_agent.vad` entry-point. Update `agent.py` to call `await vad.is_speech(frame)`.
- **Difficulty: 🏃** — straightforward extraction; the model already exists.

### 3.2 STT module — 🏃

```python
class STTProvider(Protocol):
    name: str
    sample_rate: int
    streaming: bool                           # true if it accepts partials

    async def setup(self, cfg: dict) -> None: ...
    async def transcribe(self, audio: np.ndarray) -> Transcript: ...
    async def stream(self, audio_iter: AsyncIterator[np.ndarray]) -> AsyncIterator[Partial]: ...
    async def teardown(self) -> None: ...
```

- **v1 backends**: `faster_whisper` (already wired — supports `whisper-large-v3-turbo`, released Sept 2024, ~7× faster than `large-v3` at near-equal quality, **the recommended model in 2025**; also `distil-large-v3` for similar wins), `whisper.cpp` (via `pywhispercpp`), `vosk` (offline streaming), `deepgram` / `azure` / `openai` adapters as optional installs.
- **Strong recommendation: add streaming.** Current code transcribes after the utterance ends — that's ~300–800 ms of dead air post-EOU. Streaming STT (or chunked partial-stable hypotheses) shaves real perceived latency.
- **Difficulty: 🏃** for swappable; **🧗** if you also do streaming + barge-in.

### 3.3 TTS module — 🏃

```python
class TTSProvider(Protocol):
    name: str
    streaming: bool

    async def setup(self, cfg: dict) -> None: ...
    async def synth(self, text: str) -> AudioBuffer: ...
    async def synth_stream(self, text_iter: AsyncIterator[str]) -> AsyncIterator[AudioChunk]: ...
    async def teardown(self) -> None: ...
```

- **v1 backends**: `coqui-tts` (current — note: original Coqui company shut down Jan 2024; the lib lives on as community fork `idiap/coqui-ai-TTS` — pin to that for ongoing updates), `piper` (super fast, MIT, runs on CPU — strongly recommended as default; has Romanian voices including `ro_RO-mihai-medium`), `xtts-v2` (voice cloning, multilingual including Romanian), `kokoro` (very small ~80M params, very good as of late 2025; English-focused), `elevenlabs` / `cartesia` / `openai-tts` adapters.
- **Streaming** is the single biggest win for perceived latency. Cartesia/ElevenLabs/OpenAI all stream; locally, XTTS-v2 streams chunk-by-chunk; Piper has a `--output-raw` mode you can pipe.
- **Difficulty: 🏃** for swap; **🧗** for full streaming + interrupt-safe playback.

### 3.4 LLM module — 🧗

```python
class LLMProvider(Protocol):
    name: str
    supports_thinking: bool
    supports_tools: bool

    async def setup(self, cfg: dict) -> None: ...
    async def complete(self, msgs: list[Message], tools: list[Tool]=None) -> Completion: ...
    async def stream(self, msgs: list[Message], tools: list[Tool]=None) -> AsyncIterator[Token]: ...
    async def teardown(self) -> None: ...
```

- **v1 backends**:
  - **Local servers**: `ollama` (current), `llama-cpp-server`, `vllm`, `tabbyAPI`, `LM Studio`. Most expose an OpenAI-compatible API.
  - **Remote APIs (single `openai_compat` adapter covers most)**: **DeepSeek** (`api.deepseek.com/v1`, OpenAI-compatible — `deepseek-chat` for general, `deepseek-reasoner` for thinking), **Groq** (`api.groq.com/openai/v1` — fastest inference on the planet, ~250–500 tok/s), **OpenRouter** (single key, hundreds of models), **Together.ai**, **Fireworks**.
  - **Native API adapters** (worth their own implementations): `anthropic`, `gemini`, `openai`.
- **Routing**: a thin `RoutingLLM` provider can pick local-vs-remote per turn based on a heuristic (e.g. local for short replies, DeepSeek/Claude for "think hard" requests, Groq when latency-critical). Implement after the basic providers work; don't over-engineer it up front.
- **Local-only fallback**: when the network is down or the API key is missing, `RoutingLLM` should automatically degrade to the local backend rather than fail the turn.
- **Add explicit support for**:
  - **Streaming tokens** (so TTS can start synthing the first sentence while the rest is generating; classic latency trick).
  - **Thinking-mode parsing**: many 2025 models emit `<think>…</think>` blocks (DeepSeek-R1, Qwen3-thinking variants). Strip from the spoken response, retain in memory for context.
  - **Tool calling**: lets the same module power web-search, graph queries, and future actions.
- **Difficulty: 🧗** — swap is easy; tool-calling + thinking-mode + streaming-into-TTS is where the real engineering is.

### 3.5 Memory module — 🏃

```python
class MemoryStore(Protocol):
    name: str

    async def setup(self, cfg: dict) -> None: ...
    async def teardown(self) -> None: ...

    async def append(self, evt: ConversationEvent) -> None: ...
    async def recent(self, budget_tokens: int) -> list[Message]: ...
    async def search(self, query: str, k: int = 8) -> list[Message]: ...   # semantic
    async def snapshot(self) -> dict: ...                                  # for graph extraction
```

- **v1 backends**: `in_memory` (current `ConversationMemory`), `sqlite+fts` (cheap and durable, recommended default), `chromadb` / `lancedb` (embedded vector store), `qdrant` (server).
- **Layered design**:
  1. **Working memory** (last N turns, char-windowed) — what you have today.
  2. **Episodic memory** (full transcript, append-only, on disk).
  3. **Semantic memory** (embedded turns + summaries, retrieved by similarity).
  4. **Graph memory** (next module — entities & relations).
- **Difficulty: 🏃** — interface is clean, backends are off-the-shelf.

### 3.6 Graph module — 🪨

This is the most under-specified piece in your prompt; let me make it concrete.

**Purpose** (re-reading your prompt): "for more complex relationship modelling, to give the LLM more relevant context and personality." Translation: a structured store of entities (people, places, projects, preferences, recurring topics) and the relations between them, queried at turn time and injected into the LLM's context. Optionally: a self-model node ("the agent's own personality, traits, current mood") that the LLM is told to honor.

```python
class GraphStore(Protocol):
    name: str

    async def setup(self, cfg: dict) -> None: ...
    async def teardown(self) -> None: ...

    async def upsert_entity(self, ent: Entity) -> EntityId: ...
    async def upsert_relation(self, src: EntityId, kind: str, dst: EntityId, props: dict) -> None: ...
    async def neighborhood(self, entity_query: str, depth: int = 2, limit: int = 50) -> SubGraph: ...
    async def render_for_prompt(self, sub: SubGraph) -> str: ...        # entity-rel-entity sentences
```

- **Backend**: I'd pick **Kùzu** (`pip install kuzu`, embedded, Cypher dialect) or **Memgraph** if you want a server. Avoid Neo4j for v1; the operational overhead isn't worth it.
- **Ingestion pipeline**:
  - On each turn, run a small **NER + relation extractor** over `(user_text, assistant_text)`. Cheapest viable: prompt the same LLM with a structured-output extraction prompt. Better: a dedicated small model (GLiNER for NER, REBEL for relations).
  - Resolve entities to canonical IDs (lowercase + alias table; or embedding-based linking for harder cases).
  - Upsert. Keep edges timestamped so "as of last week" queries work.
- **Retrieval at turn time**:
  - From the user's transcript, extract candidate entity mentions.
  - Pull a 1–2-hop neighborhood per match.
  - `render_for_prompt` linearizes into "User likes Rust. User is working on a voice agent. Voice agent uses Silero." — a few hundred tokens, prepended as context.
- **"Personality"**: store as a `:Persona` node with `traits` properties; pin it into every system prompt. Optionally let the LLM update it via tool calls ("remember that I prefer concise replies") — this is a gateway drug to long-term agent memory.
- **Difficulty: 🪨** — not because graph DBs are hard, but because:
  - NER + relation extraction quality determines whether the graph helps or hurts.
  - You will need an **eval loop** ("did the graph-augmented turn answer better than the no-graph baseline?") otherwise you'll add complexity for vibes.
  - Pruning + decay (memories that contradict, memories that go stale) is a real research problem; for v1 just keep timestamps and let the LLM disambiguate.

### 3.7 Voice-emotion detection module — 🧗

```python
class VoiceEmotionProvider(Protocol):
    name: str
    labels: list[str]                                    # e.g. ['neutral','happy','sad','angry','fear','disgust','surprise']

    async def setup(self, cfg: dict) -> None: ...
    async def detect(self, utterance_audio: np.ndarray) -> EmotionResult: ...
    async def stream(self, audio_iter) -> AsyncIterator[EmotionResult]: ...   # optional
```

- **v1 backends**:
  - `wav2vec2-emotion` (HF: `superb/wav2vec2-base-superb-er`, `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`) — strong baseline.
  - `opensmile` features + small classifier — classical, lightweight, surprisingly competitive.
  - `funasr` `emotion2vec` — modern self-supervised, well-regarded as of 2025.
- **Integration timing** matters more than the model:
  - Run on each finalized utterance (cheap, easy) → emit `emotion.utterance` event.
  - Optionally run continuously on 1-second windows during the user's speech → emit `emotion.frame` events. Useful for vision+voice fusion.
  - Inject as `(user spoke with emotion=angry, intensity=0.8)` line into the LLM system prompt for that turn. Don't let the LLM mention it unless asked — it should *behave* differently, not narrate the emotion.
- **Difficulty: 🧗** — model is one line, but tuning the LLM's response *style* to emotion (without it being cringe) is the real work. Plan an eval set of "user-frustrated" / "user-excited" / "user-sad" recordings to A/B against.
- **Non-blocking contract (see §12.5.4)**: emotion inference must never gate the current turn. Expose `latest()` for `Brain` to read the most recent value and publish to `emotion.utterance` for loggers. If the current turn's emotion hasn't landed yet, `Brain` uses the previous turn's value or `unknown` — the result shapes turn N+1, not turn N.

### 3.8 Video feed analyzer module — 🪨🪨

```python
class VisionAnalyzer(Protocol):
    name: str
    fps_required: float

    async def setup(self, cfg: dict) -> None: ...
    async def ingest(self, frames: AsyncIterator[Frame]) -> AsyncIterator[VisualEvent]: ...
```

`VisualEvent` is one of: `gesture`, `posture`, `face_emotion`, `gaze`, `presence`, `attention`, `scene_summary`.

**Two architectures, pick one based on your latency budget:**

1. **Specialist pipeline (fast, cheap, narrow)**.
   - **MediaPipe Tasks** (pose/face/hands/gesture) — runs at 30 fps on a laptop CPU.
   - Optional add-ons: `OpenFace` for action units / facial emotion, `YOLOv8-pose` for posture, a tiny gaze model.
   - Output is structured (joint angles, AU intensities, "user looking at camera: yes/no") — easy to feed into the LLM as a periodic summary.
   - **Best fit for "mannerisms and actions"**, exactly your prompt.

2. **VLM pipeline (broad, smarter, slower)**.
   - Run a vision-language model on a sampled keyframe every N seconds (or when something changes — use a cheap motion detector as a gate).
   - Models: **Qwen2.5-VL** (3B, 7B variants, 2025-strong), **InternVL2.5**, **Gemma 3 vision**, or remote (`gpt-4o-mini`, `gemini-flash`) for cost-effective off-device.
   - Output: free-text description ("User is leaning back, smiling, holding a coffee cup, glancing off-camera"). Less structured but richer.

**Recommendation: do BOTH at different cadences.**
- MediaPipe at ~10 Hz → fast structured features → continuous emotional/attention signal.
- VLM at ~0.2 Hz on keyframes (or on speech-end events) → rich scene description → injected into LLM context for the *next* turn.

- **Difficulty: 🪨🪨** — every part of this is doable, but the integration is hard:
  - Camera I/O on Linux (use OpenCV or PyAV; prefer GStreamer pipeline for stability).
  - Backpressure management — you cannot let video processing block the audio loop. Run it in a **separate process** (not just thread) if you're doing VLM work; GIL contention will hurt.
  - Privacy/UX — make this opt-in with an obvious indicator. The agent watching you is a much bigger trust ask than the agent listening.

---

## 4. Plugin / Registry Mechanism

Make modules discoverable without import hacks.

**Use Python entry points** (`pyproject.toml`):

```toml
[project.entry-points."convers.tts"]
piper = "convers_tts_piper:PiperTTS"
coqui = "convers_tts_coqui:CoquiTTS"
elevenlabs = "convers_tts_elevenlabs:ElevenLabsTTS"

[project.entry-points."convers.stt"]
faster_whisper = "convers_stt_fwhisper:FasterWhisperSTT"
whisper_cpp    = "convers_stt_whispercpp:WhisperCppSTT"
```

In core:

```python
# voice_agent/registry.py
from importlib.metadata import entry_points

def load_provider(group: str, name: str, cfg: dict):
    eps = entry_points(group=f"convers.{group}")
    cls = next(ep.load() for ep in eps if ep.name == name)
    inst = cls()
    asyncio.run(inst.setup(cfg))
    return inst
```

Now the config goes from "knob" to "package":

```json
{
  "vad":   { "provider": "silero",         "cfg": { "onnx": false } },
  "stt":   { "provider": "faster_whisper", "cfg": { "model": "small.en", "device": "cuda" } },
  "tts":   { "provider": "piper",          "cfg": { "voice": "en_US-amy-medium" } },
  "llm":   { "provider": "openai_compat",  "cfg": { "base": "http://localhost:11434/v1", "model": "llama3.1:8b" } },
  "memory":{ "provider": "sqlite_chroma",  "cfg": { "path": "./memory.db" } },
  "graph": { "provider": "kuzu",           "cfg": { "path": "./graph.kz" } },
  "vemot": { "provider": "wav2vec2_er",    "cfg": {} },
  "vision":{ "provider": "mediapipe+vlm",  "cfg": { "vlm": "qwen2.5-vl-3b" } }
}
```

Users `pip install convers-tts-elevenlabs`, change one config line, restart. That's plug-n-play.

---

## 5. Phased Migration Plan

Done in this order, each phase ends in a working agent — no big-bang rewrite. Effort estimates assume one experienced engineer (you).

### Phase 0 — Hygiene (1 day)
- Delete or `archive/` the root `main.py`, `mainv2.py`, `lib.rs`. They're stale relative to `v2_proj/`.
- Pin Python version (3.11 recommended) and lock dependencies (`uv` or `poetry`).
- Add minimal pytest scaffold + a CI smoke test that boots the agent without audio I/O (mock the I/O at the module boundary — easy once interfaces exist).

### Phase 1 — Contracts & registry (3–4 days)
- Create `voice_agent/contracts/` with the `Protocol` per stage.
- Implement `voice_agent/registry.py` with entry-point discovery.
- Write the **adapter for the existing four engines** (Silero VAD, faster-whisper STT, Coqui TTS, Ollama LLM) inside `voice_agent/providers/builtin/`. They register themselves.
- Modify `agent.py` to consume providers via the registry instead of `ModelManager`'s concrete methods.
- Outcome: identical behavior, but `ModelManager` is now a stub; new engines can be added without touching core.

### Phase 2 — Async event bus + extraction of segmenter (1 week)
- Move orchestration to `asyncio`. Use `asyncio.Queue` per topic (`audio.frame`, `speech.activity`, `utterance`, `assistant.text`, `tts.audio`).
- Extract from `_run_streaming_loop`:
  - `AudioCapture` task (Rust or sounddevice) → publishes `audio.frame`.
  - `Segmenter` task (consumes `audio.frame`, runs VAD, emits `utterance` on EOU).
  - `STTRunner` task (consumes `utterance`, emits `transcript`).
  - `Brain` task (consumes `transcript`, queries memory + LLM, emits `assistant.text`).
  - `Speaker` task (consumes `assistant.text`, runs TTS, plays out, manages barge-in).
- Keep the Rust `AudioBuffer` — it's good. Just expose `record_chunk` from a thread-pooled bridge so the asyncio loop stays clean.
- Outcome: independent modules running concurrently, glued by typed events. This is the prerequisite for everything below.

### Phase 3 — Memory upgrade (3–5 days)
- New provider `sqlite_chroma`: SQLite for the transcript log + ChromaDB (or LanceDB) for embeddings.
- Add `Brain` retrieval step: pull `recent(N)` + `search(user_text, k=6)` → merge → de-dup → trim to budget.
- Add a daily/sessionly **summarization rollup** task (compress old turns into a summary, embed it, drop raw turns from working set).
- Outcome: agent remembers across restarts and recalls topical context.

### Phase 4 — Streaming TTS + token-streaming LLM (1 week)
- Add `Piper` and an OpenAI-compatible `LLMProvider` with streaming.
- Pipe LLM tokens into TTS-stream input on sentence boundaries — first audio out within ~300 ms of LLM first token.
- Re-tune barge-in: when VAD fires during `Speaker` playback, send `cancel` to TTS, mark the partial assistant turn in memory as "interrupted", restart listening.
- Outcome: **the latency win the user actually feels**.

### Phase 5 — Graph module (1.5–2 weeks)
- Stand up Kùzu, define schema (`Person`, `Topic`, `Project`, `Preference`, `Persona`, edges with `since`/`last_seen`).
- Build extraction worker (background task, fed by `transcript` events) — start with LLM-prompted extraction; revisit with GLiNER/REBEL only if quality matters.
- Build retrieval step in `Brain`.
- Add an eval harness: 30 hand-crafted dialogues, measure response quality with-graph vs without. Don't ship if it's not better.
- Outcome: agent has actual long-term knowledge of the user, not just transcripts.

### Phase 6 — Voice emotion (3–5 days)
- Plug `wav2vec2-emotion` as a `VoiceEmotionProvider`.
- Run on each finalized utterance; publish `emotion.utterance` and update a `latest()` snapshot.
- `Brain` reads `latest()` (never awaits) when composing the next prompt — the per-utterance result lands in time for turn N+1, never blocking turn N. See §12.5.4.
- A/B against same prompts without emotion injection. Tune.

### Phase 7 — Vision (2–4 weeks)
- `VisionCapture` task (separate process, IPC via shared memory or local socket — avoid GIL).
- `MediaPipe` analyzer at 10 Hz → publishes structured `visual.frame`.
- `VLMScene` analyzer triggered on `utterance` event (run a VLM over the keyframe at speech end) → publishes `visual.scene`.
- `Brain` ingests latest `visual.scene` into context.
- Privacy: explicit `vision.enabled` flag, on-screen indicator, never write raw frames to disk by default.

### Phase 8 — Tooling, web search, observability (1 week, parallelizable)
- Implement the `LLMProvider`'s tool-calling path. Wire `web_search` and `graph_query` as tools.
- **Web search providers**: start with Brave (fast, privacy-centric) or Bing; SearxNG as self-hosted fallback. Race two providers concurrently, take the first successful response to cut tail latency. Honor `X-RateLimit-Remaining` and rotate when low. Cache per-session by query (LRU). API keys via env vars (`VOICE_AGENT_SEARCH_API_KEY`).
- Add OpenTelemetry-style spans around every module call → dump to a local SQLite or Jaeger. You will not be able to debug latency without this.
- Add `voice_agent diagnose` CLI: lists installed providers, runs a 10-second self-test, prints per-stage latencies.

---

## 6. Framework / Language Recommendations

You asked: "would you change framework/language?" Honest take.

### Python: **keep**.
The ML ecosystem is here. Every model you'd want is one `pip install` away. The cost is GIL + startup time, both manageable.

### Rust: **keep, but scope it down**.
- The **`AudioBuffer`** is genuinely useful — CPAL is the most reliable cross-platform audio library, far better than PortAudio bindings on Linux. Keep it.
- The **`FastHttpClient`** for Ollama is overkill. `httpx.AsyncClient` reuses connections and is fine. I'd **delete** `FastHttpClient` to reduce build complexity unless you have a measured benefit.
- Don't grow the Rust crate. Every new module should be Python first; Rust only when you've measured a hot spot.

### Async runtime: **switch to `asyncio`**.
Currently sync. With multiple sensors (audio + video + emotion + graph extraction), sync orchestration will deadlock or starve. `asyncio` is the right answer; it integrates with `httpx`, `aiosqlite`, `aiokafka`-like queues, and the Rust extension can expose `pyo3-asyncio` bindings later if needed.

### Build/packaging: **adopt `uv` + `pyproject.toml`**.
Faster than poetry/pip-tools, lockfile is reproducible, plays nicely with maturin for the Rust crate.

### The big question — **build vs adopt a framework**?

Two open-source projects implement *exactly* the architecture you're designing:

| | What it gives you | What it costs |
|---|---|---|
| **Pipecat** (`pipecat-ai/pipecat`) | Async pipeline of Frames, swappable VAD/STT/LLM/TTS services, built-in interruption handling, transports (WebRTC, Daily, etc.), 50+ integrations. Permissive license. | Opinionated `Frame` abstraction; you adopt their object model. Pipecat-native plugins, not generic. |
| **LiveKit Agents** (`livekit/agents`) | Same shape, more focused on the WebRTC transport story; great for multi-user/web-deployed agents. | Couples you to LiveKit's media plane (which you may want anyway). |
| **TEN Framework** | Graph-of-extensions architecture, already cited in your `POSSIBLE_IMPROVEMENTS.md`. | Less mature, less documentation. |
| **Hand-roll** (this plan) | Full control, no foreign abstractions, learn-by-doing. | 6–10 weeks. |

**My recommendation**: **try Pipecat for 2 days first.** Wire up your existing Silero + faster-whisper + Coqui + Ollama stack inside it. If it gives you 80% of what you want and you can imagine extending it for graph/emotion/vision, *adopt it* and route your time into the modules that are actually novel (graph + vision). If it feels constraining, you'll have lost only 2 days, and you'll know exactly which abstractions you don't want when you build your own. The plan above is what to build if you go independent.

---

## 7. Other Improvements (unsolicited but worth it)

In rough priority order:

1. **Streaming TTS + token-streaming LLM** (Phase 4 above). Single biggest perceived-latency win. Without it the agent will always feel sluggish.
2. **Echo cancellation / self-hearing** (`HEARS_ITSELF.md` flagged this). Browser AEC via `getUserMedia({echoCancellation: true})` is now the front-line defence (the `_tts_resume_time` / `post_tts_cooldown` Python-side cooldown was removed once browser AEC was confirmed effective — see §12 of `AGENT_INTERNALS.md`). For non-browser transports, plug **WebRTC AEC** via `webrtc-audio-processing` Python bindings or a Rust crate.
3. **Persistent transcripts.** A 30-line task: append every `utterance` and `assistant.text` to JSONL with timestamps. Unblocks evals, debugging, and the graph extractor.
4. **Tool/function calling.** Once the LLM module supports it, `web_search`, `graph_query`, `set_timer`, `add_note` become trivial. Big leverage for ~3 days of work.
5. **Persona system.** A `:Persona` graph node + a system-prompt template that reads from it. Lets you have multiple agents (work assistant, dungeon master, etc.) without code changes.
6. **Speaker diarization** (multi-user). `pyannote-audio` or `nemo-asr` diarization. If two people talk, the agent should know who said what. Folds naturally into the graph (`Person` nodes).
7. **Latency budget per stage.** Instrument every event with `t_in`, `t_out`. Show a live histogram. Without this you cannot tell "we have a slow LLM" from "we have a slow TTS". You will guess wrong.
8. **Backpressure policy.** What happens when LLM is slow and 3 utterances queue? Drop oldest? Concatenate? Right answer is "interrupt the in-flight turn and use only the latest" — make it explicit.
9. **Graceful degradation.** If GPU TTS dies, fall back to Piper-CPU. If LLM is unreachable, the agent should say "I lost connection, give me a sec" instead of silently hanging. Make this a property of every provider.
10. **Tests.** At minimum: a fake-audio fixture + a goldens-based test that the pipeline produces *some* TTS audio for a given input. You will refactor this codebase a lot; tests pay for themselves in week 2.
11. **Structured logging.** Replace ad-hoc emoji logs with `structlog` + JSON sink. Greppable, parseable, ships to wherever.
12. **Configuration UI / hot reload.** Once everything is config-driven, a tiny web UI to swap modules without restarting is delightful and not hard (FastAPI + a JSON form).

---

## 8. Difficulty Summary

| Module | First-cut effort | What makes it harder than it looks |
|---|---|---|
| VAD swap | 🏃 ~2 days | Mostly extraction. |
| STT swap (no streaming) | 🏃 ~2 days | Streaming + barge-in coordination. |
| TTS swap (no streaming) | 🏃 ~2 days | Streaming + interruption-safe playback is the real work. |
| LLM swap | 🏃 ~3 days | Tool-calling, thinking-mode parsing, token streaming push it to 🧗 (~1 week). |
| Memory (semantic, persistent) | 🧗 ~1 week | Summarization quality + retrieval ranking are tunable rabbit holes. |
| **Graph** | 🪨 **~2 weeks** | Extraction quality, entity resolution, and proving it actually helps. |
| **Voice emotion** | 🧗 **~1 week** | Model is easy; tuning the agent's *behavior* on emotion is hard. |
| **Vision** | 🪨 **~3 weeks** | Camera I/O + multi-process IPC + VLM cadence + privacy UX. |
| Async event bus + segmenter extraction | 🧗 ~1 week | Must keep audio realtime; backpressure design. |
| Plugin registry | 🏃 ~2 days | Boilerplate. |
| Echo cancellation | 🧗 ~1 week | Tuning AEC parameters per device. |
| Streaming end-to-end | 🧗 ~1 week | Coordinating LLM-stream → sentence-buffer → TTS-stream → barge-in. |

**Total**: ~6–10 focused weeks for a clean, working v1 of all eight modules + plugin system. **~2–3 weeks if you only want plug-n-play for the existing four** (VAD/STT/LLM/TTS) and stop there. The video module alone is more work than the other four combined.

---

## 9. Risks / Known Unknowns

- **Vision will dominate the engineering effort and will fail closed-loop integration first.** Plan to ship it last; everything else should work without it.
- **The graph will look like it's working long before it actually helps.** Without an eval harness you'll be building a Christmas-tree feature.
- **Echo cancellation is a stack of tuning, not a library call.** Budget more than you think for it; it's the difference between "works with headphones" and "works with speakers".
- **Local LLM quality + latency is a moving target.** The "best 8B at end of 2025" today is not what you'll be running in 6 months. Make the LLM swap *very* easy (it's the most-replaced module).
- **The Rust path complicates dev loop** (every change needs `maturin develop --release`). Make sure `VOICE_AGENT_FORCE_PYTHON_AUDIO=1` always works for fast iteration.
- **Privacy / ethics for vision + emotion**. These are surveillance-flavored features. Ship them disabled-by-default with a hard UX indicator when active. The credibility cost of getting this wrong is much higher than the feature is worth.

---

## 10. Concrete Next Step (if I were doing it)

1. **Today**: archive the stale root `main.py` / `mainv2.py` / `lib.rs`; commit.
2. **This week**: Phase 0 + Phase 1 — interfaces, registry, builtin adapters. Behavior unchanged, code dramatically more swappable.
3. **Next week**: spend two days building a Pipecat prototype with your same components. Decide independent vs. adopt before going further.
4. **Whichever path**: Phase 2 (async event bus) before adding any new module. Adding emotion/vision on top of the current sync loop is a trap.

The single most leveraged ~3-day investment in this entire plan is **Phase 1** (contracts + registry). Everything downstream is faster once it exists.

---

## 11. Remote Sensors: Phone as Audio/Video Source

The eight-module plan above assumes audio and video are captured locally on the PC. A common deployment instead uses a **phone as the sensor body** — phone streams mic + camera to the PC, PC runs the stack, PC streams TTS audio back to the phone. This adds a new concern: a real-time media transport between phone and PC. Treat it as **another adapter on the event bus**, not as a rewrite.

> **Deployment assumption: same LAN** (phone and PC on the same Wi-Fi). This simplifies the design considerably — no NAT traversal, no STUN/TURN servers, no public-internet concerns. The notes below assume this.

### 11.1 Protocol Options

Anything not designed for media (HTTP polling, plain WebSockets, gRPC) will fight you on jitter and codec negotiation. Realistic choices:

| Option | Latency | Bidirectional | Effort |
|---|---|---|---|
| **WebRTC** | 50–150 ms | ✅ | Low–Med |
| **NDI** | 50–100 ms | one-way typical | None (use an app) |
| **RTSP / RTMP / SRT** | 200–800 ms | one-way | Medium |
| **HLS / DASH** | 2–10 s | ❌ | Don't |

On a single LAN, **WebRTC** (for full duplex) and **NDI** (for one-way phone-as-sensor with the lowest latency) are both excellent. NAT-traversal concerns disappear, so WebRTC signaling reduces to a tiny HTTP exchange between peers.

### 11.2 Off-the-Shelf Apps That Already Do Phone↔PC Streaming

**Phone → PC, one-way (good for "phone as webcam + mic"):**
- **DroidCam / DroidCam OBS** (Android+iOS) — exposes a virtual webcam + mic on the PC. USB or Wi-Fi. Free + paid tiers. ~100–300 ms.
- **Iriun Webcam** — same idea, often cleaner setup.
- **Reincubate Camo** — iOS-leaning, high quality, paid. (EpocCam was the popular alternative but was discontinued in 2023 after Elgato dropped it.)
- **NDI HX Camera** (iOS+Android) — broadcast-grade. Pushes audio+video over NDI on the LAN; receive with `obs-ndi`, ffmpeg-NDI, or any NDI tool. **Lowest latency of the off-the-shelf options (~50 ms LAN).**
- **OBS Camera plugin** + OBS Studio — for fancier composition.
- **Larix Broadcaster** — generic phone-side encoder; pushes RTMP/SRT/WHIP. Pair with `MediaMTX` on the PC to receive any protocol.
- **IP Webcam / RTSP Server** (Android) — phone hosts an RTSP/MJPEG server.

The huge win of these: **on the PC they appear as a normal `/dev/video0` and ALSA mic source.** The existing pipeline reads them with no streaming code at all.

The catch: they are mostly **one-way (phone → PC)**. PC-side TTS playback back to the phone needs a separate path (phone as Bluetooth speaker, or a custom return channel).

**Bidirectional, audio + video (real conversational use):**
- **LiveKit** — server on the PC + LiveKit iOS/Android SDK or browser URL on the phone. Production-grade. Free OSS server.
- **Daily.co / Twilio Video** — SaaS WebRTC; easier signaling, external dependency.
- **Jitsi Meet** — works, heavyweight.
- **Pipecat with WebRTC transport** — exactly the architecture in this plan; adopting Pipecat (see §6) makes the phone↔PC piece nearly free.

### 11.3 Recommended Path for This Project

**Tier 1 — prototype this week (zero phone-app dev):**
1. Install **DroidCam OBS** or **NDI HX Camera** on the phone.
2. On the PC, the phone appears as a webcam + mic device. Point VAD/STT at the new mic; point the Vision module (§3.8) at the new camera.
3. TTS plays out the PC speakers. Hacky but functional in ~30 minutes.

**Tier 2 — actual phone↔PC duplex (1–2 weeks):**
1. Add a **WebRTC transport module** alongside the local audio/video sensor modules in the event bus (Phase 2).
2. On the PC, run **`aiortc`** (pure Python, asyncio-native — fits the stack like a glove) or **LiveKit** (heavier but production-ready).
3. Serve a tiny static HTML page from the PC. Phone opens `http://<pc-lan-ip>:8080`, grants mic+camera, browser establishes the WebRTC peer connection. **No native phone app needed** — modern mobile browsers handle WebRTC well. On a single LAN, ICE candidate exchange uses host addresses directly; no STUN, no TURN.
4. Inbound phone media → published as `audio.frame` and `video.frame` on the event bus. Outbound TTS audio → routed back as the WebRTC return audio track.

### 11.4 Where It Slots Into the Architecture

```
[Phone browser]──WebRTC──[PC: aiortc/LiveKit transport]──┬──► audio.frame ──► VAD/STT/...
                                                          ├──► video.frame ──► Vision
                                                          └◄── tts.audio   ◄── TTS
```

The transport is just another adapter on the same event bus — it **replaces** the local mic/camera capture sources; no other module changes. This is the payoff of the contracts-and-registry design from §3 and §4.

### 11.5 Gotchas

- **Echo cancellation matters more here, not less.** Phone speaker → phone mic feedback over WebRTC will loop the agent into itself. Browsers' built-in `echoCancellation: true` on `getUserMedia` helps a lot — turn it on. Still doesn't fully replace WebRTC AEC on the PC for some setups (see §7 item 2).
- **Jitter buffer tuning.** Default ~200 ms. For conversation, push to 50–100 ms; trade some packet-loss tolerance for latency.
- **Codecs.** Use Opus for audio (default). Prefer hardware-H.264 from the phone for video. Don't accept VP9 or AV1 from a phone — software encode tanks latency.
- **Wi-Fi quality.** 720p30 H.264 + Opus ≈ 2–3 Mbps. Trivial on a healthy 5 GHz Wi-Fi link; if the phone is on a weak/2.4 GHz signal, you'll see jitter and dropped frames before bandwidth itself runs out. Pin the phone to 5 GHz if possible.
- **Power / heat.** Continuous video encode on a phone is a battery + thermal hit. Drop to 480p or 15 fps if the phone runs for hours.
- **Privacy.** Same warning as §3.8 / §9: opt-in, hard UX indicator. Carrying the agent in your pocket makes the surveillance question more pointed, not less.

### 11.6 Concrete Recommendation

For this project specifically: **prototype with DroidCam OBS or NDI HX Camera this weekend** to validate the rest of the stack against real phone-quality input before writing any transport code. Once the modular refactor (Phases 1–2) lands, swap in an `aiortc` WebRTC transport adapter — that is the production answer, and it slots in as just another module on the event bus.

If you adopt Pipecat (§6), skip building the transport entirely; its WebRTC + LiveKit + Daily transports are the most mature open-source phone↔PC pipes available right now.

### 11.7 Transport Contract

For the WebRTC / NDI / local-device layer to be plug-and-play (swap aiortc for LiveKit for Pipecat without touching the orchestrator), the transport module needs its own contract. This is the missing 9th protocol — perceptual modules (§3.1–3.8) consume sensor data; the transport delivers it. It belongs in `voice_agent/contracts/` alongside the others.

```python
# voice_agent/contracts/transport.py

@dataclass(frozen=True)
class TransportCapabilities:
    audio_in: bool
    audio_out: bool
    video_in: bool
    video_out: bool = False
    data_channel: bool = False

class TransportProvider(Protocol):
    name: str
    capabilities: TransportCapabilities

    async def setup(self, cfg: dict) -> None: ...
    async def teardown(self) -> None: ...

    # Inbound: capture from the remote source (phone, NDI camera, local mic, etc.)
    async def audio_in(self) -> AsyncIterator[AudioFrame]: ...
    async def video_in(self) -> AsyncIterator[VideoFrame]: ...

    # Outbound: send TTS audio (and optionally video) to the remote sink
    async def audio_out(self, audio_iter: AsyncIterator[AudioChunk]) -> None: ...
```

#### Adapter capability matrix

What each transport adapter declares (✅ = supported, ❌ = not supported):

| Adapter | audio_in | audio_out | video_in | video_out | data |
|---|---|---|---|---|---|
| `local` (sounddevice + speakers + OpenCV cam) | ✅ | ✅ | ✅ | ❌ | ❌ |
| `rust_audio_buffer` (existing CPAL bridge in `lib.rs`) | ✅ | ✅ | ❌ | ❌ | ❌ |
| `aiortc` (WebRTC, browser-as-client on phone) | ✅ | ✅ | ✅ | optional | ✅ |
| `livekit` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `pipecat_webrtc` (if Pipecat is adopted as substrate) | ✅ | ✅ | ✅ | ✅ | ✅ |
| `droidcam` / `iriun` (phone-as-virtual-webcam — appears as `local` to OS) | ✅ | ✅ | ✅ | ❌ | ❌ |
| `ndi_subscriber` (NDI HX Camera receiver) | ✅ | ❌ | ✅ | ❌ | ❌ |

#### Multi-transport composition

The orchestrator can have **multiple transports active simultaneously**. The Tier-1 prototype from §11.3 (NDI HX Camera for video+audio in, PC speakers for TTS out) is two adapters running in parallel: `ndi_subscriber` (audio_in + video_in) + `local` (audio_out only). The Tier-2 production setup is one: `aiortc` declaring everything True.

Routing rule: each event topic on the bus is fed by / sent to the union of transports that declare the matching capability. If multiple transports declare the *same* capability, the orchestrator picks per a config priority list (e.g. `transports.audio_in.priority: ["aiortc", "local"]`) — declaring two without a priority is a config error.

#### Lifecycle

`setup()` opens the peer connection / NDI subscriber / device handle. `teardown()` closes cleanly so a hot-swap (switching from `aiortc` to `livekit` mid-session, or unplugging the phone) does not leak the camera, mic, or socket. Without explicit lifecycle, swapping transports requires a full process restart — which kills the value of plug-n-play in this layer specifically, since it's the layer most likely to change at runtime.

---

## 12. Hardware Budget & End-to-End Latency

Target hardware: **RTX 4070 (12 GB VRAM), 32 GB system RAM**. All numbers below are realistic estimates from public benchmarks and personal experience as of late 2025; treat ±25 % as the honest error bar — your real numbers will depend on driver version, quantization, batch size, and what else you have open.

Reserve up-front:
- **OS + browser + IDE + the rest of life**: ~10 GB RAM
- **CUDA context + driver**: ~1 GB VRAM (loaded once, regardless of how many models)
- **Python + Rust extension + audio buffers**: ~2–3 GB RAM

**Effective budget for the agent: ~20 GB RAM, ~11 GB VRAM.**

### 12.1 Per-module Footprint

| Module | Light (CPU-OK) | Standard (GPU) | Heavy (GPU) |
|---|---|---|---|
| **VAD** | Silero ONNX, ~2 MB RAM | — | — |
| **STT** | faster-whisper small INT8, ~0.5 GB VRAM | medium INT8, ~1.2 GB; **`whisper-large-v3-turbo` INT8, ~1.8 GB (sweet spot — recommended)** | `large-v3` INT8, ~3.0 GB; `distil-large-v3` INT8, ~2.0 GB |
| **TTS** | Piper, ~80 MB RAM (CPU); Kokoro ~80 MB | Coqui VITS, ~0.5 GB VRAM | XTTS-v2, ~3.5 GB VRAM |
| **LLM (local)** | Phi-3.5 mini Q4, ~3.0 GB | Llama 3.1 8B Q4, ~5.5 GB (incl. 4k KV) | Qwen 2.5 14B Q4, ~9.5 GB |
| **LLM (remote)** | DeepSeek / Groq / Claude / OpenAI — **0 VRAM**, network-bound | | |
| **Memory** | SQLite + e5-small embedder, ~0.15 GB | + ChromaDB, ~0.5 GB RAM | + LanceDB, ~1 GB RAM |
| **Graph** | Kùzu, ~0.2 GB RAM | + GLiNER NER, ~0.5 GB VRAM | + REBEL relations (BART-460M), ~1.5 GB VRAM |
| **Voice emotion** | emotion2vec base, ~0.3 GB VRAM | wav2vec2-base ER, ~0.5 GB | wav2vec2-large ER, ~1.5 GB |
| **Vision (specialist)** | MediaPipe pose+face, ~0.15 GB RAM (CPU) | + YOLOv8n, ~0.1 GB VRAM | YOLOv8m, ~0.5 GB |
| **Vision (VLM, periodic)** | — | Qwen2.5-VL 3B Q4, ~2.5 GB VRAM | Qwen2.5-VL 7B Q4, ~5.0 GB |
| **Translation (RO↔EN)** | reuse the LLM (0 extra) | MarianMT en↔ro pair (two models), ~0.7 GB VRAM | NLLB-200-1.3B, ~3 GB VRAM |

> **Notes**:
> - GPU-resident Q4 model VRAM ≈ params × 0.6 GB/B (Q4_K_M), plus ~10–20 % for KV cache at 4k context. Bump up for larger context.
> - **All numbers ±15–20 %** depending on driver, batch size, context length, and concurrent CUDA processes. **`faster-whisper` VRAM is dominated by CTranslate2's KV cache, not just weights** — that's why it's larger than the model file size suggests.
> - **GPU memory fragmentation** after many model load/unload cycles can shrink your effective budget by ~10 %. Restart the process if you hit unexpected OOM after long sessions.
> - **Multiple frameworks (PyTorch + CTranslate2 + llama.cpp) maintain separate CUDA contexts and allocators**; mixing them adds overhead beyond the per-model numbers.

### 12.2 Concurrent Fit — Two Realistic Configurations

#### Scenario A — All-local stack (LLM on the GPU)

| Component | VRAM | RAM |
|---|---|---|
| CUDA context | 1.0 GB | — |
| Llama 3.1 8B Q4 (LLM, 4k KV cache) | 5.5 GB | ~0.5 GB (overflow + tokenizer) |
| faster-whisper small INT8 (STT) | 0.5 GB | — |
| Coqui VITS or Piper (TTS) | 0.5 GB / 0 | 0 / 0.1 GB |
| wav2vec2-base ER (voice emotion) | 0.5 GB | — |
| Translation | reuse the LLM | — |
| MediaPipe (vision-specialist) | 0 | 0.15 GB (CPU) |
| Memory + Graph (SQLite + Chroma + Kùzu) | 0 | ~1.5 GB |
| **Subtotal (no VLM)** | **~8.0 GB ✅** | **~2.3 GB** |
| + Qwen2.5-VL 3B Q4 (periodic VLM) | +2.5 GB | — |
| **Total with small VLM** | **~10.5 GB ⚠️ at the ceiling** | ~2.3 GB |

**Verdict**: All eight modules fit, but you are **at the 11 GB usable VRAM ceiling**. Running a browser tab with WebGL, a second CUDA app, or a long-context LLM session (8k+) will OOM you. The VLM should be **load-on-keyframe and unload between uses** rather than held resident — that gives you back ~2.5 GB of headroom most of the time. **No room for both XTTS-v2 voice cloning *and* a VLM** (~14 GB total). Pick one.

#### Scenario B — Remote LLM (DeepSeek / Claude / Groq), GPU freed up

| Component | VRAM | RAM |
|---|---|---|
| CUDA context | 1.0 GB | — |
| LLM | **0 (remote)** | — |
| `whisper-large-v3-turbo` INT8 (STT, sweet spot) | 1.8 GB | — |
| XTTS-v2 (TTS, voice cloning + multilingual) | 3.5 GB | — |
| wav2vec2-base ER (voice emotion) | 0.5 GB | — |
| MarianMT en↔ro (translation, optional) | 0.7 GB | — |
| YOLOv8n + GLiNER | 0.6 GB | — |
| MediaPipe | 0 | 0.15 GB |
| Memory + Graph + chromadb | 0 | ~1.5 GB |
| Qwen2.5-VL 3B Q4 (periodic VLM) | 2.5 GB | — |
| **Total** | **~10.6 GB ✅** | **~1.7 GB** |

**Verdict**: Sits cleanly under the 11 GB ceiling with high-quality STT + voice-cloning TTS + a small VLM, all simultaneously resident. To trade up *individual* modules:
- Swap XTTS-v2 for Piper → free 3.5 GB → load Qwen2.5-VL **7B** (5 GB) instead, **or** swap to `wav2vec2-large` emotion (1.5 GB), **or** keep `large-v3` STT (3 GB).
- You **cannot** keep XTTS + 7B VLM + `large-v3` STT all together (~13 GB). Pick at most two of the three "heavy" modules.

### 12.3 End-to-End Latency

Per-stage latencies on this hardware (best to worst, single utterance, ~3 s of speech):

| Stage | Light setup | Standard | Heavy |
|---|---|---|---|
| Audio capture chunk | 10 ms | 10 ms | 10 ms |
| VAD per-chunk | <5 ms | <5 ms | <5 ms |
| End-of-utterance detection (silence grace) | **200 ms** | 200 ms | 200 ms |
| STT (full utterance) | 80 ms (small INT8) | 200 ms (medium) | 500 ms (large-v3) |
| STT (streaming partial finalize) | 50 ms after EOU | 100 ms | 200 ms |
| Translation per sentence (MarianMT GPU) | 60 ms | 100 ms | 200 ms |
| LLM TTFT — local Llama 8B Q4 | 250 ms | 350 ms | 600 ms |
| LLM TTFT — local Qwen 14B Q4 | 500 ms | 700 ms | 1100 ms |
| LLM TTFT — DeepSeek API (EU) | 500 ms | 900 ms | 1500 ms |
| LLM TTFT — Groq API | 150 ms | 250 ms | 400 ms |
| LLM TTFT — Claude Haiku API | 400 ms | 700 ms | 1200 ms |
| LLM tokens/sec — local 8B Q4 / 14B Q4 / DeepSeek / Groq | 40 / 18 / 30 / 350 | — | — |
| First sentence buffered (after TTFT, ~12 tokens) | 120 ms | 250 ms | 600 ms |
| TTS first chunk — Piper / VITS / XTTS streaming | 60 ms / 200 ms / 350 ms | — | — |
| Audio playback startup | 20 ms | 30 ms | 50 ms |
| **Voice emotion** | runs in parallel, **~80 ms**, off critical path | | |
| **Vision (MediaPipe)** | runs in parallel, **30 ms/frame**, off critical path | | |
| **Vision (VLM keyframe)** | **500–2000 ms**, fired on EOU, **off critical path for current turn** (informs *next* turn) | | |

#### Assembled scenarios — time from "user stops talking" to "first audible word"

| Scenario | EOU | STT | Trans | LLM TTFT | Sent buf | TTS | **Total** |
|---|---|---|---|---|---|---|---|
| **EN, Groq, Piper, streaming** | 200 | 100 | — | 200 | 120 | 60 | **~680 ms** ⚡ |
| **EN, local Llama 8B, Piper, streaming** | 200 | 100 | — | 350 | 200 | 80 | **~930 ms** |
| **EN, DeepSeek, VITS, streaming** | 200 | 200 | — | 900 | 250 | 200 | **~1750 ms** |
| **RO↔EN pivot, local 8B, Piper** | 200 | 200 | 80 + 80 | 350 | 250 | 80 | **~1240 ms** |
| **RO↔EN pivot, DeepSeek, Piper** | 200 | 200 | 80 + 80 | 900 | 250 | 80 | **~1790 ms** |
| **RO direct, multilingual local Qwen 14B Q4, XTTS** | 200 | 200 | — | 700 | 350 | 350 | **~1800 ms** |
| **RO direct, DeepSeek-V3 (multilingual), Piper-RO** | 200 | 200 | — | 900 | 250 | 80 | **~1630 ms** |
| **No-streaming worst case (full utterance batched)** | 200 | 400 | 200 | full response 4000 ms | — | full TTS 800 ms | **~5600 ms** 🐢 |

> Numbers assume: streaming LLM tokens, sentence-boundary buffering before TTS, healthy 5 GHz Wi-Fi, GPU-warm models.

#### Sustained throughput after first audio

After the first audio chunk plays, the rest of the response streams roughly in real-time:
- **TTS speaks at 1.0× real-time** (one second of audio per second, by definition).
- **LLM must stay ahead of TTS or there will be gaps.** With ~3 spoken words/sec ≈ 4 tokens/sec needed, anything ≥ ~10 tok/s keeps up. All listed LLMs comfortably do.

#### What dominates the budget

- **For local LLM**: TTFT (300–600 ms). The 8B → 14B jump *doubles* TTFT; weigh quality vs. snappiness deliberately.
- **For remote LLM**: network round-trip + provider queue (300–1500 ms). Geography matters; from Romania, DeepSeek is ~300 ms RTT, Groq via US ~150 ms RTT, Claude/OpenAI ~150–250 ms RTT.
- **For RO↔EN pivot**: +160–300 ms vs. multilingual direct. Worth it only if your LLM is genuinely worse in Romanian (see §13).
- **EOU detection (200 ms grace)**: the floor. Lower it to 150 ms only if you're seeing few false-EOUs — below ~120 ms, mid-utterance pauses get cut off.

### 12.4 Recommended Configurations

- **Daily-driver, local-only, snappy**: faster-whisper small + Piper + Llama 3.1 8B Q4 + wav2vec2-base ER + MediaPipe + memory/graph (no VLM). **~8.0 GB VRAM**. ~900 ms first-audio. **Best dev-loop config.**
- **Daily-driver, remote LLM, high-quality**: `whisper-large-v3-turbo` + XTTS-v2 + DeepSeek-V3 (or Claude Haiku) + wav2vec2-base ER + MediaPipe + memory/graph (no VLM). **~7.8 GB VRAM**. ~1.7 s first-audio. **Best quality config.**

### 12.5 Runtime Memory Management

§12.1–12.4 reason about static fit. This subsection covers what the agent actually does at runtime when memory is tight or oversubscribed.

#### 12.5.1 Startup preflight check

Before `ModelManager.load_all()` runs, probe available memory and compare against the sum of estimated footprints from §12.1. Log a single warning line if the projection exceeds 90 % of free memory; do **not** fail startup (estimates carry ±20 % error and the user may know better).

- **VRAM probe**: `torch.cuda.mem_get_info(device)` returns `(free_bytes, total_bytes)` per GPU. No extra dep — torch is already loaded. Falls back to `pynvml.nvmlDeviceGetMemoryInfo` if torch is unavailable but a GPU is present (NVML also reports VRAM held by *other* processes, which torch's view does not).
- **RAM probe**: `psutil.virtual_memory().available`. Add `psutil` as a hard dep; it's tiny and used elsewhere in the ecosystem.
- **Per-model size source**:
  - STT/TTS/VAD/emotion: hard-coded estimate table mirroring §12.1 (keyed by `(provider, model_name, compute_type)`).
  - LLM via Ollama: `POST http://localhost:11434/api/show` returns the model's on-disk `size`; multiply by ~1.15 for KV cache at the configured context. Skip silently if Ollama is unreachable — preflight is advisory, not blocking.
- **No "will-it-fit" CUDA API exists.** All such warnings are estimates; the only ground truth is OOM at allocation time. Treat the warning as a hint, not a contract.
- **Output**: one line per resource at INFO if healthy, WARN if projected > 90 %, e.g. `⚠️ Projected VRAM 10.8 GB / 11.0 GB free — Ollama may evict models or OOM.`

#### 12.5.2 LLM swapping is Ollama's job, not ours

For the LLM specifically, Ollama already implements memory-aware load/unload across multiple models. **Configure it via env vars; do not reimplement in Python.**

- `OLLAMA_MAX_LOADED_MODELS` — cap concurrent loaded models (default `auto`, which Ollama sizes to VRAM).
- `OLLAMA_KEEP_ALIVE` — idle TTL before unload (default `5m`; lower for tight VRAM, `0` to unload immediately after each request).
- Per-request `keep_alive` field on `/api/generate` overrides the global TTL — useful to evict the LLM aggressively at session end (`keep_alive: 0` on the final turn).
- At startup, log the current values of both env vars (or note when unset and recommend defaults). Do **not** set them from the agent process — Ollama is a separate daemon and only reads them at its own startup.

#### 12.5.3 Non-LLM dynamic load/unload — *only if profiling demands it*

For STT/TTS/emotion/vision-VLM in-process, a real LRU loader is **~300 lines of fragile code** (size estimation + CUDA allocator flushing via `torch.cuda.empty_cache()` + handling concurrent inference during eviction + warm/cold latency surfacing in `Speaker`/`Brain` budgets) and the failure mode is conversational stutter (2–10 s of dead air mid-turn while a model reloads).

- **Default**: keep all non-LLM models resident. They're collectively <1.5 GB in the recommended configurations (§12.4) — the only thing big enough to need swapping is the LLM, which Ollama handles.
- **Build only when** (a) a heavy auxiliary lands (XTTS-v2 voice-cloning *and* a VLM, or `wav2vec2-large` emotion + `large-v3` STT) and (b) preflight from §12.5.1 actually trips. Then add `voice_agent/runtime/loader.py` with: an LRU keyed by `(provider, model_id)`, an estimated-size column, a `acquire(model_id) → ContextManager` API that loads on miss + evicts the LRU victim if projected VRAM after load > free VRAM. Hide reload latency by warming likely-next models speculatively after EOU.
- Eviction must call `del model; torch.cuda.empty_cache(); gc.collect()` — releasing references is not enough; CUDA caching allocator holds the blocks until explicitly flushed.

#### 12.5.4 Non-blocking auxiliary pattern (emotion, vision, summarization)

Slow auxiliary models (voice emotion ~80 ms; VLM ~500–2000 ms; future graph-extraction LLM call) **must not stall the main VAD→STT→LLM→TTS turn**. The pattern, enabled by Phase 2's `asyncio` event bus:

- Auxiliary providers consume their input topic (`utterance`, `visual.frame`) and publish a *separate* output topic (`emotion.utterance`, `visual.scene`).
- `Brain` reads the **most recent available** auxiliary value when composing each prompt — never waits for one. If emotion for the current utterance hasn't landed yet, use the previous turn's emotion (or `unknown`); the result will land in time for turn N+1.
- Concrete example: user says "I can't believe this happened again." Pipeline runs STT → LLM → TTS immediately. The emotion detector fires in parallel on the same audio; its result (`frustrated, intensity=0.7`) lands ~80 ms after STT. By the time the user's *next* utterance arrives, that emotion is already in `Brain`'s context and shapes the response style — without ever having gated the first reply on it.
- Contract requirement: aux providers expose a `latest()` snapshot accessor (cheap, lock-free read of the last published value) in addition to their event stream. `Brain` uses `latest()`; loggers/UI use the stream.
- For VLM keyframes (~1–2 s), the same applies but more strongly: the scene description from frame N informs turn N+1, never blocking turn N. Reflected in §12.3 where vision is marked "off critical path for current turn."
- **Showcase mode (everything on, remote LLM)**: `whisper-large-v3-turbo` + XTTS-v2 + DeepSeek/Claude + wav2vec2-base ER + MediaPipe + Qwen2.5-VL 3B Q4 (keyframe-loaded) + full memory/graph. **~10.6 GB VRAM — at the ceiling**; close other GPU apps. Switching to a *local* LLM at this profile **does not fit**.

---

## 13. Multilingual: Romanian + English

Your proposed flow — **STT → translate to EN → LLM → translate back EN→RO → TTS** — is reasonable but is one of three options, and probably not the best one for late-2025 model quality. Here's the honest tradeoff.

### 13.1 Why the English-Pivot Instinct Was Right (Historically)

Before ~2024, smaller open LLMs (Llama 2, Mistral 7B) were demonstrably weaker in Romanian than English. Pivoting through English bought 1–2 quality tiers. That gap has largely closed for *some* models, but not all — pick deliberately:

**Multilingual-strong (recommended for Romanian):**
- **Aya Expanse** (Cohere, 8B and 32B) — explicitly designed for multilingual, including Romanian. One of the best open options for non-English.
- **Mistral Nemo 12B Instruct** — multilingual focus, strong on European languages. ~6 GB Q4 VRAM, fits the local-LLM scenario.
- **Mistral Small / Large** (remote API or self-host the smaller ones) — very strong multilingual.
- **DeepSeek-V3** (remote) — solid Romanian.
- **Claude / GPT-4 / Gemini** (remote) — native-speaker level.

**Multilingual-OK (works, with caveats):**
- **Qwen 2.5** (7B+) — handles Romanian, but training data is biased toward English/Chinese; expect occasional awkward phrasing or formality slips, especially at smaller sizes / heavier quants.
- **Llama 3.1 / 3.3** — decent Romanian, not great. Better than Llama 2/3, still not at Aya Expanse / Mistral Nemo levels.

**Sensors:**
- **Whisper** has supported Romanian since v2 — but it is *not* equal to English. WER on FLEURS Romanian is ~10–13 % vs. ~4–5 % for English. Fine for everyday speech; expect more transcription errors than EN.
- **XTTS-v2 and Piper** have Romanian voices (`ro_RO-mihai-medium` for Piper); quality is good for conversational use.

The remaining honest cases to pivot through English:
- You're stuck on a small EN-only LLM (Phi, certain fine-tunes).
- You're using a model that "speaks" Romanian but with awkward formality / register (some sub-7B Q4 quants degrade noticeably for non-EN).
- The LLM is doing reasoning chains where English is measurably better at math/code (rare for conversational use).

### 13.2 Three Options

#### Option A — End-to-end multilingual (recommended)

```
RO/EN audio ──► Whisper (auto-detect) ──► RO/EN text
            ──► Multilingual LLM (responds in same language)
            ──► RO/EN text ──► Multilingual TTS ──► RO/EN audio
```

- **Models**: faster-whisper-large-v3 (auto-language) + Qwen 2.5 14B Instruct Q4_K_M (current default — bumped from Q3_K_M for better instruction-following at the same model family) *or* DeepSeek-V3 + XTTS-v2 (multilingual) or Piper (with both EN and RO voices loaded).
- **Latency cost**: zero translation hops. **~160–300 ms saved per turn** vs. the pivot.
- **Quality cost**: depends on the LLM. With Qwen 2.5 14B Instruct Q4_K_M (current default) or any frontier remote API: negligible. With Llama 3.1 8B Q4: noticeable but acceptable.
- **Failure mode**: code-switching mid-sentence ("hai să facem un debug pe asta") — modern LLMs handle this fine; older ones may answer in only one language.

#### Option B — Whisper translate-mode (single-hop pivot)

```
RO/EN audio ──► Whisper(task="translate") ──► EN text always
            ──► EN-only LLM ──► EN text
            ──► MarianMT EN→RO (if user spoke RO) ──► RO text
            ──► Piper-RO / XTTS-RO ──► RO audio
```

- **Key insight**: Whisper has a built-in `task="translate"` mode that goes directly from any-language audio → English text in one STT call. That kills the first translation hop entirely. (Quality is roughly NLLB-distilled territory — solid for everyday speech, weaker on idiom.)
- **Asymmetric — important caveat**: Whisper translate **only goes *to* English**. There is no `translate-to-romanian` mode. So this option is one-directional — RO/EN audio → EN text is free, but EN → RO on the way back still requires a separate translator (MarianMT or the LLM itself). For EN audio input, Whisper just transcribes (no translation needed) — handle that automatically by skipping the back-translation when input language is detected as `en`.
- **Use case**: forced to use an EN-only LLM (Phi, certain fine-tunes), but want low latency and decent Romanian output.
- **Latency cost**: +80–150 ms (one MarianMT pass on the way back), plus whatever Whisper-translate adds vs. plain transcription (usually +20–30 %).
- **Quality cost**: round-trip translation loses some idiom and tone, but Whisper-translate is surprisingly good. EN→RO with MarianMT is the weaker link.
- **Bonus**: detect the input language with Whisper — if the user spoke English, skip the back-translation entirely.

#### Option C — Two explicit translation hops (your original plan)

```
RO audio ──► Whisper-RO (transcribe in RO) ──► RO text
         ──► MarianMT RO→EN ──► EN text
         ──► EN LLM ──► EN text
         ──► MarianMT EN→RO ──► RO text
         ──► Piper-RO / XTTS-RO ──► RO audio
```

- **Latency cost**: +160–300 ms vs. Option A (two MarianMT passes).
- **Quality cost**: highest. You're now translating twice through models that are *each* lossy. Romanian morphology and politeness register tend to flatten ("dvs." → "you" → "you" → "tu", losing formality).
- **Genuine advantage**: full transparency — you can log the EN intermediate, audit it, fix bad translations module-by-module. If your *use case is debugging the LLM's behavior in Romanian*, this isolation is useful.
- **Otherwise**: it's the worst of all worlds — slower than Option A, lossier than Option B.

### 13.3 Recommendation

1. **Default to Option A** with **DeepSeek-V3** (remote, multilingual, ~30 tok/s, cheap) or **Qwen 2.5 14B Instruct Q4_K_M** (current local default; partial offload at `num_gpu: 28` keeps it alongside XTTS+Whisper on 12 GB). Skip translation entirely.
2. **Fall back to Option B** if you must use a small English-only local LLM and care about latency.
3. **Avoid Option C** unless you have a specific debugging reason to want the EN intermediate as an artifact.

### 13.4 Implementation Notes

- **Per-utterance language detection**: Whisper returns `language` in its result. Cache it on the utterance event. The LLM module can either:
  - Rely on the LLM's natural multilingual behavior (Option A — easiest), or
  - Branch on the detected language for translation routing (Options B/C).
- **TTS voice selection by language**: the current `tts_models/en/ljspeech/vits` (Coqui VITS) is **English-only** — it cannot speak Romanian even if you feed it Romanian text (you'll get phonetically-wrong output). For Romanian, your options are:
  - **Piper** with `ro_RO-mihai-medium` (recommended: fast, good quality, ~80 MB; load both `en_US-*` and `ro_RO-mihai` voices simultaneously and select per-sentence — they're tiny).
  - **XTTS-v2** (multilingual, voice cloning — same cloned voice in any language, consistency win, latency cost ~300 ms first-chunk).
  - **Coqui** has `tts_models/ro/cv/vits` (CommonVoice-trained Romanian) but quality is noticeably lower than Piper-RO.
- **System prompt**: when using a multilingual LLM, include a line like *"Always reply in the same language the user spoke. Do not translate."* — without this, models sometimes default to English.
- **Code-switching**: real bilingual conversation mixes languages within sentences. Option A handles this naturally; Options B/C will mangle it. If your usage is heavy code-switching ("hai să facem un script python care..."), Option A is the only viable choice.
- **Translation as a tool, not a stage**: in the contracts (§3), don't model translation as a fixed pipeline stage. Make it an optional `Translator` provider that the orchestrator invokes only when needed. This keeps Option A's "no-op" cheap and Options B/C swappable.

### 13.5 Module-Spec Adjustments

If you commit to multilingual support, two small contract changes from §3:

```python
# voice_agent/contracts/stt.py — add language field
@dataclass
class Transcript:
    text: str
    language: str          # ISO 639-1, e.g. "ro", "en"
    confidence: float
    is_final: bool

# voice_agent/contracts/translator.py — new optional contract
class TranslatorProvider(Protocol):
    name: str
    pairs: list[tuple[str, str]]      # supported (src, dst) pairs

    async def setup(self, cfg: dict) -> None: ...
    async def translate(self, text: str, src: str, dst: str) -> str: ...
    async def teardown(self) -> None: ...
```

This is the only schema change Romanian support requires. Everything else is config and provider choice.

---

## 14. Recheck Notes (Audit Pass)

This section was added during a self-recheck of §3, §11, §12, and §13. Below is what was verified, what was corrected, and what caveats remain. Treat the numbers as honest engineering estimates with stated error bars, not measurements.

### 14.1 Corrections Applied

**STT VRAM (§12.1)** — Original numbers were ~2× too low. `faster-whisper` VRAM is dominated by CTranslate2's KV cache, not just model weights:
- small INT8: 0.2 → **0.5 GB**
- medium INT8: 0.5 → **1.2 GB**
- large-v3 INT8: 1.0 → **3.0 GB**
- Added `whisper-large-v3-turbo` (Sept 2024 release, ~7× faster than `large-v3` at near-equal quality, ~1.8 GB) as the new recommended sweet spot.

**Local LLM VRAM (§12.1)** — Bumped to include realistic 4k-context KV cache:
- Phi-3.5 mini Q4: 2.5 → **3.0 GB**
- Llama 3.1 8B Q4: 5.0 → **5.5 GB**
- Qwen 2.5 14B Q4: 9.0 → **9.5 GB**
- Add another 0.5–1.0 GB if you want 8k+ context.

**Other footprint corrections (§12.1)**:
- REBEL: 3 GB → **1.5 GB** (it's a BART-460M base, not the 1B+ model I implied)
- wav2vec2-large ER: 2.0 GB → **1.5 GB**
- MarianMT en↔ro pair: 0.5 GB → **0.7 GB** (two models loaded together)

**Scenario A (§12.2)** — Tighter than originally stated:
- Subtotal (no VLM): 7.2 → **8.0 GB**
- With small VLM: 9.7 → **10.5 GB** (at the 11 GB ceiling, not "tight")
- VLM should be load-on-keyframe rather than resident.

**Scenario B (§12.2) — original config did not actually fit**. With the corrected `large-v3` STT (3 GB) + XTTS-v2 (3.5 GB) + wav2vec2-large (1.5 GB) + MarianMT (0.7 GB) + YOLO+GLiNER (0.6 GB) + 3B VLM (2.5 GB) + CUDA (1 GB), the total is ~12.8 GB — over the 11 GB usable budget. Reconfigured to use `large-v3-turbo` (1.8 GB) and `wav2vec2-base` ER (0.5 GB) → **~10.6 GB**, fits cleanly.

**Recommended configurations (§12.4)** — All three reconfigured to match the corrected numbers; "Showcase mode" was changed from local LLM to remote LLM because **the local-LLM Showcase config does not fit**.

**EpocCam reference (§11.2)** — Removed; discontinued in 2023 after Elgato dropped it.

**Coqui TTS shutdown (§3.3)** — Noted that the original Coqui company closed in Jan 2024 and pointed at `idiap/coqui-ai-TTS` as the maintained community fork.

**Whisper `task="translate"` direction (§13.2)** — Clarified that it **only goes to English** (no `translate-to-romanian` mode). Option B remains asymmetric — RO→EN is one STT call, but EN→RO needs a separate translator on the way back.

**Romanian-friendly LLM list (§13.1)** — Revised. Qwen 2.5's "fluent" Romanian was overstated (better described as "decent with occasional awkwardness"). Added **Aya Expanse** (Cohere, 8B/32B), **Mistral Nemo 12B**, and **Mistral Small / Large** as the actually-strong options for Romanian.

**Romanian Whisper WER (§13.1)** — "Essentially equal to English" was overstated. WER on FLEURS Romanian is ~10–13 % vs. ~4–5 % for English (per Whisper paper). Works well, more errors than EN.

**Romanian TTS specifics (§13.4)** — Spelled out that the current `tts_models/en/ljspeech/vits` config is **English-only** and cannot synthesize Romanian. Pointed at `ro_RO-mihai-medium` (Piper) as the recommended Romanian voice.

**Memory + Graph lifecycle (§3.5, §3.6)** — Added `name`, `setup(cfg)`, `teardown()` to both `MemoryStore` and `GraphStore` Protocols, matching the convention used by every other provider. Required for clean SQLite / Kùzu / Chroma connection management on hot-swap.

**Transport contract (§11.7, new subsection)** — Added `TransportProvider` Protocol with `TransportCapabilities` flags (audio_in / audio_out / video_in / video_out / data_channel). Includes adapter capability matrix (`local`, `rust_audio_buffer`, `aiortc`, `livekit`, `pipecat_webrtc`, `droidcam`, `ndi_subscriber`) and multi-transport composition rules with priority-based routing. This was the missing 9th contract — without it, "swap aiortc for LiveKit for Pipecat" was hand-waved rather than specified.

### 14.2 Caveats That Remain (Read Before Acting on §12 Numbers)

- **All VRAM numbers ±15–20 %** depending on driver version, batch size, context length, and concurrent CUDA processes.
- **GPU memory fragmentation** after many model load/unload cycles can shrink your effective budget by ~10 %. Restart the process after long sessions if you hit unexpected OOM.
- **Different ML frameworks (PyTorch / CTranslate2 / llama.cpp / ONNX Runtime) maintain separate CUDA contexts and allocators**; mixing them adds overhead beyond the per-model numbers in §12.1.
- **Latency numbers in §12.3 assume GPU-warm models.** Cold-load latencies are 2–10× higher; warm up at startup, do not lazy-load on first turn.
- **Streaming token-to-TTS sweet spot is sentence-level**, not word-level. Many TTS systems (especially XTTS-v2) produce choppy, unnatural prosody on sub-clause input. Tune the `Speaker` task to buffer until sentence-ending punctuation or N words (~12).
- **NDI on Linux requires `libndi` runtime install** (separate download from Vizrt/NewTek, not pip-installable). Plan ~15 min setup if you choose NDI HX Camera in §11.2.
- **DeepSeek API latency from Romania**: ~300 ms RTT baseline. During peak load (Asia daytime) TTFT can hit 1500+ ms. If reliable low latency is required, Groq (US) or Claude (CDN-fronted) are usually steadier.
- **The `RoutingLLM` (§3.4) auto-fallback** to local on API failure assumes the local LLM is loaded. If you free its VRAM to give other modules room (Scenario B's profile), the fallback won't be available — be explicit about this trade.
- **Phase 5 (graph)** still does not include translation work. If you commit to multilingual entity extraction, NER on Romanian needs a multilingual NER model (e.g. GLiNER multilingual variants or `Davlan/xlm-roberta-base-ner-hrl`); base GLiNER is English-leaning.

### 14.3 What Was Not Re-verified

These claims were left unchanged because rechecking them would require running benchmarks on the actual hardware:
- Per-stage latency numbers in §12.3 (LLM TTFT, STT inference times) are realistic estimates from public benchmarks but were not measured on your specific 4070.
- Pipecat / LiveKit / aiortc maturity claims (§6, §11) — these were correct as of the last public release I checked but the ecosystem moves fast.
- Phase effort estimates (§5) assume one experienced engineer; team-of-one new-to-async will be on the longer end.

If a number in §12 disagrees with a measurement you take on real hardware, **trust the measurement, not the doc**. The numbers exist to inform the architecture (which modules co-exist, where the squeeze is) — they are not contractual.

---

## 15. Conversation Archive: Saving Voice & Video for Later Review

A `Recorder` module that subscribes to the audio + video event topics and persists them to disk, segmented into fixed-interval chunks, so the user can scrub back through past conversations. Sits alongside (not in) the perceptual chain — it is a sink, not a transformer.

### 15.1 Why and When

**Use cases**:
- Re-listen to a conversation you forgot the details of.
- Review what the agent saw and heard during a session.
- Build training / eval sets from real interactions.
- Debug the agent's responses by replaying the exact sensor input.
- Comply with "save everything for now, summarize later" workflows.

**When to enable**: explicit opt-in via config. **Do not turn this on by default.** Continuous recording of audio + video is a significant trust ask; users should know it's happening, see when it's active, and be able to pause it instantly.

### 15.2 Contract

```python
# voice_agent/contracts/recorder.py

@dataclass
class Segment:
    started_at: datetime           # UTC
    duration_s: float
    audio_path: Path | None
    video_path: Path | None
    transcript_path: Path | None
    bytes_on_disk: int

class RecorderProvider(Protocol):
    name: str

    async def setup(self, cfg: dict) -> None: ...
    async def teardown(self) -> None: ...

    # Sinks — fed by the orchestrator from event-bus topics
    async def write_audio(self, frame: AudioFrame) -> None: ...
    async def write_video(self, frame: VideoFrame) -> None: ...
    async def write_event(self, event: ConversationEvent) -> None: ...   # transcript, assistant.text, emotion, vlm.scene

    # Segment lifecycle
    async def rotate(self) -> Segment: ...                                # close current segment, open next; called by interval timer
    async def pause(self) -> None: ...                                    # user-triggered; flushes and stops writing until resume
    async def resume(self) -> None: ...

    # Query (for the review UI / CLI)
    def list_segments(self, since: datetime, until: datetime) -> list[Segment]: ...
```

**v1 backends**:
- `ffmpeg_segment` — pipes frames to ffmpeg with the segment muxer (`-f segment -segment_time N`). Battle-tested, handles encoding + rotation in one process.
- `pyav` — Python bindings to libav for in-process control. More code, finer control, no subprocess.
- `null` — no-op recorder for when archiving is disabled (still satisfies the contract so the orchestrator does not branch).

### 15.3 Storage Layout

Default folder structure (configurable):

```
recordings/
  2026-05-02/
    audio_2026-05-02T14-30-00Z.opus      # 5-min Opus segment, mono 16 kHz, ~32 kbps
    audio_2026-05-02T14-35-00Z.opus
    audio_2026-05-02T14-40-00Z.opus
    video_2026-05-02T14-30-00Z.mp4       # parallel H.264 segment, same start time → trivial sync
    video_2026-05-02T14-35-00Z.mp4
    video_2026-05-02T14-40-00Z.mp4
    transcript_2026-05-02.jsonl          # one line per turn (see schema below)
    metadata.json                        # session info, agent version, model config snapshot
  2026-05-03/
    ...
```

**Segment naming rule**: `{kind}_{ISO-8601-Z-timestamp}.{ext}`. ISO timestamps sort lexicographically — no extra index needed for chronological scrub.

**Audio + video share segment boundaries** by default (both rotate at the same wall-clock tick). This means concatenating `audio_T.opus` + `video_T.mp4` for the same `T` gives you a perfectly-aligned playback — no muxing, no offset math. If you prefer a single muxed file, use `ffmpeg_segment` with `-c:a copy -c:v copy` and write `.mp4` directly.

**Transcript JSONL schema** (one line per conversational turn):

```json
{"ts":"2026-05-02T14:31:12.450Z","lang":"ro","user_text":"...","assistant_text":"...","emotion":"neutral","vlm_scene":"user looking at camera, holding coffee","audio_segment":"audio_2026-05-02T14-30-00Z.opus","audio_offset_s":72.45,"video_segment":"video_2026-05-02T14-30-00Z.mp4","video_offset_s":72.45}
```

This makes "show me what I asked about Rust last Tuesday" a `grep` + `ffmpeg -ss <offset>` away.

### 15.4 Segmentation Strategy

**Default**: 5-minute segments. Rationale:
- Short enough that an interrupted write loses at most 5 min, not the entire session.
- Long enough that file count stays manageable (~12/hour, ~288/day per stream).
- Aligns with comfortable seeking granularity in a review UI.
- Keeps individual MP4 files under ~500 MB at 720p30, which is friendly to file managers and cloud sync.

**Configurable via `recorder.segment_interval_s`** — common alternatives:
- 60 s for high-fidelity scrubbing (more files, finer seek).
- 900 s (15 min) for lower file count when storage churn is the concern.
- `0` disables interval rotation; rotates only on `pause()` / `teardown()`.

**Rotation alignment**: rotate audio and video at the same tick. Simple implementation: a single `asyncio.Task` runs `await asyncio.sleep(interval); await recorder.rotate()` in a loop. The `rotate()` call closes both writers and opens new ones with a shared timestamp.

**Per-utterance audio variant** (optional, complementary): in addition to continuous segments, write one `.wav` per finalized utterance under `recordings/<date>/utterances/`. Useful for building eval sets and for quick "play just this turn" features. Cheap (<14 MB/hour added) since utterances are short.

### 15.5 Storage Budget & Retention

**Steady-state rates** (continuous recording):

| Stream | Codec / settings | Rate | Per hour | Per day (24 h) | Per day (8 h active) |
|---|---|---|---|---|---|
| Audio | Opus 32 kbps mono | 4 KB/s | ~14 MB | ~336 MB | ~112 MB |
| Audio | WAV 16 kHz mono | 32 KB/s | ~115 MB | ~2.7 GB | ~900 MB |
| Video | H.264 480p15 (NVENC) | ~60 KB/s | ~225 MB | ~5.3 GB | ~1.8 GB |
| Video | H.264 720p30 (NVENC) | ~250 KB/s | ~900 MB | ~21 GB | ~7.2 GB |
| Transcript JSONL | text only | <0.5 KB/turn | <0.1 MB | <2 MB | — |

**Recommended default** for this hardware: **Opus audio + H.264 480p15 video + JSONL transcript** ≈ **~2 GB per 8-hour day**. A 1 TB drive holds ~500 days of this; a 256 GB partition holds ~120 days.

**Retention policy** (config-driven, runs in a background task once per hour):

```yaml
recorder:
  enabled: false                          # opt-in
  root: ./recordings
  segment_interval_s: 300                 # 5 min
  audio:
    codec: opus                           # opus | wav
    bitrate_kbps: 32
  video:
    enabled: true
    codec: h264_nvenc                     # NVENC for hardware encode (RTX 4070)
    resolution: [854, 480]
    framerate: 15
    bitrate_kbps: 500
  transcript:
    enabled: true
  retention:
    max_age_days: 30                      # delete segments older than this
    max_total_gb: 50                      # delete oldest until under budget
    summarize_before_delete: true         # if true, transcribe + summarize old audio before purging
  privacy:
    encrypt_at_rest: false                # if true, XChaCha20 with key from $VOICE_AGENT_RECORDER_KEY
    pause_indicator_path: ~/.voice_agent_recording_active   # touch file the UI can watch
```

### 15.6 Privacy & UX

A continuously-recording agent is a surveillance device. Treat the trust boundary seriously:

- **Off by default.** Enabling requires a config change (`recorder.enabled: true`) — never a runtime CLI flag that a casual launch could trip.
- **Indicator file** (`pause_indicator_path`) is touched while recording is active; any UX layer (status bar, web UI, blinking LED via GPIO) can watch it. The `local-command-caveat` analog: the user must always be able to *see* that they are being recorded.
- **Hard pause hotkey** — bind a global keypress to `recorder.pause()`. Pause must be instant (current segment flushed within ~100 ms) and the indicator must clear immediately.
- **Per-session "private mode"** — some sessions should never be recorded (sensitive conversations, medical, etc.). Provide a `--private` CLI flag and a runtime toggle that hard-disables both write paths for the rest of the session.
- **Encryption at rest** (optional but recommended): wrap each segment in XChaCha20-Poly1305 with a key derived from a user-supplied passphrase. Without the key, the recordings are unreadable. Adds <1 % CPU.
- **Auto-mute outbound on third parties**: if the transport layer detects a remote participant who has not consented (e.g. a phone call passing through), the recorder should refuse to write or mark the segment with a warning header. This is jurisdiction-sensitive; do not assume two-party consent is legal where you are.
- **Vision recording is more sensitive than audio.** Default `recorder.video.enabled: false` even when audio recording is on; require an explicit second opt-in for camera capture.

### 15.7 Implementation Notes

- **Encoder choice**: use **NVENC** on the RTX 4070 for video. Hardware-encoded H.264 at 480p15 costs ~1–3 % GPU and adds **no measurable latency** to the rest of the stack. CPU-encoded x264 would compete with the LLM/STT for cycles — avoid.
- **Process model**: run the recorder in its **own asyncio task** with a bounded queue per topic (~2 seconds of buffer). On overflow, drop oldest frames and log a warning — never block the audio/video producers, which are real-time.
- **Crash safety**: write segments to `*.partial.{ext}` and rename atomically on `rotate()`. If the process dies mid-segment, you get a `.partial` file you can repair with `ffmpeg -i bad.partial.mp4 -c copy good.mp4` (recovers everything up to the last keyframe).
- **Disk full**: pre-flight check at `setup()` and on each `rotate()` — if free space < 2× the segment size estimate, refuse to rotate and emit a `recorder.disk_low` event the UI can surface.
- **Indexing for review**: the transcript JSONL is the index. For non-trivial archives (>100 days), build an **SQLite FTS5** table over it for instant text search. ~10 lines of code; updates incrementally as new lines are appended.
- **Review tool**: not in scope for this plan — but the JSONL + segmented files are designed so a tiny CLI (`voice_agent review --since="last tuesday" --grep="rust"`) or a 100-line FastAPI scrubber UI is a weekend project.

### 15.8 Hardware & Latency Impact

| Concern | Cost on RTX 4070 + 32 GB |
|---|---|
| GPU encode (H.264 NVENC, 480p15) | 1–3 % SM utilization, **~0 GB VRAM** (NVENC is a separate ASIC) |
| CPU encode (Opus audio) | <2 % single core |
| Disk write (audio + video, default settings) | ~250 KB/s sustained — trivial on any modern drive |
| RAM (per-topic buffer + ffmpeg/PyAV state) | ~100–200 MB |
| Latency added to perceptual chain | **0 ms** — recorder is parallel, behind a bounded queue, blocks nothing |
| Storage (default config) | ~2 GB per 8-hour active day; 30-day retention ≈ 60 GB |

The recorder is the cheapest module in the stack. The hard parts are the privacy posture and segment-rotation correctness, not the bytes.

### 15.9 Where It Slots In

- **Phase**: add to **Phase 3** (Memory upgrade) or **Phase 8** (Tooling, observability) — not a blocker for the conversational loop. Implementing it after the event bus exists (Phase 2) is much easier than retrofitting it on top of the current sync loop.
- **Subscribes to**: `audio.frame`, `video.frame`, `transcript`, `assistant.text`, `emotion.utterance`, `vlm.scene`.
- **Publishes**: `recorder.disk_low`, `recorder.rotated` (so the UI can show "now recording to segment X").
- **Composes with the transport**: a remote-source transport (phone via aiortc) feeds the recorder the same way a local mic does. The recorder does not know or care where frames came from.

---

## 16. Adoption Decisions (May 2026)

After reviewing §1–§15 and the §10 "try Pipecat first" recommendation, the following decisions are committed for v1. This section is the **current truth**; earlier sections retain their reasoning value but are partially superseded as noted.

### 16.1 Substrate: in-house custom orchestration (Pipecat removed)

> **History.** This section originally adopted **Pipecat** as the substrate. That decision was reversed; Pipecat was removed from `pyproject.toml`, the adapter under `voice_agent/pipecat_adapter/` was deleted, and the `pipecat-serve` CLI was dropped. The summary below describes what was kept from the §1–§15 design space *given the reversal*.

**Substrate**: the `HybridVoiceAgent` in `voice_agent/agent.py` — a custom sync streaming loop with an internal `_LoopThread` async bridge for providers, the Rust `AudioBuffer` for low-latency I/O, and `SentenceBuffer` for sentence-aware TTS streaming. This is the verified path. The independent event-bus design in §2 / §4 is also **not built**; the agent uses direct in-process calls between provider modules with a thin registry (`voice_agent/registry.py`).

**Why Pipecat was rejected** (the §16.10 risks, in retrospect):
- The chosen `FastAPIWebsocketTransport` is single-user, LAN-only — same constraint as the in-house path, with extra abstraction tax.
- For local single-user mic+speakers, Pipecat's transport story (WebRTC / LiveKit / Daily) buys nothing the Rust audio path doesn't already give us.
- Latency: extra `Frame` routing hops between mic and LLM token vs. the direct in-house pipeline.
- Pipecat's `Frame` model would have fought the domain (turn events carrying emotion + `visual.scene` metadata) — exactly the §16.10 risk that was supposed to gate adoption.
- Active version churn — would have created a maintenance tax for no offsetting benefit at our deployment scope.

**Revisit substrate choice if** any of these become real drivers:
- Browser/web UI replaces local mic (Pipecat's `FastAPIWebsocketTransport` becomes an *advantage*, not a tax).
- Want to plug in a Pipecat-native streaming TTS (Cartesia, ElevenLabs streaming) where the in-house path needs a custom adapter.
- Multi-user shared session (LiveKit / Daily transports become the cheap path).

**Surviving from §1–§15** (still relevant):
- §3 module Protocol specs — define provider contracts the in-house registry uses.
- §3.6 graph, §3.7 emotion, §3.8 vision, §15 recorder — implemented as registry-loaded providers per the contracts here.
- §6 framework comparison, §12 hardware budget, §13 multilingual, §14 audit — unchanged.

**Active design** (replaces what would have been "Superseded by Pipecat"):
- §2 architecture diagram and §4 plugin/registry are the design-space versions of what's actually built in `voice_agent/registry.py` and `voice_agent/agent.py`. Read them as design context, not literal architecture — the in-house path uses sync streaming with an async bridge, not a full async event bus.
- `EVENT_BUS_ADDENDUM.md` — the bus / cancellation / error-policy spec it sketched is implicit in `HybridVoiceAgent`; treat it as a paper design that informs the orchestration but isn't a separate component.

### 16.2 Vision in v1: MediaPipe + VLM

Both pipelines from §3.8 ship in v1:
- **MediaPipe specialist** at 10 Hz → continuous structured `visual.frame` events.
- **VLM** (Qwen2.5-VL 3B Q4) on keyframes triggered by `utterance` events → rich `visual.scene` description, off the critical path of the current turn (per §12.5.4).

VLM is **load-on-keyframe** (per §12.5.3), not resident, to stay within VRAM (§16.3).

### 16.3 LLM: dual-backend RoutingLLM (local + DeepSeek)

`RoutingLLMService` (custom Pipecat service) wraps two backends:
- **Local**: existing Ollama. Daily-driver default.
- **Remote**: DeepSeek (`api.deepseek.com/v1`, OpenAI-compatible) via Pipecat's `OpenAILLMService`.

**Routing heuristic for v1:**
- Latency-bound turns (short, conversational, voice-only) → local.
- "Think hard" / long-context / vision-keyframe-fed turns → DeepSeek.
- Network-down or API-key-missing → automatic fallback to local (§3.4).

**VRAM implication — read carefully** (re §12.2 Scenario A): with local LLM **resident** (~5.5 GB Llama 8B Q4) **plus** keyframe-loaded VLM (~2.5 GB) **plus** STT/TTS/emotion/CUDA-context, total is **~10.5 GB at the 11 GB ceiling**. Mitigations from §12.5:
- Set `OLLAMA_KEEP_ALIVE=30s` (not the default `5m`): unloads the local model after idle, reclaiming ~5.5 GB during DeepSeek-heavy stretches.
- Pass per-request `keep_alive: 0` on the final turn before idle to fully unload.
- VLM stays load-on-keyframe (§12.5.3 default) — never resident.
- Fallback model if both must coexist with VLM warm: drop local to **Phi-3.5 mini Q4** (~3.0 GB) — saves ~2.5 GB, still useful as a low-latency local option.

The §12.5.1 startup preflight check is mandatory for this configuration.

### 16.4 Recording in v1 — Phase 2

§15 recorder ships in v1 as a Pipecat sink service. Defaults from §15.5: Opus + H.264 480p15 + JSONL transcript, 5-minute segments, opt-in via `recorder.enabled: true`. Privacy-floor (§15.6) — off by default, indicator file, hard pause hotkey, vision-recording requires its own second opt-in — enforced from day one.

Encryption-at-rest is **opt-in** for v1 (`VOICE_AGENT_RECORDER_KEY`); the privacy-floor is the harder of the two protections to undo, so it ships first.

### 16.5 Multi-user: deferred (single-user v1)

Single-user, single-persona for v1. No diarization. The graph schema does not include `Person` nodes (one implicit user). Diarization + multi-user is a post-v1 expansion; revisit when needed.

### 16.6 Phone transport: FastAPIWebsocketTransport

Pipecat's `FastAPIWebsocketTransport` (browser-as-client, single LAN) is the v1 transport. No LiveKit server, no Daily.co, no STUN/TURN. Phone opens `http://<pc-lan-ip>:8080`, grants mic + camera, browser establishes WebSocket. Browser-side `getUserMedia({echoCancellation: true, noiseSuppression: true, autoGainControl: true})` handles AEC for the v1 deployment.

§11 main plan is mostly superseded. What remains relevant:
- §11.5 gotchas (echo, jitter, Wi-Fi quality, codec choice, power/heat) — still apply.
- §11.7 transport contract + capability matrix — replaced by Pipecat's `BaseTransport`; the matrix remains useful documentation when picking adapters.

LiveKit is the upgrade path if multi-user, external-access, or native-app phone clients are ever required — keep business logic transport-agnostic.

### 16.7 AEC: browser-side only in v1; server-side deferred

V1 AEC = browser's `getUserMedia({echoCancellation: true})` only. The Python-side post-TTS cooldown (`_tts_resume_time` / `post_tts_cooldown`) was removed once browser AEC was confirmed effective on the deployment surface — see `AGENT_INTERNALS.md` §12. Server-side AEC (Pipecat's `KrispAudioProcessor` or a `webrtc-audio-processing` adapter) is deferred — added only if browser-side AEC proves insufficient in real use, especially for open-speaker setups or non-browser transports. The placement spec lives in `EVENT_BUS_ADDENDUM.md` §1 (kept) for that future work.

### 16.8 Resolved defaults (from EVENT_BUS_ADDENDUM §6)

| # | Decision | Choice |
|---|---|---|
| 1 | Substrate | **Pipecat** |
| 2 | Recording in v1 | **Yes** — Phase 2 |
| 3 | Vision in v1 | **Yes** — MediaPipe + VLM |
| 4 | Multi-user | **No** — single-user v1 |
| 5 | AEC enabled by default | **Browser-side only**; server-side opt-in, deferred |
| 6 | LLM hard-failure UX | Speak fallback line (`llm.fallback_message`, configurable) |
| 7 | Interrupted-turn memory | Keep partial assistant text, flag `interrupted=True` |
| 8 | Recorder encryption-at-rest | Opt-in via `VOICE_AGENT_RECORDER_KEY` |

### 16.9 Revised Phase Plan

Replaces §5 Phase 0 through Phase 8.

**Phase 0 — Hygiene (1 day).** Delete root `main.py` / `mainv2.py` / `lib.rs`. Pin Python 3.11, adopt `uv` + `pyproject.toml`, lock dependencies. Minimal pytest scaffold + a CI smoke test that boots the agent without audio I/O.

**Phase 1 — Pipecat adoption (1 week).**
- **Spike (2 days)**: wire existing Silero VAD + faster-whisper + Coqui + Ollama as Pipecat services. Validate `Frame` model fits (turn events with emotion + visual.scene attached). Decision gate — abandon Pipecat if it fights the domain.
- Lay out `voice_agent/services/{vad,stt,tts,llm}/` — each builtin engine = one Pipecat service.
- Wrap the existing Rust `AudioBuffer` as a Pipecat `BaseInputTransport` for local mic.
- Add `FastAPIWebsocketTransport` for phone-as-client.
- Delete `FastHttpClient` from the Rust crate (superseded by `httpx.AsyncClient` inside Pipecat services).
- Outcome: feature parity with current `agent.py`, on Pipecat.

**Phase 2 — Memory + Recording (1 week, parallelizable).**
- `MemoryService`: SQLite + LanceDB (or Chroma). Persistent transcripts, semantic recall.
- `RecorderService` per §15: Pipecat sink, opt-in, segmented Opus + H.264 + JSONL.
- Outcome: agent remembers across restarts; sessions are archivable.

**Phase 3 — Streaming TTS + RoutingLLM (1 week).**
- Streaming Pipecat services: `OpenAILLMService` for DeepSeek, refactored Ollama service (streaming), Piper TTS streaming chunk-by-chunk.
- `RoutingLLMService` per §16.3 with the latency/think-hard/network-down heuristic.
- Re-tune barge-in via Pipecat's interruption handling.
- Outcome: target ~700–900 ms first-audio (per §12.4).

**Phase 4 — Graph (~2 weeks).**
- `GraphService`: Kùzu + LLM-prompted entity/relation extraction (start cheap; revisit GLiNER/REBEL only if eval shows poor quality).
- 30-dialogue eval harness; A/B with-graph vs without. Don't ship if it's not better.

**Phase 5 — Voice emotion (3–5 days).**
- `EmotionService`: wav2vec2-emotion. Non-blocking per §12.5.4 — publishes events + `latest()` accessor; `Brain` never awaits emotion.
- A/B emotion-prompted vs not-prompted.

**Phase 6 — Vision (~3 weeks).**
- `VisionService`: MediaPipe at 10 Hz, separate process, IPC via shared memory.
- `VLMSceneService`: Qwen2.5-VL 3B Q4, keyframe-loaded on `utterance`, unloaded after.
- Privacy: explicit `vision.enabled` flag + on-screen indicator + raw frames never written to disk by default (§3.8).

**Phase 7 — Tooling, web search, observability (1 week).**
- Tool-calling on `RoutingLLMService` (DeepSeek + Ollama both support it).
- `web_search` tool: Brave + SearxNG fallback, race two providers with rate-limit awareness (§5 Phase 8 main plan still applies).
- OTel spans on every service; correlation IDs from Pipecat's `Frame.id`.
- `voice_agent diagnose` CLI: list services, run a 10-second self-test, print per-stage latencies.

**Total: ~7–10 weeks**, with vision (3 weeks) and graph (2 weeks) dominating the budget.

### 16.10 Risks specific to the Pipecat path

- **`Frame` model fit.** If Pipecat's frame types don't accommodate domain events cleanly, you'll either subclass extensively or fight the abstraction. The Phase 1 spike is the gate; abandon Pipecat early if friction exceeds ~1 week of refactor budget.
- **Pipecat version churn.** Active project, breaking changes possible. Pin a version in `pyproject.toml`; budget ~1 day per major upgrade.
- **VRAM ceiling under §16.3.** Local LLM + VLM warm together is at 10.5 GB / 11 GB. Test the Ollama keep-alive policy under realistic load before declaring vision-in-v1 stable. Have the Phi-3.5 mini fallback configured.
- **`FastAPIWebsocketTransport` limitations.** Single-user, LAN-only. Avoid coupling business logic to the transport so the LiveKit upgrade stays a swap, not a rewrite.
- **Vision VLM eval gap.** §3.8 has no eval harness analogous to the §16.9 Phase 4 graph eval. Decide on a sanity-check protocol before Phase 6 ships, otherwise you'll be guessing whether VLM context helps responses.
- **No multi-user diarization means voice emotion can be confused** in shared spaces (background speaker emotion attributed to the user). Document this caveat; revisit when multi-user is added.
