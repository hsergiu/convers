# Similar Projects — Landscape Audit

> Written 2026-05-02. Surveys open-source projects that overlap with **`convers`** as it will look after `MODULARIZATION_PLAN.md` is fully implemented (in-house orchestration via `HybridVoiceAgent`, plug-n-play VAD/STT/TTS/LLM/memory/graph/emotion/vision, local-first with optional remote LLM routing, RO+EN multilingual).
>
> **Pipecat reversal.** The original plan adopted Pipecat as the substrate; that decision was reversed (see `MODULARIZATION_PLAN.md` §16.1). Pipecat appears below as a *similar project* and *candidate substrate*, not as the chosen one. Comparisons that claim "convers is on Pipecat" or "Pipecat substrate" reflect the path-not-taken — the verified substrate is the in-house `HybridVoiceAgent`.
>
> **Honesty notes:** GitHub stars / forks / last-commit dates were pulled from the GitHub API on the date above. License claims for repos that GitHub auto-detects as `NOASSERTION` (TEN, NeonCore, VoxClaw, MacBot, RealtimeVoiceChat) are flagged — verify before reusing code. The OpenClaw star count is anomalously high (see §3.1 caveat); take it as raw data rather than as social proof.

---

## 1. TL;DR — where `convers` slots in

| `convers` claim | Closest existing project | What `convers` adds on top |
|---|---|---|
| In-house streaming voice loop (VAD→STT→LLM→TTS, Rust audio I/O) | **Pipecat**, **LiveKit Agents** | Local-first defaults, Romanian, graph memory, vision + emotion; lighter substrate than Pipecat |
| Modular plug-n-play via Python entry points | **OVOS** (`ovos-plugin-manager`) | LLM-driven dialogue rather than intent matching; vision/emotion |
| Voice + vision + memory in one agent | **TEN Framework** (architecturally) | Stays Python, lighter, adds Kùzu graph as *memory* (TEN uses "graph" for *wiring*) |
| Cascaded local VAD→STT→LLM→TTS | **HuggingFace `speech-to-speech`**, **MacBot**, **RealtimeVoiceChat** | Modular registry, persistent + graph memory, recording, phone-as-sensor, emotion |
| RO + EN multilingual | **Rhasspy 3** (in spirit, archived) | LLM-driven, alive, Pipecat-based |
| Phone-as-sensor (browser-as-client over WS) | **Purple-Horizons/openclaw-voice** | Owns the full agent stack — not just the front-end shim |
| End-to-end speech alternative | **Moshi**, **Ultravox** | Different paradigm; convers can adopt them as a future drop-in module rather than a competitor |
| Smart-speaker / hardware satellite | **Willow**, **Open Interpreter 01** | Software-only, no hardware lock-in |

The two reference points to read most carefully:

- **Pipecat** — the closest peer in the Python voice-agent space and the substrate `convers` evaluated then rejected (see §16.1 reversal). `convers` is best described as *"a lighter, in-house alternative to Pipecat with opinionated local-first defaults, Romanian-aware, plus graph memory + emotion + vision modules + recording, behind an entry-point plugin registry."* Revisit Pipecat if you ever need its WebRTC / multi-user / streaming-cloud-TTS integrations.
- **OVOS / OpenVoiceOS** — the closest existing **plug-n-play-via-entry-points** voice stack in Python. Steal patterns from its plugin-manager. The major difference is OVOS is intent-driven (utterance → match skill); `convers` is LLM-conversation-driven with vision/memory bolted on.

---

## 2. Headline metrics (verified 2026-05-02 via the GitHub API)

| Project | Stars | Forks | License | Lang | Last meaningful commit | Maturity |
|---|---:|---:|---|---|---|---|
| pipecat-ai/pipecat | 11,668 | 1,988 | BSD-2-Clause | Python | 2026-05-02 | Very active (Daily.co) |
| livekit/agents | 10,302 | 3,084 | Apache-2.0 | Python | 2026-05-02 | Very active (LiveKit) |
| TEN-framework/ten-framework | 10,461 | 1,260 | NOASSERTION ⚠ | Python+ | 2026-04-30 | Very active |
| vocodedev/vocode-core | 3,734 | 652 | MIT | Python | 2024-11-15 | Stalled ~17 mo (maintainer hand-off open) |
| huggingface/speech-to-speech | 4,703 | 552 | Apache-2.0 | Python | 2026-05-01 | Active reference repo |
| openclaw/openclaw | 367,404 ⚠ | 75,551 | MIT | TypeScript | 2026-05-02 | Very active — star count anomaly, see §3.1 |
| Purple-Horizons/openclaw-voice | 106 | 22 | MIT | Python | 2026-02-01 | Early-stage |
| malpern/VoxClaw | 176 | 16 | none ⚠ | Swift | 2026-05-01 | Active hobby |
| sachaabot/openclaw-voice-agent | 6 | 4 | MIT | Python | 2026-02-17 | Toy / device-specific |
| HeyWillow/willow (was toverainc/willow) | 3,025 | 118 | Apache-2.0 | C | 2026-02-13 | Slow trickle |
| rhasspy/rhasspy3 | 380 | 36 | MIT | Python | 2023-04-21 | **Archived** |
| OpenVoiceOS/ovos-core | 270 | 28 | Apache-2.0 | Python | 2026-04-22 | Active |
| NeonGeckoCom/NeonCore | 197 | 67 | NOASSERTION ⚠ | Python | 2026-04-17 | Active |
| MycroftAI/mycroft-core | 6,624 | 1,298 | Apache-2.0 | Python | 2024-09-08 | **Archived** |
| leon-ai/leon | 17,205 | 1,440 | MIT | TypeScript | 2026-05-02 | Active (2.0 dev preview) |
| kyutai-labs/moshi | 10,111 | 944 | Apache-2.0 | Python | 2026-04-28 | Active research |
| fixie-ai/ultravox | 4,409 | 371 | MIT | Python | 2025-12-12 | Slowing (commercial focus) |
| SesameAILabs/csm | 14,609 | 1,475 | Apache-2.0 | Python | 2025-05-27 | OSS repo stalled |
| OpenInterpreter/01 | 5,111 | 530 | AGPL-3.0 ⚠ | Python | 2024-11-01 | **Stalled ~6 mo** |
| lukifer23/MacBot | 5 | 0 | none ⚠ | Python | 2025-10-06 | Solo, early |
| ufal/whisper_streaming | 3,609 | 411 | MIT | Python | 2025-11-12 | Active; superseded by SimulStreaming |
| KoljaB/RealtimeVoiceChat | 3,635 | 421 | none ⚠ | Python | 2025-07-11 | Author stepped back |

⚠ = read the LICENSE file before reuse; GitHub couldn't auto-detect a recognised SPDX license, or the repo carries a copyleft / restrictive license you should know about.

---

## 3. Per-project deep dives

### 3.1 OpenClaw (`openclaw/openclaw`) — the elephant in the room

**What it is.** Per its own `package.json`, a *"multi-channel AI gateway with extensible messaging integrations."* It's a self-hosted personal AI assistant that lives in your existing chat channels (WhatsApp, Telegram, Slack, Discord, iMessage, BlueBubbles, IRC, Teams, Matrix, Feishu, LINE, Mattermost, Nextcloud Talk, Nostr, Synology Chat, Tlon, Twitch, Zalo, WeChat, QQ, WebChat). Optional "Canvas" UI. Voice exists ("can speak and listen on macOS/iOS/Android"), but is *not* the centre of gravity — it's the chat gateway.

**Architecture.** Node.js gateway (Node 24 / 22.14+, pnpm workspaces) + per-channel adapters + per-agent isolated workspaces + skills loaded as TypeScript extensions from `extensions/*` and a managed registry called *ClawHub*. Sandboxes available via Docker / SSH / OpenShell.

**Modularity.** Plugin/skill SDK in TypeScript, discovered by the gateway. A different paradigm from Python entry points but conceptually similar: third-party packages add behaviour without touching core.

**Voice satellites built on top:**
- **`Purple-Horizons/openclaw-voice`** — browser-based voice front-end. faster-whisper STT + ElevenLabs TTS + Silero VAD + sentence-streamed responses + continuous mode, Python/FastAPI + WebSocket. Hands off to OpenClaw / OpenAI / Claude. **Same browser-as-client / WebSocket transport pattern `convers` is committing to.**
- **`malpern/VoxClaw`** — macOS menu-bar + iOS app that gives an agent a *spoken voice output*. Apple TTS / OpenAI TTS / ElevenLabs with teleprompter highlighting. No STT, no agent — just a remote speaker.
- **`sachaabot/openclaw-voice-agent`** — wake-word voice front-end pinned to the PamirAI Distiller (Pi CM5) device. Picovoice Porcupine + Whisper API + TTS, forwards to OpenClaw.

**Star-count caveat.** GitHub's API returns **367k stars / 75k forks** for the core `openclaw/openclaw` repo, created 2025-11-24. Those numbers put it numerically near the largest repos on GitHub within ~5 months, which is far outside any normal organic growth curve. The repo is real and pushed-to today, but treat the star number as raw data — not as a quality signal — until the source of the spike is clearer (likely promotional bot / star-farming).

**How it overlaps with `convers`.**
- *Vision*: both are "your own personal AI assistant, self-hosted, privacy-conscious."
- *Stack*: orthogonal. OpenClaw is TS/Node and lives in chat channels; `convers` is Python and lives in real-time voice/video. If a `convers` user wanted Slack/WhatsApp routing, OpenClaw would be the chat-gateway tier *above* `convers`, not a competitor at the same layer.

**How it differs.**
- *Layer*: OpenClaw = control plane in chat apps. `convers` = perceptual pipeline (audio in → LLM → audio out, plus vision + emotion + memory).
- *Modality*: OpenClaw is text-first with voice satellites bolted on (the openclaw-voice projects are thin shims). `convers` is voice-first with vision/emotion as first-class modules.
- *Memory*: OpenClaw has session memory and skills; no graph memory advertised. `convers` ships Kùzu entity/relation graph memory.
- *Real-time loop*: OpenClaw is request/response over chat protocols. `convers` is full-duplex turn-taking with streaming TTS and barge-in.

**Closest related repo to `convers` from the OpenClaw constellation:** `Purple-Horizons/openclaw-voice` — it's effectively the front-end-only version of the phone-as-sensor flow `convers` is building. `convers`'s value beyond it is owning the full agent stack (memory/vision/emotion/recording) instead of delegating to a remote AI.

### 3.2 Pipecat (`pipecat-ai/pipecat`) — the substrate

**What it is.** Daily.co's Python framework for real-time voice and multimodal agents. Frame-pipeline architecture (producer → processors → consumer) on asyncio; transports are first-class (WebSocket, WebRTC/Daily, LiveKit, SIP, Twilio, Vonage, Telnyx, WhatsApp); 19+ STT, 30+ TTS, 15+ LLM integrations; built-in VAD (Silero, Krisp, RNNoise); speech-to-speech via OpenAI Realtime / Gemini Live / Grok Voice. Sub-projects: Pipecat Flows (structured dialogues), Pipecat Subagents (multi-agent).

**Modularity.** Pluggable processors and services as pip extras (`pipecat-ai[deepgram,openai,cartesia,...]`). Highly plug-and-play, but plugins are import-time-registered rather than discovered via Python entry points.

**Memory / graph.** None native — bring your own (mem0, LangChain memory).

**Multilingual.** Inherits whatever the chosen STT/TTS/LLM supports — no Romanian-specific story.

**Overlap with `convers`.** Direct architectural peer. `convers` was originally planned to *be* a Pipecat application (the architecture diagrams in §16 of `MODULARIZATION_PLAN.md` were Pipecat pipelines), but that decision was reversed (§16.1). Both target the same problem space: real-time, modular, mix-and-match voice agents.

**Difference.** `convers` chose to stay independent:
- In-house `HybridVoiceAgent` orchestration with the Rust `AudioBuffer` for low-latency local audio — no `Frame` abstraction tax.
- Opinionated local-first defaults (Ollama + faster-whisper + Coqui/Piper) shipping by default.
- Romanian/EN bias (multilingual STT, RO Piper voice, multilingual LLM choice with sensible defaults).
- A **Python entry-point registry** for swapping providers (Pipecat registers plugins at import time).
- Graph memory, emotion, vision, recording as **first-class modules**, not bring-your-own.

### 3.3 LiveKit Agents (`livekit/agents`) — the WebRTC alternative

**What it is.** LiveKit's framework for agents that join LiveKit rooms as participants. Strong WebRTC story, telephony/SIP, semantic turn detection, MCP support, built-in test framework.

**Modularity.** Plugin packages per provider (`livekit-plugins-openai`, etc.). Modular, but tightly coupled to LiveKit's room/transport model.

**Overlap with `convers`.** Same shape as Pipecat (Python framework, mix-and-match STT/LLM/TTS, voice + video + data). Both are valid substrates for what `convers` is doing.

**Difference.** LiveKit Agents is **WebRTC + room-centric**; `convers` (per §16.6 of the plan) is **phone-as-sensor + FastAPI WebSocket + local-first**. LiveKit shines for production multi-user / external-access deployments; `convers`'s v1 commitment to FastAPI WS keeps it simple at the cost of LiveKit's polish. The plan explicitly names LiveKit as the upgrade path if multi-user / external-access ever becomes a requirement (§16.6).

### 3.4 TEN Framework (`TEN-framework/ten-framework`) — the modularity philosophy match

**What it is.** Multi-language ("Real-Time Multimodal") agent framework for voice + video, with a graph-based extension model. You define a JSON graph that wires "extensions" (nodes) which can be Python / C++ / Go / Rust. Lineage from Agora's RTE.

**Modularity.** Native plug-n-play: extensions are discovered, registered, and connected via graph definitions. **Conceptually the closest match to what `convers` wants**, but heavier.

**Overlap with `convers`.** Voice + video + multimodal in one framework, modular by design.

**Difference.** TEN is a much heavier framework (multi-language toolchain, JSON graph files), and its "graph" is the *pipeline wiring*. `convers` stays Python-only with entry points, and treats "graph" as **memory** (Kùzu entities/relations) rather than wiring. License is `NOASSERTION` per the API — read it carefully before commercial reuse.

### 3.5 Vocode (`vocodedev/vocode-core`) — the granddaddy that stalled

**What it is.** The 2023 reference implementation for "modular voice-LLM agent." Pluggable transcribers, agents, synthesizers; phone calls (Twilio/Vonage), Zoom, web. Pioneered the abstraction `convers` (and Pipecat, and LiveKit Agents) all inherit.

**Modularity.** Class-hierarchy plug-ins (subclass `BaseAgent`, `BaseSynthesizer`). Not entry-point-based.

**Maturity.** OSS repo's last commit is **2024-11-15** — ~17 months idle. The README says: *"We're actively looking for community maintainers."* The company shifted focus to a hosted product.

**Overlap with `convers`.** Vocode is what every modular voice agent looks back at. Its abstractions (transcriber/agent/synthesizer with streaming events) shaped the conventions `convers` will use.

**Difference.** Vocode's OSS is essentially in maintenance mode; `convers` is fresher and adds graph memory + emotion + vision on top of an in-house orchestration loop.

### 3.6 HuggingFace `speech-to-speech` — the cascaded reference

**What it is.** Reference cascaded VAD → STT → LM → TTS pipeline using open Transformers-Hub models (Silero VAD v5, Whisper / Lightning-Whisper-MLX / Parakeet-TDT / Paraformer, HF LLMs / mlx-lm / OpenAI, MeloTTS / ChatTTS / Pocket-TTS / Kokoro-82M).

**Modularity.** "Modular" by configuration — swap a class via CLI flag. Not a plugin system.

**Languages.** EN / FR / ES / ZH / JP / KR via single-language enforcement or auto-detect.

**Overlap with `convers`.** Same recipe, similar models. A baseline architectural reference.

**Difference.** This is the *demo* version. `convers` is the *production* version: persistent + graph memory, vision, emotion, recording, modular registration, in-house streaming orchestration.

### 3.7 OVOS / OpenVoiceOS (`OpenVoiceOS/ovos-core`) — closest plug-n-play prior art

**What it is.** Active community fork of Mycroft. A constellation of pip-installable plugins: skills, STT, TTS, wake-word, audio engines, GUI. Long-running message bus + skills service.

**Modularity.** **Genuine plug-n-play via Python entry points.** `ovos-plugin-manager` discovers STT/TTS/wake-word plugins by entry-point group exactly the way `convers`'s registry will.

**Overlap with `convers`.** **The closest existing implementation of the registry pattern `convers` wants.** Steal patterns from `ovos-plugin-manager` for plugin discovery, config, fallback chains.

**Difference.** OVOS is **intent-driven** (utterance → match skill → execute). `convers` is **LLM-conversation-driven** (utterance → LLM with memory/vision/emotion/persona context → free-form reply). OVOS has no graph memory, no vision, no emotion. Multilingual is strong (community-supported, including Romanian with varying quality).

Sister projects in the same lineage — **MycroftAI/mycroft-core** is archived; **NeonGeckoCom/NeonCore** is the parallel fork extending Mycroft with multi-user features and Docker deployment, still active.

### 3.8 Rhasspy 3 (`rhasspy/rhasspy3`) — philosophically aligned, archived

**What it is.** Toolkit for building voice assistants in many languages, organized by *domain* (mic / wake / vad / asr / intent / handle / tts / snd / event / satellite). Strong selling point: 60+ languages historically.

**Modularity.** Domain-based — programs/services interchangeable per domain via subprocess pipelines.

**Maturity.** **Archived per the GitHub API.** Last commit 2023-04-21. Author Michael Hansen migrated to the **Wyoming protocol** + Home Assistant Voice work.

**Overlap with `convers`.** Architecturally philosophically aligned (modular per stage, multilingual, local-first). The Wyoming protocol that descended from Rhasspy is now the lingua franca of HA Voice.

**Difference.** Rhasspy is intent-driven, archived, and sub-process-glued. `convers` is LLM-driven, alive, and in-process-async-glued. Cite as inspiration, not a competitor.

### 3.9 Home Assistant "Year of the Voice" — adjacent ecosystem

Not a single repo: the `assist_pipeline` component in `home-assistant/core` + the **Wyoming protocol** + `wyoming-satellite` + the HA Voice Preview Edition hardware. Voice-only, intent-driven for HA control. **If `convers` ever wants to be a HA backend, Wyoming is the protocol to speak.** Otherwise position `convers` as *"what HA Voice would be if it were LLM-driven and had memory + vision."*

### 3.10 Willow (`HeyWillow/willow`, formerly `toverainc/willow`)

**What it is.** ESP32 hardware satellite + self-hostable inference server. Smart-speaker replacement, integrates with Home Assistant. Local-first by design. Slow trickle of commits.

**Overlap.** Local-first / privacy values.

**Difference.** Willow is hardware + server for "smart speaker replacement"; `convers` is pure software, runs anywhere Python + (optionally) a CUDA GPU runs. Different layer of the stack.

### 3.11 Leon (`leon-ai/leon`)

**What it is.** Privacy-conscious open-source personal assistant by Louis Grenier. Mostly Node/TS with a Python TCP bridge for ML. Currently doing a "2.0 Developer Preview" agentic refactor.

**Overlap.** Privacy-first personal assistant vibe.

**Difference.** Different stack (Node-centric), different abstraction (skills, not LLM-driven dialogue with memory graph). Not a direct architectural competitor.

### 3.12 Open Interpreter "01" (`OpenInterpreter/01`)

**What it is.** Open-source voice device platform — desktop + mobile + ESP32 — wrapping Open Interpreter (the code-execution agent) with a voice front-end.

**Overlap.** Most aligned *vision* (open-source AI device with voice).

**Difference.** **AGPL-3.0** (matters for redistribution). **Stalled ~6 mo** (last commit 2024-11). Bets the farm on Open Interpreter's code-exec pattern; `convers` is more general and explicitly avoids AGPL.

### 3.13 MacBot (`lukifer23/MacBot`)

**What it is.** Solo-dev macOS-focused offline voice assistant. VAD + Whisper Large v3 STT (Metal) + llama.cpp LLM + Piper TTS, WebSocket dashboard, Docker orchestration, JWT auth, ChromaDB RAG.

**Overlap.** **Closest small-scale parallel project.** Same VAD + Whisper + LLM + Piper recipe, same Mac/desktop mindset, ChromaDB instead of LanceDB+Kùzu.

**Difference.** No vision, no emotion, no plugin registry. Convers's incremental value: the modular plug-n-play layer + graph memory + vision/emotion. Useful as a sanity check that the cascaded recipe works end-to-end in 2025 hands. Caveat: no LICENSE file declared.

### 3.14 KoljaB / RealtimeVoiceChat + RealtimeSTT — the streaming-Whisper lineage

**What they are.** A self-contained "talk to an LLM with streaming voice" stack: browser → WebSocket → `RealtimeSTT` (Whisper, VAD, wake-word) → Ollama/OpenAI → `RealtimeTTS` → audio back. RealtimeSTT is the cleanest open implementation of "low-latency Whisper with VAD and wake-word."

**Overlap.** Same single-user / local-first / browser-as-client recipe `convers` uses; the same streaming-Whisper lineage `convers`'s STT module will sit on.

**Difference.** Maintenance-mode (author stepped back); no license declared on RealtimeVoiceChat. `convers` adds emotion / vision / graph memory + a modular registry on top.

### 3.15 Speech-foundation models — `Moshi`, `Ultravox`, `Sesame CSM-1B`

These are **models, not frameworks**, but they're worth knowing about because they could each replace a stage of `convers`'s pipeline:

- **Moshi** (kyutai-labs/moshi) — full-duplex spoken-dialogue model, ~200 ms latency on an L4. Replaces STT + LLM + TTS in one model. Apache-2.0. EN-primary.
- **Ultravox** (fixie-ai/ultravox) — multimodal LLM (audio + text → text) that skips ASR by projecting audio directly into the LLM's embedding space. MIT code, weights restricted by base-model license. Slowing OSS cadence.
- **Sesame CSM-1B** (SesameAILabs/csm) — *speech generation* (TTS) model conditioned on prior turns, using a Llama backbone + Mimi codec. Apache-2.0, OSS repo stalled (now integrated into HF Transformers natively).

**Overlap.** None directly — these aren't competitors; they're potential future modules.

**Position.** *"What `convers` would swap into the LLM (Moshi, Ultravox) or TTS (Sesame) slot once end-to-end speech models displace cascaded pipelines."* Today, cascaded is still better for steerable, emotion/persona/multilingual systems — which is exactly `convers`'s zone.

### 3.16 OpenAI Realtime API — the cloud reference

Closed-source, hosted, end-to-end speech-in/speech-out with broad multilingual support. **Not a competitor** — it's the cloud reference for "what state-of-the-art voice agents feel like." Most of the frameworks above (Pipecat, LiveKit Agents, 01) include OpenAI Realtime as one of the LLM/Realtime backends. `convers`'s positioning vs. it: *local-first, open-source, multilingual, swappable-modules answer to the same problem.*

### 3.17 Adjacent but different — AnythingLLM, LobeChat, LangGraph

- **`Mintplex-Labs/anything-llm`** (59k stars) and **`lobehub/lobe-chat`** (76k stars) are local-RAG chat apps with voice as a side feature (Web Speech API + ElevenLabs/OpenAI TTS). They eat from a different plate: chat-first/RAG-store/multi-user UIs, not voice-agent frameworks.
- **`langchain-ai/langgraph`** is graph-based orchestration for LLM agents (states/edges/checkpoints). **Not a voice substrate.** Could be wired into `convers` as a sub-agent for complex multi-step planning, but it's not a peer of Pipecat/LiveKit Agents.

Mention them only to clarify what `convers` is **not**.

---

## 4. Where `convers` is genuinely novel

After the audit, the things I could **not find** in any open-source voice agent today:

1. **Graph memory as a first-class agent module.** `mem0` is the closest off-the-shelf option, and it's vector + summary, not entity/relation graph. Kùzu (or any embedded graph DB) wired into the conversation loop, with NER/relation extraction running per turn and a `:Persona` node, appears genuinely uncommon. **This is the most distinctive piece of the plan.**
2. **Modular Python-entry-point plugin registry on an in-house streaming substrate.** OVOS has the entry-point registry but is intent-driven, not LLM-conversational; Pipecat has a modular substrate but registers plugins at import time and is heavier than needed for a single-user local agent.
3. **Romanian + English first-class** with sensible defaults (whisper-large-v3-turbo, Piper RO voice, multilingual LLM choices). Most projects say "multilingual-supported" and leave it to the user; `convers` ships with a tested RO+EN config.
4. **Voice emotion fed non-blockingly into the LLM context** (per §12.5.4). Most voice agents either don't have emotion at all or treat it as a separate sentiment-analysis side-channel.

The things `convers` is **explicitly inheriting** rather than inventing:

- Cascaded VAD→STT→LLM→TTS recipe (HuggingFace S2S, MacBot, RealtimeVoiceChat all do this).
- Frame/event-driven streaming-with-interruption pattern that Pipecat / LiveKit Agents codified — implemented in-house rather than adopted as a substrate.
- MediaPipe + VLM dual-cadence vision (MediaPipe is the obvious specialist; VLM-on-keyframes is widely discussed but rarely shipped).

---

## 5. What I couldn't fully verify

- The **OpenClaw 367k stars** number is real per the API but anomalous; the source of the spike is unclear.
- **TEN Framework, NeonCore, MacBot, RealtimeVoiceChat, VoxClaw** licenses come back as `NOASSERTION` or absent — read each `LICENSE` file before reusing code.
- I did **not** confirm whether Pipecat plugins use Python `entry_points` discovery or only import-time registration. Verify this before claiming `convers`'s entry-point registry is "the same as Pipecat" or "different from Pipecat" — my reading is the latter, but the docs are unclear.
- `convers`'s exact graph-memory novelty: I didn't find another open-source voice agent with built-in graph-DB memory in the agent loop, but absence of evidence ≠ evidence of absence.

---

## 6. Reading list (in order of usefulness for `convers` work)

1. **`pipecat-ai/pipecat`** — closest peer; read the `examples/` and `pipecat/services/` directories to understand the substrate convers chose not to depend on.
2. **`OpenVoiceOS/ovos-plugin-manager`** — copy the entry-point discovery and config-fallback patterns.
3. **`Purple-Horizons/openclaw-voice`** — reference for the browser-as-client + FastAPI + WS phone-as-sensor flow.
4. **`huggingface/speech-to-speech`** — reference for cascaded model choices, multilingual mode-switching.
5. **`KoljaB/RealtimeSTT`** — streaming-Whisper-with-VAD-and-wake-word reference; descendant of `ufal/whisper_streaming`'s local-agreement policy.
6. **`lukifer23/MacBot`** — sanity check that the VAD+Whisper+llama.cpp+Piper recipe end-to-end works on a single dev machine in 2025.
7. **`TEN-framework/ten-framework`** — for the *philosophy* of an extension graph; do NOT adopt the multi-language toolchain.
