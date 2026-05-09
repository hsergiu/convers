# Hybrid Voice Agent Architecture

> ⚠️ **STALE — DEPRECATED AS THE CANONICAL ARCHITECTURE DOC** (2026-05-08)
>
> This file documents an earlier era of the codebase: the retired
> `ModelManager` god-object, Ollama-as-chat-LLM (the chat path moved
> to `llama-server` under `--n-cpu-moe 48`), a rolling-only
> `ConversationMemory` (now backed by `sqlite_rag` with time-decay,
> plus a four-layer persona), and an orchestrator that didn't yet
> have the per-turn FSM, speaker verification, snapshot/diff events,
> confidence-gated reflections, or the streaming-aware prefix cache.
>
> **Use instead, in order**:
> 1. `RUN.md` — how to run and what to flip in config.
> 2. `INSTALL.md` — what to install (incl. llama-server build, Piper voices, speechbrain extras).
> 3. `AGENT_INTERNALS.md` — invariants, recipes, and §12 scar list (kept current).
> 4. `MEMORY_GUIDE.md` — episodic memory + four-layer persona + decay.
> 5. `MODULARIZATION_PLAN.md` — the design-doc ladder this codebase actually built against (Phases 1-5).
> 6. `AGENTS.md` — current module layout for AI contributors.
>
> Sections below remain only as historical context for the early
> architecture. Anything that mentions `ModelManager`, "Ollama prompts"
> for chat, or `query_with_rust` is from before the modularization
> refactor and does not reflect the live system.

## Big Picture
- The project combines a Rust extension module (`audio_processor`) with a Python runtime (`mainv2.py`) to build a low-latency, voice-driven assistant.
- Rust owns the real-time audio capture/playback and an async HTTP client; Python orchestrates ML workloads such as speech-to-text (Whisper), voice activity detection (Silero VAD), large language model prompts (Ollama), and text-to-speech (Coqui TTS).
- The system prefers Rust-backed audio pipelines for latency, but automatically falls back to pure-Python implementations when the compiled extension is missing or disabled.
- All components run locally; external services such as Ollama and GPU drivers must already be available on the host OS.
- Model backends (VAD, STT, LLM, TTS) are chosen at startup via a merged configuration; swapping providers only requires editing JSON or passing CLI flags.

## Key Modules and How They Fit Together

### Entry Point (`mainv2.py`)
- Provides a thin CLI wrapper: parses arguments, resolves configuration via `voice_agent.config`, logs the selected sources, and hands the resulting `ModelConfig` to `HybridVoiceAgent`.
- Centralized logging configuration lives here so each module can emit structured diagnostics without additional setup.

### Runtime Orchestrator (`voice_agent/agent.py`)
- Houses `HybridVoiceAgent`, which now focuses purely on conversation flow and audio orchestration. It delegates model management to `ModelManager` while keeping the high-performance loops close to the audio extension.
- At startup the agent detects whether the Rust extension is available (respecting `VOICE_AGENT_FORCE_PYTHON_AUDIO`) and binds either the accelerated `audio_processor` APIs or the pure-Python fallbacks (`sounddevice`, `pygame`).
- Two execution loops remain: `_run_streaming_loop` (Rust path) for low-latency chunking and `_run_blocking_loop` for the fallback path. Both paths share the same utterance handling stack.
- Helper methods `_record_audio_*`, `_query_llm`, `_speak_text_*`, and `_transcribe_audio` now proxy into `ModelManager`, reducing duplication and making it easy to swap implementations later.
- `_handle_utterance` still routes recognized speech through transcription → LLM query → synthesis while guarding against duplicate utterances and exit keywords.
- Streaming flow continues to apply UX-oriented controls: `_tts_playing` gates microphone capture during playback, interruptions trigger when the configurable `agent.interrupt_min_duration` threshold is exceeded, `agent.post_speech_grace` prevents premature finalization, and `VOICE_AGENT_DUPLICATE_WINDOW` dampens repeated prompts.
- A lightweight `ConversationMemory` store (see `voice_agent/memory.py`) maintains a rolling history of system, user, and assistant turns inside a configurable character budget (`VOICE_AGENT_MEMORY_CHAR_LIMIT`). The agent injects this history into every LLM call so Ollama retains context without exceeding the model's window, and the structure is intentionally simple so richer backends (vector stores, MCP servers, etc.) can slot in later without touching orchestration code.

### Model Manager (`voice_agent/models.py`)
- `ModelManager` encapsulates VAD, STT, LLM, and TTS lifecycle management. It detects available backends (faster-whisper vs. Whisper, Silero VAD, Coqui TTS) and logs the chosen providers and devices.
- Provides high-level helpers—`transcribe`, `query_with_rust`, `query_over_http`, and `speak_to_file`—so the agent code no longer needs to understand individual library APIs.
- Reuses optional Torch imports to decide GPU vs. CPU TTS, preserving the earlier CUDA probing while isolating it from the orchestration logic.
- `query_over_http` now accepts optional chat `messages` alongside the flattened prompt, keeping Ollama-compatible payloads backward compatible while allowing conversation-aware HTTP backends to receive full history.

### Configuration (`voice_agent/config.py`)
- Defines dataclasses (`ModelConfig`, `VADConfig`, `STTConfig`, `LLMConfig`, `TTSConfig`, `JournalConfig`, `ProfileConfig`) so configuration travels as structured data instead of raw dictionaries.
- Merges sources in a predictable order—built-in defaults → explicit `--config` file → `$VOICE_AGENT_MODEL_CONFIG` path → workspace `config/models.json` → CLI overrides—with later layers always winning.
- Exposes CLI helpers (`build_argument_parser`, `build_cli_overrides`, `resolve_model_config`) that `mainv2.py` and tests can reuse.
- Ships `config/models.example.json` alongside a `.gitignore` so developers can customize deployments without polluting version control; CLI switches like `--stt-provider` and `--tts-gpu` are still available for ad-hoc experiments.
- **Post-session reflection** (`journal`, `profile` blocks): off-by-default per the §15.6 / §16.4 privacy floor — same posture as recorder / vision / emotion. When opted in (`enabled = true` or `VOICE_AGENT_JOURNAL_ENABLED=1` / `VOICE_AGENT_PROFILE_ENABLED=1`), the agent runs two reflection passes after each session — a dated journal entry and a long-term user profile update — using the configured LLM provider. The profile JSON, when present, is read at agent boot and prepended to the system prompt. Path overrides: `VOICE_AGENT_JOURNAL_DIR`, `VOICE_AGENT_PROFILE_PATH`.
- **Unified data layout**: all persistent agent data lives under `./voice_agent_data/` by default — `memory.db`, `graph.db`, `recordings/`, `journal/`, `profile.json`. Per-feature `path` / `root` knobs still override individual locations. The runtime indicator files (`~/.voice_agent_camera_active`, `~/.voice_agent_recording_active`) deliberately stay in `$HOME` so other processes can watch them.

### Rust Extension (`src/lib.rs` → `audio_processor`)
- Exposes two `#[pyclass]` types via PyO3:
  - `AudioBuffer`
    - Wraps cross-platform audio streams using the `cpal` crate. When `start_stream` runs, it picks the OS default host (e.g., WASAPI on Windows, CoreAudio on macOS, ALSA/PulseAudio/JACK on Linux) and opens an input stream. Samples coming from the driver callback are stored in a thread-safe `VecDeque` buffer.
    - `record_chunk` pulls a fixed number of samples from this buffer inside Python's `allow_threads` guard so Rust can wait without blocking the GIL. It fills missing samples with silence to keep chunk sizes deterministic.
    - `preprocess_for_vad` runs a light high-pass filter and normalizes amplitudes before VAD, acting as Rust-side DSP.
    - `ensure_output_stream` lazily spins up a persistent output stream and stores device characteristics (sample rate, channel count). `play_audio` now enqueues resampled, interleaved PCM frames in a shared playback queue and returns immediately. The driver callback consumes the queue in real time, toggling `playback_active` when drained so Python can poll for completion.
    - `stop_playback`, `clear_buffer`, and `is_playback_active` let Python abort playback mid-stream—crucial for user interruptions. A `playback_id` counter increments whenever playback is reset or a queue fully drains, preventing stale buffers from replaying if multiple requests race.
    - Input callbacks mix down multi-channel microphones to mono and resample to the agent’s target rate before pushing into the shared capture buffer, ensuring VAD and Whisper receive stable audio regardless of driver format.
    - `stop_stream` tears down the input stream and clears both capture and playback buffers to release driver resources cleanly.
  - `FastHttpClient`
    - Owns a pooled `reqwest::Client` plus a dedicated Tokio runtime. `query_ollama` performs synchronous API calls from Python by entering the runtime and POSTing to the local Ollama server.
- The module is built as a `cdylib`, making it importable from Python just like a native C-extension (`import audio_processor`).

### Setup Script (`setup.sh`)
- Provisions a Python 3.10 virtual environment, installs GPU-friendly PyTorch/TTS wheels, and compiles the Rust extension in-place using `maturin develop --release`.
- Ensures system prerequisites (Rust toolchain, CUDA-capable drivers) are present before the voice agent can run.

## End-to-End Flow
1. **Environment** – Activate the virtualenv (`voice_ai_stable`), ensuring audio backends (CoreAudio/ALSA/WASAPI) and Ollama are running locally.
2. **Startup** – `HybridVoiceAgent` (in `voice_agent.agent`) decides whether the Rust extension is available, logging the chosen audio path before entering the main loop.
3. **Model Load** – `ModelManager` instantiates Whisper, Silero VAD, and Coqui TTS using the merged configuration (preferring GPU when torch + CUDA succeed).
4. **Audio Intake** – Rust starts an input stream via the OS audio driver; microphone samples arrive on a callback thread and enter the shared buffer.
5. **Utterance Detection** – Python polls `AudioBuffer.record_chunk()`, calculates raw and preprocessed energy, and groups samples into utterances using a dynamic threshold derived from the ambient noise floor plus configurable safety margins. Silence windows (`silence_timeout`) plus the configurable `agent.post_speech_grace` ensure semi-natural pauses do not truncate a sentence. Minimum duration gates (`agent.interrupt_min_duration`) prevent spurious triggers.
6. **Transcription** – Aggregated audio is passed to Whisper for speech-to-text.
7. **Language Response** – Recognized text flows through `ModelManager.query_with_rust` (prioritizing configured Ollama models) or `ModelManager.query_over_http` as a fallback. Responses are logged and spoken.
8. **Speech Synthesis** – Coqui TTS generates a WAV file. On the Rust path, Python reads it into a NumPy array and hands it to `AudioBuffer.play_audio`, which streams it out through the OS output driver without blocking the main loop. Python polls `is_playback_active` to know when the queue has finished or to cut it off if the user begins speaking. The fallback path uses `pygame` to play the file through PortAudio.
9. **Shutdown** – Keyboard interrupt or exit keywords stop the loop. Before tearing down providers, the agent walks `self._session_end_handlers` (journal write, profile update) so the LLM is still alive for one final reflection pass off the user-facing path. Each handler runs under a cooperative `asyncio.wait_for` timeout and is exception-isolated; a second Ctrl-C breaks out of the handler loop but still lets `_teardown_providers` run.

## How We Talk to OS Drivers
- **Rust + CPAL**
  - `cpal::default_host()` chooses the host API that matches the operating system. Examples: WASAPI (Windows), CoreAudio (macOS), ALSA or PulseAudio (Linux). No additional bindings are required; CPAL translates the stream config into the driver’s native format.
  - When `build_input_stream` succeeds, the OS notifies the callback whenever new microphone frames are ready. The callback happens on a driver-managed thread, so the code keeps the handler lightweight (push samples into the shared queue) to avoid buffer underruns.
  - `build_output_stream` mirrors the process for playback. Rust pulls data from the queue and feeds it directly to the driver, respecting the buffer size the OS negotiated.
  - Because CPAL deals with raw PCM floats, sample-rate mismatches would require resampling. The crate dependencies include `realfft` and `rubato`, hinting at planned DSP work, but the active code currently assumes the device’s default sample rate.
- **Python Fallback**
  - `sounddevice` is a thin wrapper over PortAudio. PortAudio bridges to the same underlying drivers (WASAPI, CoreAudio, ALSA, etc.), so even the fallback remains native. Recording uses `sd.rec`, which blocks until PortAudio signals completion.
  - Playback via `pygame.mixer` also routes through PortAudio; it is less timing-precise but avoids Rust when the extension is missing.

## Data & Threading Model
- Shared audio buffers live in Rust in an `Arc<Mutex<VecDeque<f32>>` so both the driver callback and Python can safely access them. Python’s GIL is released around blocking waits by using `py.allow_threads`, preventing the audio polling loop from freezing other Python work.
- The Tokio runtime inside `FastHttpClient` spins up its own thread pool, isolating async HTTP work from Python’s main thread.
- Python’s `ThreadPoolExecutor` is only used for asynchronous TTS playback on the pure-Python path because the Rust `AudioBuffer` is marked `unsendable` and cannot leave the main thread.

## Diagnostics & Tuning
- Set `VOICE_AGENT_LOG_LEVEL=DEBUG` to surface detailed streaming traces, including chunk energy, ambient estimates, and segmentation decisions.
- The Rust input callback logs `[audio_processor] input callback received …` with sample counts plus RMS/peak values, helping confirm microphone activity without touching Python.
- `agent.energy_threshold` in the model config controls the floor for speech detection (override at runtime with `VOICE_AGENT_ENERGY_THRESHOLD`); `VOICE_AGENT_ENERGY_MULTIPLIER` and `VOICE_AGENT_AMBIENT_ALPHA` tune the adaptive ambient tracker (higher multiplier reduces false positives, higher alpha responds faster to noise changes).
- Additional env toggles:
  - `agent.interrupt_min_duration` (default 1.0) – minimum speech length before playback is interrupted. Configure in `config/models.json`.
  - `agent.post_speech_grace` (default 0.5) – extra silence window before an utterance finalizes.
  - `VOICE_AGENT_DUPLICATE_WINDOW` (default 2.0) – cool-down window used when filtering repeated user/AI phrases.

## Extending or Integrating (JS Developer Notes)
- Treat the Rust module like a compiled Node native addon: build it once with `maturin develop`, then import it from Python. Any changes to `src/lib.rs` require rebuilding the extension before rerunning `mainv2.py`.
- To integrate with other runtimes (e.g., a Node process), you could expose the same microphone buffers via shared IPC. The clean separation between capture (Rust) and orchestration (Python) makes it straightforward to swap out the Python side with another language that can call into the shared library.
- If you need deterministic chunk sizes that match a JS Web Audio pipeline, adjust `chunk_duration` in `HybridVoiceAgent` and ensure the OS driver supports the chosen block size; otherwise, consider adding a resampling step via `rubato`.
- When working on systems without the desired driver (e.g., headless Linux servers), set `VOICE_AGENT_FORCE_PYTHON_AUDIO=1` to avoid CPAL initialization; connect virtual audio devices instead (ALSA loopback, Pulse’s `module-null-source`, etc.).

## Operational Checklist
- Confirm microphone and speakers are visible to the OS and accessible by user-space apps; CPAL inherits these permissions.
- Start the Ollama daemon on `localhost:11434` before running the agent; otherwise, LLM queries will fail.
- For GPU acceleration, install matching NVIDIA drivers and CUDA runtime so PyTorch can report `torch.cuda.is_available() == True`.
- Run `python mainv2.py` from the repo root with the virtualenv activated. Stop with Ctrl+C or by saying "exit"/"quit".

## Self-Study Notes for JS Developers

Use the points below as an in-file learning path; each item pairs concise theory with a concrete example from this codebase.

- **Audio Drivers vs. Web Audio Graphs** – Drivers expect frames at a negotiated sample rate and channel layout, while Web Audio lets you wire arbitrary nodes. *In practice*: `AudioBuffer.ensure_output_stream` queries CPAL for the device config, then `play_audio` resamples and interleaves audio so the callback always writes the format the driver expects.
- **Shared Queues for Real-Time Audio** – In JS you’d stream via `AudioWorklet` and postMessage; here we use `Arc<Mutex<VecDeque<f32>>`. *In practice*: the capture callback pushes mic frames into `buffer`, while Python’s `_run_streaming_loop` pops fixed chunks via `record_chunk` without blocking the driver thread.
- **Async Boundaries (Tokio ↔ Python ↔ JS Analogy)** – Tokio tasks play the role of Node’s event loop; Python blocks on `FastHttpClient.query_ollama`, which wraps an async POST. *In practice*: `py.allow_threads` releases the GIL while Rust waits, mirroring how you’d offload work from the browser main thread to a Web Worker.
- **Speech Segmentation Heuristics** – A voice agent needs more than `onended`; it tracks energy, ambient noise, and silence duration. *In practice*: `_run_streaming_loop` maintains `self._ambient_energy`, compares each chunk to a dynamic threshold, and finalizes only after `silence_timeout + agent.post_speech_grace` seconds of quiet.
- **Graceful Interruptions** – To interrupt playback, detect sustained speech and purge queued audio. *In practice*: when `_tts_playing` is true and `interrupt_samples` exceed `agent.interrupt_min_duration`, `_finish_tts_playback` calls `AudioBuffer.stop_playback`, clearing the queue and setting `playback_active` to false.
- **Duplicate Suppression** – Real microphones often re-trigger short phrases; debouncing keeps UX smooth. *In practice*: `_handle_utterance` caches `self._last_user_text` and ignores duplicates inside `VOICE_AGENT_DUPLICATE_WINDOW`. `_process_text` does the same for AI responses before calling `_speak_text_async`.
- **Resampling & Mixdown** – Hardware may run at 48 kHz stereo while models expect 16 kHz mono. *In practice*: `handle_input_samples` calls `mix_down_to_mono` and `resample_audio`, so Whisper always receives consistent 16 kHz data.
- **Playback Queue Draining** – Avoid replaying stale frames by tracking queue state. *In practice*: `write_output_buffer_*` functions pop samples, and when the queue empties they toggle `playback_active` and increment `playback_id`, ensuring Python knows playback finished even if multiple requests overlapped.
- **Environment and Config Switches** – Treat env vars and `config/models.json` overrides like toggles for experiments. *In practice*: `VOICE_AGENT_FORCE_PYTHON_AUDIO`, `agent.post_speech_grace`, and friends let you prototype different heuristics without code changes—similar to feature flags in a JS SPA.

Re-reading the sections above while cross-referencing these study notes should give you all the theoretical and practical pieces required to reason about the project without outside resources.
