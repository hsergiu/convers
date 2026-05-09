# Event Bus & Lifecycle Addendum

> **Status: paper design, not built.** The Pipecat substrate that originally superseded this addendum was itself reversed (see `MODULARIZATION_PLAN.md` §16.1). Neither the addendum's bus nor Pipecat's pipeline is in the running code — the verified `HybridVoiceAgent` in `voice_agent/agent.py` uses a custom sync streaming loop with an internal `_LoopThread` async bridge for providers, and direct in-process method calls between modules. There is no `EventBus`, no `cancel(corr_id)` protocol, no async-native pipeline.
>
> What remains here:
> - **§1 — AEC placement.** Retained as a forward reference for if/when server-side AEC is added (browser-side `getUserMedia` is the v1 choice; see MODULARIZATION_PLAN §16.7). The Pipecat-specific `FrameProcessor` plumbing in §1 is illustrative — re-frame as "where in the streaming loop the AEC stage would land" if implemented in `HybridVoiceAgent`.
> - **§2 — Decisions resolved.** Pointer back to the resolution in MODULARIZATION_PLAN §16.8.
>
> What is *not* implemented (paper design only — read for design intent, not code):
> - Custom `EventBus` API + topic registry — `HybridVoiceAgent` uses direct provider calls.
> - Cancellation Protocol additions (`cancel(corr_id)`) — interruption is handled by an in-flight stream cancellation in `agent.py` (see `_stream_future` and `interrupt_min_duration`).
> - Per-stage error/failure policy — implemented implicitly in service modules, no formal policy table.
> - Phase 1 sync/async bridge — exists as `_LoopThread`; the rest of the bus design did not land.
>
> Git history retains the full prior version if any of the deleted content is needed later.

---

## 1. AEC Placement (forward reference)

Browser-side AEC via `getUserMedia({echoCancellation: true})` is the v1 choice (§16.7 main plan). This section describes what server-side AEC would look like if real-world use shows browser-side is insufficient — typically open-speaker setups without a headset.

```
                 ┌──────────────────┐
       mic ─────►│ Rust AudioBuffer ├──► raw mic frames
                 └──────────────────┘
                                                    │
                                                    ▼
                                          ┌──────────────────┐
                                          │ AEC stage        │◄──── tap from TTS playback buffer
                                          └────────┬─────────┘
                                                   │
                                                   ▼
                                              cleaned frames ──► VAD / STT / Emotion
```

### 1.1 Implementation options

- **`webrtc-audio-processing`** (the standard WebRTC AEC) wrapped as a Python module or, more naturally for this codebase, as a Rust crate exposed through the existing PyO3 extension. No external service dependency.
- **Krisp** — proprietary, requires a license/account. Cleaner DSP, but adds a runtime/network dependency the rest of the stack avoids.

### 1.2 Reference signal routing

The AEC stage needs the playback as reference. The existing TTS output path in `voice_agent/agent.py` already buffers chunks before handing them to the audio output sink — tap a copy off that buffer as the reference signal. Timestamp align within ±20 ms relative to the mic frames the Rust `AudioBuffer` is producing.

### 1.3 v1 commitment

**Not built in v1.** Browser-side AEC + the existing post-TTS cooldown in `agent.py` are sufficient for headset and reasonable-distance speaker setups. Revisit when real deployments show feedback loops the cooldown can't hide.

For broader self-hearing mitigation strategies (hardware/routing/conversational protocols), see `HEARS_ITSELF.md`.

---

## 2. Open Decisions — Resolved

The eight-row decision table that lived in the prior §6 has been resolved. See **MODULARIZATION_PLAN.md §16.8** for the committed answers.
