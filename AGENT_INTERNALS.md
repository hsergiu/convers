# Agent Internals — for LLMs editing the runtime

Companion to `ARCHITECTURE.md` (which is the older big-picture doc; some sections there pre-date the modularization refactor and the XTTS streaming fixes). This document captures the **non-obvious invariants** of the current runtime — the things that take a debugging session to discover and a one-line edit to break.

If you are editing `voice_agent/agent.py`, anything under `voice_agent/orchestrator/`, `voice_agent/services/transport/browser.py`, `voice_agent/services/tts/xtts.py`, or `voice_agent/memory.py` — read this first.

## 0. Code layout (orchestrator package)

`HybridVoiceAgent` lives in `voice_agent/agent.py` but is **state-only** — `__init__` plus the multi-inheritance composition. Behaviour is split across seven mixin modules under `voice_agent/orchestrator/`:

| File | Owns |
|---|---|
| `lifecycle.py` | `_load_providers`, `_teardown_providers`, `_free_vram_for_reflections`, `run()`, `_fire_and_forget`, `_LoopThread` |
| `listen_loop.py` | `_run_streaming_loop`, `_run_blocking_loop`, `_process_text`, `_handle_utterance`, `_audio_buffer_thread_safe`, `_silero_eou_predict`, `_register_user_message` |
| `streaming.py` | `_stream_response*`, `_streaming_supported`, `_enqueue_audio`, `_play_streamed_chunk*`, `_cancel_streaming_if_active`, the `_STREAM_*` timeouts |
| `tts_state.py` | `_start_tts_playback`, `_finish_tts_playback`, `_update_tts_state`, `_speak_via_rust`, `_speak_via_python`, `_speak_async` |
| `prompt.py` | `_build_llm_messages*`, `_query_llm`, `_complete_with_tools`, `_dispatch_tools_into_messages`, `_transcribe_audio`, `_persist_*`, `_emotion_hint_line`, `_vision_hint_line`, `_fire_emotion_detect`, `_fire_vision_keyframe`, `_capture_audio_frame` |
| `persona.py` | `_assemble_system_prompt`, `_read_persona_core`, `_read_*_for_prompt`, `_resolve_*_path`, `_*_enabled`, `_quarantine_corrupt_file` |
| `reflections.py` | `_write_session_journal`, `_update_user_profile`, `_update_agent_beliefs`, `_update_relationship_memo`, `_consolidate_persona`, `_run_session_end_handler`, `_strip_code_fences`, `_filter_belief_payload`, `_BELIEF_STOPLIST_RE` |

The class composition order in `agent.py` is `HybridVoiceAgent(LifecycleMixin, ListenLoopMixin, PromptMixin, StreamingMixin, TTSStateMixin, PersonaMixin, ReflectionsMixin)`. No two mixins define the same name, so MRO is unambiguous. State (instance attributes) lives entirely on `HybridVoiceAgent.__init__`; mixins are stateless and only add methods.

When this doc says "in `agent.py`" or "in the agent" without a sub-path, the method is now in the corresponding mixin — the §13 table at the bottom is the authoritative file index.

---

## 1. The shape of a turn (current architecture)

```
[phone browser] ── WebSocket ──► [server]
                                 │
                                 ▼
   _BrowserAudioBuffer            ▲
   ├ _in_queue   (mic chunks)     │
   └ _out_queue  (TTS chunks)─────┘
                  │
                  ▼
   _run_streaming_loop  ◄─── main thread
   (polls record_chunk, detects barge-in)
                  │
                  │  on a finalized utterance
                  ▼
   _handle_utterance ─► _process_text
                         │
                         ├─ streaming branch ─► spawn worker thread
                         │                        │
                         │                        ▼
                         │                      _stream_response (worker)
                         │                        ├ producer  (asyncio loop)
                         │                        │  └ LLM.stream → SentenceBuffer → TTS.synth_stream
                         │                        └ consumer  (this worker)
                         │                            └ chunk_queue → audio_buffer.play_audio
                         │
                         └─ non-streaming branch ─► tts_executor.submit(_speak_via_rust)
```

**Three threads matter:**

1. **Main thread** — `_run_streaming_loop`. Owns `audio_buffer.record_chunk()`, energy/VAD/barge-in detection, `_handle_utterance` dispatch.
2. **Worker thread** — spawned per streaming response. Runs `_stream_response`. Owns the chunk-queue consumer that calls `audio_buffer.play_audio`.
3. **asyncio loop thread** — uvicorn's loop. Hosts the FastAPI WebSocket handler, the LLM streaming coroutine, and the TTS streaming coroutine (`tts.synth_stream`).

This separation is **load-bearing for barge-in.** See §3.

---

## 2. Provider registry

Providers are looked up by `(group, name)` from `voice_agent/registry.py`. Resolution order: in-process registry first (built-in providers self-register at module import), then `importlib.metadata.entry_points("convers.<group>")`.

**To add a new provider** (e.g. a new TTS):

1. Implement the contract Protocol from `voice_agent/contracts/<group>.py`.
2. Call `register_provider("<group>", "<name>", YourClass)` at module import time.
3. Add the module path to `_BUILTINS` in `voice_agent/registry.py` so it auto-imports at boot.
4. Add the entry-point line in `pyproject.toml` under `[project.entry-points."convers.<group>"]`.
5. **Run `uv pip install -e .` (or equivalent)** for the entry-point change to take effect — adding to `_BUILTINS` is the in-process safety net, but the entry point is what third-party installs use.

For the agent to pick up provider-specific config keys, they must flow through:
`config/models.json` → `ModelConfig.<group>.extras` (any key not in the dataclass goes here) → `agent.py` merges `extras` into the cfg dict passed to `load_provider`. **The `tts_cfg` merge at agent.py around the TTS provider load was a latent bug (extras were silently dropped) — keep the `**cfg.tts.extras` precedence pattern when you add new groups.**

---

## 3. Barge-in invariants (NON-NEGOTIABLE)

The user's hard rule: **the user must always be able to interrupt the agent mid-response.** This requires:

### Invariant A: Listen loop must keep polling during streaming TTS

`_stream_response` is dispatched onto a **worker thread** when `_audio_buffer_thread_safe()` returns True (browser path). Without that, the listen loop blocks for the entire response duration and barge-in detection never runs.

**To keep this working:**
- `_BrowserAudioBuffer.play_audio_thread_safe = True` (class attribute) — gates the dispatch decision.
- A new audio-buffer implementation that's **NOT** thread-safe must NOT set this attribute (default False).
- The Rust `AudioBuffer` is `#[pyclass(unsendable)]` (CPAL `Stream` is not `Send`) — its `play_audio` must be called from the buffer's owner thread. For that path, streaming runs **inline** on the listen loop, and barge-in is degraded. This is documented in `_process_text`'s comment block; do not "fix" by moving the Rust path off-thread.

### Invariant B: Barge-in cancellation chain

```
listen loop sees energy > threshold for ≥ interrupt_min_duration
  ↓
emits "barge_in.fire" event
  ↓
_finish_tts_playback("interrupt")
  ├─ calls _cancel_streaming_if_active() → _stream_future.cancel()
  ├─ sets _tts_playing = False
  └─ audio_buffer.stop_playback() + clear_buffer()
       (browser receives "stop" control over WS, calls stopAllPlayback())

(meanwhile, on the asyncio loop)
   producer's coroutine receives CancelledError at next await
   producer's finally puts _STREAM_SENTINEL on chunk_queue

(meanwhile, on the worker thread)
   consumer wakes from chunk_queue.get(timeout=...)
   sees the sentinel OR detects future.done()
   consumer's chunk-pump checks `if not self._tts_playing: continue`
       (drops any chunks the producer put on the queue before cancellation)
   exits the loop, hits the finally → eventually _finish_tts_playback no-op
```

**Three things would silently break this chain — don't:**

1. **Removing the `if not self._tts_playing: continue` guard** in the consumer's drain loops. Without it, the worker plays chunks the listen loop just told the browser to stop — the agent keeps talking after barge-in.
2. **Moving `_cancel_streaming_if_active()` out of `_finish_tts_playback`.** It's the propagation point.
3. **Calling `_finish_tts_playback("completed")` from the worker's finally before the browser is done playing.** That's what `is_playback_active()` and the wait loop in `_stream_response` exist for. See §4.

### Invariant C: `_update_tts_state` must not preempt streaming

The listen loop calls `_update_tts_state` every iteration. Its purpose is to detect when **non-streaming** TTS finishes naturally (browser playback drained → `is_playback_active() == False`) and reset `_tts_playing`. **It must early-return when a streaming response is in flight** (`_stream_future is not None and not done()`):

- During streaming, `_tts_playing` becomes True before any audio chunk has reached the browser (1+ second LLM-stream + first-XTTS-chunk window).
- During that gap, `is_playback_active()` is False (no audio queued yet).
- Without the early-return, `_update_tts_state` flips `_tts_playing` to False, the worker's drop-guard (Invariant B) kicks in, and **every chunk the producer subsequently produces gets dropped**. Net effect: full LLM+TTS response generated but 0 audio sent.

This regression bit hard once. Keep the gate.

---

## 4. Audio playback timing

### `_playback_end_wall` and `is_playback_active()`

`_BrowserAudioBuffer._playback_end_wall` is a wall-clock estimate of when the browser will finish playing the audio it has been given. `is_playback_active()` returns `time.time() < _playback_end_wall`.

Updated in `play_audio()`:
```python
new_utterance = _playback_end_wall <= now
base = max(now, _playback_end_wall)
if new_utterance:
    base += _BROWSER_HEAD_START_S  # 0.5 s — must match FRESH_HEAD_MS in static/index.html
_playback_end_wall = base + duration
```

**The `_BROWSER_HEAD_START_S` constant MUST match `FRESH_HEAD_MS` in `static/index.html`.** The browser schedules the first chunk of every new utterance 500 ms in the future to absorb network/scheduling jitter. The server's `_playback_end_wall` only matches the browser's actual finish if it includes that offset. Without it, the wait loop in `_stream_response` exits ~500 ms early and `_finish_tts_playback("completed")` truncates the tail. (Bug: "last 500 ms of every response gets cut.")

### Worker waits for browser playback to drain

After the TTS producer is done, `_stream_response` waits for `is_playback_active()` to return False before calling `_finish_tts_playback`. The wait short-circuits if `_tts_playing` flips False (barge-in fired). Don't remove the wait — without it, the producer (XTTS RTF ~0.1 on GPU) finishes seconds before the browser plays the audio out, and the immediate `stop_playback()` call truncates the response.

### XTTS doesn't render trailing decay

Even with proper terminal punctuation, `Xtts.inference_stream` ends at full audio amplitude. The browser's transition from full-amplitude sample to silence is a click — the user perceives the last word as cut. `XttsTTSProvider._stream_impl` buffers the most recent yielded chunk and applies `_smooth_tail` (20 ms fade-out + 100 ms silence pad) before yielding the final one. **Don't change this to "yield each chunk eagerly without buffering" — the fade-out is the only thing keeping the response endings clean.**

---

## 5. The `_out_queue` (browser transport)

`_BrowserAudioBuffer._out_queue` holds slices of TTS audio waiting for `pump_out` to ship to the browser.

- **`maxsize = 4096`** — sized to hold a full ~7-min utterance at 100 ms slices.
- **Drop semantics: `drop-newest` with WARNING log.** A previous version did `drop-oldest`, which silently truncated the **start** of long responses (user-visible: "agent's TTS starts from the middle / last paragraph"). Don't switch back.

If a new TTS engine yields very long single buffers, `play_audio` slices them into ~100 ms chunks. The slice loop and overflow handling live in `play_audio` — keep it the way it is unless you have a reason.

---

## 5b. Three-layer memory (profile + RAG + rolling)

Memory recall is split into three layers, each answering a different question:

| Layer | Where | What it answers | When it fires |
|---|---|---|---|
| **Profile** | `voice_agent_data/profile.json`, prepended to system prompt at boot | "Who is this person?" | Once at agent boot if `profile.enabled = true` |
| **Semantic RAG** | `SQLiteRAGMemoryStore.search` | "Have they said anything related to what they just said?" | Every user turn, in `_build_llm_messages_async` |
| **Rolling working memory** | `ConversationMemory` (in-process, ~2000 chars by default) | "What did we say in the last 30 seconds?" | Implicit — fed to LLM each turn |

**Why all three:** RAG alone has cold-start (turn 1 has nothing to recall) and re-derives persona facts every lookup. Profile is curated (always loaded, fast) but lossy. Rolling carries immediate continuity. Together they cover ~30× the conversation history of the old "dump everything into the prompt" approach using ~25% of the tokens.

### Invariants for the RAG layer

- **Embeddings stored at append time, never lazily.** `SQLiteRAGMemoryStore.append()` calls the embedder synchronously per row. If the embedder is unreachable, the row is persisted with `embedding = NULL` and a counter increments — the conversation never blocks on the embedder.
- **L2-normalize at write.** Cosine similarity reduces to a dot product. Don't change this without updating `_search_with_options` (which assumes normalized inputs).
- **Similarity floor is non-optional.** `recall_min_similarity` (default 0.5) is what makes RAG selective. With dense embedders like `nomic-embed-text`, unrelated turns commonly score 0.3–0.5 — the floor is the only thing keeping noise out of the prompt. Tune per embedding model.
- **Dedup is at the prompt-builder level, not the store.** `_build_llm_messages_async` skips any recall hit whose `(role, content)` is already in the rolling-memory snapshot. Don't push this back into the store as a "skip last N" — that broke across session boundaries (no overlap with the freshly-rehydrated rolling buffer).
- **Recall is presented as raw material, not exemplars.** The recall block in `_build_llm_messages_async` splits hits by role and frames them with explicit synthesis instruction ("Background from prior conversations… form a NEW sentence… do not restate them"). The earlier `- (assistant) <text>` exemplar format triggered echo amplification on small models — the LLM copied its own past greetings verbatim. Don't revert to role-tagged exemplars; see §12 "RAG echo amplification".
- **Embedding model swap is a destructive op.** Stored vectors are tagged by the model that wrote them; the store filters out rows whose dim doesn't match the current embedder and increments `dim_mismatch_drops`. To switch embedders, clear the table: `DELETE FROM events WHERE length(embedding) != <new_dim_in_bytes>`.
- **Optional hybrid recall: BM25 + dense via Reciprocal Rank Fusion.** With `cfg.memory.recall_hybrid = true`, `search()` queries the existing `events_fts` virtual table in addition to the dense top-N, and fuses both lists via RRF (`Σ 1/(60 + rank_i)`). Adds ~1-3 ms per turn (FTS5 query on 5K rows) but materially improves recall on proper-noun / lexically-rare anchors that score below the dense similarity floor. **Important asymmetries:** (a) in hybrid mode the similarity floor is **bypassed** — BM25 hits can rescue dense-low rows, and the floor was the only reason to drop them; (b) the two queries run **sequentially** under the asyncio lock, not in parallel — pysqlite serialises per-connection so concurrent execution risks `OperationalError: database is locked`. Off by default; flip the flag to A/B against dense-only.

## 5c. Four-layer persona (the agent's identity over time)

Distinct from §5b's *recall* layers, the persona model is what the LLM is told about **who it is and who it's talking to** every turn. Four layers, assembled into the `ConversationMemory.system_prompt` at boot:

| Layer | Source | Mutable? | What it carries |
|---|---|---|---|
| **1. Persona core** | `config/persona_core.md` (file) | ❌ — user-edited only | Voice register, values, no-go behaviors. The anchor that makes the agent feel like the same agent across model swaps. |
| **2. Agent beliefs** | `voice_agent_data/agent_beliefs.json` | ✅ — end-of-session reflection | Opinions formed, positions taken, self-observations about the agent's own conversational style. **Personality only — not coding tips or technical advice.** |
| **3. User profile** | `voice_agent_data/profile.json` | ✅ — end-of-session reflection | Durable facts about the counterpart (preferences, ongoing projects, recurring concerns). |
| **4. Relationship memo** | `voice_agent_data/relationship_memo.json` | ✅ — end-of-session reflection | Shared context: agreed conventions, recurring themes, callbacks. |

System prompt assembly (`agent.py:_assemble_system_prompt`) renders them in order with section headers. Empty layers contribute nothing — no empty headers in the prompt. The `VOICE_AGENT_SYSTEM_PROMPT` env var short-circuits the whole assembly for one-off experiments.

### Reflection cadence

End-of-session handlers (`agent.py:_session_end_handlers`) run in series after the user disconnects. **Before** the handler loop, `_free_vram_for_reflections` tears down TTS+STT and calls `llm.prewarm_for_reflections()` (no-op for non-Ollama providers, full-GPU reload for Ollama) so the handlers run at full LLM throughput instead of the live-conversation `num_gpu` cap. The regular `_teardown_providers` runs after — TTS/STT teardown is idempotent.

1. `_write_session_journal` (Layer-independent, optional)
2. `_update_user_profile` (Layer 3)
3. `_update_agent_beliefs` (Layer 2)
4. `_update_relationship_memo` (Layer 4)
5. `_consolidate_persona` (cleanup pass over Layers 2 + 4)

Each handler runs under a per-handler timeout (`_SESSION_HANDLER_TIMEOUT_S`), is exception-isolated, and is gated on its own `enabled` flag. **Layer 1 is never written by a handler — it's user-curated only.**

### Invariants for the persona layers

- **The reflection prompt for Layer 2 uses positive structural constraints, not "DO NOT" wording.** Each opinion must have a `topic` that begins with one of a fixed enum (`taste`, `register`, `ethics`, `people`, `the world`, `humor`, `what i find interesting`, `what i find annoying`) and a `mood` from a closed enum. Negative instructions (`DO NOT include coding tips`) leak heavily on developer transcripts; structural constraints leak less because off-topic content can't fit the schema. The constraint is also reinforced by a content-level stop-list (`_BELIEF_STOPLIST_RE` + `_filter_belief_payload`) applied AFTER schema validation, BEFORE write — both in the per-session reflection AND in periodic consolidation. Keep that pair: prompt schema + post-LLM filter. If you only have one, the leak rate goes up.
- **Layer 2 opinions require a literal-quote field.** Each `opinion` schema has a `quote: str` slot — a 4-30 word substring of the session transcript that triggered the opinion. The post-filter (`_filter_belief_payload_with_quote`) does case-insensitive substring validation against the transcript and drops opinions whose quote isn't there. Strongest single guard against confabulated personality content (the agent forming "I'm increasingly drawn to games that feel emotionally weathered" out of one tangential mention). Defensive fallback: when transcript is empty, drop everything that even has a `quote` key. Don't loosen the substring check to "fuzzy match" — exact substring is what makes the guard work.
- **Layer 4 themes require `last_seen_count >= 2`.** Each `shared_themes` entry has a `last_seen_count: int` field; the post-filter (`_filter_memo_payload`) drops anything below 2. Themes from one session aren't shared themes — they're single-session topics, and letting them survive is the path that re-encodes the §12 "Profile-as-ground-truth projection" bug into Layer 4. Schema accepts non-int values defensively (`try/except`) and treats unconvertible as count=0 → drop.
- **Layer 4 system-prompt header carries the same precedence guard as Layer 3.** Both render with `(use only when directly relevant; the user's current words always take precedence)` in the section header. The original memo header was just `# Our shared context`, which the LLM treated as ground truth on unrelated turns — same failure mode as the original profile section. Don't drop or weaken either header's guard text; the LLM uses both as priority cues.
- **Schema-validate every reflection write.** A malformed LLM output keeps the previous file (logged warning); never overwrites with garbage. All four handlers parse + isinstance-check the LLM output before atomically replacing the file via `tmp.replace(path)`. The three JSON handlers (profile, beliefs, memo) share `_run_reflection` — a spec-driven runner that owns the LLM call, parse, post-filter, and atomic-write scaffold; each handler supplies just its `build_messages` closure and optional `post_filter`. Don't let drift creep back in: any new reflection handler MUST go through `_atomic_write_json`, never write `tmp.replace(path)` inline.
- **Consolidation runs on cadence OR size, not every session.** State persists in `persona_consolidation_state.json` with a `sessions_since_consolidation` counter. Default cadence is 10 sessions or 8 KB per file, whichever first. Without consolidation, files grow unboundedly.
- **Layer 1 gives a stable starting point across models — it does NOT guarantee the same agent.** Layer 1 is verbatim text any LLM can read. Layers 2–4 are JSON the *current* model wrote and the *current* model interprets. After a model swap, the new model rewrites Layers 2–4 in its own voice within ~3 sessions. If you want continuity through a swap, your options are: (a) clear Layers 2–4 and let them rebuild from scratch under the new model, or (b) keep them but accept that the "voice" will gradually shift. There is no automatic translation pass.
- **Privacy floor: all dynamic layers default OFF.** `agent_beliefs.enabled`, `relationship_memo.enabled`, `persona_consolidation.enabled` all default `False`. The user opts in by editing `models.json`.
- **Policy: no fifth persona / system-prompt layer without an A/B eval.** The current four persona layers + RAG recall + (optional) graph + emotion + vision = up to eight signals competing for attention in the system prompt. Each new layer raises the prompt-token cost and the risk of attention dilution; on Qwen3-30B-A3B Layers 2 and 4 already overlap heavily on the same content (e.g. a session-themed entry can land in *both* `agent_beliefs.opinions` and `relationship_memo.shared_themes`). **Before adding a new layer** (sentiment timeline, mood graph, conversational style profile, life-events ledger, …) run a frozen-transcript A/B that shows the layer changes assistant behavior in a desirable direction on at least 5 representative sessions. If you can't show the win, don't ship the layer — extend an existing one instead. This rule applies to *anything* that gets prepended to the system prompt at boot, not just dynamic reflections.

## 6. ConversationMemory thread-safety

`voice_agent/memory.py:ConversationMemory` is now thread-safe (internal `threading.Lock`). It has to be: with streaming dispatched to a worker thread, `add_user` runs on the listen loop and `add_assistant` runs on the asyncio loop. A fast user follow-up could otherwise produce a turn order like `[user A, user B, assistant A]` instead of `[user A, assistant A, user B]`.

**Do not** read `_messages` directly without going through `messages`/`as_chat_messages`/`to_formatted_prompt` — those snapshot under the lock.

### Trim invariant: system prompt is exempt from `max_chars`

`max_chars` bounds the **rolling user/assistant buffer ONLY**. The system prompt at index 0 (set at init from `_assemble_system_prompt`) is fixed and exempt. `_trim_locked` sums only `self._messages[1:]` against the budget when a system prompt is present. Without the exemption, a system prompt larger than `max_chars` would push the trim loop to evict every newly-added user/assistant message immediately, leaving the LLM with the system prompt and nothing else (the user's current message included). That bug was real and caught by the §12 entry "system-prompt-counted-against-max_chars" — the agent appeared to ignore the user; replies converged to verbatim repeats fed by stable RAG context.

**Asymmetry to know about:** only the system message at index 0 is exempt. A system-role message *added later* (e.g. via `add_system` from store replay in `lifecycle.py:300-306`) lives in the rolling buffer and IS subject to the trim — same treatment as user/assistant. This is intentional: replayed-from-store system messages would otherwise accumulate and squeeze the budget the same way the original bug did.

**`max_chars` sizing rule:** since the budget no longer needs to account for the system prompt, set it to a comfortable rolling-history size — 4000 chars (~1000 tokens, ~5-10 recent turns) is the production default. Don't set it below ~2000 chars or short-utterance-heavy sessions lose continuity.

---

## 7. The streaming worker lock

`HybridVoiceAgent._stream_lock` is held for the entire body of `_stream_response`. A second utterance arriving while the first worker is still in cleanup blocks on this lock until the first releases.

**This serialization is required**: XTTS' `inference_stream` is **not re-entrant on the same model instance** — two concurrent calls corrupt the GPT KV cache. The browser path can spawn N workers in quick succession; the lock makes sure only one runs the producer at a time.

The wait happens **on the worker thread**, not the listen loop. The listen loop spawns the worker, returns, and keeps polling `record_chunk`. So the lock doesn't break Invariant A.

---

## 8. Magic numbers (named on the class)

| Constant                             | Purpose |
|--------------------------------------|---------|
| `_MAX_TOOL_DISPATCH_ROUNDS = 4`      | Cap on streaming/batched tool dispatch loops |
| `_STREAM_CONSUMER_POLL_S = 0.05`     | Worker's chunk_queue.get timeout |
| `_STREAM_PRODUCER_SETTLE_S = 2.0`    | Max wait for producer.future.result in finally |
| `_STREAM_PLAYBACK_DRAIN_DEADLINE_S = 120.0` | Ceiling on waiting for browser playout |
| `_STREAM_PLAYBACK_POLL_S = 0.05`     | How often to re-check is_playback_active |
| `_SHUTDOWN_WORKER_JOIN_S = 2.0`      | Bounded join during agent shutdown |
| `_REFLECTION_MAX_TOKENS = 2000`      | `num_predict` override for reflection handlers (journal/profile/beliefs/memo). Voice replies stay at the global 150-token cap; JSON reflections need the headroom or they truncate mid-string and fail JSON parse |
| `_CONSOLIDATION_MAX_TOKENS = 3000`   | Same idea for `_consolidate_persona`, which rewrites two files at once |

In `voice_agent/services/transport/browser.py`:
| Constant                             | Purpose |
|--------------------------------------|---------|
| `_BROWSER_HEAD_START_S = 0.5`        | Must match `FRESH_HEAD_MS` in `static/index.html` |
| `_QUEUE_MAXSIZE = 4096`              | _out_queue capacity (drop-newest on overflow) |

In `voice_agent/services/tts/xtts.py`:
| Constant                             | Purpose |
|--------------------------------------|---------|
| `_DEFAULT_STREAM_CHUNK_SIZE = 20`    | XTTS GPT tokens per yield. Lower = smaller first-chunk latency, more overhead |
| `_MAX_INPUT_CHARS = 700`             | Pre-XTTS sentence guard (XTTS GPT context asserts < ~400 tokens) |
| `_TAIL_FADE_S = 0.020`               | Last-chunk fade-out duration (declick) |
| `_TAIL_PAD_S = 0.100`                | Silence pad after fade-out (gives device buffer well-defined zeros) |

In `voice_agent/services/memory/sqlite_rag.py`:
| Constant                             | Purpose |
|--------------------------------------|---------|
| `_MAX_RECALL_POOL = 5000`            | Cap on rows pulled into the cosine-similarity matmul. ~3 weeks of typical-density history. Beyond this, swap to an ANN index (later phase) |
| `_RECALLABLE_ROLES = ("user", "assistant")` | Roles that `append()` embeds. `embed_and_store_raw()` (used by web_search) bypasses this gate so tool-result rows get embeddings too |

In `voice_agent/services/tools/web_search.py`:
| Constant                             | Purpose |
|--------------------------------------|---------|
| `_PER_TURN_BUDGET = 3`               | Max web_search calls per user turn before structured-error return |
| `_PER_SESSION_BUDGET = 15`           | Max web_search calls per agent process before lockout |
| `_SNIPPET_MAX_CHARS = 250`           | Per-result snippet cap before the LLM sees it (Reddit threads bloat the prompt otherwise) |

In `voice_agent/orchestrator/prompt.py` (`PromptMixin`):
| Constant                             | Purpose |
|--------------------------------------|---------|
| `_WEB_SEARCH_RECALL_K = 3`           | Top-k of stored web_search rows surfaced per turn as background |
| `_WEB_SEARCH_RECALL_TTL_DAYS = 30.0` | Hard TTL on web-search recall — older snippets stay in SQLite (audit trail) but are filtered out at query time |

---

## 9. Provider gotchas worth knowing

### XTTS API path
The Coqui-TTS high-level `TTS` wrapper exposes the model at `tts.synthesizer.tts_model`, **not** `tts.tts_model`. `XttsTTSProvider._xtts` centralizes this access — use it instead of typing the path manually. Mock tests must mock `synthesizer.tts_model.<x>`, not `tts_model.<x>`, or they pass-by-MagicMock-fluke.

### XTTS speakers
Built-in speaker dict: `xtts.speaker_manager.speakers[name]` returns `{"gpt_cond_latent": ..., "speaker_embedding": ...}`. The older `compute_embeddings(name)` method does NOT exist on current `SpeakerManager` (don't add a "fallback" that calls it).

### Ollama option keys
Ollama's `/api/generate` uses `num_predict` to cap output tokens. **`max_tokens` is silently ignored.** Both `voice_agent/config.py` defaults and `voice_agent/services/llm/ollama.py` have been corrected; double-check any new LLM provider's option names against its actual API. Reflection handlers pass per-call `max_tokens` through `complete()`; the Ollama provider translates that to `num_predict` in the payload's `options` so the global voice cap (150) doesn't truncate JSON outputs.

### Ollama VRAM eviction between turns
With multiple Ollama models in play (the LLM **and** `nomic-embed-text` for RAG, both called every turn) and a 12 GB GPU shared with XTTS+Whisper, Ollama's allocator evicts the LLM between turns to make room for the embedder, then reloads it from disk on the next call — **~7 s cold-load every turn** even when the model would fit. The complete fix is three-part:

1. **`keep_alive: "30m"` in the LLM's `request_payload`** (`config/models.json`). Pins the LLM in VRAM across turns, no eviction.
2. **`options: {num_gpu: 0}` + `keep_alive: "30m"` in the embedder's `/api/embed` payload** (`services/memory/embedder.py`). Forces the embedder to CPU (~10 ms/embed for `nomic-embed-text`'s 270 MB — invisible). Frees ~0.8 GB GPU.
3. **`options: {num_gpu: N}` cap on the LLM** (`config/models.json`, currently `35` of ~48 layers). Without this, the LLM fills all available VRAM at load time, leaving no room for Whisper's transient workspace allocation during STT — STT fails with `CUDA failed with error out of memory` mid-conversation. Capping at 35 layers leaves ~1.5 GB GPU headroom for the agent's other CUDA tenants. Trade-off: ~1-2 s extra TFFT from more CPU offload, paid for in reliability.

Verify with `curl -s http://localhost:11434/api/ps`: the LLM should show `size_vram` ~80% of `size` (the rest on CPU), and the embedder should show `size_vram = 0` while still listed (lives in CPU RAM). `nvidia-smi --query-gpu=memory.free --format=csv,noheader` should show ≥1 GB free with everything loaded.

**Don't pin the embedder on GPU** — total demand exceeds capacity and you get `CUDA error: out of memory` on embedder spawn (see §12 "embedder OOM"). **Don't push `num_gpu` to max** either — STT fails on transient allocations (see §12 "Whisper STT OOM").

### Browser stop control
The browser-side `onended` callback resets `dbg = {played: 0, scheduled: 0, ...}` after emitting `audio.utterance_done`. Sibling sources whose `onended` fires microseconds later would re-emit `audio.first_played` / `audio.utterance_done` with `received=0, scheduled=0, played=1` — except the emit is gated on `dbg.scheduled > 0`. **Keep that gate** or you get ~50 stale events per utterance and a polluted timeline.

### XTTS missing punctuation
If a fragment fed to `inference_stream` doesn't end with `.!?…¡¿`, XTTS' GPT emits EOS before fully rendering the last word. `_stream_impl` appends a `.` if the fragment lacks terminal punctuation. **This is in addition to** the `_smooth_tail` fade — both fixes are needed: the `.` keeps the audio data complete, the fade keeps the perceived ending clean.

---

## 10. Recipes — "how to safely change X"

### Add a new TTS provider that streams
1. Implement `TTSProvider` (`contracts/tts.py`). Set `streaming = True`.
2. Make sure `synth_stream(text_iter)` actually yields chunks **as they're produced**, not after the whole utterance is rendered. Otherwise streaming is in name only and you re-introduce the 10 s first-audio latency.
3. If your engine has the "abrupt last word" issue (most non-streaming-trained TTS engines do), apply the same buffer-and-smooth-tail pattern from `xtts.py`.
4. Add the entry point + `_BUILTINS` registration (§2). Add to `tests/test_smoke.py:test_registry_resolves_builtin_providers` and `test_builtin_service_modules_import`.
5. Add a mock-based test mirroring `test_xtts_streaming_pipeline_with_mock_model` — real engines are too heavy for CI.

### Change first-audio latency
The bottleneck stages, fastest path (current default = Qwen2.5-14B-Instruct-Q4_K_M):
1. **STT (faster-whisper distil-medium.en, fp16 CUDA)** ≈ 0.3–0.6 s for a 2 s utterance.
2. **LLM first sentence (Ollama Qwen2.5-14B-Instruct-Q4_K_M, partial GPU)** ≈ 0.7–1.8 s **warm** (`num_gpu: 28` of 48 layers on a 12 GB card; Q4 weights are ~187 MB/layer vs ~152 MB for Q3, so fewer layers fit in the same envelope). Cold-load from disk is ~7 s — guard with `keep_alive: "30m"` in `request_payload` (see §9). With Llama-3-8B fully on GPU, this stage was 0.3–0.5 s; the hit is the cost of a bigger model + partial CPU offload, paid back in instruction-following and Q&A quality. **Do not "upgrade" to `qwen3:14b`** — the 14B size is a single hybrid model: thinking-on by default (emits `<think>…</think>` blocks that take TTFT to 5–15 s; the spoken-output stripping in `services/graph/extraction.py` is for safety, not latency), and with thinking off it performs roughly on par with Qwen2.5-14B-Instruct per Qwen's own model card. There is no `Qwen3-14B-Instruct-2507` variant — that suffix exists only for the 4B / 30B-A3B / 235B-A22B sizes. The real Qwen3 step-up at this VRAM tier is the MoE `qwen3:30b-a3b-instruct-2507` (3B active params), which can fit a 12 GB card with aggressive expert offload, but is unproven for this agent's latency budget — treat as experimental.
3. **TTS first chunk (XTTS-v2 on RTX 4070 SUPER, `stream_chunk_size=20`)** ≈ 0.5–0.9 s warm.
4. **Network + browser scheduling (`FRESH_HEAD_MS`)** ≈ 0.5 s by design.

Short of changing models, the only knob that doesn't cost quality is `stream_chunk_size` on XTTS — smaller values get the first chunk out faster but multiply the per-chunk overhead. Do not lower `FRESH_HEAD_MS` to <0.3 s without testing on the actual phone-over-LAN target — under-headroom is what caused "TTS starts from the middle" in the first place. **Don't drop `keep_alive` below 5 minutes** — cold-load is far worse than partial offload (see §12 "Ollama eviction between turns").

### Change barge-in sensitivity
Tunables in `voice_agent/agent.py.__init__`:
- `interrupt_min_duration` (default 1.0, configurable in `config/models.json` as `agent.interrupt_min_duration`) — required speech-above-threshold seconds before barge-in fires.
- `energy_threshold` (default 0.015 RMS, env `VOICE_AGENT_ENERGY_THRESHOLD`) — absolute energy floor.
- `energy_multiplier` (default 3.0, env `VOICE_AGENT_ENERGY_MULTIPLIER`) — dynamic threshold = `max(energy_threshold, ambient_energy * energy_multiplier)`. Higher = fewer false positives, more user speech needed.
- `ambient_alpha` (default 0.05, env `VOICE_AGENT_AMBIENT_ALPHA`) — EMA factor for ambient noise estimation.

Don't disable barge-in as a workaround. Find the underlying signal cause (room noise floor, mic AGC behavior, self-barge-in from speaker into mic).

### Tighten end-of-utterance latency (Silero EOU)
The default energy-only EOU finalises ~`silence_timeout + post_speech_grace` ≈ 0.9 s after the last voiced frame. Setting `agent.eou_provider = "silero"` (in `config/models.json`, or env `VOICE_AGENT_EOU_PROVIDER=silero`) consults the loaded Silero VAD on each chunk and finalises after `agent.eou_hangover_s` (default 0.3 s) of consecutive non-speech predictions — saves ~400-600 ms of perceived turn latency on a typical room.

**The during-TTS branch (barge-in detection) STAYS on energy** in either mode — Silero would need separate tuning to suppress self-barge-in from speaker bleed and the project's hard rule is that this branch must be reliable.

Important constraints that took a debugging session to discover:
- Silero requires a **`torch.Tensor` of exactly 512 samples at 16 kHz** (256 at 8 kHz). Numpy arrays raise `RuntimeError("Expected Tensor")` from inside the TorchScript graph; non-512 lengths raise `ValueError`. The agent's `_silero_eou_predict` (`voice_agent/orchestrator/listen_loop.py`) slices the trailing 512 samples of each 1600-sample tick and wraps as `torch.from_numpy(...)` before calling the model. If you're tempted to "simplify" by passing the whole chunk or a numpy array, you'll silently break the feature — the surrounding `try/except Exception: return None` will swallow every call and the listen loop falls back to energy on every tick. Test: `tests/test_smoke.py:test_silero_eou_predict_wraps_torch_tensor_at_512_samples`.
- Silero is consulted only while `speaking or aggregator` is True (the listen loop gates the call). Long idle silences don't pay the ~1-3 ms / chunk cost.
- `agent.eou_hangover_s` is the trailing-silence ceiling; the energy timeout (0.9 s) is still the safety net — whichever fires first wins. Drop `eou_hangover_s` below ~0.2 s only after testing on your room; some users have natural mid-sentence pauses that long.

### Add an event to the event-sink timeline
`voice_agent/events.py:emit(src, evt, **data)`. Use a stable namespace prefix (`server.`, `browser.` for browser-emitted, `user.` for user-marked). Browser-supplied event names are auto-prefixed with `browser.` server-side (transport handler) so a buggy client can't claim to emit a `server.<x>` event.

The JSONL sink writes one event per line on a background thread with a 4096-deep queue. **Don't make `emit()` block on I/O** — the sink design assumes `emit()` is sub-microsecond. If you need an emit that does I/O, post to a separate queue.

### Change the audio chunk size
- Browser-transport slice size is `int(rate * 0.1)` in `play_audio`. Smaller → more frames per second → more WS overhead. Larger → coarser barge-in stop granularity.
- Server-side pacing (`pump_out`) is `target_interval = duration * 0.5`. Don't make this 0 — bursting all chunks at once is what caused Web Audio to drop earliest sources for old responses.

---

## 11. Privacy floor

The project has a **§15.6/§16.4 privacy floor**: features that record, persist, transcribe, or analyze user data must default OFF. Each such feature has an `enabled: bool = False` config flag plus an explicit provider name. Recorder, vision, emotion, journal, profile, event_sink — all opt-in.

When you add a new feature in this category, **default `enabled = False`** even if the user "obviously wants it on". The agent's boot path checks this flag first; provider config is silently swapped to a `null` provider when disabled.

---

## 12. Recently-fixed bugs (would be easy to re-introduce)

These are scars. Don't re-cut them.

| Bug | Symptom | Where it came from |
|-----|---------|--------------------|
| `_out_queue` drop-oldest | Agent's TTS started from middle of response | Used drop-oldest on the TTS slice queue. Long utterances overflow and lose the head. **Fix:** `maxsize=4096`, drop-newest with WARNING. |
| Streaming consumer on listen loop | Agent couldn't be interrupted mid-response | `_stream_response` ran on the listen-loop thread, blocking `record_chunk` polling for the response duration. **Fix:** worker-thread dispatch when buffer is thread-safe. |
| `_update_tts_state` race | Streaming generated audio but 0 chunks reached browser | Listen loop fired `_finish_tts_playback("completed")` between `_start_tts_playback` and the first `play_audio`. **Fix:** early-return if `_stream_future` is in flight. |
| `_finish_tts_playback("completed")` premature | Last ~500 ms / 1 s of response cut | Worker called `_finish_tts_playback` as soon as **producer** finished, not when **browser** finished playing. **Fix:** wait loop on `is_playback_active()` with `_tts_playing` short-circuit. |
| `_BROWSER_HEAD_START_S` mismatch with JS | Last 500 ms of every response cut | Server's `_playback_end_wall` didn't include the browser-side `FRESH_HEAD_MS` head-start. **Fix:** match the constants. |
| XTTS abrupt-end click | Last word "cut" / abrupt | XTTS streaming yields chunks that end at full amplitude with no decay. **Fix:** `_smooth_tail` 20 ms fade + 100 ms silence pad on the **last** chunk only. |
| `compute_embeddings` fallback | Bogus error on unknown speaker | The dead-code fallback masked the real "speaker dict shape changed" failure. **Fix:** explicit dict check, raise with available names. |
| `tts.tts_model` (wrong path) | `'TTS' object has no attribute 'tts_model'` | High-level `TTS` exposes the model at `synthesizer.tts_model`, not `tts_model`. Mock tests pass anyway because MagicMock auto-creates attrs. **Fix:** `_xtts` property + mocks updated. |
| `_speak_response` dedup-then-skip | Streaming dedup didn't actually skip | The audio was already on the wire by the time we knew it was a duplicate. **Fix:** log-only "🔁 streaming repeated" — can't be fixed structurally. |
| `cfg.tts.extras` dropped | Provider-specific TTS keys silently ignored | Agent's tts_cfg only forwarded `model_name` + `use_gpu`. **Fix:** `{**cfg.tts.extras, ...}` merge with top-level keys winning. |
| Ollama `max_tokens` ignored | LLM produced unbounded responses despite the "150" config | Ollama's API uses `num_predict`, not `max_tokens`. **Fix:** translate the key in defaults + provider template + `config/models.json`. |
| Browser `onended` storm | ~50 stale `utterance_done` events per turn | `onended` callbacks for sibling sources fire after `dbg` reset and re-trigger the emit path. **Fix:** gate emits on `dbg.scheduled > 0`. |
| Post-TTS ambient reset to None | First word of the user's reply was the only thing transcribed (e.g. full sentence → "yourself.") when the user replied immediately after the agent finished | The `_pending_tts_flush` branch in `_run_streaming_loop` did `self._ambient_energy = None`. The first chunk after `post_tts_cooldown` then became the new ambient baseline — and since the user was already mid-sentence, that baseline was voice-RMS, not silence-RMS. `dynamic_threshold = 3 * voice_RMS` sat above normal speech and silently dropped most syllables; only emphasized sentence-final words crossed and were aggregated. **Fix:** snapshot `_ambient_energy` at `_start_tts_playback` (only on a fresh start, not back-to-back) into `_pre_tts_ambient`, and restore from it on flush. Test: `test_post_tts_flush_restores_pre_tts_ambient_not_zeroed`. |
| Post-TTS cooldown dropped first ~0.6 s of replies | When the user replied immediately after the agent stopped, the head of the sentence was missing from the STT transcript (e.g. "Tell me about yourself" → "herself."). | The `if self._tts_resume_time: continue` block in `_run_streaming_loop` pulled mic chunks off `_in_queue` and discarded them for `post_tts_cooldown` (default 0.6 s) after every TTS. The cooldown originally existed as defence-in-depth against TTS-tail bleed when no AEC was available. **Fix:** removed the cooldown entirely — `post_tts_cooldown`, `_tts_resume_time`, and the early-continue block. Browser-side AEC (`getUserMedia({echoCancellation: true})` in `static/index.html`) is now the front-line defence against self-hearing; see `MODULARIZATION_PLAN.md` §future-priority #2. The snapshot-ambient fix above means the loop's threshold is correct from chunk 1 post-TTS, so no warm-up window is needed. **Side effect to know about:** `_finish_tts_playback("pre_tts")` (the back-to-back-TTS re-entry path) used to set only `_tts_resume_time`; it now sets `_pending_tts_flush=True` along with the `completed`/`error`/`shutdown` reasons. Net effect on the listen loop is similar to the old chunk-discard at the boundary, but if you re-add a per-transport cooldown later for non-browser paths, restore the `pre_tts` arm separately. **Open risk:** non-browser transports (the local Rust audio path, future telephony adapters) lose the cooldown's defence-in-depth and currently have no AEC fallback — gate any new transport on either AEC support or restoring the cooldown as a per-transport opt-in. |
| Reflection JSON truncated mid-string | `WARNING: relationship_memo reflection produced invalid JSON, keeping previous (Unterminated string starting at: line 8 column 50)` (and same on `_update_user_profile` / `_update_agent_beliefs` / `_consolidate_persona`). | All reflection handlers used the LLM's global `num_predict: 150` (right for voice replies' 1-3 sentence rule) — but JSON memo / beliefs / profile outputs need 1500-3000 tokens, so the model output got cut mid-string and the JSON parser failed. Schema validation kept the previous file (so no data corruption), but the reflection silently never landed. **Fix:** added `max_tokens` keyword to `LLMProvider.complete()` contract; Ollama provider translates it to per-call `num_predict` override; reflection handlers pass `_REFLECTION_MAX_TOKENS = 2000` (or `_CONSOLIDATION_MAX_TOKENS = 3000` for the dual-file consolidation path). Voice path leaves `max_tokens=None` and inherits the tight 150 cap. Test mocks needed `**kwargs` on their `complete()` shim so they don't TypeError on the new keyword. |
| Ollama eviction between turns | Every turn paid a ~7 s LLM cold-load, even though the model had been running seconds earlier. | Both the LLM and the embedder (`nomic-embed-text`) compete for VRAM in Ollama's allocator. With XTTS+Whisper also resident on the GPU, the embedder's per-turn call evicted the LLM, which then reloaded from disk on the next call. **Fix:** explicit `keep_alive: "30m"` in the LLM's `request_payload` (`config/models.json`) AND on the embedder side. See §9 "Ollama VRAM eviction between turns" for verification recipe. |
| Embedder CUDA OOM after pinning | `OllamaEmbedder returned HTTP 500: llama runner process has terminated: CUDA error: out of memory` whenever the agent tried to embed (i.e. on every user turn for RAG), with `keep_alive: "30m"` set on both the LLM and the embedder. Conversations still persisted (the store has a fallback for a missing embedder), but semantic recall was effectively dead. | First fix above (pinning both on GPU) over-allocated. With 12 GB total: XTTS ~5 + Whisper ~1.5 + Qwen2.5-14B-Q3_K_M ~7-8 + `nomic-embed-text` ~0.8 = ~14-15 GB. The LLM is pinned, then the embedder's spawn `cudaMalloc` fails. **Real fix:** add `options: {num_gpu: 0}` to the embedder's `/api/embed` AND `/api/embeddings` payloads — forces it onto CPU. `nomic-embed-text` on CPU is ~10 ms/embed, invisible vs the agent's other latencies. Frees ~0.8 GB GPU AND eliminates eviction races between LLM and embedder. The lesson: on a single 12 GB GPU shared with TTS+STT+LLM, the embedder is the right thing to push to CPU first — it's small, infrequent, latency-tolerant. |
| Whisper STT OOM on transient allocation | `❌ Transcription failed: CUDA failed with error out of memory` mid-conversation, after pinning the LLM with `keep_alive: "30m"`. The fix above (pushing the embedder to CPU) freed 0.8 GB but the LLM then occupied that headroom too — `nvidia-smi` showed 28 MiB free, and Whisper's per-call activation workspace (~200-500 MB) couldn't allocate. | **Note: this entry describes the pre-MoE-migration Ollama era. With the current `llama-server` + `--n-cpu-moe 48` arch, residency is fixed at load time at ~3 GB GPU and `num_gpu` is no longer a runtime knob (`config/models.json` has no such field). Whisper has comfortable headroom by construction. Read the rest of this entry as historical fix notes for an Ollama-based deployment.** Pinning a model on GPU isn't the same as **bounding** its VRAM use — Ollama's auto layer-split fills as much VRAM as it can. Whisper and XTTS use CUDA workspace dynamically per inference; with ~0 free VRAM, ctranslate2 (Whisper's runtime) fails on the first big allocation. **Ollama-era fix:** explicitly cap LLM GPU residency with `options: {num_gpu: <N>}` in `request_payload`, where `<N>` is tuned to leave ~1.5-2 GB GPU free for transient STT/TTS workspace. Cost: ~1-2 s extra TTFT from CPU prefill on the offloaded layers. The number is hardware- AND quant-specific. Historical values for Qwen2.5-14B (48 layers): `35` of 48 for `qwen2.5:14b-instruct-q3_K_M` (~152 MB/layer); `28` of 48 for `qwen2.5:14b-instruct-q4_K_M` (~187 MB/layer — Q4 layers are bigger, so fewer fit in the same VRAM envelope, hence the lower count). For a different model or GPU on Ollama, tune until `nvidia-smi --query-gpu=memory.free --format=csv,noheader` shows ≥1 GB free with the agent fully loaded. The `--n-cpu-moe N` flag in llama.cpp supersedes this entire dance. |
| Profile-as-ground-truth projection | Every agent reply on a multi-turn session referenced the same one or two `recurring_concerns` from `voice_agent_data/profile.json` (e.g. "feeling overwhelmed by choices"), regardless of what the user actually said in the turn — the user could plainly contradict it ("I don't really feel overwhelmed") and the next reply would still riff on the profile claim. **Header reframing alone wasn't enough**: even after switching to "Background notes…", a 14B model kept opening with "you mentioned feeling overwhelmed by choices" on unrelated user turns. | The `_assemble_system_prompt` rendered the profile JSON as a high-attention section, the persona core's "Reference earlier turns when relevant" instruction told the LLM to pull from it, and the profile reflection prompt (`_update_user_profile`) was permissive enough that a 2-turn "Hello?" session got memorialized as `recurring_concerns: ["Uncertainty and overwhelm"]` — then carried forward indefinitely. **Three-part fix:** (1) reframed the section header to `# Background notes about the user (use only when directly relevant; the user's current words always take precedence)`; (2) rewrote the persona core's Memory section in `config/persona_core.md` to lead with "above all else, respond to what the user just said in this turn", explicitly forbid opening with "you mentioned" unless they just did, and require live words to win over notes — making the persona core file the single configurable source of truth for the precedence rule rather than splitting it between code and config; (3) tightened `_update_user_profile`'s prompt with explicit numbered rules requiring traceable user statements, encouraging sparse profiles, refusing to infer preferences from a single mention — so a future poisoned profile is much less likely to be rebuilt from a chatty session. The original `# What I know about the user` framing made the LLM defend the profile entries; the new framing makes the LLM defer to the live transcript. **Companion action:** if a poisoned `profile.json` is already on disk, `rm voice_agent_data/profile.json` once to clear it; the next session boots clean and the rebuilt profile (under the tightened reflection prompt) starts sparse. |
| Session-end teardown took ~5 minutes after disconnect | Reflection handlers ran one-by-one with the LLM in its live-conversation configuration (`num_gpu=35` to leave Whisper/XTTS workspace headroom, see "Whisper STT OOM" above). With 5 handlers each generating up to 2000 tokens at the partial-offload rate (~20 tok/s), per-handler wall time hit 60-100 s and the total session-end window approached 7-8 minutes. | The conservative live-conversation config is the right choice while the user is connected, but at session-end nothing else needs the GPU. **Fix:** new `_free_vram_for_reflections()` runs once at session-end before the handler loop — calls `tts.teardown()` and `stt.teardown()` to free ~6.5 GB GPU, then `llm.prewarm_for_reflections()` to trigger an Ollama model reload at `num_gpu=-1` (all layers on GPU). 5 handlers each then run at ~40-50 tok/s instead of ~20 — total session-end drops from ~5 min to ~2.5 min. The ~7 s LLM cold-reload is paid back many times over by the speedup. **Contract:** `prewarm_for_reflections()` is an optional method on the `LLMProvider` Protocol with a default no-op — non-Ollama providers (cloud APIs, etc.) inherit the no-op and the `_free_vram_for_reflections` call still works. **Idempotence:** the existing `_teardown_providers()` runs after the handler loop and re-calls `tts.teardown()` / `stt.teardown()` — both providers' teardown is safe to call twice. **Post-migration note:** with the current `llama-server` + `--n-cpu-moe 48` arch, residency is fixed at load time and there is no `num_gpu=-1` reload path. `LlamaCppOpenAIProvider.prewarm_for_reflections` only sends a 1-token POST to keep the connection warm; reflections run at the same throughput as live conversation (~30 tok/s). The TTS/STT teardown still helps because long-context reflection handlers' KV cache pressure can compete with the CUDA workspace those services hold. The "2-3× speedup" claim above only applied to the Ollama config. Test: `test_free_vram_for_reflections_tears_down_tts_stt_then_prewarms_llm`. |
| Browser WS drop hung the streaming worker for ~120 s | If the WebSocket dropped mid-TTS and the browser couldn't reconnect, the agent's streaming worker waited up to `_STREAM_PLAYBACK_DRAIN_DEADLINE_S = 120 s` for `is_playback_active()` to flip — because `_playback_end_wall` was still in the future and `play_audio` kept advancing it as new chunks arrived. | **Fix:** `_BrowserAudioBuffer._client_connected` flag, gated inside the same `_playback_lock` as the wall update. `_handle_websocket` flips True at entry and False on exit (also drains `_out_queue` and `_control_queue` so a reconnected client doesn't receive stale audio or a stale `stop` command from before the drop). `play_audio` early-returns when not connected — drain wait sees False on the next 50 ms poll and the worker exits cleanly. Test: `test_browser_play_audio_drops_when_no_client_connected`. |
| RAG echo amplification (small model) | Llama-3-8B copied its own past greetings verbatim, turn after turn, when the recall layer surfaced them as exemplars. | The recall block prepended past turns as `- (assistant) Hello again! …`, which an 8B model treated as templates to copy. Each emitted greeting got embedded into `memory.db` and then resurfaced by cosine similarity on any subsequent open-ended user turn — self-reinforcing copy loop. **Fix:** in `_build_llm_messages_async`, drop role tags from bullets, split user-turn vs assistant-turn recall into two sections with different framing ("Things the user has said before" vs "Positions or observations you formed in earlier turns — build on them, do not restate them"), and lead with an explicit synthesis instruction. The retrieval pipeline (k, similarity floor, dedup) is unchanged; only the prompt presentation changed. Larger models (Qwen2.5-14B+) resist the loop without the reframing, but the change costs nothing on bigger models and saves the smaller ones. |
| Rolling-memory trim counted system prompt against `max_chars` | Agent appeared to ignore every user message: replies were generic openers ("Sure, what's on your mind?") or echoed RAG-recalled content from prior sessions; identical assistant text repeated verbatim across turns. Manifested when persona_core grew past `max_chars` (2826 chars vs `max_chars=2000`). | `ConversationMemory._trim_locked` summed **all** messages including the system prompt against the budget. With persona_core (2826 chars) > max_chars (2000), every newly-added user/assistant message was popped immediately by the loop until only `[system]` remained. The LLM was sent `[system, optional_RAG_prefix]` with **zero user message** and just generated a continuation, dominated by whatever stable context it could see. **Fix:** `_trim_locked` now sums only `self._messages[index:]` where `index = 1` if a system prompt is at index 0 — system prompt is exempt; rolling buffer is still bounded. **Companion fix:** bumped `max_chars` 2000→4000 in `config/models.json` so the rolling history budget is realistic (~5-10 recent turns). Tests: `test_conversation_memory_does_not_trim_user_when_system_prompt_exceeds_max_chars` + `test_conversation_memory_trim_still_caps_long_rolling_history` (with freshness check that the newest message survives). **Asymmetry:** only the system message at index 0 is exempt — replayed-from-store system messages (added later via `add_system`) ARE subject to the trim, intentionally. |
| Layer 4 (memo) projection — same bug as profile, in a different layer | After the profile-as-ground-truth fix landed, the same projection failure mode reappeared via Layer 4 (`relationship_memo.json`): `agreed_conventions[0]` literally said "You test how well I'm paying attention by asking 'what do you know about me?'" and a `shared_themes` entry called "testing attention and memory" — themes seeded from a single session, then carried forward and projected onto every future turn. | The Layer 3 fix reframed the profile section header but the memo section header was just `# Our shared context` — no precedence guard, no signal that the LLM should defer to the user's live words. The reflection writer also had no traceability rule for memo entries. **Three-part fix:** (1) reframed the memo header to match Layer 3 — `# Shared context from prior sessions (use only when directly relevant; the user's current words always take precedence)`; (2) added schema requirement `shared_themes[].last_seen_count: int` and a post-filter (`_filter_memo_payload`) that drops anything < 2 distinct sessions; (3) tightened the memo reflection prompt with explicit numbered rules requiring traceable conventions and refusing one-shot themes. Same shape as the §12 profile fix; same lesson: every persona section that gets prepended to the system prompt needs the same precedence guard, and every reflection writer needs traceability rules. |
| Beliefs reflection had no literal-quote requirement | `agent_beliefs.json` accumulated 10 melancholic / "wistful" opinions in one session on shaky evidence ("I'm increasingly drawn to games that feel emotionally weathered"). The agent then read these on every turn and the conversational register collapsed into pastiche. | The Layer 2 schema and stoplist filter caught technical leaks but not register collapse. With Qwen3-30B's stronger instruction-following, the beliefs layer had become a self-amplifying poetry generator — each session read the file, riffed on the same tone, wrote more of the same. **Fix:** added a `quote: str` field to the opinion schema — a 4-30 word literal substring of the transcript that triggered the opinion. Post-filter `_filter_belief_payload_with_quote` runs the existing stoplist filter then drops opinions whose `quote` isn't a case-insensitive substring of the transcript. Strongest single guard against confabulated personality content. **Defensive fallback:** when transcript is empty, drop everything that even has a `quote` key — prevents callers (e.g. unit tests) from silently passing through unvalidated opinions. |
| Persona-core read asymmetry: non-list `opinions`/`self_observations` survived corrupt | A `agent_beliefs.json` with `"opinions": "this should be a list"` (string instead of list) lingered across sessions: the read path logged a warning and rendered empty for that section, but never quarantined the bad file. Every session boot logged the same warning; no auto-recovery. | Three of the four read-side checks in `_read_agent_beliefs_for_prompt` correctly called `_quarantine_corrupt_file` (parse error, non-dict root, AND now non-list field), but the original code's non-list check just warned and returned `[]`. Asymmetric with the parse-error / non-dict-root paths. **Fix:** changed both `opinions` and `self_observations` non-list paths to call `_quarantine_corrupt_file` and return `""` — same as the other corruption paths. Test: `test_persona_quarantines_when_opinions_is_not_list`. |
| Per-turn graph entity extraction stole 1-2 s of next-turn LLM time | When `cfg.graph.extract` was on with a real graph provider, every turn fired `GraphExtractor.extract_and_upsert(user, assistant)` fire-and-forget on the asyncio loop — but the LLM call to extract entities held the model busy for 1-2 s after each turn, contending with the **next** user turn's TTFT. The contention was invisible in single-turn benches and invisible in JSONL events, but caused inconsistent per-turn latency in real conversations. | `cfg.graph.extract` and `cfg.graph.inject` defaulted to `True` despite `cfg.graph.provider` defaulting to `"null"` (the runtime gate `graph_provider != "null"` saved most users). The moment a user flipped provider to `sqlite`, both extract and inject lit up automatically. **Fix:** flipped both defaults to `False` in `GraphConfig` and `DEFAULT_MODEL_CONFIG_DICT["graph"]`. Single-user voice agents typically don't need entity disambiguation; embeddings + (optional) BM25 + recency cover "what do we know about X" at zero next-turn cost. Re-enable explicitly when there's a concrete entity-disambiguation use case (multi-person household, work assistant with project namespacing). |
| Reflection scaffold drift across handlers | `_update_user_profile` and `_update_relationship_memo` wrote inline (`tmp.write_text` + `tmp.replace(path)`), while `_update_agent_beliefs` and `_consolidate_persona` used the shared `_atomic_write_json` helper. Drift had begun even though the helper existed. Future schema or post-filter additions would have had to land in N places. | The 5 reflection handlers shared the same 9-step scaffold (gate → gather transcript → read current → build messages → LLM → finish_reason → strip fences → json.loads → isinstance → atomic write) but each implemented it inline. **Fix:** introduced `_run_reflection(name, cfg, enabled, path, build_messages, success_emoji, post_filter, max_tokens)` runner. The three JSON handlers (profile / beliefs / memo) collapsed to ~30-line wrappers each supplying just the `build_messages` closure and optional `post_filter`. Journal handler stays bespoke (markdown output); `_consolidate_persona` stays bespoke (dual-file output). All paths now go through `_atomic_write_json`. **Future invariant:** any new reflection handler MUST go through `_atomic_write_json`; never re-introduce inline `tmp.replace(path)` writes. |
| Voice replies cut mid-word at the 150-token cap | "The goal isn" — LLM stream ends mid-sentence with no log to correlate. Two distinct triggers seen in logs. | (a) Markdown formatting (`**bold**`, `- ` bullets, `### ` headers) burned ~30-50 of the 150-token voice budget on syntax the listener never hears. (b) Even without markdown, the model adopted a "one-sentence-per-paragraph" dramatic style, burning ~24 tokens per response on `\n\n` separators. (c) `finish_reason: "length"` was silently ignored by the streaming consumer — operator had no signal that the cap fired. **Three-part fix:** `MarkdownStripper` in `voice_agent/streaming.py` strips inline markers (`*`, `` ` ``) and line-prefix markers (`#+ `, `[-+*] `, `\d+[.)] `, `> `) AND collapses `\n\n+` → single `\n`, all before text reaches `sentence_buf` / TTS / `spoken_parts` / `round_text_parts`. Persona core's voice-rules clause rewritten: positive framing ("write only what should be spoken, in flowing prose") instead of negative ("no markdown"), with explicit guard against numbered/bulleted checklists. `openai_compat._stream_impl` now tracks the final `finish_reason` and on `"length"` logs `🛟 LLM truncated reply at max_tokens` + emits `llm.length_truncated` to the events bus. Voice-cap stays at 150 — these fixes recover ~30-50 tokens of budget without raising it. Persistent stripper-detected drift also emits `llm.markdown_stripped` (one-shot per turn). Tests: `test_markdown_stripper_*` (20+), `test_openai_compat_warns_on_finish_reason_length`. |
| STT `.en` checkpoint vs non-English language crashed mid-conversation | `--language ro` against the default `distil-medium.en` model: agent boots cleanly, then whisper hard-crashes on the first user turn with an opaque error from inside the lib | English-only Whisper checkpoints (`distil-medium.en`, `medium.en`, `small.en`, `base.en`, `tiny.en`) cannot transcribe non-English. Original code accepted the mismatch and let the underlying lib fail at first transcribe call — worst possible failure mode for a voice agent (boots fine, dies the moment user speaks). **Fix:** preflight check in `FasterWhisperSTTProvider.setup()` raises `RuntimeError` if `model_name.endswith(".en")` and `language` is non-None and != `en`. Empty-string language normalises to `None` (auto-detect) so a config-file `"language": ""` doesn't smuggle `""` into `transcribe(language="")`. Test: `test_faster_whisper_raises_on_en_model_with_non_en_language`. |
| XTTS unsupported language wasted ~5-8 s of model load before failing | `--language ro` against XTTS-v2: load completed (CUDA init, weights pulled from disk), then synth crashed with cryptic error from inside the TTS lib | XTTS-v2's checkpoint supports a fixed 17-language set (en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, zh-cn, hu, ko, ja, hi). Romanian and others trigger a deep-stack failure with no actionable error. **Fix:** preflight in `XttsTTSProvider.setup()` validates `self._language` against the static `_XTTS_V2_LANGUAGES` constant **before** `_load` (saving the load on rejection); raises `RuntimeError` with the supported list and a Piper recommendation for unsupported codes. Post-load `_resolve_supported_languages` re-check still runs as a safety net for the rare case where the loaded model exposes a different list (newer/patched checkpoint). Tests: `test_xtts_preflight_rejects_unsupported_language_before_model_load` (proves the check fires before model construction by stubbing `TTS` to raise), plus the two `_resolve_supported_languages` tests. |
| Mic INFO heartbeat hid the conversation | `📥 mic last 20 frames: peak 0.000, avg RMS 0.000, queue depth 0/100` fired ~once per second at INFO, drowning `🤖 AI:` and other turn-relevant logs | Original log was a sanity check during early development. The `📥 mic-queue full, dropping oldest` WARNING right above it (`browser.py:374`) covers backpressure — the only critical mic-path signal. The per-second INFO chatter was pure noise. **Fix:** demoted to `LOGGER.debug`. Set `VOICE_AGENT_LOG_LEVEL=DEBUG` when troubleshooting "agent isn't hearing me" to get the per-second peak/RMS/queue-depth telemetry back. |
| Reflection writes left no forensic trail | Beliefs / profile / memo files changed between sessions but evaluating whether the LLM-driven consolidation was actually any good required manually `diff`ing files at random points; no signal in JSONL events about which reflections wrote, when, or by how much | The 5 reflection handlers funnel through `_atomic_write_json` (per the invariant established in the entry above). **Fix:** that single chokepoint now also (a) snapshots the previous version to `<parent>/snapshots/<stem>/<UTC_TIMESTAMP_us><suffix>` (e.g. `voice_agent_data/snapshots/agent_beliefs/20260508T210015_004523Z.json`) before overwrite and (b) emits a `reflection.write` event with structured diff: `file`, `created` (bool, true on first write), `size_chars_delta` (int), and `<key>_before` / `<key>_after` for every top-level list-typed key. **Microsecond resolution on the timestamp** prevents same-wall-second collisions when `_update_agent_beliefs` runs immediately before `_consolidate_persona` at session-end. Snapshotting and event emit are best-effort: a corrupt prior file can't be parsed for diff, so the event reports `created=true` but the write proceeds. Tests: `test_atomic_write_json_snapshots_previous_and_emits_diff`, `test_atomic_write_json_two_snapshots_in_same_second`, `test_atomic_write_json_continues_when_prior_file_corrupt`. **Inspection recipe:** `diff voice_agent_data/snapshots/agent_beliefs/{old,new}.json` for content; `grep '"evt":"reflection.write"' voice_agent_data/events/session-*.jsonl \| jq -c '.data'` for batch-analysis of write rates / size deltas. |
| Implicit `_tts_playing` flag scattered across files | The boolean was set/cleared from two methods in `tts_state.py` and read in many places (streaming consumer drop-guards, listen-loop barge-in branch, `_update_tts_state` race guard). Adding new features (idle scheduler, proactive injection, mid-stream self-revision) required either coupling to those reads or adding more implicit flags. Several §3 / §12 race scars came from getting the read/write timing of this exact flag wrong. | **Fix:** introduced `voice_agent/orchestrator/turn_state.py:TurnStateMachine` (8-state FSM: IDLE / INGESTING / VERIFYING / TRANSCRIBING / DRAFTING / SPEAKING / BARGED / REFLECTING). Permissive adjacency — any → any allowed — because the strict version crashed legitimate audio-path recovery routes (back-to-back TTS, `_pre_tts` re-entry). Self-transitions are silent no-ops. Lock-free reads via `current` property. `_tts_playing` migrated from a stored attribute to a read-only `@property` in `TTSStateMixin` that returns `self._turn_state.current is TurnState.SPEAKING`. The two writes in `tts_state.py` (`_start_tts_playback`, `_finish_tts_playback`) became `transition(SPEAKING)` / `transition(BARGED)` / `transition(IDLE)`. Dozens of read sites unchanged. Listen-loop fires INGESTING / VERIFYING / TRANSCRIBING / DRAFTING / IDLE; lifecycle brackets the session-end batch with REFLECTING / IDLE. New `TurnTimingTracker` subscribes and emits `turn.timing_summary` per turn with per-phase ms — the operator finally gets a structured per-turn latency breakdown without manual instrumentation. **Future invariant:** any new state-mutating call site goes through `transition(...)`, never a parallel implicit flag. The strict-adjacency wrapper is reserved for when a second consumer (idle scheduler / proactive injection) lands; until then, permissive is correct. Tests cover transition order, recursive subscriber bus-event ordering, BARGED → IDLE no-spurious-event, and end-to-end exact-sequence on the listen-loop success path. |
| Reflections poisoned by low-confidence drafts | A single chatty session could seed a persistent profile/belief claim that survived consolidation. The LLM was sometimes uncertain in its own draft (low-probability tokens) but the schema/quote post-filters couldn't tell — they validate structure, not confidence. | **Fix:** logprob-derived confidence flows from `openai_compat` to the reflection layer. `OpenAICompatLLMProvider.last_confidence` (`{geo_mean_prob, min_prob, n_tokens}` or `None`) is populated from per-token logprobs after every `complete()` / `_stream_impl` call; `RoutingLLMProvider.last_confidence` forwards from the inner provider. Two thresholds in `_run_reflection`: `min_prob < 0.20` → SKIP write entirely (emit `reflection.skipped_low_confidence`); `min_prob < 0.45` → force the critic to run regardless of `agent.reflection_self_critique` flag. Snapshot the value into a local immediately after the draft `complete()` because the critic's own LLM call would otherwise overwrite the attribute. Production config sets `"logprobs": true` in `extra_payload` (NOT `top_logprobs`, which is the expensive bit); per-token logprobs alone cost ~0 extra server time and ~1.5 KB extra response per turn over loopback. Tests: `test_reflection_skips_persistence_when_confidence_critically_low`, `test_reflection_force_runs_critic_on_low_but_not_critically_low_confidence`. |
| TV / spouse / podcast voice triggered the agent | Anything above the energy threshold was treated as user speech; the listen loop ran STT and forwarded the transcript to the LLM regardless of who actually spoke. Every non-target utterance polluted the journal, beliefs, profile, and memo via the reflection pipeline. AEC + Silero VAD don't discriminate WHO is speaking. | **Fix:** speaker-verification gate at the `INGESTING → VERIFYING → TRANSCRIBING` FSM boundary. `voice_agent/contracts/speaker.py` defines the Protocol; `null` provider (default) is always-accepts; `ecapa` provider implements ECAPA-TDNN via speechbrain (~30 MB Apache-2.0 model, lazy-loaded so non-`[speaker]` installs aren't affected). Listen loop calls `_verify_speaker_sync(audio)` before STT; on reject, `transition(IDLE, reason="speaker-rejected")` and the utterance becomes a "ghost event" — no STT, no memory write, no reflection input. **Conservative-on-uncertainty contract** is mandatory: model not loaded, centroid missing, embedding extraction failed, verifier raised — all return True (accept). Locking the user out of their own agent is a worse failure mode than letting through a non-target utterance. **Latency caveat documented**: the verifier blocks the listen-loop thread for ~50-80 ms when ECAPA is enabled; mitigation (parallel verification + STT) is a future PR. **Enrollment**: `scripts/enroll_speaker.py <wav>` produces the centroid; refuses non-16-kHz audio rather than silently producing a corrupted centroid. Tests: 13 covering cosine helper, null verifier conservative-on-adversarial-input, ECAPA registry resolution, listen-loop reject path, listen-loop pass-through when disabled, listen-loop conservative-on-verifier-exception, enrollment CLI rc=0/1/2 paths. |
| LLM prefix-cache hit rate was 0% across turns | LLM F1 (insert volatile prefix at index 1, not 0) made the prefix structurally cacheable, but llama-server didn't actually reuse the KV across turns — `cache_prompt:true` per-request was missing, AND `--cache-reuse` / `--keep` weren't passed to the server. Persona prefill paid every turn (~80–180 ms TFFT). | **Fix (C1):** server-side `--cache-reuse 256 --keep -1` in `scripts/start_llm_server.sh`; client-side `cache_prompt:true` set ONLY on the streaming path (`openai_compat.py:_stream_impl` via `payload.setdefault("cache_prompt", True)`), NOT on `complete()` (the reflection handler path). **Critical asymmetry:** if `cache_prompt:true` had been set globally in `extra_payload`, every reflection LLM call would have asked the server to cache its own (different) prompt, evicting the conversation cache and undoing the entire C1 win on session resume. The streaming-vs-complete split keeps the reflection prompts on a "no-cache" path. `setdefault` (not direct assignment) lets a user override `cache_prompt:false` in extra_payload for debugging without a code change. Tests: `test_live_models_json_carries_whisper_flags`, `test_start_llm_server_uses_cache_reuse_and_keep_flags` (regex match so future operators using `--cache-reuse=256` syntax don't trip the wrong assertion), `test_streaming_path_sends_cache_prompt_but_complete_does_not`. **Verification recipe:** check llama-server response usage stats include `cached_tokens > 0` after turn 2; if not, the build doesn't honor the flag. |
| STT decode paid full beam-search cost on English voice turns | `WhisperModel.transcribe` defaults: `beam_size=5` beam search + `condition_on_previous_text=True` cross-turn priming + `without_timestamps=False` segment-time decoder head. For single-shot single-utterance voice turns this is wasted work (~80–150 ms STT decode). Three review rounds recommended overriding all three; never landed. | **Fix (C3):** `config/models.json` `stt.transcribe_options` adds `beam_size:1`, `condition_on_previous_text:false`, `without_timestamps:true`. Roughly halves STT decode wall-time on English; sits directly upstream of LLM TTFT so the savings compound with C1's prefix cache. **Quality nuance:** `beam_size=1` (greedy) loses ~1 % WER vs beam=5 on clean audio — imperceptible most of the time, more noticeable on noisy/accented input. `condition_on_previous_text=False` removes a turn-bleed hallucination path (was the §12 "RAG echo amplification" failure shape — the prior turn's transcript primed the next decode). `without_timestamps=True` skips the timestamp decoder head; we only consume `Segment.text`, not `.start/.end`. **Romanian asymmetry**: `models.ro.json` keeps `beam_size` at faster-whisper's default of 5 — Romanian diacritics (`ă/â/î/ș/ț`) need beam search to disambiguate, and Piper TTS dominates the ro latency budget anyway so the ~30–80 ms beam-search cost is not load-bearing there. Documented inline as a `_comment`. **Future caveat**: `without_timestamps=True` would have to be reverted if word-level barge-in (whisper-tiny streaming) ever lands. |

---

## 13. Where to look for a given concern

| Concern                              | Primary file                                          |
|--------------------------------------|-------------------------------------------------------|
| Class composition / state init       | `voice_agent/agent.py` (`HybridVoiceAgent.__init__`)  |
| Conversation flow, turn dispatch     | `voice_agent/orchestrator/listen_loop.py` (`_process_text`, `_run_streaming_loop`, `_handle_utterance`) |
| End-of-utterance detection (energy + Silero) | `voice_agent/orchestrator/listen_loop.py` (`_run_streaming_loop`, `_silero_eou_predict`) |
| Streaming pipeline                   | `voice_agent/orchestrator/streaming.py` (`_stream_response*`, `_enqueue_audio`, `_play_streamed_chunk*`) |
| TTS lifecycle / barge-in propagation | `voice_agent/orchestrator/tts_state.py` (`_start_tts_playback`, `_finish_tts_playback`, `_update_tts_state`) |
| Per-turn prompt building (RAG, graph, emotion, vision) | `voice_agent/orchestrator/prompt.py` (`_build_llm_messages_async`, `_emotion_hint_line`, `_vision_hint_line`) |
| LLM dispatch + tools                 | `voice_agent/orchestrator/prompt.py` (`_query_llm`, `_complete_with_tools`, `_dispatch_tools_into_messages`) |
| STT bridge (listen-loop → asyncio)   | `voice_agent/orchestrator/prompt.py` (`_transcribe_audio`) |
| Layered system prompt (persona core + beliefs + profile + memo) | `voice_agent/orchestrator/persona.py` (`_assemble_system_prompt`, `_read_*_for_prompt`) |
| End-of-session reflections (journal/profile/beliefs/memo/consolidation) | `voice_agent/orchestrator/reflections.py` |
| Provider lifecycle (load + teardown + run loop) | `voice_agent/orchestrator/lifecycle.py` (`_load_providers`, `_teardown_providers`, `run`, `_LoopThread`) |
| Audio-buffer Protocol surface        | `voice_agent/contracts/audio.py` (`AudioBuffer`)      |
| Browser transport (mic+speaker)      | `voice_agent/services/transport/browser.py`           |
| Browser-side audio playback (JS)     | `voice_agent/services/transport/static/index.html`    |
| XTTS provider                        | `voice_agent/services/tts/xtts.py`                    |
| Provider registry / discovery        | `voice_agent/registry.py`                             |
| Config schema + extras passthrough   | `voice_agent/config.py`                               |
| Conversation memory (thread-safe)    | `voice_agent/memory.py`                               |
| Cross-layer event timeline           | `voice_agent/events.py`, `voice_agent/services/events/jsonl.py` |
| Smoke tests (the only tests today)   | `tests/test_smoke.py`                                 |

---

## 14. Testing patterns

Real models (XTTS 1.9 GB, Whisper, Ollama) are too heavy to load in CI / smoke tests. Patterns used in `tests/test_smoke.py`:

- **Mock the `TTS.api.TTS` class via `sys.modules`** before importing the provider. See `test_xtts_streaming_pipeline_with_mock_model` for the canonical setup.
- **Patch `agent._streaming_supported` / `agent._stream_response`** with monkeypatch when testing turn dispatch — avoids spinning up real LLM/TTS.
- **Use timing assertions sparingly** — only when the test is verifying threading/concurrency behavior. The worker-dispatch test caps wait at 150 ms with a deadline-poll for the worker observation, not a fixed sleep.
- **Test both branches** for any code that has a streaming-vs-non-streaming fork. Several of the §12 bugs were caught by streaming-specific tests added when streaming was first turned on.

---

## 15. When in doubt

- **Before "fixing" a race or removing a check**: read §3 and §4 first. Several of those checks look defensive but are load-bearing.
- **Before adding behavior to the listen loop**: ask if it can run on the worker thread or the asyncio loop. The listen loop is the barge-in path; cycles spent there are cycles not spent polling for user speech.
- **Before changing a constant in `_BROWSER_HEAD_START_S`, `_TAIL_FADE_S`, or `_TAIL_PAD_S`**: re-read §4 and §9 and verify the JS counterpart still matches.
- **Before adding an `os.getenv` lookup**: prefer routing through `voice_agent/config.py` so all knobs have one home.
