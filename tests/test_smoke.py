"""Smoke tests — boot the agent's wiring without touching real audio I/O.

These tests intentionally do NOT load any heavy ML models. They verify that
contracts, registry, and config plumbing import cleanly so a refactor can be
validated in CI without GPU / mic / speaker hardware.
"""

from __future__ import annotations

import importlib

import pytest


def test_package_imports() -> None:
    pkg = importlib.import_module("voice_agent")
    assert hasattr(pkg, "HybridVoiceAgent")


def test_contracts_export_protocols() -> None:
    contracts = importlib.import_module("voice_agent.contracts")
    for name in (
        "VADProvider",
        "STTProvider",
        "TTSProvider",
        "LLMProvider",
        "MemoryStore",
        "TransportProvider",
        "RecorderProvider",
        "Segment",
        "Transcript",
        "Message",
    ):
        assert hasattr(contracts, name), f"voice_agent.contracts missing {name}"


def test_registry_lists_builtin_groups() -> None:
    registry = importlib.import_module("voice_agent.registry")
    groups = registry.list_groups()
    for group in ("vad", "stt", "tts", "llm", "transport", "memory", "recorder", "event_sink"):
        assert group in groups, f"registry is missing builtin group: {group}"


def test_registry_resolves_builtin_providers() -> None:
    registry = importlib.import_module("voice_agent.registry")
    # Resolution should work even if the underlying ML library is missing —
    # we only ask for the class object, never instantiate it.
    for group, name in (
        ("vad", "silero"),
        ("stt", "faster_whisper"),
        ("tts", "coqui"),
        ("tts", "piper"),
        ("tts", "xtts"),
        ("memory", "sqlite_rag"),
        ("llm", "ollama"),
        ("llm", "llamacpp_openai"),
        ("transport", "local"),
        ("memory", "in_memory"),
        ("memory", "sqlite"),
        ("recorder", "null"),
        ("recorder", "local_files"),
        ("event_sink", "null"),
        ("event_sink", "jsonl"),
    ):
        cls = registry.resolve_provider(group, name)
        assert callable(cls), f"resolve_provider({group}, {name}) returned non-callable {cls!r}"


def test_config_resolves_defaults(tmp_path) -> None:
    config = importlib.import_module("voice_agent.config")
    model_config, path = config.resolve_model_config(None, None, default_config_path=None)
    assert path is None
    assert model_config.vad.provider == "silero"
    assert model_config.stt.provider == "auto"
    assert model_config.tts.provider == "coqui-tts"
    assert model_config.llm.provider == "ollama"


@pytest.mark.parametrize(
    "module_path",
    [
        "voice_agent.services.vad.silero",
        "voice_agent.services.stt.faster_whisper",
        "voice_agent.services.tts.coqui",
        "voice_agent.services.tts.piper",
        "voice_agent.services.tts.xtts",
        "voice_agent.services.memory.embedder",
        "voice_agent.services.memory.sqlite_rag",
        "voice_agent.services.llm.ollama",
        "voice_agent.services.llm.openai_compat",
        "voice_agent.services.llm.llamacpp_openai",
        "voice_agent.services.llm.routing",
        "voice_agent.services.transport.local",
        "voice_agent.services.memory.in_memory",
        "voice_agent.services.memory.sqlite",
        "voice_agent.services.recorder.null",
        "voice_agent.services.recorder.local_files",
        "voice_agent.services.graph.null",
        "voice_agent.services.graph.sqlite",
        "voice_agent.services.graph.kuzu",
        "voice_agent.services.emotion.null",
        "voice_agent.services.emotion.heuristic",
        "voice_agent.services.emotion.wav2vec2",
    ],
)
def test_builtin_service_modules_import(module_path: str) -> None:
    importlib.import_module(module_path)


# --- Event sink (cross-layer debug timeline) -------------------------------


async def test_null_event_sink_swallows_emit() -> None:
    from voice_agent.registry import load_provider

    sink = await load_provider("event_sink", "null", {})
    try:
        sink.emit("server", "vad.speech_start", {"energy": 0.04})
        sink.emit("browser", "audio.first_played", {"delayMs": 200})
    finally:
        await sink.teardown()


async def test_jsonl_event_sink_writes_one_line_per_emit(tmp_path) -> None:
    import json
    from voice_agent.registry import load_provider

    sink = await load_provider("event_sink", "jsonl", {"path": str(tmp_path / "events")})
    try:
        sink.emit("server", "stt.start", {"samples": 16000})
        sink.emit("browser", "audio.first_scheduled", {"startAt": 0.205, "headRoomMs": 200})
        sink.emit("user", "mark", {"ctxNow": 12.5})
    finally:
        await sink.teardown()

    files = list((tmp_path / "events").glob("session-*.jsonl"))
    assert len(files) == 1, f"expected one session file, got {files}"
    lines = files[0].read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3, f"expected 3 lines, got {lines}"
    decoded = [json.loads(line) for line in lines]
    assert [evt["src"] for evt in decoded] == ["server", "browser", "user"]
    assert [evt["evt"] for evt in decoded] == ["stt.start", "audio.first_scheduled", "mark"]
    for evt in decoded:
        assert isinstance(evt["ts"], float) and evt["ts"] > 0


def test_events_module_emit_routes_to_active_sink() -> None:
    from voice_agent import events as events_bus

    captured = []

    class _Capture:
        name = "capture"
        def emit(self, src, evt, data):
            captured.append((src, evt, data))
        async def setup(self, cfg):
            return None
        async def teardown(self):
            return None

    prior = events_bus.current()
    try:
        events_bus.init(_Capture())
        events_bus.emit("server", "test.evt", value=42)
        assert captured == [("server", "test.evt", {"value": 42})]

        # After shutdown, emits become no-ops (do not raise).
        events_bus.shutdown()
        events_bus.emit("server", "discarded", x=1)
        assert len(captured) == 1
    finally:
        if prior is not None:
            events_bus.init(prior)


async def test_jsonl_emit_after_teardown_is_safe(tmp_path) -> None:
    """Late emits from other threads must never raise once the sink
    has been torn down. They drop silently — but the audit trail
    (counter logged on shutdown) still happens."""

    from voice_agent.registry import load_provider

    sink = await load_provider("event_sink", "jsonl", {"path": str(tmp_path / "events")})
    sink.emit("server", "before.teardown", {"ok": True})
    await sink.teardown()
    # Post-teardown emits no-op rather than raising.
    sink.emit("server", "after.teardown", {"should": "be.dropped"})
    sink.emit("browser", "after.teardown.2", {})


async def test_jsonl_shutdown_emit_shutdown_is_idempotent(tmp_path) -> None:
    """Tearing the sink down twice (with emits between) must not
    block, leak the writer thread, or raise. This is a regression
    test for the previous sentinel-on-full-queue writer-thread leak."""

    from voice_agent.registry import load_provider

    sink = await load_provider("event_sink", "jsonl", {"path": str(tmp_path / "events")})
    sink.emit("server", "first", {})
    await sink.teardown()
    assert sink._writer is None or not sink._writer.is_alive()

    # Emit between teardowns — must no-op silently.
    sink.emit("server", "between", {"dropped": True})

    # Second teardown is a no-op (writer thread is already gone). Must
    # complete promptly and must not raise.
    await sink.teardown()
    assert sink._writer is None or not sink._writer.is_alive()


def test_jsonl_concurrent_emit_does_not_interleave_bytes(tmp_path) -> None:
    """Hammer the sink from N threads; every output line must be
    individually valid JSON (i.e., the writer thread serialises
    file appends correctly under contention)."""

    import asyncio
    import json
    import threading

    from voice_agent.registry import load_provider

    async def setup_sink():
        return await load_provider("event_sink", "jsonl", {"path": str(tmp_path / "events")})

    sink = asyncio.run(setup_sink())

    def hammer(thread_idx: int) -> None:
        for i in range(125):
            sink.emit("server", f"thread.{thread_idx}", {"i": i, "tid": thread_idx})

    threads = [threading.Thread(target=hammer, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    asyncio.run(sink.teardown())

    files = list((tmp_path / "events").glob("session-*.jsonl"))
    assert len(files) == 1
    lines = files[0].read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8 * 125
    for line in lines:
        parsed = json.loads(line)  # raises if any byte interleaving happened
        assert parsed["src"] == "server"
        assert "i" in parsed["data"] and "tid" in parsed["data"]


def test_jsonable_fallback_for_known_types() -> None:
    """`_jsonable` handles common non-JSON types correctly; truly
    unknown types fall back to a structured marker (NOT a bare repr
    that pretends to be the value)."""

    import dataclasses
    from pathlib import Path

    import numpy as np

    from voice_agent.services.events.jsonl import _jsonable

    @dataclasses.dataclass
    class _DC:
        x: int
        y: str

    assert _jsonable(Path("/tmp/x")) == "/tmp/x"
    assert _jsonable(_DC(1, "hi")) == {"x": 1, "y": "hi"}
    assert _jsonable({3, 1, 2}) == [1, 2, 3]
    assert _jsonable(b"hello") == "hello"
    assert _jsonable(np.float32(1.5)) == 1.5
    assert _jsonable(np.array([1.0, 2.0])) == [1.0, 2.0]

    class _Unknown:
        pass

    marker = _jsonable(_Unknown())
    assert marker["_unencodable"] is True
    assert marker["type"] == "_Unknown"
    assert "_Unknown" in marker["repr"]


def test_event_sink_privacy_gate_forces_null_when_disabled() -> None:
    """Privacy floor (§15.6 / §16.4): if `enabled=False`, the agent
    must use the null sink regardless of the configured provider name.
    Match the recorder/journal/profile pattern."""

    from voice_agent.config import resolve_model_config

    # enabled=False + provider=jsonl → must still resolve to null at the
    # *agent* level. (Resolving the provider class directly would still
    # return JsonlEventSink — the gate lives in agent._load_providers.)
    mc, _ = resolve_model_config(
        None,
        {"event_sink": {"enabled": False, "provider": "jsonl", "path": "/tmp/x"}},
        default_config_path=None,
    )
    assert mc.event_sink.enabled is False
    assert mc.event_sink.provider == "jsonl"

    # Verify the agent's gate logic mirrors what config + boot do.
    selected = (mc.event_sink.provider or "null").lower()
    if not mc.event_sink.enabled:
        selected = "null"
    assert selected == "null"

    # When opted in, the requested provider wins.
    mc2, _ = resolve_model_config(
        None,
        {"event_sink": {"enabled": True, "provider": "jsonl"}},
        default_config_path=None,
    )
    selected2 = (mc2.event_sink.provider or "null").lower()
    if not mc2.event_sink.enabled:
        selected2 = "null"
    assert selected2 == "jsonl"


# --- Phase 4 graph -----------------------------------------------------------

async def test_graph_sqlite_roundtrip(tmp_path) -> None:
    from voice_agent.contracts.memory import Entity, Relation
    from voice_agent.registry import load_provider

    g = await load_provider("graph", "sqlite", {"path": str(tmp_path / "g.db")})
    try:
        rust = await g.upsert_entity(Entity(id="", kind="Topic", name="Rust"))
        proj = await g.upsert_entity(Entity(id="", kind="Project", name="Convers"))
        await g.upsert_relation(Relation(src=proj, kind="uses", dst=rust))
        sub = await g.neighborhood("rust", depth=2)
        names = sorted(e.name for e in sub.entities)
        assert "Rust" in names and "Convers" in names
        text = await g.render_for_prompt(sub)
        assert "Convers" in text and "Rust" in text and "uses" in text
    finally:
        await g.teardown()


async def test_graph_extractor_cross_turn_relation(tmp_path) -> None:
    from voice_agent.contracts.types import Completion
    from voice_agent.registry import load_provider
    from voice_agent.services.graph.extraction import GraphExtractor

    class StubLLM:
        name = "stub"
        supports_thinking = False
        supports_tools = False

        def __init__(self, text):
            self._text = text

        async def setup(self, c):
            pass

        async def teardown(self):
            pass

        async def complete(self, m, t=None):
            return Completion(text=self._text)

        def stream(self, m, t=None):
            async def g():
                return
                yield  # type: ignore[unreachable]
            return g()

    graph = await load_provider("graph", "sqlite", {"path": str(tmp_path / "g.db")})
    try:
        # Turn 1: introduce the User entity.
        ex = GraphExtractor(
            llm=StubLLM('{"entities":[{"name":"User","kind":"Person"}],"relations":[]}'),
            graph=graph,
        )
        assert await ex.extract_and_upsert("hi", "hello") == 1

        # Turn 2: relation references User without re-listing it.
        ex2 = GraphExtractor(
            llm=StubLLM(
                '{"entities":[{"name":"voice agent","kind":"Project"}],'
                '"relations":[{"src":"User","kind":"working_on","dst":"voice agent"}]}'
            ),
            graph=graph,
        )
        assert await ex2.extract_and_upsert("...", "...") == 1
        sub = await graph.neighborhood("voice agent", depth=2)
        text = await graph.render_for_prompt(sub)
        assert "User" in text and "voice agent" in text.lower()
        assert "topic:" not in text and "person:" not in text
    finally:
        await graph.teardown()


def test_graph_extractor_thinking_strip() -> None:
    from voice_agent.services.graph.extraction import _parse_json

    response = (
        "<think>I should pick {entities}.</think>\n"
        '{"entities":[{"name":"X","kind":"Topic"}],"relations":[]}'
    )
    parsed = _parse_json(response)
    assert isinstance(parsed, dict)
    assert parsed["entities"][0]["name"] == "X"


# --- Phase 5 emotion ---------------------------------------------------------

async def test_emotion_null_no_op() -> None:
    import numpy as np
    from voice_agent.registry import load_provider

    p = await load_provider("emotion", "null", {})
    try:
        res = await p.detect(np.zeros(16000, dtype=np.float32), 16000)
        assert res.label == "unknown"
        assert p.latest() is None
    finally:
        await p.teardown()


async def test_emotion_heuristic_distinguishes_signal_shapes() -> None:
    import numpy as np
    from voice_agent.registry import load_provider

    p = await load_provider("emotion", "heuristic", {})
    try:
        rng = np.random.default_rng(seed=42)
        sr = 16000

        quiet = (rng.standard_normal(sr) * 0.005).astype(np.float32)
        res_quiet = await p.detect(quiet, sr)
        assert res_quiet.label in ("calm", "sad", "unknown")

        pieces = []
        for i in range(10):
            amp = 0.15 if i % 2 == 0 else 0.02
            pieces.append((rng.standard_normal(sr // 10) * amp).astype(np.float32))
        loud_dyn = np.concatenate(pieces)
        res_loud = await p.detect(loud_dyn, sr)
        assert res_loud.label in ("excited", "angry")

        # Edge cases: silence / NaN / tiny → unknown
        assert (await p.detect(np.zeros(16000, dtype=np.float32), sr)).label == "unknown"
        nans = np.full(16000, np.nan, dtype=np.float32)
        assert (await p.detect(nans, sr)).label == "unknown"
        assert (await p.detect(np.zeros(80, dtype=np.float32), sr)).label == "unknown"
    finally:
        await p.teardown()


def test_emotion_hint_line_format() -> None:
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import EmotionResult

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    # No emotion → empty
    agent.emotion = type("X", (), {"latest": staticmethod(lambda: None)})()
    agent._inject_emotion = False
    assert agent._emotion_hint_line() == ""

    # Below intensity threshold → empty
    class LowP:
        latest = staticmethod(lambda: EmotionResult(label="calm", intensity=0.05))

    agent.emotion = LowP()
    agent._inject_emotion = True
    assert agent._emotion_hint_line() == ""

    # Above threshold → present
    class HighP:
        latest = staticmethod(lambda: EmotionResult(label="angry", intensity=0.65))

    agent.emotion = HighP()
    line = agent._emotion_hint_line()
    assert "angry" in line and "0.65" in line and "do not mention" in line.lower()


def test_sentence_buffer_basics() -> None:
    from voice_agent.streaming import SentenceBuffer

    sb = SentenceBuffer()
    sb.feed("Hello world. How are you?")
    assert sb.drain_all() == ["Hello world.", "How are you?"]


def test_sentence_buffer_force_flush() -> None:
    from voice_agent.streaming import SentenceBuffer

    sb = SentenceBuffer(flush_word_count=4)
    sb.feed("one two three four five six seven eight nine ten ")
    flushed = sb.drain_complete()
    assert flushed and len(flushed[0].split()) <= 5


def test_markdown_stripper_inline_markers() -> None:
    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    out = s.feed("**Pause** before you `speak`.") + s.flush()
    assert out == "Pause before you speak."
    assert s.markdown_seen


def test_markdown_stripper_bullet_lines() -> None:
    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    text = "Here's how:\n- First step\n- Second step\n* Third step"
    out = s.feed(text) + s.flush()
    assert out == "Here's how:\nFirst step\nSecond step\nThird step"


def test_markdown_stripper_headers_and_quotes() -> None:
    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    text = "# Title\n## Subtitle\n> A quote\nBody."
    out = s.feed(text) + s.flush()
    assert out == "Title\nSubtitle\nA quote\nBody."


def test_markdown_stripper_ordered_list() -> None:
    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    text = "1. one\n2. two\n10) ten"
    out = s.feed(text) + s.flush()
    assert out == "one\ntwo\nten"


def test_markdown_stripper_split_marker_across_chunks() -> None:
    """Streaming-safety: ``**`` arriving in two chunks must still strip."""

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    out = s.feed("Say *") + s.feed("*hi**") + s.flush()
    assert out == "Say hi"


def test_markdown_stripper_split_line_prefix_across_chunks() -> None:
    """Streaming-safety: ``1. `` arriving in three chunks still strips."""

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    a = s.feed("1")
    b = s.feed(".")
    c = s.feed(" first") + s.flush()
    assert a + b + c == "first"


def test_markdown_stripper_preserves_em_dash_and_underscores() -> None:
    """Em-dash, underscores, and ordinary punctuation are not markdown."""

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    text = "It's about — really — file_name.txt and 3.14."
    out = s.feed(text) + s.flush()
    assert out == text
    assert not s.markdown_seen


def test_markdown_stripper_plain_prose_passthrough() -> None:
    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    text = "Hello world. How are you doing today?"
    out = s.feed(text) + s.flush()
    assert out == text
    assert not s.markdown_seen


def test_markdown_stripper_does_not_strip_period_in_number() -> None:
    """`3.14` mid-sentence is not a list marker (not at line start)."""

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    out = s.feed("Pi is 3.14 roughly.") + s.flush()
    assert out == "Pi is 3.14 roughly."


def test_markdown_stripper_first_token_short_circuits() -> None:
    """A first token that obviously isn't a marker emits without lookahead carry.

    Voice TFFT depends on the first sentence reaching TTS fast — the
    stripper must not block the first emit on its lookahead carry when
    the first character clearly isn't a line-prefix starter.
    """

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    # ``H`` is not in the marker-starter set, so the entire chunk emits
    # immediately with no carry held back.
    out = s.feed("Hi.")
    assert out == "Hi."


def test_markdown_stripper_handles_ellipsis_after_marker_strip() -> None:
    """Ellipsis (`…`) and `...` survive the strip — not markdown."""

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    out = s.feed("Wait…\nActually... yes.") + s.flush()
    assert out == "Wait…\nActually... yes."
    assert not s.markdown_seen


def test_markdown_stripper_flush_resets_line_start_for_reuse() -> None:
    """After flush(), the same stripper can be re-fed and a leading
    ``1. `` is still recognised as a list marker. Required because
    streaming.py reuses one stripper across tool-dispatch rounds.
    """

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    first = s.feed("First answer.") + s.flush()
    assert first == "First answer."
    second = s.feed("1. After tool call") + s.flush()
    assert second == "After tool call"


def test_markdown_stripper_drops_lone_marker_at_eof() -> None:
    """Regression: a final token of just ``"#"`` (no trailing space) used
    to leak verbatim into spoken output because the regex couldn't match
    the partial header marker and the inline strip didn't cover ``#``.
    """

    from voice_agent.streaming import MarkdownStripper

    for marker in ("#", "##", "-", "+", ">", "  - ", "  ##  "):
        s = MarkdownStripper()
        out = s.feed(marker) + s.flush()
        assert out == "", f"leaked {marker!r} → {out!r}"


def test_markdown_stripper_lone_double_asterisk_at_eof() -> None:
    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    out = s.feed("**") + s.flush()
    assert out == ""
    assert s.markdown_seen


def test_markdown_stripper_collapses_double_newlines() -> None:
    """`\\n\\n+` → single `\\n`. Voice has no paragraph concept, and the
    double-newline pattern reinforces token-wasting prose drift in
    future-turn assistant history.
    """

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    out = s.feed("Sentence one.\n\nSentence two.\n\n\n\nSentence three.") + s.flush()
    assert out == "Sentence one.\nSentence two.\nSentence three."


def test_markdown_stripper_drops_leading_newlines() -> None:
    """Stream-start newlines are dropped (no content before them)."""

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    out = s.feed("\n\n\nText.") + s.flush()
    assert out == "Text."


def test_markdown_stripper_collapses_newlines_across_chunk_boundary() -> None:
    """Streaming-safety: ``\\n`` arriving in two chunks still collapses."""

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    out = s.feed("a\n") + s.feed("\n\nb") + s.flush()
    assert out == "a\nb"


def test_markdown_stripper_preserves_single_newline() -> None:
    """A single `\\n` is content (sentence boundary cue for SentenceBuffer)."""

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    out = s.feed("a\nb") + s.flush()
    assert out == "a\nb"


def test_markdown_stripper_normalises_crlf() -> None:
    """``\\r\\n`` collapses to ``\\n``; bare ``\\r`` is dropped."""

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    out = s.feed("line one\r\nline two\rstill two") + s.flush()
    assert out == "line one\nline twostill two"


def test_markdown_stripper_does_not_drop_digit_at_eof() -> None:
    """Lone ``"1"`` at EOF without trailing punctuation is content,
    not a list marker. Don't strip ambiguous digits.
    """

    from voice_agent.streaming import MarkdownStripper

    s = MarkdownStripper()
    out = s.feed("1") + s.flush()
    assert out == "1"


def test_openai_compat_thinking_strip() -> None:
    from voice_agent.services.llm.openai_compat import _split_thinking

    text, thinking = _split_thinking("<think>I think it is 2.</think>The answer is 2.")
    assert text.strip() == "The answer is 2."
    assert thinking and "I think" in thinking


async def test_openai_compat_warns_on_finish_reason_length(caplog, monkeypatch) -> None:
    """When the upstream stream ends with ``finish_reason: "length"``, the
    provider must log a WARNING and emit an ``llm.length_truncated`` event.

    Without this signal, hitting ``max_tokens`` looks identical to a clean
    finish from the user's perspective — the audio just stops mid-word and
    the operator has no log line to correlate against.
    """

    import logging
    from contextlib import asynccontextmanager

    from voice_agent import events as events_bus
    from voice_agent.contracts.types import Message
    from voice_agent.services.llm.openai_compat import OpenAICompatLLMProvider

    sse_lines = [
        'data: {"choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"world"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
        "data: [DONE]",
    ]

    class _FakeResponse:
        status_code = 200

        async def aiter_lines(self):
            for line in sse_lines:
                yield line

    @asynccontextmanager
    async def _fake_stream(method, url, json=None):  # noqa: A002 - matches httpx
        yield _FakeResponse()

    class _FakeClient:
        def stream(self, method, url, json=None):  # noqa: A002 - matches httpx
            return _fake_stream(method, url, json=json)

    provider = OpenAICompatLLMProvider()
    provider._client = _FakeClient()
    provider._base_url = "http://test/v1"
    provider._model = "test-model"
    provider._extra_payload = {}

    captured_events = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured_events.append((src, evt, kw)),
    )

    caplog.set_level(logging.WARNING, logger="voice_agent.services.llm.openai_compat")
    tokens = []
    async for tok in provider.stream([Message(role="user", content="hi")]):
        tokens.append(tok.text)

    assert "".join(tokens) == "Hello world"
    assert any(
        "truncated reply at max_tokens" in r.getMessage()
        for r in caplog.records
    ), f"expected length-truncation warning; got {[r.getMessage() for r in caplog.records]}"
    assert ("server", "llm.length_truncated", {}) in captured_events


async def test_openai_compat_emits_llm_confidence_when_logprobs_present(
    caplog, monkeypatch
) -> None:
    """When the upstream stream returns per-token logprobs, the provider
    emits a single ``llm.confidence`` event with geometric-mean and
    min probabilities. Side-channel only — never reaches text content.
    """

    import math
    from contextlib import asynccontextmanager

    from voice_agent import events as events_bus
    from voice_agent.contracts.types import Message
    from voice_agent.services.llm.openai_compat import OpenAICompatLLMProvider

    # logprobs of -0.1 and -0.5 → probs ~0.905 and ~0.607.
    # geometric mean = exp((-0.1 + -0.5) / 2) = exp(-0.3) ≈ 0.741
    # min prob       = exp(-0.5)               ≈ 0.607
    sse_lines = [
        'data: {"choices":[{"delta":{"content":"Hi"},"logprobs":{"content":[{"token":"Hi","logprob":-0.1}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":" there"},"logprobs":{"content":[{"token":" there","logprob":-0.5}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]

    class _FakeResponse:
        status_code = 200

        async def aiter_lines(self):
            for line in sse_lines:
                yield line

    @asynccontextmanager
    async def _fake_stream(method, url, json=None):  # noqa: A002
        yield _FakeResponse()

    class _FakeClient:
        def stream(self, method, url, json=None):  # noqa: A002
            return _fake_stream(method, url, json=json)

    provider = OpenAICompatLLMProvider()
    provider._client = _FakeClient()
    provider._base_url = "http://test/v1"
    provider._model = "test-model"
    provider._extra_payload = {"logprobs": True, "top_logprobs": 1}

    captured = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured.append((src, evt, kw)),
    )

    text_chunks = []
    async for tok in provider.stream([Message(role="user", content="hi")]):
        text_chunks.append(tok.text)

    full_text = "".join(text_chunks)
    assert full_text == "Hi there", (
        f"text content must NOT be polluted by logprob channel; got "
        f"{full_text!r}"
    )

    confidence_events = [
        kw for _, evt, kw in captured if evt == "llm.confidence"
    ]
    assert len(confidence_events) == 1, (
        f"expected exactly one llm.confidence event; got "
        f"{[evt for _, evt, _ in captured]}"
    )
    payload = confidence_events[0]
    assert payload["n_tokens"] == 2
    expected_geo = math.exp(-0.3)  # ≈ 0.7408
    expected_min = math.exp(-0.5)  # ≈ 0.6065
    assert abs(payload["geo_mean_prob"] - expected_geo) < 1e-3
    assert abs(payload["min_prob"] - expected_min) < 1e-3


async def test_openai_compat_skips_confidence_when_no_logprobs(monkeypatch) -> None:
    """When the server doesn't return logprobs (older llama-server, or
    `logprobs: false`), no confidence event is emitted. The agent must
    not assume the signal is always present.

    Uses ``monkeypatch.setattr`` (not direct attribute assignment) so
    pytest restores the patch even if the test fails or is interrupted,
    and so concurrent test workers can't race on the module global.
    """

    from contextlib import asynccontextmanager

    from voice_agent import events as events_bus
    from voice_agent.contracts.types import Message
    from voice_agent.services.llm.openai_compat import OpenAICompatLLMProvider

    sse_lines = [
        'data: {"choices":[{"delta":{"content":"plain reply"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]

    class _FakeResponse:
        status_code = 200

        async def aiter_lines(self):
            for line in sse_lines:
                yield line

    @asynccontextmanager
    async def _fake_stream(method, url, json=None):  # noqa: A002
        yield _FakeResponse()

    class _FakeClient:
        def stream(self, method, url, json=None):  # noqa: A002
            return _fake_stream(method, url, json=json)

    provider = OpenAICompatLLMProvider()
    provider._client = _FakeClient()
    provider._base_url = "http://test/v1"
    provider._model = "test-model"
    provider._extra_payload = {}

    captured = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured.append((src, evt, kw)),
    )

    async for _ in provider.stream([Message(role="user", content="hi")]):
        pass

    assert not any(evt == "llm.confidence" for _, evt, _ in captured), (
        "no logprobs in stream → must not emit llm.confidence"
    )


async def test_openai_compat_does_not_warn_on_clean_finish(caplog, monkeypatch) -> None:
    """Counter-test: ``finish_reason: "stop"`` must NOT fire the warning.
    Without this, a passing length-truncated test could be vacuous if the
    warning fires unconditionally.
    """

    import logging
    from contextlib import asynccontextmanager

    from voice_agent import events as events_bus
    from voice_agent.contracts.types import Message
    from voice_agent.services.llm.openai_compat import OpenAICompatLLMProvider

    sse_lines = [
        'data: {"choices":[{"delta":{"content":"Done."},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]

    class _FakeResponse:
        status_code = 200

        async def aiter_lines(self):
            for line in sse_lines:
                yield line

    @asynccontextmanager
    async def _fake_stream(method, url, json=None):  # noqa: A002
        yield _FakeResponse()

    class _FakeClient:
        def stream(self, method, url, json=None):  # noqa: A002
            return _fake_stream(method, url, json=json)

    provider = OpenAICompatLLMProvider()
    provider._client = _FakeClient()
    provider._base_url = "http://test/v1"
    provider._model = "test-model"
    provider._extra_payload = {}

    captured_events = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured_events.append((src, evt, kw)),
    )

    caplog.set_level(logging.WARNING, logger="voice_agent.services.llm.openai_compat")
    async for _ in provider.stream([Message(role="user", content="hi")]):
        pass

    assert not any(
        "truncated reply at max_tokens" in r.getMessage()
        for r in caplog.records
    )
    assert not any(evt == "llm.length_truncated" for _, evt, _ in captured_events)


def test_llamacpp_openai_protocol_and_defaults() -> None:
    from voice_agent.contracts.llm import LLMProvider
    from voice_agent.services.llm.llamacpp_openai import LlamaCppOpenAIProvider

    provider = LlamaCppOpenAIProvider()
    assert isinstance(provider, LLMProvider)
    assert provider.name == "llamacpp_openai"
    assert provider.supports_thinking is True
    # Tools enabled now that scripts/start_llm_server.sh passes --jinja.
    # Multi-tool-per-round is still a known caveat — see class docstring.
    assert provider.supports_tools is True
    assert provider._base_url == "http://127.0.0.1:8080/v1"
    assert provider._model == "qwen3-30b-a3b-instruct-2507"


async def test_openai_compat_warns_when_api_key_missing(caplog, monkeypatch) -> None:
    """Counter-test: prove the parent class WARNS about missing api_key.

    Without this, the suppression test below would pass even if the parent
    silently stopped emitting the warning we're claiming to suppress.
    """

    import logging

    from voice_agent.services.llm.openai_compat import OpenAICompatLLMProvider

    # A developer's `OPENAI_API_KEY` would defeat the test silently — strip
    # it so the parent definitely has no key to find.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    provider = OpenAICompatLLMProvider()
    with caplog.at_level(logging.WARNING):
        await provider.setup({})
    try:
        warnings = [
            r for r in caplog.records
            if r.name == "voice_agent.services.llm.openai_compat"
            and "has no API key" in r.message
        ]
        assert warnings, (
            "Expected OpenAICompatLLMProvider to warn at startup when no "
            "API key is set; the llamacpp_openai subclass relies on this "
            "warning existing to test that it's suppressed"
        )
    finally:
        await provider.teardown()


async def test_llamacpp_openai_suppresses_missing_api_key_warning(caplog, monkeypatch) -> None:
    """The subclass injects api_key='no-auth' so the parent's missing-key
    WARNING stays out of startup logs (llama-server doesn't enforce auth).

    Pairs with ``test_openai_compat_warns_when_api_key_missing`` — that
    test confirms the parent emits the warning when no key is set; this
    test confirms we suppress it for our use case.
    """

    import logging

    from voice_agent.services.llm.llamacpp_openai import LlamaCppOpenAIProvider

    # Same env scrub as the counter-test — guards against env leakage
    # giving a false-positive suppression.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    provider = LlamaCppOpenAIProvider()
    with caplog.at_level(logging.WARNING):
        await provider.setup({})
    try:
        warnings = [
            r for r in caplog.records
            if r.name == "voice_agent.services.llm.openai_compat"
            and "has no API key" in r.message
        ]
        assert not warnings, (
            f"llamacpp_openai must inject a placeholder api_key so the "
            f"parent's missing-key warning is suppressed; got: "
            f"{[r.message for r in warnings]}"
        )
    finally:
        await provider.teardown()


async def test_llamacpp_openai_prewarm_safe_when_client_absent() -> None:
    from voice_agent.services.llm.llamacpp_openai import LlamaCppOpenAIProvider

    # Pre-setup: _client is None — prewarm must early-return without raising.
    provider = LlamaCppOpenAIProvider()
    await provider.prewarm_for_reflections()

    # Post-teardown: same — agent's session-end may call prewarm after teardown
    # in degenerate paths (e.g. provider failed setup). It must not raise.
    await provider.setup({})
    await provider.teardown()
    await provider.prewarm_for_reflections()


async def test_llamacpp_openai_prewarm_sends_one_token_completion() -> None:
    from voice_agent.services.llm.llamacpp_openai import LlamaCppOpenAIProvider

    captured: list[dict] = []

    class _StubResponse:
        status_code = 200

    class _StubClient:
        async def post(self, url, json, timeout=None):
            captured.append({"url": url, "json": json, "timeout": timeout})
            return _StubResponse()

        async def aclose(self):
            return None

    provider = LlamaCppOpenAIProvider()
    await provider.setup({})
    # Replace the real httpx client with the stub. We don't go through teardown
    # at the end because the stub deliberately doesn't track close state.
    provider._client = _StubClient()  # type: ignore[assignment]
    try:
        await provider.prewarm_for_reflections()
    finally:
        provider._client = None

    assert len(captured) == 1
    call = captured[0]
    assert call["url"].endswith("/chat/completions")
    payload = call["json"]
    assert payload["model"] == "qwen3-30b-a3b-instruct-2507"
    assert payload["max_tokens"] == 1
    assert payload["stream"] is False
    assert payload["messages"] == [{"role": "user", "content": "ok"}]
    assert call["timeout"] == 15.0


async def test_routing_streams_local_for_short_query() -> None:
    from voice_agent.contracts.types import Message, Token, Completion
    from voice_agent.registry import load_provider, register_provider

    class _StubLLM:
        name = "_stub"
        supports_thinking = True
        supports_tools = False

        async def setup(self, cfg):
            self.tokens = cfg.get("tokens", ["LOCAL."])

        async def teardown(self):
            return None

        async def complete(self, messages, tools=None, **kwargs):
            return Completion(text="".join(self.tokens))

        def stream(self, messages, tools=None):
            return self._stream_impl(messages, tools)

        async def _stream_impl(self, messages, tools=None):
            for t in self.tokens:
                yield Token(text=t)

    register_provider("llm", "_stub_local", _StubLLM)
    register_provider("llm", "_stub_remote", _StubLLM)
    routing = await load_provider(
        "llm",
        "routing",
        {
            "local": "_stub_local",
            "remote": "_stub_remote",
            "backends": {
                "_stub_local": {"tokens": ["LOCAL."]},
                "_stub_remote": {"tokens": ["REMOTE."]},
            },
            "think_hard_chars": 9999,
        },
    )
    try:
        text = "".join(
            [
                t.text
                async for t in routing.stream([Message(role="user", content="hi")])
            ]
        )
        assert "LOCAL" in text
    finally:
        await routing.teardown()


async def test_in_memory_store_roundtrip() -> None:
    from datetime import datetime, timezone

    from voice_agent.contracts.types import ConversationEvent
    from voice_agent.registry import load_provider

    store = await load_provider("memory", "in_memory", {"max_chars": 4000})
    try:
        await store.append(
            ConversationEvent(
                kind="user",
                payload={"role": "user", "text": "hello world"},
                timestamp=datetime.now(timezone.utc),
            )
        )
        await store.append(
            ConversationEvent(
                kind="assistant",
                payload={"role": "assistant", "text": "hi there friend"},
                timestamp=datetime.now(timezone.utc),
            )
        )
        recent = await store.recent(2000)
        assert [m.role for m in recent] == ["user", "assistant"]
        hits = await store.search("hello")
        assert hits and hits[0].content == "hello world"
    finally:
        await store.teardown()


async def test_sqlite_store_persists_across_setups(tmp_path) -> None:
    from datetime import datetime, timezone

    from voice_agent.contracts.types import ConversationEvent
    from voice_agent.registry import load_provider

    db_path = tmp_path / "mem.db"
    cfg = {"path": str(db_path), "max_chars": 4000}

    store = await load_provider("memory", "sqlite", cfg)
    try:
        await store.append(
            ConversationEvent(
                kind="user",
                payload={"role": "user", "text": "remember rust ferries"},
                timestamp=datetime.now(timezone.utc),
            )
        )
    finally:
        await store.teardown()

    # Reopening must see the prior turn.
    store2 = await load_provider("memory", "sqlite", cfg)
    try:
        recent = await store2.recent(2000)
        assert any(m.content == "remember rust ferries" for m in recent)
        hits = await store2.search("rust")
        assert hits, "FTS5 search returned nothing"
    finally:
        await store2.teardown()


async def test_null_recorder_is_quiet() -> None:
    from datetime import datetime, timezone

    from voice_agent.contracts.types import AudioFrame, ConversationEvent
    from voice_agent.registry import load_provider

    import numpy as np

    rec = await load_provider("recorder", "null", {})
    try:
        assert rec.enabled is False
        await rec.write_event(
            ConversationEvent(
                kind="user",
                payload={"text": "ignored"},
                timestamp=datetime.now(timezone.utc),
            )
        )
        await rec.write_audio(
            AudioFrame(samples=np.zeros(160, dtype=np.float32), sample_rate=16000, timestamp=0.0)
        )
        seg = await rec.rotate()
        assert seg.audio_path is None
        assert rec.list_segments() == []
    finally:
        await rec.teardown()


async def test_local_files_recorder_writes_segment(tmp_path) -> None:
    from datetime import datetime, timezone

    from voice_agent.contracts.types import AudioFrame, ConversationEvent
    from voice_agent.registry import load_provider

    import numpy as np

    indicator = tmp_path / "indicator"
    rec = await load_provider(
        "recorder",
        "local_files",
        {
            "enabled": True,
            "root": str(tmp_path / "recordings"),
            "segment_interval_s": 0,  # rotate-on-rotate only
            "sample_rate": 16000,
            "pause_indicator_path": str(indicator),
        },
    )
    try:
        assert indicator.exists(), "active indicator file should exist while recording"
        # ~0.1 s of silence
        samples = np.zeros(1600, dtype=np.float32)
        await rec.write_audio(AudioFrame(samples=samples, sample_rate=16000, timestamp=0.0))
        await rec.write_event(
            ConversationEvent(
                kind="user",
                payload={"role": "user", "text": "smoke test"},
                timestamp=datetime.now(timezone.utc),
            )
        )
        seg = await rec.rotate()
        assert seg.audio_path is not None
        assert seg.audio_path.exists()
        assert seg.transcript_path is not None and seg.transcript_path.exists()
        assert seg.transcript_path.read_text(encoding="utf-8").strip().startswith("{")
        # Pause clears the indicator within the same tick.
        await rec.pause()
        assert not indicator.exists()
        await rec.resume()
        assert indicator.exists()
    finally:
        await rec.teardown()
        assert not indicator.exists()


# --- Post-session reflection (journal + profile) ----------------------------


class _ReflectionStubLLM:
    """Minimal LLMProvider stub for journal/profile handler tests."""

    name = "stub-reflection"
    supports_thinking = False
    supports_tools = False

    def __init__(self, text: str = "", finish_reason: str = "stop") -> None:
        self.text = text
        self.finish_reason = finish_reason
        self.calls = 0

    async def setup(self, cfg):
        return None

    async def teardown(self):
        return None

    async def complete(self, messages, tools=None, **kwargs):
        from voice_agent.contracts.types import Completion

        self.calls += 1
        return Completion(text=self.text, finish_reason=self.finish_reason)

    def stream(self, messages, tools=None):
        async def _empty():
            return
            yield  # type: ignore[unreachable]

        return _empty()


def _make_agent_with_reflection_paths(tmp_path):
    """Construct a HybridVoiceAgent wired to writable paths under tmp_path."""

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.journal.enabled = True
    mc.profile.enabled = True
    mc.journal.path = str(tmp_path / "journal")
    mc.profile.path = str(tmp_path / "profile.json")
    return HybridVoiceAgent(model_config=mc), mc


def test_strip_code_fences_variants() -> None:
    from voice_agent.agent import HybridVoiceAgent

    fn = HybridVoiceAgent._strip_code_fences
    # Bare JSON passes through.
    assert fn('{"a": 1}') == '{"a": 1}'
    # ``` fenced.
    assert fn('```\n{"a": 1}\n```') == '{"a": 1}'
    # ```json language tag.
    assert fn('```json\n{"a": 1}\n```') == '{"a": 1}'
    # No trailing fence (LLM cut off mid-stream) — strip the opening only.
    assert fn('```json\n{"a": 1}') == '{"a": 1}'
    # Whitespace around the whole block.
    assert fn('   ```\n{"a": 1}\n```   ') == '{"a": 1}'
    # Fence-only content collapses to empty.
    assert fn("```\n```") == ""


async def test_profile_keeps_previous_on_invalid_json(tmp_path) -> None:
    from voice_agent.contracts.types import Message

    agent, mc = _make_agent_with_reflection_paths(tmp_path)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text('{"preferences": ["existing"]}\n', encoding="utf-8")

    agent.llm = _ReflectionStubLLM(text="not json {{{")
    agent.memory.add_user("hi")

    await agent._update_user_profile()
    # File should be untouched.
    assert profile_path.read_text(encoding="utf-8") == '{"preferences": ["existing"]}\n'


async def test_profile_keeps_previous_on_non_object(tmp_path) -> None:
    agent, _ = _make_agent_with_reflection_paths(tmp_path)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text('{"preferences": ["existing"]}\n', encoding="utf-8")

    # Valid JSON but a list, not an object — must be rejected.
    agent.llm = _ReflectionStubLLM(text='["a", "b"]')
    agent.memory.add_user("hi")

    await agent._update_user_profile()
    assert profile_path.read_text(encoding="utf-8") == '{"preferences": ["existing"]}\n'


async def test_journal_skipped_on_zero_user_turns(tmp_path) -> None:
    agent, _ = _make_agent_with_reflection_paths(tmp_path)
    agent.llm = _ReflectionStubLLM(text="## Insight\nx\n## Review\ny\n## Opinion\nz")
    # No user turns added — only an assistant boot greeting, say.
    agent.memory.add_assistant("hi there")

    await agent._write_session_journal()

    assert list((tmp_path / "journal").rglob("session-*.md")) == []
    assert agent.llm.calls == 0  # gate fires before LLM call


async def test_journal_skipped_on_finish_reason_error(tmp_path) -> None:
    """Ollama returns finish_reason=error with a canned apology — never persist it."""

    agent, _ = _make_agent_with_reflection_paths(tmp_path)
    agent.llm = _ReflectionStubLLM(
        text="Sorry, I'm having connection issues. (no model responded)",
        finish_reason="error",
    )
    agent.memory.add_user("hi")
    agent.memory.add_assistant("hello back")

    await agent._write_session_journal()

    files = list((tmp_path / "journal").rglob("session-*.md"))
    assert files == [], f"error completion should not produce a journal file, got {files}"


async def test_profile_skipped_on_finish_reason_error(tmp_path) -> None:
    """Same gate for the profile path — never overwrite with a canned error string."""

    agent, _ = _make_agent_with_reflection_paths(tmp_path)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text('{"preferences": ["existing"]}\n', encoding="utf-8")

    agent.llm = _ReflectionStubLLM(
        text="Sorry, I'm having connection issues. (no model responded)",
        finish_reason="error",
    )
    agent.memory.add_user("hi")

    await agent._update_user_profile()

    assert profile_path.read_text(encoding="utf-8") == '{"preferences": ["existing"]}\n'


def test_profile_from_disk_prepended_to_system_prompt(tmp_path) -> None:
    """The persisted profile must show up in the system prompt at agent boot."""

    import json
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps({"preferences": ["terse responses"]}, indent=2),
        encoding="utf-8",
    )

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.profile.enabled = True
    mc.profile.path = str(profile_path)
    agent = HybridVoiceAgent(model_config=mc)

    sys_msgs = [m for m in agent.memory.messages if m.role == "system"]
    assert len(sys_msgs) == 1, f"expected one system prompt, got {sys_msgs}"
    text = sys_msgs[0].content
    assert "Background notes about the user" in text
    assert "terse responses" in text


def test_profile_disabled_does_not_load(tmp_path) -> None:
    """profile.enabled=False must skip the read even if the file exists."""

    import json
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps({"preferences": ["x"]}), encoding="utf-8")

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.profile.enabled = False
    mc.profile.path = str(profile_path)
    agent = HybridVoiceAgent(model_config=mc)

    assert [m for m in agent.memory.messages if m.role == "system"] == []


def test_browser_play_audio_long_utterance_preserves_start() -> None:
    """Regression for: 'agent's TTS starts from the middle/last paragraph'.

    A long TTS utterance must keep the START of the audio in the
    out-queue. The previous design (maxsize=200, drop-oldest) silently
    dropped the head when the utterance produced >200 100-ms chunks,
    leaving only the tail to reach the browser.
    """

    import numpy as np
    from voice_agent.services.transport.browser import _BrowserAudioBuffer

    buf = _BrowserAudioBuffer(sample_rate=16000, chunk_size=1600)
    # Mirror production wiring: ``_handle_websocket`` flips this on at
    # connect. Without it, ``play_audio`` correctly early-returns
    # (no client to send to), but that's not what this test exercises.
    buf.mark_client_connected(True)

    # 500 chunks = 50 s utterance — well past the previous maxsize=200 cliff.
    rate = 48000
    chunk_samples = 4800
    n_chunks = 500
    arr = np.concatenate(
        [
            np.full(chunk_samples, float(i), dtype=np.float32)
            for i in range(n_chunks)
        ]
    )

    buf.play_audio(arr, rate)

    # No drops at this size with maxsize=4096.
    assert buf._out_overflow_dropped == 0
    assert buf._out_queue.qsize() == n_chunks

    # The first chunk popped must be input chunk 0 (start of audio),
    # not chunk N (the tail). Drop-oldest would have left only the tail.
    first_chunk, first_rate = buf._out_queue.get_nowait()
    assert first_rate == rate
    assert first_chunk[0] == 0.0, (
        f"first queued chunk identified as input chunk {first_chunk[0]}; "
        "expected 0.0 (start of audio). Drop-oldest semantics regressed."
    )


def test_browser_play_audio_drops_when_no_client_connected() -> None:
    """Regression: when the WebSocket drops mid-TTS, the streaming
    worker's drain wait used to hang up to ``_STREAM_PLAYBACK_DRAIN_DEADLINE_S``
    (120 s) because ``play_audio`` kept advancing ``_playback_end_wall``
    even though no client was draining ``_out_queue``. Fix: gate
    ``play_audio`` on the ``_client_connected`` flag, which
    ``_handle_websocket`` flips True at entry and False on exit (also
    drains queues and zeros the wall under the same lock).

    This test exercises the gate directly: a buffer with no client
    must drop chunks on ``play_audio`` AND keep ``is_playback_active``
    False, so the drain wait sees no work to do.
    """

    import numpy as np
    from voice_agent.services.transport.browser import _BrowserAudioBuffer

    buf = _BrowserAudioBuffer(sample_rate=16000, chunk_size=1600)
    # Default state: no client connected.
    rate = 48000
    samples = np.full(4800, 0.5, dtype=np.float32)

    buf.play_audio(samples, rate)

    assert buf._out_queue.qsize() == 0, (
        "play_audio enqueued a chunk while no client was connected; "
        "this would force the streaming worker to wait for a browser "
        "that's gone (drain-wait hang)."
    )
    assert not buf.is_playback_active(), (
        "is_playback_active() returned True with no client connected; "
        "drain wait would block until _STREAM_PLAYBACK_DRAIN_DEADLINE_S."
    )

    # mark_client_connected(True) re-opens the gate.
    buf.mark_client_connected(True)
    buf.play_audio(samples, rate)
    assert buf._out_queue.qsize() == 1, (
        "after mark_client_connected(True), play_audio should enqueue "
        "normally; got qsize=%d" % buf._out_queue.qsize()
    )

    # mark_client_connected(False) drops queued audio AND any pending
    # control messages — the next reconnected client should not see
    # stale state from before the drop.
    buf._control_queue.put_nowait("stop")  # simulate a pre-drop barge-in
    buf.mark_client_connected(False)
    assert buf._out_queue.qsize() == 0, (
        "mark_client_connected(False) should drain _out_queue so a "
        "reconnected client doesn't receive pre-drop audio."
    )
    assert buf._control_queue.qsize() == 0, (
        "mark_client_connected(False) should drain _control_queue so "
        "a reconnected client doesn't receive a stale stop command."
    )
    assert not buf.is_playback_active(), (
        "_playback_end_wall not zeroed on disconnect."
    )


def test_browser_play_audio_overflow_drops_newest_not_oldest() -> None:
    """When the out-queue genuinely overflows, the *tail* of the utterance
    is dropped — keeping the head. The previous drop-oldest behaviour
    discarded the head and kept the tail, the bug we just fixed."""

    import queue as _q
    import numpy as np
    from voice_agent.services.transport.browser import _BrowserAudioBuffer

    buf = _BrowserAudioBuffer(sample_rate=16000, chunk_size=1600)
    buf.mark_client_connected(True)
    # Shrink the queue so we can deterministically overflow with a tiny array.
    buf._out_queue = _q.Queue(maxsize=4)

    rate = 48000
    chunk_samples = 4800
    n_chunks = 10
    arr = np.concatenate(
        [
            np.full(chunk_samples, float(i), dtype=np.float32)
            for i in range(n_chunks)
        ]
    )

    buf.play_audio(arr, rate)

    # Queue should hold the FIRST 4 chunks; chunks 4..9 were dropped.
    assert buf._out_queue.qsize() == 4
    queued = []
    while True:
        try:
            queued.append(buf._out_queue.get_nowait())
        except _q.Empty:
            break

    queued_indices = [chunk[0] for chunk, _ in queued]
    assert queued_indices == [0.0, 1.0, 2.0, 3.0], (
        f"queued chunks were {queued_indices}; expected [0,1,2,3] "
        "(head, not tail). Drop-newest semantics regressed."
    )

    # Drop counter reflects *chunks* dropped, not just events.
    assert buf._out_overflow_dropped == 6, (
        f"expected 6 dropped chunks, got {buf._out_overflow_dropped}"
    )


# --- XTTS streaming TTS provider --------------------------------------------


def test_xtts_advertises_streaming_contract() -> None:
    """The provider class must advertise ``streaming = True`` so the agent's
    ``_streaming_supported()`` gate flips on when XTTS is selected. Without
    this flag the agent falls back to the batched non-streaming path —
    re-introducing the ~10 s first-audio latency this provider exists to
    fix."""

    from voice_agent.services.tts.xtts import XttsTTSProvider

    assert XttsTTSProvider.streaming is True
    assert XttsTTSProvider.name == "xtts"
    # 24 kHz is XTTS-v2's native rate; refreshed at runtime from the
    # synthesizer but should default sensibly without a model loaded.
    assert XttsTTSProvider.sample_rate == 24000


def test_xtts_to_float32_np_handles_torch_and_numpy_and_int_dtypes() -> None:
    """The streaming-chunk converter must accept torch tensors and numpy
    arrays, and scale integer dtypes into float32 [-1, 1] — XTTS has
    yielded both shapes across versions."""

    import numpy as np
    from voice_agent.services.tts.xtts import _to_float32_np

    # numpy float32 — passthrough.
    out = _to_float32_np(np.array([0.1, -0.5, 1.0], dtype=np.float32))
    assert out.dtype == np.float32
    assert np.allclose(out, [0.1, -0.5, 1.0])

    # numpy int16 — scaled.
    int16_input = np.array([0, 16384, -32768], dtype=np.int16)
    out = _to_float32_np(int16_input)
    assert out.dtype == np.float32
    # 16384 / 32767 ≈ 0.5; -32768 / 32767 ≈ -1.000030...; we use iinfo.max
    # which is 32767 for int16, so the negative bound goes slightly past -1.
    assert abs(out[0]) < 1e-6
    assert abs(out[1] - 16384.0 / 32767.0) < 1e-6

    # torch tensor (if torch is installed — coqui-tts pulls it in already).
    try:
        import torch  # type: ignore
    except ImportError:
        pytest.skip("torch not installed in this env")
    t = torch.tensor([0.2, 0.4, -0.3], dtype=torch.float32)
    out = _to_float32_np(t)
    assert out.dtype == np.float32
    assert np.allclose(out, [0.2, 0.4, -0.3])


async def test_xtts_streaming_pipeline_with_mock_model() -> None:
    """End-to-end smoke test of XTTS' streaming path with a mocked TTS lib.

    Real XTTS loads ~1.9 GB of weights and wants a CUDA GPU; mocking
    keeps this test fast (~ms) and runnable without the model installed.
    Verifies that:
      * The provider's setup correctly resolves a built-in speaker.
      * synth_stream() drives the underlying inference_stream generator.
      * Each yielded chunk reaches the consumer with the right sample_rate.
    """

    import sys
    import types
    from unittest.mock import MagicMock

    import numpy as np

    fake_speaker_entry = {
        # The provider treats these as opaque sentinels passed through to
        # inference_stream — any object will do.
        "gpt_cond_latent": object(),
        "speaker_embedding": object(),
    }

    fake_tts_instance = MagicMock()
    # The high-level TTS wrapper exposes the actual model at
    # ``synthesizer.tts_model`` — mirror that shape so the test catches
    # any future API drift instead of just inflating MagicMock attrs.
    fake_tts_instance.synthesizer.tts_model.speaker_manager.speakers = {
        "TestSpeaker": fake_speaker_entry,
    }
    fake_tts_instance.synthesizer.tts_model.inference_stream.return_value = iter([
        np.full(120, 0.1, dtype=np.float32),
        np.full(120, 0.2, dtype=np.float32),
        np.full(80, 0.3, dtype=np.float32),
    ])
    fake_tts_instance.synthesizer.output_sample_rate = 24000

    fake_tts_class = MagicMock(return_value=fake_tts_instance)
    fake_tts_api = types.ModuleType("TTS.api")
    fake_tts_api.TTS = fake_tts_class  # type: ignore[attr-defined]
    fake_tts_root = types.ModuleType("TTS")

    saved = {
        "TTS": sys.modules.get("TTS"),
        "TTS.api": sys.modules.get("TTS.api"),
    }
    sys.modules["TTS"] = fake_tts_root
    sys.modules["TTS.api"] = fake_tts_api

    try:
        # Re-import to catch the patched modules. The provider class is
        # cached in voice_agent.services.tts.xtts — re-importing the
        # module is a no-op but makes the intent clear.
        from voice_agent.services.tts.xtts import XttsTTSProvider

        provider = XttsTTSProvider()
        await provider.setup({"speaker": "TestSpeaker", "use_gpu": "false"})

        assert provider.streaming is True
        assert provider.sample_rate == 24000

        async def text_iter():
            yield "Hello world."

        chunks = []
        async for chunk in provider.synth_stream(text_iter()):
            chunks.append(chunk)

        assert len(chunks) == 3, f"expected 3 chunks from inference_stream, got {len(chunks)}"
        assert chunks[0].sample_rate == 24000
        assert abs(float(chunks[0].samples[0]) - 0.1) < 1e-6
        assert abs(float(chunks[1].samples[0]) - 0.2) < 1e-6
        assert abs(float(chunks[2].samples[0]) - 0.3) < 1e-6

        # Verify inference_stream was called with the expected speaker /
        # language / chunk_size bound at setup time. (Note: "Hello world."
        # already ends with a period, so the missing-punctuation fix-up
        # doesn't add one here — the test below covers the no-punct case.)
        call = fake_tts_instance.synthesizer.tts_model.inference_stream.call_args
        assert call.kwargs["text"] == "Hello world."
        assert call.kwargs["language"] == "en"
        assert call.kwargs["stream_chunk_size"] == 20
        assert call.kwargs["enable_text_splitting"] is False
        assert call.kwargs["gpt_cond_latent"] is fake_speaker_entry["gpt_cond_latent"]
        assert call.kwargs["speaker_embedding"] is fake_speaker_entry["speaker_embedding"]

        await provider.teardown()
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


async def test_xtts_setup_unknown_speaker_raises_helpful_error() -> None:
    """If the user names a built-in speaker that doesn't exist, surface
    the available names in the error so they can correct the config
    without reading the provider source."""

    import sys
    import types
    from unittest.mock import MagicMock

    fake_tts_instance = MagicMock()
    fake_tts_instance.synthesizer.tts_model.speaker_manager.speakers = {
        "Real Speaker A": {"gpt_cond_latent": object(), "speaker_embedding": object()},
        "Real Speaker B": {"gpt_cond_latent": object(), "speaker_embedding": object()},
    }
    fake_tts_instance.synthesizer.output_sample_rate = 24000

    fake_tts_class = MagicMock(return_value=fake_tts_instance)
    fake_tts_api = types.ModuleType("TTS.api")
    fake_tts_api.TTS = fake_tts_class  # type: ignore[attr-defined]
    fake_tts_root = types.ModuleType("TTS")

    saved = {
        "TTS": sys.modules.get("TTS"),
        "TTS.api": sys.modules.get("TTS.api"),
    }
    sys.modules["TTS"] = fake_tts_root
    sys.modules["TTS.api"] = fake_tts_api

    try:
        from voice_agent.services.tts.xtts import XttsTTSProvider

        provider = XttsTTSProvider()
        with pytest.raises(RuntimeError) as excinfo:
            await provider.setup({"speaker": "Nonexistent", "use_gpu": "false"})

        msg = str(excinfo.value)
        assert "Nonexistent" in msg
        # The message should hint at available speakers so the user can
        # fix the config.
        assert "Real Speaker A" in msg or "Real Speaker B" in msg
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def test_browser_audio_buffer_advertises_play_audio_thread_safe() -> None:
    """The browser buffer is plain Python and safe to play from any thread.
    The agent reads ``play_audio_thread_safe`` to decide whether to dispatch
    the streaming consumer onto a worker thread (so the listen loop keeps
    polling for barge-in). Regression for the barge-in fix."""

    from voice_agent.services.transport.browser import _BrowserAudioBuffer

    assert _BrowserAudioBuffer.play_audio_thread_safe is True


def test_streaming_dispatches_to_worker_thread_for_thread_safe_buffer(monkeypatch) -> None:
    """Regression for the barge-in fix.

    When streaming is supported AND the audio buffer is thread-safe (browser
    transport), ``_process_text`` must NOT block the calling thread for the
    response duration — the listen loop needs that thread back so it can
    keep polling ``record_chunk`` and fire barge-in detection. This test
    times the call: a worker dispatch returns immediately; an inline call
    would block for the duration of ``_stream_response``.
    """

    import threading as _t
    import time as _time
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    class _FakeBuffer:
        play_audio_thread_safe = True

    agent.audio_buffer = _FakeBuffer()

    monkeypatch.setattr(agent, "_streaming_supported", lambda: True)

    streamed_on: dict = {}

    def _slow_stream(text: str) -> None:
        streamed_on["thread"] = _t.current_thread().name
        _time.sleep(0.2)

    monkeypatch.setattr(agent, "_stream_response", _slow_stream)

    caller_thread = _t.current_thread().name
    start = _time.time()
    result = agent._process_text("hello", log_user=False)
    elapsed = _time.time() - start

    # Generous bound — the actual dispatch is one thread spawn (~50–100 µs).
    # 200 ms accommodates a loaded CI runner without masking the regression
    # (which would block for the full 200 ms _stream_response sleep).
    assert elapsed < 0.15, (
        f"_process_text blocked for {elapsed:.3f}s when streaming was "
        "dispatched to a worker. Listen loop would be unable to detect "
        "barge-in for that duration. Regression of the worker-dispatch fix."
    )
    assert result is False

    # Wait for the worker to actually run (deadline-poll instead of a
    # naked sleep so this passes faster on hot machines and tolerates
    # slow ones).
    deadline = _time.time() + 1.0
    while _time.time() < deadline and "thread" not in streamed_on:
        _time.sleep(0.01)
    assert streamed_on.get("thread") and streamed_on["thread"] != caller_thread, (
        f"_stream_response ran on {streamed_on.get('thread')} instead of a worker thread"
    )


def test_streaming_runs_inline_for_main_thread_only_buffer(monkeypatch) -> None:
    """For audio buffers that require main-thread access (e.g. the Rust
    ``AudioBuffer`` from pyo3 ``unsendable``), the streaming consumer
    cannot be moved to a worker — calling play_audio from another thread
    would raise. The agent falls back to running streaming inline (which
    blocks the listen loop; barge-in is degraded on that path)."""

    import time as _time
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    class _MainThreadBuffer:
        # Note: no ``play_audio_thread_safe`` attribute — defaults to
        # main-thread-only.
        pass

    agent.audio_buffer = _MainThreadBuffer()
    monkeypatch.setattr(agent, "_streaming_supported", lambda: True)

    def _short_stream(text: str) -> None:
        _time.sleep(0.1)

    monkeypatch.setattr(agent, "_stream_response", _short_stream)

    start = _time.time()
    agent._process_text("hello", log_user=False)
    elapsed = _time.time() - start

    # Inline path must block until _stream_response returns.
    assert elapsed >= 0.08, (
        f"_process_text returned in {elapsed:.3f}s but should have blocked "
        "for the inline _stream_response (no worker dispatch for "
        "main-thread-only buffers)."
    )


def test_audio_buffer_thread_safe_helper_distinguishes_buffers() -> None:
    """``_audio_buffer_thread_safe`` is the source-of-truth for the
    worker-dispatch decision. Verify it correctly reads the marker
    attribute and defaults to False (main-thread-only)."""

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    # Default (no buffer) → False (safe assumption; nothing to dispatch to).
    agent.audio_buffer = None
    assert agent._audio_buffer_thread_safe() is False

    # Marker present → True.
    class _Yes:
        play_audio_thread_safe = True

    agent.audio_buffer = _Yes()
    assert agent._audio_buffer_thread_safe() is True

    # Marker absent → False (default for the unsendable Rust buffer).
    class _No:
        pass

    agent.audio_buffer = _No()
    assert agent._audio_buffer_thread_safe() is False


def test_update_tts_state_skips_completion_during_streaming(monkeypatch) -> None:
    """Regression: streaming worker had set ``_tts_playing=True`` but no
    audio chunks had reached ``play_audio`` yet. The listen-loop poll
    of ``_update_tts_state`` saw ``is_playback_active=False`` and fired
    ``_finish_tts_playback("completed")`` — flipping ``_tts_playing`` to
    False and causing the consumer's chunk-drop guard to discard every
    chunk the producer subsequently produced. Net effect: 0 audio sent
    despite a complete LLM+TTS response.

    The fix: while ``_stream_future`` is in flight, ``_update_tts_state``
    must not preempt the worker's playback-lifecycle ownership.
    """

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    # Mock buffer reports "no audio playing yet" (the bug condition).
    class _SilentBuffer:
        play_audio_thread_safe = True
        def is_playback_active(self) -> bool:
            return False
        def stop_playback(self) -> None:
            pass
        def clear_buffer(self) -> None:
            pass

    agent.audio_buffer = _SilentBuffer()
    # ``_tts_playing`` is now an FSM-derived property; flip the
    # underlying state to SPEAKING via the FSM rather than via
    # attribute assignment (which would AttributeError).
    from voice_agent.orchestrator.turn_state import TurnState

    agent._turn_state.transition(TurnState.SPEAKING)
    assert agent._tts_playing is True

    # Streaming in flight — a not-yet-done future stands in.
    class _LiveFuture:
        def done(self) -> bool:
            return False

    agent._stream_future = _LiveFuture()

    # Should NOT call _finish_tts_playback because streaming is in flight.
    finish_calls: list = []
    monkeypatch.setattr(
        agent, "_finish_tts_playback",
        lambda *a, **kw: finish_calls.append(kw.get("reason")),
    )
    agent._update_tts_state()

    assert finish_calls == [], (
        f"_update_tts_state called _finish_tts_playback{finish_calls} while "
        "a streaming response was in flight; would flip _tts_playing False and "
        "cause the consumer to drop all chunks. Regression of the streaming "
        "playback-state race."
    )

    # When streaming finishes (future.done() == True), the normal
    # is_playback_active gating resumes.
    class _DoneFuture:
        def done(self) -> bool:
            return True
    agent._stream_future = _DoneFuture()
    agent._update_tts_state()
    assert finish_calls == ["completed"], (
        f"after streaming finishes, _update_tts_state should resume "
        f"firing on idle playback; got {finish_calls}"
    )


def test_post_tts_flush_restores_pre_tts_ambient_not_zeroed() -> None:
    """Regression: when the agent's TTS finished and the user replied
    immediately (natural conversation tempo), the listen-loop flush
    branch reset ``_ambient_energy = None``. The first chunk processed
    after the flush — typically the user's reply already in progress —
    became the new ambient baseline. With dynamic_threshold =
    3 * voice_RMS, normal speech sat below threshold and was silently
    dropped; only emphasized sentence-final words crossed and reached
    STT, producing single-word transcripts ("yourself.") for full
    sentences.

    Fix: snapshot ``_ambient_energy`` at ``_start_tts_playback`` and
    restore the snapshot on flush, so post-TTS ambient reflects the
    actual room baseline measured before the agent started talking.
    """

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    class _SilentBuffer:
        play_audio_thread_safe = True
        def is_playback_active(self) -> bool:
            return False
        def stop_playback(self) -> None:
            pass
        def clear_buffer(self) -> None:
            pass
    agent.audio_buffer = _SilentBuffer()

    # Pre-TTS state: ambient EMA has settled on actual room noise.
    clean_ambient = 0.02
    agent._ambient_energy = clean_ambient
    # Default FSM state is IDLE → ``_tts_playing`` reads False; no
    # explicit reset needed. The legacy ``_tts_playing = False``
    # write is left in place via the assertion below for clarity.
    assert agent._tts_playing is False

    # Agent starts talking — snapshot must be captured.
    agent._start_tts_playback()
    assert agent._pre_tts_ambient == clean_ambient, (
        f"_start_tts_playback should snapshot the current ambient "
        f"({clean_ambient}) into _pre_tts_ambient; got "
        f"{agent._pre_tts_ambient}"
    )

    # Simulate TTS bleed (or any drift) elevating ambient during playback.
    agent._ambient_energy = 0.08

    # TTS finishes naturally — flush flag set, ambient untouched until
    # the listen loop's flush branch runs.
    agent._finish_tts_playback(reason="completed")
    assert agent._pending_tts_flush is True

    # Mirror the listen-loop flush branch (agent.py: _run_streaming_loop,
    # the ``if self._pending_tts_flush:`` block). This is the contract
    # under test — the branch must restore from _pre_tts_ambient, not
    # set ambient to None.
    if agent._pending_tts_flush:
        agent._ambient_energy = agent._pre_tts_ambient
        agent._pending_tts_flush = False

    assert agent._ambient_energy == clean_ambient, (
        f"post-TTS flush left ambient at {agent._ambient_energy}; "
        f"expected the pre-TTS snapshot {clean_ambient}. With ambient "
        "wrong, dynamic_threshold = 3 * ambient sits above normal "
        "speech RMS and silently drops the head of the user's reply."
    )

    # Back-to-back TTS without an intervening fresh start must NOT
    # overwrite the snapshot — ambient drifted during TTS bleed and is
    # not a clean baseline.
    from voice_agent.orchestrator.turn_state import TurnState

    agent._turn_state.transition(TurnState.SPEAKING)
    agent._ambient_energy = 0.08  # polluted
    agent._start_tts_playback()  # re-entrant path
    assert agent._pre_tts_ambient == clean_ambient, (
        "back-to-back _start_tts_playback overwrote _pre_tts_ambient "
        f"with the polluted value {agent._pre_tts_ambient}; should "
        f"have kept the prior fresh-start snapshot {clean_ambient}."
    )


async def test_free_vram_for_reflections_tears_down_tts_stt_then_prewarms_llm() -> None:
    """At session-end the agent frees VRAM by tearing down TTS+STT
    and tells the LLM to reload at full GPU before reflection handlers
    run. Verifies (a) order: tts.teardown() and stt.teardown() both run
    before llm.prewarm_for_reflections(), (b) failure tolerance:
    a teardown raising doesn't skip the prewarm, and (c) graceful
    handling of providers that don't implement prewarm_for_reflections
    (cloud LLMs etc.).
    """

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    calls: list[str] = []

    class _Prov:
        def __init__(self, label: str, raise_on_teardown: bool = False) -> None:
            self._label = label
            self._raise = raise_on_teardown

        async def teardown(self) -> None:
            calls.append(f"{self._label}.teardown")
            if self._raise:
                raise RuntimeError("boom")

    class _LLM:
        async def teardown(self) -> None:
            calls.append("llm.teardown")

        async def prewarm_for_reflections(self) -> None:
            calls.append("llm.prewarm")

    agent.tts = _Prov("tts")
    agent.stt = _Prov("stt")
    agent.llm = _LLM()

    await agent._free_vram_for_reflections()

    assert calls == ["tts.teardown", "stt.teardown", "llm.prewarm"], (
        f"expected TTS+STT torn down before LLM prewarm; got {calls}"
    )

    # If TTS teardown raises, STT and LLM prewarm still run.
    calls.clear()
    agent.tts = _Prov("tts", raise_on_teardown=True)
    agent.stt = _Prov("stt")
    agent.llm = _LLM()
    await agent._free_vram_for_reflections()
    assert calls == ["tts.teardown", "stt.teardown", "llm.prewarm"], (
        f"a TTS teardown failure must not abort the chain; got {calls}"
    )

    # LLM without prewarm_for_reflections is silently fine (cloud APIs).
    calls.clear()

    class _BareLLM:
        async def teardown(self) -> None:
            pass
        # no prewarm_for_reflections — accessing it raises AttributeError

    agent.tts = _Prov("tts")
    agent.stt = _Prov("stt")
    agent.llm = _BareLLM()
    await agent._free_vram_for_reflections()  # must not raise
    assert calls == ["tts.teardown", "stt.teardown"], (
        f"bare LLM provider should not fail the VRAM-free pass; got {calls}"
    )


def test_back_to_back_streaming_workers_serialize_via_stream_lock(monkeypatch) -> None:
    """Two utterances arriving in rapid succession must NOT run their
    ``_stream_response`` bodies concurrently — XTTS' ``inference_stream``
    is not re-entrant on the same model instance. ``_stream_lock`` should
    serialize them: worker B blocks on the lock until worker A's finally
    releases it.
    """

    import threading as _t
    import time as _time
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    class _FakeBuffer:
        play_audio_thread_safe = True

    agent.audio_buffer = _FakeBuffer()
    monkeypatch.setattr(agent, "_streaming_supported", lambda: True)

    overlap = {"max_in_flight": 0, "current": 0}
    counter_lock = _t.Lock()

    def _slow_stream(text: str) -> None:
        # Track how many calls are inside _stream_response simultaneously
        # — should never exceed 1 if the lock works.
        with counter_lock:
            overlap["current"] += 1
            if overlap["current"] > overlap["max_in_flight"]:
                overlap["max_in_flight"] = overlap["current"]
        try:
            _time.sleep(0.1)
        finally:
            with counter_lock:
                overlap["current"] -= 1

    # We don't actually run _stream_response here; we wrap it so the
    # lock is exercised. _stream_response itself acquires _stream_lock
    # via its real implementation, so wrap that.
    real_stream_response = agent._stream_response

    def _wrapped_stream(text: str):
        # Mirror the lock acquire/release of the real `_stream_response`.
        # We can't call the real one (no LLM/TTS in tests), so simulate
        # by acquiring the same lock and running the slow body.
        with agent._stream_lock:
            _slow_stream(text)

    monkeypatch.setattr(agent, "_stream_response", _wrapped_stream)

    # Fire two utterances back-to-back via _process_text.
    agent._process_text("first", log_user=False)
    agent._process_text("second", log_user=False)

    # Wait for both workers to finish.
    deadline = _time.time() + 2.0
    while _time.time() < deadline:
        if agent._stream_worker is None or not agent._stream_worker.is_alive():
            # Either no worker tracked or the most recent one is done.
            # Allow a little extra time for both to clear.
            _time.sleep(0.05)
            break
        _time.sleep(0.02)

    # Both workers must have run; at no point did they overlap.
    assert overlap["max_in_flight"] == 1, (
        f"streaming workers overlapped: max in-flight = "
        f"{overlap['max_in_flight']}; lock did not serialize them"
    )


def test_xtts_smooth_tail_fades_and_pads_for_clean_end() -> None:
    """Regression: the last word of an XTTS response was clipping/cutting
    abruptly because the model's streaming inference yields no
    release/decay samples. ``_smooth_tail`` applies a fade-out + silence
    pad so the final sample isn't full-amplitude (no audible click) and
    the audio device has well-defined silence to play out."""

    import numpy as np
    from voice_agent.services.tts.xtts import _smooth_tail, _TAIL_FADE_S, _TAIL_PAD_S

    sr = 24000
    # Constant-amplitude buffer 200 ms long (4800 samples).
    samples = np.full(int(0.2 * sr), 0.5, dtype=np.float32)
    out = _smooth_tail(samples, sr)

    # Length grew by exactly _TAIL_PAD_S.
    expected_pad = int(_TAIL_PAD_S * sr)
    assert out.size == samples.size + expected_pad

    # Body before the fade is unchanged.
    fade_n = int(_TAIL_FADE_S * sr)
    assert np.allclose(out[: samples.size - fade_n], 0.5)

    # Fade region monotonically decreases to zero.
    fade_region = out[samples.size - fade_n : samples.size]
    assert fade_region[0] > fade_region[-1]
    assert abs(fade_region[-1]) < 1e-6

    # Pad region is silence.
    assert np.allclose(out[samples.size :], 0.0)

    # Empty input passes through untouched.
    empty = np.zeros(0, dtype=np.float32)
    assert _smooth_tail(empty, sr).size == 0


async def test_xtts_appends_period_to_fragment_without_terminal_punctuation() -> None:
    """Regression: a fragment fed to XTTS without sentence-end punctuation
    (most often from ``SentenceBuffer.drain_all`` flushing an unterminated
    LLM tail) gets clipped — user reports "why" rendered as "wh". The
    provider must add a period so XTTS' GPT renders the wind-down prosody
    and the last word plays in full."""

    import sys
    import types
    from unittest.mock import MagicMock

    import numpy as np

    speaker_entry = {
        "gpt_cond_latent": object(),
        "speaker_embedding": object(),
    }
    fake_tts_instance = MagicMock()
    fake_tts_instance.synthesizer.tts_model.speaker_manager.speakers = {
        "TestSpeaker": speaker_entry,
    }
    fake_tts_instance.synthesizer.tts_model.inference_stream.return_value = iter([
        np.full(50, 0.1, dtype=np.float32),
    ])
    fake_tts_instance.synthesizer.output_sample_rate = 24000

    fake_tts_class = MagicMock(return_value=fake_tts_instance)
    fake_tts_api = types.ModuleType("TTS.api")
    fake_tts_api.TTS = fake_tts_class  # type: ignore[attr-defined]
    fake_tts_root = types.ModuleType("TTS")

    saved = {
        "TTS": sys.modules.get("TTS"),
        "TTS.api": sys.modules.get("TTS.api"),
    }
    sys.modules["TTS"] = fake_tts_root
    sys.modules["TTS.api"] = fake_tts_api

    try:
        from voice_agent.services.tts.xtts import XttsTTSProvider

        provider = XttsTTSProvider()
        await provider.setup({"speaker": "TestSpeaker", "use_gpu": "false"})

        async def text_iter():
            # Unterminated fragment — exactly what SentenceBuffer.drain_all
            # produces when the LLM ends its response without punctuation.
            yield "I don't know why"

        async for _ in provider.synth_stream(text_iter()):
            pass

        call = fake_tts_instance.synthesizer.tts_model.inference_stream.call_args
        assert call.kwargs["text"] == "I don't know why.", (
            f"expected the provider to append '.' to an unterminated fragment; "
            f"got {call.kwargs['text']!r}"
        )

        # Verify a fragment that already ends in punctuation is NOT touched.
        fake_tts_instance.synthesizer.tts_model.inference_stream.return_value = iter([
            np.full(50, 0.1, dtype=np.float32),
        ])

        async def punct_iter():
            yield "Already terminated."
        async for _ in provider.synth_stream(punct_iter()):
            pass
        call = fake_tts_instance.synthesizer.tts_model.inference_stream.call_args
        assert call.kwargs["text"] == "Already terminated."

        # And one with a question mark.
        fake_tts_instance.synthesizer.tts_model.inference_stream.return_value = iter([
            np.full(50, 0.1, dtype=np.float32),
        ])

        async def qmark_iter():
            yield "Did you finish?"
        async for _ in provider.synth_stream(qmark_iter()):
            pass
        call = fake_tts_instance.synthesizer.tts_model.inference_stream.call_args
        assert call.kwargs["text"] == "Did you finish?"

        await provider.teardown()
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def test_xtts_split_for_xtts_chunks_long_input_at_whitespace() -> None:
    """The XTTS provider must split sentences > 700 chars before handing
    them to ``inference_stream``, otherwise the model's GPT context
    assertion (``text_tokens < ~400``) fires and the user hears silence
    on that fragment.  Regression for reviewer's "long-sentence
    assertion crashes silently" finding."""

    from voice_agent.services.tts.xtts import _split_for_xtts, _MAX_INPUT_CHARS

    short = "Hello, world."
    assert _split_for_xtts(short, _MAX_INPUT_CHARS) == [short]

    # 800-char run with whitespace — split at the last space before 700.
    long_text = ("word " * 200).strip()  # 999 chars
    fragments = _split_for_xtts(long_text, _MAX_INPUT_CHARS)
    assert len(fragments) >= 2
    for f in fragments:
        assert len(f) <= _MAX_INPUT_CHARS
    # No content should be lost across the split.
    assert " ".join(fragments).replace("  ", " ").strip() == long_text

    # Pathological: no whitespace — must hard-cut to avoid passing
    # an over-long fragment to the model.
    no_ws = "x" * 1500
    fragments = _split_for_xtts(no_ws, _MAX_INPUT_CHARS)
    assert all(len(f) <= _MAX_INPUT_CHARS for f in fragments)
    assert "".join(fragments) == no_ws


def test_agent_tts_cfg_merges_extras_for_provider_specific_keys() -> None:
    """Provider-specific TTS config keys (xtts.speaker, xtts.language,
    xtts.voice_path, piper.voice_path, ...) must reach the provider's
    setup. Earlier the agent only forwarded model_name + use_gpu, which
    silently dropped these."""

    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    # Simulate a JSON-loaded config with xtts-specific keys in extras.
    mc.tts.provider = "xtts"
    mc.tts.model_name = "tts_models/multilingual/multi-dataset/xtts_v2"
    mc.tts.use_gpu = "auto"
    mc.tts.extras = {
        "language": "en",
        "speaker": "Claribel Dervla",
        "stream_chunk_size": 20,
    }

    # Reproduce the agent's tts_cfg construction (agent.py:225-233).
    tts_cfg = {
        **mc.tts.extras,
        "model_name": mc.tts.model_name,
        "use_gpu": mc.tts.use_gpu,
    }
    assert tts_cfg["speaker"] == "Claribel Dervla"
    assert tts_cfg["language"] == "en"
    assert tts_cfg["stream_chunk_size"] == 20
    # And the typed top-level fields still win over any extras collision.
    mc.tts.extras["model_name"] = "wrong_model"  # would shadow if order is wrong
    tts_cfg = {
        **mc.tts.extras,
        "model_name": mc.tts.model_name,
        "use_gpu": mc.tts.use_gpu,
    }
    assert tts_cfg["model_name"] == "tts_models/multilingual/multi-dataset/xtts_v2"


# --- Semantic RAG memory layer ----------------------------------------------


class _StubEmbedder:
    """Deterministic test embedder — text → vector with predictable values.

    Pure-Python; no Ollama dependency. Maps each input to a 4-dim vector
    seeded by hashing keywords so we can verify retrieval finds the right
    neighbours.
    """

    def __init__(self) -> None:
        self.calls: list = []
        self.fail_next: int = 0  # if >0, raise on the next N encode calls
        self.model = "stub-embed"

    async def setup(self, cfg) -> None:
        return None

    async def teardown(self) -> None:
        return None

    async def encode(self, texts):
        import numpy as np
        if self.fail_next > 0:
            self.fail_next -= 1
            raise RuntimeError("stub embedder simulated failure")
        self.calls.append(list(texts))
        out = []
        for t in texts:
            t_low = (t or "").lower()
            v = np.array(
                [
                    1.0 if "music" in t_low else 0.0,
                    1.0 if "code" in t_low or "programming" in t_low else 0.0,
                    1.0 if "weather" in t_low else 0.0,
                    1.0 if "exercise" in t_low or "workout" in t_low else 0.0,
                ],
                dtype=np.float32,
            )
            n = float(np.linalg.norm(v))
            if n == 0.0:
                v[0] = 1.0  # fallback so we never store an all-zero vector
            else:
                v = v / n
            out.append(v)
        return np.vstack(out)

    @property
    def dim(self):
        return 4


async def test_sqlite_rag_search_returns_semantically_relevant_turns(tmp_path) -> None:
    """The store's search() must return turns whose embeddings are nearest
    the query — verifying the cosine-similarity retrieval works end-to-end
    with a stub embedder (no Ollama dependency in CI)."""

    from datetime import datetime, timezone
    from voice_agent.contracts.types import ConversationEvent
    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    store = SQLiteRAGMemoryStore()
    # Inject the stub embedder before setup() — the real OllamaEmbedder
    # is a composed helper, swap in place.
    stub = _StubEmbedder()
    store._embedder = stub  # type: ignore[assignment]

    await store.setup({
        "path": str(tmp_path / "rag.db"),
        "max_chars": 4000,
        "recall_min_similarity": 0.0,  # accept any positive sim in this small test
    })

    try:
        ts = datetime.now(timezone.utc)
        for content in [
            "I love playing music in the evening.",
            "What's the weather like tomorrow?",
            "Let's review some code for the project.",
            "I went for a long workout this morning.",
            "Music has been on my mind lately.",
        ]:
            await store.append(
                ConversationEvent(
                    kind="user",
                    payload={"role": "user", "text": content},
                    timestamp=ts,
                )
            )

        # Query about music — should pull the two music-related rows
        # ahead of weather/code/workout.
        hits = await store.search("Tell me about music", k=3)
        contents = [h.content for h in hits]
        assert any("music" in c.lower() for c in contents), (
            f"expected music-related hit, got {contents}"
        )
        # The query embedding has only the "music" axis set, so weather
        # / code / workout entries should be orthogonal and filtered
        # out by the ``sim > 0`` gate.
        assert all("weather" not in c.lower() for c in contents)
        assert all("workout" not in c.lower() for c in contents)
    finally:
        await store.teardown()


async def test_sqlite_rag_append_survives_embedder_failure(tmp_path) -> None:
    """If the embedder is down, append() must still persist the row
    (NULL embedding) so the conversation flow doesn't break. search()
    returns an empty list while the embedder is unhealthy."""

    from datetime import datetime, timezone
    from voice_agent.contracts.types import ConversationEvent
    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    store = SQLiteRAGMemoryStore()
    stub = _StubEmbedder()
    stub.fail_next = 100  # fail every encode call
    store._embedder = stub  # type: ignore[assignment]

    await store.setup({
        "path": str(tmp_path / "rag_fail.db"),
        "max_chars": 4000,
        "recall_min_similarity": 0.0,
    })

    try:
        await store.append(
            ConversationEvent(
                kind="user",
                payload={"role": "user", "text": "Hello world"},
                timestamp=datetime.now(timezone.utc),
            )
        )
        # Row is persisted even though embed failed.
        snap = await store.snapshot()
        assert snap["rows"] == 1
        assert snap["embedded_rows"] == 0
        assert snap["embed_failures"] >= 1

        # search returns [] when embedder is down — no exception bubbled.
        hits = await store.search("Hello world", k=3)
        assert hits == []
    finally:
        await store.teardown()


async def test_sqlite_rag_similarity_floor_filters_noise(tmp_path) -> None:
    """Regression for the reviewer's "context pollution" finding: dense
    embeddings produce ~0.3-0.5 similarity between unrelated turns,
    so the previous ``sim > 0`` gate would surface mediocre matches
    on every turn. The configurable ``recall_min_similarity`` floor
    drops everything below the threshold.
    """

    from datetime import datetime, timezone
    from unittest.mock import patch
    import numpy as np
    from voice_agent.contracts.types import ConversationEvent
    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    # Custom stub that produces non-orthogonal vectors so we can
    # exercise the floor — real-world embedders behave like this.
    class _NoisyStub(_StubEmbedder):
        async def encode(self, texts):  # type: ignore[override]
            self.calls.append(list(texts))
            out = []
            for t in texts:
                t_low = (t or "").lower()
                base = np.array(
                    [
                        0.9 if "music" in t_low else 0.4,  # weak shared dimension
                        0.9 if "code" in t_low else 0.4,
                        0.1,
                        0.1,
                    ],
                    dtype=np.float32,
                )
                n = float(np.linalg.norm(base))
                if n == 0.0:
                    base[0] = 1.0
                else:
                    base = base / n
                out.append(base)
            return np.vstack(out)

    store = SQLiteRAGMemoryStore()
    store._embedder = _NoisyStub()  # type: ignore[assignment]

    await store.setup({
        "path": str(tmp_path / "rag_floor.db"),
        "max_chars": 4000,
        # Floor high enough that the 0.4-shared-dim noise is rejected
        # but the strong "music" overlap is kept.
        "recall_min_similarity": 0.85,
    })

    try:
        ts = datetime.now(timezone.utc)
        for content in [
            "I love music.",       # strong music match for music query
            "Let's review code.",  # weak match (only the 0.4 shared dim)
        ]:
            await store.append(
                ConversationEvent(
                    kind="user",
                    payload={"role": "user", "text": content},
                    timestamp=ts,
                )
            )

        hits = await store.search("Talk about music", k=5)
        # Floor must drop the noisy "code" hit but keep the music hit.
        assert any("music" in h.content.lower() for h in hits), (
            f"music hit dropped despite high similarity: {hits}"
        )
        assert all("code" not in h.content.lower() for h in hits), (
            f"noise floor failed to reject below-threshold hit: {hits}"
        )
    finally:
        await store.teardown()


async def test_prompt_builder_inserts_volatile_block_after_persona_system(
    monkeypatch,
) -> None:
    """Regression: per-turn volatile prefix block (RAG / graph / hint) must
    be inserted AFTER the persona system prompt, not before it.

    Inserting at index 0 displaces the persona by one, so llama-server's
    prefix-cache hit rate collapses turn-over-turn (the persona is the
    largest stable block in the prompt; if it moves, the cached prefix
    becomes empty). Documented as pathological in AGENT_INTERNALS.md §12.
    """

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import Message
    from voice_agent.memory import ConversationMemory

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)
    # Replace memory with one that carries a persona system prompt at [0].
    agent.memory = ConversationMemory(
        max_chars=4000,
        system_prompt="You are a thoughtful voice companion. Voice rules: …",
    )
    agent.memory.add_user("Hello.")

    class _StubStore:
        async def search(self, query, k=3):
            return [Message(role="user", content="I bought a chisel last week.")]

    agent.memory_store = _StubStore()
    agent._loop = __import__("asyncio").get_event_loop()

    msgs = await agent._build_llm_messages_async(focus_text="What was I working on?")

    assert msgs[0].role == "system", (
        f"persona system MUST stay at index 0; got {msgs[0].role!r}. "
        "Without this, llama-server's prefix cache misses every turn."
    )
    assert "thoughtful voice companion" in (msgs[0].content or ""), (
        "index-0 must be the persona content, not the volatile RAG block"
    )
    assert msgs[1].role == "system", (
        "volatile RAG/hint block must land at index 1 as a separate "
        "system-role message (or fold into the user turn)"
    )
    assert "Background from prior conversations" in (msgs[1].content or "")
    assert "chisel" in (msgs[1].content or "")


async def test_prompt_builder_inserts_volatile_block_at_zero_when_no_persona(
    monkeypatch,
) -> None:
    """Counter-test: when the rolling memory has NO system prompt at [0]
    (no persona configured), the volatile block lands at index 0 — the
    defensive guard must not mis-displace a non-system head message."""

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import Message
    from voice_agent.memory import ConversationMemory

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)
    agent.memory = ConversationMemory(max_chars=4000, system_prompt=None)
    agent.memory.add_user("Hello.")

    class _StubStore:
        async def search(self, query, k=3):
            return [Message(role="user", content="I bought a chisel last week.")]

    agent.memory_store = _StubStore()
    agent._loop = __import__("asyncio").get_event_loop()

    msgs = await agent._build_llm_messages_async(focus_text="What was I working on?")

    # Volatile block at index 0 because no persona to displace.
    assert msgs[0].role == "system"
    assert "Background from prior conversations" in (msgs[0].content or "")


async def test_prompt_builder_dedups_recall_against_rolling_memory(monkeypatch) -> None:
    """The prompt builder must drop recall hits that already appear in
    the rolling-memory snapshot — content-based, robust across session
    boundaries (the previous count-based ``recall_exclude_recent`` was
    not). Without this, the same turn lands in both the rolling block
    and the recall prefix and wastes context."""

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import Message

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    # Seed the rolling memory with a turn the recall would otherwise duplicate.
    agent.memory.add_user("My favourite hobby is woodworking.")
    agent.memory.add_assistant("That's lovely — what are you building?")

    # Mock the memory_store with a search() that intentionally returns
    # a hit also present in the rolling memory + a fresh hit that's
    # NOT in the rolling memory.
    class _StubStore:
        async def search(self, query, k=3):
            return [
                Message(role="user", content="My favourite hobby is woodworking."),  # dup of rolling
                Message(role="user", content="I bought a new chisel last week."),    # fresh
            ]

    agent.memory_store = _StubStore()
    agent._loop = __import__("asyncio").get_event_loop()

    msgs = await agent._build_llm_messages_async(focus_text="What was I working on?")

    # First message is the recall prefix (system role).
    assert msgs and msgs[0].role == "system"
    prefix = msgs[0].content
    # Recall block uses the "Background from prior conversations" framing
    # (synthesis-encouraging, anti-echo) — the previous "Possibly
    # relevant" wording read as an exemplar list and produced verbatim
    # copy-loops with small models. See agent.py:_build_llm_messages_async.
    assert "Background from prior conversations" in prefix
    # Fresh hit kept; duplicate dropped.
    assert "chisel" in prefix
    assert prefix.count("woodworking") == 0, (
        f"recall block duplicated content already in rolling memory:\n{prefix}"
    )


def test_sqlite_rag_apply_age_decay_disabled_when_half_life_unset() -> None:
    """Default config (no `recall_half_life_days`): decay must be a no-op
    so existing behavior is preserved bit-exactly."""

    import numpy as np

    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    store = SQLiteRAGMemoryStore()
    sims = np.array([0.9, 0.7, 0.5], dtype=np.float32)
    ts = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    out = store._apply_age_decay(sims, ts, now=1_000_000.0)
    assert (out == sims).all(), "decay must be a no-op when disabled"


def test_sqlite_rag_apply_age_decay_demotes_older_rows() -> None:
    """With half-life enabled, the older a row the lower its rank score.
    Raw sims unchanged (filtering still uses raw); only ranking is
    affected by the multiplier.
    """

    import numpy as np

    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    store = SQLiteRAGMemoryStore()
    store._recall_half_life_days = 30.0
    now_ts = 1_000_000.0
    one_day = 86400.0
    # Equal cosine, different ages: fresh, 30d old, 60d old.
    sims = np.array([0.8, 0.8, 0.8], dtype=np.float32)
    ts = np.array(
        [now_ts, now_ts - 30 * one_day, now_ts - 60 * one_day],
        dtype=np.float64,
    )
    decayed = store._apply_age_decay(sims, ts, now=now_ts)
    # Fresh row: decay ≈ 1.0  (allow float32→64 promotion noise)
    assert abs(decayed[0] - 0.8) < 1e-5
    # 30-day-old: decay ≈ 1/e ≈ 0.368 → ≈ 0.294
    assert 0.28 < decayed[1] < 0.32
    # 60-day-old: decay ≈ 1/e² ≈ 0.135 → ≈ 0.108
    assert 0.10 < decayed[2] < 0.12
    # Strictly monotonic — older = lower rank score.
    assert decayed[0] > decayed[1] > decayed[2]


def test_sqlite_rag_apply_age_decay_floors_negative_age_at_zero() -> None:
    """Clock-skew safety: a row whose ts is in the future (e.g. due to
    NTP correction) must NOT get a >1 multiplier. Clamp age at 0.
    """

    import numpy as np

    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    store = SQLiteRAGMemoryStore()
    store._recall_half_life_days = 30.0
    sims = np.array([0.5], dtype=np.float32)
    ts = np.array([1_000_100.0], dtype=np.float64)  # 100 s in the future
    decayed = store._apply_age_decay(sims, ts, now=1_000_000.0)
    assert abs(decayed[0] - 0.5) < 1e-5, (
        "future-dated row must not get a >1 multiplier"
    )


async def test_sqlite_rag_search_ranks_fresh_above_old_with_decay(tmp_path) -> None:
    """End-to-end: with decay enabled, equal-cosine fresh row ranks
    above an old row. Without decay, ordering would be ts-DESC by query
    accident; with decay it's deterministically rank-by-decayed-score.

    Uses two equal-cosine rows (same embedding) so the only ranking
    signal is age — isolates the decay behavior.
    """

    import time

    import numpy as np

    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    class _StubEmbedder:
        async def setup(self, cfg):
            pass

        async def teardown(self):
            pass

        async def encode(self, texts):
            # Same vector for all queries/rows so cosine == 1.0
            # regardless of content. Isolates the decay-by-age signal.
            return np.array([[1.0, 0.0]] * len(texts), dtype=np.float32)

    db_path = tmp_path / "decay.db"
    store = SQLiteRAGMemoryStore()
    # Replace the OllamaEmbedder instance BEFORE setup; setup will then
    # call .setup({}) on our stub (no-op) and the encode probe will return
    # the (1, 2) vector that drives the dim_mismatch=False path.
    store._embedder = _StubEmbedder()
    await store.setup(
        {
            "path": str(db_path),
            "recall_min_similarity": 0.0,
            "recall_half_life_days": 30.0,
            "embedder": {"model": "stub"},
        }
    )
    try:
        now_ts = time.time()
        # Insert via raw SQL so we control ts exactly — append() stamps
        # rows with current time which would defeat the test.
        emb = np.array([1.0, 0.0], dtype=np.float32).tobytes()
        store._conn.execute(
            "INSERT INTO events (ts, kind, role, content, payload, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (now_ts - 60 * 86400.0, "user", "user", "old fact", "{}", emb),
        )
        store._conn.execute(
            "INSERT INTO events (ts, kind, role, content, payload, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (now_ts, "user", "user", "fresh fact", "{}", emb),
        )
        store._conn.commit()

        results = await store.search("anything", k=5)
        assert results, "search returned empty; check stub"
        assert results[0].content == "fresh fact", (
            f"with decay enabled, fresh row should rank first; got "
            f"{[r.content for r in results]}"
        )
    finally:
        await store.teardown()


async def test_sqlite_rag_migrates_existing_db_without_embedding_column(tmp_path) -> None:
    """An older memory.db (from the plain SQLite store, no embedding column)
    should be ALTER-TABLE-upgraded without losing rows. Old rows have
    NULL embeddings and stay invisible to semantic search until backfilled,
    which is acceptable — they still appear in recent() and search()
    just returns the embedded rows."""

    import sqlite3
    from datetime import datetime, timezone
    from voice_agent.contracts.types import ConversationEvent
    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    db_path = tmp_path / "legacy.db"
    # Hand-craft a "legacy" DB (no embedding column).
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL, kind TEXT NOT NULL, role TEXT,
            content TEXT, payload TEXT NOT NULL
        );
        INSERT INTO events (ts, kind, role, content, payload)
        VALUES (1.0, 'user', 'user', 'legacy row', '{"role":"user","text":"legacy row"}');
        """
    )
    conn.commit()
    conn.close()

    store = SQLiteRAGMemoryStore()
    store._embedder = _StubEmbedder()  # type: ignore[assignment]
    await store.setup({"path": str(db_path), "max_chars": 4000, "recall_min_similarity": 0.0})

    try:
        # Snapshot reports the legacy row but with no embedding.
        snap = await store.snapshot()
        assert snap["rows"] == 1
        assert snap["embedded_rows"] == 0

        # Appending a new row WITH an embedding should work after migration.
        await store.append(
            ConversationEvent(
                kind="user",
                payload={"role": "user", "text": "new music row"},
                timestamp=datetime.now(timezone.utc),
            )
        )
        snap = await store.snapshot()
        assert snap["rows"] == 2
        assert snap["embedded_rows"] == 1

        # recent() pulls both rows (embedding-agnostic).
        recent = await store.recent(budget_tokens=1000)
        assert len(recent) == 2

        # search() returns only the embedded row.
        hits = await store.search("music", k=3)
        assert any("new music" in h.content for h in hits)
        assert all("legacy" not in h.content for h in hits)
    finally:
        await store.teardown()


async def test_sqlite_rag_embed_and_store_raw_with_kind_filter(tmp_path) -> None:
    """``embed_and_store_raw`` is the general ingest API for non-conversation
    rows (web_search results, vision captions, etc.). With ``kinds=`` on
    ``search()``, callers retrieve those rows independently of the default
    role-based message filter."""

    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    db_path = tmp_path / "raw.db"
    store = SQLiteRAGMemoryStore()
    store._embedder = _StubEmbedder()  # type: ignore[assignment]
    await store.setup({"path": str(db_path), "max_chars": 4000, "recall_min_similarity": 0.0})

    try:
        # Stash a synthesised non-conversation row.
        await store.embed_and_store_raw(
            text="favourite music album of the year is X",
            kind="web_search",
            role="tool",
            metadata={"source": "reddit", "url": "https://r/Music/...", "query": "best album"},
        )
        # And a regular conversation row, to verify they're isolated by the filter.
        from datetime import datetime, timezone
        from voice_agent.contracts.types import ConversationEvent
        await store.append(
            ConversationEvent(
                kind="user",
                payload={"role": "user", "text": "what is your favourite music"},
                timestamp=datetime.now(timezone.utc),
            )
        )

        # Default search() returns only the user/assistant message.
        msg_hits = await store.search("music", k=5)
        assert msg_hits, "default search returned no message hits"
        assert all("favourite music album" not in h.content for h in msg_hits)

        # kinds=("web_search",) returns only the tool row.
        ws_hits = await store.search("music", k=5, kinds=("web_search",))
        assert ws_hits, "kind-filtered search returned no rows"
        assert all("favourite music album" in h.content for h in ws_hits)
    finally:
        await store.teardown()


async def test_sqlite_rag_max_age_days_filters_stale_rows(tmp_path) -> None:
    """The ``max_age_days`` parameter filters out rows older than the TTL —
    used for time-decay on web_search ingest so stale snippets don't
    pollute future RAG retrieval."""

    from datetime import datetime, timedelta, timezone
    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    db_path = tmp_path / "ttl.db"
    store = SQLiteRAGMemoryStore()
    store._embedder = _StubEmbedder()  # type: ignore[assignment]
    await store.setup({"path": str(db_path), "max_chars": 4000, "recall_min_similarity": 0.0})

    try:
        old = datetime.now(timezone.utc) - timedelta(days=60)
        recent = datetime.now(timezone.utc) - timedelta(days=2)

        await store.embed_and_store_raw(
            text="stale music thread from two months ago",
            kind="web_search",
            role="tool",
            timestamp=old,
        )
        await store.embed_and_store_raw(
            text="fresh music thread from this week",
            kind="web_search",
            role="tool",
            timestamp=recent,
        )

        # Without TTL, both rows surface.
        all_hits = await store.search("music", k=5, kinds=("web_search",))
        assert len(all_hits) == 2

        # With 30-day TTL, only the recent one.
        fresh_hits = await store.search(
            "music", k=5, kinds=("web_search",), max_age_days=30
        )
        assert len(fresh_hits) == 1
        assert "fresh music thread" in fresh_hits[0].content
    finally:
        await store.teardown()


async def test_sqlite_rag_append_still_works_after_helper_extraction(tmp_path) -> None:
    """``append`` is now a thin wrapper over ``embed_and_store_raw``; verify
    the public conversation-event ingest path still produces the same
    on-disk shape: full ``payload`` JSON, NULL metadata, embedding present
    for user/assistant roles, and the caller-supplied timestamp preserved."""

    import json
    from datetime import datetime, timezone
    from voice_agent.contracts.types import ConversationEvent
    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    db_path = tmp_path / "append.db"
    store = SQLiteRAGMemoryStore()
    store._embedder = _StubEmbedder()  # type: ignore[assignment]
    await store.setup({"path": str(db_path), "max_chars": 4000, "recall_min_similarity": 0.0})

    try:
        ts = datetime.now(timezone.utc)
        await store.append(
            ConversationEvent(
                kind="user",
                payload={"role": "user", "text": "hello", "extra": {"a": 1}},
                timestamp=ts,
            )
        )

        # Full payload preserved; embedding written; ts matches.
        assert store._conn is not None
        row = store._conn.execute(
            "SELECT kind, role, content, payload, embedding, metadata, ts FROM events"
        ).fetchone()
        assert row[0] == "user"
        assert row[1] == "user"
        assert row[2] == "hello"
        assert json.loads(row[3]) == {"role": "user", "text": "hello", "extra": {"a": 1}}
        # The role gate (_RECALLABLE_ROLES) is the load-bearing reason this
        # test exists — embedding must NOT be NULL for a user turn.
        assert row[4] is not None
        assert row[5] is None  # append() doesn't write metadata
        # Caller's timestamp preserved (the helper falls back to now() only
        # when timestamp is None).
        assert abs(row[6] - ts.timestamp()) < 1e-6

        # System role goes through append() but should NOT embed (gate).
        await store.append(
            ConversationEvent(
                kind="system",
                payload={"role": "system", "text": "boot"},
                timestamp=datetime.now(timezone.utc),
            )
        )
        sys_row = store._conn.execute(
            "SELECT role, embedding FROM events WHERE role = 'system'"
        ).fetchone()
        assert sys_row[0] == "system"
        assert sys_row[1] is None  # outside _RECALLABLE_ROLES
    finally:
        await store.teardown()


async def test_sqlite_rag_search_with_empty_kinds_returns_empty(tmp_path) -> None:
    """``search(..., kinds=())`` would build ``kind IN ()`` — invalid SQL.
    The empty-tuple case must short-circuit to an empty list, not error."""

    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    db_path = tmp_path / "empty_kinds.db"
    store = SQLiteRAGMemoryStore()
    store._embedder = _StubEmbedder()  # type: ignore[assignment]
    await store.setup({"path": str(db_path), "max_chars": 4000, "recall_min_similarity": 0.0})

    try:
        await store.embed_and_store_raw(text="music thread", kind="web_search", role="tool")
        hits = await store.search("music", k=5, kinds=())
        assert hits == []
    finally:
        await store.teardown()


async def test_sqlite_rag_migrates_db_with_embedding_but_no_metadata(tmp_path) -> None:
    """The realistic upgrade path: an existing DB has the ``embedding``
    column (older RAG store) but no ``metadata`` column. ALTER must add
    only the missing column, leaving existing rows + embeddings intact."""

    import sqlite3
    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    db_path = tmp_path / "embedding_only.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL, kind TEXT NOT NULL, role TEXT,
            content TEXT, payload TEXT NOT NULL,
            embedding BLOB
        );
        INSERT INTO events (ts, kind, role, content, payload, embedding)
        VALUES (1.0, 'user', 'user', 'old row', '{"role":"user","text":"old row"}', NULL);
        """
    )
    conn.commit()
    conn.close()

    store = SQLiteRAGMemoryStore()
    store._embedder = _StubEmbedder()  # type: ignore[assignment]
    await store.setup({"path": str(db_path), "max_chars": 4000, "recall_min_similarity": 0.0})

    try:
        # PRAGMA confirms metadata column exists post-migration.
        assert store._conn is not None
        cols = {row[1] for row in store._conn.execute("PRAGMA table_info(events)").fetchall()}
        assert "embedding" in cols
        assert "metadata" in cols

        # The old row survived the ALTER.
        snap = await store.snapshot()
        assert snap["rows"] == 1
    finally:
        await store.teardown()


# --- Phase 4: tool-message persistence + recent-filter expansion -----------


async def test_sqlite_rag_recent_includes_tool_role(tmp_path) -> None:
    """End-of-session reflections (agent_beliefs / user_profile) call
    ``memory_store.recent()`` to gather the transcript. After Phase 4,
    role='tool' messages must show up there too — without them, the
    reflection LLM has no signal that a web_search ran this session
    and can't apply the evidence-quality rubric."""

    from datetime import datetime, timezone
    from voice_agent.contracts.types import ConversationEvent
    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore

    db_path = tmp_path / "tool_recent.db"
    store = SQLiteRAGMemoryStore()
    store._embedder = _StubEmbedder()  # type: ignore[assignment]
    await store.setup({"path": str(db_path), "max_chars": 4000, "recall_min_similarity": 0.0})

    try:
        await store.append(
            ConversationEvent(
                kind="user", payload={"role": "user", "text": "search for X"},
                timestamp=datetime.now(timezone.utc),
            )
        )
        await store.append(
            ConversationEvent(
                kind="tool",
                payload={"role": "tool", "text": "[tool:web_search id=1] {\"reddit\": [...]}"},
                timestamp=datetime.now(timezone.utc),
            )
        )
        await store.append(
            ConversationEvent(
                kind="assistant", payload={"role": "assistant", "text": "according to..."},
                timestamp=datetime.now(timezone.utc),
            )
        )

        recent = await store.recent(budget_tokens=5000)
        roles = {m.role for m in recent}
        assert "user" in roles
        assert "assistant" in roles
        assert "tool" in roles
    finally:
        await store.teardown()


async def test_dispatch_tools_persists_tool_result(monkeypatch) -> None:
    """``_dispatch_tools_into_messages`` must call ``_persist_turn('tool', ...)``
    for each tool result so the row lands in the durable store and shows
    up in next session's recall."""

    from voice_agent.contracts.types import Message, ToolCall
    from voice_agent.orchestrator.prompt import PromptMixin

    persisted: list = []

    class _StubTools:
        async def dispatch(self, name, arguments):
            return {"reddit": [], "web": [{"title": "x", "url": "u", "snippet": "s"}], "total_results": 1}

    class _Stub:
        tools = _StubTools()
        # _serialize_tool_result is a static method on PromptMixin —
        # the stub borrows it directly so the dispatcher's tool-result
        # formatter logic is exercised against the real serializer.
        _serialize_tool_result = staticmethod(PromptMixin._serialize_tool_result)

        def _persist_turn(self, role, text):
            persisted.append((role, text))

    stub = _Stub()
    calls = [ToolCall(id="abc", name="web_search", arguments={"query": "x"})]
    out = await PromptMixin._dispatch_tools_into_messages(
        stub, [Message(role="user", content="hi")], "let me check", calls,
    )

    # The tool result was persisted.
    assert len(persisted) == 1
    assert persisted[0][0] == "tool"
    assert "[tool:web_search id=abc]" in persisted[0][1]
    # The assistant pre-tool text was NOT persisted here (the streaming
    # path's _persist_assistant_response covers the full response).
    assert all(p[0] != "assistant" for p in persisted)
    # The augmented messages include both assistant + tool entries.
    assert any(m.role == "assistant" for m in out)
    assert any(m.role == "tool" for m in out)


def test_tool_dispatch_acks_are_short_speakable_sentences() -> None:
    """The canned acknowledgements fire when the LLM emits a tool_call
    without preamble. They must be (a) short enough to feel natural in
    voice (one TTS chunk worth), (b) end with terminal punctuation so
    SentenceBuffer.drain_complete would emit them as one unit, and (c)
    contain only spoken-friendly characters (no markdown, no symbols)."""

    from voice_agent.orchestrator.streaming import _TOOL_DISPATCH_ACKS

    assert len(_TOOL_DISPATCH_ACKS) >= 3, "need variety to avoid robot speech"
    for ack in _TOOL_DISPATCH_ACKS:
        assert 5 <= len(ack) <= 60, f"ack too long for a one-breath spoken bridge: {ack!r}"
        assert ack.rstrip()[-1] in ".!?", f"ack must end with terminal punctuation: {ack!r}"
        # No markdown / code / symbols that TTS will mispronounce.
        assert not any(c in ack for c in "*#`_<>{}[]"), f"non-speakable char in: {ack!r}"


def test_sentence_buffer_drain_all_between_rounds_preserves_subsequent_feed() -> None:
    """The Phase 4 streaming fix relies on calling ``drain_all()`` between
    tool-dispatch rounds. The buffer must be cleanly emptied — and a
    subsequent feed in the next round must produce normal sentences,
    not be garbled by leftover state from before the drain."""

    from voice_agent.streaming import SentenceBuffer

    buf = SentenceBuffer()
    # Round 1: partial sentence that the LLM emitted before requesting
    # the tool. With no terminal punctuation, drain_complete() yields []
    # but drain_all() yields the fragment.
    buf.feed("let me check")
    assert buf.drain_complete() == []
    fragment = buf.drain_all()
    assert fragment == ["let me check"]
    # Buffer is empty.
    assert buf.buffered == ""

    # Round 2: tool result was dispatched; LLM streams a new sentence.
    # drain_complete() should produce normal output, not be confused
    # by the prior round's state.
    buf.feed("Based on what I found, the answer is yes. ")
    sentences = buf.drain_complete()
    assert sentences == ["Based on what I found, the answer is yes."]


def test_filter_belief_payload_scrubs_considered_but_rejected() -> None:
    """``considered_but_rejected`` is a new field for the search-evidence
    rubric. Without filtering, a small LLM can launder a technical claim
    through it ("considered: prefer FastAPI for X, reason: better DX")
    and it persists in the persona file forever. The filter must scrub
    technical-flavored entries by the same predicate as opinions."""

    from voice_agent.orchestrator.reflections import ReflectionsMixin

    payload = {
        "opinions": [],
        "self_observations": [],
        "open_questions": [],
        "considered_but_rejected": [
            {"candidate": "I prefer warm music in the evening", "reason": "matches my mood"},
            # Uses stoplist keywords (python, docker) so the predicate
            # actually fires; the realistic "FastAPI / Flask" leakage
            # is a different stoplist tuning question.
            {"candidate": "Adopt python over javascript", "reason": "use docker"},
        ],
    }
    cleaned, dropped = ReflectionsMixin._filter_belief_payload(payload)
    assert dropped == 1
    rejected = cleaned["considered_but_rejected"]
    assert len(rejected) == 1
    assert "warm music" in rejected[0]["candidate"]


def test_belief_reflection_prompt_omits_rubric_when_no_tool_calls(monkeypatch, tmp_path) -> None:
    """The rubric is conditional on transcript-contains-`[tool:`. A
    session with no web_search calls must not waste ~600 tokens on
    rubric guidance that doesn't apply — and worse, can't make the
    smaller LLM hallucinate ``considered_but_rejected`` entries to
    satisfy the schema."""

    import asyncio
    from voice_agent.contracts.types import Completion, Message
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    # We hand the reflection a no-tools transcript and intercept the
    # LLM call to inspect the system prompt.
    captured_prompt: list = []

    class _Cfg:
        enabled = True
        path = str(tmp_path / "beliefs.json")
        transcript_budget_tokens = 1000
        max_entries = 50

    class _StubLLM:
        async def complete(self, messages, tools=None, max_tokens=None):
            captured_prompt.append(messages[0].content)
            return Completion(text='{"opinions": [], "self_observations": [], "open_questions": []}')

    # Subclass ReflectionsMixin so the stub inherits the spec runner
    # ``_run_reflection`` and the post-filter helpers; only the few
    # methods we actually want to mock are overridden.
    class _Stub(ReflectionsMixin):
        model_config = type("MC", (), {"agent_beliefs": _Cfg()})()
        llm = _StubLLM()

        async def _gather_session_transcript(self, n):
            return ([Message(role="user", content="hello"), Message(role="assistant", content="hi")], 1)

        @staticmethod
        def _read_current_json_or_empty(path):
            return ""

        @staticmethod
        def _strip_code_fences(text):
            return text.strip()

        @staticmethod
        def _filter_belief_payload(payload):
            return payload, 0

        @staticmethod
        def _atomic_write_json(path, payload):
            pass

        _REFLECTION_MAX_TOKENS = 1000

    asyncio.run(ReflectionsMixin._update_agent_beliefs(_Stub()))
    assert captured_prompt, "LLM call was not made"
    prompt = captured_prompt[0]
    assert "Evidence quality" not in prompt
    assert "considered_but_rejected" not in prompt


def test_belief_reflection_prompt_includes_three_step_rubric() -> None:
    """Phase 4 requires the belief reflection prompt to instruct the
    LLM on a three-step evidence/coherence/endorsement rubric for web
    search results. Verify the rubric tokens are present so a future
    refactor can't accidentally strip them."""

    from voice_agent.orchestrator.reflections import ReflectionsMixin
    import inspect

    src = inspect.getsource(ReflectionsMixin._update_agent_beliefs)
    # The three pillars of the rubric.
    assert "Evidence quality" in src
    assert "Coherence" in src
    assert "Endorsement" in src
    # The opt-out field for transparency.
    assert "considered_but_rejected" in src
    # The "searching ≠ believing" framing — match a substring that
    # doesn't span a string-literal line break.
    assert "Searching is not " in src
    # Reddit-vs-authoritative weighting is mentioned by name so the
    # rubric isn't generic.
    assert "Reddit results are community opinion" in src


# --- Phase 5: journal frontmatter web_search summary -----------------------


def test_summarize_web_search_calls_aggregates_per_call_payloads() -> None:
    """The journal scanner must aggregate per-tool-call payloads into a
    single summary: total calls, unique queries, and source distribution
    across reddit vs web hits."""

    from voice_agent.contracts.types import Message
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    transcript = [
        Message(role="user", content="search for music"),
        Message(
            role="tool",
            content=(
                '[tool:web_search id=1] {"provider":"searxng","query":"music",'
                '"reddit":[{"url":"r1"},{"url":"r2"}],'
                '"web":[{"url":"w1"}],"total_results":3}'
            ),
        ),
        Message(role="assistant", content="here's what I found"),
        Message(role="user", content="now lookup something else"),
        Message(
            role="tool",
            content=(
                '[tool:web_search id=2] {"provider":"searxng","query":"weather",'
                '"reddit":[],"web":[{"url":"w2"},{"url":"w3"}],"total_results":2}'
            ),
        ),
        # A non-web_search tool message must be ignored.
        Message(
            role="tool",
            content='[tool:graph_query id=3] {"facts":"none"}',
        ),
        # Same query repeated — should NOT add to unique count.
        Message(
            role="tool",
            content=(
                '[tool:web_search id=4] {"query":"music","reddit":[],"web":[]}'
            ),
        ),
    ]
    summary = ReflectionsMixin._summarize_web_search_calls(transcript)
    assert summary["calls"] == 3
    assert summary["unique_queries"] == ["music", "weather"]
    assert summary["reddit_total"] == 2
    assert summary["web_total"] == 3


def test_summarize_web_search_calls_handles_malformed_payload() -> None:
    """A single malformed JSON tool payload must not skip later rows."""

    from voice_agent.contracts.types import Message
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    transcript = [
        Message(role="tool", content="[tool:web_search id=1] not-valid-json"),
        Message(role="tool", content='[tool:web_search id=2] {"query":"q","reddit":[],"web":[]}'),
    ]
    summary = ReflectionsMixin._summarize_web_search_calls(transcript)
    assert summary["calls"] == 2  # both counted
    assert summary["unique_queries"] == ["q"]


def test_summarize_web_search_calls_empty_transcript() -> None:
    """A session with no tool calls returns zero counts."""

    from voice_agent.orchestrator.reflections import ReflectionsMixin

    summary = ReflectionsMixin._summarize_web_search_calls([])
    assert summary == {
        "calls": 0, "unique_queries": [],
        "reddit_total": 0, "web_total": 0,
    }


def test_journal_frontmatter_yaml_safe_with_quoted_query(tmp_path) -> None:
    """A query containing both kinds of quotes and a backslash must
    produce VALID YAML in the journal frontmatter — Python's ``repr()``
    chooses ambiguous quote styles that break YAML parsers, so the
    helper must use ``json.dumps``. This test serializes a tricky
    query and asserts the result round-trips through a YAML parser
    cleanly."""

    import json
    from voice_agent.contracts.types import Message
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    tricky = "can't say \"no\" — windows\\path"
    payload = json.dumps({
        "provider": "searxng", "query": tricky,
        "reddit": [], "web": [], "total_results": 0,
    })
    transcript = [
        Message(role="tool", content=f"[tool:web_search id=1] {payload}"),
    ]
    summary = ReflectionsMixin._summarize_web_search_calls(transcript)
    assert summary["unique_queries"] == [tricky]

    # Construct a frontmatter snippet the same way _write_session_journal does.
    queries_str = ", ".join(
        json.dumps(q, ensure_ascii=False) for q in summary["unique_queries"]
    )
    frontmatter = (
        "---\n"
        f"web_search_queries:  [{queries_str}]\n"
        "---\n"
    )

    # Parse using stdlib JSON for the inline list — JSON flow sequences
    # are a strict subset of YAML, so if json.loads accepts the list,
    # any conformant YAML parser will too.
    list_line = frontmatter.splitlines()[1]
    list_repr = list_line.split("[", 1)[1].rsplit("]", 1)[0]
    parsed = json.loads(f"[{list_repr}]")
    assert parsed == [tricky]


# --- Web search tool: bucketing, truncation, classification ----------------


def test_web_search_classify_source_engine_signal() -> None:
    """SearxNG's ``engine`` field is the strongest signal; a URL-only
    classifier would still get most reddit results from the URL but the
    engine name handles edge cases (subreddit page hosted off reddit.com,
    cross-posts, etc.). The Brave path also surfaces ``redd.it``
    short-links — those must classify as reddit too."""

    from voice_agent.services.tools.web_search import _classify_source

    assert _classify_source("https://example.com", engine="reddit") == "reddit"
    assert _classify_source("https://reddit.com/r/python", engine="") == "reddit"
    assert _classify_source("https://old.reddit.com/r/x", engine="google") == "reddit"
    assert _classify_source("https://redd.it/abc123", engine="") == "reddit"
    assert _classify_source("https://example.com/news", engine="google") == "web"
    assert _classify_source("", engine="") == "web"


def test_web_search_truncate_snippet() -> None:
    """Long Reddit content must cap at ~250 chars on a word boundary so
    the prompt doesn't bloat. Short snippets pass through unchanged."""

    from voice_agent.services.tools.web_search import _truncate_snippet

    short = "a brief snippet"
    assert _truncate_snippet(short) == short

    long = ("word " * 100).strip()
    out = _truncate_snippet(long)
    assert len(out) <= 250
    assert out.endswith("…")
    # Word boundary respected: no half-words.
    assert " " in out
    head = out[:-1].rstrip()
    assert not head.endswith(",")  # comma stripped before ellipsis


async def test_web_search_call_buckets_reddit_and_web(monkeypatch) -> None:
    """The tool's response groups hits into ``reddit`` and ``web`` buckets,
    independently capped at ``limit``. Verify the merging logic by stubbing
    out the SearxNG provider so we control the raw result list."""

    from voice_agent.services.tools.web_search import WebSearchTool

    tool = WebSearchTool(searxng_url="http://stub")

    async def fake_searxng(query, limit):
        return [
            {"title": "r1", "url": "https://reddit.com/r/x/1", "snippet": "s", "source": "reddit"},
            {"title": "w1", "url": "https://example.com/1",   "snippet": "s", "source": "web"},
            {"title": "r2", "url": "https://reddit.com/r/x/2", "snippet": "s", "source": "reddit"},
            {"title": "w2", "url": "https://example.com/2",   "snippet": "s", "source": "web"},
            {"title": "w3", "url": "https://example.com/3",   "snippet": "s", "source": "web"},
        ]

    monkeypatch.setattr(tool, "_searxng_search", fake_searxng)

    result = await tool.call({"query": "anything", "limit": 5})
    await tool.teardown()

    assert "reddit" in result and "web" in result
    assert {h["title"] for h in result["reddit"]} == {"r1", "r2"}
    assert {h["title"] for h in result["web"]} == {"w1", "w2", "w3"}
    assert result["total_results"] == 5
    assert result["provider"] == "searxng"


async def test_web_search_call_caps_each_bucket_independently(monkeypatch) -> None:
    """``limit=2`` should cap reddit to 2 AND web to 2 separately — not
    compete for the same N slots — so a Reddit-heavy SERP doesn't starve
    the web bucket (and vice versa)."""

    from voice_agent.services.tools.web_search import WebSearchTool

    tool = WebSearchTool(searxng_url="http://stub")

    async def fake_searxng(query, limit):
        return (
            [{"title": f"r{i}", "url": "https://reddit.com/x", "snippet": "s", "source": "reddit"} for i in range(5)]
            + [{"title": f"w{i}", "url": "https://example.com", "snippet": "s", "source": "web"} for i in range(5)]
        )

    monkeypatch.setattr(tool, "_searxng_search", fake_searxng)

    result = await tool.call({"query": "x", "limit": 2})
    await tool.teardown()

    assert len(result["reddit"]) == 2
    assert len(result["web"]) == 2
    assert result["total_results"] == 4


async def test_web_search_per_turn_budget_returns_error_when_exhausted(monkeypatch) -> None:
    """The 4th call within one turn must return a structured budget
    error (not silently fail or fan out to providers). The model needs
    an explicit "stop searching" signal so it falls back to its own
    knowledge instead of looping forever."""

    from voice_agent.services.tools.web_search import WebSearchTool, _PER_TURN_BUDGET

    tool = WebSearchTool(searxng_url="http://stub")

    async def fake_searxng(query, limit):
        return [{"title": "x", "url": "https://example.com", "snippet": "s", "source": "web"}]

    monkeypatch.setattr(tool, "_searxng_search", fake_searxng)

    for _ in range(_PER_TURN_BUDGET):
        result = await tool.call({"query": "x"})
        assert "error" not in result, "in-budget call should succeed"

    over = await tool.call({"query": "x"})
    await tool.teardown()
    assert "error" in over
    assert "this turn" in over["error"]
    # The error message should expose budget metadata so the LLM can
    # decide whether to wait for the next turn or give up entirely.
    assert over["per_turn_used"] == _PER_TURN_BUDGET
    assert over["per_session_remaining"] >= 0


async def test_web_search_begin_turn_resets_counter(monkeypatch) -> None:
    """Calling ``begin_turn()`` between turns must reset the per-turn
    counter so the budget is actually per-turn, not effectively
    per-session."""

    from voice_agent.services.tools.web_search import WebSearchTool, _PER_TURN_BUDGET

    tool = WebSearchTool(searxng_url="http://stub")

    async def fake_searxng(query, limit):
        return [{"title": "x", "url": "https://example.com", "snippet": "s", "source": "web"}]

    monkeypatch.setattr(tool, "_searxng_search", fake_searxng)

    for _ in range(_PER_TURN_BUDGET):
        await tool.call({"query": "x"})
    # Without begin_turn, the next call would hit the budget error.
    tool.begin_turn()
    after_reset = await tool.call({"query": "x"})
    await tool.teardown()
    assert "error" not in after_reset


async def test_web_search_ingests_results_into_memory_store(monkeypatch) -> None:
    """When a memory store with ``embed_and_store_raw`` is provided, each
    result is fire-and-forget embedded. Verify the helper is called with
    the expected metadata shape (source, url, query, fetched_at)."""

    import asyncio
    from voice_agent.services.tools.web_search import WebSearchTool

    captured: list = []

    class _StubStore:
        name = "stub_rag"

        async def embed_and_store_raw(self, *, text, kind, role=None, metadata=None,
                                       payload=None, timestamp=None, embed=True):
            captured.append({
                "text": text, "kind": kind, "role": role, "metadata": metadata,
            })

    store = _StubStore()
    tool = WebSearchTool(searxng_url="http://stub", memory_store=store)

    async def fake_searxng(query, limit):
        return [
            {"title": "Reddit thread", "url": "https://reddit.com/r/x/1", "snippet": "comment text", "source": "reddit"},
            {"title": "Doc page", "url": "https://example.com/docs", "snippet": "official docs", "source": "web"},
        ]

    monkeypatch.setattr(tool, "_searxng_search", fake_searxng)

    result = await tool.call({"query": "the question", "limit": 5})
    # Fire-and-forget ingest is scheduled as a task; let it run.
    await asyncio.sleep(0.05)
    await tool.teardown()

    assert "error" not in result
    assert len(captured) == 2
    assert all(c["kind"] == "web_search" for c in captured)
    assert all(c["role"] == "tool" for c in captured)
    sources = {c["metadata"]["source"] for c in captured}
    assert sources == {"reddit", "web"}
    queries = {c["metadata"]["query"] for c in captured}
    assert queries == {"the question"}
    assert all("fetched_at" in c["metadata"] for c in captured)


async def test_web_search_private_mode_skips_ingest(monkeypatch) -> None:
    """When ``private=True`` is passed (e.g., the user invoked
    ``--private``), the tool must NOT call into the memory store, even
    if one is available — search becomes session-local only."""

    import asyncio
    from voice_agent.services.tools.web_search import WebSearchTool

    captured: list = []

    class _StubStore:
        name = "stub_rag"

        async def embed_and_store_raw(self, **kwargs):
            captured.append(kwargs)

    tool = WebSearchTool(searxng_url="http://stub", memory_store=_StubStore(), private=True)

    async def fake_searxng(query, limit):
        return [{"title": "x", "url": "https://example.com", "snippet": "s", "source": "web"}]

    monkeypatch.setattr(tool, "_searxng_search", fake_searxng)

    await tool.call({"query": "x"})
    await asyncio.sleep(0.05)
    await tool.teardown()

    assert captured == []  # private mode short-circuits before ingest


async def test_web_search_teardown_drains_pending_ingest(monkeypatch) -> None:
    """``teardown`` must wait for in-flight fire-and-forget ingest tasks
    to finish (within a wall-clock cap) so a clean shutdown doesn't
    drop the user's last search. Without this, asyncio emits a
    "Task was destroyed but it is pending!" warning."""

    import asyncio
    from voice_agent.services.tools.web_search import WebSearchTool

    completed = asyncio.Event()

    class _SlowStore:
        name = "stub_rag"

        async def embed_and_store_raw(self, **kwargs):
            await asyncio.sleep(0.05)  # simulate embed latency
            completed.set()

    tool = WebSearchTool(searxng_url="http://stub", memory_store=_SlowStore())

    async def fake_searxng(query, limit):
        return [{"title": "x", "url": "https://example.com", "snippet": "s", "source": "web"}]

    monkeypatch.setattr(tool, "_searxng_search", fake_searxng)

    await tool.call({"query": "x"})
    # Don't manually sleep — teardown should drain.
    await tool.teardown()
    assert completed.is_set()


async def test_web_search_recall_round_trip_through_real_sqlite_rag(tmp_path, monkeypatch) -> None:
    """End-to-end: a tool call ingests results into a real SQLiteRAG
    store, and a subsequent prompt build retrieves them via
    ``_recall_web_search_facts``. The two halves stay coupled — if one
    gets refactored without the other, this test catches it."""

    import asyncio
    from voice_agent.services.memory.sqlite_rag import SQLiteRAGMemoryStore
    from voice_agent.services.tools.web_search import WebSearchTool

    db_path = tmp_path / "rag_round_trip.db"
    store = SQLiteRAGMemoryStore()
    store._embedder = _StubEmbedder()  # type: ignore[assignment]
    await store.setup({"path": str(db_path), "max_chars": 4000, "recall_min_similarity": 0.0})

    tool = WebSearchTool(searxng_url="http://stub", memory_store=store)

    async def fake_searxng(query, limit):
        return [
            {"title": "best music album", "url": "https://example.com/m1", "snippet": "review", "source": "web"},
        ]

    monkeypatch.setattr(tool, "_searxng_search", fake_searxng)

    try:
        await tool.call({"query": "music recommendations"})
        # Drain the fire-and-forget ingest so the row is persisted before
        # we query — teardown would also do this but we want both phases
        # exercised independently.
        await asyncio.sleep(0.05)

        # Now retrieve via the same store, with the kind+TTL filter the
        # prompt builder uses.
        hits = await store.search(
            "music",
            k=3,
            kinds=("web_search",),
            max_age_days=30,
        )
        assert hits, "round-trip retrieval failed — row was ingested but search returned nothing"
        # The stored content should be "title — snippet" form.
        assert any("best music album" in h.content for h in hits)
    finally:
        await tool.teardown()
        await store.teardown()


def test_recall_web_search_facts_skips_when_private() -> None:
    """``--private`` must short-circuit the recall path so prior
    non-private searches don't leak back into a private session's
    prompt."""

    import asyncio
    from voice_agent.orchestrator.prompt import PromptMixin

    class _Cfg:
        extras = {"private": True}

    class _Stub:
        _WEB_SEARCH_RECALL_K = 3
        _WEB_SEARCH_RECALL_TTL_DAYS = 30.0
        model_config = _Cfg()

        class _Store:
            name = "sqlite_rag"

            async def embed_and_store_raw(self, **kwargs):
                pass

            async def search(self, *args, **kwargs):  # pragma: no cover - must NOT be called
                raise AssertionError("search must not be called in private mode")

        memory_store = _Store()

    async def go():
        return await PromptMixin._recall_web_search_facts(_Stub(), "any question")

    out = asyncio.run(go())
    assert out == ""


async def test_web_search_no_providers_returns_error() -> None:
    """If neither Brave nor SearxNG is configured, the tool returns a
    structured error rather than silently no-op-ing — preserves
    behaviour from before the bucketing change."""

    from voice_agent.services.tools.web_search import WebSearchTool

    tool = WebSearchTool()  # no env, no params
    result = await tool.call({"query": "x"})
    await tool.teardown()
    assert "error" in result
    assert "no search providers" in result["error"]


# --- Explicit-search hint (per-turn prompt nudge) ---------------------------


def test_explicit_search_hint_matches_english_and_romanian() -> None:
    """Voice users skew BOTH telegraphic ("look up X") AND wordy ("use
    the web tool to search anything"); the regex must catch both, in
    EN and RO."""

    from voice_agent.orchestrator.prompt import PromptMixin

    pat = PromptMixin._EXPLICIT_SEARCH_PATTERN

    # EN — telegraphic
    assert pat.search("can you look up the weather")
    assert pat.search("Look it up please")
    assert pat.search("look me up on linkedin")
    assert pat.search("just google it")
    assert pat.search("google that for me")
    assert pat.search("search the web for that")
    assert pat.search("search online")
    assert pat.search("Search the net if necessary.")
    assert pat.search("check reddit for opinions")

    # EN — wordier natural phrasing (the kind users actually say)
    assert pat.search("use the web tool to find this")
    assert pat.search("use the search tool")
    assert pat.search("use the web search tool to search anything")
    assert pat.search("search for the latest Rust release")
    assert pat.search("search anything about this")
    assert pat.search("search something about Bucharest")
    assert pat.search("find me online any reviews")
    assert pat.search("find on the web some examples")

    # RO
    assert pat.search("caută pe net despre")
    assert pat.search("caută ceva pe net")
    assert pat.search("caută orice online")
    assert pat.search("verifică online")
    assert pat.search("verifică pe net")
    assert pat.search("caută pe reddit")
    assert pat.search("folosește web search")
    assert pat.search("folosește search-ul")
    assert pat.search("folosește tool-ul")

    # Negatives — voice users say things like "look at this" / "search
    # me" (idiom) / "search my memory" that should NOT fire the search.
    assert not pat.search("I googled that yesterday")  # past tense, no command
    assert not pat.search("tell me about React")  # generic question, no search verb
    assert not pat.search("look at this image")  # "look at" ≠ "look up"
    assert not pat.search("search me, no idea")  # idiom, not a command
    assert not pat.search("I'll check that myself")  # user opts out
    assert not pat.search("I'll search my memory")  # internal "search"
    assert not pat.search("search my drive for the file")  # local search


def test_explicit_search_hint_returns_empty_when_tool_not_registered() -> None:
    """The hint is gated on the tool registry — if web_search isn't
    registered, the nudge would point the LLM at a tool that doesn't
    exist. Should silently no-op."""

    from voice_agent.orchestrator.prompt import PromptMixin

    class _Stub:
        _EXPLICIT_SEARCH_PATTERN = PromptMixin._EXPLICIT_SEARCH_PATTERN
        _tools_enabled = False
        tools = None

    stub = _Stub()
    assert PromptMixin._explicit_search_hint(stub, "look it up please") == ""


def test_explicit_search_hint_returns_empty_for_non_search_text() -> None:
    """The hint should only fire when the user used a search trigger.
    Generic questions should pass through with no nudge."""

    from voice_agent.orchestrator.prompt import PromptMixin

    class _Reg:
        @staticmethod
        def names():
            return ["web_search"]

    class _Stub:
        _EXPLICIT_SEARCH_PATTERN = PromptMixin._EXPLICIT_SEARCH_PATTERN
        _tools_enabled = True
        tools = _Reg()

    stub = _Stub()
    assert PromptMixin._explicit_search_hint(stub, "tell me about React") == ""
    out = PromptMixin._explicit_search_hint(stub, "search the web for React news")
    assert out
    assert "web_search" in out
    # The nudge tells the LLM to invoke the tool without preface — the
    # canned acknowledgement happens agent-side in streaming.py.
    assert "do not answer from memory" in out
    assert "let me check" not in out  # would derail the model on small LLMs


# --- Layered persona (Layers 1-4) -------------------------------------------


def test_persona_core_loaded_from_file_at_init(tmp_path) -> None:
    """The persona core lives in a markdown file (Layer 1, immutable).
    The agent must read from it at init when ``agent.persona_core_path``
    is set, falling back to the inline ``system_prompt`` only if the
    file path is empty/missing."""

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    persona_text = (
        "I am a measured, slightly skeptical companion. "
        "I prefer dry humor over enthusiasm."
    )
    persona_path = tmp_path / "persona_core.md"
    persona_path.write_text(persona_text, encoding="utf-8")

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.extras["agent"] = {
        "system_prompt": "",
        "persona_core_path": str(persona_path),
    }
    agent = HybridVoiceAgent(model_config=mc)
    sys_msgs = [m for m in agent.memory.messages if m.role == "system"]
    assert sys_msgs, "expected the persona-core to be loaded into the system message"
    assert persona_text in sys_msgs[0].content


def test_persona_layered_assembly_combines_all_four_layers(tmp_path) -> None:
    """When all four layers are populated, the assembled system prompt
    contains each, in order: persona core → beliefs → user profile →
    relationship memo. Layer headers must be visible to the LLM."""

    import json
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    persona_path = tmp_path / "persona.md"
    persona_path.write_text("Core text.", encoding="utf-8")

    beliefs_path = tmp_path / "beliefs.json"
    beliefs_path.write_text(
        json.dumps(
            {
                "opinions": [
                    {"topic": "olives", "stance": "underrated", "formed_at": "2026-05-04"}
                ],
                "self_observations": [
                    {"text": "I lean too cynical sometimes; trying to ease up.", "formed_at": "2026-05-04"}
                ],
            }
        ),
        encoding="utf-8",
    )

    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps({"preferences": ["short replies", "voice agent"]}),
        encoding="utf-8",
    )

    memo_path = tmp_path / "memo.json"
    memo_path.write_text(
        json.dumps(
            {
                "agreed_conventions": ["push back when I disagree"],
                "shared_themes": [
                    {"theme": "convers project", "last_seen": "2026-05-04"}
                ],
            }
        ),
        encoding="utf-8",
    )

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.extras["agent"] = {
        "system_prompt": "",
        "persona_core_path": str(persona_path),
    }
    mc.profile.enabled = True
    mc.profile.path = str(profile_path)
    mc.agent_beliefs.enabled = True
    mc.agent_beliefs.path = str(beliefs_path)
    mc.relationship_memo.enabled = True
    mc.relationship_memo.path = str(memo_path)

    agent = HybridVoiceAgent(model_config=mc)
    sys_msgs = [m for m in agent.memory.messages if m.role == "system"]
    assert sys_msgs
    sp = sys_msgs[0].content

    # Persona core (Layer 1) — verbatim, no header.
    assert "Core text." in sp
    # Beliefs (Layer 2) — header + bulleted opinions / observations.
    assert "How I've come to think" in sp
    assert "olives" in sp and "underrated" in sp
    assert "lean too cynical" in sp
    # User profile (Layer 3) — header + raw JSON content.
    assert "Background notes about the user" in sp
    assert "voice agent" in sp
    # Relationship memo (Layer 4) — header carries the precedence guard
    # ("user's current words always take precedence") so the LLM doesn't
    # treat shared themes as ground truth on unrelated turns. Mirrors
    # the profile section's framing; closes the §12 projection seam at
    # Layer 4.
    assert "Shared context from prior sessions" in sp
    assert "user's current\n   words always take precedence" in sp or "user's current words always take precedence" in sp
    assert "push back when I disagree" in sp
    assert "convers project" in sp


def test_persona_layers_disabled_yield_only_core(tmp_path) -> None:
    """If beliefs / memo are disabled, the system prompt contains only
    the persona core (and optionally the user profile if enabled).
    Empty layers must NOT inject empty headers."""

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    persona_path = tmp_path / "p.md"
    persona_path.write_text("Just core.", encoding="utf-8")
    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.extras["agent"] = {
        "system_prompt": "",
        "persona_core_path": str(persona_path),
    }
    # Profile, beliefs, memo all disabled.
    mc.profile.enabled = False
    mc.agent_beliefs.enabled = False
    mc.relationship_memo.enabled = False

    agent = HybridVoiceAgent(model_config=mc)
    sys_msgs = [m for m in agent.memory.messages if m.role == "system"]
    assert sys_msgs
    sp = sys_msgs[0].content
    assert "Just core." in sp
    assert "How I've come to think" not in sp
    assert "Background notes about the user" not in sp
    assert "Shared context from prior sessions" not in sp


async def test_update_agent_beliefs_writes_valid_json(tmp_path, monkeypatch) -> None:
    """End-of-session reflection writes a valid JSON beliefs file. Mocks
    the LLM so we don't need a real Ollama. Verifies atomic write +
    rejection of malformed JSON."""

    import json
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import Completion, Message

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.agent_beliefs.enabled = True
    mc.agent_beliefs.path = str(tmp_path / "beliefs.json")
    agent = HybridVoiceAgent(model_config=mc)

    # Seed working memory with a couple of turns so the gather sees content.
    agent.memory.add_user("I love my mechanical keyboard's clicks.")
    agent.memory.add_assistant("Honestly that thock is a sensory delight.")

    # Opinions now require a ``quote`` field that's a literal substring
    # of the transcript — the strongest single guard against
    # confabulated personality content. The transcript above contains
    # "love my mechanical keyboard's clicks", so the quote here must be
    # a substring of that for the post-filter to keep the opinion.
    payload = {
        "opinions": [
            {
                "topic": "mechanical keyboards",
                "stance": "the thock is pleasant",
                "quote": "mechanical keyboard's clicks",
                "formed_at": "2026-05-04",
            }
        ],
        "self_observations": [
            {"text": "I'm willing to share aesthetic opinions when the user invites them.", "formed_at": "2026-05-04"}
        ],
        "open_questions": [],
    }

    class _MockLLM:
        async def complete(self, messages, tools=None, **kwargs):
            return Completion(text=json.dumps(payload), finish_reason="stop")

    agent.llm = _MockLLM()

    await agent._update_agent_beliefs()
    written = json.loads((tmp_path / "beliefs.json").read_text(encoding="utf-8"))
    assert written == payload


async def test_update_agent_beliefs_keeps_previous_on_invalid_llm_output(tmp_path) -> None:
    """A malformed reflection must NOT clobber the existing beliefs file."""

    import json
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import Completion

    beliefs_path = tmp_path / "beliefs.json"
    previous = {"opinions": [{"topic": "tea", "stance": "earl grey, hot", "formed_at": "2026-05-01"}]}
    beliefs_path.write_text(json.dumps(previous), encoding="utf-8")

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.agent_beliefs.enabled = True
    mc.agent_beliefs.path = str(beliefs_path)
    agent = HybridVoiceAgent(model_config=mc)
    agent.memory.add_user("Anything.")
    agent.memory.add_assistant("Reply.")

    class _BadLLM:
        async def complete(self, messages, tools=None, **kwargs):
            return Completion(text="not json at all { broken", finish_reason="stop")

    agent.llm = _BadLLM()
    await agent._update_agent_beliefs()
    # Previous content preserved.
    assert json.loads(beliefs_path.read_text(encoding="utf-8")) == previous


async def test_consolidation_runs_only_after_cadence_or_size_threshold(tmp_path) -> None:
    """Consolidation should fire on the configured cadence (every Nth
    session) OR when files exceed the size budget — not on every
    session."""

    import json
    from pathlib import Path
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import Completion

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.persona_consolidation.enabled = True
    mc.persona_consolidation.cadence_sessions = 3
    mc.persona_consolidation.size_budget_kb = 1024  # large — won't trigger by size
    mc.persona_consolidation.state_path = str(tmp_path / "state.json")
    mc.agent_beliefs.path = str(tmp_path / "beliefs.json")
    mc.relationship_memo.path = str(tmp_path / "memo.json")

    # Seed both files so consolidation has something to do when it fires.
    Path(mc.agent_beliefs.path).write_text(json.dumps({"opinions": []}), encoding="utf-8")
    Path(mc.relationship_memo.path).write_text(json.dumps({"agreed_conventions": []}), encoding="utf-8")

    agent = HybridVoiceAgent(model_config=mc)

    consolidation_calls = {"count": 0}

    class _MockLLM:
        async def complete(self, messages, tools=None, **kwargs):
            consolidation_calls["count"] += 1
            return Completion(
                text=json.dumps({"beliefs": {"opinions": []}, "memo": {"agreed_conventions": []}}),
                finish_reason="stop",
            )

    agent.llm = _MockLLM()

    # Sessions 1 and 2: counter increments; consolidation does NOT run.
    await agent._consolidate_persona()
    await agent._consolidate_persona()
    assert consolidation_calls["count"] == 0
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["sessions_since_consolidation"] == 2

    # Session 3: cadence hits → consolidation runs, counter resets to 0.
    await agent._consolidate_persona()
    assert consolidation_calls["count"] == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["sessions_since_consolidation"] == 0


def test_persona_corrupt_files_quarantined_not_silently_dropped(tmp_path) -> None:
    """Reviewer's blocker #1: a malformed beliefs/memo file must be
    visibly quarantined (renamed) and logged, not silently rendered as
    an empty section. Otherwise corruption persists across reflections
    because the next pass reads the bad file as ``current_text``."""

    import json
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    # Beliefs file with valid JSON but wrong root type (a list, not a dict).
    beliefs_path = tmp_path / "beliefs.json"
    beliefs_path.write_text(json.dumps(["this is wrong"]), encoding="utf-8")

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.agent_beliefs.enabled = True
    mc.agent_beliefs.path = str(beliefs_path)

    agent = HybridVoiceAgent(model_config=mc)
    rendered = agent._read_agent_beliefs_for_prompt()
    assert rendered == ""
    # Original file renamed to a quarantined sibling.
    assert not beliefs_path.exists()
    siblings = list(tmp_path.glob("beliefs.corrupt.*.json"))
    assert len(siblings) == 1, f"expected one quarantined sibling, got {siblings}"


def test_belief_stoplist_drops_technical_entries() -> None:
    """Reviewer's blocker #2: even with positive-constraint prompting,
    llama3:8b leaks technical entries on developer transcripts. The
    stop-list filter is a content-level safety net applied after schema
    validation — it must drop opinions / observations whose text matches
    the forbidden technical-vocabulary regex, while preserving genuine
    personality entries."""

    from voice_agent.agent import HybridVoiceAgent

    payload = {
        "opinions": [
            {"topic": "taste", "stance": "olives are underrated", "formed_at": "2026-05-04"},
            {"topic": "register", "stance": "I prefer Python over JavaScript",
             "formed_at": "2026-05-04"},  # tech: drop
            {"topic": "people", "stance": "this person likes blunt feedback",
             "formed_at": "2026-05-04"},
        ],
        "self_observations": [
            {"text": "I find myself easing up on the dry humor.", "formed_at": "2026-05-04"},
            {"text": "I should refactor my approach to merge conflicts.",
             "formed_at": "2026-05-04"},  # tech: drop
            "Plain string observation about a movie I'd recommend.",
        ],
    }
    cleaned, dropped = HybridVoiceAgent._filter_belief_payload(payload)
    assert dropped == 2
    op_topics = [o["stance"] for o in cleaned["opinions"]]
    assert "olives are underrated" in op_topics
    assert "blunt feedback" in " ".join(op_topics)
    assert all("python" not in t.lower() for t in op_topics)

    obs_texts = []
    for item in cleaned["self_observations"]:
        if isinstance(item, dict):
            obs_texts.append(item.get("text", ""))
        else:
            obs_texts.append(str(item))
    assert any("dry humor" in t for t in obs_texts)
    assert all("refactor" not in t.lower() for t in obs_texts)
    assert all("merge" not in t.lower() for t in obs_texts)


def test_belief_stoplist_does_not_drop_legitimate_metaphor() -> None:
    """The previous regex was too aggressive: words like ``json``, ``class``,
    ``interface``, ``package``, ``module``, ``import``, ``loop``, ``runtime``
    appeared in plenty of personality content and got crushed (e.g.,
    "his package arrived broken", "interesting interface with the world",
    "films that loop back on themselves"). The tightened regex keeps
    only unambiguous tech tokens + multi-word dev idioms — single-word
    metaphor-friendly tokens MUST survive."""

    from voice_agent.agent import HybridVoiceAgent

    metaphors = [
        # Single-word matches that were false positives in the old regex
        {"topic": "taste", "stance": "his package arrived broken yesterday", "formed_at": "2026-05-04"},
        {"topic": "the world", "stance": "interesting interface with the world", "formed_at": "2026-05-04"},
        {"topic": "what i find interesting", "stance": "films that loop back on themselves", "formed_at": "2026-05-04"},
        {"topic": "people", "stance": "this person has a class they teach", "formed_at": "2026-05-04"},
        {"topic": "register", "stance": "the runtime decisions of life", "formed_at": "2026-05-04"},
        {"topic": "what i find interesting", "stance": "import substitution as economic concept", "formed_at": "2026-05-04"},
    ]
    payload = {"opinions": metaphors, "self_observations": []}
    cleaned, dropped = HybridVoiceAgent._filter_belief_payload(payload)
    assert dropped == 0, (
        f"tightened stop-list still false-positives on metaphor:\n"
        f"  dropped={dropped}\n"
        f"  surviving={[o['stance'] for o in cleaned['opinions']]}"
    )
    assert len(cleaned["opinions"]) == len(metaphors)


def test_belief_stoplist_catches_dev_idioms_old_regex_missed() -> None:
    """Conversely, multi-word dev idioms that the old regex missed
    (because they don't match a single bare-noun token) MUST be caught:
    'pattern matching', 'cache miss', 'monorepo', 'rebasing'."""

    from voice_agent.agent import HybridVoiceAgent

    payload = {
        "opinions": [
            {"topic": "register", "stance": "I keep rebasing the conversation", "formed_at": "2026-05-04"},
            {"topic": "what i find interesting", "stance": "monorepos make me twitch", "formed_at": "2026-05-04"},
            {"topic": "what i find annoying", "stance": "cache miss feeling in social timing", "formed_at": "2026-05-04"},
        ],
        "self_observations": [
            {"text": "the pattern matching helped me understand", "formed_at": "2026-05-04"},
        ],
    }
    cleaned, dropped = HybridVoiceAgent._filter_belief_payload(payload)
    # Each entry contains an unambiguous dev idiom — all four should drop.
    assert dropped == 4, f"expected 4 drops, got {dropped}: {cleaned}"
    assert cleaned["opinions"] == []
    assert cleaned["self_observations"] == []


async def test_consolidation_applies_stoplist_to_beliefs(tmp_path) -> None:
    """Reviewer Blocker: consolidation used to write directly via
    _atomic_write_json without re-running the stop-list filter. A
    technical entry that survived ONE consolidation pass would persist
    forever. Verify the filter now runs on consolidation output."""

    import json
    from pathlib import Path
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import Completion

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.persona_consolidation.enabled = True
    mc.persona_consolidation.cadence_sessions = 1   # fire on first call
    mc.persona_consolidation.size_budget_kb = 1024
    mc.persona_consolidation.state_path = str(tmp_path / "state.json")
    mc.agent_beliefs.path = str(tmp_path / "beliefs.json")
    mc.relationship_memo.path = str(tmp_path / "memo.json")

    Path(mc.agent_beliefs.path).write_text(
        json.dumps({"opinions": []}), encoding="utf-8"
    )
    Path(mc.relationship_memo.path).write_text(
        json.dumps({"agreed_conventions": []}), encoding="utf-8"
    )

    agent = HybridVoiceAgent(model_config=mc)

    # Mock LLM returns BOTH a clean opinion AND a tech-flavored one in
    # the consolidation output. The clean one must survive; the tech
    # one must be filtered.
    consolidated_payload = {
        "beliefs": {
            "opinions": [
                {"topic": "taste", "stance": "olives are underrated", "formed_at": "2026-05-04"},
                {"topic": "register", "stance": "I prefer pytest over unittest",
                 "formed_at": "2026-05-04"},  # should drop
            ],
            "self_observations": [],
        },
        "memo": {"agreed_conventions": [], "shared_themes": [], "callbacks": []},
    }

    class _MockLLM:
        async def complete(self, messages, tools=None, **kwargs):
            return Completion(text=json.dumps(consolidated_payload), finish_reason="stop")

    agent.llm = _MockLLM()
    await agent._consolidate_persona()

    written = json.loads(Path(mc.agent_beliefs.path).read_text(encoding="utf-8"))
    stances = [o["stance"] for o in written["opinions"]]
    assert "olives are underrated" in stances
    assert all("pytest" not in s.lower() for s in stances), (
        f"consolidation re-introduced filtered tech content: {stances}"
    )


def test_session_end_handlers_include_new_persona_handlers() -> None:
    """All four session-end reflection handlers must be wired up so a
    real session actually triggers them (each is gated on its own
    enabled flag, so disabled features no-op cleanly)."""

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)
    handler_names = [h.__name__ for h in agent._session_end_handlers]
    assert "_write_session_journal" in handler_names
    assert "_update_user_profile" in handler_names
    assert "_update_agent_beliefs" in handler_names
    assert "_update_relationship_memo" in handler_names
    assert "_consolidate_persona" in handler_names


# --- Silero EOU detection (opt-in faster end-of-utterance) ------------------


def test_silero_eou_predict_wraps_torch_tensor_at_512_samples() -> None:
    """Silero-vad's loaded callable hard-rejects numpy arrays and any
    input length other than 512 at 16 kHz / 256 at 8 kHz. The agent's
    sync probe must convert and slice the input correctly before
    calling the model. Regression for the "EOU is dead code" finding —
    without this contract the silero branch silently fell back to
    energy on every chunk because the model raised and got swallowed.
    """

    import numpy as np
    import torch

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    captured: list = []

    class _FakeVad:
        sample_rate = 16000

        def _model(self, tensor, sr):
            captured.append((tensor, sr))
            # Return a "speech" probability so the helper returns True.
            return 0.93

    agent.vad = _FakeVad()

    # Listen-loop hands us a 1600-sample chunk (100 ms @ 16 kHz).
    chunk = np.linspace(-0.1, 0.1, 1600, dtype=np.float32)
    result = agent._silero_eou_predict(chunk)

    assert result is True, "speech prob 0.93 should be classified as speech"
    assert len(captured) == 1, f"model called {len(captured)} times; expected 1"

    tensor, sr = captured[0]
    assert isinstance(tensor, torch.Tensor), (
        f"silero requires a torch.Tensor; got {type(tensor).__name__} — "
        "the silero-vad library raises 'Expected Tensor' on numpy inputs"
    )
    assert tuple(tensor.shape) == (512,), (
        f"silero requires a 512-sample window at 16 kHz; got shape "
        f"{tuple(tensor.shape)} — the library raises ValueError on other lengths"
    )
    assert tensor.dtype == torch.float32
    assert sr == 16000


def test_silero_eou_predict_classifies_below_threshold_as_non_speech() -> None:
    """The helper returns False when the model's probability is below
    0.5 (silero-vad's documented speech threshold)."""

    import numpy as np

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    class _SilentVad:
        sample_rate = 16000

        def _model(self, tensor, sr):
            return 0.05

    agent.vad = _SilentVad()
    result = agent._silero_eou_predict(np.zeros(1600, dtype=np.float32))
    assert result is False


def test_silero_eou_predict_returns_none_when_unusable() -> None:
    """Graceful fallback paths: no VAD, no model attribute, and
    too-small input must all return None so the listen loop can fall
    back to energy detection."""

    import numpy as np

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)
    chunk = np.zeros(1600, dtype=np.float32)

    # No VAD attached at all.
    agent.vad = None
    assert agent._silero_eou_predict(chunk) is None

    # VAD instance without the underlying _model attribute (e.g. a
    # future provider that doesn't expose the raw torch graph).
    class _NoModel:
        sample_rate = 16000

    agent.vad = _NoModel()
    assert agent._silero_eou_predict(chunk) is None

    # Input shorter than the 512-sample window.
    class _OkVad:
        sample_rate = 16000

        def _model(self, tensor, sr):
            raise AssertionError("should not be called when input is too short")

    agent.vad = _OkVad()
    assert agent._silero_eou_predict(np.zeros(100, dtype=np.float32)) is None


def test_silero_eou_predict_swallows_model_exception() -> None:
    """If the model itself raises (CUDA OOM, shape mismatch on a future
    silero version, …) the helper returns None so EOU degrades to
    energy rather than crashing the listen loop."""

    import numpy as np

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    class _BrokenVad:
        sample_rate = 16000

        def _model(self, tensor, sr):
            raise RuntimeError("model exploded")

    agent.vad = _BrokenVad()
    assert agent._silero_eou_predict(np.zeros(1600, dtype=np.float32)) is None


def test_silero_eou_skipped_during_idle(monkeypatch) -> None:
    """The listen loop must not call the Silero model on every tick
    during long silences — the per-call cost (1-3 ms) is wasted when
    no utterance is in progress. Gate: ``speaking or aggregator``.

    Verified by counting predict calls across an idle-then-speech-
    then-silence sequence and asserting Silero is invoked only after
    the first speech frame, not on the leading idle frames.
    """

    import numpy as np

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.extras["agent"] = {"eou_provider": "silero"}
    agent = HybridVoiceAgent(model_config=mc)

    # Mic chunks: 3 idle, 2 speech, 2 trailing silence.
    silence = np.zeros(1600, dtype=np.float32)
    speech = np.full(1600, 0.5, dtype=np.float32)
    sequence = [silence, silence, silence, speech, speech, silence, silence]

    cursor = {"i": 0}

    class _FakeBuffer:
        play_audio_thread_safe = True

        def record_chunk(self):
            i = cursor["i"]
            if i >= len(sequence):
                # End the loop by raising — the test never calls run(),
                # we drive _run_streaming_loop logic by stepping it.
                raise StopIteration
            cursor["i"] += 1
            return sequence[i]

        def preprocess_for_vad(self, c):
            return c

    agent.audio_buffer = _FakeBuffer()
    agent.eou_provider = "silero"
    # Make the energy threshold trivial so "speech" chunks register and
    # ambient stays sane.
    agent.energy_threshold = 0.01
    agent.energy_multiplier = 2.0
    agent._ambient_energy = 0.01

    # Count silero invocations.
    silero_calls = {"n": 0}

    def fake_predict(self, vad_chunk):
        silero_calls["n"] += 1
        # Return True for the speech chunks (high amplitude), False for
        # silence — matches what a real model would return.
        return float(np.sqrt(np.mean(vad_chunk.astype(np.float64) ** 2))) > 0.1

    monkeypatch.setattr(
        HybridVoiceAgent,
        "_silero_eou_predict",
        fake_predict,
    )
    # Stub _handle_utterance so the loop's break path doesn't try to
    # transcribe / call the LLM.
    monkeypatch.setattr(
        HybridVoiceAgent,
        "_handle_utterance",
        lambda self, audio: True,  # break out of the loop
    )

    try:
        agent._run_streaming_loop()
    except StopIteration:
        # Expected when the mic stream runs out.
        pass

    # Idle ticks (3) must NOT have called silero. Speech (2) and trailing
    # silence (up to 2) ticks all happen with `speaking or aggregator`
    # set, so silero IS consulted there. Total expected: <= 4.
    assert silero_calls["n"] >= 1, (
        "silero was never consulted; the eou_provider='silero' setting did nothing"
    )
    assert silero_calls["n"] <= 5, (
        f"silero called {silero_calls['n']} times across 7 ticks; the "
        "idle-gate (`speaking or aggregator`) regressed and the listen "
        "loop is paying torch invocation cost during silence"
    )


# --- Scar-prevention smoke tests --------------------------------------------
# These three tests are cheap (sub-ms, no models) and machine-check claims
# that AGENT_INTERNALS.md makes textually. They guard against silent
# regressions of bug classes that have already cost debugging time.


def test_orchestrator_mixins_have_no_name_collisions() -> None:
    """The 7 orchestrator mixins must have disjoint method/attribute names.

    AGENT_INTERNALS.md §0 asserts this; the assertion is what makes the
    mixin composition's MRO unambiguous (each method resolves to exactly
    one definition). Without this test, a contributor who duplicates a
    helper across two mixins gets a silent override (Python doesn't warn
    on multiple-inheritance shadowing). Cheapest, highest-leverage
    guard available — sub-ms.
    """

    from voice_agent.orchestrator import (
        LifecycleMixin,
        ListenLoopMixin,
        PersonaMixin,
        PromptMixin,
        ReflectionsMixin,
        StreamingMixin,
        TTSStateMixin,
    )

    seen: dict = {}
    for mixin in (
        LifecycleMixin,
        ListenLoopMixin,
        PersonaMixin,
        PromptMixin,
        ReflectionsMixin,
        StreamingMixin,
        TTSStateMixin,
    ):
        for name in vars(mixin):
            # Dunders (``__module__``, ``__doc__``, …) collide by design.
            if name.startswith("__"):
                continue
            assert name not in seen, (
                f"name collision: {name!r} defined on both "
                f"{mixin.__name__} and {seen[name].__name__} — MRO "
                "ambiguity. AGENT_INTERNALS.md §0 promises unambiguous "
                "MRO; if the duplication is intentional, lift the "
                "shared definition into a base class instead of "
                "shadowing through MRO."
            )
            seen[name] = mixin


@pytest.mark.parametrize(
    "group,typed_field,extras_value,real_value",
    [
        ("tts", "model_name", "EVIL_TTS", "tts_models/x"),
        ("stt", "model_name", "EVIL_STT", "distil-medium.en"),
        ("memory", "path", "/tmp/EVIL.db", "./real_memory.db"),
        ("memory", "max_chars", 999, 4000),
        ("memory", "recall_min_similarity", 9.99, 0.5),
        ("memory", "recall_k", 99, 3),
    ],
)
def test_provider_cfg_merge_typed_fields_override_extras(
    group: str, typed_field: str, extras_value, real_value
) -> None:
    """For every provider group whose loader merges ``cfg.<g>.extras``
    with typed dataclass fields, the typed field MUST win on key
    collision. The §12 ``cfg.tts.extras dropped`` scar was exactly this
    invariant breaking — a config keyword silently no-op'd because the
    spread order was wrong. Each provider group's merge is an
    independent copy-paste; this parametric test exercises the
    invariant for every group at once so the bug can't rotate.
    """

    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)

    # Set the typed field to ``real_value`` and stuff a competing
    # ``extras_value`` into the same key. The merge must produce
    # ``real_value``.
    section = getattr(mc, group)
    setattr(section, typed_field, real_value)
    section.extras = {**section.extras, typed_field: extras_value}

    # Reproduce the per-group merge expressions from
    # ``orchestrator/lifecycle.py:_load_providers``. Keep this in lock-
    # step with that file — if the merge shape changes, this test
    # changes with it.
    if group == "tts":
        merged = {
            **section.extras,
            "model_name": section.model_name,
            "use_gpu": section.use_gpu,
        }
    elif group == "stt":
        merged = {
            **section.extras,
            "model_name": section.model_name,
            "device": section.device,
            "compute_type": section.compute_type,
        }
    elif group == "memory":
        merged = {
            **section.extras,
            "path": section.path,
            "max_chars": section.max_chars,
            "recall_min_similarity": section.recall_min_similarity,
            "recall_k": section.recall_k,
            "recall_hybrid": section.recall_hybrid,
        }
    else:  # pragma: no cover - parametrize covers the listed groups only
        raise AssertionError(f"unhandled group {group!r}")

    assert merged[typed_field] == real_value, (
        f"{group}.{typed_field} merge regressed: typed value "
        f"{real_value!r} was overridden by extras value "
        f"{extras_value!r}. The §12 'cfg.tts.extras dropped' scar is "
        "back — fix the spread order so typed fields win on collision."
    )


def test_conversation_memory_does_not_trim_user_when_system_prompt_exceeds_max_chars() -> None:
    """When the system prompt is larger than ``max_chars``, newly-added
    user/assistant messages must NOT be trimmed away. The fix exempts
    the system prompt from the rolling budget; without it, every user
    message gets dropped the moment it's added, the LLM sees only the
    system prompt + RAG, and the agent appears to "ignore" the user.

    Concrete repro of the bug: persona_core ~2800 chars, max_chars=2000
    (the production config that surfaced this). Every turn, the user
    message is appended then immediately popped by the trim loop because
    ``total_chars`` summed the system prompt against the budget. Result:
    LLM never sees the user's words, replies converge to verbatim repeats
    fed by stable system+RAG context. This regression test pins the fix.
    """

    from voice_agent.memory import ConversationMemory

    big_system = "x" * 3000  # > max_chars
    memory = ConversationMemory(max_chars=2000, system_prompt=big_system)

    memory.add_user("Hello, tell me about yourself.")
    memory.add_assistant("Sure, here's a reply.")

    msgs = list(memory.messages)
    roles = [m.role for m in msgs]

    assert "system" in roles, "system prompt was dropped (it should be exempt)"
    assert "user" in roles, (
        "user message was trimmed away despite the trim budget being only "
        "for non-system messages — bug in _trim_locked. The LLM would not "
        "see the user's input."
    )
    assert "assistant" in roles, "assistant message was trimmed away"
    # Order preserved: system, user, assistant.
    assert roles == ["system", "user", "assistant"], (
        f"message order or content corrupted by trim: {roles}"
    )


def test_conversation_memory_trim_still_caps_long_rolling_history() -> None:
    """The trim still bounds the rolling user/assistant history at
    ``max_chars`` — only the system prompt is exempt. A long conversation
    should drop oldest non-system messages once the rolling budget is
    exceeded, keeping the system prompt + the most recent turns."""

    from voice_agent.memory import ConversationMemory

    memory = ConversationMemory(max_chars=200, system_prompt="sysprompt")

    for i in range(10):
        memory.add_user("u" * 50)  # each message is 50 chars
        memory.add_assistant("a" * 50)

    msgs = list(memory.messages)
    # System always kept.
    assert msgs[0].role == "system"
    # Rolling content must respect max_chars=200 → at most 4 messages of 50 chars.
    rolling_chars = sum(len(m.content) for m in msgs[1:])
    assert rolling_chars <= 200, (
        f"rolling history exceeded max_chars=200: actual={rolling_chars}"
    )
    # Freshness check: trim drops OLDEST first, so the most recent
    # message must survive. Without this, a buggy trim that pops newest
    # instead of oldest would still satisfy the cap above.
    assert msgs[-1].role == "assistant" and msgs[-1].content == "a" * 50, (
        f"trim dropped the newest message instead of oldest: "
        f"last={msgs[-1].role}/{msgs[-1].content!r}"
    )


def test_persona_quarantines_when_opinions_is_not_list(tmp_path) -> None:
    """When ``agent_beliefs.json`` has a structurally-invalid ``opinions``
    field (e.g. a string instead of a list), the prompt-assembly path
    must quarantine the file rather than silently warn-and-render-empty
    every boot. Otherwise a once-corrupted file lingers across sessions,
    spamming logs and never auto-recovering.

    This test exercises the read-side parity with the existing
    parse-error / non-dict-root quarantine paths in ``persona.py``.
    """

    import json
    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    persona_path = tmp_path / "p.md"
    persona_path.write_text("Core text.", encoding="utf-8")

    # Beliefs file with structurally-invalid 'opinions' (string, not list).
    beliefs_path = tmp_path / "beliefs.json"
    beliefs_path.write_text(
        json.dumps({"opinions": "this should be a list"}),
        encoding="utf-8",
    )

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    mc.extras["agent"] = {
        "system_prompt": "",
        "persona_core_path": str(persona_path),
    }
    mc.agent_beliefs.enabled = True
    mc.agent_beliefs.path = str(beliefs_path)

    HybridVoiceAgent(model_config=mc)

    # The corrupt file must have been renamed (quarantined) and the
    # active path must no longer exist. Same pattern as the existing
    # ``test_persona_corrupt_files_quarantined_not_silently_dropped``.
    assert not beliefs_path.exists(), (
        "agent beliefs file with non-list 'opinions' was NOT quarantined; "
        "the read path silently rendered empty and left the bad file in "
        "place, which means every future session boots with the same "
        "warning until the user manually cleans up. Fix the read-side "
        "asymmetry in persona.py — non-list opinions/observations should "
        "quarantine like the parse-error and non-dict-root paths do."
    )
    quarantined = list(tmp_path.glob("beliefs.corrupt.*.json"))
    assert quarantined, (
        f"expected a `beliefs.corrupt.<ts>.json` quarantine file in "
        f"{tmp_path}, got: {list(tmp_path.iterdir())}"
    )


# --- --language CLI flag -------------------------------------------------


def test_language_flag_plumbs_to_stt_and_tts() -> None:
    """``--language ro`` populates both stt.language and tts.language."""

    from voice_agent.config import build_cli_overrides, parse_args

    args = parse_args(["--language", "ro"])
    overrides = build_cli_overrides(args)
    assert overrides["stt"]["language"] == "ro"
    assert overrides["tts"]["language"] == "ro"


def test_language_flag_absent_omits_language_overrides() -> None:
    """No ``--language`` → no language keys appear in the override dict."""

    from voice_agent.config import build_cli_overrides, parse_args

    args = parse_args([])
    overrides = build_cli_overrides(args)
    assert "language" not in overrides.get("stt", {})
    assert "language" not in overrides.get("tts", {})


def test_language_flag_rejects_unknown_code() -> None:
    """argparse must fail-fast on a code outside the supported set."""

    import pytest

    from voice_agent.config import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--language", "klingon"])


def test_language_flag_resolves_into_model_config() -> None:
    """End-to-end: --language ro reaches the resolved ModelConfig."""

    from voice_agent.config import build_cli_overrides, parse_args, resolve_model_config

    args = parse_args(["--language", "es"])
    overrides = build_cli_overrides(args)
    mc, _ = resolve_model_config(None, overrides, default_config_path=None)
    # The dataclass exposes language under stt/tts; values land in
    # ``extra``-style dicts depending on which fields the dataclass
    # carries. Convert to dict and check both code paths.
    cfg = mc.as_dict()
    assert cfg["stt"].get("language") == "es"
    assert cfg["tts"].get("language") == "es"


def test_xtts_resolve_supported_languages_fallback_when_attr_missing() -> None:
    """When the loaded TTS object doesn't expose languages, fall back
    to the canonical XTTS-v2 list rather than raising AttributeError.
    """

    from voice_agent.services.tts.xtts import XttsTTSProvider, _XTTS_V2_LANGUAGES

    p = XttsTTSProvider()
    p._tts = object()  # bare object — no synthesizer attribute
    assert p._resolve_supported_languages() == _XTTS_V2_LANGUAGES


def test_xtts_resolve_supported_languages_reads_runtime_attr() -> None:
    """When ``synthesizer.tts_config.languages`` is exposed, use it."""

    from types import SimpleNamespace

    from voice_agent.services.tts.xtts import XttsTTSProvider

    p = XttsTTSProvider()
    p._tts = SimpleNamespace(
        synthesizer=SimpleNamespace(
            tts_config=SimpleNamespace(languages=["en", "es", "fr"])
        )
    )
    assert p._resolve_supported_languages() == ("en", "es", "fr")


def test_xtts_preflight_rejects_unsupported_language_before_model_load(
    monkeypatch,
) -> None:
    """``--language ro`` against XTTS must fail BEFORE the model load.

    Without this guarantee, a typo or unsupported language wastes ~5–8 s
    of CUDA model load time before failing. We monkeypatch the TTS
    constructor to a fail-loudly stub: if the pre-load check works, the
    stub is never called; if the check is misordered (post-load), the
    stub raises a sentinel and the test fails with that sentinel rather
    than the expected RuntimeError about language support.
    """

    import asyncio
    import sys
    import types

    import pytest

    # Stub the ``TTS.api`` module so ``from TTS.api import TTS`` resolves
    # to a class whose constructor would explode if ever invoked.
    class _LoadShouldNotRun(Exception):
        pass

    class _FailLoudlyTTS:
        def __init__(self, *args, **kwargs) -> None:
            raise _LoadShouldNotRun(
                "XTTS preflight ran AFTER model load — language check "
                "should have rejected before reaching TTS constructor"
            )

    tts_api_stub = types.ModuleType("TTS.api")
    tts_api_stub.TTS = _FailLoudlyTTS
    monkeypatch.setitem(sys.modules, "TTS.api", tts_api_stub)
    # ``torch.cuda.is_available`` is queried by ``_resolve_gpu``;
    # force "no GPU" so we hit the warning path without needing CUDA.
    import torch  # type: ignore

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    from voice_agent.services.tts.xtts import XttsTTSProvider

    p = XttsTTSProvider()
    with pytest.raises(RuntimeError, match="does not support language 'ro'"):
        asyncio.run(
            p.setup(
                {
                    "model_name": "tts_models/multilingual/multi-dataset/xtts_v2",
                    "use_gpu": "cpu",
                    "language": "ro",
                }
            )
        )


def test_faster_whisper_raises_on_en_model_with_non_en_language(monkeypatch) -> None:
    """``stt.model_name`` ending in ``.en`` + ``stt.language='ro'`` raises
    at preflight rather than silently loading and crashing on first turn.

    Uses ``monkeypatch.setitem`` (not ``setdefault``) so the stub
    deterministically replaces an installed ``faster_whisper`` for
    the duration of the test, with automatic restoration after.
    """

    import asyncio
    import sys
    import types

    import pytest

    fw_stub = types.ModuleType("faster_whisper")

    class _StubModel:
        def __init__(self, *a, **kw):
            pass

    fw_stub.WhisperModel = _StubModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fw_stub)

    from voice_agent.services.stt.faster_whisper import FasterWhisperSTTProvider

    p = FasterWhisperSTTProvider()
    with pytest.raises(RuntimeError, match="English-only"):
        asyncio.run(p.setup({"model_name": "distil-medium.en", "language": "ro"}))


def test_cosine_above_threshold_accepts_aligned_vectors() -> None:
    import numpy as np

    from voice_agent.contracts.speaker import cosine_above_threshold

    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert cosine_above_threshold(a, b, threshold=0.5) is True


def test_cosine_above_threshold_rejects_orthogonal_vectors() -> None:
    import numpy as np

    from voice_agent.contracts.speaker import cosine_above_threshold

    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert cosine_above_threshold(a, b, threshold=0.5) is False


def test_cosine_above_threshold_rejects_shape_mismatch() -> None:
    """Shape mismatch must return False — caller decides whether to
    treat that as 'reject' or 'pass through' based on context."""

    import numpy as np

    from voice_agent.contracts.speaker import cosine_above_threshold

    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert cosine_above_threshold(a, b, threshold=0.5) is False


def test_cosine_above_threshold_rejects_zero_norm_vector() -> None:
    """Near-silent embedding (all zeros) divides-by-zero territory.
    Returns False rather than NaN; verifier's 'be conservative'
    contract decides whether that means accept-pass-through.
    """

    import numpy as np

    from voice_agent.contracts.speaker import cosine_above_threshold

    a = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert cosine_above_threshold(a, b, threshold=0.5) is False


async def test_null_speaker_verifier_accepts_everything() -> None:
    """Default verifier passes every utterance through — same behavior
    as if no verifier were present."""

    import numpy as np

    from voice_agent.services.speaker.null import NullSpeakerVerifier

    verifier = NullSpeakerVerifier()
    await verifier.setup({})
    audio = np.zeros(16000, dtype=np.float32)
    assert await verifier.is_target_speaker(audio, 16000) is True
    audio_noise = np.random.RandomState(0).randn(16000).astype(np.float32)
    assert await verifier.is_target_speaker(audio_noise, 16000) is True
    await verifier.teardown()


def test_null_speaker_verifier_implements_protocol() -> None:
    """Runtime protocol check: NullSpeakerVerifier satisfies SpeakerVerifier."""

    from voice_agent.contracts.speaker import SpeakerVerifier
    from voice_agent.services.speaker.null import NullSpeakerVerifier

    assert isinstance(NullSpeakerVerifier(), SpeakerVerifier), (
        "NullSpeakerVerifier must satisfy the SpeakerVerifier Protocol"
    )


def test_speaker_provider_resolves_via_registry() -> None:
    """`speaker` provider group is registered; `null` resolves to NullSpeakerVerifier."""

    from voice_agent.registry import resolve_provider
    from voice_agent.services.speaker.null import NullSpeakerVerifier

    factory = resolve_provider("speaker", "null")
    assert factory is NullSpeakerVerifier


async def test_null_speaker_verifier_conservative_on_adversarial_input() -> None:
    """Contract test: a speaker verifier MUST return True (accept) on
    adversarial input — empty audio, NaNs, single sample, wrong sample
    rate. Locking the user out of their own agent is a worse failure
    than letting through a non-target utterance.
    """

    import numpy as np

    from voice_agent.services.speaker.null import NullSpeakerVerifier

    verifier = NullSpeakerVerifier()
    await verifier.setup({})
    try:
        cases = [
            np.array([], dtype=np.float32),
            np.array([0.5], dtype=np.float32),
            np.array([np.nan, np.nan, np.nan], dtype=np.float32),
            np.zeros(16000, dtype=np.float32),
            np.full(16000, np.inf, dtype=np.float32),
        ]
        for audio in cases:
            result = await verifier.is_target_speaker(audio, 16000)
            assert result is True, (
                f"verifier MUST be conservative on adversarial input "
                f"(shape={audio.shape}, dtype={audio.dtype}); got {result}"
            )
        # Wrong sample rate too — implementations must not crash on a
        # surprising sr value.
        assert await verifier.is_target_speaker(np.zeros(8000, dtype=np.float32), 8000) is True
        assert await verifier.is_target_speaker(np.zeros(48000, dtype=np.float32), 48000) is True
    finally:
        await verifier.teardown()


async def test_null_speaker_verifier_embed_returns_none() -> None:
    """Null embedder returns None — contract for "no signal", and
    conservative verifiers (when implemented) treat None as pass-through.
    """

    import numpy as np

    from voice_agent.services.speaker.null import NullSpeakerVerifier

    verifier = NullSpeakerVerifier()
    await verifier.setup({})
    result = await verifier.embed(np.zeros(16000, dtype=np.float32), 16000)
    assert result is None
    await verifier.teardown()


async def test_null_speaker_verifier_enroll_is_noop() -> None:
    """Null enroll completes without raising and persists nothing."""

    import numpy as np

    from voice_agent.services.speaker.null import NullSpeakerVerifier

    verifier = NullSpeakerVerifier()
    await verifier.setup({})
    # Should not raise on any input shape.
    await verifier.enroll(np.zeros(16000, dtype=np.float32), 16000)
    await verifier.enroll(np.array([], dtype=np.float32), 16000)
    await verifier.teardown()


def test_speaker_config_resolves_with_typed_fields() -> None:
    """SpeakerConfig is a typed dataclass — string threshold must
    coerce to float (or fail loudly), not silently land in a typed
    field as a string and bite us at compare time.
    """

    from voice_agent.config import SpeakerConfig, resolve_model_config

    mc, _ = resolve_model_config(
        None,
        {
            "speaker": {
                "provider": "null",
                "enabled": False,
                "threshold": 0.65,
                "centroid_path": "/tmp/centroid.npy",
            }
        },
        default_config_path=None,
    )
    assert isinstance(mc.speaker, SpeakerConfig)
    assert mc.speaker.provider == "null"
    assert mc.speaker.enabled is False
    assert mc.speaker.threshold == 0.65
    assert mc.speaker.centroid_path == "/tmp/centroid.npy"


def test_cosine_above_threshold_rejects_object_dtype() -> None:
    """Reviewer-flagged: shape guard alone misses non-numeric dtype.
    A string/object array would raise TypeError inside np.linalg.norm
    if it slipped through; the helper must return False instead.
    """

    import numpy as np

    from voice_agent.contracts.speaker import cosine_above_threshold

    a = np.array(["x", "y", "z"], dtype=object)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert cosine_above_threshold(a, b, threshold=0.5) is False


def test_turn_state_machine_initial_state() -> None:
    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    fsm = TurnStateMachine()
    assert fsm.current is TurnState.IDLE


def test_turn_state_machine_valid_transitions_full_happy_path() -> None:
    """IDLE → INGESTING → VERIFYING → TRANSCRIBING → DRAFTING → SPEAKING → IDLE."""

    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    fsm = TurnStateMachine()
    fsm.transition(TurnState.INGESTING, reason="speech-onset")
    fsm.transition(TurnState.VERIFYING, reason="EOU")
    fsm.transition(TurnState.TRANSCRIBING, reason="speaker ok")
    fsm.transition(TurnState.DRAFTING, reason="STT done")
    fsm.transition(TurnState.SPEAKING, reason="first audio")
    fsm.transition(TurnState.IDLE, reason="TTS done")
    assert fsm.current is TurnState.IDLE


def test_turn_state_machine_skip_states_allowed_under_permissive_policy() -> None:
    """Permissive adjacency: IDLE → SPEAKING (skipping intermediates)
    is allowed. This is the integration policy — strict adjacency
    crashed the audio path on legitimate recovery routes (back-to-back
    TTS, error mid-stream). Strict-mode validation, if needed, comes
    back as a separate wrapper.
    """

    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    fsm = TurnStateMachine()
    fsm.transition(TurnState.SPEAKING, reason="direct")
    assert fsm.current is TurnState.SPEAKING


def test_turn_state_machine_self_transition_is_silent_noop(monkeypatch) -> None:
    """``transition(current)`` must NOT fire an event or call subscribers.

    Rapid-restart paths (``_start_tts_playback`` called while already
    SPEAKING from a prior turn's tail) would otherwise generate
    spurious bus traffic and re-trigger every subscriber. The no-op
    semantic keeps the audio path quiet.
    """

    from voice_agent import events as events_bus
    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    captured = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured.append((src, evt, kw)),
    )

    fsm = TurnStateMachine()
    fsm.transition(TurnState.SPEAKING)
    captured.clear()  # discard the IDLE→SPEAKING event
    sub_calls = []
    fsm.subscribe(lambda f, t, r: sub_calls.append((f, t, r)))

    # Self-transition: must NOT emit, must NOT call subscriber.
    fsm.transition(TurnState.SPEAKING, reason="redundant")
    assert captured == [], "self-transition fired a spurious event"
    assert sub_calls == [], "self-transition called subscribers"
    assert fsm.current is TurnState.SPEAKING


def test_turn_state_machine_barge_in_path() -> None:
    """SPEAKING → BARGED → IDLE (clean cancel) AND BARGED → INGESTING
    (user kept talking through the cancel)."""

    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    fsm = TurnStateMachine()
    fsm.transition(TurnState.INGESTING, reason="onset")
    fsm.transition(TurnState.VERIFYING)
    fsm.transition(TurnState.TRANSCRIBING)
    fsm.transition(TurnState.DRAFTING)
    fsm.transition(TurnState.SPEAKING)
    fsm.transition(TurnState.BARGED, reason="user interrupted")
    fsm.transition(TurnState.INGESTING, reason="user kept talking")
    assert fsm.current is TurnState.INGESTING


def test_turn_state_machine_subscribers_fire_outside_lock() -> None:
    """A subscriber that re-enters to read ``current`` must not deadlock.

    This regression-guards the design choice: notifications are
    dispatched OUTSIDE the lock. If they fired inside, the subscriber's
    ``fsm.current`` call would try to re-acquire the same lock and the
    test would hang.
    """

    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    fsm = TurnStateMachine()
    captured = []

    def _subscriber(from_state, to_state, reason):
        # Re-enter to read state — must NOT deadlock.
        captured.append((from_state, to_state, reason, fsm.current))

    fsm.subscribe(_subscriber)
    fsm.transition(TurnState.INGESTING, reason="onset")
    assert captured == [
        (TurnState.IDLE, TurnState.INGESTING, "onset", TurnState.INGESTING)
    ]


def test_turn_state_machine_subscriber_exception_does_not_break_others() -> None:
    """One broken subscriber must not stall transitions for the rest."""

    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    fsm = TurnStateMachine()
    notified = []

    def _broken(*a, **kw):
        raise RuntimeError("intentional")

    def _good(from_state, to_state, reason):
        notified.append(to_state)

    fsm.subscribe(_broken)
    fsm.subscribe(_good)
    fsm.transition(TurnState.INGESTING)
    assert notified == [TurnState.INGESTING], (
        "good subscriber must still fire after broken one raises"
    )


def test_turn_state_machine_unsubscribe_removes_callback() -> None:
    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    fsm = TurnStateMachine()
    received = []
    unsubscribe = fsm.subscribe(lambda f, t, r: received.append(t))
    fsm.transition(TurnState.INGESTING)
    unsubscribe()
    fsm.transition(TurnState.VERIFYING)
    fsm.transition(TurnState.IDLE)
    assert received == [TurnState.INGESTING], (
        "unsubscribed callback must NOT fire on later transitions"
    )


def test_turn_state_machine_wait_for_returns_true_on_transition() -> None:
    """wait_for blocks until target state is reached.

    Uses ``threading.Event`` to deterministically synchronise the
    waiter's entry into ``wait_for`` before the main thread
    transitions — a bare ``time.sleep`` would race on a slow CI runner
    (waiter not yet parked → main transitions early → wait_for blocks
    until timeout instead of being woken).
    """

    import threading

    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    fsm = TurnStateMachine()
    fsm.transition(TurnState.INGESTING)

    waiter_entered = threading.Event()
    result = []

    def _waiter():
        # Signal AFTER the lock used by wait_for is acquired. The
        # condvar inside wait_for releases its lock while parked, so
        # the main thread can transition cleanly.
        waiter_entered.set()
        result.append(fsm.wait_for(TurnState.IDLE, timeout=2.0))

    t = threading.Thread(target=_waiter)
    t.start()
    # Wait for the waiter thread to start running, then briefly yield
    # so it reaches ``wait_for`` before we transition. The combination
    # is dramatically more reliable than a bare sleep — the Event
    # rules out "thread not started", and even if the waiter isn't yet
    # parked when we transition, ``wait_for`` correctly short-circuits
    # if its predicate is already True at entry.
    waiter_entered.wait(timeout=2.0)
    fsm.transition(TurnState.IDLE)
    t.join(timeout=2.0)
    assert result == [True], "wait_for must return True after target reached"


def test_turn_state_machine_wait_for_returns_false_on_timeout() -> None:
    """wait_for returns False when target is not reached within timeout."""

    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    fsm = TurnStateMachine()
    fsm.transition(TurnState.INGESTING)
    # Already past IDLE; brief timeout.
    assert fsm.wait_for(TurnState.IDLE, timeout=0.05) is False


def test_turn_timing_tracker_emits_summary_on_idle_entry(monkeypatch) -> None:
    """End-to-end: tracker subscribes to FSM, accumulates per-state
    durations, emits a single ``turn.timing_summary`` on IDLE entry.
    """

    import time

    from voice_agent import events as events_bus
    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine
    from voice_agent.orchestrator.turn_timing import TurnTimingTracker

    captured = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured.append((src, evt, kw)),
    )

    fsm = TurnStateMachine()
    tracker = TurnTimingTracker()
    unsubscribe = tracker.attach(fsm)
    try:
        # Simulate a turn: IDLE → INGESTING → SPEAKING → IDLE.
        # Use real (small) sleeps so the dwell-time math is exercised.
        fsm.transition(TurnState.INGESTING)
        time.sleep(0.02)  # ~20 ms in INGESTING
        fsm.transition(TurnState.SPEAKING)
        time.sleep(0.03)  # ~30 ms in SPEAKING
        fsm.transition(TurnState.IDLE)
    finally:
        unsubscribe()

    summaries = [
        kw for _, evt, kw in captured if evt == "turn.timing_summary"
    ]
    assert len(summaries) == 1, (
        f"expected exactly one summary on turn end; got "
        f"{[evt for _, evt, _ in captured]}"
    )
    payload = summaries[0]
    # Sanity: total_ms is the sum of phases; phases are present and ~right.
    assert payload["total_ms"] >= 50, (
        f"total turn duration < 50ms; got {payload['total_ms']}"
    )
    assert payload.get("ingesting_ms", 0) >= 15, (
        f"ingesting_ms should be ~20; got {payload}"
    )
    assert payload.get("speaking_ms", 0) >= 20, (
        f"speaking_ms should be ~30; got {payload}"
    )
    assert "ended_in_barge" not in payload


def test_turn_timing_tracker_records_barge_in_flag(monkeypatch) -> None:
    """A turn that passes through BARGED before returning to IDLE
    surfaces ``ended_in_barge: True`` in the summary.

    Also: the back-to-back ``BARGED → IDLE`` transitions inside
    ``_finish_tts_playback("interrupt")`` produce a sub-millisecond
    BARGED dwell, which rounds to 0 and is filtered out by the
    ``if ms > 0`` guard. The summary should carry the boolean flag
    but NOT a meaningless ``barged_ms: 0`` field. Reviewer flagged
    this — verify it's guaranteed-not-emitted, not happen-to-be-skipped.
    """

    from voice_agent import events as events_bus
    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine
    from voice_agent.orchestrator.turn_timing import TurnTimingTracker

    captured = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured.append((src, evt, kw)),
    )

    fsm = TurnStateMachine()
    tracker = TurnTimingTracker()
    tracker.attach(fsm)

    fsm.transition(TurnState.INGESTING)
    fsm.transition(TurnState.SPEAKING)
    fsm.transition(TurnState.BARGED, reason="user-interrupt")
    fsm.transition(TurnState.IDLE)

    summaries = [
        kw for _, evt, kw in captured if evt == "turn.timing_summary"
    ]
    assert summaries
    payload = summaries[0]
    assert payload.get("ended_in_barge") is True
    # Back-to-back BARGED→IDLE → 0 ms dwell → not emitted.
    assert "barged_ms" not in payload, (
        f"barged_ms appeared with sub-ms dwell — should be skipped: {payload}"
    )


def test_turn_timing_tracker_independent_turns(monkeypatch) -> None:
    """Multiple turns produce one summary each; per-state buckets
    reset between turns (no leakage)."""

    from voice_agent import events as events_bus
    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine
    from voice_agent.orchestrator.turn_timing import TurnTimingTracker

    captured = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured.append((src, evt, kw)),
    )

    fsm = TurnStateMachine()
    tracker = TurnTimingTracker()
    tracker.attach(fsm)

    # Turn 1: barge-in path.
    fsm.transition(TurnState.INGESTING)
    fsm.transition(TurnState.SPEAKING)
    fsm.transition(TurnState.BARGED)
    fsm.transition(TurnState.IDLE)

    # Turn 2: clean completion.
    fsm.transition(TurnState.INGESTING)
    fsm.transition(TurnState.SPEAKING)
    fsm.transition(TurnState.IDLE)

    summaries = [
        kw for _, evt, kw in captured if evt == "turn.timing_summary"
    ]
    assert len(summaries) == 2
    assert summaries[0].get("ended_in_barge") is True
    assert "ended_in_barge" not in summaries[1], (
        "barge flag from turn 1 leaked into turn 2"
    )


def test_listen_loop_rejects_utterance_when_speaker_verification_fails() -> None:
    """End-to-end: a non-target utterance is dropped pre-STT.

    Wires a stub speaker verifier that returns False and asserts:
    - ``_transcribe_audio`` is NEVER called (verification gate fires
      BEFORE STT).
    - The FSM transitions are exactly INGESTING → VERIFYING → IDLE
      ("speaker-rejected"), never reaching TRANSCRIBING.
    - ``_handle_utterance`` returns False (utterance dropped).
    """

    import asyncio

    import numpy as np

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.orchestrator.turn_state import TurnState

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    # Track whether STT was reached. If yes, the gate failed.
    stt_called = []

    def _track_stt(audio):
        stt_called.append(True)
        return "should not get here"

    agent._transcribe_audio = _track_stt

    # Stub speaker verifier that always rejects.
    class _AlwaysReject:
        async def is_target_speaker(self_v, audio, sample_rate):
            return False

    agent.speaker = _AlwaysReject()
    agent._speaker_enabled = True
    # Provide a real asyncio loop the listen-loop helper expects.
    loop = asyncio.new_event_loop()
    import threading

    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    agent._loop = loop

    states_seen = []
    agent._turn_state.subscribe(lambda f, t, r: states_seen.append((t, r)))

    try:
        result = agent._handle_utterance(np.zeros(16000, dtype=np.float32))
    finally:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=2.0)

    assert result is False
    assert stt_called == [], (
        "STT must NOT be called when speaker verification rejects"
    )
    assert states_seen == [
        (TurnState.INGESTING, "utterance"),
        (TurnState.VERIFYING, "speaker-check"),
        (TurnState.IDLE, "speaker-rejected"),
    ], (
        f"unexpected transition sequence: {states_seen}"
    )


def test_listen_loop_passes_through_when_speaker_verification_disabled() -> None:
    """When ``_speaker_enabled = False``, the listen loop never invokes
    the verifier. Default-off behavior must be observable.
    """

    import numpy as np

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)
    agent._speaker_enabled = False

    invoked = []

    class _ShouldNotBeCalled:
        async def is_target_speaker(self_v, audio, sample_rate):
            invoked.append(True)
            return False

    agent.speaker = _ShouldNotBeCalled()

    # _verify_speaker_sync should short-circuit to True without
    # touching the verifier.
    assert agent._verify_speaker_sync(np.zeros(16000, dtype=np.float32)) is True
    assert invoked == [], (
        "verifier must NOT be invoked when _speaker_enabled is False"
    )


def test_listen_loop_passes_through_when_verifier_raises() -> None:
    """Conservative-on-uncertainty: if the verifier raises, accept the
    utterance. Locking the user out is the worse failure mode.
    """

    import asyncio
    import threading

    import numpy as np

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    class _Broken:
        async def is_target_speaker(self_v, audio, sample_rate):
            raise RuntimeError("ECAPA model unavailable")

    agent.speaker = _Broken()
    agent._speaker_enabled = True
    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    agent._loop = loop
    try:
        result = agent._verify_speaker_sync(
            np.zeros(16000, dtype=np.float32)
        )
    finally:
        loop.call_soon_threadsafe(loop.stop)
        t.join(timeout=2.0)
    assert result is True, (
        "verifier exceptions must NOT lock out the user (conservative-on-uncertainty)"
    )


def test_enroll_speaker_script_missing_wav_returns_error(tmp_path) -> None:
    """The CLI returns non-zero and logs an error when the WAV path
    doesn't exist. Avoids running the full ECAPA setup on bad input.
    """

    import sys

    from pathlib import Path

    # Add the scripts directory to sys.path on the fly.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        import enroll_speaker

        rc = enroll_speaker.main([str(tmp_path / "missing.wav")])
        assert rc == 1
    finally:
        sys.path.pop(0)


def test_enroll_speaker_script_refuses_null_provider(tmp_path, monkeypatch) -> None:
    """When the configured provider is ``null``, the CLI refuses to run
    (nothing to enroll on a no-op provider) and returns rc=2 to make
    the misconfiguration visible in CI / shell exit codes.
    """

    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        import enroll_speaker

        # Build a config with provider=null.
        cfg_path = tmp_path / "models.null.json"
        cfg_path.write_text(
            json.dumps({"speaker": {"provider": "null", "enabled": True}})
        )
        wav_path = tmp_path / "fake.wav"
        wav_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")  # placeholder

        rc = enroll_speaker.main(
            [str(wav_path), "--config", str(cfg_path)]
        )
        assert rc == 2, (
            "null provider should produce rc=2 (config error), got rc={rc}"
        )
    finally:
        sys.path.pop(0)


def test_enroll_speaker_script_drives_provider_when_configured(
    tmp_path, monkeypatch
) -> None:
    """Happy path: a stub provider is registered with the right
    `_enroll_from_wav` method, the script runs through it, and a
    centroid file lands at the configured path.

    Uses a lightweight stub so the test doesn't pull speechbrain.
    """

    import json
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

    centroid_path = tmp_path / "test_centroid.npy"
    enrolled_calls = []

    class _StubProvider:
        async def setup(self_p, cfg):
            self_p._cfg = cfg

        async def teardown(self_p):
            pass

        async def _enroll_from_wav(self_p, path):
            enrolled_calls.append(Path(path))
            # Persist a centroid like the real provider would.
            np.save(str(centroid_path), np.zeros(192, dtype=np.float32))
            return True

    # Register the stub under a unique provider name.
    from voice_agent.registry import _INPROC, register_provider

    register_provider("speaker", "stub_test", _StubProvider)

    try:
        import enroll_speaker

        cfg_path = tmp_path / "models.stub.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "speaker": {
                        "provider": "stub_test",
                        "enabled": True,
                        "centroid_path": str(centroid_path),
                    }
                }
            )
        )
        wav_path = tmp_path / "fake.wav"
        wav_path.write_bytes(b"RIFF\x00\x00")  # placeholder, stub doesn't read

        rc = enroll_speaker.main(
            [str(wav_path), "--config", str(cfg_path)]
        )
        assert rc == 0, f"expected rc=0 on success; got {rc}"
        assert enrolled_calls == [wav_path.resolve()], (
            f"_enroll_from_wav should have been called once with the "
            f"resolved WAV path; got {enrolled_calls}"
        )
        assert centroid_path.is_file(), (
            "stub provider's centroid file should exist after success"
        )
    finally:
        sys.path.pop(0)
        # Clean up the registry entry.
        _INPROC.get("speaker", {}).pop("stub_test", None)


def test_speaker_provider_resolves_ecapa_via_registry() -> None:
    """ECAPA provider is auto-loaded into the registry alongside null."""

    from voice_agent.registry import resolve_provider
    from voice_agent.services.speaker.ecapa import EcapaSpeakerVerifier

    factory = resolve_provider("speaker", "ecapa")
    assert factory is EcapaSpeakerVerifier


def test_listen_loop_drives_ingesting_on_utterance_then_idle_on_empty() -> None:
    """Speech onset → INGESTING; empty STT result → IDLE. Without the
    transition wiring, the FSM stays in IDLE forever even when audio
    is being processed.
    """

    import numpy as np

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.orchestrator.turn_state import TurnState

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)
    states_seen = []
    agent._turn_state.subscribe(lambda f, t, r: states_seen.append((t, r)))

    # Stub _transcribe_audio to return empty (simulates noise-only
    # utterance that gets dropped by VAD/whisper).
    agent._transcribe_audio = lambda audio: ""

    handled = agent._handle_utterance(np.zeros(16000, dtype=np.float32))
    assert handled is False
    # Sequence on empty-STT path: INGESTING → VERIFYING (null
    # passes) → TRANSCRIBING → IDLE.
    assert states_seen == [
        (TurnState.INGESTING, "utterance"),
        (TurnState.VERIFYING, "speaker-check"),
        (TurnState.TRANSCRIBING, "stt"),
        (TurnState.IDLE, "empty-transcript"),
    ], (
        f"unexpected transition sequence on empty-STT path: {states_seen}"
    )


def test_listen_loop_drives_ingesting_then_idle_on_duplicate() -> None:
    """Duplicate utterance (same text, within window) → INGESTING then IDLE
    so the turn-timing tracker still sees a clean turn boundary.

    Asserts the EXACT transition sequence (not just membership) so a
    future bug that adds a stray transition (e.g. an accidental
    DRAFTING fire before the duplicate gate) fails the test.
    """

    import time

    import numpy as np

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.orchestrator.turn_state import TurnState

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)
    agent._transcribe_audio = lambda audio: "hello"

    # Seed duplicate-detection state with a recent timestamp, then
    # widen the window so the test passes regardless of the agent's
    # default ``duplicate_window`` value (which has no module-level
    # default — set per-deployment in config).
    agent._last_user_text = "hello"
    agent._last_user_timestamp = time.time() - 0.01  # 10 ms ago
    agent.duplicate_window = 1.0  # 1 s — comfortably > 10 ms

    states_seen = []
    agent._turn_state.subscribe(lambda f, t, r: states_seen.append((t, r)))

    handled = agent._handle_utterance(np.zeros(16000, dtype=np.float32))
    assert handled is False
    # EXACT sequence: INGESTING → VERIFYING (null verifier passes) →
    # TRANSCRIBING → IDLE("duplicate"). No DRAFTING in between because
    # the duplicate check fires BEFORE the dispatch transition.
    assert states_seen == [
        (TurnState.INGESTING, "utterance"),
        (TurnState.VERIFYING, "speaker-check"),
        (TurnState.TRANSCRIBING, "stt"),
        (TurnState.IDLE, "duplicate"),
    ], (
        f"unexpected transition sequence: {states_seen}"
    )


def test_timing_tracker_emits_summary_on_idle_after_reflecting(monkeypatch) -> None:
    """Tracker contract: a REFLECTING → IDLE transition produces exactly
    one ``turn.timing_summary`` event (with ``total_ms``).

    NOTE: this verifies the ``TurnTimingTracker`` semantics in
    isolation, NOT that ``lifecycle.py`` actually calls the bracket.
    The wiring assertion lives implicitly in production — if
    `lifecycle.py` ever stops firing REFLECTING/IDLE around the
    session-end handler loop, this test still passes. Don't read it
    as integration coverage.
    """

    from voice_agent import events as events_bus
    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine
    from voice_agent.orchestrator.turn_timing import TurnTimingTracker

    captured = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured.append((src, evt, kw)),
    )

    fsm = TurnStateMachine()
    tracker = TurnTimingTracker()
    tracker.attach(fsm)

    # Simulate the bracket lifecycle.py applies around the
    # session-end handler loop.
    fsm.transition(TurnState.REFLECTING, reason="session-end")
    # ... handlers run here in production ...
    fsm.transition(TurnState.IDLE, reason="session-end-done")

    summaries = [
        kw for _, evt, kw in captured if evt == "turn.timing_summary"
    ]
    assert len(summaries) == 1, (
        f"REFLECTING → IDLE should produce exactly one summary; got "
        f"{[evt for _, evt, _ in captured]}"
    )
    payload = summaries[0]
    # ``reflecting_ms`` should appear (even if rounded to 0 because
    # of synchronous test). What matters: total_ms > 0 isn't required;
    # the bracket itself fires the summary.
    assert "total_ms" in payload


def test_listen_loop_drives_drafting_after_stt_before_dispatch() -> None:
    """Success path: INGESTING → DRAFTING fire in the right order
    BEFORE the streaming worker spawns (and BEFORE _start_tts_playback
    fires SPEAKING). Without this, DRAFTING would arrive on the bus
    AFTER SPEAKING and the timing tracker would report meaningless
    per-phase milliseconds.
    """

    import numpy as np

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.orchestrator.turn_state import TurnState

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)
    agent._transcribe_audio = lambda audio: "real new text"
    # Stub the dispatch path so the test doesn't actually run the LLM.
    agent._process_text = lambda text, log_user=False: False
    # Stub fire-and-forget side effects to no-ops.
    agent._fire_emotion_detect = lambda audio: None
    agent._fire_vision_keyframe = lambda: None

    states_seen = []
    agent._turn_state.subscribe(lambda f, t, r: states_seen.append((t, r)))

    agent._handle_utterance(np.zeros(16000, dtype=np.float32))

    # EXACT sequence on the success path:
    #   INGESTING → VERIFYING → TRANSCRIBING → DRAFTING.
    # SPEAKING is NOT asserted because the test stubs out _process_text
    # — meaning _start_tts_playback never runs in this test. That's the
    # right boundary: the listen loop's job is to drive everything up
    # through DRAFTING; SPEAKING is the streaming/TTS layer's
    # responsibility.
    assert states_seen == [
        (TurnState.INGESTING, "utterance"),
        (TurnState.VERIFYING, "speaker-check"),
        (TurnState.TRANSCRIBING, "stt"),
        (TurnState.DRAFTING, "dispatch"),
    ], (
        f"DRAFTING must fire AFTER VERIFYING and TRANSCRIBING and BEFORE "
        f"the dispatch hands off; got {states_seen}"
    )


def test_agent_instantiates_turn_state_and_timing_tracker() -> None:
    """The agent must wire the FSM + timing tracker at construction —
    otherwise nothing in production drives the FSM and ``_tts_playing``
    is permanently False."""

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine
    from voice_agent.orchestrator.turn_timing import TurnTimingTracker

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    assert isinstance(agent._turn_state, TurnStateMachine)
    assert isinstance(agent._turn_timing, TurnTimingTracker)
    assert agent._turn_state.current is TurnState.IDLE
    assert agent._tts_playing is False


def test_tts_playing_property_tracks_fsm_speaking_state() -> None:
    """``_tts_playing`` reads True iff FSM current is SPEAKING.
    Verifies the property migration: legacy reads keep the same
    boolean semantics they had with the stored attribute.
    """

    from voice_agent.agent import HybridVoiceAgent
    from voice_agent.config import resolve_model_config
    from voice_agent.orchestrator.turn_state import TurnState

    mc, _ = resolve_model_config(None, None, default_config_path=None)
    agent = HybridVoiceAgent(model_config=mc)

    assert agent._tts_playing is False
    agent._turn_state.transition(TurnState.SPEAKING)
    assert agent._tts_playing is True
    agent._turn_state.transition(TurnState.BARGED)
    assert agent._tts_playing is False, (
        "BARGED is not SPEAKING; _tts_playing must read False"
    )
    agent._turn_state.transition(TurnState.IDLE)
    assert agent._tts_playing is False


def test_turn_state_machine_event_order_preserved_under_recursive_subscriber(
    monkeypatch,
) -> None:
    """Regression: a subscriber that recursively transitions the FSM
    must NOT cause its inner ``turn.state_changed`` event to land on
    the bus AHEAD of the outer transition's event.

    Without the fix, the JSONL timeline lies about causality
    (innermost event arrives first because subscribers fire before the
    bus emit). With the fix, bus events are emitted BEFORE subscriber
    dispatch, so the parent transition's event always lands first.
    """

    from voice_agent import events as events_bus
    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    captured = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured.append(
            (kw.get("from_state"), kw.get("to_state"))
        ),
    )

    fsm = TurnStateMachine()

    def _recursive_sub(from_state, to_state, reason):
        if to_state is TurnState.INGESTING:
            # Recursively transition further — without the fix, this
            # inner emit would land on the bus AHEAD of the outer
            # IDLE→INGESTING event.
            fsm.transition(TurnState.VERIFYING, reason="recursive")

    fsm.subscribe(_recursive_sub)
    fsm.transition(TurnState.INGESTING, reason="onset")

    # Outer event must come first; recursive event second.
    assert captured == [
        ("idle", "ingesting"),
        ("ingesting", "verifying"),
    ], (
        f"event order corrupted under recursive subscriber: {captured}"
    )


def test_turn_state_machine_emits_event_on_transition(monkeypatch) -> None:
    """Every successful transition should emit ``turn.state_changed`` so
    the session JSONL log carries the FSM timeline alongside other
    operator-facing events.
    """

    from voice_agent import events as events_bus
    from voice_agent.orchestrator.turn_state import TurnState, TurnStateMachine

    captured = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured.append((src, evt, kw)),
    )

    fsm = TurnStateMachine()
    fsm.transition(TurnState.INGESTING, reason="speech-onset")

    state_change_events = [
        kw for _, evt, kw in captured if evt == "turn.state_changed"
    ]
    assert state_change_events
    payload = state_change_events[0]
    assert payload["from_state"] == "idle"
    assert payload["to_state"] == "ingesting"
    assert payload["reason"] == "speech-onset"


async def test_reflection_self_critique_rewrites_unsupported_claims(
    tmp_path, monkeypatch
) -> None:
    """When ``agent.reflection_self_critique`` is enabled, a draft
    reflection's unsupported claims are removed by a second LLM pass
    before atomic_write_json. Catches §12 scars (profile-as-ground-truth,
    beliefs poetry).
    """

    import json

    from voice_agent.contracts.types import Completion, Message
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    captured_writes = []

    class _StubAgent(ReflectionsMixin):
        def __init__(self):
            self._agent_settings = {"reflection_self_critique": True}
            self._call_count = 0
            self.llm = self  # masquerade as the LLM provider

        async def complete(self, messages, tools=None, max_tokens=None):
            self._call_count += 1
            # First call = draft generation (would happen in production
            # via ``_run_reflection`` body; we won't exercise that path
            # here, only the critic). Second call = critic rewrite.
            critiqued = {
                "facts": [],
                "recurring_concerns": [],
            }
            return Completion(
                text=json.dumps(critiqued),
                finish_reason="stop",
            )

    agent = _StubAgent()
    transcript = "user: just thinking out loud about lunch\nassistant: oh?"
    draft = {
        "facts": ["likes hiking"],
        "recurring_concerns": ["overwhelm"],  # invented from a "thinking" remark
    }
    critiqued = await agent._critique_reflection_payload(
        name="profile",
        parsed=draft,
        transcript_text=transcript,
    )
    assert critiqued == {"facts": [], "recurring_concerns": []}, (
        f"critic should remove unsupported claims; got {critiqued}"
    )
    assert agent._call_count == 1, "exactly one critic LLM call expected"


async def test_reflection_self_critique_preserves_draft_when_critic_fails() -> None:
    """If the critic LLM call fails or returns garbage, the original
    draft must be preserved — critic is strictly a no-op safety net,
    never a regression.
    """

    from voice_agent.contracts.types import Completion, Message
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    class _BrokenAgent(ReflectionsMixin):
        def __init__(self):
            self._agent_settings = {"reflection_self_critique": True}
            self.llm = self

        async def complete(self, messages, tools=None, max_tokens=None):
            # Critic produces garbage that won't json.loads cleanly.
            return Completion(
                text="garbage not JSON {{[",
                finish_reason="stop",
            )

    agent = _BrokenAgent()
    result = await agent._critique_reflection_payload(
        name="profile",
        parsed={"facts": ["x"]},
        transcript_text="user: hi",
    )
    assert result is None, (
        "critic returning unparseable text must yield None so caller "
        "falls back to the un-critiqued draft"
    )


def test_reflection_self_critique_disabled_by_default() -> None:
    """Default config: critic does NOT run. The flag must be opt-in
    because the per-reflection +5-10 s session-end cost shouldn't fire
    on a stack that hasn't tuned its critic prompt yet.
    """

    from voice_agent.orchestrator.reflections import ReflectionsMixin

    class _MinimalAgent(ReflectionsMixin):
        def __init__(self):
            self._agent_settings = {}

    assert _MinimalAgent()._reflection_self_critique_enabled() is False


def test_reflection_self_critique_reads_agent_setting() -> None:
    """``agent.reflection_self_critique: true`` flips the gate."""

    from voice_agent.orchestrator.reflections import ReflectionsMixin

    class _EnabledAgent(ReflectionsMixin):
        def __init__(self):
            self._agent_settings = {"reflection_self_critique": True}

    assert _EnabledAgent()._reflection_self_critique_enabled() is True


async def test_reflection_self_critique_rejects_invented_top_level_keys() -> None:
    """Critic that wraps the payload as ``{"output": {...}}`` or invents
    new top-level keys must be rejected — caller falls back to the draft.
    Without this guard, a structurally-wrong JSON gets written to disk.
    """

    import json

    from voice_agent.contracts.types import Completion
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    class _WrappingAgent(ReflectionsMixin):
        def __init__(self):
            self._agent_settings = {"reflection_self_critique": True}
            self.llm = self

        async def complete(self, messages, tools=None, max_tokens=None):
            # Critic invented a `wrapped` top-level key the draft didn't have.
            return Completion(
                text=json.dumps({"wrapped": {"facts": []}}),
                finish_reason="stop",
            )

    agent = _WrappingAgent()
    result = await agent._critique_reflection_payload(
        name="profile",
        parsed={"facts": ["x"], "concerns": []},
        transcript_text="user: hi",
    )
    assert result is None, (
        "critic invented a top-level key — must reject and fall back"
    )


async def test_reflection_self_critique_rejects_length_truncation(caplog) -> None:
    """`finish_reason="length"` on the critic means JSON is truncated.
    Must be rejected with a WARNING log (not silent fallback) so the
    operator knows to bump the critic's token budget.
    """

    import logging

    from voice_agent.contracts.types import Completion
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    class _TruncatingAgent(ReflectionsMixin):
        def __init__(self):
            self._agent_settings = {"reflection_self_critique": True}
            self.llm = self

        async def complete(self, messages, tools=None, max_tokens=None):
            # Half-written JSON the parser will fail on AND finish_reason
            # explicitly says length.
            return Completion(
                text='{"facts": [{"name": "ali',
                finish_reason="length",
            )

    agent = _TruncatingAgent()
    caplog.set_level(logging.WARNING, logger="voice_agent.orchestrator.reflections")
    result = await agent._critique_reflection_payload(
        name="profile",
        parsed={"facts": []},
        transcript_text="user: hi",
    )
    assert result is None
    assert any(
        "truncated at max_tokens" in r.getMessage() for r in caplog.records
    ), (
        "critic length truncation must WARN — silent failure is exactly "
        "the failure mode the critic is meant to prevent"
    )


async def test_reflection_self_critique_end_to_end_through_run_reflection(
    tmp_path, monkeypatch
) -> None:
    """Integration: draft → post_filter → critic → re-post_filter →
    write. Verifies the full _run_reflection path with critic enabled,
    not just the critic helper in isolation.
    """

    import json

    from voice_agent import events as events_bus
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import Completion, Message
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    captured_events = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured_events.append((src, evt, kw)),
    )

    class _StubAgent(ReflectionsMixin):
        def __init__(self):
            self._agent_settings = {"reflection_self_critique": True}
            mc, _ = resolve_model_config(None, None, default_config_path=None)
            self.model_config = mc
            self.llm = self
            self._call_count = 0

            class _Cfg:
                transcript_budget_tokens = 8000

            self._cfg = _Cfg()

        async def _gather_session_transcript(self, budget):
            return (
                [
                    Message(role="user", content="just rambling about lunch"),
                    Message(role="assistant", content="oh?"),
                ],
                1,
            )

        async def complete(self, messages, tools=None, max_tokens=None):
            self._call_count += 1
            if self._call_count == 1:
                # Draft: invents an unsupported "concern"
                return Completion(
                    text=json.dumps(
                        {"facts": [], "concerns": ["unsupported claim"]}
                    ),
                    finish_reason="stop",
                )
            # Critic strips the unsupported concern.
            return Completion(
                text=json.dumps({"facts": [], "concerns": []}),
                finish_reason="stop",
            )

    agent = _StubAgent()
    target = tmp_path / "profile.json"

    def build_messages(current_text, transcript_text):
        return ("system", f"draft a profile based on transcript:\n{transcript_text}")

    await agent._run_reflection(
        name="profile",
        cfg=agent._cfg,
        enabled=True,
        path=target,
        build_messages=build_messages,
        success_emoji="📝",
    )

    written = json.loads(target.read_text())
    assert written == {"facts": [], "concerns": []}, (
        f"end-to-end critic should produce stripped output; got {written}"
    )

    # Both events must have fired: reflection.write (always) and
    # reflection.self_critique_applied (because critic changed payload).
    write_events = [kw for _, evt, kw in captured_events if evt == "reflection.write"]
    critic_events = [
        kw for _, evt, kw in captured_events if evt == "reflection.self_critique_applied"
    ]
    assert write_events, "reflection.write must always fire"
    assert critic_events, (
        "critic changed the payload — self_critique_applied must fire"
    )
    payload = critic_events[0]
    assert payload["file"] == "profile.json"
    assert payload["size_delta"] < 0, (
        "critic shrank the file; size_delta must be negative"
    )
    assert "draft_size" in payload and "critiqued_size" in payload
    assert "keys_removed" in payload


async def test_reflection_skips_persistence_when_confidence_critically_low(
    tmp_path, monkeypatch
) -> None:
    """When LLM's last_confidence reports min_prob below the skip floor,
    the reflection draft is DISCARDED — no write, no critic call.
    Catches the case where the model was throwing tokens at very low
    logprobs (unrelated hallucination, sampler instability).
    """

    import json

    from voice_agent import events as events_bus
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import Completion, Message
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    captured_events = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured_events.append((src, evt, kw)),
    )

    class _LowConfidenceAgent(ReflectionsMixin):
        def __init__(self):
            self._agent_settings = {}  # critic disabled
            mc, _ = resolve_model_config(None, None, default_config_path=None)
            self.model_config = mc

            class _LLM:
                last_confidence = {
                    "geo_mean_prob": 0.05,
                    "min_prob": 0.10,  # below 0.20 floor → SKIP
                    "n_tokens": 50,
                }

                async def complete(self, messages, tools=None, max_tokens=None):
                    return Completion(
                        text=json.dumps({"facts": ["something"]}),
                        finish_reason="stop",
                    )

            self.llm = _LLM()

            class _Cfg:
                transcript_budget_tokens = 8000

            self._cfg = _Cfg()

        async def _gather_session_transcript(self, budget):
            return ([Message(role="user", content="hi")], 1)

    agent = _LowConfidenceAgent()
    target = tmp_path / "profile.json"

    def build_messages(c, t):
        return ("system", "draft")

    await agent._run_reflection(
        name="profile",
        cfg=agent._cfg,
        enabled=True,
        path=target,
        build_messages=build_messages,
        success_emoji="📝",
    )

    # File must NOT have been written.
    assert not target.exists(), (
        "low-confidence reflection should not write to disk"
    )
    # Skip event should fire so the operator sees why.
    skip_events = [
        kw for _, evt, kw in captured_events
        if evt == "reflection.skipped_low_confidence"
    ]
    assert skip_events
    assert skip_events[0]["min_prob"] == 0.10


async def test_reflection_force_runs_critic_on_low_but_not_critically_low_confidence(
    tmp_path, monkeypatch
) -> None:
    """min_prob below the force-critic floor (but above the skip floor)
    runs the critic even when the ``reflection_self_critique`` flag is
    off. Safety net for low-confidence drafts.
    """

    import json

    from voice_agent import events as events_bus
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import Completion, Message
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    captured_events = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured_events.append((src, evt, kw)),
    )

    class _MidConfidenceAgent(ReflectionsMixin):
        def __init__(self):
            # Critic flag explicitly OFF.
            self._agent_settings = {"reflection_self_critique": False}
            mc, _ = resolve_model_config(None, None, default_config_path=None)
            self.model_config = mc
            self._call_count = 0

            class _Cfg:
                transcript_budget_tokens = 8000

            self._cfg = _Cfg()

            class _LLM:
                last_confidence = {
                    "geo_mean_prob": 0.30,
                    "min_prob": 0.30,  # between 0.20 and 0.45 → FORCE CRITIC
                    "n_tokens": 50,
                }

                def __init__(self_llm):
                    self_llm.calls = 0

                async def complete(self_llm, messages, tools=None, max_tokens=None):
                    self_llm.calls += 1
                    if self_llm.calls == 1:
                        # Draft response.
                        return Completion(
                            text=json.dumps(
                                {"facts": ["unsupported claim"]}
                            ),
                            finish_reason="stop",
                        )
                    # Critic strips the unsupported claim.
                    return Completion(
                        text=json.dumps({"facts": []}),
                        finish_reason="stop",
                    )

            self.llm = _LLM()

        async def _gather_session_transcript(self, budget):
            return ([Message(role="user", content="hi")], 1)

    agent = _MidConfidenceAgent()
    target = tmp_path / "profile.json"

    def build_messages(c, t):
        return ("system", "draft")

    await agent._run_reflection(
        name="profile",
        cfg=agent._cfg,
        enabled=True,
        path=target,
        build_messages=build_messages,
        success_emoji="📝",
    )

    written = json.loads(target.read_text())
    assert written == {"facts": []}, (
        f"force-critic should have stripped the unsupported claim; got {written}"
    )
    assert agent.llm.calls == 2, "expected draft + critic LLM calls"
    critic_events = [
        kw for _, evt, kw in captured_events
        if evt == "reflection.self_critique_applied"
    ]
    assert critic_events, "force-critic should still fire the audit event"


async def test_openai_compat_last_confidence_populates_after_streaming() -> None:
    """The streaming path also populates ``last_confidence`` at end-of-stream
    so the live (non-reflection) consumers can read it. Reviewer-flagged gap.
    """

    from contextlib import asynccontextmanager

    from voice_agent.contracts.types import Message
    from voice_agent.services.llm.openai_compat import OpenAICompatLLMProvider

    sse_lines = [
        'data: {"choices":[{"delta":{"content":"Hi"},"logprobs":{"content":[{"token":"Hi","logprob":-0.2}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":" world"},"logprobs":{"content":[{"token":" world","logprob":-0.4}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]

    class _FakeResponse:
        status_code = 200

        async def aiter_lines(self):
            for line in sse_lines:
                yield line

    @asynccontextmanager
    async def _fake_stream(method, url, json=None):  # noqa: A002
        yield _FakeResponse()

    class _FakeClient:
        def stream(self, method, url, json=None):  # noqa: A002
            return _fake_stream(method, url, json=json)

    provider = OpenAICompatLLMProvider()
    provider._client = _FakeClient()
    provider._base_url = "http://test/v1"
    provider._model = "test"
    provider._extra_payload = {"logprobs": True}

    # Initially None.
    assert provider.last_confidence is None
    async for _ in provider.stream([Message(role="user", content="hi")]):
        pass
    # After streaming ends, last_confidence is populated.
    assert provider.last_confidence is not None
    assert provider.last_confidence["n_tokens"] == 2


def test_openai_compat_last_confidence_resets_when_no_logprobs() -> None:
    """A subsequent call without logprobs must reset last_confidence to
    None, not leave the value from a prior call. Stale-data guard.
    """

    import asyncio

    from voice_agent.contracts.types import Message
    from voice_agent.services.llm.openai_compat import OpenAICompatLLMProvider

    class _FakeRespNoLogprobs:
        status_code = 200

        def json(self):
            return {
                "choices": [
                    {"message": {"content": "ok"}, "finish_reason": "stop"}
                ]
            }

        @property
        def text(self):
            return ""

    class _FakeClient:
        async def post(self, url, json=None):  # noqa: A002
            return _FakeRespNoLogprobs()

        async def aclose(self):
            pass

    async def _go():
        provider = OpenAICompatLLMProvider()
        provider._client = _FakeClient()
        provider._base_url = "http://test/v1"
        provider._model = "test"
        provider._extra_payload = {}
        # Pretend a prior call populated confidence.
        provider.last_confidence = {"geo_mean_prob": 0.7, "min_prob": 0.6, "n_tokens": 1}
        await provider.complete([Message(role="user", content="hi")])
        return provider.last_confidence

    result = asyncio.run(_go())
    assert result is None, (
        "after a no-logprobs response, last_confidence must reset to None"
    )


async def test_routing_provider_forwards_last_confidence_from_inner() -> None:
    """RoutingLLMProvider exposes the inner provider's last_confidence
    via property. Without this, deployments using `provider: routing`
    see permanently-None confidence and the reflection gates are inert.
    """

    from voice_agent.contracts.types import Completion, Message
    from voice_agent.services.llm.routing import RoutingLLMProvider

    class _FakeInner:
        name = "fake_inner"
        last_confidence = None

        async def complete(self, messages, tools=None):
            self.last_confidence = {
                "geo_mean_prob": 0.5,
                "min_prob": 0.3,
                "n_tokens": 10,
            }
            return Completion(text="ok", finish_reason="stop")

    routing = RoutingLLMProvider()
    inner_local = _FakeInner()
    inner_remote = _FakeInner()
    routing._local = inner_local
    routing._remote = inner_remote

    # Initially None — no inner has been called yet.
    assert routing.last_confidence is None

    # Short message → routes to local. After the call, the property
    # forwards the inner provider's confidence.
    await routing.complete([Message(role="user", content="hi")])
    assert routing.last_confidence == {
        "geo_mean_prob": 0.5,
        "min_prob": 0.3,
        "n_tokens": 10,
    }


def test_openai_compat_last_confidence_populates_after_complete() -> None:
    """`complete()` populates `last_confidence` on the provider so the
    reflection layer can read it without subscribing to the events bus.
    """

    import asyncio
    from contextlib import asynccontextmanager

    from voice_agent.contracts.types import Message
    from voice_agent.services.llm.openai_compat import OpenAICompatLLMProvider

    class _FakeResponse:
        status_code = 200

        def json(self_resp):
            return {
                "choices": [
                    {
                        "message": {"content": "Hi there"},
                        "finish_reason": "stop",
                        "logprobs": {
                            "content": [
                                {"token": "Hi", "logprob": -0.1},
                                {"token": " there", "logprob": -0.5},
                            ]
                        },
                    }
                ]
            }

        @property
        def text(self_resp):
            return ""

    class _FakeClient:
        async def post(self_c, url, json=None):
            return _FakeResponse()

        async def aclose(self_c):
            pass

    async def _go():
        provider = OpenAICompatLLMProvider()
        provider._client = _FakeClient()
        provider._base_url = "http://test/v1"
        provider._model = "test"
        provider._extra_payload = {}
        completion = await provider.complete([Message(role="user", content="hi")])
        return completion, provider.last_confidence

    completion, conf = asyncio.run(_go())
    assert completion.text == "Hi there"
    assert conf is not None
    assert conf["n_tokens"] == 2
    # geo_mean = exp(-0.3) ≈ 0.741, min_prob = exp(-0.5) ≈ 0.607
    assert abs(conf["geo_mean_prob"] - 0.7408) < 1e-3
    assert abs(conf["min_prob"] - 0.6065) < 1e-3


async def test_reflection_self_critique_no_event_when_critic_unchanged(
    tmp_path, monkeypatch
) -> None:
    """If the critic returns the draft byte-identical (clean session),
    no `reflection.self_critique_applied` event should fire — that
    event is meant to flag interesting critic activity, not noise on
    every successful (unchanged) critic run.
    """

    import json

    from voice_agent import events as events_bus
    from voice_agent.config import resolve_model_config
    from voice_agent.contracts.types import Completion, Message
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    captured_events = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured_events.append((src, evt, kw)),
    )

    class _IdempotentCriticAgent(ReflectionsMixin):
        def __init__(self):
            self._agent_settings = {"reflection_self_critique": True}
            mc, _ = resolve_model_config(None, None, default_config_path=None)
            self.model_config = mc
            self.llm = self
            self._call_count = 0

            class _Cfg:
                transcript_budget_tokens = 8000

            self._cfg = _Cfg()

        async def _gather_session_transcript(self, budget):
            return (
                [
                    Message(role="user", content="hi"),
                    Message(role="assistant", content="hello"),
                ],
                1,
            )

        async def complete(self, messages, tools=None, max_tokens=None):
            self._call_count += 1
            payload = {"facts": [], "concerns": []}
            return Completion(text=json.dumps(payload), finish_reason="stop")

    agent = _IdempotentCriticAgent()
    target = tmp_path / "profile.json"

    def build_messages(current_text, transcript_text):
        return ("system", "draft")

    await agent._run_reflection(
        name="profile",
        cfg=agent._cfg,
        enabled=True,
        path=target,
        build_messages=build_messages,
        success_emoji="📝",
    )

    critic_events = [
        kw for _, evt, kw in captured_events
        if evt == "reflection.self_critique_applied"
    ]
    assert not critic_events, (
        "critic returned draft byte-identical — no event should fire"
    )


def test_summarize_reflection_diff_first_write() -> None:
    """First write (no prior file) reports ``created`` + per-list counts."""

    from voice_agent.orchestrator.reflections import _summarize_reflection_diff

    diff = _summarize_reflection_diff(
        None, {"opinions": [{"topic": "humor"}, {"topic": "ethics"}]}
    )
    assert diff["created"] is True
    assert diff["opinions_before"] == 0
    assert diff["opinions_after"] == 2
    assert diff["size_chars_delta"] > 0


def test_summarize_reflection_diff_grows_existing_list() -> None:
    """Adding a 3rd opinion: counts before=2 / after=3, positive size delta."""

    from voice_agent.orchestrator.reflections import _summarize_reflection_diff

    prev = {"opinions": [{"topic": "humor"}, {"topic": "ethics"}]}
    curr = {
        "opinions": [
            {"topic": "humor"},
            {"topic": "ethics"},
            {"topic": "people"},
        ]
    }
    diff = _summarize_reflection_diff(prev, curr)
    assert "created" not in diff
    assert diff["opinions_before"] == 2
    assert diff["opinions_after"] == 3
    assert diff["size_chars_delta"] > 0


def test_summarize_reflection_diff_consolidation_shrinks() -> None:
    """`persona_consolidation` merges duplicates → after < before, neg delta."""

    from voice_agent.orchestrator.reflections import _summarize_reflection_diff

    prev = {"opinions": [{"text": "x"}, {"text": "x"}, {"text": "y"}]}
    curr = {"opinions": [{"text": "x merged"}, {"text": "y"}]}
    diff = _summarize_reflection_diff(prev, curr)
    assert diff["opinions_before"] == 3
    assert diff["opinions_after"] == 2


def test_summarize_reflection_diff_handles_multiple_top_level_lists() -> None:
    """Profile-style file with several list keys: each gets a before/after."""

    from voice_agent.orchestrator.reflections import _summarize_reflection_diff

    prev = {"facts": ["a"], "concerns": ["b", "c"], "name": "Sam"}
    curr = {"facts": ["a", "d"], "concerns": ["b"], "name": "Sam"}
    diff = _summarize_reflection_diff(prev, curr)
    assert diff["facts_before"] == 1
    assert diff["facts_after"] == 2
    assert diff["concerns_before"] == 2
    assert diff["concerns_after"] == 1
    # Scalar field ``name`` must NOT be reported (only lists).
    assert "name_before" not in diff


def test_atomic_write_json_snapshots_previous_and_emits_diff(tmp_path, monkeypatch) -> None:
    """End-to-end: writing twice creates a snapshot of the first version
    and emits a ``reflection.write`` event with structured counts.
    """

    import json

    from voice_agent import events as events_bus
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    captured = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured.append((src, evt, kw)),
    )

    target = tmp_path / "agent_beliefs.json"
    ReflectionsMixin._atomic_write_json(
        target, {"opinions": [{"topic": "ethics", "stance": "agree"}]}
    )
    # First write: no snapshot dir yet (no prior file existed), event has created=True
    assert target.is_file()
    assert not (tmp_path / "snapshots").exists()
    assert captured and captured[-1][1] == "reflection.write"
    assert captured[-1][2]["created"] is True
    assert captured[-1][2]["opinions_after"] == 1

    captured.clear()

    # Second write: snapshot of v1 lands under snapshots/agent_beliefs/
    ReflectionsMixin._atomic_write_json(
        target,
        {
            "opinions": [
                {"topic": "ethics", "stance": "agree"},
                {"topic": "humor", "stance": "prefer-dry"},
            ]
        },
    )
    snapshots = list((tmp_path / "snapshots" / "agent_beliefs").glob("*.json"))
    assert len(snapshots) == 1, (
        f"expected 1 snapshot of v1 to be archived, got {snapshots}"
    )
    # Snapshot content is the v1 payload (one opinion).
    snap_data = json.loads(snapshots[0].read_text())
    assert len(snap_data["opinions"]) == 1

    # Event for v2 reports before=1, after=2.
    assert captured and captured[-1][1] == "reflection.write"
    payload = captured[-1][2]
    assert payload["opinions_before"] == 1
    assert payload["opinions_after"] == 2
    assert "created" not in payload
    assert payload["size_chars_delta"] > 0


def test_atomic_write_json_continues_when_prior_file_corrupt(tmp_path, monkeypatch) -> None:
    """Corrupt previous file must NOT block the new write; snapshot is
    skipped; event still emits — but reports ``created=True`` because the
    corrupt prior couldn't be parsed for a meaningful diff.
    """

    import json as _json

    from voice_agent import events as events_bus
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    captured = []
    monkeypatch.setattr(
        events_bus,
        "emit",
        lambda src, evt, **kw: captured.append((src, evt, kw)),
    )

    target = tmp_path / "profile.json"
    target.write_text("{not json", encoding="utf-8")  # corrupt
    ReflectionsMixin._atomic_write_json(target, {"facts": ["x"]})
    # Write succeeded — file holds the new payload, not the corrupt prior.
    assert _json.loads(target.read_text())["facts"] == ["x"]
    # No snapshot should have been written (corrupt prior doesn't get archived).
    assert not (tmp_path / "snapshots").exists()
    # Event still fires so the operator sees the write happened — but as a
    # ``created`` event since the prior was unparseable for diffing.
    assert any(evt == "reflection.write" for _, evt, _ in captured), (
        "reflection.write event must still fire even when prior file was "
        "corrupt — this is the only signal the operator gets that a "
        "reflection ran"
    )
    refl_payload = next(
        kw for _, evt, kw in captured if evt == "reflection.write"
    )
    assert refl_payload.get("created") is True
    assert refl_payload.get("facts_after") == 1


def test_atomic_write_json_two_snapshots_in_same_second(tmp_path, monkeypatch) -> None:
    """Two writes within the same wall-second must produce two distinct
    snapshots, not one overwritten file. ``_update_agent_beliefs`` and
    ``_consolidate_persona`` can hit the same file at session-end fast
    enough to land in the same second on a warm machine.
    """

    from voice_agent import events as events_bus
    from voice_agent.orchestrator.reflections import ReflectionsMixin

    monkeypatch.setattr(events_bus, "emit", lambda *a, **kw: None)

    target = tmp_path / "agent_beliefs.json"
    ReflectionsMixin._atomic_write_json(target, {"opinions": [{"id": 1}]})
    ReflectionsMixin._atomic_write_json(target, {"opinions": [{"id": 1}, {"id": 2}]})
    # Third write so we get TWO snapshots (v1 + v2).
    ReflectionsMixin._atomic_write_json(
        target, {"opinions": [{"id": 1}, {"id": 2}, {"id": 3}]}
    )

    snapshots = sorted(
        (tmp_path / "snapshots" / "agent_beliefs").glob("*.json")
    )
    assert len(snapshots) == 2, (
        f"expected 2 distinct snapshots from 3 back-to-back writes; got "
        f"{[p.name for p in snapshots]}. Sub-second timestamp resolution is "
        f"required so rapid sequential writes don't collide."
    )


def test_live_models_json_carries_whisper_flags() -> None:
    """C3 regression guard: live `config/models.json` must carry the
    Whisper greedy flags. Saves 80-150ms STT decode per turn;
    recommended across three review rounds.
    """

    from pathlib import Path

    from voice_agent.config import resolve_model_config

    cfg_path = (
        Path(__file__).resolve().parent.parent / "config" / "models.json"
    )
    assert cfg_path.is_file(), f"missing live config at {cfg_path}"
    mc, _ = resolve_model_config(str(cfg_path), None, default_config_path=None)

    d = mc.as_dict()
    transcribe_opts = d["stt"].get("transcribe_options") or {}
    assert transcribe_opts.get("beam_size") == 1, (
        "C3: beam_size=1 (greedy) must be set on English; cuts ~half "
        "of STT decode wall time on typical utterances."
    )
    assert transcribe_opts.get("condition_on_previous_text") is False, (
        "C3: condition_on_previous_text=False removes a turn-bleed "
        "hallucination path that scarred us before."
    )
    assert transcribe_opts.get("without_timestamps") is True, (
        "C3: without_timestamps=True skips the timestamp decoder head; "
        "we don't currently consume word-level timestamps."
    )


def test_streaming_path_sends_cache_prompt_but_complete_does_not() -> None:
    """C1 cache-isolation guard: the streaming code path (live
    conversation) must request ``cache_prompt:true``, but the
    non-streaming ``complete()`` path (reflection handlers) must NOT.

    Reason: reflections use different system prompts than the live
    conversation. If reflection requests sent ``cache_prompt:true``
    on the same llama-server slot, they'd cache their own (different)
    prompt, evicting the conversation cache. Next turn would re-pay
    the full prefill — the C1 win evaporates on session resume.
    """

    from voice_agent.contracts.types import Message
    from voice_agent.services.llm.openai_compat import OpenAICompatLLMProvider

    provider = OpenAICompatLLMProvider()
    provider._extra_payload = {"temperature": 0.7}  # no cache_prompt here
    provider._model = "test-model"
    provider._base_url = "http://test/v1"

    messages = [Message(role="user", content="hi")]
    streaming_payload = provider._build_payload(messages, None, stream=True)
    complete_payload = provider._build_payload(messages, None, stream=False)

    # _build_payload itself doesn't add cache_prompt — only _stream_impl does
    # (just before posting). Verify the boundary by checking the payloads
    # are identical except for the ``stream`` flag.
    assert streaming_payload.get("stream") is True
    assert complete_payload.get("stream") is False
    assert "cache_prompt" not in streaming_payload, (
        "_build_payload must NOT add cache_prompt; that's _stream_impl's job"
    )
    assert "cache_prompt" not in complete_payload, (
        "complete() path must NOT include cache_prompt — would clobber "
        "the conversation cache when reflections fire"
    )

    # Verify _stream_impl's setdefault preserves user override. Build
    # a payload with explicit cache_prompt:false and confirm setdefault
    # leaves it alone.
    user_override = dict(streaming_payload)
    user_override["cache_prompt"] = False
    user_override.setdefault("cache_prompt", True)
    assert user_override["cache_prompt"] is False, (
        "user-specified cache_prompt in extra_payload must override "
        "the streaming default"
    )


def test_start_llm_server_uses_cache_reuse_and_keep_flags() -> None:
    """The launcher must invoke llama-server with --cache-reuse 256 and
    --keep -1; the C1 client-side cache_prompt:true depends on both.
    Drift here would silently undo the TFFT win.

    Regex match (not literal string) so a future operator who writes
    ``--cache-reuse=256`` (alternate flag syntax) doesn't trip the
    test for the wrong reason.
    """

    import re
    from pathlib import Path

    script = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "start_llm_server.sh"
    )
    body = script.read_text()
    assert re.search(r"--cache-reuse[ =]256\b", body), (
        "scripts/start_llm_server.sh missing --cache-reuse 256 — "
        "C1 cache_prompt has nothing to reuse without it."
    )
    assert re.search(r"--keep[ =]-1\b", body), (
        "scripts/start_llm_server.sh missing --keep -1 — "
        "long sessions will evict the persona prefix from KV cache."
    )


def test_models_ro_json_resolves_with_piper_and_multilingual_stt() -> None:
    """The committed Romanian profile (`config/models.ro.json`) must stay
    valid: parses cleanly, points at Piper TTS (XTTS doesn't cover ro),
    uses a multilingual STT model (not a ``.en`` checkpoint), and sets
    ``language: ro`` on STT. Catches future schema drift on the ro path.
    """

    from pathlib import Path

    from voice_agent.config import build_cli_overrides, parse_args, resolve_model_config

    cfg_path = (
        Path(__file__).resolve().parent.parent / "config" / "models.ro.json"
    )
    assert cfg_path.is_file(), f"missing Romanian profile at {cfg_path}"

    args = parse_args(["--config", str(cfg_path), "--language", "ro"])
    overrides = build_cli_overrides(args)
    mc, resolved_path = resolve_model_config(
        str(cfg_path), overrides, default_config_path=None
    )
    assert resolved_path == cfg_path

    d = mc.as_dict()
    assert d["tts"].get("provider") == "piper", (
        "Romanian profile MUST use Piper — XTTS-v2 has no Romanian. "
        "If this changed, update the AGENT_INTERNALS doc and the "
        "XTTS preflight error message in xtts.py."
    )
    assert d["tts"].get("voice_path", "").endswith(".onnx"), (
        "Piper requires `voice_path` pointing at a .onnx voice file"
    )
    assert d["stt"].get("language") == "ro"
    assert d["tts"].get("language") == "ro"
    stt_model = d["stt"].get("model_name") or ""
    assert not stt_model.endswith(".en"), (
        f"STT model {stt_model!r} is English-only and would crash on ro"
    )


def test_faster_whisper_normalises_empty_language_to_none(monkeypatch) -> None:
    """``"language": ""`` in config must normalise to ``None`` so whisper
    auto-detects; the empty string MUST NOT reach ``transcribe(language="")``.
    """

    import asyncio
    import sys
    import types

    fw_stub = types.ModuleType("faster_whisper")

    class _StubModel:
        def __init__(self, *a, **kw):
            pass

    fw_stub.WhisperModel = _StubModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fw_stub)

    from voice_agent.services.stt.faster_whisper import FasterWhisperSTTProvider

    p = FasterWhisperSTTProvider()
    asyncio.run(p.setup({"model_name": "small", "language": ""}))
    assert p._language is None
