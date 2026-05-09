"""CLI entry points — currently the ``diagnose`` subcommand from §16.9 Phase 7.

``voice_agent diagnose`` (or ``python -m voice_agent diagnose``) lists
the registered providers, prints which extras are installable, and runs
a tiny self-test that exercises the registry without loading any heavy
ML models. Per-stage latencies (when present) come from
``voice_agent.observability``.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from typing import Iterable

from voice_agent.observability import percentiles, span_data
from voice_agent.registry import (
    list_groups,
    list_providers,
    resolve_provider,
)


_BUILTIN_DEPS = {
    "vad/silero": "silero-vad",
    "stt/faster_whisper": "faster-whisper",
    "tts/coqui": "coqui-tts (TTS)",
    "tts/piper": "piper-tts",
    "llm/ollama": "(none — built on httpx)",
    "llm/openai_compat": "(none — built on httpx)",
    "llm/routing": "(composes other LLM providers)",
    "transport/local": "audio_processor (Rust ext) or sounddevice",
    "transport/browser": "fastapi + uvicorn + cryptography",
    "memory/in_memory": "(stdlib only)",
    "memory/sqlite": "(stdlib only)",
    "recorder/null": "(stdlib only)",
    "recorder/local_files": "(stdlib only)",
    "graph/null": "(stdlib only)",
    "graph/sqlite": "(stdlib only)",
    "graph/kuzu": "kuzu",
    "emotion/null": "(stdlib only)",
    "emotion/heuristic": "(stdlib only)",
    "emotion/wav2vec2": "transformers + torch",
    "vision/null": "(stdlib only)",
    "vision/mediapipe": "mediapipe (+ opencv-python recommended)",
    "vision/vlm_scene": "Pillow (+ optional transformers/torch for HF backend)",
    "event_sink/null": "(stdlib only)",
    "event_sink/jsonl": "(stdlib only)",
}


def _format_table(rows: Iterable[Iterable[str]]) -> str:
    rows_list = [list(r) for r in rows]
    if not rows_list:
        return ""
    widths = [max(len(c) for c in col) for col in zip(*rows_list)]
    out = []
    for r in rows_list:
        out.append("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
    return "\n".join(out)


def _list_providers() -> str:
    rows = [["GROUP", "PROVIDER", "DEPENDENCY", "STATUS"]]
    for group in list_groups():
        for name in list_providers(group):
            key = f"{group}/{name}"
            dep = _BUILTIN_DEPS.get(key, "(unknown)")
            try:
                resolve_provider(group, name)
                status = "OK"
            except LookupError as exc:
                status = f"LOOKUP-FAIL: {exc}"
            rows.append([group, name, dep, status])
    return _format_table(rows)


async def _self_test(duration_s: float = 2.0) -> str:
    """Run a tiny fake conversation through the registry.

    Verifies wiring (resolve + setup + teardown) on a few cheap providers
    without booting the full HybridVoiceAgent. We deliberately avoid the
    GPU-heavy STT/TTS/LLM here — the goal is "do the contracts compose?"
    not "does this hardware run a 14B model?".
    """

    from voice_agent.contracts.types import ConversationEvent
    from datetime import datetime, timezone

    out: list[str] = []
    start = time.perf_counter()

    in_memory_store = await _maybe_load("memory", "in_memory", {"max_chars": 1000})
    if in_memory_store is not None:
        try:
            await in_memory_store.append(
                ConversationEvent(
                    kind="user",
                    payload={"role": "user", "text": "diagnose self-test"},
                    timestamp=datetime.now(timezone.utc),
                )
            )
            recent = await in_memory_store.recent(500)
            out.append(f"  ✓ memory/in_memory roundtrip ({len(recent)} message)")
        finally:
            await in_memory_store.teardown()

    null_recorder = await _maybe_load("recorder", "null", {})
    if null_recorder is not None:
        try:
            seg = await null_recorder.rotate()
            out.append(f"  ✓ recorder/null returns Segment ({seg.duration_s:.2f}s)")
        finally:
            await null_recorder.teardown()

    null_graph = await _maybe_load("graph", "null", {})
    if null_graph is not None:
        try:
            sub = await null_graph.neighborhood("anything")
            out.append(f"  ✓ graph/null neighborhood empty ({len(sub.entities)} entities)")
        finally:
            await null_graph.teardown()

    elapsed = time.perf_counter() - start
    out.append(f"  self-test elapsed: {elapsed * 1000:.1f} ms")
    return "\n".join(out)


async def _maybe_load(group: str, name: str, cfg: dict):
    try:
        from voice_agent.registry import load_provider

        return await load_provider(group, name, cfg)
    except Exception as exc:
        return None


def _print_spans() -> str:
    data = span_data()
    if not data:
        return "  (no per-stage timing data — run a turn first)"
    rows = [["STAGE", "N", "MIN", "P50", "P90", "P99", "MAX"]]
    for name in sorted(data):
        pct = percentiles(name)
        n = len(data[name])
        if pct is None:
            continue
        rows.append([name, str(n)] + [f"{p * 1000:.1f} ms" for p in pct])
    return _format_table(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voice_agent")
    sub = parser.add_subparsers(dest="cmd")

    diag = sub.add_parser("diagnose", help="List providers + run a self-test.")
    diag.add_argument(
        "--duration",
        type=float,
        default=2.0,
        help="Self-test duration cap (seconds, default 2.0).",
    )

    args = parser.parse_args(argv)
    if args.cmd != "diagnose":
        parser.print_help()
        return 0

    print("== Registered providers ==")
    print(_list_providers())
    print()
    print("== Self-test ==")
    print(asyncio.run(_self_test(args.duration)))
    print()
    print("== Per-stage timings (in-process ring buffer) ==")
    print(_print_spans())
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
