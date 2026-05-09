#!/usr/bin/env python3
"""
bench_llm_endpoint.py — convers LLM endpoint hardware-validation bench.

The convers production default — validated 2026-05-06 — is **Option E:
standalone `llama-server` (C++) with `--n-cpu-moe 48` serving
Qwen3-30B-A3B-Instruct-2507 Q4_K_M**. This script is the harness that
qualified that path on the project's reference hardware (RTX 4070 SUPER,
12 GB) and is kept around so anyone bringing convers up on new hardware
can re-run the same prompts/measurements before committing to integration.

What it measures
----------------
- TTFT (time-to-first-token) for each prompt
- Sustained tokens/sec across the full streamed decode
- Peak GPU memory used during the timed window (sampled via nvidia-smi)
- Estimated first-audio (EOU → first sound) against convers's pipeline math

Prompts are voice-agent-shaped: short chitchat, factual Q&A, RAG-augmented
turn with persona context, Romanian, and a long-decode stress test —
mirroring real traffic shape rather than synthetic 1-token-prompts.

Quick start — Option E (llama-server, current default)
------------------------------------------------------
     scripts/start_llm_server.sh    # in one terminal; see RUN.md
     python scripts/bench_llm_endpoint.py

That uses the launcher's defaults (port 8080, --n-cpu-moe 48, the validated
GGUF path). Pass `--json /tmp/bench_E.json` to capture results for diffing
across hardware or after server-config changes.

Comparing against Option F (KTransformers) — historical only
------------------------------------------------------------
KTransformers was evaluated but NOT chosen for production (heavier install,
equivalent perf to Option E once `--n-cpu-moe` was available; see
project_moe_migration memory). The `--target-profile F` path is preserved
for any future re-evaluation; default is `E` because that's what's wired
to the real agent. To re-bench against KTransformers, point at its server:

     python scripts/bench_llm_endpoint.py \\
         --base-url http://127.0.0.1:10002/v1 \\
         --target-profile F

Pass criteria the script enforces
---------------------------------
Option E (default): TTFT_p50 < 1.5 s  AND  tok/s_p50 (long decode) >= 22  AND  GPU peak < 7 GB
Option F (legacy):  TTFT_p50 < 1.0 s  AND  tok/s_p50 (long decode) >= 30  AND  GPU peak < 7 GB

(< 7 GB peak leaves ~5 GB for XTTS+Whisper+CUDA on a 12 GB card; aligned
with AGENT_INTERNALS bug #394's pre-MoE-migration headroom rule —
superseded by --n-cpu-moe but still a useful sanity check.)

Pure stdlib — no external Python deps so it runs from a fresh checkout.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field


PROMPTS: list[dict] = [
    {
        "name": "short_chitchat",
        "messages": [
            {"role": "system", "content": "You are a friendly voice assistant. Reply in 1-2 sentences, max ~30 words."},
            {"role": "user", "content": "How's it going? Anything interesting on your end today?"},
        ],
        "max_tokens": 80,
    },
    {
        "name": "factual_qa",
        "messages": [
            {"role": "system", "content": "You are a friendly voice assistant. Reply in 2-3 short sentences."},
            {"role": "user", "content": "Quick — what's the difference between MoE and dense LLM architectures?"},
        ],
        "max_tokens": 120,
    },
    {
        "name": "rag_recall",
        "messages": [
            {"role": "system", "content": (
                "You are a voice assistant. The user's live words always take precedence over notes.\n"
                "## Background notes about the user (use only when directly relevant)\n"
                "- Lives in Bucharest. Software engineer focused on voice-AI infrastructure.\n"
                "- Has a 4-year-old daughter, Sophia. Often vents about morning chaos.\n"
                "- Recurring concern: keeping first-audio under 2 s on a 12 GB GPU.\n"
            )},
            {"role": "user", "content": "Got time to vent for a sec?"},
            {"role": "assistant", "content": "Always — what's up?"},
            {"role": "user", "content": "Sophia spilled juice all over my keyboard right before a deploy window."},
        ],
        "max_tokens": 150,
    },
    {
        "name": "romanian_short",
        "messages": [
            {"role": "system", "content": "Răspunde scurt și natural, în limba română (1-2 propoziții)."},
            {"role": "user", "content": "Care e diferența între un model MoE și unul dens?"},
        ],
        "max_tokens": 120,
    },
    {
        "name": "long_decode",
        "messages": [
            {"role": "system", "content": "You are a senior LLM systems engineer. Walk through your reasoning carefully."},
            {"role": "user", "content": (
                "Explain how MoE expert offloading via --n-cpu-moe works under the hood, "
                "and why it preserves output quality while shrinking GPU footprint. Be concrete."
            )},
        ],
        "max_tokens": 300,
    },
]


@dataclass
class TurnResult:
    name: str
    ttft_s: float
    decode_s: float
    decode_tokens: int
    tokens_per_s: float
    text_chars: int
    error: str = ""


@dataclass
class GpuRollup:
    peak_used_mib: int
    min_free_mib: int
    samples: int


def stream_completion(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    timeout: float = 180.0,
) -> TurnResult:
    """POST a streaming chat-completion. Measure TTFT and decode rate.

    Token count is approximated from char count (~4 chars/token) because
    streaming `usage` fields are unreliable across backends. The metric is
    self-consistent for relative comparisons between Options E and F.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.8,
    }
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t_start = time.perf_counter()
    ttft_s = -1.0
    pieces: list[str] = []

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or [{}]
                delta = choices[0].get("delta", {}) or {}
                content = delta.get("content")
                if content is None:
                    continue
                if ttft_s < 0:
                    ttft_s = time.perf_counter() - t_start
                pieces.append(content)
    except urllib.error.HTTPError as e:
        body_preview = ""
        try:
            body_preview = e.read(256).decode("utf-8", errors="replace")
        except Exception:
            pass
        return TurnResult("", -1, 0, 0, 0, 0, error=f"HTTP {e.code}: {body_preview.strip()}")
    except (urllib.error.URLError, TimeoutError) as e:
        return TurnResult("", -1, 0, 0, 0, 0, error=f"transport: {e}")

    if ttft_s < 0:
        return TurnResult("", -1, 0, 0, 0, 0, error="server returned 0 streamed deltas")

    total_s = time.perf_counter() - t_start
    text = "".join(pieces)
    decode_tokens = max(1, len(text) // 4)
    decode_s = max(1e-3, total_s - ttft_s)
    return TurnResult(
        name="",
        ttft_s=ttft_s,
        decode_s=decode_s,
        decode_tokens=decode_tokens,
        tokens_per_s=decode_tokens / decode_s,
        text_chars=len(text),
    )


def gpu_sampler(stop: threading.Event, samples: list[tuple[int, int]]) -> None:
    """Background thread: poll nvidia-smi every 100 ms while inference runs."""
    while not stop.is_set():
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                timeout=2,
            ).decode().strip()
            first_line = out.splitlines()[0]
            used_str, free_str = (x.strip() for x in first_line.split(",")[:2])
            samples.append((int(used_str), int(free_str)))
        except (FileNotFoundError, subprocess.CalledProcessError, ValueError, IndexError):
            return
        stop.wait(0.1)


def reachable(base_url: str) -> tuple[bool, str]:
    """Hit /models to confirm the server is up. Tolerates 4xx responses."""
    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            resp.read(1024)
        return True, ""
    except urllib.error.HTTPError as e:
        if 400 <= e.code < 500:
            return True, f"(non-fatal: /models returned {e.code})"
        return False, f"HTTP {e.code}"
    except urllib.error.URLError as e:
        return False, f"{e.reason}"
    except TimeoutError:
        return False, "timed out"


def fmt_row(r: TurnResult) -> str:
    if r.error:
        return f"  {r.name:18s}  ERROR: {r.error[:80]}"
    return (
        f"  {r.name:18s}  TTFT={r.ttft_s * 1000:6.0f} ms  "
        f"tok/s={r.tokens_per_s:5.1f}  "
        f"decode={r.decode_s * 1000:7.0f} ms  "
        f"~{r.decode_tokens:4d} tok  "
        f"{r.text_chars:4d} chars"
    )


def median_or_nan(xs: list[float]) -> float:
    return statistics.median(xs) if xs else math.nan


def main() -> int:
    p = argparse.ArgumentParser(
        description="Validate an OpenAI-compatible LLM endpoint against convers's latency budget.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="OpenAI-compatible base URL (default: llama-server on 8080; "
             "use http://127.0.0.1:10002/v1 if comparing against KTransformers)",
    )
    p.add_argument(
        "--model",
        default="qwen3-30b-a3b-instruct-2507",
        help="`model` field to send (most local servers ignore this; some demand it match)",
    )
    p.add_argument("--repeat", type=int, default=2,
                   help="Repeat each prompt N times for stability (default: 2)")
    p.add_argument("--warmup", type=int, default=1,
                   help="Warmup requests before timed runs (default: 1)")
    p.add_argument("--no-gpu-monitor", action="store_true",
                   help="Skip nvidia-smi sampling")
    p.add_argument("--json", help="Write raw + rolled-up results to this JSON path")
    p.add_argument(
        "--target-profile",
        choices=["E", "F"],
        default="E",
        help="Pass-criteria profile (E=llama-server, the convers production "
             "default; F=KTransformers, kept for historical comparison). "
             "Default: E.",
    )
    p.add_argument("--timeout", type=float, default=180.0,
                   help="Per-request timeout in seconds (default: 180; cold loads can take 2 min)")
    args = p.parse_args()

    print("=== convers LLM endpoint validation bench ===")
    print(f"endpoint:        {args.base_url}")
    print(f"model id:        {args.model}")
    print(f"target profile:  {args.target_profile}")
    print(f"repeat:          {args.repeat}    warmup: {args.warmup}    timeout: {args.timeout:.0f}s")
    print()

    ok, note = reachable(args.base_url)
    if not ok:
        print(f"Cannot reach {args.base_url} — {note}")
        print("Is the server running? See setup notes at the top of this file.")
        return 1
    if note:
        print(f"  {note}")

    print(f"warming up ({args.warmup} request{'s' if args.warmup != 1 else ''})...")
    warm_messages = [{"role": "user", "content": "Say 'ready' and nothing else."}]
    for i in range(args.warmup):
        r = stream_completion(args.base_url, args.model, warm_messages,
                              max_tokens=10, timeout=args.timeout)
        if r.error:
            print(f"warmup #{i + 1} failed: {r.error}")
            print("(cold model load can take 60-120 s — increase --timeout, or check server logs)")
            return 1
    print()

    gpu_samples: list[tuple[int, int]] = []
    stop_event = threading.Event()
    sampler_thread: threading.Thread | None = None
    if not args.no_gpu_monitor:
        sampler_thread = threading.Thread(
            target=gpu_sampler, args=(stop_event, gpu_samples), daemon=True
        )
        sampler_thread.start()

    all_results: list[TurnResult] = []

    try:
        for prompt in PROMPTS:
            print(f"--- {prompt['name']} (×{args.repeat}) ---")
            runs: list[TurnResult] = []
            for _ in range(args.repeat):
                r = stream_completion(
                    args.base_url, args.model,
                    prompt["messages"], prompt["max_tokens"],
                    timeout=args.timeout,
                )
                r.name = prompt["name"]
                print(fmt_row(r))
                if not r.error:
                    runs.append(r)
                    all_results.append(r)
            if runs:
                ttft_med = statistics.median(r.ttft_s for r in runs)
                tps_med = statistics.median(r.tokens_per_s for r in runs)
                print(f"  median:             TTFT={ttft_med * 1000:6.0f} ms   "
                      f"tok/s={tps_med:5.1f}")
            print()
    finally:
        if sampler_thread is not None:
            stop_event.set()
            sampler_thread.join(timeout=2)

    print("=" * 64)
    print("Summary (median across repeats)")
    print("=" * 64)
    by_name: dict[str, list[TurnResult]] = {}
    for r in all_results:
        by_name.setdefault(r.name, []).append(r)

    rollup: dict[str, dict[str, float | int]] = {}
    for name, runs in by_name.items():
        ttft = statistics.median(r.ttft_s for r in runs)
        tps = statistics.median(r.tokens_per_s for r in runs)
        rollup[name] = {"ttft_ms": int(ttft * 1000), "tokens_per_s": round(tps, 1)}
        print(f"  {name:18s}  TTFT_p50={int(ttft * 1000):6d} ms   "
              f"tok/s_p50={tps:5.1f}")

    gpu_rollup: GpuRollup | None = None
    if gpu_samples:
        peak_used = max(s[0] for s in gpu_samples)
        min_free = min(s[1] for s in gpu_samples)
        gpu_rollup = GpuRollup(peak_used, min_free, len(gpu_samples))
        print()
        print(f"  GPU peak used:   {peak_used:5d} MiB ({peak_used / 1024:5.2f} GB)")
        print(f"  GPU min free:    {min_free:5d} MiB ({min_free / 1024:5.2f} GB)")
        print(f"  GPU samples:     {len(gpu_samples)}")
    elif not args.no_gpu_monitor:
        print()
        print("  GPU monitoring: nvidia-smi unavailable, skipped")

    short_runs: list[TurnResult] = []
    for n in ("short_chitchat", "factual_qa"):
        short_runs += by_name.get(n, [])
    long_runs = by_name.get("long_decode", [])

    short_ttft_med_s = median_or_nan([r.ttft_s for r in short_runs])
    long_tps_med = median_or_nan([r.tokens_per_s for r in long_runs])

    if args.target_profile == "F":
        ttft_budget_s = 1.0
        tps_target = 30.0
    else:
        ttft_budget_s = 1.5
        tps_target = 22.0

    print()
    print(f"--- Pass criteria for Option {args.target_profile} ---")
    crit_ttft = (not math.isnan(short_ttft_med_s)) and short_ttft_med_s < ttft_budget_s
    crit_tps = (not math.isnan(long_tps_med)) and long_tps_med >= tps_target
    crit_vram = (gpu_rollup.peak_used_mib < 7000) if gpu_rollup else None

    def mark(ok: bool | None) -> str:
        if ok is None:
            return "skip"
        return "PASS" if ok else "FAIL"

    print(f"  TTFT_p50 short < {ttft_budget_s:.1f}s        "
          f"[{mark(crit_ttft)}]  ({short_ttft_med_s * 1000:.0f} ms)"
          if not math.isnan(short_ttft_med_s) else
          f"  TTFT_p50 short < {ttft_budget_s:.1f}s        [FAIL]  (no successful short runs)")
    print(f"  tok/s_p50 long decode >= {tps_target:.0f}   "
          f"[{mark(crit_tps)}]  ({long_tps_med:.1f})"
          if not math.isnan(long_tps_med) else
          f"  tok/s_p50 long decode >= {tps_target:.0f}   [FAIL]  (no successful long runs)")
    if crit_vram is not None and gpu_rollup is not None:
        print(f"  GPU peak < 7 GB (room for XTTS) [{mark(crit_vram)}]  "
              f"({gpu_rollup.peak_used_mib / 1024:.2f} GB)")

    expected_first_audio_s = (
        0.20  # EOU detection
        + 0.45  # STT (distil-medium.en, 2 s utterance)
        + (short_ttft_med_s if not math.isnan(short_ttft_med_s) else 1.0)
        + (12 / long_tps_med if (not math.isnan(long_tps_med) and long_tps_med > 0) else 0.6)  # ~12-token sentence buffer
        + 0.70  # XTTS first chunk
        # FRESH_HEAD_MS overlaps with browser scheduling, not added to wall time
    )
    print()
    print(f"  Estimated first-audio (EOU -> first sound): "
          f"{expected_first_audio_s:.2f} s   "
          f"({'within' if expected_first_audio_s < 2.0 else 'OVER'} 2.0 s budget)")

    if args.json:
        out = {
            "endpoint": args.base_url,
            "model": args.model,
            "target_profile": args.target_profile,
            "rollup": rollup,
            "gpu": asdict(gpu_rollup) if gpu_rollup else None,
            "verdict": {
                "ttft_short_p50_s": short_ttft_med_s if not math.isnan(short_ttft_med_s) else None,
                "tps_long_p50": long_tps_med if not math.isnan(long_tps_med) else None,
                "estimated_first_audio_s": expected_first_audio_s,
                "criteria": {
                    "ttft_short_under_budget": crit_ttft,
                    "tps_long_meets_target": crit_tps,
                    "vram_under_7gb": crit_vram,
                },
            },
            "raw": [asdict(r) for r in all_results],
        }
        try:
            with open(args.json, "w") as f:
                json.dump(out, f, indent=2)
            print(f"\nresults written to {args.json}")
        except OSError as e:
            print(f"\ncould not write {args.json}: {e}")

    all_pass = crit_ttft and crit_tps and (crit_vram is not False)
    print()
    if all_pass:
        print(f"Hardware passes Option {args.target_profile} criteria — proceed with implementation.")
        return 0

    print(f"Some criteria not met for Option {args.target_profile}.")
    if args.target_profile == "F":
        print("  - Try `--target-profile E` against llama-server first to isolate "
              "whether the LLM choice or the engine is the bottleneck.")
        print("  - Or tune KTransformers: increase --cpu_infer (more CPU threads), "
              "drop quant to Q3_K_M, or reduce --total_context.")
    else:
        print("  - Try a heavier `--n-cpu-moe` value (more layers' experts on CPU).")
        print("  - Or drop quant to IQ3_M to free more VRAM and lower CPU bandwidth pressure.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
