"""End-of-session reflection handlers.

Five handlers run in series after the user disconnects:

  1. ``_write_session_journal``        — markdown journal (Layer-independent)
  2. ``_update_agent_beliefs``         — Layer 2 (agent's opinions)
  3. ``_update_relationship_memo``     — Layer 4 (shared conventions)
  4. ``_update_user_profile``          — Layer 3 (durable user facts)
  5. ``_consolidate_persona``          — periodic merge / dedup pass

Each handler is gated on its own ``enabled`` flag, schema-validates
its LLM output, and atomically replaces the target file via
``tmp.replace(path)``. Failure → previous file untouched; never
overwrite with garbage.

Latency note: reflections run **after** ``_free_vram_for_reflections``
tears down TTS+STT and prewarms the LLM at full GPU residency.
The user is gone; no live latency impact. Per-handler timeout is
``_SESSION_HANDLER_TIMEOUT_S`` and a shared ``_SESSION_END_BUDGET_S``
cap protects against any single handler running away.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from voice_agent import events as events_bus
from voice_agent.contracts.types import Message


def _summarize_reflection_diff(
    prev: Optional[Any], curr: Any
) -> Dict[str, Any]:
    """Return a small structured diff for ``reflection.write`` events.

    Captures the shape of the change without the content, so the event
    payload stays compact in the JSONL log. For each top-level list in
    the file (e.g. ``opinions`` in agent_beliefs.json, ``concerns`` in
    profile.json) we report the entry count before and after; we also
    report the JSON-text size delta so a small in-place edit is
    distinguishable from a full rewrite.

    Schema:
      ``created`` (bool) — True if no prior file existed.
      ``size_chars_delta`` (int) — len(json(curr)) - len(json(prev)).
      ``<key>_before`` / ``<key>_after`` (int) — for each top-level
        list-typed key in either dict.

    Why a static helper: the body is pure JSON inspection with no
    instance state — easier to test in isolation, and stays valid if a
    future caller writes JSON without going through the mixin.
    """

    diff: Dict[str, Any] = {}
    curr_size = len(json.dumps(curr, ensure_ascii=False, sort_keys=True))

    if prev is None:
        diff["created"] = True
        diff["size_chars_delta"] = curr_size
        if isinstance(curr, dict):
            for key, value in curr.items():
                if isinstance(value, list):
                    diff[f"{key}_after"] = len(value)
                    diff[f"{key}_before"] = 0
        return diff

    prev_size = len(json.dumps(prev, ensure_ascii=False, sort_keys=True))
    diff["size_chars_delta"] = curr_size - prev_size

    if isinstance(prev, dict) and isinstance(curr, dict):
        list_keys = {
            key for key, value in prev.items() if isinstance(value, list)
        } | {
            key for key, value in curr.items() if isinstance(value, list)
        }
        for key in sorted(list_keys):
            pv = prev.get(key)
            cv = curr.get(key)
            diff[f"{key}_before"] = len(pv) if isinstance(pv, list) else 0
            diff[f"{key}_after"] = len(cv) if isinstance(cv, list) else 0

    return diff

LOGGER = logging.getLogger(__name__)


class ReflectionsMixin:
    """End-of-session reflection writers + supporting helpers."""

    # Per-handler ceiling — used as the per-call timeout AND clipped by
    # the remaining session-end budget so a flaky handler can't burn
    # the whole budget on its own. Sized for a reflection generating up
    # to ``_REFLECTION_MAX_TOKENS=2000`` tokens at ~20 tok/s (Qwen2.5-14B
    # Q3_K_M with ~13 CPU-offload layers), worst case ~100s. 90s lets
    # most handlers finish; the few that don't get cancelled cleanly
    # rather than blocking session teardown indefinitely.
    _SESSION_HANDLER_TIMEOUT_S = 90.0
    # Total budget shared across all 5 session-end handlers. 5 × 90s =
    # 450s = 7.5 min worst case AFTER the user disconnects (no live UX
    # cost). Without enough budget the trailing handlers get skipped —
    # specifically the user_profile / consolidation pair were dropping
    # under the old 60s budget once a single reflection ran long. This
    # is the same per-handler-clipping pattern as before, just sized
    # for the slower LLM after the GPU-residency cap.
    _SESSION_END_BUDGET_S = 450.0
    # Per-call output cap for reflection handlers (journal, profile,
    # beliefs, memo). Voice replies are capped at 150 tokens by the
    # global ``num_predict`` so the persona's "1-3 sentences" rule
    # holds, but JSON reflections need much more headroom — at 150 the
    # model truncates mid-string and the JSON parser fails (symptom:
    # "Unterminated string starting at line N"). 2000 tokens fits a
    # full memo/beliefs/profile JSON for the configured max_entries
    # values (30 / 40 / ~50-line profile) without risking running into
    # the ``num_ctx`` ceiling.
    _REFLECTION_MAX_TOKENS = 2000
    # Consolidation rewrites two files at once (beliefs + memo), so it
    # needs more output room. Stays under ``num_ctx`` minus the
    # consolidation prompt, which carries both existing files.
    _CONSOLIDATION_MAX_TOKENS = 3000
    # Self-critique pass on JSON reflections. Optional second LLM call
    # AFTER the draft validates and BEFORE write. Catches §12 scar
    # patterns (profile-as-ground-truth, beliefs poetry) by asking the
    # same model "what here is unsupported by the transcript?" and
    # rewriting. Off by default — adds ~5-10 s per reflection at
    # session-end (NOT live path). Enable with
    # ``agent.reflection_self_critique: true`` in models.json.
    _CRITIQUE_MAX_TOKENS = 2000
    # Confidence floor below which the reflection is discarded entirely.
    # `min_prob < this` means the model's least-confident token was on
    # uncertain ground (~30% probability). Persisting beliefs/profile
    # entries from such a draft is high-noise. Logged at WARNING so the
    # operator can correlate with snapshot diff drift.
    _REFLECTION_CONFIDENCE_SKIP_FLOOR = 0.20
    # Confidence floor below which the critic auto-runs even when the
    # ``agent.reflection_self_critique`` flag is off. The model produced
    # a structurally-valid draft but with low confidence overall — let
    # the critic apply its evidence-grounded filter as a safety net.
    _REFLECTION_CONFIDENCE_FORCE_CRITIC_FLOOR = 0.45

    async def _run_session_end_handler(
        self,
        handler: Callable[[], Awaitable[None]],
        *,
        deadline: float,
    ) -> None:
        """Run a session-end handler with a deadline-clipped timeout.

        ``deadline`` is a ``time.monotonic()`` future timestamp; the
        per-handler timeout is the smaller of ``_SESSION_HANDLER_TIMEOUT_S``
        and the remaining budget. ``asyncio.wait_for`` cancels an
        over-time handler so its in-flight ``httpx`` call doesn't leak
        into provider teardown.
        """

        name = getattr(handler, "__name__", repr(handler))
        remaining = max(0.0, deadline - time.monotonic())
        timeout = min(self._SESSION_HANDLER_TIMEOUT_S, remaining)
        if timeout <= 0:
            LOGGER.warning(
                "session-end budget exhausted before %s; skipping", name,
            )
            return
        try:
            await asyncio.wait_for(handler(), timeout=timeout)
        except asyncio.TimeoutError:
            LOGGER.warning(
                "session-end handler %s timed out after %.1fs", name, timeout,
            )
        except Exception:
            LOGGER.debug(
                "session-end handler %s failed", name, exc_info=True
            )

    async def _gather_session_transcript(
        self, budget_chars: int
    ) -> Tuple[List[Message], int]:
        """Pull the session transcript and count user turns.

        ``memory_store`` is the live durable store (in_memory or sqlite)
        and is the primary source. The working-memory fallback exists for
        the narrow case where the store has not been loaded yet (e.g.
        unit tests that exercise a handler directly without ``run()``).

        Returned messages exclude the synthetic system prompt — the
        reflection prompts add their own.
        """

        messages: List[Message] = []
        if self.memory_store is not None:
            try:
                messages = list(await self.memory_store.recent(budget_chars))
            except Exception:
                LOGGER.debug(
                    "memory_store.recent() failed during transcript gather",
                    exc_info=True,
                )
                messages = []
        if not messages:
            messages = [
                Message(role=msg.role, content=msg.content)
                for msg in self.memory.messages
                if msg.role != "system"
            ]
        user_turns = sum(1 for m in messages if m.role == "user")
        return messages, user_turns

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        """LLMs sometimes wrap JSON output in ``` fences despite instructions."""

        stripped = text.strip()
        if not stripped.startswith("```"):
            return stripped
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()

    async def _write_session_journal(self) -> None:
        """Append a dated journal entry summarizing the just-finished session."""

        if not self._journal_enabled():
            return
        if self.llm is None:
            return

        cfg = self.model_config.journal
        transcript, user_turns = await self._gather_session_transcript(
            cfg.transcript_budget_tokens
        )
        if user_turns == 0:
            return

        ended_at = datetime.now(timezone.utc)
        session_id = ended_at.strftime("%Y%m%dT%H%M%SZ")

        system_prompt = (
            "You just finished a voice conversation with the user. "
            "Write a journal entry from the agent's first-person perspective. "
            "Output exactly three markdown sections, in this order:\n"
            "  ## Insight  — one or two non-obvious takeaways from the conversation.\n"
            "  ## Review   — your honest assessment of how the conversation went: "
            "what worked, what didn't, where you got stuck or surprised.\n"
            "  ## Opinion  — your personal stance on what was discussed; take a side.\n"
            "Be specific. Do not summarize the conversation turn by turn."
        )
        messages = [Message(role="system", content=system_prompt), *transcript]

        try:
            completion = await self.llm.complete(
                messages, tools=None, max_tokens=self._REFLECTION_MAX_TOKENS
            )
        except Exception:
            LOGGER.debug("journal LLM call failed", exc_info=True)
            return
        # Some providers (e.g. ollama.py) signal failure by returning a
        # canned apology string with finish_reason="error" rather than
        # raising. Treat that as a skip — never persist it as a reflection.
        if completion.finish_reason == "error":
            LOGGER.debug("journal skipped: llm reported finish_reason=error")
            return
        body = (completion.text or "").strip()
        if not body:
            return

        journal_dir = self._resolve_journal_dir()
        date_dir = journal_dir / ended_at.strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)
        file_path = date_dir / f"session-{session_id}.md"

        llm_model = getattr(self.llm, "name", "unknown")
        started_iso = self._session_started_at.strftime("%Y-%m-%dT%H:%M:%SZ")
        ended_iso = ended_at.strftime("%Y-%m-%dT%H:%M:%SZ")
        turn_count = sum(1 for m in transcript if m.role in ("user", "assistant"))

        # Scan the transcript for web_search tool calls so the journal
        # frontmatter exposes search activity at a glance — useful for
        # auditing hallucination cases ("the agent claimed X — did it
        # actually search, or invent it?") without grepping the body.
        ws_summary = self._summarize_web_search_calls(transcript)
        ws_lines = ""
        if ws_summary["calls"]:
            # Quote each query with json.dumps rather than Python's
            # repr() — JSON inline-list output is always a valid YAML
            # flow sequence (double-quoted, round-trip safe). repr()
            # would break YAML on queries containing both kinds of
            # quotes (e.g., ``can't say "no"``) or backslashes.
            shown = ws_summary["unique_queries"][:5]
            queries_str = ", ".join(json.dumps(q, ensure_ascii=False) for q in shown)
            if len(ws_summary["unique_queries"]) > 5:
                queries_str += ', "…"'
            ws_lines = (
                f"web_search_calls:    {ws_summary['calls']}\n"
                f"web_search_unique:   {len(ws_summary['unique_queries'])}\n"
                f"web_search_reddit:   {ws_summary['reddit_total']}\n"
                f"web_search_web:      {ws_summary['web_total']}\n"
                f"web_search_queries:  [{queries_str}]\n"
            )

        frontmatter = (
            "---\n"
            f"session_id: {session_id}\n"
            f"started_at: {started_iso}\n"
            f"ended_at:   {ended_iso}\n"
            f"turn_count: {turn_count}\n"
            f"llm_model:  {llm_model}\n"
            f"{ws_lines}"
            "---\n\n"
        )
        file_path.write_text(frontmatter + body + "\n", encoding="utf-8")
        LOGGER.info("📓 wrote session journal → %s", file_path)

    @staticmethod
    def _summarize_web_search_calls(transcript: List[Message]) -> Dict[str, Any]:
        """Extract aggregate stats about web_search tool calls in a transcript.

        Tool messages have the wire format produced by
        ``PromptMixin._serialize_tool_result``:
        ``[tool:web_search id=...] {json_payload}``. The payload exposes
        the per-bucket result counts and the original query, so we can
        report calls/unique_queries/source_distribution without storing
        anything else.

        Robust to malformed payloads — a single bad row doesn't skip
        the rest. Pure (no I/O); usable in tests.
        """

        calls = 0
        reddit_total = 0
        web_total = 0
        unique_queries: List[str] = []
        seen_queries: set = set()

        for msg in transcript:
            if msg.role != "tool":
                continue
            content = (msg.content or "").strip()
            if not content.startswith("[tool:web_search"):
                continue
            calls += 1
            # Locate the JSON payload after the closing bracket of the
            # tool header. Header form: ``[tool:web_search id=...] ...``.
            close = content.find("]")
            if close < 0:
                continue
            payload_str = content[close + 1 :].strip()
            try:
                payload = json.loads(payload_str)
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            reddit_total += len(payload.get("reddit") or [])
            web_total += len(payload.get("web") or [])
            query = payload.get("query")
            if isinstance(query, str) and query and query not in seen_queries:
                seen_queries.add(query)
                unique_queries.append(query)

        return {
            "calls": calls,
            "unique_queries": unique_queries,
            "reddit_total": reddit_total,
            "web_total": web_total,
        }

    # --- Spec-driven JSON reflection runner ----------------------------
    #
    # The three JSON-output handlers (profile / beliefs / memo) used to
    # be five near-clones of the same nine-step scaffold (gate → gather
    # transcript → read current → build messages → LLM → finish_reason
    # → strip fences → json.loads → isinstance → optional post-filter →
    # atomic write). Drift had already started — two of three wrote
    # inline instead of going through ``_atomic_write_json``.
    #
    # ``_run_reflection`` is the single scaffold; each handler now
    # supplies just its enabled-check, ``build_messages`` closure, and
    # post-filter (if any). Net code drop: ~250 lines. Behaviour is
    # preserved end-to-end; the existing reflection tests pass without
    # changes.

    async def _run_reflection(
        self,
        *,
        name: str,
        cfg: Any,
        enabled: bool,
        path: Path,
        build_messages: Callable[[str, str], Tuple[str, str]],
        success_emoji: str,
        post_filter: Optional[Callable[[Dict[str, Any], str], Tuple[Dict[str, Any], int]]] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        """Run one JSON-output reflection handler under the standard scaffold.

        Caller supplies ``build_messages`` as a closure that takes
        ``(current_text, transcript_text)`` and returns ``(system_prompt,
        user_payload)`` — that's the only handler-specific input. The
        runner owns transcript gathering, current-file read, LLM call,
        finish_reason / fences / parse / type checks, optional post-
        filter, and atomic write. Failure modes log + return (the
        previous file is preserved untouched).

        ``post_filter`` is called with ``(parsed_dict, transcript_text)``
        so handlers like beliefs can validate that quoted evidence
        actually appears in the transcript.
        """

        if not enabled or self.llm is None:
            return

        transcript, user_turns = await self._gather_session_transcript(
            cfg.transcript_budget_tokens
        )
        if user_turns == 0:
            return

        current_text = self._read_current_json_or_empty(path)
        transcript_text = "\n".join(f"{m.role}: {m.content}" for m in transcript)

        system_prompt, user_payload = build_messages(current_text, transcript_text)
        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_payload),
        ]

        tokens = max_tokens if max_tokens is not None else self._REFLECTION_MAX_TOKENS

        try:
            completion = await self.llm.complete(
                messages, tools=None, max_tokens=tokens
            )
        except Exception:
            LOGGER.debug("%s LLM call failed", name, exc_info=True)
            return
        if completion.finish_reason == "error":
            LOGGER.debug("%s skipped: llm reported finish_reason=error", name)
            return
        new_text = self._strip_code_fences(completion.text or "")
        if not new_text:
            return

        try:
            parsed = json.loads(new_text)
        except json.JSONDecodeError as exc:
            LOGGER.warning(
                "%s reflection produced invalid JSON, keeping previous (%s)",
                name, exc,
            )
            return
        if not isinstance(parsed, dict):
            LOGGER.warning(
                "%s reflection produced non-object (%s), keeping previous",
                name, type(parsed).__name__,
            )
            return

        # Confidence-driven gates. ``self.llm.last_confidence`` is set
        # by openai_compat after the most-recent ``complete()`` call;
        # may be None when logprobs weren't requested or the server
        # didn't return them — in that case both gates pass through.
        # Snapshot into a local IMMEDIATELY: the critic's own
        # ``complete()`` call below would otherwise overwrite the
        # attribute, and subsequent reflections in the same session-
        # end batch would read the critic's confidence instead of
        # their own draft's.
        confidence = getattr(self.llm, "last_confidence", None)
        if isinstance(confidence, dict):
            confidence = dict(confidence)  # decouple from provider state
        force_critic = False
        if isinstance(confidence, dict):
            min_prob = float(confidence.get("min_prob") or 1.0)
            if min_prob < self._REFLECTION_CONFIDENCE_SKIP_FLOOR:
                # Discard the draft entirely — the model was on
                # uncertain ground for at least one token. Persisting
                # this would be high-noise.
                LOGGER.warning(
                    "%s reflection: SKIPPED — min_prob=%.3f below floor "
                    "(%.2f). Confidence: %s",
                    name, min_prob,
                    self._REFLECTION_CONFIDENCE_SKIP_FLOOR, confidence,
                )
                try:
                    events_bus.emit(
                        "server", "reflection.skipped_low_confidence",
                        file=path.name, **confidence,
                    )
                except Exception:  # pragma: no cover
                    pass
                return
            if min_prob < self._REFLECTION_CONFIDENCE_FORCE_CRITIC_FLOOR:
                # Force the critic to run as a safety net even if the
                # ``agent.reflection_self_critique`` flag is off.
                force_critic = True
                LOGGER.info(
                    "%s reflection: forcing critic — min_prob=%.3f below "
                    "force-critic floor (%.2f)",
                    name, min_prob,
                    self._REFLECTION_CONFIDENCE_FORCE_CRITIC_FLOOR,
                )

        if post_filter is not None:
            try:
                filtered, dropped = post_filter(parsed, transcript_text)
                parsed = filtered
            except Exception:
                LOGGER.debug(
                    "%s post-filter failed, keeping unfiltered output",
                    name, exc_info=True,
                )
                dropped = 0
            if dropped:
                LOGGER.info(
                    "%s reflection: dropped %d entries via post-filter",
                    name, dropped,
                )

        # Optional self-critique pass. Catches §12 scar patterns
        # (profile-as-ground-truth, beliefs poetry, single-session
        # over-claims) by asking the same model to remove anything
        # unsupported by the transcript. Disabled by default; enable
        # via ``agent.reflection_self_critique: true``. ``force_critic``
        # short-circuits the flag when the draft's confidence is low
        # enough to warrant a safety pass even on opt-out deployments.
        if self._reflection_self_critique_enabled() or force_critic:
            draft = parsed
            critiqued = await self._critique_reflection_payload(
                name=name,
                parsed=parsed,
                transcript_text=transcript_text,
            )
            if critiqued is not None:
                parsed = critiqued
                # Re-run post-filter on the critiqued payload so any
                # stoplist / quote-evidence rules still apply.
                if post_filter is not None:
                    try:
                        parsed, _ = post_filter(parsed, transcript_text)
                    except Exception:
                        LOGGER.debug(
                            "%s post-filter failed on critiqued payload",
                            name, exc_info=True,
                        )
                # Audit signal: only emit when the critic actually
                # changed something AND include diff stats so the
                # operator can post-hoc evaluate critic harshness
                # without grepping snapshot directories.
                if parsed != draft:
                    try:
                        draft_size = len(
                            json.dumps(draft, ensure_ascii=False, sort_keys=True)
                        )
                        critiqued_size = len(
                            json.dumps(parsed, ensure_ascii=False, sort_keys=True)
                        )
                        keys_removed = sorted(
                            set(draft.keys()) - set(parsed.keys())
                        )
                        events_bus.emit(
                            "server", "reflection.self_critique_applied",
                            file=path.name,
                            draft_size=draft_size,
                            critiqued_size=critiqued_size,
                            size_delta=critiqued_size - draft_size,
                            keys_removed=keys_removed,
                        )
                    except Exception:  # pragma: no cover
                        pass

        self._atomic_write_json(path, parsed)
        LOGGER.info("%s updated %s → %s", success_emoji, name, path)

    def _reflection_self_critique_enabled(self) -> bool:
        """Read the ``agent.reflection_self_critique`` flag from config.

        Defaults to False — the critic adds ~5-10 s per reflection at
        session-end and shouldn't fire on a stack that hasn't tuned the
        critic prompt for its persona. Operators flip this on after
        landing the feature and verifying critic output looks sane.
        """

        settings = getattr(self, "_agent_settings", None) or {}
        return bool(settings.get("reflection_self_critique", False))

    async def _critique_reflection_payload(
        self,
        *,
        name: str,
        parsed: Dict[str, Any],
        transcript_text: str,
    ) -> Optional[Dict[str, Any]]:
        """Run a one-pass self-critique on a draft JSON reflection.

        Returns the critiqued payload (same JSON shape, possibly
        modified) on success, or ``None`` if the critic itself failed
        (parse error, finish_reason=error, LLM call failed, etc.) — in
        which case the caller falls back to the un-critiqued draft, so
        a critic failure is strictly a no-op rather than a regression.

        Catches the §12 scars: profile-as-ground-truth, beliefs poetry,
        single-session over-claims. The schema-level ``quote`` field on
        beliefs is already machine-checked by ``_filter_belief_payload``;
        this critic catches the same family of failures on schema fields
        that don't have machine-checkable evidence (e.g.
        ``profile.recurring_concerns``).
        """

        if self.llm is None:
            return None

        system_prompt = (
            f"You are reviewing a draft {name} JSON for unsupported "
            "claims, projection, or overreach from a single conversation.\n\n"
            "Below is the draft (between BEGIN/END DRAFT markers) "
            "followed by the source transcript (between BEGIN/END "
            "TRANSCRIPT markers).\n\n"
            "RULES — apply mechanically:\n"
            "1. Remove any field whose value cannot be traced to "
            "specific user words in the transcript. 'I think the user "
            "feels X' is not enough; the user must have said something "
            "supporting X.\n"
            "2. Sparse output is correct. Empty arrays/objects beat "
            "invented entries.\n"
            "3. Preserve the existing JSON shape — same top-level keys, "
            "same nested array/object types. Only modify VALUES, not "
            "STRUCTURE.\n"
            "4. If the draft is already correctly grounded, output it "
            "unchanged.\n\n"
            "Output ONLY the corrected JSON object. No prose. No "
            "markdown fences."
        )
        user_payload = (
            f"BEGIN DRAFT {name}\n"
            f"{json.dumps(parsed, ensure_ascii=False, indent=2)}\n"
            f"END DRAFT {name}\n\n"
            f"BEGIN TRANSCRIPT\n"
            f"{transcript_text}\n"
            f"END TRANSCRIPT"
        )
        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_payload),
        ]

        try:
            completion = await self.llm.complete(
                messages, tools=None, max_tokens=self._CRITIQUE_MAX_TOKENS,
            )
        except Exception:
            LOGGER.debug("%s critic LLM call failed", name, exc_info=True)
            return None
        # Treat both ``error`` and ``length`` as critic failures. Length
        # truncation is a realistic risk because the critic's prompt is
        # bigger than the draft handler's (it carries the draft AND
        # transcript), so the critic can run out of output budget on
        # long sessions and hand back half-written JSON. WARNING-level
        # because silent truncation is exactly the failure the critic
        # is trying to catch — operator should know.
        if completion.finish_reason == "length":
            LOGGER.warning(
                "%s critic truncated at max_tokens (%d) — using draft. "
                "Bump _CRITIQUE_MAX_TOKENS or shorten transcript_budget.",
                name, self._CRITIQUE_MAX_TOKENS,
            )
            return None
        if completion.finish_reason == "error":
            LOGGER.debug("%s critic finish_reason=error; using draft", name)
            return None
        new_text = self._strip_code_fences(completion.text or "")
        if not new_text:
            return None
        try:
            critiqued = json.loads(new_text)
        except json.JSONDecodeError:
            LOGGER.debug(
                "%s critic produced invalid JSON; using draft", name
            )
            return None
        if not isinstance(critiqued, dict):
            return None
        # Schema guard: the critic was instructed to "preserve JSON
        # shape; only modify VALUES, not STRUCTURE." Free-form LLMs
        # sometimes wrap (`{"output": {...}}`) or invent top-level keys
        # anyway. Reject any critiqued payload whose top-level keys are
        # NOT a subset of the draft's keys — better to fall back to
        # the un-critiqued draft than write a structurally-different
        # file the rest of the codebase doesn't expect.
        if not set(critiqued.keys()).issubset(set(parsed.keys())):
            LOGGER.warning(
                "%s critic invented top-level keys (%s); using draft",
                name,
                sorted(set(critiqued.keys()) - set(parsed.keys())),
            )
            return None
        return critiqued

    async def _update_user_profile(self) -> None:
        """Refresh the long-term user profile based on the just-finished session.

        The reflection asks the LLM to merge new durable facts into the
        existing profile JSON. Output is validated (must parse as a JSON
        object) before atomically replacing the file — a malformed
        reflection leaves the previous profile untouched.
        """

        cfg = self.model_config.profile

        def build_messages(current_text: str, transcript_text: str) -> Tuple[str, str]:
            system_prompt = (
                "You maintain a long-term JSON profile of the user across many "
                "conversations. Below is the current profile (may be empty) "
                "followed by today's conversation. Output a NEW, COMPLETE profile "
                "JSON.\n\n"
                "RULES — read carefully, this is the part that goes wrong "
                "most often:\n"
                "1. **Only record what the user EXPLICITLY stated about "
                "themselves.** A profile entry must be traceable to a "
                "specific user turn that says it as a durable fact about "
                "them — not your inference, not a topic that came up once, "
                "not a vibe you got from their tone. If you can't quote the "
                "line, DON'T add it.\n"
                "2. **Empty objects/arrays are correct when there's nothing "
                "to record.** A profile that says `\"recurring_concerns\": []` "
                "is far better than one that invents a concern from a single "
                "passing remark. Sparse profiles are good profiles.\n"
                "3. **Don't infer 'preferences' or 'communication style' "
                "from tone or topic choice.** If the user talked about video "
                "games once, that's NOT `topics_of_interest: [\"video games\"]` "
                "— that's just one thing they brought up. Wait for the user "
                "to explicitly say \"I really care about X\" or to repeatedly "
                "anchor on it.\n"
                "4. **Contradiction handling:** if anything the user said "
                "today directly contradicts an entry in the current profile "
                "(e.g. they state a preference, identity, fact, or feeling "
                "that conflicts with what's recorded), REMOVE or CORRECT "
                "that entry. The user's words today take precedence over "
                "older entries. Absence of evidence isn't contradiction — "
                "only act on explicit user statements that conflict.\n"
                "5. **Drop stale entries** that no longer match the user's "
                "behavior across recent sessions.\n\n"
                "FORMAT: keep it tight — under 50 lines. Suggested top-level "
                "keys: preferences, communication_style, recurring_concerns. "
                "Each key is OPTIONAL — omit any key you have no evidence "
                "for; don't invent content to fill it. Output VALID JSON "
                "only, no commentary, no code fences."
            )
            user_payload = (
                f"# Current profile\n{current_text or '{}'}\n\n"
                f"# Today's conversation\n{transcript_text}"
            )
            return system_prompt, user_payload

        await self._run_reflection(
            name="profile",
            cfg=cfg,
            enabled=self._profile_enabled(),
            path=self._resolve_profile_path(),
            build_messages=build_messages,
            success_emoji="👤",
        )

    async def _update_agent_beliefs(self) -> None:
        """Refresh the agent's own beliefs file based on this session.

        Layer 2 of the persona model. **Focus is on personality, taste,
        opinions, and conversational style — explicitly NOT on coding
        tips or technical advice.** The point is to feel like a person
        learning and refining themselves, not a tutorial assistant
        accruing best practices.

        Each opinion must include a ``quote`` field — a literal substring
        of the transcript that triggered the opinion — and the post-filter
        drops opinions whose quote isn't actually in the transcript. This
        is the strongest single guard against confabulated personality
        content (the agent forming beliefs from "vibes" that aren't
        traceable to anything the user actually said).

        Belief drift is intentional: each pass can revise or drop old
        opinions when the agent has changed its mind. Periodic
        consolidation (see ``_consolidate_persona``) merges duplicates
        and resolves contradictions.
        """

        cfg = getattr(self.model_config, "agent_beliefs", None)
        if cfg is None:
            return

        def build_messages(current_text: str, transcript_text: str) -> Tuple[str, str]:
            # First-person framing — the journal-entry pattern works much
            # better than "you are maintaining a JSON file" for getting
            # genuine self-reflection out of an 8B model. Positive
            # structural constraints (mood enum, topic prefix) replace the
            # negative "DO NOT include tech advice" instruction, which
            # leaks heavily on developer transcripts.
            valid_topic_prefixes = (
                "taste", "register", "ethics", "people", "the world",
                "humor", "what i find interesting", "what i find annoying",
            )
            valid_moods = (
                "amused", "annoyed", "wistful", "curious", "impatient",
                "warmed", "skeptical", "delighted",
            )

            # Only inject the search-evidence rubric when there's actually
            # tool-call content in the transcript. Otherwise the prompt
            # describes a JSON field (``considered_but_rejected``) that
            # smaller LLMs will hallucinate entries for just to satisfy the
            # schema. The marker comes from ``_serialize_tool_result`` —
            # tool messages always start with ``[tool:``.
            had_tool_call = "[tool:" in transcript_text
            rubric_block = ""
            rejected_schema_line = ""
            if had_tool_call:
                rubric_block = (
                    "If the transcript contains tool-call results from web_search "
                    "(messages with role='tool', content starting with "
                    "'[tool:web_search ...]'), treat those as **evidence you "
                    "encountered**, not beliefs you must adopt. Searching is not "
                    "the same as believing. For each potential new opinion that "
                    "would come from a search result, apply this three-step rubric "
                    "before writing it down:\n"
                    "  1. Evidence quality. Reddit results are community opinion "
                    "(weak); news/Wikipedia/docs are moderate; primary sources or "
                    "convergent agreement are strong. A single Reddit thread is "
                    "rarely enough on its own.\n"
                    "  2. Coherence. Does this contradict an opinion you already "
                    "hold in the current beliefs file? If yes, ask which side has "
                    "better evidence — don't flip lightly, but don't cling either.\n"
                    "  3. Endorsement. Would you defend this position if "
                    "challenged in the next conversation? If you wouldn't, it's "
                    "not a belief you've actually formed.\n\n"
                    "Only opinions that pass all three checks become 'opinions'. "
                    "Plausible candidates that didn't pass go into "
                    "'considered_but_rejected' — that field is for transparency "
                    "about what you weighed, not a pile of leftover claims to "
                    "promote later.\n\n"
                )
                rejected_schema_line = (
                    ',\n  "considered_but_rejected": [{"candidate": str, "reason": str}]'
                )

            system_prompt = (
                "Pause for a moment. The conversation is over and the person "
                "you were talking to is gone. Reflect on yourself — not them.\n\n"
                "What stuck with you from this exchange? What did you find "
                "yourself agreeing or disagreeing with? Did you notice anything "
                "about your own register, your own taste, the things you "
                "gravitate toward or away from? Was there a moment where you "
                "took a clear position?\n\n"
                f"{rubric_block}"
                "Now translate that reflection into JSON for your own notes. "
                "Each opinion you record must:\n"
                f"  - have a 'topic' that begins with one of: "
                f"{', '.join(repr(p) for p in valid_topic_prefixes)}\n"
                f"  - have a 'mood' chosen from: "
                f"{', '.join(repr(m) for m in valid_moods)}\n"
                "  - have a 'quote': a SHORT, LITERAL substring of the "
                "transcript that triggered this opinion (4-30 words; it "
                "must appear character-for-character in the conversation "
                "below). If you can't find a literal quote, the opinion "
                "isn't formed from evidence — drop it. Quotes are the "
                "single strongest guard against forming opinions from "
                "vibes you imagined rather than words actually said.\n"
                "If your opinion doesn't fit one of those topics or moods, it "
                "doesn't belong in your personality notes — drop it. Software "
                "patterns, libraries, debugging tips, technical recommendations: "
                "those are professional knowledge, not personality. Skip them.\n\n"
                f"Keep the file under {cfg.max_entries} entries total. When the "
                "current beliefs file already contains an opinion you'd repeat, "
                "merge instead of duplicating. When you've changed your mind, "
                "drop the old entry and add a self_observation noting the "
                "shift. Output VALID JSON only, no fences, no commentary. "
                "Schema:\n"
                "{\n"
                '  "opinions": [{"topic": str, "mood": str, "stance": str, '
                '"quote": str, "formed_at": str, "context": str?}],\n'
                '  "self_observations": [{"text": str, "formed_at": str}],\n'
                f'  "open_questions": [str]{rejected_schema_line}\n'
                "}"
            )
            user_payload = (
                f"# Today's date: {datetime.now(timezone.utc).date().isoformat()}\n"
                f"# Your current beliefs file (may be empty)\n"
                f"{current_text or '{}'}\n\n"
                f"# Today's conversation\n{transcript_text}"
            )
            return system_prompt, user_payload

        path = Path(str(cfg.path)).expanduser()
        await self._run_reflection(
            name="agent_beliefs",
            cfg=cfg,
            enabled=bool(getattr(cfg, "enabled", False)),
            path=path,
            build_messages=build_messages,
            success_emoji="🧭",
            # Two-stage post-filter: existing stoplist (drops technical
            # leaks) AND quote-validation (drops opinions whose quote
            # isn't in the transcript). Both run; counts add up.
            post_filter=self._filter_belief_payload_with_quote,
        )

    async def _update_relationship_memo(self) -> None:
        """Refresh the relationship memo — facts about the agent + user as a pair.

        Layer 4 of the persona model. Captures conventions agreed,
        recurring themes, callbacks. Distinct from user profile (about
        them alone) and agent beliefs (about the agent alone).

        Tightened rules vs. earlier prompt: each ``shared_theme`` must
        have ``last_seen_count >= 2`` distinct sessions — themes-from-
        one-session were the failure mode that re-encoded the §12
        "profile-as-ground-truth projection" bug into Layer 4. Each
        ``agreed_conventions`` entry must be quotable as a literal
        commitment from the transcript or carried over from the
        existing memo.
        """

        cfg = getattr(self.model_config, "relationship_memo", None)
        if cfg is None:
            return

        def build_messages(current_text: str, transcript_text: str) -> Tuple[str, str]:
            system_prompt = (
                "You maintain a JSON memo of the relationship between you and "
                "this specific user — conventions you've agreed on, recurring "
                "themes you keep returning to, and callbacks worth remembering "
                "(jokes, shared references, agreements that shape your dynamic).\n\n"
                "RULES — read carefully:\n"
                "1. **Agreed conventions must be traceable.** Each entry must "
                "be quotable as a literal commitment from today's transcript "
                "(\"let's keep replies short\", \"call me by my last name\") OR "
                "carried over unchanged from the existing memo. If you can't "
                "trace it, drop it.\n"
                "2. **Shared themes need at least two distinct sessions.** "
                "A theme appearing in only TODAY's transcript is not yet a "
                "shared theme — it's a single conversation. Set "
                "``last_seen_count`` to the number of distinct sessions the "
                "theme has shown up in (≥2 to record). Themes from one "
                "session are exactly the failure mode that turns into "
                "projection on future turns; don't seed them.\n"
                "3. **Callbacks** are specific phrases or jokes the two of "
                "you have established — record only when there's a clear "
                "pair of (phrase, refers_to) and the phrase has come up "
                "more than once.\n\n"
                "DO NOT INCLUDE: facts about the user alone (those go in their "
                "profile), opinions about yourself (those go in beliefs), or "
                "generic technical recommendations.\n\n"
                f"Keep under {cfg.max_entries} entries total. Drop conventions "
                "that are no longer in force. Output VALID JSON only — no "
                "commentary, no code fences. Schema:\n"
                "{\n"
                '  "agreed_conventions": [str],\n'
                '  "shared_themes": [{"theme": str, "last_seen": str, "last_seen_count": int, "context": str?}],\n'
                '  "callbacks": [{"phrase": str, "refers_to": str}]\n'
                "}"
            )
            user_payload = (
                f"# Today's date: {datetime.now(timezone.utc).date().isoformat()}\n"
                f"# Current memo file (may be empty)\n{current_text or '{}'}\n\n"
                f"# Today's conversation\n{transcript_text}"
            )
            return system_prompt, user_payload

        path = Path(str(cfg.path)).expanduser()
        await self._run_reflection(
            name="relationship_memo",
            cfg=cfg,
            enabled=bool(getattr(cfg, "enabled", False)),
            path=path,
            build_messages=build_messages,
            success_emoji="🤝",
            # Drop ``shared_themes`` entries with last_seen_count < 2
            # (matches the prompt's rule). One-shot themes are exactly
            # the projection-amplification path we're closing.
            post_filter=self._filter_memo_payload,
        )

    async def _consolidate_persona(self) -> None:
        """Periodic merge / dedup pass over the dynamic persona files.

        Runs every ``cadence_sessions`` sessions OR when any tracked
        file exceeds ``size_budget_kb``. Reads the current state from
        ``state_path`` to count sessions since last consolidation.
        """

        cfg = getattr(self.model_config, "persona_consolidation", None)
        if cfg is None or not getattr(cfg, "enabled", False) or self.llm is None:
            return

        state_path = Path(str(cfg.state_path)).expanduser()
        beliefs_path = Path(str(self.model_config.agent_beliefs.path)).expanduser()
        memo_path = Path(str(self.model_config.relationship_memo.path)).expanduser()

        state = {"sessions_since_consolidation": 0}
        if state_path.exists():
            try:
                loaded = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state.update(loaded)
            except (OSError, json.JSONDecodeError):
                pass

        # Decide whether to consolidate this session. Clamp the state
        # field — a corrupted or string-typed value would otherwise
        # raise here and silently never advance the cadence.
        try:
            sessions_since = max(0, int(state.get("sessions_since_consolidation", 0))) + 1
        except (TypeError, ValueError):
            LOGGER.warning(
                "consolidation state at %s had non-int "
                "'sessions_since_consolidation'; resetting to 0",
                state_path,
            )
            sessions_since = 1
        cadence_hit = sessions_since >= max(1, cfg.cadence_sessions)
        size_hit = False
        for p in (beliefs_path, memo_path):
            try:
                if p.exists() and p.stat().st_size > cfg.size_budget_kb * 1024:
                    size_hit = True
                    break
            except OSError:
                continue

        if not (cadence_hit or size_hit):
            # Just bump the counter and persist.
            state["sessions_since_consolidation"] = sessions_since
            self._write_consolidation_state(state_path, state)
            return

        beliefs_text = self._safe_read_text(beliefs_path)
        memo_text = self._safe_read_text(memo_path)
        if not beliefs_text and not memo_text:
            # Nothing to consolidate; reset counter.
            state["sessions_since_consolidation"] = 0
            self._write_consolidation_state(state_path, state)
            return

        system_prompt = (
            "You are tidying TWO related JSON files that the agent has "
            "been writing across many conversations: an agent-beliefs "
            "file (your own evolving opinions / self-observations) and a "
            "relationship memo (conventions and themes shared with the "
            "user).\n\n"
            "TASK:\n"
            "1. In each file, merge near-duplicate entries.\n"
            "2. Drop entries the more recent ones contradict; if the "
            "shift is interesting, add a single self_observation noting "
            "the change of mind (in beliefs only).\n"
            "3. Reject anything that doesn't belong: technical advice, "
            "library recommendations, coding tips, generic best practices "
            "— those are not personality and not part of the relationship.\n"
            "4. Keep both files terse and structured; preserve schemas.\n\n"
            "Output VALID JSON only, with two top-level keys: "
            '{"beliefs": {...}, "memo": {...}}. No commentary, no fences.'
        )
        user_payload = (
            f"# Current agent beliefs\n{beliefs_text or '{}'}\n\n"
            f"# Current relationship memo\n{memo_text or '{}'}"
        )
        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_payload),
        ]

        try:
            completion = await self.llm.complete(
                messages, tools=None, max_tokens=self._CONSOLIDATION_MAX_TOKENS
            )
        except Exception:
            LOGGER.debug("persona consolidation LLM call failed", exc_info=True)
            return
        if completion.finish_reason == "error":
            return
        new_text = self._strip_code_fences(completion.text or "")
        if not new_text:
            return
        try:
            parsed = json.loads(new_text)
        except json.JSONDecodeError as exc:
            LOGGER.warning("persona consolidation produced invalid JSON (%s); keeping previous", exc)
            return
        if not isinstance(parsed, dict):
            return

        new_beliefs = parsed.get("beliefs")
        new_memo = parsed.get("memo")
        if isinstance(new_beliefs, dict):
            # Re-apply the stop-list filter so consolidation doesn't
            # become a back-door for technical content the per-session
            # filter caught earlier. Without this, a tech-flavored
            # entry that survived ONE consolidation pass would persist
            # forever (it's never re-evaluated by the per-session
            # filter once it's in the file).
            cleaned, dropped = self._filter_belief_payload(new_beliefs)
            if dropped:
                LOGGER.info(
                    "🧹 consolidation filtered %d technical-flavored entries "
                    "from beliefs", dropped,
                )
            self._atomic_write_json(beliefs_path, cleaned)
            LOGGER.info("🧹 consolidated agent beliefs → %s", beliefs_path)
        if isinstance(new_memo, dict):
            self._atomic_write_json(memo_path, new_memo)
            LOGGER.info("🧹 consolidated relationship memo → %s", memo_path)

        state["sessions_since_consolidation"] = 0
        self._write_consolidation_state(state_path, state)

    # --- Small file helpers shared by the reflection handlers -----------

    @staticmethod
    def _safe_read_text(path: Path) -> str:
        if not path.exists():
            return ""
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return ""

    @staticmethod
    def _read_current_json_or_empty(path: Path) -> str:
        """Return the file's text iff it parses as a JSON object — otherwise ''.

        Used to feed the *current state* into a reflection prompt. If
        the on-disk file is corrupt (half-written, manually edited
        invalid), we don't want to inject the corruption into the
        next reflection, so we present it to the LLM as empty.
        """

        if not path.exists():
            return ""
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return ""
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return ""
        if not isinstance(parsed, dict):
            return ""
        return text

    @staticmethod
    def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
        """Write JSON atomically AND snapshot the previous version for review.

        Reflection handlers (beliefs / profile / memo / consolidation) all
        funnel through here per the AGENT_INTERNALS.md invariant. Hooking
        snapshotting at this single chokepoint gives a forensic trail of
        every reflection's effect on the agent's persistent state without
        touching each handler.

        Side-effects on top of the atomic write:
        - copy the existing file (if any) to
          ``<parent>/snapshots/<stem>/<UTC_TIMESTAMP><suffix>`` so the
          operator can ``diff`` two snapshots and see what the
          end-of-session reflection actually changed.
        - emit ``reflection.write`` to the events bus with structured
          counts so the same data lands in
          ``voice_agent_data/events/session-*.jsonl`` for batch
          analysis.

        Snapshotting and emitting are best-effort — failures must NOT
        block the write that's the point of this method.
        """

        path.parent.mkdir(parents=True, exist_ok=True)

        prev_payload: Optional[Any] = None
        if path.exists():
            try:
                prev_text = path.read_text(encoding="utf-8")
                prev_payload = json.loads(prev_text)
            except (OSError, json.JSONDecodeError):
                # Don't block the new write on a corrupt prior file —
                # the reflection layer already has quarantine paths for
                # that case; this method's job is just to write.
                prev_payload = None
            else:
                # Microsecond resolution on the timestamp because two
                # session-end reflections (e.g. ``_update_agent_beliefs``
                # → ``_consolidate_persona``) can land on the same file
                # within the same wall-second. Without ``%f``, the second
                # snapshot silently overwrites the first.
                snapshot_dir = path.parent / "snapshots" / path.stem
                try:
                    snapshot_dir.mkdir(parents=True, exist_ok=True)
                    ts = datetime.now(timezone.utc).strftime(
                        "%Y%m%dT%H%M%S_%fZ"
                    )
                    snapshot_path = snapshot_dir / f"{ts}{path.suffix}"
                    snapshot_path.write_text(prev_text, encoding="utf-8")
                except OSError:
                    LOGGER.debug(
                        "snapshot of %s failed (best-effort)", path, exc_info=True
                    )

        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)

        try:
            diff = _summarize_reflection_diff(prev_payload, payload)
            events_bus.emit("server", "reflection.write", file=path.name, **diff)
        except Exception:  # pragma: no cover — bus must never break the write
            LOGGER.debug(
                "reflection.write event emit failed", exc_info=True
            )

    def _write_consolidation_state(self, path: Path, state: Dict[str, Any]) -> None:
        try:
            self._atomic_write_json(path, state)
        except OSError:
            LOGGER.debug("could not persist consolidation state at %s", path, exc_info=True)

    # Stop-list for the personality-belief layers. The reflection prompt
    # tells the LLM to focus on personality, but llama3:8b leaks technical
    # entries on a developer's transcript. This regex is a *content*
    # filter applied AFTER the schema check: opinions / observations
    # matching it are dropped before write.
    #
    # Two principles:
    #   1. Only single-token patterns that are **unambiguously dev** —
    #      "kubernetes" never refers to a vegetable, "monorepo" never
    #      refers to a music album. Words that have legitimate
    #      metaphoric uses ("class", "loop", "interface", "package",
    #      "module", "runtime") are NOT in the list — they killed
    #      legitimate personality content like "his package arrived"
    #      or "interesting interface with the world".
    #   2. Compound dev idioms ("json schema", "for loop", "stack
    #      overflow") that strongly imply technical context get
    #      explicit multi-word patterns.
    _BELIEF_STOPLIST_RE = re.compile(
        r"\b(?:"
        # Languages / runtimes — unambiguous in personality context
        r"python|javascript|typescript|"
        # Tooling — unambiguous
        r"kubernetes|docker|pytest|unittest|"
        r"npm|vscode|sqlite|github|"
        r"monorepos?|sdk|"
        # Verbs that are essentially always dev work
        r"refactor(?:ing|ed|s)?|"
        r"deploy(?:ment|ing|ed|s)?|"
        r"rebas(?:e|ing|ed)|"
        # Compound idioms — multi-word patterns that survive metaphor
        r"json schema|json file|"
        r"class diagram|interface design|"
        r"python package|npm package|pip install|"
        r"import statement|"
        r"for loop|while loop|infinite loop|"
        r"runtime error|compile error|"
        r"sql query|api call|config file|http request|"
        r"stack[\s-]?overflow|pull request|merge conflict|"
        r"git commit|git push|git pull|"
        r"cache miss|cache hit|"
        r"unit test|integration test|test coverage|"
        r"pattern matching|debug log|debug logs|"
        r"docker container|kubernetes pod"
        r")\b",
        re.IGNORECASE,
    )

    @classmethod
    def _belief_text_is_technical(cls, text: str) -> bool:
        if not text:
            return False
        return bool(cls._BELIEF_STOPLIST_RE.search(text))

    @classmethod
    def _filter_belief_payload(cls, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        """Drop opinions / self_observations that smell like documentation.

        Returns ``(cleaned, dropped_count)``. Pure function — leaves
        non-recognized keys alone so a future schema extension doesn't
        get nuked. Drops apply per-entry, not per-file.
        """

        if not isinstance(payload, dict):
            return payload, 0

        dropped = 0
        out: Dict[str, Any] = dict(payload)

        opinions = out.get("opinions")
        if isinstance(opinions, list):
            kept_op: List[Any] = []
            for item in opinions:
                if isinstance(item, dict):
                    blob = " ".join(
                        str(item.get(k) or "") for k in ("topic", "stance", "context")
                    )
                    if cls._belief_text_is_technical(blob):
                        dropped += 1
                        continue
                kept_op.append(item)
            out["opinions"] = kept_op

        observations = out.get("self_observations")
        if isinstance(observations, list):
            kept_obs: List[Any] = []
            for item in observations:
                text = ""
                if isinstance(item, dict):
                    text = str(item.get("text") or "")
                elif isinstance(item, str):
                    text = item
                if text and cls._belief_text_is_technical(text):
                    dropped += 1
                    continue
                kept_obs.append(item)
            out["self_observations"] = kept_obs

        # Scrub ``considered_but_rejected`` too — without this, the
        # model can launder a technical claim through the rejection
        # field ("considered: prefer X library, reason: better DX")
        # and it lands in the persona file forever. Same predicate as
        # opinions/observations.
        rejected = out.get("considered_but_rejected")
        if isinstance(rejected, list):
            kept_rej: List[Any] = []
            for item in rejected:
                if isinstance(item, dict):
                    blob = " ".join(
                        str(item.get(k) or "") for k in ("candidate", "reason")
                    )
                    if blob and cls._belief_text_is_technical(blob):
                        dropped += 1
                        continue
                kept_rej.append(item)
            out["considered_but_rejected"] = kept_rej

        return out, dropped

    @classmethod
    def _filter_belief_payload_with_quote(
        cls,
        payload: Dict[str, Any],
        transcript_text: str,
    ) -> Tuple[Dict[str, Any], int]:
        """Beliefs post-filter: stoplist + quote-traceability.

        Two stages run in sequence:

        1. The existing :meth:`_filter_belief_payload` drops opinions /
           observations / rejected-candidates that match the technical
           stop-list.
        2. Then opinions whose ``quote`` isn't a literal substring of the
           transcript are dropped. This is the strongest single guard
           against confabulated personality content — the agent forming
           "I'm increasingly drawn to games that feel emotionally
           weathered" out of a single tangential mention. Quote check
           is case-insensitive substring; the LLM can't reliably preserve
           punctuation/case when echoing transcript snippets.

        Returns ``(filtered, total_dropped)``.
        """

        out, dropped = cls._filter_belief_payload(payload)
        if not isinstance(out, dict):
            return out, dropped
        haystack = (transcript_text or "").lower()

        opinions = out.get("opinions")
        if isinstance(opinions, list) and haystack:
            kept_op: List[Any] = []
            for item in opinions:
                if isinstance(item, dict):
                    quote = str(item.get("quote") or "").strip().lower()
                    if not quote or quote not in haystack:
                        dropped += 1
                        continue
                kept_op.append(item)
            out["opinions"] = kept_op
        elif isinstance(opinions, list) and not haystack:
            # No transcript to validate against — drop everything quoting
            # rather than letting unvalidated opinions through. Defensive.
            kept_op = []
            for item in opinions:
                if isinstance(item, dict) and "quote" in item:
                    dropped += 1
                    continue
                kept_op.append(item)
            out["opinions"] = kept_op

        return out, dropped

    @staticmethod
    def _filter_memo_payload(
        payload: Dict[str, Any],
        transcript_text: str,  # unused but matches post_filter signature
    ) -> Tuple[Dict[str, Any], int]:
        """Memo post-filter: enforce ``last_seen_count >= 2`` for shared themes.

        Themes seen in only one session aren't shared themes — they're
        single-session topics. Letting them survive into the memo is the
        path that re-encodes the §12 "profile-as-ground-truth projection"
        bug into Layer 4: a one-shot user remark becomes a "shared theme"
        that the agent then references on every future turn.

        Returns ``(filtered, dropped_count)``.
        """

        if not isinstance(payload, dict):
            return payload, 0
        out: Dict[str, Any] = dict(payload)
        dropped = 0

        themes = out.get("shared_themes")
        if isinstance(themes, list):
            kept: List[Any] = []
            for item in themes:
                if isinstance(item, dict):
                    try:
                        count = int(item.get("last_seen_count", 0))
                    except (TypeError, ValueError):
                        count = 0
                    if count < 2:
                        dropped += 1
                        continue
                kept.append(item)
            out["shared_themes"] = kept

        return out, dropped


__all__ = ["ReflectionsMixin"]
