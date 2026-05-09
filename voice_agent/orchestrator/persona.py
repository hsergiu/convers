"""Layered system prompt assembly (Layers 1–4).

Owns the boot-time read of the four persona layers + their atomic
write-back path.  Layered prompt:

  1. **Persona core** — immutable markdown file (user-edited).
  2. **Agent beliefs** — JSON, end-of-session reflection.
  3. **User profile** — JSON, end-of-session reflection.
  4. **Relationship memo** — JSON, end-of-session reflection.

The system prompt assembled here is fed once into
``ConversationMemory.system_prompt`` at boot. Per-turn prompt
augmentation (RAG recall, graph, emotion, vision) lives in
``prompt.py`` instead — those are computed *every* turn.

Latency note: this module reads files at agent ``__init__`` only.
Hot-path latency unaffected. The reflection writers are in
``reflections.py`` and run after the user disconnects.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

LOGGER = logging.getLogger(__name__)


def _truthy(env_value: Optional[str]) -> bool:
    return (env_value or "").lower() in {"1", "true", "yes"}


class PersonaMixin:
    """Layered system prompt assembly + persona-file readers."""

    # --- Path / enable resolution ----------------------------------------

    def _resolve_journal_dir(self) -> Path:
        env = os.getenv("VOICE_AGENT_JOURNAL_DIR")
        raw = env or self.model_config.journal.path
        return Path(raw).expanduser()

    def _resolve_profile_path(self) -> Path:
        env = os.getenv("VOICE_AGENT_PROFILE_PATH")
        raw = env or self.model_config.profile.path
        return Path(raw).expanduser()

    def _journal_enabled(self) -> bool:
        env = os.getenv("VOICE_AGENT_JOURNAL_ENABLED")
        if env is not None:
            return _truthy(env)
        return bool(self.model_config.journal.enabled)

    def _profile_enabled(self) -> bool:
        env = os.getenv("VOICE_AGENT_PROFILE_ENABLED")
        if env is not None:
            return _truthy(env)
        return bool(self.model_config.profile.enabled)

    def _read_profile_for_prompt(self) -> str:
        """Return the persisted user profile as JSON text, or '' if missing/disabled.

        Called from ``__init__`` before any provider has loaded, so it
        must touch only ``self.model_config`` and the filesystem.
        """

        if not self._profile_enabled():
            return ""
        path = self._resolve_profile_path()
        if not path.exists():
            return ""
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            LOGGER.debug("profile read failed at %s", path, exc_info=True)
            return ""

    def _resolve_persona_core_path(self) -> Optional[Path]:
        """Path to the immutable persona core file, or None if not configured."""

        raw = (
            os.getenv("VOICE_AGENT_PERSONA_CORE")
            or self._agent_settings.get("persona_core_path")
            or ""
        )
        if not raw:
            return None
        return Path(str(raw)).expanduser()

    def _read_persona_core(self) -> str:
        """Return the immutable persona core text, or '' if missing/empty.

        Resolution order: ``VOICE_AGENT_PERSONA_CORE`` env var, then
        ``agent.persona_core_path`` from models.json. The file is
        version-controlled prose (markdown) so the user can edit a
        long persona without JSON-escape pain. If neither the env nor
        the config points anywhere, falls back to ``agent.system_prompt``
        for backward compatibility.
        """

        path = self._resolve_persona_core_path()
        if path is not None and path.exists():
            try:
                return path.read_text(encoding="utf-8").strip()
            except OSError:
                LOGGER.warning(
                    "persona core unreadable at %s — falling back to inline "
                    "agent.system_prompt (if set)", path,
                )
                # Falls through to the inline-prompt return below — same
                # behaviour as a missing file rather than silently
                # leaving the agent with no system prompt at all.
        # Backward compat — old configs put the prompt inline.
        return str(self._agent_settings.get("system_prompt") or "").strip()

    def _read_agent_beliefs_for_prompt(self) -> str:
        """Return formatted agent-beliefs text for the system prompt, or ''.

        Beliefs are stored as JSON; rendered into a compact, human-readable
        bulleted form for the LLM. Disabled / missing → empty string.
        Structurally invalid files are **quarantined** so the next
        reflection starts from a clean slate rather than copying the
        corruption back through ``current_text``.
        """

        cfg = getattr(self.model_config, "agent_beliefs", None)
        if cfg is None or not getattr(cfg, "enabled", False):
            return ""
        path = Path(str(cfg.path)).expanduser()
        if not path.exists():
            return ""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError:
            LOGGER.debug("agent beliefs unreadable at %s", path, exc_info=True)
            return ""
        except json.JSONDecodeError:
            self._quarantine_corrupt_file(path, "agent beliefs file is not valid JSON")
            return ""
        if not isinstance(data, dict):
            self._quarantine_corrupt_file(
                path, "agent beliefs root is not a JSON object"
            )
            return ""
        lines: List[str] = []
        opinions = data.get("opinions")
        if opinions is not None and not isinstance(opinions, list):
            # Symmetric with the parse-error / non-dict-root checks above:
            # a structurally-corrupt ``opinions`` value should NOT survive
            # session after session as a bare warning. Quarantine forces
            # the next reflection to start clean rather than re-rendering
            # nothing every boot. (Asymmetry was filed as a §12 risk.)
            self._quarantine_corrupt_file(
                path,
                f"agent beliefs has 'opinions' as "
                f"{type(opinions).__name__} (expected list)",
            )
            return ""
        for opinion in opinions or []:
            if not isinstance(opinion, dict):
                continue
            stance = opinion.get("stance")
            topic = opinion.get("topic")
            if stance and topic:
                lines.append(f"- on {topic}: {stance}")
        observations = data.get("self_observations")
        if observations is not None and not isinstance(observations, list):
            self._quarantine_corrupt_file(
                path,
                f"agent beliefs has 'self_observations' as "
                f"{type(observations).__name__} (expected list)",
            )
            return ""
        for obs in observations or []:
            if isinstance(obs, dict) and obs.get("text"):
                lines.append(f"- {obs['text']}")
            elif isinstance(obs, str):
                lines.append(f"- {obs}")
        return "\n".join(lines).strip()

    def _read_relationship_memo_for_prompt(self) -> str:
        """Return formatted relationship-memo text for the system prompt, or ''.

        Captures conventions, themes, and callbacks established between
        the agent and this specific user. Structurally-invalid files
        are quarantined; see :meth:`_read_agent_beliefs_for_prompt`.
        """

        cfg = getattr(self.model_config, "relationship_memo", None)
        if cfg is None or not getattr(cfg, "enabled", False):
            return ""
        path = Path(str(cfg.path)).expanduser()
        if not path.exists():
            return ""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError:
            LOGGER.debug("relationship memo unreadable at %s", path, exc_info=True)
            return ""
        except json.JSONDecodeError:
            self._quarantine_corrupt_file(
                path, "relationship memo file is not valid JSON"
            )
            return ""
        if not isinstance(data, dict):
            self._quarantine_corrupt_file(
                path, "relationship memo root is not a JSON object"
            )
            return ""
        lines: List[str] = []
        for conv in data.get("agreed_conventions", []) or []:
            if isinstance(conv, str) and conv.strip():
                lines.append(f"- {conv.strip()}")
        for theme in data.get("shared_themes", []) or []:
            if isinstance(theme, dict):
                t = theme.get("theme")
                if t:
                    lines.append(f"- theme: {t}")
            elif isinstance(theme, str):
                lines.append(f"- theme: {theme}")
        for cb in data.get("callbacks", []) or []:
            if isinstance(cb, dict) and cb.get("phrase") and cb.get("refers_to"):
                lines.append(f"- callback '{cb['phrase']}' → {cb['refers_to']}")
        return "\n".join(lines).strip()

    def _assemble_system_prompt(self) -> Optional[str]:
        """Compose the four-layer system prompt at boot.

        Layers, in order:

        1. **Persona core** (immutable, file-backed) — register, values, voice rules
        2. **Agent beliefs** (mutable, file-backed) — opinions / self-observations
        3. **User profile** (mutable, file-backed) — facts about the counterpart
        4. **Relationship memo** (mutable, file-backed) — shared conventions / themes

        Env var ``VOICE_AGENT_SYSTEM_PROMPT`` short-circuits the whole
        thing — useful for one-off experiments without disturbing the
        files. Returns ``None`` if every layer is empty (LLM falls back
        to model default).
        """

        env_override = os.getenv("VOICE_AGENT_SYSTEM_PROMPT", "").strip()
        if env_override:
            return env_override

        sections: List[Tuple[str, str]] = []
        core = self._read_persona_core()
        if core:
            sections.append(("", core))
        beliefs = self._read_agent_beliefs_for_prompt()
        if beliefs:
            sections.append(("# How I've come to think (my own evolving notes)", beliefs))
        profile = self._read_profile_for_prompt()
        if profile:
            # Header reframed from "# What I know about the user" — the
            # bald assertion read as ground truth on small models, and
            # entries like ``recurring_concerns: ["Feeling overwhelmed"]``
            # got projected onto every turn regardless of what the user
            # actually said in the moment. The new header explicitly tells
            # the LLM these are background notes, conditional on relevance,
            # subordinate to the live transcript. See AGENT_INTERNALS.md
            # §12 "Profile-as-ground-truth projection."
            sections.append((
                "# Background notes about the user "
                "(use only when directly relevant; the user's current "
                "words always take precedence)",
                profile,
            ))
        memo = self._read_relationship_memo_for_prompt()
        if memo:
            # Header reframed for the same reason as the profile section
            # (§12 "Profile-as-ground-truth projection"): without an
            # explicit precedence cue, the LLM treats the memo as ground
            # truth and projects "shared themes" onto unrelated turns.
            # The new framing tells the LLM these are background notes
            # subordinate to the live transcript. See AGENT_INTERNALS.md
            # §5c invariants and the §12 entry on profile projection.
            sections.append((
                "# Shared context from prior sessions "
                "(use only when directly relevant; the user's current "
                "words always take precedence)",
                memo,
            ))

        if not sections:
            return None
        rendered = []
        for header, body in sections:
            if header:
                rendered.append(f"{header}\n{body}")
            else:
                rendered.append(body)
        assembled = "\n\n".join(rendered).strip()
        # Soft prompt-size guard. ~4 chars per token for English; warn
        # only when the system prompt alone is large enough to risk
        # squeezing the rolling buffer + RAG + response in a 4096
        # num_ctx. Empirical sizes for a populated config (persona
        # core ~250 tokens, beliefs at max_entries=40 ~800, profile
        # under 50 lines ~750, memo at max_entries=30 ~600) sum to
        # ~2400 — that's healthy, not alarming. The 3000 threshold
        # gives ~600 tokens of head-room before the LLM call would
        # start truncating older turns.
        approx_tokens = len(assembled) // 4
        if approx_tokens > 3000:
            LOGGER.warning(
                "🧠 layered system prompt is ~%d tokens (>3000). "
                "Tune persona_core.md, drop a layer, lower max_entries, "
                "or raise llm.options.num_ctx.",
                approx_tokens,
            )
        return assembled

    def _quarantine_corrupt_file(self, path: Path, reason: str) -> None:
        """Rename a file the LLM corrupted so the next reflection starts
        from empty rather than copying the corruption back. Fail-safe:
        if the rename itself fails, we just log — the next session's
        reflection won't crash, it'll just keep using the bad file."""

        try:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            target = path.with_suffix(f".corrupt.{stamp}{path.suffix or ''}")
            path.rename(target)
            LOGGER.warning(
                "%s at %s — quarantined as %s; next reflection starts fresh",
                reason, path, target.name,
            )
        except OSError:
            LOGGER.warning(
                "%s at %s — could not quarantine; layer disabled this session",
                reason, path,
            )


__all__ = ["PersonaMixin"]
