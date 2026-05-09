"""Plug-n-play provider registry.

Per `MODULARIZATION_PLAN.md` §4 — providers are discovered through Python
``entry_points`` so a third-party plugin is one ``pip install`` away. To
keep development frictionless we also keep an in-process registry: builtin
providers register themselves at import time, and tests can override
without packaging.

Resolution order, when looking up a provider by ``(group, name)``:

  1. In-process registry (fastest, used for builtins).
  2. ``importlib.metadata.entry_points(group="convers.<group>")``.

The *resolution* step (``resolve_provider``) returns the class, while
``load_provider`` instantiates it and runs ``await provider.setup(cfg)``.
``resolve_provider`` is intentionally side-effect-free so smoke tests can
verify wiring without loading 5 GB of model weights.
"""

from __future__ import annotations

import importlib
import logging
from importlib.metadata import EntryPoint, entry_points
from typing import Any, Awaitable, Callable, Dict, List, Optional

LOGGER = logging.getLogger(__name__)

_GROUPS = ("vad", "stt", "tts", "llm", "memory", "graph", "transport", "emotion", "vision", "recorder", "event_sink", "speaker")

_INPROC: Dict[str, Dict[str, Any]] = {group: {} for group in _GROUPS}


# --- Public registration API -------------------------------------------------

def register_provider(group: str, name: str, factory: Any) -> None:
    """Register a provider class (or zero-arg factory) under ``(group, name)``.

    Builtin providers in ``convers.services.*`` call this at import time;
    tests use it to inject mocks without packaging.
    """

    if group not in _INPROC:
        raise ValueError(f"unknown provider group: {group}")
    _INPROC[group][name] = factory


def list_groups() -> List[str]:
    return list(_GROUPS)


def list_providers(group: str) -> List[str]:
    """List all known provider names in a group (in-proc + entry points)."""

    if group not in _INPROC:
        raise ValueError(f"unknown provider group: {group}")

    names = set(_INPROC[group].keys())
    for ep in _entry_points_for(group):
        names.add(ep.name)
    return sorted(names)


# --- Resolution / loading ----------------------------------------------------

def resolve_provider(group: str, name: str) -> Any:
    """Return the provider class without instantiating it."""

    if group not in _INPROC:
        raise ValueError(f"unknown provider group: {group}")

    factory = _INPROC[group].get(name)
    if factory is not None:
        return factory

    for ep in _entry_points_for(group):
        if ep.name == name:
            cls = ep.load()
            _INPROC[group][name] = cls  # cache for subsequent calls
            return cls

    available = ", ".join(list_providers(group)) or "<none>"
    hint = ""
    if _AUTOLOAD_ERRORS:
        details = "; ".join(f"{m}: {e}" for m, e in _AUTOLOAD_ERRORS.items())
        hint = f" (autoload failures: {details})"
    raise LookupError(
        f"no provider named {name!r} in group {group!r}. Known: {available}{hint}"
    )


async def load_provider(
    group: str,
    name: str,
    cfg: Optional[Dict[str, Any]] = None,
) -> Any:
    """Resolve a provider, instantiate it, and ``await`` its setup.

    The caller is responsible for keeping a reference and eventually calling
    ``await provider.teardown()``.
    """

    cls = resolve_provider(group, name)
    try:
        instance = cls() if callable(cls) else cls
    except Exception as exc:  # pragma: no cover - constructor errors are rare
        raise RuntimeError(f"failed to construct {group}/{name}: {exc}") from exc

    setup: Callable[[Dict[str, Any]], Awaitable[None]] = instance.setup
    try:
        await setup(cfg or {})
    except Exception as exc:
        raise RuntimeError(f"failed to set up {group}/{name}: {exc}") from exc

    LOGGER.info("📦 loaded %s/%s (%s)", group, name, type(instance).__name__)
    return instance


# --- Internal helpers --------------------------------------------------------

def _entry_points_for(group: str) -> List[EntryPoint]:
    try:
        return list(entry_points(group=f"convers.{group}"))
    except TypeError:  # pragma: no cover — Python < 3.10 fallback
        eps = entry_points()
        return list(eps.get(f"convers.{group}", []))  # type: ignore[attr-defined]


# --- Auto-import builtins ----------------------------------------------------

_BUILTINS = (
    "convers.services.vad.silero",
    "convers.services.stt.faster_whisper",
    "convers.services.tts.coqui",
    "convers.services.tts.piper",
    "convers.services.tts.xtts",
    "convers.services.llm.ollama",
    "convers.services.llm.openai_compat",
    "convers.services.llm.llamacpp_openai",
    "convers.services.llm.routing",
    "convers.services.transport.local",
    "convers.services.memory.in_memory",
    "convers.services.memory.sqlite",
    "convers.services.memory.sqlite_rag",
    "convers.services.recorder.null",
    "convers.services.recorder.local_files",
    "convers.services.graph.null",
    "convers.services.graph.sqlite",
    "convers.services.graph.kuzu",
    "convers.services.emotion.null",
    "convers.services.emotion.heuristic",
    "convers.services.emotion.wav2vec2",
    "convers.services.vision.null",
    "convers.services.vision.mediapipe_specialist",
    "convers.services.vision.vlm_scene",
    "convers.services.events.null",
    "convers.services.events.jsonl",
    "convers.services.speaker.null",
    "convers.services.speaker.ecapa",
)

# Errors raised while auto-importing builtin modules are stashed here so
# ``resolve_provider`` can include them in the lookup error message — the
# common failure mode is "the engine's pip extra wasn't installed", and
# silently dropping the import would leave the user with a bare
# ``LookupError`` and no breadcrumb to the real ``ImportError``.
_AUTOLOAD_ERRORS: Dict[str, Exception] = {}


def _autoload_builtins() -> None:
    """Import builtin provider modules so they self-register on boot."""

    for module_path in _BUILTINS:
        try:
            importlib.import_module(module_path)
        except Exception as exc:
            _AUTOLOAD_ERRORS[module_path] = exc
            LOGGER.warning("builtin %s did not register: %s", module_path, exc)


_autoload_builtins()


__all__ = [
    "register_provider",
    "resolve_provider",
    "load_provider",
    "list_groups",
    "list_providers",
]
