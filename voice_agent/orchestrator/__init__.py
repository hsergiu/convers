"""Orchestrator mixins for ``HybridVoiceAgent``.

The agent class was a 3 000-line monolith owning eight distinct
concerns (provider lifecycle, listen loop, streaming pipeline,
TTS state machine, prompt building, persona assembly, reflection
handlers, and the run lifecycle). This package splits those concerns
into one mixin per concern so each invariant from
``AGENT_INTERNALS.md`` lives next to the code that enforces it.

Composition is via Python multiple inheritance (each mixin is a thin
class with no ``__init__`` of its own; all state lives on
``HybridVoiceAgent.__init__``). MRO is preserved so that:

  * Class attributes (``_MAX_TOOL_DISPATCH_ROUNDS``,
    ``_STREAM_SENTINEL``, ``_BELIEF_STOPLIST_RE``, …) are visible
    on the final class exactly as before.
  * Methods reachable from the public agent surface (e.g.
    ``_emotion_hint_line``, ``_audio_buffer_thread_safe``,
    ``_strip_code_fences``, ``_update_tts_state``) keep their
    fully-qualified names so ``tests/test_smoke.py`` doesn't change.

Latency note: this is a behaviour-preserving refactor. **No latency
impact** — every method is the same body, just lifted into a sibling
file. The compiled bytecode runs through the same call graph.
"""

from voice_agent.orchestrator.lifecycle import LifecycleMixin
from voice_agent.orchestrator.listen_loop import ListenLoopMixin
from voice_agent.orchestrator.persona import PersonaMixin
from voice_agent.orchestrator.prompt import PromptMixin
from voice_agent.orchestrator.reflections import ReflectionsMixin
from voice_agent.orchestrator.streaming import StreamingMixin
from voice_agent.orchestrator.tts_state import TTSStateMixin

__all__ = [
    "LifecycleMixin",
    "ListenLoopMixin",
    "PersonaMixin",
    "PromptMixin",
    "ReflectionsMixin",
    "StreamingMixin",
    "TTSStateMixin",
]
