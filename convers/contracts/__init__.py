"""Stable contract surface for plug-n-play providers.

Third-party plugins should depend only on this package — never on the
broader ``voice_agent`` runtime — so that ``pip install convers-tts-foo``
stays free of heavy ML dependencies. The contracts here are the public
API of the modularization layer.
"""

from convers.contracts.audio import AudioBuffer
from convers.contracts.emotion import VoiceEmotionProvider
from convers.contracts.events import EventSink
from convers.contracts.llm import LLMProvider
from convers.contracts.memory import (
    Entity,
    EntityId,
    GraphStore,
    MemoryStore,
    Relation,
    SubGraph,
)
from convers.contracts.recorder import RecorderProvider, Segment
from convers.contracts.stt import STTProvider
from convers.contracts.transport import TransportCapabilities, TransportProvider
from convers.contracts.tools import ToolHandler
from convers.contracts.tts import TTSProvider
from convers.contracts.vision import VisionAnalyzer
from convers.contracts.types import (
    AudioChunk,
    AudioFrame,
    Completion,
    ConversationEvent,
    EmotionResult,
    Message,
    Partial,
    Token,
    Tool,
    Transcript,
    VideoFrame,
    VisualEvent,
)
from convers.contracts.vad import VADProvider

__all__ = [
    # Provider Protocols
    "VADProvider",
    "STTProvider",
    "TTSProvider",
    "LLMProvider",
    "MemoryStore",
    "GraphStore",
    "TransportProvider",
    "TransportCapabilities",
    "RecorderProvider",
    "Segment",
    "VoiceEmotionProvider",
    "VisionAnalyzer",
    "ToolHandler",
    "EventSink",
    "AudioBuffer",
    # Shared dataclasses
    "AudioFrame",
    "AudioChunk",
    "VideoFrame",
    "Transcript",
    "Partial",
    "Message",
    "Tool",
    "Completion",
    "Token",
    "ConversationEvent",
    "EmotionResult",
    "VisualEvent",
    # Graph types
    "Entity",
    "EntityId",
    "Relation",
    "SubGraph",
]
