"""Stable contract surface for plug-n-play providers.

Third-party plugins should depend only on this package — never on the
broader ``voice_agent`` runtime — so that ``pip install convers-tts-foo``
stays free of heavy ML dependencies. The contracts here are the public
API of the modularization layer.
"""

from voice_agent.contracts.audio import AudioBuffer
from voice_agent.contracts.emotion import VoiceEmotionProvider
from voice_agent.contracts.events import EventSink
from voice_agent.contracts.llm import LLMProvider
from voice_agent.contracts.memory import (
    Entity,
    EntityId,
    GraphStore,
    MemoryStore,
    Relation,
    SubGraph,
)
from voice_agent.contracts.recorder import RecorderProvider, Segment
from voice_agent.contracts.stt import STTProvider
from voice_agent.contracts.transport import TransportCapabilities, TransportProvider
from voice_agent.contracts.tools import ToolHandler
from voice_agent.contracts.tts import TTSProvider
from voice_agent.contracts.vision import VisionAnalyzer
from voice_agent.contracts.types import (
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
from voice_agent.contracts.vad import VADProvider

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
