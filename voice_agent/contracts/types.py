"""Shared types crossing module boundaries.

Per `MODULARIZATION_PLAN.md` §3 (and §13.5 for the multilingual `Transcript`
schema), these dataclasses are the *interchange format* between perceptual
modules. Keeping them in one tiny module — without ML deps — lets third-party
plugins import the contract surface from `pip install convers-contracts`
without pulling the entire agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np


# --- Audio / video frames ----------------------------------------------------

@dataclass
class AudioFrame:
    """A single chunk of mono PCM audio at a known sample rate."""

    samples: np.ndarray  # float32, shape (n,)
    sample_rate: int
    timestamp: float  # epoch seconds


@dataclass
class AudioChunk:
    """An outbound TTS audio chunk (may be a sentence-sized segment)."""

    samples: np.ndarray
    sample_rate: int


@dataclass
class VideoFrame:
    """A single video frame in BGR or RGB byte order (consumer's choice)."""

    pixels: np.ndarray  # uint8, shape (h, w, 3)
    width: int
    height: int
    timestamp: float


# --- Conversational events ---------------------------------------------------

@dataclass
class Transcript:
    """STT output. ``language`` is ISO-639-1 (e.g. ``"ro"``, ``"en"``)."""

    text: str
    language: str = "en"
    confidence: float = 1.0
    is_final: bool = True


@dataclass
class Partial:
    """A streaming-STT partial hypothesis."""

    text: str
    is_final: bool = False
    language: str = "en"


@dataclass
class Message:
    """A single conversational exchange (user / assistant / system)."""

    role: str
    content: str


@dataclass
class Tool:
    """An LLM tool/function definition."""

    name: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    """A single tool invocation requested by the LLM.

    ``id`` is the provider-supplied call id (used to correlate results in
    the multi-turn tool dispatch loop). ``arguments`` is already parsed
    into a dict by the LLM provider — the wire format (JSON-encoded
    string vs. structured) is provider-specific and the agent shouldn't
    have to know.
    """

    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Completion:
    """An LLM non-streaming completion result."""

    text: str
    thinking: Optional[str] = None  # raw <think>…</think> content if present
    tool_calls: List[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"


@dataclass
class Token:
    """A single streaming LLM token.

    Most tokens carry plain ``text``. ``is_thinking`` marks reasoning-mode
    output that should NOT reach the speaker (DeepSeek-R1 / Qwen3 emit
    ``<think>…</think>`` blocks). ``is_tool_call`` is set on a single
    end-of-stream Token whose ``tool_calls`` list holds whatever the
    model wants to invoke; the agent's dispatch loop assembles the
    tool result and re-streams the conversation.
    """

    text: str
    is_thinking: bool = False
    is_tool_call: bool = False
    tool_calls: List[ToolCall] = field(default_factory=list)


# --- Memory / graph ----------------------------------------------------------

@dataclass
class ConversationEvent:
    """Anything the memory layer should persist (turn, emotion, vlm.scene…)."""

    kind: str  # "user", "assistant", "emotion", "visual.scene", ...
    payload: Dict[str, Any]
    timestamp: datetime


# --- Emotion / vision --------------------------------------------------------

@dataclass
class EmotionResult:
    label: str
    intensity: float
    distribution: Dict[str, float] = field(default_factory=dict)


@dataclass
class VisualEvent:
    kind: str  # "gesture" | "posture" | "face_emotion" | "gaze" | "presence" | "scene_summary" | ...
    payload: Dict[str, Any]
    timestamp: float


__all__ = [
    "AudioFrame",
    "AudioChunk",
    "VideoFrame",
    "Transcript",
    "Partial",
    "Message",
    "Tool",
    "Completion",
    "ToolCall",
    "Token",
    "ConversationEvent",
    "EmotionResult",
    "VisualEvent",
]
