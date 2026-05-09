"""Heuristic voice-emotion provider — no ML deps.

Sketch (deliberately crude, but useful as a sanity baseline before
``wav2vec2`` is wired in):

* RMS energy → quiet/normal/loud band.
* Energy variance over the utterance → flat vs. dynamic delivery.
* Zero-crossing rate → roughly correlates with vocal effort/tension.

Buckets the utterance into one of {neutral, excited, angry, sad,
calm}. The §3.7 plan says emotion *behavior* tuning is the hard part —
the model is one line. Shipping a heuristic baseline lets us A/B
emotion-prompted vs not without forcing a wav2vec2 install on every
deployment.

Per §12.5.4 ``latest()`` is a lock-free snapshot of the most recent
result; ``Brain`` uses that to decorate the next prompt and never
awaits ``detect``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator, Dict, List, Optional

import numpy as np

from voice_agent.contracts.emotion import VoiceEmotionProvider
from voice_agent.contracts.types import EmotionResult
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


_LABELS = ["neutral", "calm", "excited", "angry", "sad"]


class HeuristicEmotionProvider:
    """Energy / variance / ZCR-based emotion sniffer."""

    name = "heuristic"
    labels = list(_LABELS)

    def __init__(self) -> None:
        self._latest: Optional[EmotionResult] = None

    async def setup(self, cfg: Dict[str, Any]) -> None:
        return None

    async def teardown(self) -> None:
        self._latest = None

    async def detect(
        self,
        utterance_audio: np.ndarray,
        sample_rate: int,
    ) -> EmotionResult:
        result = _safe_classify(utterance_audio, sample_rate)
        # Publish the snapshot before returning so any caller racing on
        # ``latest()`` sees the new value.
        self._latest = result
        return result

    def stream(
        self,
        audio_iter: AsyncIterator[np.ndarray],
        sample_rate: int,
    ) -> AsyncIterator[EmotionResult]:
        return self._stream_impl(audio_iter, sample_rate)

    async def _stream_impl(
        self,
        audio_iter: AsyncIterator[np.ndarray],
        sample_rate: int,
    ) -> AsyncIterator[EmotionResult]:
        async for chunk in audio_iter:
            result = await self.detect(chunk, sample_rate)
            yield result

    def latest(self) -> Optional[EmotionResult]:
        return self._latest


_UNKNOWN_RMS = 1e-4
_MIN_SAMPLES_FOR_CLASSIFY = 800  # ~50 ms @ 16 kHz; below this don't bother


def _safe_classify(samples: np.ndarray, sample_rate: int) -> EmotionResult:
    """Wrap ``_classify`` with edge-case guards.

    Silence, NaN, and very-short buffers (``< 50 ms`` at 16 kHz) return
    ``unknown`` so the agent's hint-line suppresses any prefix instead of
    confidently mis-routing the LLM's tone. The plan §3.7 caveat applies:
    "the model is one line; tuning behaviour is the work" — emitting a
    confident wrong label here would be worse than emitting nothing.
    """

    if samples.size == 0:
        return EmotionResult(label="unknown", intensity=0.0, distribution={})

    arr = np.asarray(samples, dtype=np.float32)
    if arr.size < _MIN_SAMPLES_FOR_CLASSIFY:
        return EmotionResult(label="unknown", intensity=0.0, distribution={})
    if not np.all(np.isfinite(arr)):
        return EmotionResult(label="unknown", intensity=0.0, distribution={})

    rms_check = float(np.sqrt(np.mean(np.square(arr))) + 1e-12)
    if rms_check < _UNKNOWN_RMS:
        return EmotionResult(label="unknown", intensity=0.0, distribution={})

    return _classify(arr)


def _classify(samples: np.ndarray) -> EmotionResult:
    rms = float(np.sqrt(np.mean(np.square(samples))) + 1e-9)
    peak = float(np.max(np.abs(samples)) + 1e-9)
    crest = peak / rms  # peak-to-rms — high = transient/staccato

    # Energy variance across the utterance window — at most 10 even-sized
    # buckets, capped by sample count so a short utterance still produces
    # a meaningful ``rel_var`` rather than the degenerate ``var=0`` case.
    bin_count = min(10, samples.size)
    bins = np.array_split(samples, bin_count)
    band_rms = np.array([float(np.sqrt(np.mean(np.square(b))) + 1e-9) for b in bins])
    rel_var = float(np.std(band_rms) / (np.mean(band_rms) + 1e-9))

    # Zero-crossing rate — rough proxy for vocal effort.
    zcr = float(np.mean(np.abs(np.diff(np.sign(samples))) > 0))

    distribution: Dict[str, float] = {
        "neutral": 0.4,
        "calm": 0.0,
        "excited": 0.0,
        "angry": 0.0,
        "sad": 0.0,
    }

    # Loud + dynamic + high crest → excited/angry
    if rms > 0.05 and rel_var > 0.4:
        if zcr > 0.12:
            distribution["angry"] += 0.6
        else:
            distribution["excited"] += 0.6
    # Loud + monotone → angry
    elif rms > 0.05 and rel_var <= 0.25:
        distribution["angry"] += 0.4
    # Quiet + low variance → sad/calm
    elif rms < 0.015:
        if rel_var < 0.25:
            distribution["calm"] += 0.5
        else:
            distribution["sad"] += 0.5
    else:
        distribution["neutral"] += 0.4

    label = max(distribution, key=lambda k: distribution[k])
    intensity = max(0.0, min(1.0, distribution[label] + (rms * 2)))
    # Normalise distribution to sum ~ 1 for downstream consumers.
    total = sum(distribution.values()) or 1.0
    distribution = {k: round(v / total, 3) for k, v in distribution.items()}

    return EmotionResult(label=label, intensity=intensity, distribution=distribution)


register_provider("emotion", "heuristic", HeuristicEmotionProvider)


_: Optional[VoiceEmotionProvider] = None  # type: ignore[assignment]


__all__ = ["HeuristicEmotionProvider"]
