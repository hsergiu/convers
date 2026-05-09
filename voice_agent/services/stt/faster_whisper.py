"""faster-whisper STT provider.

The current bundled engine. Streaming is intentionally NOT implemented in
v1 — see Phase 4 of the plan; ``streaming=False`` is the honest signal.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator, Dict, Optional

import numpy as np

from voice_agent.contracts.stt import STTProvider
from voice_agent.contracts.types import Partial, Transcript
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


class FasterWhisperSTTProvider:
    """``STTProvider`` backed by ``faster-whisper`` (CTranslate2)."""

    name = "faster_whisper"
    sample_rate = 16000
    streaming = False

    def __init__(self) -> None:
        self._model: Any = None
        self._language: Optional[str] = None
        self._transcribe_options: Dict[str, Any] = {}

    async def setup(self, cfg: Dict[str, Any]) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("faster-whisper is not installed") from exc

        model_name = cfg.get("model_name") or cfg.get("model") or "small"
        device = cfg.get("device", "cpu")
        compute_type = cfg.get("compute_type", "int8")
        # ``language=None`` enables Whisper's auto-detect (per §13.4) — pin to
        # ``en`` / ``ro`` only when the deployment knows it's monolingual.
        # Empty strings normalise to None so a config file with
        # ``"language": ""`` doesn't smuggle ``""`` into ``transcribe(language="")``,
        # which whisper rejects with a cryptic message rather than auto-detecting.
        self._language = cfg.get("language") or None
        # English-only checkpoints (``*.en``) cannot transcribe other
        # languages — whisper will hard-crash on the first turn. Catch
        # the mismatch at preflight and refuse to load. Pair
        # ``--language ro`` with ``--stt-model medium`` (or any
        # non-``.en`` variant) on the command line, or change
        # ``stt.model_name`` in models.json.
        if (
            self._language
            and self._language != "en"
            and isinstance(model_name, str)
            and model_name.endswith(".en")
        ):
            raise RuntimeError(
                f"STT model {model_name!r} is English-only but "
                f"stt.language={self._language!r}. Switch to a "
                "multilingual variant (e.g. 'medium', 'large-v3', "
                "'distil-large-v3') via --stt-model or stt.model_name "
                "in models.json."
            )
        # Per-call options forwarded to ``WhisperModel.transcribe``. Common
        # tunables: ``no_speech_threshold`` (default 0.6 — drop segments
        # scoring above this on the silence prob; lower = keep softer
        # speech), ``log_prob_threshold`` (default -1.0 — drop low-confidence
        # decodes; lowering risks hallucinations on silence),
        # ``condition_on_previous_text``, ``vad_filter``. Anything
        # ``faster_whisper.WhisperModel.transcribe`` accepts works.
        opts = cfg.get("transcribe_options") or {}
        if not isinstance(opts, dict):
            LOGGER.warning(
                "stt.transcribe_options must be a dict, got %s — ignoring",
                type(opts).__name__,
            )
            opts = {}
        self._transcribe_options = dict(opts)

        loop = asyncio.get_running_loop()
        self._model = await loop.run_in_executor(
            None,
            lambda: WhisperModel(model_name, device=device, compute_type=compute_type),
        )
        LOGGER.info(
            "🌀 faster-whisper %s ready (device=%s, compute=%s, language=%s, options=%s)",
            model_name,
            device,
            compute_type,
            self._language or "auto",
            self._transcribe_options or "<defaults>",
        )

    async def transcribe(self, audio: np.ndarray) -> Transcript:
        if self._model is None:
            raise RuntimeError("FasterWhisperSTTProvider.setup() was not awaited")

        loop = asyncio.get_running_loop()

        def _decode() -> tuple:
            # ``WhisperModel.transcribe`` returns a *lazy* generator + info.
            # We have to drain the generator inside the executor — otherwise
            # the segment iteration runs on whichever thread `await`s next,
            # which is the asyncio event-loop thread. That silently undoes
            # the offloading.
            segments, info = self._model.transcribe(
                audio, language=self._language, **self._transcribe_options
            )
            text_parts = [seg.text for seg in segments]
            return text_parts, info

        text_parts, info = await loop.run_in_executor(None, _decode)
        text = " ".join(text_parts).strip()
        return Transcript(
            text=text,
            language=getattr(info, "language", self._language or "unknown"),
            confidence=float(getattr(info, "language_probability", 1.0)),
            is_final=True,
        )

    def stream(self, audio_iter: AsyncIterator[np.ndarray]) -> AsyncIterator[Partial]:
        raise NotImplementedError(
            "faster-whisper streaming lands in Phase 4; check provider.streaming first."
        )

    async def teardown(self) -> None:
        self._model = None


register_provider("stt", "faster_whisper", FasterWhisperSTTProvider)


_: Optional[STTProvider] = None  # type: ignore[assignment]


__all__ = ["FasterWhisperSTTProvider"]
