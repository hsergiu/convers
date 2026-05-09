"""Coqui-TTS provider.

The current bundled engine — kept around for v1 compatibility. The plan
points at Piper as the recommended default in §3.3 and §16.9 Phase 3, but
we don't implement that here; a separate ``services/tts/piper.py`` plug-in
lands in Phase 3.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator, Dict, Optional

import numpy as np

from voice_agent.contracts.tts import TTSProvider
from voice_agent.contracts.types import AudioChunk
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


class CoquiTTSProvider:
    """``TTSProvider`` backed by the community-maintained Coqui-TTS fork."""

    name = "coqui"
    streaming = False
    sample_rate = 22050  # default for `tts_models/en/ljspeech/vits`; updated in setup().

    def __init__(self) -> None:
        self._tts: Any = None

    async def setup(self, cfg: Dict[str, Any]) -> None:
        try:
            from TTS.api import TTS
        except ImportError as exc:
            raise RuntimeError("coqui-tts (TTS) is not installed") from exc

        model_name = cfg.get("model_name") or "tts_models/en/ljspeech/vits"
        gpu_pref = (cfg.get("use_gpu") or "auto").lower()
        gpu_enabled = await self._resolve_gpu(gpu_pref)

        loop = asyncio.get_running_loop()
        self._tts = await loop.run_in_executor(
            None,
            lambda: TTS(model_name=model_name, gpu=gpu_enabled),
        )
        try:
            self.sample_rate = int(self._tts.synthesizer.output_sample_rate)
        except AttributeError:
            LOGGER.debug("Coqui TTS synthesizer.output_sample_rate not available; keeping default")
        LOGGER.info(
            "🗣️ Coqui TTS ready (%s, gpu=%s, sr=%d)",
            model_name,
            gpu_enabled,
            self.sample_rate,
        )

    async def _resolve_gpu(self, preference: str) -> bool:
        if preference in {"gpu", "true", "1", "yes"}:
            return True
        if preference == "auto":
            try:
                import torch  # type: ignore

                return bool(torch.cuda.is_available())
            except ImportError:
                return False
            except Exception as exc:  # pragma: no cover
                LOGGER.warning("⚠️ CUDA probe failed (%s); using CPU TTS", exc)
                return False
        return False

    async def synth(self, text: str) -> AudioChunk:
        if not text:
            return AudioChunk(samples=np.zeros(0, dtype=np.float32), sample_rate=self.sample_rate)
        if self._tts is None:
            raise RuntimeError("CoquiTTSProvider.setup() was not awaited")

        loop = asyncio.get_running_loop()
        wav = await loop.run_in_executor(None, lambda: self._tts.tts(text=text))
        samples = np.asarray(wav, dtype=np.float32)
        return AudioChunk(samples=samples, sample_rate=self.sample_rate)

    def synth_stream(self, text_iter: AsyncIterator[str]) -> AsyncIterator[AudioChunk]:
        raise NotImplementedError(
            "Coqui streaming TTS lands in Phase 3; check provider.streaming first."
        )

    async def synth_to_file(self, text: str, file_path: str) -> None:
        if not text or self._tts is None:
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            lambda: self._tts.tts_to_file(text=text, file_path=file_path),
        )

    async def teardown(self) -> None:
        self._tts = None


register_provider("tts", "coqui", CoquiTTSProvider)


_: Optional[TTSProvider] = None  # type: ignore[assignment]


__all__ = ["CoquiTTSProvider"]
