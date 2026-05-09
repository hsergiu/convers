"""Silero VAD provider.

Wraps the ``silero-vad`` package behind ``voice_agent.contracts.vad.VADProvider``.
Loading the model happens in ``setup()`` so the registry can resolve the
class without dragging the model into RAM during smoke tests.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional

import numpy as np

from voice_agent.contracts.vad import VADProvider
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


class SileroVADProvider:
    """``VADProvider`` backed by ``silero-vad``."""

    name = "silero"
    sample_rate = 16000

    def __init__(self) -> None:
        self._model: Any = None
        self._onnx: bool = False

    async def setup(self, cfg: Dict[str, Any]) -> None:
        try:
            from silero_vad import load_silero_vad
        except ImportError as exc:
            raise RuntimeError("silero-vad is not installed") from exc

        self._onnx = bool(cfg.get("onnx", False))
        loop = asyncio.get_running_loop()
        # silero-vad's loader does network/disk work — run it off the loop.
        self._model = await loop.run_in_executor(None, lambda: load_silero_vad(onnx=self._onnx))
        LOGGER.info("🔉 Silero VAD ready (onnx=%s)", self._onnx)

    async def is_speech(self, frame: np.ndarray) -> bool:
        if self._model is None:
            raise RuntimeError("SileroVADProvider.setup() was not awaited")
        # Silero expects torch tensors in many wrappers; the higher-level
        # ``silero_vad`` package exposes a callable that accepts numpy arrays
        # along with a sample rate and returns a probability.
        prob = float(self._model(frame, self.sample_rate))
        return prob >= 0.5

    async def teardown(self) -> None:
        self._model = None


# Self-register with the registry at import time.
register_provider("vad", "silero", SileroVADProvider)


# Sanity: declare conformance to the runtime-checkable Protocol.
_: Optional[VADProvider] = None  # type: ignore[assignment]


__all__ = ["SileroVADProvider"]
