"""wav2vec2-based voice-emotion provider (lazy import).

Per `MODULARIZATION_PLAN.md` §3.7 — the canonical recommendation is the
HuggingFace ``superb/wav2vec2-base-superb-er`` (small, ~94 MB) or the
larger ``audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim``.

This provider lazy-imports ``transformers`` + ``torch`` so a
``pip install voice_agent[emotion]`` is opt-in. Setup logs the load path
+ chosen labels; ``detect`` runs in the executor (model inference is
CPU/GPU heavy; never block the asyncio loop).

The ``latest()`` snapshot is updated on every successful ``detect`` call
so the agent can read it without awaiting (per §12.5.4 non-blocking
auxiliary contract).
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


_DEFAULT_MODEL = "superb/wav2vec2-base-superb-er"


class Wav2Vec2EmotionProvider:
    name = "wav2vec2"
    labels: List[str] = []

    def __init__(self) -> None:
        self._processor: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._sample_rate: int = 16000
        self._latest: Optional[EmotionResult] = None
        self._id2label: Dict[int, str] = {}

    async def setup(self, cfg: Dict[str, Any]) -> None:
        try:
            import torch  # type: ignore
            from transformers import (  # type: ignore
                AutoModelForAudioClassification,
                AutoFeatureExtractor,
            )
        except ImportError as exc:
            raise RuntimeError(
                "wav2vec2 emotion requires `transformers` and `torch` "
                "(pip install transformers torch)"
            ) from exc

        model_name = cfg.get("model_name") or _DEFAULT_MODEL
        device_pref = (cfg.get("device") or "auto").lower()
        if device_pref == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = device_pref

        loop = asyncio.get_running_loop()

        def _load() -> tuple:
            extractor = AutoFeatureExtractor.from_pretrained(model_name)
            model = AutoModelForAudioClassification.from_pretrained(model_name).to(
                self._device
            )
            model.eval()
            return extractor, model

        self._processor, self._model = await loop.run_in_executor(None, _load)
        # ``id2label`` lives on the model config — read once, freeze.
        cfg_obj = self._model.config
        self._id2label = dict(
            getattr(cfg_obj, "id2label", {i: str(i) for i in range(int(cfg_obj.num_labels))})
        )
        self.labels = list(self._id2label.values())
        LOGGER.info(
            "🎭 wav2vec2 emotion ready (model=%s, device=%s, labels=%d)",
            model_name,
            self._device,
            len(self.labels),
        )

    async def teardown(self) -> None:
        self._model = None
        self._processor = None
        self._latest = None

    async def detect(
        self,
        utterance_audio: np.ndarray,
        sample_rate: int,
    ) -> EmotionResult:
        if self._model is None or self._processor is None:
            raise RuntimeError("Wav2Vec2EmotionProvider.setup() was not awaited")
        if utterance_audio.size == 0:
            result = EmotionResult(label="unknown", intensity=0.0)
            self._latest = result
            return result

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            self._infer_sync,
            utterance_audio.astype(np.float32, copy=False),
            sample_rate,
        )
        self._latest = result
        return result

    def _infer_sync(self, audio: np.ndarray, sample_rate: int) -> EmotionResult:
        import torch  # type: ignore

        # The HF feature extractor's ``sampling_rate`` argument is metadata
        # used to validate the input — it does NOT resample. If the caller
        # ever feeds non-16 kHz audio (browser-as-client phone transport,
        # 48 kHz capture cards), resample explicitly via numpy linear
        # interpolation rather than letting the extractor warn-and-mangle.
        target_sr = 16000
        if sample_rate and sample_rate != target_sr:
            audio = _resample_linear(audio, src_sr=sample_rate, dst_sr=target_sr)
        inputs = self._processor(
            audio,
            sampling_rate=target_sr,
            return_tensors="pt",
        )
        input_values = inputs["input_values"].to(self._device)
        with torch.no_grad():
            logits = self._model(input_values).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        idx = int(np.argmax(probs))
        label = self._id2label.get(idx, str(idx))
        distribution = {self._id2label.get(i, str(i)): float(p) for i, p in enumerate(probs)}
        return EmotionResult(
            label=label,
            intensity=float(probs[idx]),
            distribution=distribution,
        )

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
            yield await self.detect(chunk, sample_rate)

    def latest(self) -> Optional[EmotionResult]:
        return self._latest


def _resample_linear(audio: np.ndarray, *, src_sr: int, dst_sr: int) -> np.ndarray:
    """Cheap linear-interpolation resampler.

    Good enough for emotion classification (the model is robust to mild
    aliasing). For STT we'd reach for ``torchaudio.functional.resample``
    instead, but we don't want torchaudio as a hard dep just for emotion.
    """

    if src_sr == dst_sr or audio.size == 0:
        return audio
    duration = audio.size / float(src_sr)
    n_out = max(1, int(round(duration * dst_sr)))
    src_x = np.linspace(0.0, duration, num=audio.size, endpoint=False)
    dst_x = np.linspace(0.0, duration, num=n_out, endpoint=False)
    return np.interp(dst_x, src_x, audio).astype(np.float32, copy=False)


register_provider("emotion", "wav2vec2", Wav2Vec2EmotionProvider)


_: Optional[VoiceEmotionProvider] = None  # type: ignore[assignment]


__all__ = ["Wav2Vec2EmotionProvider"]
