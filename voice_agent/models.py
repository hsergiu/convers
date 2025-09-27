"""Model loading and inference helpers for the hybrid voice agent."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from typing import Any, Dict, List, Optional

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:
    try:
        from torch.utils import _pytree as _torch_pytree
    except Exception:
        _torch_pytree = None
    else:
        if hasattr(_torch_pytree, "_register_pytree_node") and not hasattr(_torch_pytree, "register_pytree_node"):
            def _register_pytree_node_shim(node_type, flatten_fn, unflatten_fn, *_, **__):
                return _torch_pytree._register_pytree_node(node_type, flatten_fn, unflatten_fn)
            _torch_pytree.register_pytree_node = _register_pytree_node_shim  # type: ignore[attr-defined]

try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    WhisperModel = None
    FASTER_WHISPER_AVAILABLE = False

try:
    import whisper as standard_whisper
    WHISPER_STANDARD_AVAILABLE = True
except ImportError:
    standard_whisper = None  # type: ignore
    WHISPER_STANDARD_AVAILABLE = False

try:
    import silero_vad
    from silero_vad import load_silero_vad
    SILERO_AVAILABLE = True
except ImportError:
    silero_vad = None  # type: ignore
    load_silero_vad = None  # type: ignore
    SILERO_AVAILABLE = False

try:
    from TTS.api import TTS
    COQUI_TTS_AVAILABLE = True
except ImportError:
    TTS = None  # type: ignore
    COQUI_TTS_AVAILABLE = False

from voice_agent.config import LLMConfig, ModelConfig, STTConfig, TTSConfig, VADConfig

LOGGER = logging.getLogger(__name__)


class ModelManager:
    """Owns ML models and exposes inference helpers."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.stt_backend: str = ""
        self.vad_backend: str = ""
        self.tts_backend: str = ""

        self.whisper_model: Any = None
        self.vad_model: Any = None
        self.tts: Any = None

        self.llm_priority_models: List[str] = self._normalize_priority_models(config.llm)
        self.llm_request_payload: Dict[str, Any] = deepcopy(config.llm.request_payload)
        self.llm_request_url: str = config.llm.request_url
        self.llm_timeout: float = float(config.llm.timeout)
        self.llm_headers: Dict[str, str] = dict(config.llm.headers or {})

        self.stt_config: STTConfig = config.stt
        self.vad_config: VADConfig = config.vad
        self.tts_config: TTSConfig = config.tts

    @staticmethod
    def _normalize_priority_models(llm_config: LLMConfig) -> List[str]:
        models = [entry for entry in llm_config.priority_models if entry]
        if not models:
            models = [
                "llama3:8b",
                "llama3:8b-instruct",
                "llama3.1:8b-instruct",
            ]
        return models

    def load_all(self) -> None:
        tasks = {
            "stt": self._load_stt,
            "vad": self._load_vad,
            "tts": self._load_tts,
        }

        errors: Dict[str, Exception] = {}

        with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
            futures = {executor.submit(func): name for name, func in tasks.items()}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    future.result()
                except Exception as exc:  # pragma: no cover - startup critical
                    errors[name] = exc

        if errors:
            for name, exc in errors.items():
                LOGGER.error("❌ Failed to load %s model: %s", name.upper(), exc)
            raise RuntimeError(
                "Model initialization failed for: " + ", ".join(sorted(errors.keys()))
            )

    # Speech-to-text -----------------------------------------------------------------
    def _load_stt(self) -> None:
        start = time.perf_counter()
        provider = (self.stt_config.provider or "auto").lower()
        chosen = provider

        if provider == "auto":
            if FASTER_WHISPER_AVAILABLE:
                chosen = "faster_whisper"
            elif WHISPER_STANDARD_AVAILABLE:
                chosen = "whisper"
            else:
                chosen = ""

        if chosen == "faster_whisper" and not FASTER_WHISPER_AVAILABLE:
            if WHISPER_STANDARD_AVAILABLE:
                LOGGER.warning("⚠️ faster-whisper requested but not installed; falling back to standard Whisper")
                chosen = "whisper"
            else:
                raise RuntimeError("faster-whisper backend requested but not available")

        if chosen == "faster_whisper":
            model_name = self.stt_config.model_name or "small"
            device = self.stt_config.device or "cpu"
            compute_type = self.stt_config.compute_type or "int8"
            self.whisper_model = WhisperModel(model_name, device=device, compute_type=compute_type)
            self.stt_backend = "faster_whisper"
            LOGGER.info(
                "🌀 faster-whisper %s (device=%s, compute=%s) ready in %.2fs",
                model_name,
                device,
                compute_type,
                time.perf_counter() - start,
            )
        elif chosen == "whisper":
            if not WHISPER_STANDARD_AVAILABLE:
                raise RuntimeError("Standard Whisper backend requested but not available")
            model_name = self.stt_config.model_name or "small"
            device = self.stt_config.device or "cpu"
            self.whisper_model = standard_whisper.load_model(model_name, device=device)
            self.stt_backend = "whisper"
            LOGGER.info(
                "📝 standard Whisper %s (device=%s) ready in %.2fs",
                model_name,
                device,
                time.perf_counter() - start,
            )
        else:
            raise RuntimeError("Whisper not available")

    # Voice activity detection --------------------------------------------------------
    def _load_vad(self) -> None:
        start = time.perf_counter()
        provider = (self.vad_config.provider or "silero").lower()
        if provider == "auto":
            provider = "silero"

        if provider == "silero" and SILERO_AVAILABLE:
            self.vad_model = load_silero_vad(onnx=bool(self.vad_config.onnx))
            self.vad_backend = "silero"
            LOGGER.info(
                "🔉 Silero VAD ready in %.2fs (onnx=%s)",
                time.perf_counter() - start,
                bool(self.vad_config.onnx),
            )
        else:
            raise RuntimeError("Silero VAD not available")

    # Text-to-speech -----------------------------------------------------------------
    def _load_tts(self) -> None:
        if self.tts is not None:
            return

        if not COQUI_TTS_AVAILABLE:
            raise RuntimeError("TTS not available")

        start = time.perf_counter()
        model_name = self.tts_config.model_name or "tts_models/en/ljspeech/vits"
        gpu_pref = (self.tts_config.use_gpu or "auto").lower()
        gpu_enabled, backend = self._resolve_tts_gpu(gpu_pref)
        LOGGER.info("🗣️ Initializing TTS model %s (%s backend)...", model_name, backend)
        self.tts = TTS(model_name=model_name, gpu=gpu_enabled)
        self.tts_backend = backend
        LOGGER.info(
            "🗣️ TTS model ready (%s backend) in %.2fs",
            backend,
            time.perf_counter() - start,
        )

    def _resolve_tts_gpu(self, preference: str) -> (bool, str):
        if preference == "auto":
            if TORCH_AVAILABLE:
                try:
                    gpu_enabled = torch.cuda.is_available()
                    if gpu_enabled:
                        return True, "GPU"
                    LOGGER.warning("⚠️ CUDA not available, using CPU TTS")
                except Exception as exc:
                    LOGGER.warning("⚠️ CUDA probe failed (%s), using CPU TTS", exc)
            else:
                LOGGER.warning("⚠️ Torch not installed, using CPU TTS")
            return False, "CPU"
        if preference in {"gpu", "true", "1", "yes"}:
            if not TORCH_AVAILABLE:
                LOGGER.warning("⚠️ GPU TTS requested but torch not installed; using CPU fallback")
                return False, "CPU"
            return True, "GPU"
        return False, "CPU"

    # Inference helpers --------------------------------------------------------------
    def transcribe(self, audio) -> Optional[str]:
        start = time.time()
        if self.stt_backend == "faster_whisper":
            segments, _ = self.whisper_model.transcribe(audio, language="en")
            text = " ".join(segment.text for segment in segments).strip()
        elif self.stt_backend == "whisper":
            result = self.whisper_model.transcribe(audio, fp16=False, language="en")
            text = result.get("text", "").strip()
        else:
            raise RuntimeError("Speech-to-text backend is not initialized")
        LOGGER.info("🎯 Transcription: %.3fs", time.time() - start)
        return text or None

    def speak_to_file(self, text: str, file_path: str) -> None:
        if not text:
            return
        if self.tts is None:
            self._load_tts()
        self.tts.tts_to_file(text=text, file_path=file_path)

    def query_with_rust(self, rust_client: Any, prompt: str) -> Optional[str]:
        start = time.time()
        for model in self.llm_priority_models:
            try:
                response = rust_client.query_ollama(model, prompt)
            except Exception as exc:  # pragma: no cover - debug log only
                LOGGER.debug("Model %s failed: %s", model, exc)
                continue
            if response and response.strip():
                LOGGER.info("🦀 Rust LLM query (%s): %.3fs", model, time.time() - start)
                return response.strip()
        return "Sorry, I couldn't process that request."

    def query_over_http(
        self,
        prompt: str,
        messages: Optional[List[Dict[str, str]]] = None,
    ) -> Optional[str]:
        start = time.time()
        payload = deepcopy(self.llm_request_payload)
        payload["prompt"] = prompt
        payload.setdefault("stream", False)
        payload.setdefault("options", {"temperature": 0.7, "max_tokens": 150})
        if messages:
            payload["messages"] = messages

        if not self.llm_request_url:
            raise ValueError("LLM request URL is not configured")

        import requests

        try:
            response = requests.post(
                self.llm_request_url,
                json=payload,
                headers=self.llm_headers or None,
                timeout=self.llm_timeout,
            )
        except Exception as exc:
            LOGGER.error("❌ Python LLM query failed: %s", exc)
            return None

        if response.status_code == 200:
            result = response.json()
            reply = result.get("response", "").strip()
            LOGGER.info(
                "🐍 Python LLM query (%s): %.3fs",
                payload.get("model", "unknown"),
                time.time() - start,
            )
            return reply or "I didn't understand that."

        LOGGER.warning("⚠️ LLM HTTP response %s", response.status_code)
        return "Sorry, I'm having connection issues."


__all__ = ["ModelManager", "TORCH_AVAILABLE"]
