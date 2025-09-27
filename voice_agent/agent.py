"""Main runtime for the hybrid voice agent."""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np

from voice_agent.config import ModelConfig
from voice_agent.models import ModelManager
from voice_agent.memory import ConversationMemory

logger = logging.getLogger(__name__)

# Optional Torch is still imported in voice_agent.models to probe CUDA

FORCE_PY_AUDIO = os.getenv("VOICE_AGENT_FORCE_PYTHON_AUDIO", "").lower() in {"1", "true", "yes"}
audio_processor = None

if not FORCE_PY_AUDIO:
    try:
        import audio_processor  # type: ignore
    except ImportError:
        audio_processor = None  # type: ignore

if audio_processor is not None:
    RUST_AVAILABLE = True
    logger.info("✅ Using Rust-accelerated audio processing")
else:
    RUST_AVAILABLE = False
    if FORCE_PY_AUDIO:
        logger.info("♻️ Using pure Python audio path (VOICE_AGENT_FORCE_PYTHON_AUDIO enabled)")
    else:
        logger.warning("⚠️ Rust extension not available, using pure Python")

    import sounddevice as sd  # type: ignore


class HybridVoiceAgent:
    """Coordinate audio IO, ML models, and conversation flow."""

    def __init__(self, model_config: Optional[ModelConfig] = None):
        self.model_config = model_config or ModelConfig()
        self.models = ModelManager(self.model_config)

        self.sample_rate = 16000
        self.chunk_duration = 0.1 if RUST_AVAILABLE else 0.5
        self.chunk_size = int(self.sample_rate * self.chunk_duration)

        # Streaming thresholds (tuned empirically)
        agent_settings_raw = getattr(self.model_config, "extras", {}) if self.model_config else {}
        agent_settings = agent_settings_raw.get("agent", {}) if isinstance(agent_settings_raw, dict) else {}
        if not isinstance(agent_settings, dict):
            agent_settings = {}

        config_energy_threshold = agent_settings.get("energy_threshold")
        env_energy_threshold = os.getenv("VOICE_AGENT_ENERGY_THRESHOLD")
        if env_energy_threshold is not None:
            self.energy_threshold = float(env_energy_threshold)
        elif config_energy_threshold is not None:
            self.energy_threshold = float(config_energy_threshold)
        else:
            self.energy_threshold = 0.015

        self.silence_timeout = 0.4
        base_min_duration = float(os.getenv("VOICE_AGENT_MIN_UTTERANCE_DURATION", "0.3"))

        self.interrupt_min_duration = float(agent_settings.get("interrupt_min_duration", 1.0))
        self.post_speech_grace = float(agent_settings.get("post_speech_grace", 0.5))
        self.min_utterance_duration = max(base_min_duration, self.interrupt_min_duration)
        self.energy_multiplier = float(os.getenv("VOICE_AGENT_ENERGY_MULTIPLIER", "3.0"))
        self.ambient_alpha = float(os.getenv("VOICE_AGENT_AMBIENT_ALPHA", "0.05"))
        self._ambient_energy: Optional[float] = None
        self.duplicate_window = float(os.getenv("VOICE_AGENT_DUPLICATE_WINDOW", "2.0"))
        self._last_user_text: Optional[str] = None
        self._last_user_timestamp = 0.0
        self._last_response_text: Optional[str] = None
        self._last_response_timestamp = 0.0

        self.tts_executor = None if RUST_AVAILABLE else ThreadPoolExecutor(max_workers=1)
        self._active_tts_future = None
        self._tts_playing = False

        memory_limit = int(float(os.getenv("VOICE_AGENT_MEMORY_CHAR_LIMIT", "4000")))
        system_prompt = os.getenv("VOICE_AGENT_SYSTEM_PROMPT", "").strip() or None
        self.memory = ConversationMemory(max_chars=memory_limit, system_prompt=system_prompt)

        # Initialize Rust or Python audio processor
        if RUST_AVAILABLE:
            logger.info("🦀 Initializing Rust audio interfaces...")
            self.audio_buffer = audio_processor.AudioBuffer(  # type: ignore[attr-defined]
                self.sample_rate,
                self.chunk_size,
            )
            self.http_client = audio_processor.FastHttpClient()  # type: ignore[attr-defined]
            try:
                logger.info("🦀 Starting Rust audio stream...")
                self.audio_buffer.start_stream()
                logger.info("🦀 Rust audio stream ready")
            except Exception as exc:
                logger.error("❌ Failed to start Rust audio stream: %s", exc)
                raise
        else:
            self.audio_buffer = None
            self.http_client = None

        # Load all ML models up-front for consistent runtime behavior
        logger.info("📥 Loading core ML models...")
        self.models.load_all()
        logger.info("✅ Core models ready")

        if logger.isEnabledFor(logging.INFO):
            logger.info(
                "Model backends → VAD: %s | STT: %s | TTS: %s",
                self.models.vad_backend or "unknown",
                self.models.stt_backend or "unknown",
                self.models.tts_backend or (self.models.tts_config.provider or "unknown"),
            )

    # Audio capture -----------------------------------------------------------------
    def _record_audio_rust(self) -> Optional[np.ndarray]:
        try:
            start = time.time()
            audio_chunk = self.audio_buffer.record_chunk()
            processed_audio = self.audio_buffer.preprocess_for_vad(audio_chunk)
            logger.debug("🦀 Rust audio recording: %.3fs", time.time() - start)
            return np.array(processed_audio)
        except Exception as exc:
            logger.error("❌ Rust audio recording failed: %s", exc)
            return None

    def _record_audio_python(self) -> Optional[np.ndarray]:
        try:
            start = time.time()
            audio = sd.rec(self.chunk_size, samplerate=self.sample_rate, channels=1, dtype="float32")  # type: ignore[name-defined]
            sd.wait()  # type: ignore[name-defined]
            logger.debug("🐍 Python audio recording: %.3fs", time.time() - start)
            return audio.squeeze()
        except Exception as exc:
            logger.error("❌ Python audio recording failed: %s", exc)
            return None

    # LLM ---------------------------------------------------------------------------
    def _query_llm(self, prompt: str) -> Optional[str]:
        formatted_prompt = self.memory.to_formatted_prompt()
        if RUST_AVAILABLE and self.http_client is not None:
            return self.models.query_with_rust(self.http_client, formatted_prompt)
        return self.models.query_over_http(
            formatted_prompt,
            messages=self.memory.as_chat_messages(),
        )

    # STT ---------------------------------------------------------------------------
    def _transcribe_audio(self, audio: np.ndarray) -> Optional[str]:
        try:
            return self.models.transcribe(audio)
        except Exception as exc:
            logger.error("❌ Transcription failed: %s", exc)
            return None

    # TTS ---------------------------------------------------------------------------
    def _speak_text_rust(self, text: str):
        self._start_tts_playback()
        try:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                temp_path = Path(tmp_file.name)
            self.models.speak_to_file(text=text, file_path=str(temp_path))

            import soundfile as sf  # type: ignore
            audio_data, sample_rate = sf.read(temp_path, dtype="float32")
            try:
                if audio_data.ndim > 1:
                    audio_data = np.mean(audio_data, axis=1)
                audio_array = np.asarray(audio_data, dtype=np.float32)
                playback_rate = int(sample_rate)
                self.audio_buffer.play_audio(audio_array, playback_rate)
                expected_duration = float(len(audio_array)) / playback_rate if playback_rate else 0.0
                logger.info("🦀 Rust TTS queued %.2fs of audio", expected_duration)
            finally:
                try:
                    temp_path.unlink(missing_ok=True)
                except Exception:
                    pass
        except Exception as exc:
            logger.error("❌ Rust speech playback failed: %s", exc)
            self._finish_tts_playback()
            self._speak_text_python(text)

    def _speak_text_python(self, text: str):
        self._start_tts_playback()
        try:
            temp_path = Path("temp_speech.wav")
            self.models.speak_to_file(text=text, file_path=str(temp_path))
            import pygame  # type: ignore
            pygame.mixer.music.load(str(temp_path))
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            logger.info("🐍 Python TTS playback complete")
        except Exception as exc:
            logger.error("❌ Python speech failed: %s", exc)
        finally:
            self._finish_tts_playback()

    def _speak_text_async(self, text: str):
        if not text:
            return
        if self.tts_executor is None:
            if RUST_AVAILABLE:
                self._speak_text_rust(text)
            else:
                self._speak_text_python(text)
            return

        def task():
            if RUST_AVAILABLE:
                self._speak_text_rust(text)
            else:
                self._speak_text_python(text)

        self._active_tts_future = self.tts_executor.submit(task)

    def _update_tts_state(self):
        if not self._tts_playing or self.audio_buffer is None:
            return
        try:
            active = self.audio_buffer.is_playback_active()
        except Exception:  # pragma: no cover - debug aid
            logger.debug("⚠️ Failed to poll playback state", exc_info=True)
            active = False
        if not active:
            self._finish_tts_playback()

    # Conversation flow -------------------------------------------------------------
    def _process_text(self, text: str, *, log_user: bool = True) -> bool:
        if log_user:
            self._register_user_message(text)
        lower_text = text.lower()
        if any(cmd in lower_text for cmd in ["exit", "quit", "goodbye", "stop"]):
            logger.info("👋 Goodbye!")
            self._speak_text_async("Goodbye!")
            self.memory.add_assistant("Goodbye!")
            return True

        response = self._query_llm(text)
        if response:
            normalized = response.strip().lower()
            now = time.time()
            if (
                normalized
                and self._last_response_text == normalized
                and now - self._last_response_timestamp < self.duplicate_window
            ):
                logger.info(
                    "🔁 Skipping duplicate response (%.2fs window)",
                    now - self._last_response_timestamp,
                )
                return False
            self._last_response_text = normalized
            self._last_response_timestamp = now
            logger.info("🤖 AI: %s", response)
            self._speak_text_async(response)
            self.memory.add_assistant(response)
        return False

    def _register_user_message(self, text: str) -> None:
        logger.info("👤 You: %s", text)
        self.memory.add_user(text)

    def _handle_utterance(self, audio: np.ndarray) -> bool:
        if audio.size == 0:
            return False
        total_start = time.time()
        text = self._transcribe_audio(audio)
        if not text:
            return False

        normalized = text.strip().lower()
        now = time.time()
        if (
            normalized
            and self._last_user_text == normalized
            and now - self._last_user_timestamp < self.duplicate_window
        ):
            logger.info(
                "🔁 Skipping duplicate utterance (%.2fs window)",
                now - self._last_user_timestamp,
            )
            return False

        self._register_user_message(text)
        self._last_user_text = normalized
        self._last_user_timestamp = now

        should_stop = self._process_text(text, log_user=False)
        logger.info("⚡ Turn time: %.3fs", time.time() - total_start)
        return should_stop

    # Streaming loop ----------------------------------------------------------------
    def _run_streaming_loop(self):
        aggregator: List[np.ndarray] = []
        speaking = False
        last_voice_time = 0.0
        utterance_samples = 0
        max_utterance_samples = int(self.sample_rate * 15)
        min_utterance_samples = int(self.sample_rate * self.min_utterance_duration)
        interrupt_min_samples = int(self.sample_rate * self.interrupt_min_duration)
        interrupt_samples = 0
        finalization_timeout = self.silence_timeout + self.post_speech_grace

        logger.info("🎙️ Listening for speech... Press Ctrl+C to exit.")

        while True:
            chunk = self.audio_buffer.record_chunk()
            chunk_np = np.asarray(chunk, dtype=np.float32)

            try:
                vad_chunk = self.audio_buffer.preprocess_for_vad(chunk)
                vad_np = np.asarray(vad_chunk, dtype=np.float32)
            except Exception as exc:
                logger.debug("VAD preprocessing failed (%s); falling back to raw chunk", exc)
                vad_np = chunk_np

            self._update_tts_state()

            if chunk_np.size == 0:
                continue

            energy_raw = float(np.sqrt(np.mean(np.square(chunk_np))))
            peak_raw = float(np.max(np.abs(chunk_np)))
            energy_vad = float(np.sqrt(np.mean(np.square(vad_np)))) if vad_np.size else 0.0
            peak_vad = float(np.max(np.abs(vad_np))) if vad_np.size else 0.0
            now = time.time()

            if self._ambient_energy is None:
                self._ambient_energy = energy_raw
            else:
                if not speaking or energy_raw <= self.energy_threshold:
                    self._ambient_energy = (
                        (1.0 - self.ambient_alpha) * self._ambient_energy
                        + self.ambient_alpha * energy_raw
                    )

            ambient_energy = self._ambient_energy if self._ambient_energy is not None else 0.0
            dynamic_threshold = max(self.energy_threshold, ambient_energy * self.energy_multiplier)

            if self._tts_playing:
                if energy_raw > dynamic_threshold:
                    aggregator.append(chunk_np)
                    utterance_samples += chunk_np.size
                    speaking = True
                    last_voice_time = now
                    interrupt_samples += chunk_np.size

                    if utterance_samples > max_utterance_samples:
                        while utterance_samples > max_utterance_samples and aggregator:
                            removed = aggregator.pop(0)
                            utterance_samples -= removed.size

                    if interrupt_samples >= interrupt_min_samples:
                        duration_sec = interrupt_samples / float(self.sample_rate)
                        logger.info("✋ Interrupting playback after %.2fs of detected speech", duration_sec)
                        self._finish_tts_playback()
                        interrupt_samples = 0
                    continue
                if now - last_voice_time > finalization_timeout:
                    aggregator.clear()
                    utterance_samples = 0
                    speaking = False
                    interrupt_samples = 0
                else:
                    interrupt_samples = max(0, interrupt_samples - chunk_np.size // 2)
                continue

            if energy_raw > dynamic_threshold:
                aggregator.append(chunk_np)
                utterance_samples += chunk_np.size
                speaking = True
                last_voice_time = now

                if utterance_samples > max_utterance_samples:
                    while utterance_samples > max_utterance_samples and aggregator:
                        removed = aggregator.pop(0)
                        utterance_samples -= removed.size

            elif speaking:
                aggregator.append(chunk_np)
                utterance_samples += chunk_np.size
                if now - last_voice_time > finalization_timeout:
                    utterance = np.concatenate(aggregator) if aggregator else np.array([], dtype=np.float32)
                    aggregator.clear()
                    utterance_samples = 0
                    interrupt_samples = 0
                    speaking = False

                    if utterance.size >= min_utterance_samples:
                        if self._handle_utterance(utterance):
                            break
            else:
                if aggregator:
                    aggregator.clear()
                    utterance_samples = 0

    # Blocking loop -----------------------------------------------------------------
    def _run_blocking_loop(self):
        while True:
            total_start = time.time()
            audio = self._record_audio_rust() if RUST_AVAILABLE else self._record_audio_python()
            if audio is None:
                continue
            text = self._transcribe_audio(audio)
            if not text:
                continue
            should_stop = self._process_text(text)
            logger.info("⚡ Total response time: %.3fs", time.time() - total_start)
            if should_stop:
                break

    # Playback state ----------------------------------------------------------------
    def _start_tts_playback(self):
        if self.audio_buffer is not None:
            try:
                self.audio_buffer.stop_playback()
            except Exception:
                logger.debug("⚠️ Failed to stop playback before TTS", exc_info=True)
            try:
                self.audio_buffer.clear_buffer()
            except Exception:
                logger.debug("⚠️ Failed to clear buffer before TTS playback", exc_info=True)
        self._tts_playing = True

    def _finish_tts_playback(self):
        if not self._tts_playing:
            return
        self._tts_playing = False
        if self.audio_buffer is not None:
            try:
                self.audio_buffer.stop_playback()
            except Exception:
                logger.debug("⚠️ Failed to stop playback", exc_info=True)
            try:
                self.audio_buffer.clear_buffer()
            except Exception:
                logger.debug("⚠️ Failed to clear buffer after TTS playback", exc_info=True)
        if not RUST_AVAILABLE:
            try:
                import pygame  # type: ignore
                if pygame.mixer.get_init():
                    pygame.mixer.music.stop()
            except Exception:
                logger.debug("⚠️ Failed to stop fallback audio", exc_info=True)

    # Shutdown ----------------------------------------------------------------------
    def _shutdown(self):
        self._finish_tts_playback()
        if RUST_AVAILABLE and self.audio_buffer is not None:
            try:
                self.audio_buffer.stop_stream()
            except Exception as exc:
                logger.debug("⚠️ Failed to stop Rust stream cleanly: %s", exc)
        if self.tts_executor is not None:
            self.tts_executor.shutdown(wait=False)

    def run(self):
        logger.info("🚀 Starting Hybrid Voice Agent...")
        logger.info("🦀 Rust acceleration: %s", "✅ Enabled" if RUST_AVAILABLE else "❌ Disabled")
        try:
            if RUST_AVAILABLE:
                self._run_streaming_loop()
            else:
                self._run_blocking_loop()
        except KeyboardInterrupt:
            logger.info("🛑 Interrupted by user")
        except Exception as exc:
            logger.error("❌ Unexpected error: %s", exc)
        finally:
            self._shutdown()


__all__ = ["HybridVoiceAgent", "RUST_AVAILABLE"]
