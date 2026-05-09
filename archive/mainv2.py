#!/usr/bin/env python3
"""
Hybrid Python+Rust Voice Agent
Uses Rust for audio processing, Python for ML models
"""

import os
import sys
import time
import logging
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor

LOG_LEVEL = os.getenv("VOICE_AGENT_LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO))

try:
    import numpy as np
except ImportError as exc:
    raise ImportError("numpy is required for the hybrid voice agent") from exc

# Optional torch for CUDA detection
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
            # Shim the modern pytree registration API expected by transformers on older torch builds.
            def _register_pytree_node_shim(node_type, flatten_fn, unflatten_fn, *_, **__):
                return _torch_pytree._register_pytree_node(node_type, flatten_fn, unflatten_fn)  # type: ignore[attr-defined]

            _torch_pytree.register_pytree_node = _register_pytree_node_shim  # type: ignore[attr-defined]

# Try to import Rust extension, fallback to pure Python
FORCE_PY_AUDIO = os.getenv("VOICE_AGENT_FORCE_PYTHON_AUDIO", "").lower() in {"1", "true", "yes"}
audio_processor = None

if not FORCE_PY_AUDIO:
    try:
        import audio_processor  # type: ignore[assignment]
    except ImportError:
        audio_processor = None

if audio_processor is not None:
    RUST_AVAILABLE = True
    print("✅ Using Rust-accelerated audio processing")
else:
    RUST_AVAILABLE = False
    if FORCE_PY_AUDIO:
        print("♻️ Using pure Python audio path (VOICE_AGENT_FORCE_PYTHON_AUDIO enabled)")
    else:
        print("⚠️ Rust extension not available, using pure Python")

    # Fallback imports
    import sounddevice as sd
    import requests

# ML model imports (still Python)
try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    try:
        import whisper
        WHISPER_AVAILABLE = "standard"
    except ImportError:
        WHISPER_AVAILABLE = False

try:
    import silero_vad
    from silero_vad import load_silero_vad, get_speech_timestamps
    VAD_AVAILABLE = True
except ImportError:
    VAD_AVAILABLE = False

try:
    from TTS.api import TTS
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False

logger = logging.getLogger(__name__)

class HybridVoiceAgent:
    def __init__(self):
        self.sample_rate = 16000
        self.chunk_duration = 0.1 if RUST_AVAILABLE else 0.5
        self.chunk_size = int(self.sample_rate * self.chunk_duration)

        # Streaming thresholds (tuned empirically)
        self.energy_threshold = float(os.getenv("VOICE_AGENT_ENERGY_THRESHOLD", "0.015"))
        self.silence_timeout = 0.4
        base_min_duration = float(os.getenv("VOICE_AGENT_MIN_UTTERANCE_DURATION", "0.3"))
        self.interrupt_min_duration = float(os.getenv("VOICE_AGENT_INTERRUPT_MIN_DURATION", "1.0"))
        self.min_utterance_duration = max(base_min_duration, self.interrupt_min_duration)
        self.energy_multiplier = float(os.getenv("VOICE_AGENT_ENERGY_MULTIPLIER", "3.0"))
        self.ambient_alpha = float(os.getenv("VOICE_AGENT_AMBIENT_ALPHA", "0.05"))
        self._ambient_energy: Optional[float] = None
        self.duplicate_window = float(os.getenv("VOICE_AGENT_DUPLICATE_WINDOW", "2.0"))
        self._last_user_text: Optional[str] = None
        self._last_user_timestamp = 0.0
        self._last_response_text: Optional[str] = None
        self._last_response_timestamp = 0.0

        # Keep TTS async only on the pure-Python path; Rust AudioBuffer is not Send across threads.
        self.tts_executor = None if RUST_AVAILABLE else ThreadPoolExecutor(max_workers=1)
        self._active_tts_future = None
        self._tts_playing = False
        
        # Initialize Rust or Python audio processor
        if RUST_AVAILABLE:
            logger.info("🦀 Initializing Rust audio interfaces...")
            self.audio_buffer = audio_processor.AudioBuffer(
                self.sample_rate,
                self.chunk_size
            )
            self.http_client = audio_processor.FastHttpClient()
            try:
                logger.info("🦀 Starting Rust audio stream...")
                self.audio_buffer.start_stream()
                logger.info("🦀 Rust audio stream ready")
            except Exception as exc:
                logger.error(f"❌ Failed to start Rust audio stream: {exc}")
                raise
        else:
            self.audio_buffer = None
            self.http_client = None
        
        # Load ML models (still Python)
        self._load_models()
    
    def _load_models(self):
        """Load ML models (Python-based)"""
        logger.info("📥 Loading ML models...")
        stage_start = time.perf_counter()
        
        # Whisper (CPU)
        if WHISPER_AVAILABLE == True:
            self.whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
            logger.info(
                "🌀 faster-whisper small (int8) ready in %.2fs",
                time.perf_counter() - stage_start,
            )
        elif WHISPER_AVAILABLE == "standard":
            self.whisper_model = whisper.load_model("small", device="cpu")
            logger.info(
                "📝 standard Whisper small ready in %.2fs",
                time.perf_counter() - stage_start,
            )
        else:
            raise Exception("Whisper not available")
        
        # VAD
        stage_start = time.perf_counter()
        if VAD_AVAILABLE:
            self.vad_model = load_silero_vad()
            logger.info(
                "🔉 Silero VAD ready in %.2fs",
                time.perf_counter() - stage_start,
            )
        else:
            raise Exception("Silero VAD not available")
        
        # TTS (GPU preferred, fallback to CPU if CUDA unavailable)
        stage_start = time.perf_counter()
        if TTS_AVAILABLE:
            gpu_enabled = False
            if TORCH_AVAILABLE:
                try:
                    gpu_enabled = torch.cuda.is_available()
                    if not gpu_enabled:
                        logger.warning("⚠️ CUDA not available, using CPU TTS")
                except Exception as exc:
                    logger.warning("⚠️ CUDA probe failed (%s), using CPU TTS", exc)
            else:
                logger.warning("⚠️ Torch not installed, using CPU TTS")

            backend = "GPU" if gpu_enabled else "CPU"
            logger.info("🗣️ Initializing TTS model (%s backend)...", backend)
            self.tts = TTS(model_name="tts_models/en/ljspeech/vits", gpu=gpu_enabled)
            logger.info(
                "🗣️ TTS model ready (%s backend) in %.2fs",
                backend,
                time.perf_counter() - stage_start,
            )
        else:
            raise Exception("TTS not available")
        
        logger.info("✅ All models loaded")
    
    def _record_audio_rust(self) -> Optional[np.ndarray]:
        """Record audio using Rust (faster)"""
        try:
            start_time = time.time()
            
            # Record chunk using Rust
            audio_chunk = self.audio_buffer.record_chunk()
            
            # Preprocess for VAD using Rust
            processed_audio = self.audio_buffer.preprocess_for_vad(audio_chunk)
            
            record_time = time.time() - start_time
            logger.debug(f"🦀 Rust audio recording: {record_time:.3f}s")
            
            return np.array(processed_audio)
            
        except Exception as e:
            logger.error(f"❌ Rust audio recording failed: {e}")
            return None
    
    def _record_audio_python(self) -> Optional[np.ndarray]:
        """Fallback Python audio recording"""
        try:
            start_time = time.time()
            
            chunk_size = self.chunk_size
            audio = sd.rec(chunk_size, samplerate=self.sample_rate, channels=1, dtype='float32')
            sd.wait()
            
            record_time = time.time() - start_time
            logger.debug(f"🐍 Python audio recording: {record_time:.3f}s")
            
            return audio.squeeze()
            
        except Exception as e:
            logger.error(f"❌ Python audio recording failed: {e}")
            return None
    
    def _query_llm_rust(self, prompt: str) -> Optional[str]:
        """Query LLM using Rust HTTP client (faster)"""
        try:
            start_time = time.time()
            
            models = ["llama3:8b", "llama3:8b-instruct", "llama3.1:8b-instruct"]
            
            for model in models:
                try:
                    response = self.http_client.query_ollama(model, prompt)
                    if response and response.strip():
                        query_time = time.time() - start_time
                        logger.info(f"🦀 Rust LLM query: {query_time:.3f}s")
                        return response.strip()
                except Exception as e:
                    logger.debug(f"Model {model} failed: {e}")
                    continue
            
            return "Sorry, I couldn't process that request."
            
        except Exception as e:
            logger.error(f"❌ Rust LLM query failed: {e}")
            return None
    
    def _query_llm_python(self, prompt: str) -> Optional[str]:
        """Fallback Python LLM query"""
        try:
            start_time = time.time()
            
            payload = {
                "model": "llama3:8b",
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.7, "max_tokens": 150}
            }
            
            response = requests.post(
                "http://localhost:11434/api/generate",
                json=payload,
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                reply = result.get("response", "").strip()
                
                query_time = time.time() - start_time
                logger.info(f"🐍 Python LLM query: {query_time:.3f}s")
                
                return reply if reply else "I didn't understand that."
            
            return "Sorry, I'm having connection issues."
            
        except Exception as e:
            logger.error(f"❌ Python LLM query failed: {e}")
            return None
    
    def _transcribe_audio(self, audio: np.ndarray) -> Optional[str]:
        """Transcribe audio (still Python - ML models)"""
        try:
            start_time = time.time()
            
            if WHISPER_AVAILABLE == True:  # faster-whisper
                segments, _ = self.whisper_model.transcribe(audio, language="en")
                text = " ".join([segment.text for segment in segments]).strip()
            else:  # standard whisper
                result = self.whisper_model.transcribe(audio, fp16=False, language="en")
                text = result["text"].strip()
            
            transcribe_time = time.time() - start_time
            logger.info(f"🎯 Transcription: {transcribe_time:.3f}s")
            
            return text if text else None
            
        except Exception as e:
            logger.error(f"❌ Transcription failed: {e}")
            return None
    
    def _speak_text_rust(self, text: str):
        """Speak using Rust audio playback (faster)"""
        self._start_tts_playback()
        try:
            start_time = time.time()

            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                temp_path = tmp_file.name
                self.tts.tts_to_file(text=text, file_path=temp_path)

            import soundfile as sf
            audio_data, sample_rate = sf.read(temp_path, dtype="float32")
            try:
                if audio_data.ndim > 1:
                    audio_data = np.mean(audio_data, axis=1)

                audio_array = np.asarray(audio_data, dtype=np.float32)
                playback_rate = int(sample_rate)
                self.audio_buffer.play_audio(audio_array, playback_rate)

                expected_duration = (
                    float(len(audio_array)) / playback_rate if playback_rate else 0.0
                )
                prep_time = time.time() - start_time
                logger.info(
                    "🦀 Rust TTS queued %.2fs of audio (prep %.3fs)",
                    expected_duration,
                    prep_time,
                )
            finally:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass

        except Exception as exc:
            logger.error(f"❌ Rust speech playback failed: {exc}")
            self._finish_tts_playback()
            self._speak_text_python(text)  # Fallback

    def _speak_text_python(self, text: str):
        """Fallback Python speech"""
        self._start_tts_playback()
        try:
            start_time = time.time()
            
            self.tts.tts_to_file(text=text, file_path="temp_speech.wav")
            
            import pygame
            pygame.mixer.music.load("temp_speech.wav")
            pygame.mixer.music.play()
            
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            
            speak_time = time.time() - start_time
            logger.info(f"🐍 Python TTS playback: {speak_time:.3f}s")
            
        except Exception as e:
            logger.error(f"❌ Python speech failed: {e}")
        finally:
            self._finish_tts_playback()

    def _speak_text_async(self, text: str):
        """Schedule speech synthesis/playback without blocking the main loop."""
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
        except Exception:
            logger.debug("⚠️ Failed to poll playback state", exc_info=True)
            active = False

        if not active:
            self._finish_tts_playback()

    def _process_text(self, text: str) -> bool:
        """Handle user text, return True if the session should end."""
        logger.info(f"👤 You: {text}")

        lower_text = text.lower()
        if any(cmd in lower_text for cmd in ["exit", "quit", "goodbye", "stop"]):
            logger.info("👋 Goodbye!")
            self._speak_text_async("Goodbye!")
            return True

        if RUST_AVAILABLE:
            response = self._query_llm_rust(text)
        else:
            response = self._query_llm_python(text)

        if response:
            normalized_response = response.strip().lower()
            now = time.time()
            if (
                normalized_response
                and self._last_response_text == normalized_response
                and now - self._last_response_timestamp < self.duplicate_window
            ):
                logger.info(
                    "🔁 Skipping duplicate response (%.2fs window)",
                    now - self._last_response_timestamp,
                )
                return False

            self._last_response_text = normalized_response
            self._last_response_timestamp = now
            logger.info(f"🤖 AI: {response}")
            self._speak_text_async(response)

        return False

    def _handle_utterance(self, audio: np.ndarray) -> bool:
        """Transcribe the utterance and route the result."""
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

        self._last_user_text = normalized
        self._last_user_timestamp = now

        should_stop = self._process_text(text)
        total_time = time.time() - total_start
        logger.info(f"⚡ Turn time: {total_time:.3f}s")
        return should_stop

    def _run_streaming_loop(self):
        """Continuously collect audio chunks and process utterances."""
        aggregator: List[np.ndarray] = []
        speaking = False
        last_voice_time = 0.0
        utterance_samples = 0
        max_utterance_samples = int(self.sample_rate * 15)
        min_utterance_samples = int(self.sample_rate * self.min_utterance_duration)
        interrupt_min_samples = int(self.sample_rate * self.interrupt_min_duration)
        interrupt_samples = 0
        finalization_timeout = self.silence_timeout + getattr(self, "post_speech_grace", 0.5)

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
            dynamic_threshold = max(
                self.energy_threshold,
                ambient_energy * self.energy_multiplier,
            )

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
                        logger.info(
                            "✋ Interrupting playback after %.2fs of detected speech",
                            duration_sec,
                        )
                        self._finish_tts_playback()
                        interrupt_samples = 0
                    continue
                else:
                    if now - last_voice_time > finalization_timeout:
                        aggregator.clear()
                        utterance_samples = 0
                        speaking = False
                        interrupt_samples = 0
                    else:
                        interrupt_samples = max(0, interrupt_samples - chunk_np.size // 2)
                    continue

            if energy_raw > dynamic_threshold:
                logger.debug(
                    "Chunk energy_raw %.5f (peak_raw %.5f) over threshold %.5f (ambient %.5f, dyn %.5f) — speaking [preproc energy %.5f peak %.5f]",
                    energy_raw,
                    peak_raw,
                    self.energy_threshold,
                    ambient_energy,
                    dynamic_threshold,
                    energy_vad,
                    peak_vad,
                )
                aggregator.append(chunk_np)
                utterance_samples += chunk_np.size
                speaking = True
                last_voice_time = now

                if utterance_samples > max_utterance_samples:
                    while utterance_samples > max_utterance_samples and aggregator:
                        removed = aggregator.pop(0)
                        utterance_samples -= removed.size

            elif speaking:
                logger.debug(
                    "Chunk energy_raw %.5f (peak_raw %.5f) below threshold %.5f (ambient %.5f, dyn %.5f) while speaking; waiting for silence [preproc energy %.5f peak %.5f]",
                    energy_raw,
                    peak_raw,
                    self.energy_threshold,
                    ambient_energy,
                    dynamic_threshold,
                    energy_vad,
                    peak_vad,
                )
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
                    logger.debug(
                        "Energy_raw %.5f (peak_raw %.5f) below threshold %.5f (ambient %.5f, dyn %.5f) — clearing partial aggregator [preproc energy %.5f peak %.5f]",
                        energy_raw,
                        peak_raw,
                        self.energy_threshold,
                        ambient_energy,
                        dynamic_threshold,
                        energy_vad,
                        peak_vad,
                    )
                    aggregator.clear()
                    utterance_samples = 0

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
                import pygame

                if pygame.mixer.get_init():  # type: ignore[attr-defined]
                    pygame.mixer.music.stop()
            except Exception:
                logger.debug("⚠️ Failed to stop fallback audio", exc_info=True)

    def _run_blocking_loop(self):
        """Fallback loop when Rust acceleration is unavailable."""
        while True:
            total_start = time.time()

            if RUST_AVAILABLE:
                audio = self._record_audio_rust()
            else:
                audio = self._record_audio_python()

            if audio is None:
                continue

            text = self._transcribe_audio(audio)
            if not text:
                continue

            should_stop = self._process_text(text)
            total_time = time.time() - total_start
            logger.info(f"⚡ Total response time: {total_time:.3f}s")

            if should_stop:
                break

    def _shutdown(self):
        """Release resources gracefully."""
        self._finish_tts_playback()

        if RUST_AVAILABLE and self.audio_buffer is not None:
            try:
                self.audio_buffer.stop_stream()
            except Exception as exc:
                logger.debug(f"⚠️ Failed to stop Rust stream cleanly: {exc}")

        if self.tts_executor is not None:
            self.tts_executor.shutdown(wait=False)
    
    def run(self):
        """Main conversation loop with hybrid processing"""
        logger.info("🚀 Starting Hybrid Voice Agent...")
        logger.info(f"🦀 Rust acceleration: {'✅ Enabled' if RUST_AVAILABLE else '❌ Disabled'}")

        try:
            if RUST_AVAILABLE:
                self._run_streaming_loop()
            else:
                self._run_blocking_loop()
        except KeyboardInterrupt:
            logger.info("🛑 Interrupted by user")
        except Exception as e:
            logger.error(f"❌ Unexpected error: {e}")
        finally:
            self._shutdown()

def main():
    try:
        agent = HybridVoiceAgent()
        agent.run()
    except Exception as e:
        logger.error(f"❌ Failed to start: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
