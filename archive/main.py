#!/usr/bin/env python3
"""
Optimized Local Real-Time Voice AI Agent
Designed for RTX 4070 Super (12GB VRAM)
"""

# Fix PyTorch compatibility issues first
import torch
import sys

def fix_pytorch_compatibility():
    """Fix PyTorch compatibility issues with register_pytree_node"""
    try:
        if hasattr(torch.utils._pytree, 'register_pytree_node'):
            return  # No fix needed
        
        if hasattr(torch.utils._pytree, '_register_pytree_node'):
            torch.utils._pytree.register_pytree_node = torch.utils._pytree._register_pytree_node
            print("✅ Applied PyTorch compatibility fix")
        else:
            print("⚠️ Could not apply PyTorch fix, consider using PyTorch 2.0.1")
    
    except Exception as e:
        print(f"⚠️ PyTorch fix failed: {e}")

# Apply the fix immediately
fix_pytorch_compatibility()

# Now import other packages
import sounddevice as sd
import numpy as np
import requests
import json
import time
import threading
import queue
import os
from pathlib import Path
from typing import Optional, List
import logging

# Import speech processing libraries with error handling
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
    # For silero-vad 5.x+
    from silero_vad import load_silero_vad, get_speech_timestamps
    VAD_AVAILABLE = True
except ImportError:
    VAD_AVAILABLE = False

try:
    from TTS.api import TTS
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False

try:
    import pygame
    pygame.mixer.init()
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OptimizedVoiceAgent:
    def __init__(self):
        self.sample_rate = 16000
        self.chunk_duration = 0.5  # 500ms chunks for responsive VAD
        self.silence_threshold = 2.0  # 2 seconds of silence to stop recording
        self.min_speech_duration = 0.3  # Minimum 300ms of speech to process
        
        # Thread-safe queues for audio processing pipeline
        self.audio_queue = queue.Queue()
        self.text_queue = queue.Queue()
        self.response_queue = queue.Queue()
        
        # Model instances
        self.whisper_model = None
        self.vad_model = None
        self.tts = None
        
        # Control flags
        self.is_running = True
        self.is_speaking = False
        self.is_listening = False
        
        # Performance tracking
        self.last_response_time = 0
        
        logger.info("🚀 Initializing Optimized Voice Agent...")
        self._check_dependencies()
        self._load_models()
        self._test_audio_devices()
    
    def _check_dependencies(self):
        """Check if all required dependencies are available"""
        missing = []
        
        if not WHISPER_AVAILABLE:
            missing.append("whisper (pip install faster-whisper openai-whisper)")
        if not VAD_AVAILABLE:
            missing.append("silero-vad (pip install silero-vad)")
        if not TTS_AVAILABLE:
            missing.append("TTS (pip install TTS)")
        if not PYGAME_AVAILABLE:
            missing.append("pygame (pip install pygame)")
            
        if missing:
            logger.error(f"❌ Missing dependencies: {', '.join(missing)}")
            sys.exit(1)
        
        logger.info("✅ All dependencies available")
    
    def _load_models(self):
        """Load all ML models with optimized settings"""
        try:
            logger.info("📥 Loading Whisper model (CPU)...")
            if WHISPER_AVAILABLE == True:  # faster-whisper
                self.whisper_model = WhisperModel(
                    "small", 
                    device="cpu", 
                    compute_type="int8",  # Quantized for speed
                    num_workers=2
                )
            else:  # standard whisper
                self.whisper_model = whisper.load_model("small", device="cpu")
            
            logger.info("📥 Loading VAD model...")
            # For silero-vad 5.x+, the API might be slightly different
            try:
                self.vad_model = load_silero_vad(onnx=True)  # Use ONNX version for better performance
            except Exception:
                # Fallback for older versions or different API
                self.vad_model = load_silero_vad()
            
            logger.info("📥 Loading TTS model (GPU)...")
            # Use VITS for speed, fallback to other models if needed
            tts_models = [
                "tts_models/en/ljspeech/vits",
                "tts_models/en/ljspeech/fast_pitch",
                "tts_models/en/ljspeech/tacotron2-DDC"
            ]
            
            for model_name in tts_models:
                try:
                    self.tts = TTS(model_name=model_name, gpu=torch.cuda.is_available())
                    logger.info(f"✅ Loaded TTS model: {model_name}")
                    break
                except Exception as e:
                    logger.warning(f"⚠️ Failed to load {model_name}: {e}")
                    continue
            
            if self.tts is None:
                raise Exception("Could not load any TTS model")
                
        except Exception as e:
            logger.error(f"❌ Model loading failed: {e}")
            sys.exit(1)
        
        logger.info("✅ All models loaded successfully")
    
    def _test_audio_devices(self):
        """Test audio input/output devices"""
        try:
            # Test input device
            test_duration = 0.1
            test_audio = sd.rec(
                int(self.sample_rate * test_duration), 
                samplerate=self.sample_rate, 
                channels=1, 
                dtype='float32'
            )
            sd.wait()
            
            logger.info(f"✅ Audio input device working (sample: {test_audio.shape})")
            
            # List available devices for debugging
            devices = sd.query_devices()
            default_input = sd.default.device[0] if sd.default.device[0] is not None else "None"
            default_output = sd.default.device[1] if sd.default.device[1] is not None else "None"
            
            logger.info(f"🎤 Default input device: {default_input}")
            logger.info(f"🔊 Default output device: {default_output}")
            
        except Exception as e:
            logger.error(f"❌ Audio device test failed: {e}")
            logger.error("Run 'python -m sounddevice' to check available devices")
            sys.exit(1)
    
    def _record_with_vad(self) -> Optional[np.ndarray]:
        """Record audio until silence is detected using VAD"""
        logger.info("🎤 Listening... start speaking")
        self.is_listening = True
        
        audio_chunks = []
        silence_start = None
        last_speech_time = time.time()
        
        try:
            while self.is_running and not self.is_speaking:
                # Record chunk
                chunk = sd.rec(
                    int(self.sample_rate * self.chunk_duration), 
                    samplerate=self.sample_rate, 
                    channels=1, 
                    dtype='float32'
                )
                sd.wait()
                
                audio_chunks.append(chunk.copy())
                
                # Check for speech using VAD (updated for silero-vad 5.x+)
                audio_tensor = torch.from_numpy(chunk.squeeze())
                try:
                    speech_timestamps = get_speech_timestamps(
                        audio_tensor, 
                        self.vad_model, 
                        sampling_rate=self.sample_rate,
                        min_speech_duration_ms=int(self.min_speech_duration * 1000),
                        min_silence_duration_ms=int(self.silence_threshold * 1000),
                        return_seconds=False  # Return in samples, not seconds
                    )
                except TypeError:
                    # Fallback for different API versions
                    speech_timestamps = get_speech_timestamps(
                        audio_tensor, 
                        self.vad_model, 
                        sampling_rate=self.sample_rate
                    )
                
                current_time = time.time()
                
                if len(speech_timestamps) > 0:
                    # Speech detected
                    last_speech_time = current_time
                    silence_start = None
                    logger.debug("🗣️ Speech detected")
                else:
                    # No speech in this chunk
                    if silence_start is None:
                        silence_start = current_time
                    elif (current_time - silence_start) > self.silence_threshold:
                        # Enough silence detected, stop recording
                        logger.info("🔇 Silence detected, stopping recording")
                        break
                
                # Safety timeout (max 30 seconds of recording)
                if (current_time - (last_speech_time - self.silence_threshold)) > 30:
                    logger.warning("⏰ Recording timeout reached")
                    break
            
            # Combine all audio chunks
            if audio_chunks:
                full_audio = np.concatenate(audio_chunks, axis=0)
                duration = len(full_audio) / self.sample_rate
                
                logger.info(f"🎵 Recorded {duration:.2f}s of audio")
                
                # Only return if we have minimum speech duration
                if duration >= self.min_speech_duration:
                    return full_audio.squeeze()
                else:
                    logger.warning("⚠️ Recording too short, ignoring")
                    
        except Exception as e:
            logger.error(f"❌ Recording error: {e}")
        finally:
            self.is_listening = False
            
        return None
    
    def _transcribe_audio(self, audio: np.ndarray) -> Optional[str]:
        """Transcribe audio to text using Whisper"""
        try:
            start_time = time.time()
            
            if WHISPER_AVAILABLE == True:  # faster-whisper
                segments, _ = self.whisper_model.transcribe(audio, language="en")
                text = " ".join([segment.text for segment in segments]).strip()
            else:  # standard whisper
                result = self.whisper_model.transcribe(audio, fp16=False, language="en")
                text = result["text"].strip()
            
            transcribe_time = time.time() - start_time
            logger.info(f"🎯 Transcribed in {transcribe_time:.2f}s: '{text}'")
            
            return text if text else None
            
        except Exception as e:
            logger.error(f"❌ Transcription error: {e}")
            return None
    
    def _query_llm(self, prompt: str) -> Optional[str]:
        """Query the LLaMA model via Ollama"""
        try:
            start_time = time.time()
            
            # List of models to try (in order of preference)
            model_names = [
                "llama3.1:8b-instruct-q4_K_M",
                "llama3.1:8b-instruct",
                "llama3.1:8b",
                "llama3:8b-instruct",
                "llama3:8b"
            ]
            
            # Try each model until one works
            for model_name in model_names:
                try:
                    # Prepare the request
                    payload = {
                        "model": model_name,
                        "prompt": f"You are a helpful AI assistant. Respond naturally and concisely.\n\nHuman: {prompt}\n\nAssistant:",
                        "stream": False,
                        "options": {
                            "temperature": 0.7,
                            "top_p": 0.9,
                            "max_tokens": 150,  # Limit response length for speed
                            "stop": ["Human:", "\\n\\nHuman:"]
                        }
                    }
                    
                    response = requests.post(
                        "http://localhost:11434/api/generate",
                        json=payload,
                        timeout=10  # 10 second timeout
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        reply = result.get("response", "").strip()
                        
                        llm_time = time.time() - start_time
                        logger.info(f"🤖 LLM responded in {llm_time:.2f}s using {model_name}")
                        
                        return reply if reply else "I'm sorry, I didn't understand that."
                    else:
                        logger.debug(f"Model {model_name} failed with status {response.status_code}")
                        continue
                        
                except requests.exceptions.RequestException as e:
                    logger.debug(f"Model {model_name} connection failed: {e}")
                    continue
            
            # If all models failed
            logger.error("❌ All LLM models failed")
            return "Sorry, I'm having trouble connecting to my language model."
                
        except Exception as e:
            logger.error(f"❌ LLM error: {e}")
            return "Sorry, I encountered an error processing your request."
    
    def _speak_text(self, text: str):
        """Convert text to speech and play it"""
        try:
            start_time = time.time()
            self.is_speaking = True
            
            # Generate speech
            output_path = "temp_speech.wav"
            self.tts.tts_to_file(text=text, file_path=output_path)
            
            # Play audio using pygame
            if PYGAME_AVAILABLE:
                pygame.mixer.music.load(output_path)
                pygame.mixer.music.play()
                
                # Wait for playback to finish
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
            else:
                logger.warning("⚠️ Pygame not available, cannot play audio")
            
            # Cleanup
            if os.path.exists(output_path):
                os.remove(output_path)
            
            tts_time = time.time() - start_time
            logger.info(f"🔊 TTS completed in {tts_time:.2f}s")
            
        except Exception as e:
            logger.error(f"❌ TTS error: {e}")
        finally:
            self.is_speaking = False
    
    def _check_ollama_connection(self) -> bool:
        """Check if Ollama server is running and models are available"""
        try:
            # Check if server is running
            response = requests.get("http://localhost:11434/api/version", timeout=5)
            if response.status_code != 200:
                logger.error("❌ Ollama server not responding")
                return False
            
            # Check available models
            models_response = requests.get("http://localhost:11434/api/tags", timeout=5)
            if models_response.status_code == 200:
                models_data = models_response.json()
                available_models = [model["name"] for model in models_data.get("models", [])]
                
                logger.info(f"📋 Available models: {available_models}")
                
                # Check if we have any compatible model
                compatible_models = [
                    "llama3.1:8b-instruct-q4_K_M",
                    "llama3.1:8b-instruct",
                    "llama3.1:8b",
                    "llama3:8b-instruct",
                    "llama3:8b"
                ]
                
                has_model = any(model in available_models for model in compatible_models)
                if not has_model:
                    logger.warning("⚠️ No compatible models found. Available models:")
                    for model in available_models:
                        logger.warning(f"   - {model}")
                    logger.warning("🔧 Try: ollama pull llama3.1:8b-instruct")
                
                return True
            else:
                logger.error("❌ Could not fetch model list")
                return False
                
        except requests.exceptions.RequestException as e:
            logger.error(f"❌ Ollama connection failed: {e}")
            return False
        except Exception as e:
            logger.error(f"❌ Ollama check error: {e}")
            return False
    
    def run(self):
        """Main conversation loop"""
        logger.info("🎯 Starting Voice Agent...")
        
        # Check Ollama connection
        if not self._check_ollama_connection():
            logger.error("❌ Cannot connect to Ollama server at http://localhost:11434")
            logger.error("Please start Ollama with: ollama serve")
            return
        
        logger.info("🎉 Voice Agent ready! Say something to start chatting.")
        logger.info("💡 Say 'exit', 'quit', or 'goodbye' to stop.")
        
        try:
            while self.is_running:
                # Record audio
                audio = self._record_with_vad()
                if audio is None:
                    continue
                
                # Transcribe to text
                user_text = self._transcribe_audio(audio)
                if not user_text:
                    logger.warning("⚠️ No speech detected, try speaking more clearly")
                    continue
                
                logger.info(f"👤 You: {user_text}")
                
                # Check for exit commands
                exit_commands = ["exit", "quit", "goodbye", "stop", "bye"]
                if any(cmd in user_text.lower() for cmd in exit_commands):
                    logger.info("👋 Goodbye!")
                    self._speak_text("Goodbye! Have a great day!")
                    break
                
                # Get AI response
                ai_response = self._query_llm(user_text)
                if ai_response:
                    logger.info(f"🤖 AI: {ai_response}")
                    
                    # Speak response
                    self._speak_text(ai_response)
                
                # Calculate total response time
                total_time = time.time() - self.last_response_time
                logger.info(f"⚡ Total response time: {total_time:.2f}s")
                self.last_response_time = time.time()
        
        except KeyboardInterrupt:
            logger.info("🛑 Interrupted by user")
        except Exception as e:
            logger.error(f"❌ Unexpected error: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        logger.info("🧹 Cleaning up...")
        self.is_running = False
        
        if PYGAME_AVAILABLE:
            pygame.mixer.quit()
        
        # Remove temporary files
        temp_files = ["temp_speech.wav", "output.wav"]
        for file in temp_files:
            if os.path.exists(file):
                os.remove(file)
        
        logger.info("✅ Cleanup complete")

def main():
    """Main entry point"""
    print("🎙️ Optimized Local Real-Time Voice AI Agent")
    print("=" * 50)
    
    try:
        agent = OptimizedVoiceAgent()
        agent.run()
    except Exception as e:
        logger.error(f"❌ Failed to start agent: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
    