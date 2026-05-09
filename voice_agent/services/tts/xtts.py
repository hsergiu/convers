"""XTTS-v2 streaming TTS — high-quality intra-sentence streaming.

Recommended TTS for hosts with a CUDA GPU and ~5 GB free VRAM. Drops
first-audio latency to ~250–400 ms vs. the ~1.5 s of sentence-batched
Coqui-Jenny, with comparable or better voice quality (XTTS-v2 is a
multi-speaker transformer model — top tier in the open-weights
landscape).

Architecture
------------
Re-uses the ``coqui-tts`` library (``from TTS.api import TTS``) but loads
the streaming-capable XTTS-v2 checkpoint instead of Jenny. Implements the
``synth_stream(text_iter)`` half of :class:`TTSProvider` properly: each
sentence from the iterator is fed to ``xtts.inference_stream`` which
yields ~24 kHz audio chunks every ~200 ms during synthesis. The agent's
streaming pipeline (``_stream_response`` in ``agent.py``) then plays them
as soon as they arrive, so the user hears the start of the response
while the rest is still being generated.

Speaker conditioning is computed once at setup (the GPT-cond latents and
speaker embedding) and re-used for every turn — per-turn synthesis only
runs the GPT + diffuser forward pass. Two ways to specify the speaker:

* ``speaker``: name of a built-in speaker (the default — XTTS ships with
  ~58 pre-conditioned voices). Zero setup latency.
* ``voice_path``: path to a 6–30 s reference WAV; latents are computed
  once at boot (~1–2 s) and cached on the provider instance. Used for
  voice cloning.

VRAM / latency
--------------
* ~5 GB VRAM pinned for the lifetime of the agent (model stays loaded so
  per-turn synthesis is fast).
* CPU fallback exists but is unsuitable for realtime voice (RTF ~3–5);
  this provider logs a clear warning if it can't find CUDA. Switch to
  ``piper`` or ``coqui`` for CPU-only deployments.
* First-chunk latency on a warm RTX 4070 SUPER is roughly 500–900 ms at
  ``stream_chunk_size=20`` — XTTS has to generate ~20 GPT codes plus run
  the HiFiGAN decoder before yielding chunk #1. Cold-start adds CUDA
  kernel JIT and tokenizer warmup; budget ~1.2–1.5 s for the very first
  utterance after agent boot. Lower ``stream_chunk_size`` trades chunk
  smoothness for latency-to-first-byte.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional

import numpy as np

from voice_agent.contracts.types import AudioChunk
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)

_DEFAULT_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
# Built-in XTTS speaker. "Claribel Dervla" is a natural-sounding female
# English voice in the v2 checkpoint — a reasonable default that doesn't
# require the user to provide a reference clip.
_DEFAULT_SPEAKER = "Claribel Dervla"
_DEFAULT_LANGUAGE = "en"
# Canonical XTTS-v2 language set (matches XttsConfig.languages in
# upstream coqui-tts). Used as a fallback when the loaded model
# doesn't expose its supported list at runtime — older TTS releases
# don't surface ``synthesizer.tts_config.languages`` reliably.
_XTTS_V2_LANGUAGES = (
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru",
    "nl", "cs", "ar", "zh-cn", "hu", "ko", "ja", "hi",
)
# GPT tokens per audio chunk. Lower = lower latency-to-first-audio but
# more per-chunk overhead. 20 is the upstream default and a good balance.
_DEFAULT_STREAM_CHUNK_SIZE = 20
# Sentence-end characters XTTS recognizes as a "wind-down" cue. If a
# fragment doesn't end with one of these, XTTS' GPT emits EOS before
# fully rendering the last word — user-visible symptom: "why" → "wh".
_SENTENCE_END_CHARS = ".!?…¡¿"
# Hard guard on input length before handing to ``inference_stream``.
# XTTS-v2's GPT context asserts ``text_tokens.shape[-1] < ~400`` and
# the conversion is roughly 0.3–0.5 chars per token in English; 700
# chars stays well under the limit even on token-heavy text (numbers,
# code, multilingual). With ``enable_text_splitting=False`` (we feed
# sentence-bounded text from SentenceBuffer already) we need our own
# floor — without it, a long sparsely-punctuated LLM sentence trips
# the assertion and the user hears silence on that fragment.
_MAX_INPUT_CHARS = 700


class XttsTTSProvider:
    """``TTSProvider`` backed by the XTTS-v2 model in coqui-tts.

    The provider is designed for the project's streaming pipeline — the
    ``_stream_response`` path in :mod:`voice_agent.agent` activates iff
    ``streaming = True`` is advertised here.
    """

    name = "xtts"
    streaming = True
    sample_rate = 24000  # XTTS-v2 native output rate; refreshed in setup().

    def __init__(self) -> None:
        self._tts: Any = None
        self._gpt_latent: Any = None
        self._spk_emb: Any = None
        self._language: str = _DEFAULT_LANGUAGE
        self._stream_chunk_size: int = _DEFAULT_STREAM_CHUNK_SIZE
        self._speaker_label: str = ""  # human-readable, for logging

    @property
    def _xtts(self) -> Any:
        """The underlying ``Xtts`` model instance.

        The high-level ``TTS`` wrapper exposes the streaming/inference
        API through ``self._tts.synthesizer.tts_model`` — *not*
        ``self._tts.tts_model``. Centralising the access here means a
        future coqui-tts API shift only needs one update.
        """

        if self._tts is None:
            raise RuntimeError("XttsTTSProvider.setup() was not awaited")
        return self._tts.synthesizer.tts_model

    # --- Lifecycle -------------------------------------------------------

    async def setup(self, cfg: Dict[str, Any]) -> None:
        try:
            from TTS.api import TTS  # type: ignore[import]
        except ImportError as exc:
            raise RuntimeError(
                "xtts requires `coqui-tts` (TTS) — install the [tts] extra."
            ) from exc

        model_name = cfg.get("model_name") or _DEFAULT_MODEL
        gpu_pref = (cfg.get("use_gpu") or "auto").lower() if isinstance(cfg.get("use_gpu"), str) else "auto"
        gpu_enabled = await self._resolve_gpu(gpu_pref)

        if not gpu_enabled:
            LOGGER.warning(
                "⚠️ XTTS-v2 selected but no CUDA GPU available — synthesis on "
                "CPU is far slower than realtime (RTF ~3–5). Switch tts.provider "
                "to 'piper' or 'coqui-tts' for CPU-only hosts."
            )

        self._language = str(cfg.get("language") or _DEFAULT_LANGUAGE)
        try:
            self._stream_chunk_size = int(cfg.get("stream_chunk_size") or _DEFAULT_STREAM_CHUNK_SIZE)
        except (TypeError, ValueError):
            self._stream_chunk_size = _DEFAULT_STREAM_CHUNK_SIZE

        # Fast preflight against the static canonical XTTS-v2 language
        # set, BEFORE loading the model (~5-8 s on warm CUDA, longer on
        # cold/CPU). A post-load re-check below catches the rare case
        # where the loaded model exposes a different list — but most
        # rejections (e.g. ``--language ro``) hit here and fail in ms
        # rather than after a wasted load.
        if self._language not in _XTTS_V2_LANGUAGES:
            raise RuntimeError(
                f"XTTS does not support language {self._language!r}. "
                f"Supported: {', '.join(_XTTS_V2_LANGUAGES)}. "
                "For Romanian (ro) and other unsupported languages, "
                "swap tts.provider to a backend that covers them "
                "(e.g. Piper)."
            )

        loop = asyncio.get_running_loop()

        def _load() -> Any:
            return TTS(model_name=model_name, gpu=gpu_enabled)

        self._tts = await loop.run_in_executor(None, _load)

        # Authoritative post-load re-check: the loaded model is the
        # source of truth for which languages it actually accepts. If
        # ``synthesizer.tts_config.languages`` has drifted from the
        # static fallback (newer or patched checkpoint), this catches
        # the mismatch before first synthesis. Common case: pre-load
        # check already accepted the language and this is a no-op.
        supported = self._resolve_supported_languages()
        if self._language not in supported:
            raise RuntimeError(
                f"XTTS does not support language {self._language!r}. "
                f"Supported: {', '.join(sorted(supported))}. "
                "For Romanian (ro) and other unsupported languages, "
                "swap tts.provider to a backend that covers them "
                "(e.g. Piper)."
            )

        # Refresh the output sample rate from the loaded model. Coqui's
        # synthesizer exposes this; older releases may not, in which case
        # we keep the documented default (24 kHz for XTTS-v2).
        try:
            self.sample_rate = int(self._tts.synthesizer.output_sample_rate)
        except (AttributeError, TypeError):
            LOGGER.debug("XTTS sample_rate not exposed on synthesizer; keeping default %d Hz", self.sample_rate)

        # Resolve speaker conditioning. Either a 6–30 s reference clip
        # (compute latents once, cache) or a built-in speaker name.
        voice_path = cfg.get("voice_path")
        speaker = cfg.get("speaker") or _DEFAULT_SPEAKER

        if voice_path:
            voice_path_str = str(Path(str(voice_path)).expanduser())
            # Surface a clear error here rather than letting torchaudio raise
            # an opaque file-not-found mid-setup. Cheap pre-flight check.
            if not Path(voice_path_str).exists():
                raise RuntimeError(
                    f"XTTS voice_path {voice_path_str!r} does not exist. "
                    "Provide a 6–30 s reference WAV or unset tts.voice_path "
                    "to fall back to a built-in speaker."
                )
            LOGGER.info("🗣️ XTTS computing latents from reference clip: %s", voice_path_str)
            self._gpt_latent, self._spk_emb = await loop.run_in_executor(
                None,
                lambda: self._xtts.get_conditioning_latents(audio_path=voice_path_str),
            )
            self._speaker_label = f"clone:{Path(voice_path_str).name}"
        else:
            self._gpt_latent, self._spk_emb = self._lookup_builtin_speaker(speaker)
            self._speaker_label = f"builtin:{speaker}"

        LOGGER.info(
            "🎤 XTTS-v2 ready (model=%s, gpu=%s, sr=%d, lang=%s, speaker=%s, chunk=%d)",
            model_name, gpu_enabled, self.sample_rate, self._language,
            self._speaker_label, self._stream_chunk_size,
        )

    async def teardown(self) -> None:
        # Drop references first so GC can release the torch tensors /
        # model graph. Then force an empty_cache so the freed VRAM is
        # actually returned to the allocator — useful for in-session
        # provider swaps and for tests that load/unload the model.
        # OS-level reclaim on process exit handles the final shutdown.
        self._tts = None
        self._gpt_latent = None
        self._spk_emb = None
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover — torch is a coqui-tts dep
            pass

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
                LOGGER.warning("⚠️ CUDA probe failed (%s); using CPU XTTS", exc)
                return False
        return False

    def _resolve_supported_languages(self) -> tuple[str, ...]:
        """Return the language codes the loaded XTTS model accepts.

        Reads ``synthesizer.tts_config.languages`` when exposed (newer
        coqui-tts releases). Falls back to the canonical XTTS-v2 list
        if the attribute path is missing — that list is hard-coded
        upstream and stable across releases for this checkpoint.
        """

        try:
            langs = self._tts.synthesizer.tts_config.languages
        except AttributeError:
            return _XTTS_V2_LANGUAGES
        if isinstance(langs, (list, tuple)) and langs:
            return tuple(str(item) for item in langs)
        return _XTTS_V2_LANGUAGES

    def _lookup_builtin_speaker(self, name: str) -> Any:
        """Return ``(gpt_cond_latent, speaker_embedding)`` for a built-in speaker.

        The XTTS ``SpeakerManager`` carries a ``speakers`` dict torch-loaded
        from ``speakers_xtts.pth``; each entry is a dict with the two
        latents we need. We *only* support this shape — there's no working
        fallback to attempt if it changes (older releases shipped a
        different layout but coqui-tts ≥ 0.22 settled on this one). On
        miss, surface the available names so the user can correct the
        config without reading source.
        """

        manager = getattr(self._xtts, "speaker_manager", None)
        speakers = getattr(manager, "speakers", None) if manager is not None else None
        if not isinstance(speakers, dict):
            raise RuntimeError(
                "XTTS speaker_manager.speakers is not a dict — coqui-tts "
                "API may have changed. Pin coqui-tts >= 0.22, < 1.0 or "
                "switch tts.provider to 'piper' / 'coqui-tts'."
            )

        if name in speakers:
            entry = speakers[name]
            gpt = entry.get("gpt_cond_latent") if isinstance(entry, dict) else None
            spk = entry.get("speaker_embedding") if isinstance(entry, dict) else None
            if gpt is not None and spk is not None:
                return gpt, spk
            raise RuntimeError(
                f"XTTS built-in speaker {name!r} found but its embedding "
                "shape is unexpected (missing 'gpt_cond_latent' or "
                "'speaker_embedding' keys). coqui-tts API may have changed."
            )

        first10 = ", ".join(sorted(speakers.keys())[:10]) or "<none reported by model>"
        raise RuntimeError(
            f"XTTS built-in speaker {name!r} not found. First 10 available: "
            f"{first10}. Set tts.speaker to one of these or tts.voice_path to a "
            f"6–30 s reference WAV."
        )

    # --- Synthesis -------------------------------------------------------

    async def synth(self, text: str) -> AudioChunk:
        """Synthesize the entire text and return one buffer.

        Used by non-streaming consumers (and tests). Implemented by
        draining ``synth_stream`` so all the speaker / model setup stays
        in one place.
        """

        if not text or not text.strip():
            return AudioChunk(samples=np.zeros(0, dtype=np.float32), sample_rate=self.sample_rate)

        async def _one() -> AsyncIterator[str]:
            yield text

        chunks: list[np.ndarray] = []
        async for chunk in self.synth_stream(_one()):
            chunks.append(chunk.samples)
        if not chunks:
            return AudioChunk(samples=np.zeros(0, dtype=np.float32), sample_rate=self.sample_rate)
        return AudioChunk(samples=np.concatenate(chunks), sample_rate=self.sample_rate)

    def synth_stream(self, text_iter: AsyncIterator[str]) -> AsyncIterator[AudioChunk]:
        return self._stream_impl(text_iter)

    async def _stream_impl(self, text_iter: AsyncIterator[str]) -> AsyncIterator[AudioChunk]:
        """Yield audio chunks one-at-a-time from XTTS's streaming inference.

        Mirrors the Piper provider's pattern: the model's generator is kept
        alive in the executor and drained one chunk per ``run_in_executor``
        call so the *first* chunk reaches the consumer as soon as XTTS
        produces it (the §16.9 first-audible-chunk target).

        Each ``async for sentence`` call corresponds to one inference run;
        sentence boundaries are where prosody resets, so feeding short,
        sentence-bounded text yields the most natural-sounding output.
        """

        if self._tts is None:
            raise RuntimeError("XttsTTSProvider.setup() was not awaited")

        loop = asyncio.get_running_loop()
        sentinel: Any = object()
        # Buffer the most recently produced chunk across the whole
        # text_iter so we can smooth its tail before yielding when the
        # stream is exhausted. XTTS' streaming inference doesn't emit
        # release/decay samples — the last sample is at full amplitude
        # and the audio device's transition to silence renders as an
        # audible click. Applying a fade-out + silence pad to the very
        # last chunk yielded eliminates the click without altering any
        # earlier audio. (Sentence-internal chunks are scheduled
        # back-to-back by the browser so there's no "abrupt end" between
        # them; only the global tail needs smoothing.)
        pending_chunk: Optional[np.ndarray] = None

        async for sentence in text_iter:
            if not sentence or not sentence.strip():
                continue

            # Guard against sentences that would trip XTTS' GPT context
            # assertion (text_tokens < ~400). Split at whitespace so we
            # never hand the model a fragment > _MAX_INPUT_CHARS. Most
            # sentences pass through unchanged.
            for fragment in _split_for_xtts(sentence, _MAX_INPUT_CHARS):
                fragment = fragment.strip()
                if not fragment:
                    continue
                # Ensure terminal punctuation. Without it XTTS' GPT
                # emits EOS before fully rendering the last word — the
                # user hears "wh" instead of "why" on a fragment that
                # came from ``SentenceBuffer.drain_all`` (LLM ended a
                # response without a period). Adding "." gives XTTS the
                # wind-down prosody cue and the audio plays in full.
                if fragment[-1] not in _SENTENCE_END_CHARS:
                    fragment += "."

                # ``inference_stream`` is a sync generator on the executor side.
                model = self._xtts
                def _start_gen(s: str = fragment) -> Any:
                    return iter(
                        model.inference_stream(
                            text=s,
                            language=self._language,
                            gpt_cond_latent=self._gpt_latent,
                            speaker_embedding=self._spk_emb,
                            stream_chunk_size=self._stream_chunk_size,
                            # We feed sentence-bounded text already; let XTTS
                            # render this as a single coherent prosody unit.
                            enable_text_splitting=False,
                        )
                    )

                try:
                    gen = await loop.run_in_executor(None, _start_gen)
                except Exception as exc:
                    LOGGER.error("XTTS inference_stream failed to start: %s", exc, exc_info=True)
                    continue

                # Pulling the next chunk and converting it to a host-side
                # numpy array both run on the executor thread — keeps the
                # CUDA→host copy off the asyncio loop and means the audio
                # path only ever sees plain numpy.
                def _next_processed(g: Any = gen, s: Any = sentinel) -> Any:
                    raw = next(g, s)
                    if raw is s:
                        return s
                    return _to_float32_np(raw)

                while True:
                    samples = await loop.run_in_executor(None, _next_processed)
                    if samples is sentinel:
                        break
                    if samples.size == 0:
                        continue
                    # Yield the previously-buffered chunk; hold this one
                    # so we can smooth it later if it turns out to be the
                    # last chunk of the whole stream.
                    if pending_chunk is not None:
                        yield AudioChunk(samples=pending_chunk, sample_rate=self.sample_rate)
                    pending_chunk = samples

        # Stream exhausted — yield the last chunk with a fade-out + silence
        # pad so the response doesn't end with an audible click. See the
        # comment at the top of this method for why this only matters at
        # the very end (mid-stream chunks are scheduled back-to-back).
        if pending_chunk is not None:
            yield AudioChunk(
                samples=_smooth_tail(pending_chunk, self.sample_rate),
                sample_rate=self.sample_rate,
            )

    async def synth_to_file(self, text: str, file_path: str) -> None:
        chunk = await self.synth(text)
        if chunk.samples.size == 0:
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _write_wav, file_path, chunk)


# --- Helpers -----------------------------------------------------------------


def _split_for_xtts(text: str, max_chars: int) -> list[str]:
    """Split ``text`` at whitespace so no fragment exceeds ``max_chars``.

    Hard-cuts (no whitespace within window) are preferred to a silent
    failure inside XTTS. Returns at least one fragment for non-empty
    input. ``SentenceBuffer`` upstream usually keeps sentences well
    under the limit, so this is a defensive floor — most calls return
    ``[text]`` unchanged.
    """

    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    remaining = text
    while len(remaining) > max_chars:
        cut = remaining.rfind(" ", 0, max_chars)
        if cut <= 0:
            # No whitespace in window; hard-cut so the model still gets
            # a valid fragment rather than tripping the assertion.
            cut = max_chars
        head = remaining[:cut].strip()
        if head:
            parts.append(head)
        remaining = remaining[cut:].lstrip()
    if remaining:
        parts.append(remaining)
    return parts


_TAIL_FADE_S = 0.020   # 20 ms linear fade so the final sample isn't full-amplitude
_TAIL_PAD_S = 0.100    # 100 ms silence so the user perceives a defined "end"


def _smooth_tail(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply a 20 ms fade-out + 100 ms silence pad to the end of ``samples``.

    XTTS-v2's streaming inference yields chunks that end at full audio
    amplitude — there's no trailing release/decay. The audio device
    then transitions to silence on the next sample, which renders as
    an audible click and the user perceives the last word as "cut
    abruptly". A short linear fade on the tail eliminates the click;
    the trailing silence gives the device buffer well-defined zeros to
    play out, so the perceived end is clean.

    Sample-rate aware so we don't depend on a specific chunk length.
    Returns a new array — caller's buffer is not mutated.
    """

    if samples.size == 0:
        return samples
    fade_n = min(samples.size, int(_TAIL_FADE_S * sample_rate))
    out = samples.astype(np.float32, copy=True)
    if fade_n > 1:
        fade = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        out[-fade_n:] *= fade
    pad_n = int(_TAIL_PAD_S * sample_rate)
    if pad_n > 0:
        out = np.concatenate([out, np.zeros(pad_n, dtype=np.float32)])
    return out


def _to_float32_np(chunk: Any) -> np.ndarray:
    """Convert an XTTS streaming chunk (torch tensor or numpy) to float32 mono.

    XTTS-v2 yields ``torch.Tensor`` of float32 samples in [-1, 1]. We
    accept both float and integer dtypes (older versions yielded int16);
    integer dtypes are scaled to [-1, 1] so the rest of the pipeline can
    treat samples uniformly.
    """

    try:
        import torch  # type: ignore
    except ImportError:  # pragma: no cover - torch is a coqui-tts dep
        torch = None  # type: ignore[assignment]

    if torch is not None and isinstance(chunk, torch.Tensor):
        arr = chunk.detach().to("cpu").numpy()
    else:
        arr = np.asarray(chunk)

    arr = np.ascontiguousarray(arr).reshape(-1)
    if arr.dtype.kind == "i":
        # int16 / int32 → float32 [-1, 1]
        max_int = float(np.iinfo(arr.dtype).max)
        return (arr.astype(np.float32) / max_int).astype(np.float32, copy=False)
    return arr.astype(np.float32, copy=False)


def _write_wav(file_path: str, chunk: AudioChunk) -> None:
    import wave

    pcm = np.clip(chunk.samples, -1.0, 1.0)
    pcm_int16 = (pcm * 32767.0).astype(np.int16, copy=False)
    with wave.open(str(file_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(chunk.sample_rate)
        wf.writeframes(pcm_int16.tobytes())


register_provider("tts", "xtts", XttsTTSProvider)


__all__ = ["XttsTTSProvider"]
