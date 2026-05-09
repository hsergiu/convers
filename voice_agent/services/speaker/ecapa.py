"""ECAPA-TDNN speaker verifier (speechbrain).

Lazy-loaded backend for :class:`SpeakerVerifier`. Uses
``speechbrain/spkrec-ecapa-voxceleb`` (~30 MB Apache-2.0) — fixed-length
192-dim embeddings, well-validated on conversational English / European
languages, runs comfortably on CPU.

Per-utterance flow:
1. Utterance audio (numpy float32, mono, 16 kHz expected) goes to
   :meth:`embed` → 192-dim L2-normalised vector via ECAPA's classifier
   head (the ``encode_batch`` API, not the verification head — we
   compute our own cosine vs the enrolled centroid).
2. Cosine vs the on-disk centroid (``cfg.centroid_path``); if ≥
   ``cfg.threshold`` the utterance passes; else dropped pre-STT.
3. On enrollment failure / centroid missing / model unavailable, the
   verifier returns ``True`` (accept) per the contract's "conservative
   on uncertainty" rule — an opt-in feature must never lock the user
   out of their own agent.

Install: ``pip install speechbrain torchaudio`` (both heavy; gate
behind ``[speaker]`` extra). Without speechbrain installed, ``setup``
raises a clear RuntimeError pointing at the install command.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from voice_agent.contracts.speaker import cosine_above_threshold
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


class EcapaSpeakerVerifier:
    """ECAPA-TDNN-based speaker verifier (speechbrain backend)."""

    name = "ecapa"

    def __init__(self) -> None:
        self._model: Any = None
        self._centroid: Optional[np.ndarray] = None
        self._centroid_path: Optional[Path] = None
        self._threshold: float = 0.5
        self._enrollment_path: Optional[Path] = None

    async def setup(self, cfg: Dict[str, Any]) -> None:
        try:
            # Lazy import — speechbrain is a heavy optional dep gated
            # behind the ``[speaker]`` extra. Importing at module-load
            # time would force every deployment to pay the cost.
            from speechbrain.inference.speaker import EncoderClassifier  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "speechbrain is not installed; run "
                "`pip install speechbrain torchaudio` "
                "or use `provider: null` until you're ready to wire "
                "real speaker verification."
            ) from exc

        self._threshold = float(cfg.get("threshold") or 0.5)
        self._centroid_path = Path(
            cfg.get("centroid_path") or "./voice_agent_data/speaker_centroid.npy"
        ).expanduser()
        self._enrollment_path = (
            Path(str(cfg.get("enrollment_path"))).expanduser()
            if cfg.get("enrollment_path")
            else None
        )

        loop = asyncio.get_running_loop()
        # ECAPA ships with config + checkpoint. Save to a stable
        # cache so a second restart doesn't re-download. ``run_opts``
        # CPU is the sane default for a workstation already loaded
        # with whisper + xtts on the GPU.
        savedir = Path(
            cfg.get("model_savedir") or "./voice_agent_data/speaker_model"
        ).expanduser()
        savedir.mkdir(parents=True, exist_ok=True)

        def _load() -> Any:
            return EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=str(savedir),
                run_opts={"device": "cpu"},
            )

        self._model = await loop.run_in_executor(None, _load)
        LOGGER.info(
            "🎙️ ECAPA speaker verifier ready (threshold=%.2f, centroid=%s)",
            self._threshold,
            self._centroid_path,
        )

        # Load centroid from disk if it exists, otherwise auto-enroll
        # from the configured enrollment WAV (if any).
        if self._centroid_path.is_file():
            try:
                self._centroid = np.load(str(self._centroid_path)).astype(
                    np.float32, copy=False
                )
                LOGGER.info(
                    "🎙️ loaded speaker centroid (dim=%d)",
                    int(self._centroid.size),
                )
            except Exception:
                LOGGER.warning(
                    "🎙️ centroid at %s exists but failed to load; "
                    "verifier will pass through until re-enrolled",
                    self._centroid_path,
                )
                self._centroid = None
        elif self._enrollment_path and self._enrollment_path.is_file():
            try:
                ok = await self._enroll_from_wav(self._enrollment_path)
            except Exception:
                ok = False
                LOGGER.warning(
                    "🎙️ auto-enroll from %s raised; verifier will pass "
                    "through until manually enrolled",
                    self._enrollment_path,
                    exc_info=True,
                )
            if not ok:
                LOGGER.warning(
                    "🎙️ auto-enroll from %s did NOT produce a centroid; "
                    "verifier is loaded but will pass through every "
                    "utterance (conservative-on-uncertainty). Inspect "
                    "the file's sample rate and duration.",
                    self._enrollment_path,
                )

    async def teardown(self) -> None:
        self._model = None
        self._centroid = None

    async def embed(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> Optional[np.ndarray]:
        """Compute a 192-dim L2-normalised speaker embedding."""

        if self._model is None:
            return None
        if audio.size == 0:
            return None
        # ECAPA expects 16 kHz mono float32 in [-1, 1]. Caller is
        # responsible for resampling if their pipeline runs at a
        # different rate; for convers the listen loop is 16 kHz so
        # this is a no-op.
        if sample_rate != 16000:
            LOGGER.debug(
                "🎙️ ECAPA embed: input sr=%d ≠ 16000; quality may degrade",
                sample_rate,
            )

        loop = asyncio.get_running_loop()

        def _encode() -> Optional[np.ndarray]:
            import torch  # type: ignore

            tensor = torch.from_numpy(audio.astype(np.float32, copy=False))
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0)  # (1, T)
            with torch.no_grad():
                emb = self._model.encode_batch(tensor)
            # encode_batch returns shape (1, 1, 192); squeeze to (192,).
            arr = emb.squeeze().cpu().numpy().astype(np.float32, copy=False)
            return arr

        try:
            return await loop.run_in_executor(None, _encode)
        except Exception:
            LOGGER.debug("🎙️ ECAPA embed failed", exc_info=True)
            return None

    async def enroll(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> None:
        """Compute the embedding of ``audio`` and persist as the centroid.

        v1 is single-shot enrollment: each call OVERWRITES the centroid.
        Future iterations could EMA-update across multiple short clips
        for robustness, but a single 30-second clip is the documented
        path for ECAPA-TDNN and produces good results.

        On any failure (extraction returned None, disk write raised),
        ``self._centroid`` is left in its prior state and the call is
        a no-op. Callers can detect success by checking
        ``self._centroid is not None`` after the call.
        """

        emb = await self.embed(audio, sample_rate)
        if emb is None:
            LOGGER.warning("🎙️ enrollment failed: could not produce embedding")
            return
        self._centroid = emb
        if self._centroid_path is not None:
            try:
                self._centroid_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(str(self._centroid_path), emb)
                LOGGER.info(
                    "🎙️ centroid saved to %s (dim=%d)",
                    self._centroid_path, int(emb.size),
                )
            except OSError:
                LOGGER.warning(
                    "🎙️ centroid write to %s failed (disk full / "
                    "permissions); centroid is in-memory only and will "
                    "NOT survive restart",
                    self._centroid_path, exc_info=True,
                )

    async def _enroll_from_wav(self, wav_path: Path) -> bool:
        """Read ``wav_path`` and enroll. Returns True on success, False
        on any failure (read error, sample-rate mismatch without a
        usable resampler, embedding extraction failure).

        Refuses non-16-kHz audio rather than silently producing a
        corrupted centroid that would poison every future verification.
        ECAPA-TDNN is trained at 16 kHz; off-rate input degrades the
        embedding silently. Operator should resample the enrollment
        WAV to 16 kHz once and re-run, OR install a resampler and
        widen this method to handle the swap.
        """

        loop = asyncio.get_running_loop()

        def _read() -> tuple[np.ndarray, int]:
            import soundfile as sf  # type: ignore

            audio, sr = sf.read(str(wav_path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)  # mix to mono
            return audio, int(sr)

        audio, sr = await loop.run_in_executor(None, _read)
        if sr != 16000:
            LOGGER.warning(
                "🎙️ enrollment WAV at %s is %d Hz; ECAPA-TDNN expects "
                "16000 Hz. Refusing to enroll — the resulting centroid "
                "would poison every verification. Resample the file "
                "(e.g. `sox in.wav -r 16000 out.wav`) and try again.",
                wav_path, sr,
            )
            return False
        await self.enroll(audio, sr)
        return self._centroid is not None

    async def is_target_speaker(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> bool:
        # Conservative-on-uncertainty: if the model isn't loaded, or
        # no centroid is enrolled, accept everything (same as null
        # verifier).
        if self._model is None or self._centroid is None:
            return True
        emb = await self.embed(audio, sample_rate)
        if emb is None:
            return True  # extraction failed → conservative pass-through
        return cosine_above_threshold(emb, self._centroid, self._threshold)


register_provider("speaker", "ecapa", EcapaSpeakerVerifier)


__all__ = ["EcapaSpeakerVerifier"]
