"""Speaker-verification contract.

Single-user voice agents have a hard prior: only one person should ever
trigger the agent. Without verification, every utterance the mic
captures — TV, podcast, spouse, visitor, the user's own dog barking —
runs through STT and gets folded into memory / belief reflections. This
contract gates the listen-loop on speaker identity so non-target audio
is dropped pre-STT, becoming a "ghost" event that never reaches the
LLM, the journal, the profile, or the belief store.

The Protocol is async to match the rest of the provider surface, even
though some implementations (cosine over a pre-computed centroid) are
synchronous in practice. Implementations MUST be conservative: when in
doubt — model load failed, audio too short, embedding unavailable —
return ``True`` (accept). Locking the user out of their own agent is a
worse failure mode than letting an occasional non-target utterance
through, so default to permissive on uncertainty.

The :func:`cosine_above_threshold` helper is provided for centroid-based
implementations that hold a pre-computed reference embedding from a
30-second enrollment clip. Most speaker-embedding models (ECAPA-TDNN,
pyannote, x-vector, ResNet-based architectures) produce L2-normalisable
fixed-length vectors where cosine similarity is the standard distance.

See ``AGENT_INTERNALS.md`` (when wired up) for integration order — the
verifier runs at the FSM ``INGESTING → VERIFYING`` boundary, BEFORE
``TRANSCRIBING`` is reached. Rejected utterances transition
``VERIFYING → IDLE`` and never enter the LLM path.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class SpeakerVerifier(Protocol):
    """Per-utterance gate: is this the registered user speaking?

    Three operations on the contract:
    - ``embed(audio, sr) -> vector | None`` — produce a fixed-length
      speaker representation. Implementations may return None on
      audio too short / model unavailable / extraction failed.
    - ``enroll(audio, sr) -> None`` — record / update the registered
      user's centroid from a known-good clip (typically ~30 s during
      a one-time onboarding flow). The implementation persists the
      centroid (e.g. on disk) so it survives restart.
    - ``is_target_speaker(audio, sr) -> bool`` — gate for the listen
      loop: True passes through to STT, False drops as a ghost event.
      Conservative on uncertainty: return True when the verifier
      itself cannot make a confident judgement, rather than locking
      the user out of their own agent.

    Including ``embed`` and ``enroll`` on the Protocol up-front means
    every concrete implementation (ECAPA-TDNN, pyannote, x-vector,
    a future audio-LM) speaks the same shape — the agent's wiring
    code doesn't need to ``isinstance``-sniff per provider to find an
    enrollment hook.
    """

    name: str

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def teardown(self) -> None: ...

    async def embed(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> Optional[np.ndarray]:
        """Compute a speaker embedding for ``audio``.

        Returns ``None`` when the embedder can't produce a meaningful
        vector (audio shorter than the model's minimum window, model
        not loaded, extraction raised, etc.). Callers treat ``None``
        as "no signal" — typically pass through with the conservative
        accept rule.
        """

    async def enroll(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> None:
        """Persist this clip as the (or part of the) registered user's
        centroid. Implementations decide whether enrollment is
        single-shot (overwrite the centroid) or accumulating (EMA-update
        across multiple calls); both shapes satisfy the contract."""

    async def is_target_speaker(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> bool:
        """Return True iff this utterance is the enrolled user.

        Implementations MUST be conservative: when the verifier itself
        is unable to make a confident judgement (model not loaded,
        audio too short, embedding extractor failed, no enrollment
        present, …), return True rather than rejecting. Locking the
        user out of their own agent is a worse failure than letting
        through a non-target utterance occasionally.
        """


def cosine_above_threshold(
    embedding: np.ndarray,
    centroid: np.ndarray,
    threshold: float,
) -> bool:
    """L2-normalised cosine ≥ threshold.

    Convenience for centroid-based ``SpeakerVerifier`` implementations.
    Stays in the input dtype (typically float32 from the embedder); a
    silent float64 upcast was wasting an allocation per utterance.

    Returns ``False`` on:
    - shape / dim / ndim mismatch,
    - non-numeric dtype (object, string, etc.),
    - near-zero norm on either vector (no NaN propagation).

    Callers layer the "be conservative on uncertainty" rule on top —
    e.g. a `SpeakerVerifier` may treat False as "reject" only when its
    embedder loaded successfully and otherwise pass through.
    """

    if embedding.ndim != 1 or centroid.ndim != 1:
        return False
    if embedding.shape != centroid.shape:
        return False
    # Numeric-dtype guard: an object/string array would slip past the
    # shape check and raise TypeError inside ``np.linalg.norm``. The
    # helper is documented to return False on bad input, not raise.
    if not (np.issubdtype(embedding.dtype, np.number)
            and np.issubdtype(centroid.dtype, np.number)):
        return False
    # Float32-safe near-zero floor. ``1e-12`` was below float32's ~1.2e-7
    # resolution, letting a near-silent embedding produce ``cos = dot / 5e-8``
    # = nonsense numerator/denominator garbage. Use 1e-6 so the floor is
    # strictly above float32's smallest normal magnitudes for unit-ish
    # vectors but well below any real speaker embedding.
    a_norm = float(np.linalg.norm(embedding))
    b_norm = float(np.linalg.norm(centroid))
    if a_norm < 1e-6 or b_norm < 1e-6:
        return False
    cos = float(np.dot(embedding, centroid)) / (a_norm * b_norm)
    return cos >= float(threshold)


__all__ = ["SpeakerVerifier", "cosine_above_threshold"]
