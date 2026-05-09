"""Default speaker verifier — always accepts.

Drop-in for when speaker verification is disabled (the default) or
when the operator has not yet enrolled a reference voice. Lets every
utterance through to STT — same behavior as if the verifier was
absent. Exists as a registered provider so the listen-loop integration
can call ``is_target_speaker(...)`` unconditionally without an
``if verifier is not None:`` branch at every call site.

When the operator wires a real verifier (e.g., ``ecapa`` or
``pyannote``) by config, this provider is replaced via the registry.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from voice_agent.registry import register_provider


class NullSpeakerVerifier:
    """No-op speaker verifier; ``is_target_speaker`` always returns True.

    ``embed`` returns ``None`` (no signal); ``enroll`` is a no-op. This
    matches the "conservative on uncertainty" rule by design — a
    deployment with no real verifier configured behaves identically to
    one without verification at all.
    """

    name = "null"

    async def setup(self, cfg: Dict[str, Any]) -> None:
        return

    async def teardown(self) -> None:
        return

    async def embed(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> Optional[np.ndarray]:
        return None

    async def enroll(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> None:
        return

    async def is_target_speaker(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> bool:
        return True


register_provider("speaker", "null", NullSpeakerVerifier)


__all__ = ["NullSpeakerVerifier"]
