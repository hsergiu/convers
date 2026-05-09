"""VAD provider contract — see `MODULARIZATION_PLAN.md` §3.1."""

from __future__ import annotations

from typing import Any, Dict, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class VADProvider(Protocol):
    """Voice-activity detection.

    A frame is ``np.float32`` mono PCM at ``sample_rate``. Implementations
    may keep their own ring buffer for context; ``is_speech`` returns the
    detector's verdict for the *most recent* frame.
    """

    name: str
    sample_rate: int

    async def setup(self, cfg: Dict[str, Any]) -> None: ...

    async def is_speech(self, frame: np.ndarray) -> bool: ...

    async def teardown(self) -> None: ...


__all__ = ["VADProvider"]
