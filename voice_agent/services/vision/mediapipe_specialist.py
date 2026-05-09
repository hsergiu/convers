"""MediaPipe specialist VisionAnalyzer.

Per `MODULARIZATION_PLAN.md` §3.8 — the cheap, structured, 10 Hz path.
Outputs ``VisualEvent``s with structured payloads (``presence``,
``gesture``, ``face_emotion`` proxies, ``gaze``) so the LLM gets
discrete signals rather than free-form descriptions.

This v1 ships with a face / hand / pose detector triplet using
MediaPipe Tasks. ``mediapipe`` is lazy-imported — the registry
auto-import logs a WARN if the package isn't installed and the provider
fails cleanly at ``setup`` time.

Privacy (§3.8 / §16.2): refuses to run unless ``cfg["enabled"]`` is True.
The agent further gates on the ``vision.enabled`` config flag and the
optional indicator file.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncIterator, Dict, List, Optional

import numpy as np

from voice_agent.contracts.types import VideoFrame, VisualEvent
from voice_agent.contracts.vision import VisionAnalyzer
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


class MediaPipeSpecialist:
    """MediaPipe-Tasks-backed specialist (face + hands + pose)."""

    name = "mediapipe"
    fps_required = 10.0
    # MediaPipe handles both: ``stream`` for the continuous specialist
    # path, ``keyframe`` so the agent's EOU keyframe trigger can also use
    # this provider standalone (without a VLM).
    modes = ["stream", "keyframe"]

    def __init__(self) -> None:
        self._face: Any = None
        self._hands: Any = None
        self._pose: Any = None
        self._enabled: bool = False
        self._latest: Optional[VisualEvent] = None
        self._last_emit_at: float = 0.0
        self._min_interval_s: float = 0.1  # 10 Hz default
        # MediaPipe's solution objects are NOT thread-safe under
        # concurrent ``process()`` calls. Pin a single-worker executor so
        # ``stream`` and ``analyze_keyframe`` can never race even if
        # they're invoked at the same moment.
        self._executor: Optional[ThreadPoolExecutor] = None

    async def setup(self, cfg: Dict[str, Any]) -> None:
        self._enabled = bool(cfg.get("enabled", False))
        if not self._enabled:
            LOGGER.info("👁️ MediaPipe specialist loaded but disabled")
            return

        try:
            import mediapipe as mp  # type: ignore
        except ImportError as exc:
            raise RuntimeError("mediapipe is not installed") from exc

        self._min_interval_s = 1.0 / max(1.0, float(cfg.get("fps", self.fps_required)))

        # Single-worker pool serialises ``process()`` across stream and
        # keyframe paths so MediaPipe's non-thread-safe solution objects
        # never see concurrent calls.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mediapipe")
        loop = asyncio.get_running_loop()

        face_det = mp.solutions.face_detection.FaceDetection
        hands = mp.solutions.hands.Hands
        pose = mp.solutions.pose.Pose
        self._face = await loop.run_in_executor(self._executor, face_det)
        self._hands = await loop.run_in_executor(self._executor, hands)
        self._pose = await loop.run_in_executor(self._executor, pose)
        LOGGER.info("👁️ MediaPipe specialist ready (fps=%.1f)", 1.0 / self._min_interval_s)

    async def teardown(self) -> None:
        for det in (self._face, self._hands, self._pose):
            if det is not None and hasattr(det, "close"):
                try:
                    det.close()
                except Exception:  # pragma: no cover
                    LOGGER.debug("mediapipe close failed", exc_info=True)
        self._face = self._hands = self._pose = None
        self._latest = None
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def stream(
        self,
        frames: AsyncIterator[VideoFrame],
    ) -> AsyncIterator[VisualEvent]:
        return self._stream_impl(frames)

    async def _stream_impl(
        self,
        frames: AsyncIterator[VideoFrame],
    ) -> AsyncIterator[VisualEvent]:
        if not self._enabled:
            async for _ in frames:
                pass  # drain politely; emit nothing
            return

        loop = asyncio.get_running_loop()
        async for frame in frames:
            now = time.time()
            if now - self._last_emit_at < self._min_interval_s:
                continue
            self._last_emit_at = now
            event = await loop.run_in_executor(self._executor, self._analyze_sync, frame)
            self._latest = event
            yield event

    async def analyze_keyframe(self, frame: VideoFrame) -> VisualEvent:
        if not self._enabled:
            return VisualEvent(kind="presence", payload={"present": False}, timestamp=frame.timestamp)
        loop = asyncio.get_running_loop()
        event = await loop.run_in_executor(self._executor, self._analyze_sync, frame)
        self._latest = event
        return event

    def _analyze_sync(self, frame: VideoFrame) -> VisualEvent:
        # ``frame.pixels`` is RGB by contract — see
        # ``agent._capture_camera_frame``. MediaPipe also expects RGB, so
        # no conversion is needed; just ensure the memory layout is C-contiguous.
        rgb = np.ascontiguousarray(frame.pixels)

        face_count = 0
        if self._face is not None:
            face_res = self._face.process(rgb)
            face_count = len(face_res.detections or [])

        hand_count = 0
        gesture: Optional[str] = None
        if self._hands is not None:
            hand_res = self._hands.process(rgb)
            hand_count = len(hand_res.multi_handedness or [])
            if hand_count > 0:
                gesture = "hand_visible"

        present = face_count > 0
        payload: Dict[str, Any] = {
            "present": present,
            "faces": face_count,
            "hands": hand_count,
        }
        if gesture:
            payload["gesture"] = gesture

        kind = "gesture" if gesture else "presence"
        return VisualEvent(kind=kind, payload=payload, timestamp=frame.timestamp)

    def latest(self) -> Optional[VisualEvent]:
        return self._latest


register_provider("vision", "mediapipe", MediaPipeSpecialist)


_: Optional[VisionAnalyzer] = None  # type: ignore[assignment]


__all__ = ["MediaPipeSpecialist"]
