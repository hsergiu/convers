"""Local-files recorder — segmented WAV + JSONL transcript.

The v1 implementation of `MODULARIZATION_PLAN.md` §15. Audio is written
as 16-bit PCM WAV via stdlib ``wave`` (no ffmpeg / extra deps); the
transcript is one JSONL file per day; segments rotate at a configurable
wall-clock interval (default 5 min).

What this v1 deliberately leaves to later phases:
  * Opus encoding (would need ffmpeg or pyogg) — §15.5 default.
  * H.264 video — lands in Phase 6 with the Vision module.
  * Encryption-at-rest — opt-in per §15.6 and §16.4.

Privacy floor enforced from day one (§15.6):
  * Default ``enabled = False``.
  * Pause-indicator file is touched whenever capture is *not* paused, so a
    UI / status bar / GPIO LED can watch it.
  * ``pause()`` flushes the current writer immediately and clears the
    indicator before returning.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from voice_agent.contracts.recorder import RecorderProvider, Segment
from voice_agent.contracts.types import AudioFrame, ConversationEvent, VideoFrame
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)

_WAV_SUFFIX = ".wav"
_PARTIAL_SUFFIX = ".partial.wav"


class LocalFilesRecorder:
    """``RecorderProvider`` writing segmented WAV + JSONL transcript."""

    name = "local_files"
    enabled = False  # set in setup() from cfg

    def __init__(self) -> None:
        self._root: Path = Path("./recordings")
        self._segment_interval_s: int = 300
        self._sample_rate: int = 16000
        self._indicator: Optional[Path] = None
        self._paused: bool = False

        self._segment_started_at: Optional[datetime] = None
        self._segment_started_mono: float = 0.0
        self._wav_path_partial: Optional[Path] = None
        self._wav_writer: Optional[wave.Wave_write] = None
        self._wav_bytes: int = 0

        self._transcript_path: Optional[Path] = None
        self._segment_lock = asyncio.Lock()
        self._warned_sr_mismatch: bool = False

    # --- Lifecycle -------------------------------------------------------

    async def setup(self, cfg: Dict[str, Any]) -> None:
        self.enabled = bool(cfg.get("enabled", False))
        self._root = Path(str(cfg.get("root") or "./recordings")).expanduser()
        self._segment_interval_s = int(cfg.get("segment_interval_s", 300))
        self._sample_rate = int(cfg.get("sample_rate", 16000))
        indicator = cfg.get("pause_indicator_path")
        self._indicator = Path(str(indicator)).expanduser() if indicator else None

        if self.enabled:
            self._root.mkdir(parents=True, exist_ok=True)
            self._touch_indicator(active=True)
            await self._open_segment_locked_unsafe()
            LOGGER.info(
                "📼 LocalFilesRecorder armed (root=%s, segment=%ds)",
                self._root,
                self._segment_interval_s,
            )
        else:
            LOGGER.info("📼 LocalFilesRecorder loaded but disabled")

    async def teardown(self) -> None:
        async with self._segment_lock:
            self._close_segment_unsafe(reason="teardown")
        self._touch_indicator(active=False)

    # --- Sinks -----------------------------------------------------------

    async def write_audio(self, frame: AudioFrame) -> None:
        if not self.enabled or self._paused:
            return
        async with self._segment_lock:
            await self._maybe_rotate_unsafe()
            # ``wave.writeframes`` does sync disk I/O. Keeping it off the
            # asyncio loop thread satisfies §15.7 ("never block the
            # audio/video producers"). The asyncio lock is still held
            # while we await — that prevents a concurrent ``rotate`` from
            # closing the writer mid-call, but doesn't peg the event loop.
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._write_audio_unsafe, frame)

    async def write_video(self, frame: VideoFrame) -> None:
        # Phase 6 work — see §16.4 / §15.7 (NVENC). v1 silently drops video
        # so the orchestrator can call this unconditionally once the camera
        # path lights up.
        return None

    async def write_event(self, event: ConversationEvent) -> None:
        if not self.enabled or self._paused:
            return
        async with self._segment_lock:
            await self._maybe_rotate_unsafe()
            # JSONL append touches the disk too; offload for the same
            # reason as ``write_audio``.
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._write_event_unsafe, event)

    # --- Segment lifecycle ----------------------------------------------

    async def rotate(self) -> Segment:
        async with self._segment_lock:
            seg = self._close_segment_unsafe(reason="rotate")
            if self.enabled and not self._paused:
                await self._open_segment_locked_unsafe()
            return seg

    async def pause(self) -> None:
        async with self._segment_lock:
            self._paused = True
            self._close_segment_unsafe(reason="pause")
        self._touch_indicator(active=False)

    async def resume(self) -> None:
        async with self._segment_lock:
            self._paused = False
            if self.enabled:
                await self._open_segment_locked_unsafe()
        if self.enabled:
            self._touch_indicator(active=True)

    def list_segments(
        self,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
    ) -> List[Segment]:
        if not self._root.exists():
            return []

        out: List[Segment] = []
        for day_dir in sorted(self._root.iterdir()):
            if not day_dir.is_dir():
                continue
            transcript = day_dir / f"transcript_{day_dir.name}.jsonl"
            for wav_file in sorted(day_dir.glob(f"audio_*{_WAV_SUFFIX}")):
                started_at = _parse_segment_timestamp(wav_file.name)
                if started_at is None:
                    continue
                if since and started_at < since:
                    continue
                if until and started_at > until:
                    continue
                duration = _wav_duration(wav_file)
                bytes_on_disk = wav_file.stat().st_size + (
                    transcript.stat().st_size if transcript.exists() else 0
                )
                out.append(
                    Segment(
                        started_at=started_at,
                        duration_s=duration,
                        audio_path=wav_file,
                        video_path=None,
                        transcript_path=transcript if transcript.exists() else None,
                        bytes_on_disk=bytes_on_disk,
                    )
                )
        return out

    # --- Internals (must be called with _segment_lock held) -------------

    async def _maybe_rotate_unsafe(self) -> None:
        if self._wav_writer is None:
            await self._open_segment_locked_unsafe()
            return
        elapsed = time.monotonic() - self._segment_started_mono
        if self._segment_interval_s > 0 and elapsed >= self._segment_interval_s:
            self._close_segment_unsafe(reason="interval")
            await self._open_segment_locked_unsafe()

    async def _open_segment_locked_unsafe(self) -> None:
        now = datetime.now(timezone.utc)
        day_dir = self._root / now.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)

        ts = now.strftime("%Y-%m-%dT%H-%M-%SZ")
        partial = day_dir / f"audio_{ts}{_PARTIAL_SUFFIX}"

        loop = asyncio.get_running_loop()
        writer = await loop.run_in_executor(None, self._open_wav, partial)

        self._wav_path_partial = partial
        self._wav_writer = writer
        self._wav_bytes = 0
        self._segment_started_at = now
        self._segment_started_mono = time.monotonic()
        self._transcript_path = day_dir / f"transcript_{now.strftime('%Y-%m-%d')}.jsonl"

    def _open_wav(self, path: Path) -> wave.Wave_write:
        writer = wave.open(str(path), "wb")
        writer.setnchannels(1)
        writer.setsampwidth(2)  # 16-bit PCM
        writer.setframerate(self._sample_rate)
        return writer

    def _close_segment_unsafe(self, *, reason: str) -> Segment:
        wav_path: Optional[Path] = None
        if self._wav_writer is not None:
            try:
                self._wav_writer.close()
            except Exception:  # pragma: no cover
                LOGGER.debug("wave close failed (%s)", reason, exc_info=True)
            partial = self._wav_path_partial
            if partial is not None and partial.exists():
                final = partial.with_name(partial.name.replace(_PARTIAL_SUFFIX, _WAV_SUFFIX))
                try:
                    partial.rename(final)
                    wav_path = final
                except OSError as exc:  # pragma: no cover - permission edge
                    LOGGER.warning("could not promote partial WAV %s: %s", partial, exc)
                    wav_path = partial

        duration = (
            time.monotonic() - self._segment_started_mono
            if self._segment_started_mono
            else 0.0
        )
        seg = Segment(
            started_at=self._segment_started_at or datetime.now(timezone.utc),
            duration_s=max(0.0, duration),
            audio_path=wav_path,
            video_path=None,
            transcript_path=self._transcript_path,
            bytes_on_disk=self._wav_bytes,
        )

        self._wav_writer = None
        self._wav_path_partial = None
        self._wav_bytes = 0
        self._segment_started_at = None
        self._segment_started_mono = 0.0
        return seg

    def _write_audio_unsafe(self, frame: AudioFrame) -> None:
        if self._wav_writer is None:
            return
        if frame.sample_rate != self._sample_rate:
            if not self._warned_sr_mismatch:
                LOGGER.warning(
                    "ignoring audio frames at sr=%d (recorder configured for %d) — "
                    "configure recorder.sample_rate or resample upstream",
                    frame.sample_rate,
                    self._sample_rate,
                )
                self._warned_sr_mismatch = True
            return
        if frame.samples.size == 0:
            return
        # float32 [-1.0, 1.0] → int16 PCM. ``np.clip`` defends against the
        # rare TTS / preprocessing path that emits values just outside the
        # nominal range; without it a single hot sample can wrap to silence.
        clipped = np.clip(frame.samples, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16, copy=False)
        data = pcm.tobytes()
        try:
            self._wav_writer.writeframes(data)
        except Exception:  # pragma: no cover
            LOGGER.debug("WAV writeframes failed", exc_info=True)
            return
        self._wav_bytes += len(data)

    def _write_event_unsafe(self, event: ConversationEvent) -> None:
        if self._transcript_path is None:
            return
        record = {
            "ts": event.timestamp.astimezone(timezone.utc).isoformat()
            if event.timestamp
            else datetime.now(timezone.utc).isoformat(),
            "kind": event.kind,
            **{k: v for k, v in event.payload.items() if _jsonable(v)},
        }
        try:
            with self._transcript_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:  # pragma: no cover - disk full path
            LOGGER.warning("transcript write failed: %s", exc)

    # --- Privacy indicator ----------------------------------------------

    def _touch_indicator(self, *, active: bool) -> None:
        if self._indicator is None:
            return
        try:
            if active:
                self._indicator.parent.mkdir(parents=True, exist_ok=True)
                self._indicator.touch(exist_ok=True)
            elif self._indicator.exists():
                self._indicator.unlink()
        except OSError as exc:  # pragma: no cover
            LOGGER.debug("indicator touch failed: %s", exc)


def _jsonable(value: Any) -> bool:
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


def _parse_segment_timestamp(filename: str) -> Optional[datetime]:
    # ``audio_2026-05-02T14-30-00Z.wav`` → datetime(2026,5,2,14,30,0, UTC).
    stem = filename
    if stem.endswith(_WAV_SUFFIX):
        stem = stem[: -len(_WAV_SUFFIX)]
    elif stem.endswith(_PARTIAL_SUFFIX):
        stem = stem[: -len(_PARTIAL_SUFFIX)]
    if not stem.startswith("audio_"):
        return None
    ts = stem[len("audio_") :]
    # Convert ``YYYY-MM-DDTHH-MM-SSZ`` → ``YYYY-MM-DDTHH:MM:SS+00:00``.
    if not ts.endswith("Z"):
        return None
    body = ts[:-1]
    try:
        date_part, time_part = body.split("T", 1)
        time_part = time_part.replace("-", ":")
        return datetime.fromisoformat(f"{date_part}T{time_part}+00:00")
    except ValueError:
        return None


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 1
            return frames / rate
    except Exception:  # pragma: no cover
        return 0.0


register_provider("recorder", "local_files", LocalFilesRecorder)


_: Optional[RecorderProvider] = None  # type: ignore[assignment]


__all__ = ["LocalFilesRecorder"]
