"""Browser audio transport — phone (or laptop) browser as the mic+speaker.

Serves a small HTML page on a local FastAPI server (HTTPS, self-signed
cert auto-generated). The page captures mic audio with `getUserMedia` +
an `AudioWorklet`, downsamples to 16 kHz mono PCM16, and streams it over
a WebSocket. TTS playback comes back the same way and the page plays it
through the device's speaker.

The transport mimics the Rust ``AudioBuffer`` API via
:class:`_BrowserAudioBuffer`, so ``HybridVoiceAgent`` consumes it through
``self.audio_buffer.record_chunk()`` / ``play_audio()`` exactly like the
local CPAL path. No changes to ``agent.py`` are required.

Audio-only for v1; ``video_in`` is a stub so the vision module sees no
frames. Extending to video is additive — the WebSocket protocol already
reserves a frame-type byte (see :func:`_handle_websocket`).
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
import os
import queue
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional, Tuple

import numpy as np

from voice_agent import events as events_bus
from voice_agent.contracts.audio import AudioBuffer
from voice_agent.contracts.transport import (
    TransportCapabilities,
    TransportProvider,
)
from voice_agent.contracts.types import AudioChunk, AudioFrame, VideoFrame
from voice_agent.registry import register_provider

# FastAPI / uvicorn imports happen at module level (guarded) — *not* inside
# the route-builder function — because `from __future__ import annotations`
# above makes type hints lazy strings that ``typing.get_type_hints`` only
# resolves against this module's globals, not the function's locals. Without
# ``WebSocket`` visible here, FastAPI mis-classifies the ``ws: WebSocket``
# parameter as a query string (`websocket_param_name=None`,
# `query_params=[ws]`) and the upgrade fails with 403.
#
# The try/except keeps the module importable on environments without the
# `[browser]` extra installed; ``BrowserAudioTransport.bring_up()`` raises
# clearly if someone selects this transport without the deps.
try:
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, HTMLResponse, Response
except ImportError:  # pragma: no cover - browser extra not installed
    FastAPI = None  # type: ignore[assignment,misc]
    Request = None  # type: ignore[assignment,misc]
    WebSocket = None  # type: ignore[assignment,misc]
    WebSocketDisconnect = None  # type: ignore[assignment,misc]
    FileResponse = HTMLResponse = Response = None  # type: ignore[assignment,misc]

LOGGER = logging.getLogger(__name__)

# Wire format constants. Both directions: little-endian int16 mono PCM,
# preceded by a 6-byte header (1B type, 1B reserved, 4B sample_rate LE).
# Frame type 0x01 = audio. Reserved for later: 0x02 = video JPEG.
_FRAME_AUDIO = 0x01
_HEADER_FMT = "<BBI"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)

# Browser-side head-start before first-chunk playback. **Must match
# ``FRESH_HEAD_MS`` in static/index.html.** The browser schedules the
# first chunk at ``audioCtx.currentTime + FRESH_HEAD_MS`` to absorb
# network jitter; the server tracks ``_playback_end_wall`` in real
# wall-clock time, so on a new utterance we shift the estimated end
# by this offset. Without it, ``is_playback_active()`` flips False
# ~500 ms early and the streaming worker's wait loop exits before the
# browser has finished playing — the tail of every response gets cut.
_BROWSER_HEAD_START_S = 0.5


class _BrowserAudioBuffer:
    """Thread-safe shim that exposes the Rust ``AudioBuffer`` surface.

    The agent treats the audio buffer as a synchronous, blocking object:
    ``record_chunk`` blocks until a chunk arrives, ``play_audio`` enqueues
    output without blocking. We back both directions with ``queue.Queue``
    so the FastAPI WebSocket handler (running on a uvicorn thread) and
    the agent's streaming loop (the main thread) can communicate without
    sharing a mutex of their own.

    Unlike the Rust ``AudioBuffer`` (``#[pyclass(unsendable)]``), this is
    plain Python — every method is safe to call from any thread. The
    agent uses :attr:`play_audio_thread_safe` to decide whether it can
    move the streaming-response consumer off the main listen loop (so
    barge-in detection keeps polling ``record_chunk`` while TTS plays).
    """

    play_audio_thread_safe = True

    def __init__(self, sample_rate: int, chunk_size: int) -> None:
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size

        # Mic chunks waiting to be consumed by the agent.
        # Capacity ~5 s of audio at 50 ms frames. Drop-oldest on
        # overflow. We rely on `_drain_in_queue` at TTS-start (rather
        # than a tiny maxsize) to prevent backlog from synthesis time
        # falsely tripping barge-in — making maxsize too small was
        # eating the user's *current* barge-in attempt during a slow
        # processing tick.
        self._in_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=100)
        # TTS chunks waiting to be sent to the browser. Sized to hold a
        # full long-form utterance (~7 min @ 100 ms slices) because
        # ``play_audio`` enqueues the *entire* synthesized buffer in one
        # tight loop while ``pump_out`` drains it slowly (paced at half
        # chunk duration). With the previous maxsize=200 a >20 s
        # utterance would overflow mid-loop; the ``queue.Full`` branch
        # below would drop the *oldest* chunks, throwing away the start
        # of the audio and leaving only the tail. User-visible symptom:
        # "agent's TTS starts from the middle / last paragraph". Now
        # large enough that any realistic single utterance fits, and
        # any genuine overflow drops the *newest* chunks (truncated
        # tail) with a loud warning rather than silently dropping the
        # head.
        self._out_queue: "queue.Queue[Tuple[np.ndarray, int]]" = queue.Queue(maxsize=4096)
        self._out_overflow_dropped: int = 0
        # Control messages (e.g. "stop") that need to reach the browser
        # out-of-band from the audio stream. Barge-in posts "stop" here so
        # pump_out can forward it as a JSON text frame; without this, audio
        # already on the wire keeps playing in the browser even after the
        # agent's stop_playback() drains the server-side queue.
        self._control_queue: "queue.Queue[str]" = queue.Queue(maxsize=16)

        self._stream_started = threading.Event()
        self._stop_requested = threading.Event()
        self._playback_active = threading.Event()

        # Wall-clock instant when the audio we've forwarded to the
        # browser is expected to finish playing. The browser schedules
        # received chunks back-to-back via its playbackCursor, so this
        # number is "now() + (sum of audio durations sent) - (time
        # already elapsed)". `is_playback_active` returns True while
        # this is in the future. Tracking it here, instead of the
        # length of the server-side out_queue, is the only reliable
        # way for the agent's barge-in detector to know the *browser*
        # is still talking — server-side queues drain in ~50 ms even
        # when the browser has 15 s of audio buffered.
        self._playback_end_wall: float = 0.0
        self._playback_lock = threading.Lock()
        # True while a WebSocket is actively pumping audio out. Off until
        # the first ``_handle_websocket`` runs and after every disconnect.
        # Without this flag, ``play_audio`` calls during a WS-disconnect
        # gap keep advancing ``_playback_end_wall``, which makes
        # ``is_playback_active()`` return True for the streaming worker's
        # drain wait — up to ``_STREAM_PLAYBACK_DRAIN_DEADLINE_S = 120 s``.
        # Gated inside the same lock as the wall update so a
        # ``mark_client_connected(False)`` racing with an in-flight
        # ``play_audio`` is deterministic: whichever holds the lock last
        # wins, and on disconnect that's always the disconnect path.
        self._client_connected: bool = False

        # Diagnostic counters for mic flow visibility.
        self._mic_frame_count: int = 0
        self._mic_peak_acc: float = 0.0
        self._mic_rms_acc: float = 0.0
        self._dropped_in_count: int = 0

    # --- AudioBuffer-compatible API (called by agent.py) -------------------

    def start_stream(self) -> None:
        self._stream_started.set()

    def stop_stream(self) -> None:
        self._stop_requested.set()

    def record_chunk(self) -> np.ndarray:
        """Block until a mic chunk is available, or stream stops.

        Returns float32 mono samples at ``sample_rate``. On stop, returns
        a silent chunk so the caller's loop can notice the stop event on
        the next iteration without raising.
        """

        while not self._stop_requested.is_set():
            try:
                return self._in_queue.get(timeout=0.25)
            except queue.Empty:
                continue
        return np.zeros(self.chunk_size, dtype=np.float32)

    def preprocess_for_vad(self, chunk: np.ndarray) -> np.ndarray:
        """No-op — browser ``getUserMedia`` already runs platform AEC/AGC."""

        return np.asarray(chunk, dtype=np.float32)

    def play_audio(self, samples: Any, sample_rate: int) -> None:
        """Queue audio for the browser to play.

        The blocking TTS path (``_speak_via_rust`` in agent.py) hands us
        the *entire* utterance as a single array — multi-second numpy
        chunks. Splitting into ~100 ms slices before queueing keeps each
        WebSocket frame small (well under the websockets-library default
        max-message size) and lets the browser begin playback while
        later slices are still arriving — i.e., gives the non-streaming
        TTS path streaming-shaped delivery.
        """

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return

        rate = int(sample_rate)
        slice_samples = max(1024, int(rate * 0.1))  # ~100 ms per slice
        duration = len(arr) / float(rate)
        now = time.time()

        with self._playback_lock:
            # No client to send to — drop the chunk and DON'T advance
            # ``_playback_end_wall``. Without this, the streaming worker's
            # drain wait (``is_playback_active`` polling) sees the wall
            # in the future and hangs up to 120 s for a browser that
            # already went away. Drop is silent: the producer's churn
            # is wasted GPU time but doesn't deadlock anything.
            if not self._client_connected:
                return
            new_utterance = self._playback_end_wall <= now
            # Schedule this utterance back-to-back with whatever's still
            # playing (or starting from `now` if nothing is). For a new
            # utterance, include the browser's ``FRESH_HEAD_MS`` head-start
            # so the wall-clock estimate matches the browser's actual
            # playback finish — otherwise the streaming worker thinks
            # playback is done ~500 ms before it really is and cuts off
            # the tail.
            base = max(now, self._playback_end_wall)
            if new_utterance:
                base += _BROWSER_HEAD_START_S
            self._playback_end_wall = base + duration
        self._playback_active.set()

        if new_utterance:
            # Transition from "no playback" to "TTS starting now". Drop
            # any mic frames captured during the prior LLM+synth call so
            # the agent's barge-in detector starts counting from this
            # instant, not from before the agent began speaking. Without
            # this, the backlog accumulated during 1-2 s of synthesis
            # (room noise, breathing, distant cross-talk) gets pumped
            # through the "during playback" path the moment TTS starts,
            # crosses interrupt_min_samples almost immediately, and the
            # agent stops itself before the user hears more than a
            # syllable.
            self._drain_in_queue()

        for start in range(0, len(arr), slice_samples):
            piece = arr[start : start + slice_samples]
            try:
                self._out_queue.put_nowait((piece, rate))
            except queue.Full:
                # Drop *newest*: keep the start of the utterance intact
                # even if the tail is lost. Dropping the oldest (the
                # previous behaviour) made long responses start from
                # the middle. With maxsize=4096 this branch should
                # essentially never trigger; if it does, log loudly so
                # the next bug isn't silent.
                remaining = (len(arr) - start + slice_samples - 1) // slice_samples
                self._out_overflow_dropped += remaining
                LOGGER.warning(
                    "🛑 TTS out-queue full (maxsize=%d): dropping %d tail chunk(s) "
                    "to keep utterance start intact. Cumulative drops: %d. "
                    "Consider splitting LLM output or raising maxsize.",
                    self._out_queue.maxsize, remaining, self._out_overflow_dropped,
                )
                break

    def _drain_in_queue(self) -> None:
        dropped = 0
        try:
            while True:
                self._in_queue.get_nowait()
                dropped += 1
        except queue.Empty:
            pass
        if dropped:
            LOGGER.info(
                "🧹 dropped %d pre-TTS mic frame(s) so barge-in counts only post-playback audio",
                dropped,
            )

    def is_playback_active(self) -> bool:
        with self._playback_lock:
            return time.time() < self._playback_end_wall

    def stop_playback(self) -> None:
        """Barge-in: drop everything queued and tell the browser to halt.

        Without the "stop" control message, the browser would keep playing
        any chunks already buffered in its AudioBufferSourceNodes — the
        agent would generate a new turn and the user would hear the old
        TTS finish first.
        """

        self.clear_buffer()
        try:
            self._control_queue.put_nowait("stop")
        except queue.Full:
            pass  # a stop is already pending

    def clear_buffer(self) -> None:
        try:
            while True:
                self._out_queue.get_nowait()
        except queue.Empty:
            pass
        with self._playback_lock:
            self._playback_end_wall = 0.0
        self._playback_active.clear()

    def mark_client_connected(self, connected: bool) -> None:
        """Track whether a WebSocket client is actively pumping audio out.

        Called from ``_handle_websocket`` at entry (True) and after the
        bidirectional pumps finish (False). On disconnect, the flag flip
        AND the wall-clock zero happen under the same lock as
        ``play_audio``'s update — so an in-flight ``play_audio`` either
        runs entirely before the disconnect (its update gets clobbered
        on the next call's early-return) or runs entirely after (the
        flag gate fires, no update). No race that leaves the wall in
        the future after a disconnect.

        Outside the lock we also drain the audio and control queues:
        - ``_out_queue`` would otherwise deliver pre-disconnect TTS
          chunks to the next reconnected client (often ``stop``-stale).
        - ``_control_queue`` would deliver pre-disconnect ``stop``
          commands (e.g. from a barge-in that fired right before the
          drop) to a fresh utterance — phantom interrupt.
        """
        with self._playback_lock:
            self._client_connected = connected
            if not connected:
                self._playback_end_wall = 0.0
        if not connected:
            try:
                while True:
                    self._out_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                while True:
                    self._control_queue.get_nowait()
            except queue.Empty:
                pass
            self._playback_active.clear()

    # --- WebSocket-side API (called by the FastAPI handler) ----------------

    def push_mic_samples(self, samples: np.ndarray) -> None:
        """Receive a chunk from the browser. Drops oldest if the agent stalls.

        Periodic diagnostic log (~once/sec) reports the energy of frames
        actually reaching the agent so we can tell whether barge-in
        misses are because (a) frames aren't arriving, (b) arrive but
        below the energy threshold, or (c) something else entirely.
        """

        try:
            self._in_queue.put_nowait(samples)
        except queue.Full:
            self._dropped_in_count += 1
            if self._dropped_in_count == 1 or self._dropped_in_count % 10 == 0:
                LOGGER.warning(
                    "📥 mic-queue full, dropping oldest (cumulative drops: %d)",
                    self._dropped_in_count,
                )
            try:
                self._in_queue.get_nowait()
                self._in_queue.put_nowait(samples)
            except queue.Empty:
                pass

        # ~1 frame per 50 ms → log every 20 frames ≈ once a second.
        self._mic_frame_count += 1
        if samples.size:
            peak = float(np.max(np.abs(samples)))
            rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
            self._mic_peak_acc = max(self._mic_peak_acc, peak)
            self._mic_rms_acc += rms
        if self._mic_frame_count % 20 == 0:
            avg_rms = self._mic_rms_acc / 20.0
            # DEBUG-level: a once-per-second INFO log was hiding the
            # actual conversation in normal operation. Backpressure has
            # its own WARNING (mic-queue full above), so the only
            # remaining use for this is troubleshooting "agent isn't
            # hearing me" — flip ``VOICE_AGENT_LOG_LEVEL=DEBUG`` for it.
            LOGGER.debug(
                "📥 mic last 20 frames: peak %.3f, avg RMS %.3f, queue depth %d/%d",
                self._mic_peak_acc, avg_rms,
                self._in_queue.qsize(), self._in_queue.maxsize,
            )
            self._mic_peak_acc = 0.0
            self._mic_rms_acc = 0.0

    def pop_tts_chunk(self, timeout: float = 0.05) -> Optional[Tuple[np.ndarray, int]]:
        """Pull the next chunk to send to the browser (or None on timeout)."""

        try:
            chunk, rate = self._out_queue.get(timeout=timeout)
        except queue.Empty:
            return None
        # Note: we do *not* decrement playback-end here. The browser is
        # still going to play this chunk; ``is_playback_active`` already
        # reflects when that audio's wall-clock end falls in the past.
        return chunk, rate

    def pop_control_nowait(self) -> Optional[str]:
        """Drain the next pending control message ("stop", ...) or None."""

        try:
            return self._control_queue.get_nowait()
        except queue.Empty:
            return None


class BrowserAudioTransport:
    """Browser-as-mic+speaker transport over a local WebSocket.

    Config keys (in ``models.json`` ``transport.browser``):

    * ``host`` (default ``"0.0.0.0"``) — bind address for the FastAPI server.
    * ``port`` (default ``8443``) — TLS port. Must be reachable from the phone.
    * ``sample_rate`` (default ``16000``) — must match the agent's STT rate.
    * ``chunk_duration`` (default ``0.1`` s) — mic chunk size in seconds.
    * ``cert_dir`` (default ``~/.voice_agent/browser_certs``) — where to
      cache the auto-generated self-signed cert.
    """

    name = "browser"
    capabilities = TransportCapabilities(
        audio_in=True,
        audio_out=True,
        video_in=False,  # Phase 2 — see _handle_websocket header reservation.
    )

    def __init__(self) -> None:
        self._sample_rate: int = 16000
        self._chunk_size: int = 1600
        self._host: str = "0.0.0.0"
        self._port: int = 8443
        self._cert_dir: Path = Path.home() / ".voice_agent" / "browser_certs"
        self._buffer: Optional[_BrowserAudioBuffer] = None
        self._server_thread: Optional[threading.Thread] = None
        self._server: Any = None  # uvicorn.Server, lazily imported

    # --- Lifecycle ---------------------------------------------------------

    async def setup(self, cfg: Dict[str, Any]) -> None:
        self._sample_rate = int(cfg.get("sample_rate", 16000))
        chunk_duration = float(cfg.get("chunk_duration", 0.1))
        self._chunk_size = int(self._sample_rate * chunk_duration)
        self._host = str(cfg.get("host", "0.0.0.0"))
        self._port = int(cfg.get("port", 8443))
        self._cert_dir = Path(cfg.get("cert_dir") or self._cert_dir).expanduser()

    def bring_up(self) -> None:
        """Start the FastAPI server. Idempotent.

        Called from the agent's main thread (mirrors ``LocalAudioTransport``
        which constructs the unsendable Rust buffer there). For the browser
        transport there's no thread-affinity constraint — the buffer is
        plain Python — but we keep the same call site for symmetry.
        """

        if self._buffer is not None:
            return
        self._buffer = _BrowserAudioBuffer(self._sample_rate, self._chunk_size)
        self._buffer.start_stream()
        ip = _detect_lan_ip()
        # The cert must include the LAN IP in the SAN — otherwise the
        # browser layers a CN-mismatch error on top of the self-signed
        # warning, and iOS Safari may refuse to bypass at all.
        cert_file, key_file = _ensure_self_signed_cert(self._cert_dir, ip)
        self._start_server(cert_file, key_file)
        LOGGER.info("=" * 64)
        LOGGER.info("🌐 Browser transport ready.")
        LOGGER.info("📱 Open this URL on your phone:  https://%s:%d/", ip, self._port)
        LOGGER.info("    (Accept the self-signed cert warning the first time.)")
        LOGGER.info("    The agent will start listening as soon as the page connects.")
        LOGGER.info("=" * 64)

    def raw_buffer(self) -> Any:
        return self._buffer

    def is_rust_available(self) -> bool:
        # We expose the Rust-buffer-shaped API; report True so the agent
        # takes the buffer-driven streaming path rather than its
        # sounddevice fallback.
        return self._buffer is not None

    async def teardown(self) -> None:
        if self._buffer is not None:
            self._buffer.stop_stream()
        if self._server is not None:
            self._server.should_exit = True
        if self._server_thread is not None and self._server_thread.is_alive():
            self._server_thread.join(timeout=2.0)
        self._buffer = None
        self._server = None
        self._server_thread = None

    # --- Async contract methods (kept for the §11.7 Protocol; the agent
    #     currently uses raw_buffer() instead, but other consumers can
    #     iterate audio_in/video_in if they want) -----------------------

    def audio_in(self) -> AsyncIterator[AudioFrame]:
        return self._audio_in_impl()

    async def _audio_in_impl(self) -> AsyncIterator[AudioFrame]:
        loop = asyncio.get_running_loop()
        assert self._buffer is not None, "bring_up() not called"
        while not self._buffer._stop_requested.is_set():
            samples = await loop.run_in_executor(None, self._buffer.record_chunk)
            yield AudioFrame(
                samples=samples, sample_rate=self._sample_rate, timestamp=time.time()
            )

    def video_in(self) -> AsyncIterator[VideoFrame]:
        return self._video_in_impl()

    async def _video_in_impl(self) -> AsyncIterator[VideoFrame]:
        # Stub. The HTML client is wired to capture video too, but the
        # current WebSocket protocol only forwards audio frames.
        if False:  # pragma: no cover
            yield  # type: ignore[unreachable]
        return

    async def audio_out(self, audio_iter: AsyncIterator[AudioChunk]) -> None:
        assert self._buffer is not None, "bring_up() not called"
        async for chunk in audio_iter:
            self._buffer.play_audio(chunk.samples, int(chunk.sample_rate))

    # --- Server ------------------------------------------------------------

    def _start_server(self, cert_file: Path, key_file: Path) -> None:
        try:
            from fastapi import FastAPI
            import uvicorn
        except ImportError as exc:
            raise RuntimeError(
                "Browser transport requires `voice_agent[browser]` "
                "(fastapi + uvicorn + cryptography)."
            ) from exc

        app = _build_fastapi_app(self._buffer, self._sample_rate)
        # `info` so we see request lines + websocket connect/disconnect
        # in the agent log. Cert handshake errors surface here too.
        # Bump to "warning" once the transport is debugged in your env.
        config = uvicorn.Config(
            app,
            host=self._host,
            port=self._port,
            ssl_certfile=str(cert_file),
            ssl_keyfile=str(key_file),
            log_level="info",
            ws_ping_interval=10.0,
            ws_ping_timeout=10.0,
        )
        self._server = uvicorn.Server(config)
        # Disable uvicorn's signal handlers — we don't want it stealing
        # SIGINT from the agent's main loop.
        self._server.install_signal_handlers = lambda: None  # type: ignore[assignment]

        self._server_thread = threading.Thread(
            target=self._server.run, name="browser-transport-uvicorn", daemon=True
        )
        self._server_thread.start()


# --- FastAPI app + WebSocket handler -----------------------------------------


def _build_fastapi_app(buffer: Optional[_BrowserAudioBuffer], sample_rate: int) -> Any:
    """Construct the FastAPI app with the / and /ws routes.

    Kept module-level (not a method) so the buffer is captured by closure
    and the route signatures stay small.
    """

    if FastAPI is None:
        raise RuntimeError(
            "Browser transport requires `voice_agent[browser]` "
            "(fastapi + uvicorn + cryptography + wsproto)."
        )

    app = FastAPI(title="voice_agent browser transport")
    static_dir = Path(__file__).parent / "static"

    @app.get("/")
    async def index() -> Response:
        index_path = static_dir / "index.html"
        if not index_path.exists():
            return HTMLResponse(
                "<h1>browser transport</h1><p>static/index.html missing — "
                "reinstall <code>voice_agent[browser]</code>.</p>",
                status_code=500,
            )
        return FileResponse(index_path, media_type="text/html")

    @app.get("/healthz")
    async def healthz() -> Dict[str, Any]:
        return {
            "ok": buffer is not None,
            "sample_rate": sample_rate,
            "playback_active": bool(buffer and buffer.is_playback_active()),
        }

    @app.post("/annotate")
    async def annotate(req: Request) -> Dict[str, Any]:
        """User annotation channel — POST a label and optional data into
        the event timeline.  Drop-in for "I just spoke" / "I heard the
        agent" markers from the page (button) or curl."""

        try:
            body = await req.json()
        except Exception:
            body = {}
        label = str(body.get("label") or "annotation")
        data = body.get("data") if isinstance(body.get("data"), dict) else {}
        events_bus.emit("user", label, **data)
        return {"ok": True}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        await _handle_websocket(ws, buffer, sample_rate)

    return app


async def _handle_websocket(
    ws: Any, buffer: Optional[_BrowserAudioBuffer], sample_rate: int
) -> None:
    """Bidirectional pump: client mic frames in, TTS chunks out."""

    if buffer is None:
        await ws.close(code=1011, reason="transport not ready")
        return

    client_host = ws.client.host if ws.client else "?"
    LOGGER.info("📱 browser client connected from %s", client_host)
    events_bus.emit("server", "transport.ws_connect", client=client_host)
    # Reconnect path: the buffer is shared across WS connections, so any
    # state left from the previous drop (queued audio, stale ``stop``
    # control, future ``_playback_end_wall``) gets cleared here. Also
    # flips the gate that lets ``play_audio`` advance the wall again.
    buffer.mark_client_connected(True)

    # `telemetry` tells the page whether the server is recording its
    # events. The page uses it to gate its per-second `audio.summary`
    # heartbeat — no point burning WS frames on telemetry the server
    # is going to discard. Snapshot `current()` once: the second read
    # would race with `events_bus.init/shutdown` from another thread.
    sink_now = events_bus.current()
    telemetry = sink_now is not None and getattr(sink_now, "name", "null") != "null"
    await ws.send_json({"type": "config", "sample_rate": sample_rate, "telemetry": telemetry})

    stop = asyncio.Event()

    async def pump_in() -> None:
        """Browser → server: receive PCM16 mic frames + browser events.

        The same WebSocket carries two payload kinds:
          - **Binary frames** = PCM16 mic samples (the live audio).
          - **Text JSON** = browser-side events (`{"type":"evt", ...}`).
            These flow into the event bus so the cross-layer timeline
            can show "browser scheduled chunk #N at audioCtx X.YYY"
            next to the agent's own log entries.
        """

        try:
            while not stop.is_set():
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break

                text = msg.get("text")
                if text is not None:
                    try:
                        payload = json.loads(text)
                    except Exception:
                        continue
                    if isinstance(payload, dict) and payload.get("type") == "evt":
                        evt_name = str(payload.get("evt") or "unknown")
                        # Namespace browser-supplied event names server-side.
                        # Without this, a buggy or chatty client could claim
                        # to have emitted an arbitrary server-side event
                        # ("session.start", "tts.synth_done"…) and confuse
                        # the timeline reader. The browser source is already
                        # tagged via the "browser" `src`; the prefix on the
                        # name itself prevents accidental collisions.
                        if not evt_name.startswith("browser."):
                            evt_name = f"browser.{evt_name}"
                        evt_data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
                        events_bus.emit("browser", evt_name, **evt_data)
                    continue

                data = msg.get("bytes")
                if data is None:
                    continue
                if len(data) < _HEADER_SIZE:
                    continue
                ftype, _reserved, rate = struct.unpack(
                    _HEADER_FMT, data[:_HEADER_SIZE]
                )
                if ftype != _FRAME_AUDIO:
                    # Reserved for video / other frame types later.
                    continue
                pcm = np.frombuffer(data[_HEADER_SIZE:], dtype="<i2")
                samples = pcm.astype(np.float32) / 32768.0
                if rate != sample_rate:
                    samples = _resample_linear(samples, rate, sample_rate)
                buffer.push_mic_samples(samples)
        except WebSocketDisconnect:
            pass
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("browser ws receive failed: %s", exc)
        finally:
            stop.set()

    async def pump_out() -> None:
        """Server → browser: send TTS chunks as they arrive.

        Two queues are drained: control ("stop", ...) and audio. Control
        is checked first each tick so a barge-in `stop_playback()` reaches
        the browser before any further audio that may already be queued
        behind it.

        Audio chunks are paced at ~half the chunk duration so the browser
        stays roughly one chunk ahead of the audio clock — without this,
        ~200 small chunks for a 20 s utterance burst the WebSocket in
        50 ms, JS spends 300+ ms scheduling them all, and Web Audio
        silently drops the earliest sources whose scheduled `startAt`
        falls more than `chunk_duration` in the past by the time the
        audio thread processes them. (User-visible symptom: TTS starts
        from the middle of the response.) Control messages still send
        immediately — they shouldn't queue behind an audio pacing wait.
        """

        loop = asyncio.get_running_loop()
        sent_audio = 0
        sent_control = 0
        last_audio_send = 0.0
        try:
            while not stop.is_set():
                cmd = await loop.run_in_executor(None, buffer.pop_control_nowait)
                if cmd is not None:
                    await ws.send_json({"type": cmd})
                    sent_control += 1
                    LOGGER.info("🌐 → browser: control %r (#%d)", cmd, sent_control)
                    events_bus.emit(
                        "server", "transport.control_sent",
                        cmd=cmd, count=sent_control,
                    )
                    continue

                # Use run_in_executor so the blocking queue.get doesn't
                # starve the event loop.
                got = await loop.run_in_executor(None, buffer.pop_tts_chunk, 0.05)
                if got is None:
                    continue
                samples, rate = got

                # Pace: ensure each chunk goes out no faster than half
                # its duration after the previous one. First chunk
                # always goes immediately (latency-to-first-audio
                # unchanged). Subsequent chunks throttle.
                duration = len(samples) / float(rate) if rate else 0.0
                target_interval = duration * 0.5
                if last_audio_send > 0.0 and target_interval > 0.0:
                    wait = target_interval - (time.time() - last_audio_send)
                    if wait > 0.0:
                        await asyncio.sleep(wait)
                last_audio_send = time.time()

                pcm = np.clip(samples * 32768.0, -32768, 32767).astype("<i2").tobytes()
                header = struct.pack(_HEADER_FMT, _FRAME_AUDIO, 0, rate)
                await ws.send_bytes(header + pcm)
                sent_audio += 1
                # Log first chunk + every 50th — enough to confirm flow,
                # quiet enough to avoid spamming long utterances.
                if sent_audio == 1 or sent_audio % 50 == 0:
                    LOGGER.info(
                        "🌐 → browser: audio chunk #%d (%d samples @ %dHz)",
                        sent_audio, len(samples), rate,
                    )
                    events_bus.emit(
                        "server", "transport.audio_sent",
                        chunk=sent_audio, samples=len(samples), rate=rate,
                    )
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            LOGGER.warning("browser ws send failed: %s", exc)
        finally:
            stop.set()
            LOGGER.info(
                "🌐 pump_out exit: sent %d audio + %d control frames",
                sent_audio, sent_control,
            )

    try:
        await asyncio.gather(pump_in(), pump_out())
    finally:
        # Mark disconnected BEFORE the disconnect event fires so any
        # downstream listener that checks buffer state sees it cleared.
        # This unblocks the streaming worker's drain wait (which would
        # otherwise hang up to ``_STREAM_PLAYBACK_DRAIN_DEADLINE_S = 120 s``
        # waiting on a browser that's gone) and prevents stale ``stop``
        # control messages from being delivered to a reconnected client.
        buffer.mark_client_connected(False)
        LOGGER.info("📱 browser client disconnected")
        events_bus.emit("server", "transport.ws_disconnect", client=client_host)


# --- Helpers -----------------------------------------------------------------


def _resample_linear(samples: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Linear-interp resample. Adequate for speech; not hi-fi.

    Used only when the browser's chosen mic rate differs from the agent's
    expected rate, which is rare since the AudioWorklet downsamples to
    ``sample_rate`` before sending.
    """

    if from_rate == to_rate or len(samples) == 0:
        return samples
    ratio = to_rate / from_rate
    out_len = int(round(len(samples) * ratio))
    if out_len <= 1:
        return np.zeros(out_len, dtype=np.float32)
    src_idx = np.linspace(0.0, len(samples) - 1, out_len, dtype=np.float64)
    return np.interp(src_idx, np.arange(len(samples)), samples).astype(np.float32)


def _detect_lan_ip() -> str:
    """Best-effort LAN IP for the URL banner.

    Trick: open a UDP socket to a public IP (no packets sent) and read
    back the local end of the would-be route. Falls back to hostname if
    the socket trick fails (e.g., offline).
    """

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"


def _ensure_self_signed_cert(cert_dir: Path, lan_ip: str) -> Tuple[Path, Path]:
    """Generate (or reuse) a self-signed TLS cert that covers ``lan_ip``.

    ``getUserMedia`` requires a secure origin. A self-signed cert means
    the user has to tap "advanced → proceed" in the browser the first
    time, but no system-wide CA install is needed.

    Reuse logic: if a cached cert already exists *and* its SAN already
    includes ``lan_ip``, reuse it. If the LAN IP changed (laptop on a
    new network), regenerate. This keeps the bypass-once UX intact for
    the common case while still working when networks change.
    """

    import ipaddress

    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_file = cert_dir / "voice_agent.crt"
    key_file = cert_dir / "voice_agent.key"

    if cert_file.exists() and key_file.exists() and _cert_covers_ip(cert_file, lan_ip):
        return cert_file, key_file

    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError as exc:
        raise RuntimeError(
            "Self-signed cert generation requires the `cryptography` package "
            "(part of the `voice_agent[browser]` extra)."
        ) from exc

    LOGGER.info("🔒 generating self-signed TLS cert (covers %s) at %s", lan_ip, cert_dir)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "voice_agent"),
        ]
    )
    san_entries: list = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    try:
        san_entries.append(x509.IPAddress(ipaddress.ip_address(lan_ip)))
    except ValueError:
        # `_detect_lan_ip` returned a hostname (rare fallback). Skip — the
        # cert still has localhost for local testing.
        LOGGER.warning("LAN IP %r is not a numeric address; cert will not cover it", lan_ip)

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(_dt.datetime.utcnow() - _dt.timedelta(days=1))
        .not_valid_after(_dt.datetime.utcnow() + _dt.timedelta(days=3650))
        .add_extension(
            x509.SubjectAlternativeName(san_entries),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )

    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    return cert_file, key_file


def _cert_covers_ip(cert_file: Path, lan_ip: str) -> bool:
    """Return True iff ``cert_file``'s SAN already includes ``lan_ip``."""

    try:
        import ipaddress

        from cryptography import x509
    except ImportError:
        return False
    try:
        cert = x509.load_pem_x509_certificate(cert_file.read_bytes())
        san = cert.extensions.get_extension_for_class(
            x509.SubjectAlternativeName
        ).value
    except Exception:  # pragma: no cover - corrupted cache
        return False
    try:
        target = ipaddress.ip_address(lan_ip)
    except ValueError:
        return False
    for entry in san:
        if isinstance(entry, x509.IPAddress) and entry.value == target:
            return True
    return False


register_provider("transport", "browser", BrowserAudioTransport)


# Sanity: declare conformance to the runtime-checkable Protocols.
_: Optional[TransportProvider] = None  # type: ignore[assignment]
_audio_buf: Optional[AudioBuffer] = None  # type: ignore[assignment]


__all__ = ["BrowserAudioTransport"]
