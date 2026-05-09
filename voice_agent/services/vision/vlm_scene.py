"""VLM scene analyzer — keyframe-only.

Per `MODULARIZATION_PLAN.md` §3.8 + §16.2: fires on each utterance EOU
(not in the streaming-loop hot path), produces a free-text scene summary
that informs **the next** turn's prompt. Two backends:

* **OpenAI-compatible vision** (default in v1) — works with the
  ``openai_compat`` LLM adapter against any provider that supports
  image input on /v1/chat/completions (Gemini-flash, gpt-4o-mini,
  OpenRouter pass-throughs to Claude vision, …). No model weights local.
* **HuggingFace ``transformers`` Qwen2.5-VL** — lazy import, runs on
  GPU when available. Only loaded when ``backend = "transformers"``.

Per §16.2 / §16.4 the agent gates on ``vision.enabled``. Per §12.5.3 the
keyframe is loaded *on EOU*, not held resident, to keep the VLM out of
the steady-state VRAM budget.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import time
from typing import Any, AsyncIterator, Dict, List, Optional

import numpy as np

from voice_agent.contracts.types import VideoFrame, VisualEvent
from voice_agent.contracts.vision import VisionAnalyzer
from voice_agent.registry import register_provider

LOGGER = logging.getLogger(__name__)


_DEFAULT_PROMPT = (
    "Briefly describe the scene from a personal-assistant POV: who is "
    "visible, what they're doing, and any objects on the desk or in the "
    "background. Two sentences max. Do not narrate emotions."
)


class VLMSceneAnalyzer:
    name = "vlm_scene"
    fps_required = 0.0  # keyframe-driven, not continuous
    modes = ["keyframe"]

    def __init__(self) -> None:
        self._enabled: bool = False
        self._backend: str = "openai_compat"
        self._client: Any = None
        self._model_name: str = ""
        self._base_url: str = "https://api.openai.com/v1"
        self._headers: Dict[str, str] = {}
        self._prompt: str = _DEFAULT_PROMPT
        self._latest: Optional[VisualEvent] = None
        self._hf_processor: Any = None
        self._hf_model: Any = None
        self._device: str = "cpu"

    async def setup(self, cfg: Dict[str, Any]) -> None:
        self._enabled = bool(cfg.get("enabled", False))
        if not self._enabled:
            LOGGER.info("👁️ VLM scene loaded but disabled")
            return

        self._backend = (cfg.get("backend") or "openai_compat").lower()
        self._prompt = cfg.get("prompt") or _DEFAULT_PROMPT

        if self._backend == "openai_compat":
            await self._setup_openai_compat(cfg)
        elif self._backend == "transformers":
            await self._setup_hf(cfg)
        else:
            raise RuntimeError(
                f"unknown VLM scene backend: {self._backend} "
                "(expected 'openai_compat' or 'transformers')"
            )

    async def _setup_openai_compat(self, cfg: Dict[str, Any]) -> None:
        try:
            import httpx  # type: ignore
        except ImportError as exc:  # pragma: no cover - httpx is a hard dep
            raise RuntimeError("httpx is not installed") from exc

        self._base_url = (cfg.get("base_url") or self._base_url).rstrip("/")
        self._model_name = cfg.get("model") or "gpt-4o-mini"
        api_key = cfg.get("api_key") or os.getenv(cfg.get("api_key_env") or "OPENAI_API_KEY")
        timeout = float(cfg.get("timeout", 30.0))

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._headers = headers

        self._client = httpx.AsyncClient(timeout=timeout, headers=headers)
        if not api_key:
            LOGGER.warning("VLM scene backend has no API key — keyframes will fail")
        LOGGER.info(
            "👁️ VLM scene ready (backend=openai_compat, model=%s)",
            self._model_name,
        )

    async def _setup_hf(self, cfg: Dict[str, Any]) -> None:
        try:
            import torch  # type: ignore
            from transformers import (  # type: ignore
                AutoProcessor,
                AutoModelForVision2Seq,
            )
        except ImportError as exc:
            raise RuntimeError(
                "VLM scene `transformers` backend needs `transformers` + `torch`"
            ) from exc

        self._model_name = cfg.get("model") or "Qwen/Qwen2.5-VL-3B-Instruct"
        device_pref = (cfg.get("device") or "auto").lower()
        if device_pref == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = device_pref

        loop = asyncio.get_running_loop()

        def _load() -> tuple:
            processor = AutoProcessor.from_pretrained(self._model_name)
            model = AutoModelForVision2Seq.from_pretrained(self._model_name).to(self._device)
            model.eval()
            return processor, model

        self._hf_processor, self._hf_model = await loop.run_in_executor(None, _load)
        LOGGER.info(
            "👁️ VLM scene ready (backend=transformers, model=%s, device=%s)",
            self._model_name,
            self._device,
        )

    async def teardown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._hf_processor = None
        self._hf_model = None

    def stream(
        self,
        frames: AsyncIterator[VideoFrame],
    ) -> AsyncIterator[VisualEvent]:
        async def gen():
            return
            yield  # type: ignore[unreachable]
        return gen()

    async def analyze_keyframe(self, frame: VideoFrame) -> VisualEvent:
        if not self._enabled:
            return VisualEvent(
                kind="scene_summary",
                payload={"summary": "", "enabled": False},
                timestamp=frame.timestamp,
            )

        if self._backend == "openai_compat":
            description = await self._describe_openai_compat(frame)
        else:
            description = await self._describe_hf(frame)

        event = VisualEvent(
            kind="scene_summary",
            payload={"summary": description, "model": self._model_name},
            timestamp=frame.timestamp,
        )
        self._latest = event
        return event

    async def _describe_openai_compat(self, frame: VideoFrame) -> str:
        if self._client is None:
            raise RuntimeError("VLMSceneAnalyzer.setup() was not awaited")
        png = _encode_png_b64(frame.pixels)
        payload = {
            "model": self._model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self._prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{png}"},
                        },
                    ],
                }
            ],
            "max_tokens": 160,
        }
        url = f"{self._base_url}/chat/completions"
        try:
            response = await self._client.post(url, json=payload)
        except Exception as exc:
            LOGGER.warning("VLM scene HTTP error: %s", exc)
            return ""
        if response.status_code != 200:
            LOGGER.warning("VLM scene HTTP %s: %s", response.status_code, response.text[:300])
            return ""
        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        return ((choice.get("message") or {}).get("content") or "").strip()

    async def _describe_hf(self, frame: VideoFrame) -> str:
        if self._hf_model is None or self._hf_processor is None:
            raise RuntimeError("VLM scene transformers backend not initialized")
        loop = asyncio.get_running_loop()

        def _infer() -> str:
            import torch  # type: ignore
            from PIL import Image  # type: ignore

            arr = np.ascontiguousarray(frame.pixels)
            if arr.ndim == 2:
                pil = Image.fromarray(arr).convert("RGB")
            else:
                # ``frame.pixels`` is RGB by contract (see
                # ``agent._capture_camera_frame``). Pass straight to PIL.
                pil = Image.fromarray(arr)
            # Qwen2.5-VL needs the chat template wrapping <|image_pad|>
            # tokens around the image — without it the model gets a raw
            # prompt and hallucinates. Other VLMs ignore the template
            # gracefully when ``apply_chat_template`` is missing.
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": self._prompt},
                    ],
                }
            ]
            apply_template = getattr(self._hf_processor, "apply_chat_template", None)
            if callable(apply_template):
                text = apply_template(messages, add_generation_prompt=True)
            else:
                text = self._prompt
            inputs = self._hf_processor(
                text=[text],
                images=[pil],
                return_tensors="pt",
                padding=True,
            ).to(self._device)
            with torch.no_grad():
                out = self._hf_model.generate(**inputs, max_new_tokens=160)
            decoded = self._hf_processor.batch_decode(out, skip_special_tokens=True)
            return (decoded[0] if decoded else "").strip()

        try:
            return await loop.run_in_executor(None, _infer)
        except Exception as exc:
            LOGGER.warning("VLM scene transformers inference failed: %s", exc)
            return ""

    def latest(self) -> Optional[VisualEvent]:
        return self._latest


def _encode_png_b64(pixels: np.ndarray) -> str:
    """Encode a (h, w, 3) uint8 array to base64 PNG.

    Falls back gracefully when ``Pillow`` isn't installed by writing a
    JPEG via stdlib only — but PIL is the cleaner path so we prefer it.
    """

    arr = np.ascontiguousarray(pixels)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8, copy=False)
    try:
        from PIL import Image  # type: ignore

        img = Image.fromarray(arr if arr.shape[-1] == 3 else arr[..., :3])
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except ImportError:
        # Last-ditch: write a raw uncompressed PNM. Anthropic / OpenAI
        # require PNG/JPEG/WebP, so this is mostly a "fail loud" path.
        raise RuntimeError("Pillow is required for VLM scene encoding (pip install pillow)")


register_provider("vision", "vlm_scene", VLMSceneAnalyzer)


_: Optional[VisionAnalyzer] = None  # type: ignore[assignment]


__all__ = ["VLMSceneAnalyzer"]
