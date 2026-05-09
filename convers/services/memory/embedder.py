"""Ollama-backed text embedder.

Uses Ollama's ``/api/embed`` endpoint instead of pulling in
``sentence-transformers``. Rationale:

* Ollama is already a hard dependency of the LLM provider — no new
  Python package needed.
* The embedding model lives in Ollama's process, sharing the same
  model-management layer (lazy load, multi-model swap) the chat model
  already uses. We don't have to manage a second torch model lifecycle
  in-process.
* Localhost HTTP is ~1–3 ms per call; embedding latency on
  ``nomic-embed-text`` is ~5–15 ms total, which is negligible compared
  to STT/LLM/TTS in the turn budget.

The default model is ``nomic-embed-text`` (768-dim, 270 MB on disk,
fast on CPU or GPU). First use requires:

    ollama pull nomic-embed-text

If the model isn't pulled, ``encode`` raises with a clear message so
the operator can recover. The caller (``SQLiteRAGMemoryStore``) is
expected to swallow embedding failures so a missing embedder never
breaks the conversation flow — it just means semantic recall is off
until the model is available.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

import numpy as np

LOGGER = logging.getLogger(__name__)

_DEFAULT_MODEL = "nomic-embed-text"
_DEFAULT_URL = "http://localhost:11434"


class OllamaEmbedder:
    """Embed text via Ollama's ``/api/embed`` endpoint.

    Not a registered :class:`MemoryStore` — this is a helper that the
    memory provider composes. Lifetime mirrors its owner: ``setup`` /
    ``teardown`` create / dispose the HTTP client.
    """

    def __init__(self) -> None:
        self._client: Any = None
        self._url: str = _DEFAULT_URL
        self._model: str = _DEFAULT_MODEL
        self._dim: Optional[int] = None
        self._timeout: float = 10.0

    async def setup(self, cfg: Dict[str, Any]) -> None:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover — httpx is a core dep
            raise RuntimeError(
                "OllamaEmbedder requires httpx (already a project dep)."
            ) from exc

        self._url = str(cfg.get("url") or _DEFAULT_URL).rstrip("/")
        self._model = str(cfg.get("model") or _DEFAULT_MODEL)
        self._timeout = float(cfg.get("timeout", self._timeout))
        self._client = httpx.AsyncClient(timeout=self._timeout)
        LOGGER.info("🧬 OllamaEmbedder ready (model=%s, url=%s)", self._model, self._url)

    async def teardown(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:  # pragma: no cover
                pass
            self._client = None

    async def encode(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts; returns ``(n, dim)`` float32 array (L2-normalized).

        Empty list returns an empty (0, 0) array. Ollama's response is
        already a list-of-vectors when ``input`` is a list, so we
        single-call regardless of batch size.
        """

        if self._client is None:
            raise RuntimeError("OllamaEmbedder.setup() was not awaited")
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        # ``/api/embed`` (current Ollama) accepts a string or a list and
        # returns ``{"embeddings": [[...], [...], ...]}``. Older Ollama
        # versions used ``/api/embeddings`` with a single ``prompt`` —
        # try the new endpoint first; fall back if the server is older.
        #
        # ``num_gpu: 0`` forces the embedder onto CPU. Reason: with the
        # main LLM pinned via keep_alive on a 12 GB GPU shared with
        # XTTS (~5 GB) + Whisper (~1.5 GB), there's no room left for
        # the embedder — Ollama hits ``CUDA error: out of memory`` when
        # it tries to spawn the embedder process. ``nomic-embed-text``
        # on CPU is ~10 ms per embed (the model is 270 MB, embeds are
        # tiny), so the latency cost is negligible AND the LLM gets to
        # keep its full GPU residence instead of being evicted by an
        # embedder load. ``keep_alive`` keeps the model warm in system
        # RAM across turns. See AGENT_INTERNALS.md §12 "embedder OOM".
        payload = {
            "model": self._model,
            "input": texts,
            "keep_alive": "30m",
            "options": {"num_gpu": 0},
        }

        try:
            resp = await self._client.post(f"{self._url}/api/embed", json=payload)
        except Exception as exc:
            raise RuntimeError(f"OllamaEmbedder request failed: {exc}") from exc
        if resp.status_code == 404:
            # Old endpoint — one request per text.
            return await self._encode_legacy(texts)
        if resp.status_code != 200:
            raise RuntimeError(
                f"OllamaEmbedder returned HTTP {resp.status_code}: {resp.text[:200]}"
            )

        data = resp.json()
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or not embeddings:
            raise RuntimeError(
                f"OllamaEmbedder: malformed response, missing 'embeddings' "
                f"(got keys: {list(data.keys())})"
            )

        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            raise RuntimeError(
                f"OllamaEmbedder: shape mismatch, expected ({len(texts)}, dim), "
                f"got {arr.shape}"
            )

        # Track output dim for downstream consistency checks.
        self._dim = int(arr.shape[1])
        # Normalize so cosine similarity reduces to a dot product.
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    async def _encode_legacy(self, texts: List[str]) -> np.ndarray:
        """Old Ollama servers — ``/api/embeddings`` is one prompt per call."""

        if self._client is None:
            raise RuntimeError("OllamaEmbedder.setup() was not awaited")

        out: List[List[float]] = []
        for text in texts:
            payload = {
                "model": self._model,
                "prompt": text,
                "keep_alive": "30m",
                "options": {"num_gpu": 0},
            }
            resp = await self._client.post(f"{self._url}/api/embeddings", json=payload)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"OllamaEmbedder legacy /api/embeddings returned HTTP "
                    f"{resp.status_code}: {resp.text[:200]}"
                )
            data = resp.json()
            vec = data.get("embedding")
            if not isinstance(vec, list):
                raise RuntimeError(
                    f"OllamaEmbedder legacy: missing 'embedding' in response"
                )
            out.append(vec)

        arr = np.asarray(out, dtype=np.float32)
        self._dim = int(arr.shape[1]) if arr.size else 0
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    @property
    def dim(self) -> Optional[int]:
        """Embedding dimension once known (after first successful encode)."""
        return self._dim

    @property
    def model(self) -> str:
        return self._model


__all__ = ["OllamaEmbedder"]
