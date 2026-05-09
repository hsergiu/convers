"""Configuration helpers for the hybrid voice agent."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_MODEL_CONFIG_DICT: Dict[str, Any] = {
    "vad": {
        "provider": "silero",
        "onnx": False,
    },
    "stt": {
        "provider": "auto",
        "model_name": "small",
        "device": "cpu",
        "compute_type": "int8",
    },
    "llm": {
        "provider": "ollama",
        "priority_models": [
            "llama3:8b",
            "llama3:8b-instruct",
            "llama3.1:8b-instruct",
        ],
        "request_url": "http://localhost:11434/api/generate",
        "request_payload": {
            "model": "llama3:8b",
            "stream": False,
            "options": {
                "temperature": 0.7,
                # Ollama's /api/generate uses ``num_predict`` to cap output
                # tokens. ``max_tokens`` (the OpenAI key) is silently ignored,
                # which lets the model ramble — bad for voice latency.
                "num_predict": 150,
            },
        },
        "timeout": 10.0,
        "headers": {},
    },
    "tts": {
        "provider": "coqui-tts",
        "model_name": "tts_models/en/ljspeech/vits",
        "use_gpu": "auto",
    },
    "memory": {
        # In-memory by default — same behaviour as the previous build. Switch
        # to "sqlite" + a path for persistence across restarts (§16.9 Phase 2).
        # Persistent data files live under ./voice_agent_data/ for organisation;
        # the ~/.voice_agent_*_active runtime indicators below are deliberately
        # in $HOME so other processes can watch them.
        "provider": "in_memory",
        "path": "./voice_agent_data/memory.db",
        "max_chars": 4000,
    },
    "recorder": {
        # Off by default — §15.6 / §16.4 privacy floor. Setting
        # ``enabled = true`` flips the local_files recorder on automatically.
        "provider": "auto",
        "enabled": False,
        "root": "./voice_agent_data/recordings",
        "segment_interval_s": 300,
        "sample_rate": 16000,
        "pause_indicator_path": "~/.voice_agent_recording_active",
    },
    "graph": {
        # Off-by-default in v1 — the §3.6 plan calls for an eval harness
        # *before* shipping graph augmentation. Flip provider to ``sqlite``
        # to enable; ``extract``/``inject`` toggles let an evaluator A/B
        # the same conversation with and without graph context.
        #
        # ``extract``/``inject`` also default OFF: per-turn LLM-based entity
        # extraction holds the LLM ~1-2 s, contending with the next user
        # turn. Single-user voice agents typically don't need graph-RAG —
        # embeddings + BM25 + recency cover "what do we know about X" at
        # zero next-turn cost. Enable both explicitly when there's a
        # concrete entity-disambiguation use case (multi-person household,
        # work assistant with project namespacing).
        "provider": "null",
        "path": "./voice_agent_data/graph.db",
        "extract": False,
        "inject": False,
    },
    "emotion": {
        # Off-by-default. ``heuristic`` is dep-free and useful as a
        # baseline before adopting wav2vec2 (§3.7 + §16.9 Phase 5). Per
        # §12.5.4 the agent reads ``latest()`` non-blockingly, so even
        # with this on the conversation loop never waits on emotion.
        "provider": "null",
        "model_name": "superb/wav2vec2-base-superb-er",
        "device": "auto",
        "inject": True,
    },
    "vision": {
        # §3.8 / §16.2 / §16.4: vision is off-by-default. Even setting
        # ``provider`` to ``mediapipe`` / ``vlm_scene`` is not enough —
        # ``enabled`` must also be flipped to True before any frame
        # capture starts. Camera indicator file matches the recorder's
        # privacy posture from §15.6.
        "provider": "null",
        "enabled": False,
        "backend": "openai_compat",
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "fps": 10.0,
        "inject": True,
        "indicator_path": "~/.voice_agent_camera_active",
    },
    "agent": {
        "interrupt_min_duration": 1.0,
        "post_speech_grace": 0.5,
        "record_audio_chunks": False,  # Phase 2: opt-in continuous capture
    },
    "transport": {
        # Default: local mic + speakers via the Rust AudioBuffer (or
        # sounddevice fallback). Switch to "browser" to serve a
        # phone-as-mic page over HTTPS+WebSocket on the LAN
        # (`voice_agent[browser]` extra). Other fields below are only
        # consulted by the browser transport.
        "provider": "local",
        "host": "0.0.0.0",
        "port": 8443,
        "cert_dir": "",  # empty → ~/.voice_agent/browser_certs
    },
    "event_sink": {
        # Cross-layer debug timeline. Off-by-default per §15.6 / §16.4
        # privacy floor — set BOTH `enabled=true` AND `provider="jsonl"`
        # to capture every meaningful boundary (VAD / STT / LLM / TTS /
        # transport / browser / user annotations) into one timestamped
        # JSONL stream. `enabled=false` forces the null provider
        # regardless of the provider name below.
        "enabled": False,
        "provider": "null",
        "path": "./voice_agent_data/events",
    },
    "journal": {
        # Off-by-default per the §15.6 / §16.4 privacy floor — journaling
        # writes a model-summarized record of each session to disk. Flip
        # ``enabled`` to True (or set ``VOICE_AGENT_JOURNAL_ENABLED=1``)
        # to opt in.
        "enabled": False,
        "path": "./voice_agent_data/journal",
        "transcript_budget_tokens": 8000,
    },
    "profile": {
        # Off-by-default per the §15.6 / §16.4 privacy floor — the profile
        # distills durable facts about the user from each conversation and
        # injects them into the system prompt of every future session. Opt
        # in with ``enabled = true`` or ``VOICE_AGENT_PROFILE_ENABLED=1``.
        "enabled": False,
        "path": "./voice_agent_data/profile.json",
        "transcript_budget_tokens": 8000,
    },
}


@dataclass
class VADConfig:
    provider: str = "silero"
    onnx: bool = False
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class STTConfig:
    provider: str = "auto"
    model_name: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMConfig:
    provider: str = "ollama"
    priority_models: List[str] = field(
        default_factory=lambda: [
            "llama3:8b",
            "llama3:8b-instruct",
            "llama3.1:8b-instruct",
        ]
    )
    request_url: str = "http://localhost:11434/api/generate"
    request_payload: Dict[str, Any] = field(
        default_factory=lambda: {
            "model": "llama3:8b",
            "stream": False,
            "options": {
                "temperature": 0.7,
                # See note above: Ollama wants ``num_predict``, not ``max_tokens``.
                "num_predict": 150,
            },
        }
    )
    timeout: float = 10.0
    headers: Dict[str, str] = field(default_factory=dict)
    # RoutingLLMProvider config (Phase 3 / §16.3) — only consulted when
    # ``provider == "routing"``. ``backends`` is a dict of provider-name →
    # provider-specific cfg (e.g. ``{"ollama": {...}, "openai_compat": {...}}``).
    routing: Dict[str, Any] = field(default_factory=dict)
    backends: Dict[str, Any] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TTSConfig:
    provider: str = "coqui-tts"
    model_name: str = "tts_models/en/ljspeech/vits"
    use_gpu: str = "auto"
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryConfig:
    provider: str = "in_memory"
    path: str = "./voice_agent_data/memory.db"
    max_chars: int = 4000
    # Top-k semantically-relevant past turns to inject into each LLM
    # call when the provider supports ``search`` (e.g. ``sqlite_rag``).
    # Ignored by ``in_memory`` and the plain ``sqlite`` provider.
    recall_k: int = 3
    # Cosine-similarity floor below which a recall hit is dropped.
    # Must be tuned per embedding model — 0.5 is a conservative
    # starting value for ``nomic-embed-text``; raise to 0.6+ if you
    # see noise injected into the prompt, lower if recall is too
    # selective. Only consulted in dense-only mode; with
    # ``recall_hybrid=True`` the BM25 signal can rescue low-similarity
    # rows, so the floor is bypassed.
    recall_min_similarity: float = 0.5
    # Hybrid BM25 + dense recall. When True, ``search()`` queries the
    # FTS5 virtual table for BM25 candidates and fuses with the dense
    # top-k via Reciprocal Rank Fusion (score = Σ 1/(60 + rank_i)).
    # Adds ~3 ms per turn (FTS5 query on 5k rows is 1-3 ms) but
    # materially improves recall on proper-noun / lexically-rare queries
    # where dense embeddings sit below the similarity floor. Off by
    # default — enable to A/B against dense-only.
    recall_hybrid: bool = False
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RecorderConfig:
    provider: str = "auto"
    enabled: bool = False
    root: str = "./voice_agent_data/recordings"
    segment_interval_s: int = 300
    sample_rate: int = 16000
    pause_indicator_path: str = "~/.voice_agent_recording_active"
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphConfig:
    provider: str = "null"  # "null" | "sqlite" | "kuzu"
    path: str = "./voice_agent_data/graph.db"
    # Both default False: per-turn extraction holds the LLM ~1-2 s and
    # contends with the next user turn's TTFT. Enable explicitly when an
    # entity-disambiguation use case justifies the next-turn cost.
    extract: bool = False  # run LLM-prompted extraction at end of turn
    inject: bool = False   # prepend retrieved context to the LLM prompt
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EmotionConfig:
    provider: str = "null"  # "null" | "heuristic" | "wav2vec2"
    model_name: str = "superb/wav2vec2-base-superb-er"
    device: str = "auto"
    inject: bool = True  # prepend a one-line "user spoke with emotion=…" hint
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SpeakerConfig:
    """Speaker-verification gate before STT.

    ``provider="null"`` (default) accepts every utterance — same
    behaviour as if verification were disabled. Real providers
    (ECAPA-TDNN, pyannote) compute a per-utterance embedding and
    compare to an enrolled centroid; below ``threshold`` similarity
    is dropped pre-STT as a ghost event.

    ``threshold`` is per-model: ECAPA-TDNN typically sits around
    0.5–0.7 with the dataset noise floor; pyannote is similar. Tune
    on a held-out enrollment session before flipping ``provider`` off
    "null". Conservative threshold (0.45–0.5) avoids locking out a
    cold/raspy voice; tighter (0.65+) increases TV/spouse rejection.
    """

    provider: str = "null"  # "null" | (future) "ecapa" | "pyannote"
    enabled: bool = False
    threshold: float = 0.5
    # Path to a saved centroid file (numpy `.npy`). Implementations
    # may create this on the fly via the contract's `enroll()` call,
    # but the path is config-controlled so an operator can swap
    # voices or revert to a backup centroid without code changes.
    centroid_path: str = "./voice_agent_data/speaker_centroid.npy"
    # Path to a one-time enrollment WAV (~30 s of the user speaking
    # naturally). When `centroid_path` doesn't exist, real providers
    # may auto-enroll from this clip on first setup. Empty disables
    # auto-enroll; user must run a separate enrollment script.
    enrollment_path: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VisionConfig:
    provider: str = "null"  # "null" | "mediapipe" | "vlm_scene"
    enabled: bool = False  # §3.8 / §16.2: opt-in only
    backend: str = "openai_compat"  # for vlm_scene: "openai_compat" | "transformers"
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    fps: float = 10.0
    inject: bool = True  # prepend the most recent visual.scene to the next prompt
    indicator_path: str = "~/.voice_agent_camera_active"
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EventSinkConfig:
    # Cross-layer debug timeline. `enabled=False` is the privacy floor
    # (matches recorder/journal/profile/vision per §15.6 / §16.4): the
    # agent forces the `null` provider regardless of `provider` below
    # until this is flipped. Both flags must be set to actually capture
    # events — "I want telemetry" + "I'm OK with it on disk" as two
    # explicit decisions.
    enabled: bool = False
    # Provider name (only consulted when `enabled` is True):
    #   "null"  — discards events.
    #   "jsonl" — appends one JSON object per line to a per-session
    #             file under `path`.
    provider: str = "null"
    path: str = "./voice_agent_data/events"
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TransportConfig:
    # Selects which `convers.transport` provider the agent loads.
    # "local" (default) — mic + speakers on this machine.
    # "browser" — phone (or laptop) browser as the mic + speaker, via the
    # FastAPI/WebSocket server in voice_agent.services.transport.browser.
    provider: str = "local"
    # Browser-transport-only fields. Other transports ignore them.
    host: str = "0.0.0.0"
    port: int = 8443
    cert_dir: str = ""  # empty → ~/.voice_agent/browser_certs
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class JournalConfig:
    # Off-by-default privacy floor — see DEFAULT_MODEL_CONFIG_DICT comment.
    enabled: bool = False
    path: str = "./voice_agent_data/journal"
    transcript_budget_tokens: int = 8000
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProfileConfig:
    # Off-by-default privacy floor — see DEFAULT_MODEL_CONFIG_DICT comment.
    enabled: bool = False
    path: str = "./voice_agent_data/profile.json"
    transcript_budget_tokens: int = 8000
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentBeliefsConfig:
    """The agent's evolving notes about itself — opinions, taste, conversational style.

    Layer 2 of the four-layer persona model (Layer 1 = persona core
    file, Layer 3 = user profile, Layer 4 = relationship memo). Off
    by default per the project privacy floor; flip ``enabled`` to
    activate the end-of-session reflection.
    """

    enabled: bool = False
    path: str = "./voice_agent_data/agent_beliefs.json"
    transcript_budget_tokens: int = 8000
    # Reflection cap — keeps the file tight and the prompt cheap.
    max_entries: int = 40
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RelationshipMemoConfig:
    """Shared context the agent has built with the specific user.

    Layer 4 of the four-layer persona model. Conventions agreed,
    recurring themes, callbacks. Off by default.
    """

    enabled: bool = False
    path: str = "./voice_agent_data/relationship_memo.json"
    transcript_budget_tokens: int = 8000
    max_entries: int = 30
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PersonaConsolidationConfig:
    """Periodic merge / dedup pass over agent beliefs and relationship memo.

    Runs every ``cadence_sessions`` sessions OR when any tracked file
    exceeds ``size_budget_kb``. Off by default.
    """

    enabled: bool = False
    cadence_sessions: int = 10
    size_budget_kb: int = 8
    state_path: str = "./voice_agent_data/persona_consolidation_state.json"
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelConfig:
    vad: VADConfig = field(default_factory=VADConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    emotion: EmotionConfig = field(default_factory=EmotionConfig)
    speaker: SpeakerConfig = field(default_factory=SpeakerConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    journal: JournalConfig = field(default_factory=JournalConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    agent_beliefs: AgentBeliefsConfig = field(default_factory=AgentBeliefsConfig)
    relationship_memo: RelationshipMemoConfig = field(default_factory=RelationshipMemoConfig)
    persona_consolidation: PersonaConsolidationConfig = field(default_factory=PersonaConsolidationConfig)
    transport: TransportConfig = field(default_factory=TransportConfig)
    event_sink: EventSinkConfig = field(default_factory=EventSinkConfig)
    extras: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "vad": _dataclass_to_dict(self.vad),
            "stt": _dataclass_to_dict(self.stt),
            "llm": _dataclass_to_dict(self.llm),
            "tts": _dataclass_to_dict(self.tts),
            "memory": _dataclass_to_dict(self.memory),
            "recorder": _dataclass_to_dict(self.recorder),
            "graph": _dataclass_to_dict(self.graph),
            "emotion": _dataclass_to_dict(self.emotion),
            "vision": _dataclass_to_dict(self.vision),
            "journal": _dataclass_to_dict(self.journal),
            "profile": _dataclass_to_dict(self.profile),
            "agent_beliefs": _dataclass_to_dict(self.agent_beliefs),
            "relationship_memo": _dataclass_to_dict(self.relationship_memo),
            "persona_consolidation": _dataclass_to_dict(self.persona_consolidation),
            "transport": _dataclass_to_dict(self.transport),
            "event_sink": _dataclass_to_dict(self.event_sink),
            **self.extras,
        }


def _dataclass_to_dict(instance: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for field_info in fields(instance):
        value = getattr(instance, field_info.name)
        if field_info.name == "extras":
            result.update(value)
        else:
            result[field_info.name] = value
    return result


def _dataclass_from_dict(cls, payload: Dict[str, Any]):
    field_names = {item.name for item in fields(cls)}
    extras = {key: value for key, value in payload.items() if key not in field_names}
    init_payload = {key: payload[key] for key in field_names if key in payload and key != "extras"}
    instance = cls(**init_payload)
    if hasattr(instance, "extras"):
        setattr(instance, "extras", extras)
    return instance


def _merge_dicts(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            base[key] = _merge_dicts(dict(base[key]), value)
        else:
            base[key] = value
    return base


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hybrid Voice Agent")
    parser.add_argument("-c", "--config", help="Path to a JSON file describing model choices.")
    parser.add_argument("--stt-provider", choices=["auto", "faster_whisper"], help="Override the speech-to-text backend.")
    parser.add_argument("--stt-model", help="Override the speech-to-text model name.")
    parser.add_argument("--llm-model", help="Override the primary LLM model for HTTP requests.")
    parser.add_argument("--llm-priority", help="Comma-separated list of LLM models to try via the Rust client.")
    parser.add_argument("--llm-endpoint", help="Override the HTTP endpoint for LLM requests.")
    parser.add_argument("--llm-timeout", type=float, help="Override the timeout (seconds) for HTTP LLM requests.")
    parser.add_argument("--tts-model", help="Override the text-to-speech model name.")
    parser.add_argument("--tts-gpu", choices=["auto", "cpu", "gpu"], help="Control GPU usage for text-to-speech.")
    # Languages plumbed to STT (faster-whisper) and TTS (XTTS) at once.
    # Includes ``ro`` even though XTTS-v2 doesn't support it — STT and
    # the LLM handle Romanian fine, and the unsupported-by-TTS case is
    # caught with a clear preflight error in ``XttsTTSProvider.setup``.
    parser.add_argument(
        "--language",
        choices=[
            "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru",
            "nl", "cs", "ar", "zh-cn", "hu", "ko", "ja", "hi", "ro",
        ],
        help=(
            "ISO-639-1 language code. Sets stt.language and tts.language "
            "in one shot. Note: XTTS-v2 does not support 'ro' — pair with "
            "a different TTS backend (e.g. Piper) for Romanian output."
        ),
    )
    parser.add_argument("--vad-provider", choices=["auto", "silero"], help="Override the voice activity detection backend.")
    parser.add_argument("--vad-onnx", dest="vad_onnx", action="store_true", help="Force the Silero VAD ONNX runtime.")
    parser.add_argument("--vad-torch", dest="vad_onnx", action="store_false", help="Use the default Silero VAD torch runtime.")
    parser.set_defaults(vad_onnx=None)
    parser.add_argument("--memory-provider", choices=["in_memory", "sqlite"], help="Override the memory backend.")
    parser.add_argument("--memory-path", help="Path to the persistent memory database (SQLite provider).")
    parser.add_argument("--recorder-enabled", dest="recorder_enabled", action="store_true", help="Enable conversation recording (opt-in per §15.6).")
    parser.add_argument("--recorder-disabled", dest="recorder_enabled", action="store_false", help="Force-disable recording (the default).")
    parser.set_defaults(recorder_enabled=None)
    parser.add_argument("--recorder-root", help="Root directory for recorded segments.")
    parser.add_argument("--private", dest="private", action="store_true", help="Per-session private mode — disables recording for this run regardless of config.")
    parser.set_defaults(private=False)
    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = build_argument_parser()
    return parser.parse_args(argv)


def build_cli_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    if args.stt_provider:
        overrides.setdefault("stt", {})["provider"] = args.stt_provider
    if args.stt_model:
        overrides.setdefault("stt", {})["model_name"] = args.stt_model
    if args.llm_model:
        overrides.setdefault("llm", {}).setdefault("request_payload", {})["model"] = args.llm_model
    if args.llm_priority:
        models = [item.strip() for item in args.llm_priority.split(",") if item.strip()]
        overrides.setdefault("llm", {})["priority_models"] = models
    if args.llm_endpoint:
        overrides.setdefault("llm", {})["request_url"] = args.llm_endpoint
    if args.llm_timeout is not None:
        overrides.setdefault("llm", {})["timeout"] = float(args.llm_timeout)
    if args.tts_model:
        overrides.setdefault("tts", {})["model_name"] = args.tts_model
    if args.tts_gpu:
        overrides.setdefault("tts", {})["use_gpu"] = args.tts_gpu
    if getattr(args, "language", None):
        # ``--language`` plumbs to both STT and TTS in one shot. STT
        # (faster-whisper) accepts the code as a transcription hint;
        # TTS (XTTS) uses it to pick the phonetic path. The user can
        # still override individually via the underlying config keys
        # if they need different STT/TTS languages — explicit later
        # entries in build_cli_overrides would win, but no such keys
        # exist on the CLI today.
        overrides.setdefault("stt", {})["language"] = args.language
        overrides.setdefault("tts", {})["language"] = args.language
    if args.vad_provider:
        overrides.setdefault("vad", {})["provider"] = args.vad_provider
    if args.vad_onnx is not None:
        overrides.setdefault("vad", {})["onnx"] = bool(args.vad_onnx)
    if getattr(args, "memory_provider", None):
        overrides.setdefault("memory", {})["provider"] = args.memory_provider
    if getattr(args, "memory_path", None):
        overrides.setdefault("memory", {})["path"] = args.memory_path
    if getattr(args, "recorder_enabled", None) is not None:
        overrides.setdefault("recorder", {})["enabled"] = bool(args.recorder_enabled)
    if getattr(args, "recorder_root", None):
        overrides.setdefault("recorder", {})["root"] = args.recorder_root
    # ``--private`` is a hard override per §15.6 — wins over both file and env.
    # Disables the privacy-floor recorder *and* signals downstream modules
    # (web_search ingest, vision keyframe ingest, …) to skip writing to
    # long-term stores. Other modules read this from ``extras.private``.
    if getattr(args, "private", False):
        overrides.setdefault("recorder", {})["enabled"] = False
        overrides["private"] = True
    return overrides


def resolve_model_config(
    config_path: Optional[str],
    cli_overrides: Optional[Dict[str, Any]] = None,
    default_config_path: Optional[Path] = None,
) -> Tuple[ModelConfig, Optional[Path]]:
    resolved = json.loads(json.dumps(DEFAULT_MODEL_CONFIG_DICT))
    resolved_path: Optional[Path] = None

    def load_and_merge(path: Path) -> None:
        nonlocal resolved, resolved_path
        with path.open("r", encoding="utf-8") as handle:
            user_config = json.load(handle)
        resolved = _merge_dicts(resolved, user_config)
        resolved_path = path

    if config_path:
        explicit = Path(config_path).expanduser()
        if not explicit.is_file():
            raise FileNotFoundError(f"Config file not found: {explicit}")
        load_and_merge(explicit)
    else:
        env_path = os.getenv("VOICE_AGENT_MODEL_CONFIG")
        if env_path:
            candidate = Path(env_path).expanduser()
            if not candidate.is_file():
                raise FileNotFoundError(f"Config file not found: {candidate}")
            load_and_merge(candidate)
        elif default_config_path and default_config_path.is_file():
            load_and_merge(default_config_path)

    if cli_overrides:
        resolved = _merge_dicts(resolved, cli_overrides)

    known_keys = {
        "vad",
        "stt",
        "llm",
        "tts",
        "memory",
        "recorder",
        "graph",
        "emotion",
        "speaker",
        "vision",
        "journal",
        "profile",
        "agent_beliefs",
        "relationship_memo",
        "persona_consolidation",
        "transport",
        "event_sink",
    }
    model_config = ModelConfig(
        vad=_dataclass_from_dict(VADConfig, resolved.get("vad", {})),
        stt=_dataclass_from_dict(STTConfig, resolved.get("stt", {})),
        llm=_dataclass_from_dict(LLMConfig, resolved.get("llm", {})),
        tts=_dataclass_from_dict(TTSConfig, resolved.get("tts", {})),
        memory=_dataclass_from_dict(MemoryConfig, resolved.get("memory", {})),
        recorder=_dataclass_from_dict(RecorderConfig, resolved.get("recorder", {})),
        graph=_dataclass_from_dict(GraphConfig, resolved.get("graph", {})),
        emotion=_dataclass_from_dict(EmotionConfig, resolved.get("emotion", {})),
        speaker=_dataclass_from_dict(SpeakerConfig, resolved.get("speaker", {})),
        vision=_dataclass_from_dict(VisionConfig, resolved.get("vision", {})),
        journal=_dataclass_from_dict(JournalConfig, resolved.get("journal", {})),
        profile=_dataclass_from_dict(ProfileConfig, resolved.get("profile", {})),
        agent_beliefs=_dataclass_from_dict(
            AgentBeliefsConfig, resolved.get("agent_beliefs", {})
        ),
        relationship_memo=_dataclass_from_dict(
            RelationshipMemoConfig, resolved.get("relationship_memo", {})
        ),
        persona_consolidation=_dataclass_from_dict(
            PersonaConsolidationConfig, resolved.get("persona_consolidation", {})
        ),
        transport=_dataclass_from_dict(TransportConfig, resolved.get("transport", {})),
        event_sink=_dataclass_from_dict(EventSinkConfig, resolved.get("event_sink", {})),
        extras={key: value for key, value in resolved.items() if key not in known_keys},
    )

    return model_config, resolved_path


__all__ = [
    "ModelConfig",
    "VADConfig",
    "STTConfig",
    "LLMConfig",
    "TTSConfig",
    "MemoryConfig",
    "RecorderConfig",
    "GraphConfig",
    "EmotionConfig",
    "SpeakerConfig",
    "VisionConfig",
    "JournalConfig",
    "ProfileConfig",
    "AgentBeliefsConfig",
    "RelationshipMemoConfig",
    "PersonaConsolidationConfig",
    "build_argument_parser",
    "build_cli_overrides",
    "parse_args",
    "resolve_model_config",
]
