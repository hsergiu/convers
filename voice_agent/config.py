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
                "max_tokens": 150,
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
    "agent": {
        "interrupt_min_duration": 1.0,
        "post_speech_grace": 0.5,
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
                "max_tokens": 150,
            },
        }
    )
    timeout: float = 10.0
    headers: Dict[str, str] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TTSConfig:
    provider: str = "coqui-tts"
    model_name: str = "tts_models/en/ljspeech/vits"
    use_gpu: str = "auto"
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelConfig:
    vad: VADConfig = field(default_factory=VADConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    extras: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "vad": _dataclass_to_dict(self.vad),
            "stt": _dataclass_to_dict(self.stt),
            "llm": _dataclass_to_dict(self.llm),
            "tts": _dataclass_to_dict(self.tts),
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
    parser.add_argument("--stt-provider", choices=["auto", "faster_whisper", "whisper"], help="Override the speech-to-text backend.")
    parser.add_argument("--stt-model", help="Override the speech-to-text model name.")
    parser.add_argument("--llm-model", help="Override the primary LLM model for HTTP requests.")
    parser.add_argument("--llm-priority", help="Comma-separated list of LLM models to try via the Rust client.")
    parser.add_argument("--llm-endpoint", help="Override the HTTP endpoint for LLM requests.")
    parser.add_argument("--llm-timeout", type=float, help="Override the timeout (seconds) for HTTP LLM requests.")
    parser.add_argument("--tts-model", help="Override the text-to-speech model name.")
    parser.add_argument("--tts-gpu", choices=["auto", "cpu", "gpu"], help="Control GPU usage for text-to-speech.")
    parser.add_argument("--vad-provider", choices=["auto", "silero"], help="Override the voice activity detection backend.")
    parser.add_argument("--vad-onnx", dest="vad_onnx", action="store_true", help="Force the Silero VAD ONNX runtime.")
    parser.add_argument("--vad-torch", dest="vad_onnx", action="store_false", help="Use the default Silero VAD torch runtime.")
    parser.set_defaults(vad_onnx=None)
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
    if args.vad_provider:
        overrides.setdefault("vad", {})["provider"] = args.vad_provider
    if args.vad_onnx is not None:
        overrides.setdefault("vad", {})["onnx"] = bool(args.vad_onnx)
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

    model_config = ModelConfig(
        vad=_dataclass_from_dict(VADConfig, resolved.get("vad", {})),
        stt=_dataclass_from_dict(STTConfig, resolved.get("stt", {})),
        llm=_dataclass_from_dict(LLMConfig, resolved.get("llm", {})),
        tts=_dataclass_from_dict(TTSConfig, resolved.get("tts", {})),
        extras={key: value for key, value in resolved.items() if key not in {"vad", "stt", "llm", "tts"}},
    )

    return model_config, resolved_path


__all__ = [
    "ModelConfig",
    "VADConfig",
    "STTConfig",
    "LLMConfig",
    "TTSConfig",
    "build_argument_parser",
    "build_cli_overrides",
    "parse_args",
    "resolve_model_config",
]
