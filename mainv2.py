#!/usr/bin/env python3
"""Hybrid Python+Rust Voice Agent entrypoint."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

# Default-enable the STT input dump alongside this entrypoint. Each
# utterance handed to STT lands as `stt_dumps/utt_NNNN.{wav,txt}` under
# the directory mainv2.py is run from. Override or disable from the
# shell — `VOICE_AGENT_STT_DUMP_DIR=/other/path` or
# `VOICE_AGENT_STT_DUMP_DIR=` to turn off. Path is resolved against CWD,
# so consistent results require running from `v2_proj/`.
os.environ.setdefault("VOICE_AGENT_STT_DUMP_DIR", "./stt_dumps")

from voice_agent.agent import HybridVoiceAgent
from voice_agent.config import build_cli_overrides, parse_args, resolve_model_config

LOG_LEVEL = os.getenv("VOICE_AGENT_LOG_LEVEL", "INFO").upper()
LOG_FORMAT = os.getenv(
    "VOICE_AGENT_LOG_FORMAT",
    "%(asctime)s | %(levelname)s | %(message)s",
)
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format=LOG_FORMAT,
    handlers=[logging.StreamHandler()],
    force=True,
)
logger = logging.getLogger(__name__)


def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)
    cli_overrides = build_cli_overrides(args)

    default_config_path = Path(__file__).with_name("config").joinpath("models.json")
    try:
        model_config, config_path = resolve_model_config(args.config, cli_overrides, default_config_path)
    except Exception as exc:
        logger.error("❌ Failed to load model configuration: %s", exc)
        sys.exit(1)

    if config_path:
        logger.info("🧾 Using model configuration from %s", config_path)
    else:
        logger.info("🧾 Using built-in model configuration")

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("Resolved model config: %s", model_config.as_dict())

    try:
        agent = HybridVoiceAgent(model_config=model_config)
        agent.run()
    except Exception as exc:
        logger.error("❌ Failed to start: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
