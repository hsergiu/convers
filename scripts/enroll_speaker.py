#!/usr/bin/env python3
"""
enroll_speaker.py — one-time enrollment helper for the ECAPA speaker verifier.

Without an enrolled centroid, ``EcapaSpeakerVerifier`` returns True
("conservative passthrough") for every utterance — i.e. the gate is
inert until enrollment runs. This script is the supported way to
produce that centroid.

Usage
-----

1. Record ~30 seconds of yourself speaking, in a quiet room, in
   16-kHz mono WAV. Anything with prosodic variety is fine — read a
   paragraph aloud, narrate what you did today, etc. Avoid extreme
   whispering or shouting.

2. Run::

       python scripts/enroll_speaker.py voice_agent_data/enrollment.wav

   The script will:
     - load the project's ``config/models.json`` (or the file passed
       via ``--config``)
     - resolve the configured speaker provider (default: ``ecapa``)
     - load ECAPA-TDNN via speechbrain (auto-downloaded on first run,
       ~30 MB; cached under ``voice_agent_data/speaker_model/``)
     - compute a 192-dim L2-normalised speaker embedding
     - persist it as a numpy ``.npy`` at ``cfg.speaker.centroid_path``

3. Confirm success: the script prints the centroid path. The next
   ``python mainv2.py`` boot logs ``🎙️ loaded speaker centroid``.

Sample-rate gotcha
------------------
ECAPA-TDNN expects 16-kHz mono. If your WAV is 44.1 kHz / 48 kHz /
stereo, this script REFUSES to enroll rather than silently produce a
bad centroid. Resample with ``sox`` or ``ffmpeg``::

    sox in.wav -r 16000 -c 1 enrollment.wav
    # or
    ffmpeg -i in.wav -ar 16000 -ac 1 enrollment.wav

Re-enrollment
-------------
Re-running this script overwrites the previous centroid. Use this when
your microphone changes substantially or when the verifier becomes
flaky after a long absence (cold, mic move, etc.).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Allow ``python scripts/enroll_speaker.py`` to import the package
# without ``pip install -e .`` having been run.
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
sys.path.insert(0, str(_REPO))

from voice_agent.config import resolve_model_config  # noqa: E402
from voice_agent.registry import resolve_provider  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger("enroll_speaker")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "wav_path",
        help="Path to a 16-kHz mono WAV containing ~30 s of your speech.",
    )
    parser.add_argument(
        "-c",
        "--config",
        help=(
            "Path to models.json (defaults to ./config/models.json next "
            "to mainv2.py)."
        ),
    )
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace) -> int:
    wav_path = Path(args.wav_path).expanduser().resolve()
    if not wav_path.is_file():
        LOGGER.error("❌ WAV not found at %s", wav_path)
        return 1

    default_config_path = _REPO / "config" / "models.json"
    try:
        model_config, _ = resolve_model_config(
            args.config, None, default_config_path
        )
    except Exception as exc:
        LOGGER.error("❌ Failed to load model configuration: %s", exc)
        return 1

    speaker_cfg = model_config.speaker
    provider_name = (speaker_cfg.provider or "null").lower()
    if provider_name == "null":
        LOGGER.error(
            "❌ ``speaker.provider`` is set to %r; nothing to enroll. "
            "Set ``speaker.provider`` to ``ecapa`` (or another real "
            "provider) in models.json before running this script.",
            provider_name,
        )
        return 2

    try:
        factory = resolve_provider("speaker", provider_name)
    except Exception as exc:
        LOGGER.error(
            "❌ Could not resolve speaker provider %r: %s. "
            "If using ``ecapa``, install ``speechbrain`` "
            "(``pip install -e .[speaker]``).",
            provider_name, exc,
        )
        return 2

    provider = factory()
    cfg_dict = {
        "enabled": True,  # explicit — we are enrolling, this is the use case
        "threshold": speaker_cfg.threshold,
        "centroid_path": speaker_cfg.centroid_path,
        # Don't pass the enrollment_path through to setup; we want to
        # enroll from THIS script's WAV path explicitly, not have
        # setup auto-enroll from a stale config value.
        **speaker_cfg.extras,
    }
    LOGGER.info("🎙️ loading speaker provider %r…", provider_name)
    await provider.setup(cfg_dict)

    enroll_method = getattr(provider, "_enroll_from_wav", None)
    if not callable(enroll_method):
        LOGGER.error(
            "❌ Provider %r does not expose ``_enroll_from_wav``; this "
            "script only supports the ECAPA-shaped enrollment API.",
            provider_name,
        )
        await provider.teardown()
        return 2

    LOGGER.info("🎙️ enrolling from %s…", wav_path)
    try:
        ok = await enroll_method(wav_path)
    except Exception as exc:
        LOGGER.error("❌ enrollment raised: %s", exc, exc_info=True)
        await provider.teardown()
        return 1

    centroid_path = Path(cfg_dict["centroid_path"]).expanduser().resolve()
    await provider.teardown()
    if not ok or not centroid_path.is_file():
        LOGGER.error(
            "❌ Enrollment did NOT produce a centroid at %s. "
            "Check that the WAV is 16-kHz mono and contains usable "
            "speech (>= ~5 s). See script docstring for the resample "
            "command.",
            centroid_path,
        )
        return 1

    LOGGER.info("✅ centroid saved → %s", centroid_path)
    LOGGER.info(
        "Next: set ``speaker.enabled: true`` in models.json (if not "
        "already) and start the agent. The boot log should show "
        "``🎙️ loaded speaker centroid``."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())
