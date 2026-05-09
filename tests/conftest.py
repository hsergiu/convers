"""Shared pytest fixtures for the voice_agent test suite."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the v2_proj root is importable when tests run from anywhere.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
