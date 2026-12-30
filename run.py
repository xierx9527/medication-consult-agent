#!/usr/bin/env python3
"""Local entry point: python run.py (adds src/ to sys.path)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from medagent.server import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())

