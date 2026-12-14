#!/usr/bin/env python3
"""Backward-compatible wrapper for `python hooks/log_trace.py` -> `agy_thought_drift.hook`."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agy_thought_drift.hook import main  # noqa: E402

if __name__ == "__main__":
    main()
