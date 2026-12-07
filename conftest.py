"""Pytest bootstrap for the src-layout package.

The project documents ``PYTHONPATH=src python3 -m unittest discover``; this
conftest makes a plain ``pytest`` invocation from the repository root work as
well by putting ``src/`` on ``sys.path``. It is a no-op when ``PYTHONPATH`` is
already configured and does not affect ``unittest`` discovery.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
