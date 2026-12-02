#!/usr/bin/env python
"""General-Transistor launcher: python gt.py <command>."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))

from generaltransistor.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
