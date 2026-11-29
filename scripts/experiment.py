#!/usr/bin/env python3
"""Project-local wrapper for the research experiment CLI."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from whisper_filler_distill.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["--project-root", str(PROJECT_ROOT), *sys.argv[1:]]))
