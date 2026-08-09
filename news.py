#!/usr/bin/env python3

"""CLI entry point for ``python news.py '<json>'``."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from news_agent.cli import app

if __name__ == "__main__":
    app()
