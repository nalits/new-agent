#!/usr/bin/env python3

"""CLI entry point allowing execution via ``python news.py '<json>'``.

Runs the same typer app exposed as the installed ``news`` console script.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from news_agent.cli import app

if __name__ == "__main__":
    app()
