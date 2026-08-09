#!/usr/bin/env python3

"""Command line interface."""

from __future__ import annotations

import json
import logging
from typing import Annotated

from rich.console import Console
from typer import Argument, Exit, Typer

from news_agent.errors import NewsAgentError
from news_agent.lib.news import process_payload

app = Typer(add_completion=False)
logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO)


@app.command()
def main(
    payload_json: Annotated[
        str, Argument(help='JSON payload, e.g. \'{"mode": "summary", "text": "..."}\'')
    ],
) -> None:
    """Process a news payload and print the result as JSON."""
    _configure_logging()
    console = Console()
    try:
        payload = json.loads(payload_json)
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
        result = process_payload(payload)
    except json.JSONDecodeError as exc:
        console.print(f"[red]Invalid JSON payload:[/red] {exc}")
        raise Exit(code=2) from None
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise Exit(code=2) from None
    except NewsAgentError as exc:
        console.print(f"[red]{exc}[/red]")
        raise Exit(code=1) from None

    console.print_json(json.dumps(result.to_dict()))
