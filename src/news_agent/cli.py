#!/usr/bin/env python3

"""Command line interface for the news-agent."""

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
    """Emit INFO logs to stderr when the CLI is run outside Lambda."""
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
    logger.info("cli invocation started")
    try:
        payload = json.loads(payload_json)
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
        logger.info("cli payload decoded; processing")
        result = process_payload(payload)
    except json.JSONDecodeError as exc:
        logger.info("cli received invalid JSON: %s", exc)
        console.print(f"[red]Invalid JSON payload:[/red] {exc}")
        raise Exit(code=2) from None
    except ValueError as exc:
        logger.info("cli payload was not a JSON object: %s", exc)
        console.print(f"[red]{exc}[/red]")
        raise Exit(code=2) from None
    except NewsAgentError as exc:
        logger.info("cli processing failed: %s", exc)
        console.print(f"[red]{exc}[/red]")
        raise Exit(code=1) from None

    logger.info("cli processing succeeded; printing JSON result")
    console.print_json(json.dumps(result.to_dict()))
