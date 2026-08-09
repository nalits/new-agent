#!/usr/bin/env python3

"""Command line interface for the news-agent.

Usage:
    python news.py '{"mode": "summary", "text": "..."}'
    python news.py '{"mode": "summary", "url": "https://example.com/article"}'
    python news.py '{"mode": "sentiment", "text": "..."}'
"""

import json
from typing import Annotated

from rich.console import Console
from typer import Argument, Exit, Typer

from news_agent.errors import NewsAgentError
from news_agent.lib.news import process_payload

app = Typer(add_completion=False)


@app.command()
def main(
    payload_json: Annotated[
        str, Argument(help='JSON payload, e.g. \'{"mode": "summary", "text": "..."}\'')
    ],
) -> None:
    """Process a news payload and print the result as JSON."""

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

    console.print_json(json.dumps(result))


# Allow the script to be run standalone (useful during development).
if __name__ == "__main__":  # pragma: no cover
    app()
