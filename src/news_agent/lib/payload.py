"""Payload model and validation."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator
from typing_extensions import Self

from news_agent.enums import Mode
from news_agent.errors import InvalidPayloadError

logger = logging.getLogger(__name__)


class Payload(BaseModel):
    """A validated news-agent request."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    mode: Mode
    text: str | None = None
    url: str | None = None

    @field_validator("text", "url", mode="before")
    @classmethod
    def _optional_non_empty_str(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip()

    @model_validator(mode="after")
    def _check_mode_constraints(self) -> Self:
        match self.mode:
            case Mode.SENTIMENT:
                if self.url is not None:
                    raise ValueError("Mode 'sentiment' accepts text only; 'url' is not supported")
                if self.text is None:
                    raise ValueError("Mode 'sentiment' requires 'text'")
            case Mode.SUMMARY:
                if self.text is not None and self.url is not None:
                    raise ValueError("Provide either 'text' or 'url', not both")
                if self.text is None and self.url is None:
                    raise ValueError("Mode 'summary' requires either 'text' or 'url'")
            case _ as unreachable:
                raise NotImplementedError(unreachable)
        return self


def _format_payload_error(exc: ValidationError) -> str:
    """Map a Pydantic validation error to a caller-facing message."""
    err = exc.errors()[0]
    loc = str(err["loc"][0]) if err["loc"] else "payload"
    err_type = err["type"]
    if err_type == "missing":
        return f"Missing required field '{loc}'"
    if loc == "mode":
        valid = ", ".join(f"'{item.value}'" for item in Mode)
        return f"Invalid mode: {err.get('input')!r}; expected one of {valid}"
    msg = err["msg"]
    if "non-empty string" in msg:
        return f"Field '{loc}' must be a non-empty string"
    prefix = "Value error, "
    if msg.startswith(prefix):
        return msg[len(prefix) :]
    return msg


def parse_payload(raw: dict[str, Any]) -> Payload:
    """Validate a raw JSON payload.

    Args:
        raw: Decoded JSON object from Lambda or the CLI.

    Returns:
        A validated :class:`Payload`.

    Raises:
        InvalidPayloadError: If required fields are missing or inconsistent.
    """
    logger.info("validating request payload")
    try:
        payload = Payload.model_validate(raw)
    except ValidationError as exc:
        raise InvalidPayloadError(_format_payload_error(exc)) from exc

    source = "text" if payload.text is not None else "url"
    logger.info("payload validated mode=%s source=%s", payload.mode.value, source)
    return payload
