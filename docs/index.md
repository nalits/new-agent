# `news-agent` User Guide

`news-agent` summarizes news articles and analyzes their sentiment using LLMs
served by [Amazon Bedrock](https://aws.amazon.com/bedrock/) (NVIDIA Nemotron by
default, plus Anthropic Claude or OpenAI). It provides a CLI, a Python library
API, and is deployed to AWS Lambda via the
[SAM CLI](https://aws.amazon.com/serverless/sam/).

## Installation

First, [install `uv`](https://docs.astral.sh/uv/getting-started/installation):

=== "macOS and Linux"

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

=== "Windows"

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

Then install the `news-agent` package and its dependencies:

```bash
uv sync
```

## Quick Start

To run the included CLI with a JSON payload:

```bash
uv run news '{"mode": "summary", "text": "The company reported record quarterly profits, driven by strong demand across all segments."}'
```

Or summarize a news article from a URL:

```bash
uv run news '{"mode": "summary", "url": "https://example.com/article"}'
```

Sentiment analysis accepts `text` only:

```bash
uv run news '{"mode": "sentiment", "text": "The stock plunged after the company missed earnings expectations."}'
```

To use `news-agent` as a library within your project:

```python
from news_agent import process_payload

result = process_payload({"mode": "summary", "text": "Some news text"})
print(result.output, result.input_tokens_used, result.output_tokens_used)
```

## Payload Schema

| Field  | Type   | Summary  | Sentiment |
|--------|--------|----------|-----------|
| `mode` | string | required | required  |
| `text` | string | *or* `url` | required |
| `url`  | string | *or* `text` | not allowed |

`mode` must be `summary` or `sentiment`.

## Response Schema

| Field                 | Type            | Description |
|-----------------------|-----------------|-------------|
| `mode`                | string          | `summary` or `sentiment`. |
| `source`              | string          | `text` if inline, `url` if fetched. |
| `url`                 | string \| null  | Source URL when `source` is `url`. |
| `llm_input`           | object          | `{ "system": "...", "user": "..." }` sent to Bedrock. |
| `output`              | string \| object | Summary text, or sentiment `{sentiment, confidence, rationale}`. |
| `input_tokens_used`   | number          | Prompt tokens reported by Bedrock. |
| `output_tokens_used`  | number          | Completion tokens reported by Bedrock. |
| `total_tokens_used`   | number          | Combined token count. |
| `model_id`            | string          | Bedrock model ID. |
| `provider`            | string          | `nvidia`, `claude`, or `openai`. |
| `stop_reason`         | string \| null  | Why generation stopped, when known. |
| `latency_ms`          | number \| null  | Bedrock-reported model latency. |

## Configuration

Runtime settings are read from environment variables, so the same code works in
the CLI and in Lambda:

| Variable                   | Default                      | Description                                      |
|----------------------------|------------------------------|--------------------------------------------------|
| `LLM_PROVIDER`             | `nvidia`                     | LLM provider: `nvidia`, `claude`, or `openai`.   |
| `LLM_MODEL_ID`             | `nvidia.nemotron-nano-9b-v2` | Bedrock model ID for the selected provider.      |
| `FETCH_TIMEOUT_SECONDS`    | `15`                         | HTTP timeout when fetching an article URL.       |
| `FETCH_USER_AGENT`         | `news-agent/1.0`             | User-Agent used for article fetches.             |
| `SUMMARY_SYSTEM_PROMPT`    | _(built-in)_                 | Optional override for the summary system prompt. |
| `SENTIMENT_SYSTEM_PROMPT`  | _(built-in)_                 | Optional override for the sentiment system prompt. |
| `AWS_REGION`               | boto3 defaults               | AWS region for Bedrock (deploy uses `eu-west-2`). |
| `LANGFUSE_SECRET_ARN`      | _(empty)_                    | Secrets Manager name or ARN for the Langfuse secret key. |
| `LANGFUSE_PUBLIC_KEY`      | _(empty)_                    | Langfuse public key.                             |
| `LANGFUSE_BASE_URL`        | _(empty)_                    | Langfuse host, e.g. `https://fuse.nalits.com`.   |

Each processing step is written to CloudWatch Logs at `INFO`. The Langfuse secret key
is read at runtime from Secrets Manager (`LANGFUSE_SECRET_ARN`); public key and base
URL stay as Lambda environment variables. When all three are set, every Bedrock
`converse` call runs inside a Langfuse `generation` (parent span `news-agent`) and
is flushed to `LANGFUSE_BASE_URL` before the Lambda returns.

!!! note

    NVIDIA Nemotron Nano 9B v2 is available in-region in `eu-west-2` (London).
    When switching providers, also set `LLM_MODEL_ID` to a matching Bedrock ID
    (e.g. `anthropic.claude-3-5-sonnet-20240620-v1:0` or `us.openai.gpt-4o`).
    OpenAI models on Bedrock are only available in specific regions
    (e.g. `us-east-1`, `us-west-2`), so set the region accordingly if you use
    the `openai` provider.

## Lambda Deployment

See the `template.yaml` and `samconfig.yaml` files at the repository root, then:

```bash
uv export --frozen --no-default-groups --no-hashes --no-emit-project --output-file src/requirements.txt
sam validate --lint
sam build
sam deploy
```

SAM creates a managed S3 bucket for deployment artifacts automatically
(`resolve_s3`). The stack creates the Lambda function, IAM role, X-Ray tracing,
and CloudWatch Logs. The function role grants `bedrock:InvokeModel` for the
`nvidia.*`, `anthropic.*`, and `us.openai.*` model families.
