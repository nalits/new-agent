# `news-agent` User Guide

Summarize news and analyze sentiment with Amazon Bedrock LLMs (NVIDIA Nemotron
by default, plus Claude or OpenAI). CLI, library, and Lambda via SAM.

## Installation

[Install `uv`](https://docs.astral.sh/uv/getting-started/installation):

=== "macOS and Linux"

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

=== "Windows"

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

```bash
uv sync
```

## Quick start

```bash
uv run news '{"mode": "summary", "text": "The company reported record quarterly profits."}'
uv run news '{"mode": "summary", "url": "https://example.com/article"}'
uv run news '{"mode": "sentiment", "text": "The stock plunged after missing earnings expectations."}'
```

```python
from news_agent import process_payload

result = process_payload({"mode": "summary", "text": "Some news text"})
print(result.output, result.input_tokens_used, result.output_tokens_used)
```

## Payload

| Field  | Type   | Summary    | Sentiment   |
|--------|--------|------------|-------------|
| `mode` | string | required   | required    |
| `text` | string | *or* `url` | required    |
| `url`  | string | *or* `text`| not allowed |

`mode` is `summary` or `sentiment`. Summary classifies news first; news is
archived to S3 (``.html`` for a URL, ``.txt`` for inline text) then summarized.

## Response

| Field                 | Type             | Description |
|-----------------------|------------------|-------------|
| `mode`                | string           | `summary` or `sentiment` |
| `source`              | string           | `text` or `url` |
| `url`                 | string \| null   | set when `source` is `url` |
| `llm_input`           | object           | `{ "system", "user" }` |
| `output`              | string \| object | summary text or sentiment object |
| `input_tokens_used`   | number           | prompt tokens |
| `output_tokens_used`  | number           | completion tokens |
| `total_tokens_used`   | number           | combined token count |
| `model_id`            | string           | Bedrock model ID |
| `provider`            | string           | `nvidia`, `claude`, or `openai` |
| `stop_reason`         | string \| null   | why generation stopped |
| `latency_ms`          | number \| null   | model latency |
| `is_news`             | bool \| null     | summary only |
| `s3_uri`              | string \| null   | archived S3 object when news |

## Configuration

| Variable                   | Default                      | Description |
|----------------------------|------------------------------|-------------|
| `LLM_PROVIDER`             | `nvidia`                     | `nvidia`, `claude`, or `openai` |
| `LLM_MODEL_ID`             | `nvidia.nemotron-nano-9b-v2` | Bedrock model ID |
| `FETCH_TIMEOUT_SECONDS`    | `15`                         | article fetch timeout |
| `FETCH_USER_AGENT`         | `news-agent/1.0`             | fetch User-Agent |
| `SUMMARY_SYSTEM_PROMPT`    | _(built-in)_                 | summary prompt override |
| `SENTIMENT_SYSTEM_PROMPT`  | _(built-in)_                 | sentiment prompt override |
| `NEWS_CLASSIFY_SYSTEM_PROMPT` | _(built-in)_              | news vs not-news prompt override |
| `NEWS_S3_BUCKET`           | _(empty)_                    | archive bucket (set by deploy) |
| `NEWS_S3_PREFIX`           | `news`                       | S3 key prefix |
| `AWS_REGION`               | boto3 defaults               | AWS region |
| `LANGFUSE_SECRET_ARN`      | _(empty)_                    | Secrets Manager secret for tracing |
| `LANGFUSE_PUBLIC_KEY`      | _(empty)_                    | tracing public key |
| `LANGFUSE_BASE_URL`        | _(empty)_                    | tracing host |

!!! note

    Nemotron Nano 9B v2 is in-region in `eu-west-2`. Match `LLM_MODEL_ID` when
    switching providers. OpenAI on Bedrock is regional (e.g. `us-east-1`).

## Lambda

`src/requirements.txt` is the Lambda layer; function code is `src/news_agent`.

```bash
uv export --frozen --no-default-groups --no-hashes --no-emit-project --output-file src/requirements.txt
sam validate --lint
sam build
sam deploy
```

CI lints, type-checks, and tests on PRs and `main`. Deploy runs after those pass
on `main`.
