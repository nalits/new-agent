# news-agent

[![GitHub Actions][github-actions-badge]](https://github.com/your-org/news-agent/actions)
[![uv][uv-badge]](https://github.com/astral-sh/uv)
[![Nox][nox-badge]](https://github.com/wntrblm/nox)
[![Ruff][ruff-badge]](https://github.com/astral-sh/ruff)
[![Type checked with mypy][mypy-badge]](https://mypy-lang.org/)

[github-actions-badge]: https://github.com/your-org/news-agent/actions/workflows/deploy.yml/badge.svg
[uv-badge]: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json
[nox-badge]: https://img.shields.io/badge/%F0%9F%A6%8A-Nox-D85E00.svg
[ruff-badge]: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
[mypy-badge]: https://www.mypy-lang.org/static/mypy_badge.svg

Summarize news and analyze sentiment with Amazon Bedrock LLMs. Same payload for
the CLI, Python library, and AWS Lambda (SAM).

Providers: NVIDIA Nemotron (default), Anthropic Claude, OpenAI.

```bash
python news.py '{"mode": "summary", "text": "The company reported record quarterly profits."}'
python news.py '{"mode": "summary", "url": "https://example.com/article"}'
python news.py '{"mode": "sentiment", "text": "The stock plunged after missing earnings expectations."}'
```

## Installation

[Install uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```shell
uv sync
uv lock --upgrade   # optional
```

## Usage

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

### Payload

| Field  | Type   | Summary    | Sentiment   |
|--------|--------|------------|-------------|
| `mode` | string | required   | required    |
| `text` | string | *or* `url` | required    |
| `url`  | string | *or* `text`| not allowed |

- `summary` — classify as news, archive to S3 if it is, then summarize
- `sentiment` — `text` only; `output` is `{sentiment, confidence, rationale}`

### Response

| Field                 | Type             | Description |
|-----------------------|------------------|-------------|
| `mode`                | string           | `summary` or `sentiment` |
| `source`              | string           | `text` or `url` |
| `url`                 | string \| null   | set when `source` is `url` |
| `llm_input`           | object           | `{ "system", "user" }` |
| `output`              | string \| object | summary text or sentiment object |
| `input_tokens_used`   | number           | prompt tokens |
| `output_tokens_used`  | number           | completion tokens |
| `total_tokens_used`   | number           | input + output |
| `model_id`            | string           | Bedrock model ID |
| `provider`            | string           | `nvidia`, `claude`, or `openai` |
| `stop_reason`         | string \| null   | e.g. `end_turn`, `max_tokens` |
| `latency_ms`          | number \| null   | model latency |
| `is_news`             | bool \| null     | summary only: whether the input is news |
| `s3_uri`              | string \| null   | summary only: archived object when news |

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

When all three tracing variables are set, Bedrock calls are exported as nested
generations under a `news-agent` span.

> [!NOTE]
> Nemotron Nano 9B v2 is in-region in `eu-west-2`. Match `LLM_MODEL_ID` when
> switching providers. OpenAI on Bedrock is regional (e.g. `us-east-1`).

## Development

```shell
uv run nox                 # lint, type check, test, docs
uv run nox -s test
uv run nox -s lint
uv run nox -s fmt
uv run nox -s type_check
uv run nox -s docs
```

Coverage is enforced at 100%.

## Lambda

`src/requirements.txt` is built as a Lambda layer; `src/news_agent` is the
function code. Export before build:

```shell
uv export --frozen --no-default-groups --no-hashes --no-emit-project --output-file src/requirements.txt
sam validate --lint
sam build
sam deploy
```

See `template.yaml` and `samconfig.yaml`. CI runs lint, type check, and tests on
PRs and `main`; deploy runs only after those pass on `main`.

- Variables: `AWS_ACCESS_KEY_ID`, `AWS_REGION`
- Secrets: `AWS_SECRET_ACCESS_KEY`

## Project structure

```
news-agent
├── src/
│   ├── requirements.txt     # Lambda layer
│   └── news_agent/
├── news.py
├── tests/
├── noxfile.py
├── pyproject.toml
├── samconfig.yaml
└── template.yaml
```

## License

MIT — [`LICENSE.txt`](./LICENSE.txt). Third-party report: `uv run nox -s licenses`.
