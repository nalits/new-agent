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

`news-agent` summarizes news articles and analyzes their sentiment using LLMs
served by [Amazon Bedrock](https://aws.amazon.com/bedrock/). It supports three
providers — NVIDIA Nemotron (default), Anthropic Claude, and OpenAI — behind a
common abstract interface, parses LLM responses into structured results, and is
designed to be deployed to [AWS Lambda](https://aws.amazon.com/lambda/) via the
[SAM CLI](https://aws.amazon.com/serverless/sam/).

```bash
python news.py '{"mode": "summary", "text": "The company reported record quarterly profits."}'
python news.py '{"mode": "summary", "url": "https://example.com/article"}'
python news.py '{"mode": "sentiment", "text": "The stock plunged after missing earnings expectations."}'
```

# Package Management

This package uses [uv](https://docs.astral.sh/uv/) to manage dependencies and
isolated [Python virtual environments](https://docs.python.org/3/library/venv.html).

To proceed,
[install uv globally](https://docs.astral.sh/uv/getting-started/installation/)
onto your system.

To install all dependencies into an isolated virtual environment:

```shell
uv sync
```

To upgrade all dependencies to their latest versions:

```shell
uv lock --upgrade
```

## Payload Schema

| Field  | Type   | Summary  | Sentiment |
|--------|--------|----------|-----------|
| `mode` | string | required | required  |
| `text` | string | *or* `url` | required |
| `url`  | string | *or* `text` | not allowed |

`mode` must be one of:

- `summary` — summarize the news text, or fetch and summarize the article at `url`.
- `sentiment` — analyze sentiment of `text` only; returns a JSON object with
  `sentiment`, `confidence`, and `rationale`.

## Configuration

Runtime settings are read from environment variables so the same code works in
the CLI and in Lambda:

| Variable               | Default                      | Description                                      |
|------------------------|------------------------------|--------------------------------------------------|
| `LLM_PROVIDER`         | `nvidia`                     | LLM provider: `nvidia`, `claude`, or `openai`.   |
| `LLM_MODEL_ID`         | `nvidia.nemotron-nano-9b-v2` | Bedrock model ID for the selected provider.      |
| `AWS_REGION`           | boto3 defaults               | AWS region used by boto3 (deploy uses `eu-west-2`). |
| `LANGFUSE_SECRET_ARN`  | `news-agent/langfuse`        | Secrets Manager name or ARN for the Langfuse secret key. |
| `LANGFUSE_PUBLIC_KEY`  | _(empty)_                    | Langfuse public key.                             |
| `LANGFUSE_BASE_URL`    | _(empty)_                    | Langfuse base URL, e.g. `https://langfuse.example.com`. |

Prompts, Bedrock invokes, Bedrock outputs, and summary/sentiment results are written to
CloudWatch Logs. The Langfuse secret key is read at runtime from Secrets Manager
(`LANGFUSE_SECRET_ARN`); public key and base URL stay as Lambda environment variables.
When secret, public key, and base URL are all present, the LLM call is also traced to
that Langfuse instance.

> [!NOTE]
> NVIDIA Nemotron Nano 9B v2 is available in-region in `eu-west-2` (London).
> When switching providers, also set `LLM_MODEL_ID` to a matching Bedrock ID
> (e.g. `anthropic.claude-3-5-sonnet-20240620-v1:0` or `us.openai.gpt-4o`).
> OpenAI models on Bedrock are only available in specific regions (e.g.
> `us-east-1`, `us-west-2`), so set the region accordingly if you use the
> `openai` provider.

## LLM Provider Layer

The `news_agent.lib.providers` package abstracts Amazon Bedrock model access:

- `base.BaseProvider` — calls Bedrock's `converse` API; subclasses only
  customize message construction.
- `nvidia.NvidiaProvider` — NVIDIA Nemotron models (`nvidia.*`).
- `claude.ClaudeProvider` — Anthropic Claude models (`anthropic.*`).
- `openai.OpenAIProvider` — OpenAI models (`us.openai.*`).
- `factory.create_provider()` — creates a provider from `LLM_PROVIDER` and
  `LLM_MODEL_ID`.
- `parsing` — shared response parsing helpers (text extraction, JSON parsing).

# Enforcing Code Quality

Automated code quality checks are performed using [Nox](https://nox.thea.codes/en/stable/) and
[`nox-uv`](https://github.com/dantebben/nox-uv). Nox will automatically create virtual environments
and run commands based on [`noxfile.py`](./noxfile.py) for unit testing, PEP 8 style guide
checking, type checking and documentation generation.

To run all default sessions:

```shell
uv run nox
```

## Unit Testing

Unit testing is performed with [pytest](https://pytest.org/). The LLM provider
and article fetcher are mocked so tests run without AWS credentials or network
access.

```shell
uv run nox -s test
```

Code coverage is provided by the [pytest-cov](https://pytest-cov.readthedocs.io/en/latest/) plugin
and enforced at 100%.

To pass arguments to `pytest` through `nox`:

```shell
uv run nox -s test -- -k payload
```

## Code Style Checking

[PEP 8](https://peps.python.org/pep-0008/) code compliance is verified using [Ruff][Ruff].
Ruff is configured in the `[tool.ruff]` section of [`pyproject.toml`](./pyproject.toml).

[Ruff]: https://github.com/astral-sh/ruff

```shell
uv run nox -s lint
```

To automatically fix fixable lint errors, run:

```shell
uv run nox -s lint_fix
```

## Automated Code Formatting

[Ruff][Ruff] is used to automatically format code and group and sort imports.

```shell
uv run nox -s fmt
```

## Type Checking

[Type annotations](https://docs.python.org/3/library/typing.html) allow static analyzers such
as [mypy](http://mypy-lang.org/) to check that functions are used with the correct types before
runtime.

```python
def process_payload(raw: dict[str, object]) -> dict[str, object]:
    ...
```

mypy is configured in [`pyproject.toml`](./pyproject.toml) and runs in strict mode:

```shell
uv run nox -s type_check
```

# Lambda Deployment (SAM CLI)

The function is deployed to AWS Lambda using the
[AWS SAM CLI](https://aws.amazon.com/serverless/sam/), with permissions granted
via an explicit IAM role (see `NewsAgentFunctionRole` in
[`template.yaml`](./template.yaml)) rather than an implicit role. The role
allows `bedrock:InvokeModel` for the `nvidia.*`, `anthropic.*`, and
`us.openai.*` model families.

SAM's Python build method installs dependencies from `requirements.txt` inside
the `CodeUri` directory (`./src`), so the file is generated from the uv lockfile
before building:

```shell
uv export --frozen --no-default-groups --no-hashes --no-emit-project --output-file src/requirements.txt
```

Deployment configuration lives in [`samconfig.yaml`](./samconfig.yaml)
(single environment — no dev/prod split):

```shell
sam validate --lint
sam build
sam deploy
```

SAM creates a managed S3 bucket for deployment artifacts automatically
(`resolve_s3`). The CloudFormation stack creates the Lambda function, IAM role,
X-Ray tracing, and CloudWatch Logs.

Deployment CI/CD is in [`.github/workflows/deploy.yml`](./.github/workflows/deploy.yml),
which runs on pushes to `main`. Before it will work, set the following
repository variables and secrets:

- Variables: `AWS_ACCESS_KEY_ID`, `AWS_REGION`
- Secrets: `AWS_SECRET_ACCESS_KEY`

## Lambda Entry Point

[`src/news_agent/handler.py`](./src/news_agent/handler.py) exposes
`lambda_handler(event, context)`, which delegates to the pure `dict -> dict`
function `news_agent.lib.news.process_payload()`. Keeping the core logic free
of Lambda plumbing makes it fully unit-testable.

# Documentation

[Documentation](./docs/index.md) is generated with
[Material for MkDocs](https://squidfunk.github.io/mkdocs-material/):

```shell
uv run nox -s docs
```

# Project Structure

``` {.sourceCode .}
news-agent
├── src
│   └── news_agent
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── errors.py
│       ├── handler.py
│       └── lib
│           ├── __init__.py
│           ├── news.py
│           ├── observe.py
│           ├── payload.py
│           └── providers
│               ├── __init__.py
│               ├── base.py
│               ├── claude.py
│               ├── factory.py
│               ├── nvidia.py
│               ├── openai.py
│               └── parsing.py
├── news.py
├── tests
│   ├── __init__.py
│   └── test_*.py
├── noxfile.py
├── pyproject.toml
├── samconfig.yaml
└── template.yaml
```

# Licensing

Licensing for the project is defined in:

- [`LICENSE.txt`](./LICENSE.txt)
- [`pyproject.toml`](./pyproject.toml)

This project uses a common permissive license, the MIT license.

A license report of all third party packages and their transitive dependencies is generated and
built into the user guide. To regenerate it using
[pip-licenses-cli](https://github.com/stefan6419846/pip-licenses-cli):

```shell
uv run nox -s licenses
```

# AI Agents

AI agentic coding tools are configured in [AGENTS.md](./AGENTS.md). For more details, see
<https://agents.md/>.
