# LLMOps, Evaluation & Observability Pipeline

Production-oriented **LLMOps, Evaluation, and Observability Pipeline** treating LLM application quality, latency/cost budgets, and input safety with CI/CD discipline.

## Demo

![LLMOps Sentinel Demo](docs/assets/demo.gif)

> [!NOTE]
> Regenerate the terminal demo with `make demo` (requires [VHS](https://github.com/charmbracelet/vhs)).

## Architecture

### Offline CI/CD Quality Gate

```mermaid
flowchart LR
    PR["Pull Request / Code Change"] --> CI["GitHub Actions Runner"]
    CI --> Loader["Golden Dataset Loader (JSONL)"]
    Loader --> Eval["Evaluation Engine (Deterministic / DeepEval / Ragas)"]
    Eval --> Metrics["Faithfulness, Answer Relevance, Context Precision, Budgets"]
    Metrics -->|Below strict threshold| Fail["Exit 1 & Block PR"]
    Metrics -->|All strict gates pass| Pass["Post Markdown Summary & Approve"]
```

### Online Runtime Guardrails & Observability

```mermaid
flowchart LR
    Req["Client Request"] --> Obs["ObservabilityMiddleware (OTel Span + X-Trace-ID)"]
    Obs --> Guard["GuardrailMiddleware (Injection Filter + PII Redaction)"]
    Guard -->|Injection detected| Block["HTTP 400 guardrail_violation"]
    Guard -->|Sanitized prompt| LLM["@trace_llm Generation"]
    LLM --> Telemetry["OpenTelemetry OTLP / Langfuse Sink (Tokens, Cost USD, Latency)"]
```

## Features

- **Golden Benchmark Dataset:** Schema-validated JSONL benchmark records (`benchmarks/golden_dataset.jsonl`) supporting both `query` and `input_query` formats.
- **Offline Evaluation Engine:** Computes **Faithfulness**, **Answer Relevance**, and **Context Precision** with pluggable backends (`deterministic`, `deepeval`, `ragas`) plus latency (average and P95) and per-query USD cost budgets.
- **CI/CD Quality Gate CLI:** `python -m llmops.eval` loads `config/eval_thresholds.yaml`, writes `output/eval_report.json` and `output/eval_summary.md`, and exits with code `1` when any strict quality metric or budget fails.
- **OpenTelemetry & Langfuse Tracing:** `@trace_llm` decorator and `ObservabilityMiddleware` capture `trace_id`, `span_id`, `session_id`, `user_id`, token usage, estimated USD cost, latency, and payloads.
- **Input Security Guardrails:** Pre-execution `InputGuardrail` and `GuardrailMiddleware` reject prompt/SQL injections and redact emails, phone numbers, SSNs, and Luhn-validated credit card numbers (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, `[REDACTED_SSN]`, `[REDACTED_CREDIT_CARD]`).
- **Automated PR Evaluation Workflow:** `.github/workflows/llmops-eval.yml` runs linting, typechecking, tests, and the evaluation gate on pull requests and posts the Markdown summary comment.

## Quick Start

### 1. Install Dependencies

```bash
make install
```

Optional LLM-as-a-judge frameworks (`deepeval`, `ragas`, `langfuse`):

```bash
.venv/bin/pip install -e ".[dev,eval-frameworks]"
```

### 2. Run Offline Evaluation Gate

```bash
.venv/bin/python -m llmops.eval \
  --dataset benchmarks/golden_dataset.jsonl \
  --thresholds config/eval_thresholds.yaml \
  --output-json output/eval_report.json \
  --output-md output/eval_summary.md
```

### 3. Run Runtime API & Local Jaeger Stack

```bash
docker compose up --build
```

- FastAPI service: `http://localhost:8000` (`GET /health`, `POST /api/v1/generate`)
- Jaeger Trace UI: `http://localhost:16686`

## Configuration (`config/eval_thresholds.yaml`)

| Key | Description | Default |
| --- | --- | ---: |
| `thresholds.faithfulness.min_score` | Minimum groundedness score (`strict: true`) | `0.85` |
| `thresholds.answer_relevance.min_score` | Minimum query/answer alignment (`strict: true`) | `0.80` |
| `thresholds.context_precision.min_score` | Minimum top-rank context precision (`strict: false`) | `0.75` |
| `thresholds.budgets.max_avg_latency_ms` | Maximum mean evaluation latency (ms) | `2500` |
| `thresholds.budgets.max_p95_latency_ms` | Maximum P95 evaluation latency (ms) | `3000` |
| `thresholds.budgets.max_avg_cost_per_query_usd` | Maximum average USD cost per query | `0.015` |

## Verification

```bash
make lint
make typecheck
make test
```
