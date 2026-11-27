"""Core Pydantic data models for dataset loading, evaluation, guardrails, and tracing."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class DatasetEntry(BaseModel):
    """Single golden benchmark evaluation record.

    Supports both ``query`` (spec.md §2.2) and ``input_query`` (spec.md §1.1)
    field names, normalizing into ``query``.
    """

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    expected_output: str = Field(min_length=1)
    retrieved_context: list[str] = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    actual_output: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_query_alias(cls, data: Any) -> Any:
        """Accept ``input_query`` as an alias for ``query`` when loading JSONL records."""
        if isinstance(data, dict) and "query" not in data and "input_query" in data:
            normalized = dict(data)
            normalized["query"] = normalized.pop("input_query")
            return normalized
        return data


class MetricThreshold(BaseModel):
    """Minimum score and strictness gate for a single evaluation metric."""

    min_score: float = Field(ge=0.0, le=1.0)
    strict: bool = True


class BudgetsConfig(BaseModel):
    """Latency and token cost budget limits for offline evaluation runs."""

    max_avg_latency_ms: float = Field(default=2500.0, gt=0.0)
    max_p95_latency_ms: float = Field(default=3000.0, gt=0.0)
    max_avg_cost_per_query_usd: float = Field(default=0.015, ge=0.0)


class ThresholdsSection(BaseModel):
    """Threshold definitions matching ``config/eval_thresholds.yaml``."""

    faithfulness: MetricThreshold
    answer_relevance: MetricThreshold
    context_precision: MetricThreshold
    budgets: BudgetsConfig = Field(default_factory=BudgetsConfig)


class EvalThresholdsConfig(BaseModel):
    """Root configuration model loaded from YAML thresholds file."""

    thresholds: ThresholdsSection


class MetricSummary(BaseModel):
    """Aggregated score and pass/fail status for a single metric."""

    score: float
    passed: bool
    threshold: float
    strict: bool = True


class BudgetSummary(BaseModel):
    """Aggregated latency and cost metrics compared against configured budgets."""

    avg_latency_ms: float
    p95_latency_ms: float
    max_avg_latency_ms: float
    max_p95_latency_ms: float
    avg_cost_per_query_usd: float
    max_avg_cost_per_query_usd: float
    passed: bool


class CaseEvalResult(BaseModel):
    """Per-case evaluation scores and runtime telemetry."""

    id: str
    query: str
    actual_output: str
    faithfulness: float
    answer_relevance: float
    context_precision: float
    latency_ms: float
    cost_usd: float


class EvalReport(BaseModel):
    """Structured evaluation report serialized to ``output/eval_report.json``."""

    timestamp: str
    commit_sha: str
    total_test_cases: int
    metrics: dict[str, MetricSummary]
    budgets: BudgetSummary
    overall_status: Literal["PASSED", "FAILED"]
    cases: list[CaseEvalResult] = Field(default_factory=list)


class GuardrailResult(BaseModel):
    """Result produced by the input security and PII anonymization guardrails."""

    allowed: bool
    sanitized_text: str
    rejection_reasons: list[str] = Field(default_factory=list)
    redactions: dict[str, int] = Field(default_factory=dict)


class TraceMetadata(BaseModel):
    """Structured telemetry record captured per traced LLM invocation."""

    trace_id: str
    span_id: str
    name: str
    model: str
    session_id: str | None = None
    user_id: str | None = None
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    input_payload: str
    output_payload: str
