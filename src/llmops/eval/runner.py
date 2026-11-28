"""Evaluation runner, threshold gate enforcement, and JSON/Markdown reporting."""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from llmops.eval.metrics import DeterministicEvalBackend, EvalBackend
from llmops.models import (
    BudgetSummary,
    CaseEvalResult,
    DatasetEntry,
    EvalReport,
    EvalThresholdsConfig,
    MetricSummary,
)
from llmops.observability.pricing import estimate_cost_usd, estimate_token_count


def load_thresholds(path: Path | str) -> EvalThresholdsConfig:
    """Load and validate evaluation quality gates from a YAML file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Thresholds config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return EvalThresholdsConfig.model_validate(raw)


def load_predictions(path: Path | str | None) -> dict[str, dict[str, Any]]:
    """Load optional per-case predictions from a JSON object or JSONL file."""
    if path is None:
        return {}
    pred_path = Path(path)
    if not pred_path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {pred_path}")

    raw_text = pred_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return {}

    if pred_path.suffix == ".json" and raw_text.startswith("{"):
        data = json.loads(raw_text)
        if not isinstance(data, dict):
            raise ValueError("JSON predictions file must map entry id to prediction object.")
        return {str(k): dict(v) for k, v in data.items()}

    predictions: dict[str, dict[str, Any]] = {}
    items = json.loads(raw_text) if raw_text.startswith("[") else None
    if items is None:
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    for item in items:
        case_id = str(item["id"])
        predictions[case_id] = dict(item)
    return predictions


def compute_p95(values: list[float]) -> float:
    """Compute nearest-rank 95th percentile for a non-empty list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[index], 4)


def detect_commit_sha() -> str:
    """Resolve current commit SHA from environment or local git repository."""
    env_sha = os.getenv("GITHUB_SHA")
    if env_sha:
        return env_sha[:8]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        sha = result.stdout.strip()
        if sha:
            return sha
    except (subprocess.SubprocessError, OSError):
        pass
    return "local"


def evaluate_dataset(
    entries: list[DatasetEntry],
    thresholds: EvalThresholdsConfig,
    backend: EvalBackend | None = None,
    predictions: dict[str, dict[str, Any]] | None = None,
    commit_sha: str | None = None,
    model_name: str = "gpt-4o-mini",
) -> EvalReport:
    """Evaluate all dataset entries against configured metrics and budget gates."""
    if not entries:
        raise ValueError("Cannot evaluate an empty dataset.")

    active_backend = backend or DeterministicEvalBackend()
    pred_map = predictions or {}
    case_results: list[CaseEvalResult] = []

    for entry in entries:
        override = pred_map.get(entry.id, {})
        actual_output = str(
            override.get("actual_output")
            if override.get("actual_output") is not None
            else (entry.actual_output if entry.actual_output is not None else entry.expected_output)
        )

        started = time.perf_counter()
        scores = active_backend.score_case(entry, actual_output)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        latency_raw = override.get("latency_ms", entry.latency_ms)
        latency_ms = float(latency_raw) if latency_raw is not None else round(elapsed_ms, 4)

        cost_raw = override.get("cost_usd", entry.cost_usd)
        if cost_raw is not None:
            cost_usd = float(cost_raw)
        else:
            context_blob = f"{entry.query} {' '.join(entry.retrieved_context)}"
            prompt_tokens = int(
                override.get(
                    "prompt_tokens",
                    entry.prompt_tokens
                    if entry.prompt_tokens is not None
                    else estimate_token_count(context_blob),
                )
            )
            completion_tokens = int(
                override.get(
                    "completion_tokens",
                    entry.completion_tokens
                    if entry.completion_tokens is not None
                    else estimate_token_count(actual_output),
                )
            )
            cost_usd = estimate_cost_usd(model_name, prompt_tokens, completion_tokens)

        case_results.append(
            CaseEvalResult(
                id=entry.id,
                query=entry.query,
                actual_output=actual_output,
                faithfulness=scores.faithfulness,
                answer_relevance=scores.answer_relevance,
                context_precision=scores.context_precision,
                latency_ms=round(latency_ms, 4),
                cost_usd=round(cost_usd, 8),
            )
        )

    total = len(case_results)
    avg_faithfulness = round(sum(c.faithfulness for c in case_results) / total, 4)
    avg_relevance = round(sum(c.answer_relevance for c in case_results) / total, 4)
    avg_precision = round(sum(c.context_precision for c in case_results) / total, 4)

    gate = thresholds.thresholds
    metrics_summary = {
        "faithfulness": MetricSummary(
            score=avg_faithfulness,
            passed=avg_faithfulness >= gate.faithfulness.min_score,
            threshold=gate.faithfulness.min_score,
            strict=gate.faithfulness.strict,
        ),
        "answer_relevance": MetricSummary(
            score=avg_relevance,
            passed=avg_relevance >= gate.answer_relevance.min_score,
            threshold=gate.answer_relevance.min_score,
            strict=gate.answer_relevance.strict,
        ),
        "context_precision": MetricSummary(
            score=avg_precision,
            passed=avg_precision >= gate.context_precision.min_score,
            threshold=gate.context_precision.min_score,
            strict=gate.context_precision.strict,
        ),
    }

    latencies = [c.latency_ms for c in case_results]
    avg_latency = round(sum(latencies) / total, 4)
    p95_latency = compute_p95(latencies)
    avg_cost = round(sum(c.cost_usd for c in case_results) / total, 8)

    budgets_passed = (
        avg_latency <= gate.budgets.max_avg_latency_ms
        and p95_latency <= gate.budgets.max_p95_latency_ms
        and avg_cost <= gate.budgets.max_avg_cost_per_query_usd
    )
    budgets_summary = BudgetSummary(
        avg_latency_ms=avg_latency,
        p95_latency_ms=p95_latency,
        max_avg_latency_ms=gate.budgets.max_avg_latency_ms,
        max_p95_latency_ms=gate.budgets.max_p95_latency_ms,
        avg_cost_per_query_usd=avg_cost,
        max_avg_cost_per_query_usd=gate.budgets.max_avg_cost_per_query_usd,
        passed=budgets_passed,
    )

    strict_metrics_ok = all(
        summary.passed for summary in metrics_summary.values() if summary.strict
    )
    overall_status = "PASSED" if (strict_metrics_ok and budgets_passed) else "FAILED"

    return EvalReport(
        timestamp=datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        commit_sha=commit_sha or detect_commit_sha(),
        total_test_cases=total,
        metrics=metrics_summary,
        budgets=budgets_summary,
        overall_status=overall_status,
        cases=case_results,
    )


def render_markdown_summary(report: EvalReport) -> str:
    """Format an ``EvalReport`` as a GitHub-flavored Markdown summary table."""
    lines = [
        "## LLMOps Evaluation Report",
        "",
        f"- **Overall Status:** `{report.overall_status}`",
        f"- **Commit:** `{report.commit_sha}`",
        f"- **Test Cases:** {report.total_test_cases}",
        f"- **Timestamp:** `{report.timestamp}`",
        "",
        "### Quality Metrics",
        "",
        "| Metric | Score | Threshold | Strict | Status |",
        "| --- | ---: | ---: | :---: | :---: |",
    ]
    for name, metric in report.metrics.items():
        status_icon = "✅ PASS" if metric.passed else "❌ FAIL"
        strict_label = "yes" if metric.strict else "no (advisory)"
        lines.append(
            f"| `{name}` | {metric.score:.4f} | >= {metric.threshold:.2f} | "
            f"{strict_label} | {status_icon} |"
        )

    b = report.budgets
    avg_lat_status = "✅" if b.avg_latency_ms <= b.max_avg_latency_ms else "❌"
    p95_lat_status = "✅" if b.p95_latency_ms <= b.max_p95_latency_ms else "❌"
    cost_status = "✅" if b.avg_cost_per_query_usd <= b.max_avg_cost_per_query_usd else "❌"

    lines.extend(
        [
            "",
            "### Latency & Cost Budgets",
            "",
            "| Budget | Measured | Limit | Status |",
            "| --- | ---: | ---: | :---: |",
            f"| Avg Latency (ms) | {b.avg_latency_ms:.2f} | <= {b.max_avg_latency_ms:.2f} | "
            f"{avg_lat_status} |",
            f"| P95 Latency (ms) | {b.p95_latency_ms:.2f} | <= {b.max_p95_latency_ms:.2f} | "
            f"{p95_lat_status} |",
            f"| Avg Cost / Query (USD) | ${b.avg_cost_per_query_usd:.6f} | "
            f"<= ${b.max_avg_cost_per_query_usd:.4f} | {cost_status} |",
        ]
    )
    return "\n".join(lines) + "\n"


def write_report_files(
    report: EvalReport,
    output_json: Path | str,
    output_md: Path | str | None = None,
) -> None:
    """Persist structured JSON report and optional Markdown summary to disk."""
    json_path = Path(output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if output_md is not None:
        md_path = Path(output_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown_summary(report), encoding="utf-8")
