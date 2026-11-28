"""Integration tests for CLI evaluation runner and CI/CD quality gates."""

from __future__ import annotations

import json
from pathlib import Path

from llmops.dataset import load_golden_dataset
from llmops.eval.__main__ import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = REPO_ROOT / "benchmarks" / "golden_dataset.jsonl"
THRESHOLDS_PATH = REPO_ROOT / "config" / "eval_thresholds.yaml"


def test_eval_cli_passes_on_golden_dataset(tmp_path: Path) -> None:
    """CLI exits 0 and emits valid JSON report and Markdown summary on golden baseline."""
    out_json = tmp_path / "eval_report.json"
    out_md = tmp_path / "eval_summary.md"

    exit_code = cli_main(
        [
            "--dataset",
            str(DATASET_PATH),
            "--thresholds",
            str(THRESHOLDS_PATH),
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
            "--commit-sha",
            "abc1234",
        ]
    )

    assert exit_code == 0
    assert out_json.is_file()
    assert out_md.is_file()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["commit_sha"] == "abc1234"
    assert report["overall_status"] == "PASSED"
    assert report["total_test_cases"] >= 10
    assert report["metrics"]["faithfulness"]["passed"] is True
    assert report["metrics"]["answer_relevance"]["passed"] is True
    assert report["budgets"]["passed"] is True

    md_text = out_md.read_text(encoding="utf-8")
    assert "LLMOps Evaluation Report" in md_text
    assert "PASSED" in md_text


def test_eval_cli_fails_on_flawed_mock_outputs(tmp_path: Path) -> None:
    """Intentionally flawed outputs trigger strict threshold failure (exit code 1)."""
    entries = load_golden_dataset(DATASET_PATH)
    flawed_predictions = {
        entry.id: {
            "actual_output": "Completely unrelated hallucinated claim about dolphins and $99999.",
            "latency_ms": 50.0,
        }
        for entry in entries
    }
    pred_file = tmp_path / "flawed_predictions.json"
    pred_file.write_text(json.dumps(flawed_predictions), encoding="utf-8")

    out_json = tmp_path / "failed_report.json"
    out_md = tmp_path / "failed_summary.md"

    exit_code = cli_main(
        [
            "--dataset",
            str(DATASET_PATH),
            "--thresholds",
            str(THRESHOLDS_PATH),
            "--predictions",
            str(pred_file),
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )

    assert exit_code == 1
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["overall_status"] == "FAILED"
    assert report["metrics"]["faithfulness"]["passed"] is False
    assert report["metrics"]["answer_relevance"]["passed"] is False


def test_eval_cli_fails_when_latency_or_cost_budget_exceeded(tmp_path: Path) -> None:
    """Budget breach (latency > max_avg_latency_ms) fails the CI quality gate."""
    entries = load_golden_dataset(DATASET_PATH)
    slow_predictions = {
        entry.id: {
            "actual_output": entry.expected_output,
            "latency_ms": 4200.0,
            "cost_usd": 0.05,
        }
        for entry in entries
    }
    pred_file = tmp_path / "slow_predictions.json"
    pred_file.write_text(json.dumps(slow_predictions), encoding="utf-8")

    out_json = tmp_path / "budget_fail.json"
    exit_code = cli_main(
        [
            "--dataset",
            str(DATASET_PATH),
            "--thresholds",
            str(THRESHOLDS_PATH),
            "--predictions",
            str(pred_file),
            "--output-json",
            str(out_json),
        ]
    )

    assert exit_code == 1
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["budgets"]["passed"] is False
    assert report["overall_status"] == "FAILED"
