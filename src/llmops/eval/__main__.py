"""CLI entrypoint for offline LLM evaluation and CI/CD quality gate."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from llmops.dataset import load_golden_dataset
from llmops.eval.metrics import get_eval_backend
from llmops.eval.runner import (
    evaluate_dataset,
    load_predictions,
    load_thresholds,
    render_markdown_summary,
    write_report_files,
)


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for ``python -m llmops.eval``."""
    parser = argparse.ArgumentParser(
        prog="llmops.eval",
        description="Run offline LLMOps evaluation suite and enforce CI/CD quality gates.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to golden benchmark JSONL dataset.",
    )
    parser.add_argument(
        "--thresholds",
        required=True,
        help="Path to YAML evaluation thresholds configuration.",
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help="Optional JSON/JSONL file overriding actual_output, latency_ms, or cost_usd.",
    )
    parser.add_argument(
        "--backend",
        default="deterministic",
        choices=["deterministic", "deepeval", "ragas"],
        help="Evaluation scoring backend (default: deterministic).",
    )
    parser.add_argument(
        "--output-json",
        default="output/eval_report.json",
        help="Destination path for structured JSON evaluation report.",
    )
    parser.add_argument(
        "--output-md",
        default="output/eval_summary.md",
        help="Destination path for Markdown PR summary.",
    )
    parser.add_argument(
        "--commit-sha",
        default=None,
        help="Optional commit SHA override for report metadata.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute evaluation gate CLI and return exit code 0 (PASSED) or 1 (FAILED)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    entries = load_golden_dataset(args.dataset)
    thresholds = load_thresholds(args.thresholds)
    predictions = load_predictions(args.predictions)
    backend = get_eval_backend(args.backend)

    report = evaluate_dataset(
        entries=entries,
        thresholds=thresholds,
        backend=backend,
        predictions=predictions,
        commit_sha=args.commit_sha,
    )
    write_report_files(report, output_json=args.output_json, output_md=args.output_md)
    sys.stdout.write(render_markdown_summary(report))
    return 0 if report.overall_status == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
