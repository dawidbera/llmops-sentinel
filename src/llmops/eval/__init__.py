"""Offline evaluation engine and CI/CD quality gate package."""

from llmops.eval.metrics import (
    DeepEvalBackend,
    DeterministicEvalBackend,
    EvalBackend,
    EvalScores,
    RagasBackend,
    get_eval_backend,
)
from llmops.eval.runner import (
    evaluate_dataset,
    load_predictions,
    load_thresholds,
    render_markdown_summary,
    write_report_files,
)

__all__ = [
    "DeepEvalBackend",
    "DeterministicEvalBackend",
    "EvalBackend",
    "EvalScores",
    "RagasBackend",
    "evaluate_dataset",
    "get_eval_backend",
    "load_predictions",
    "load_thresholds",
    "render_markdown_summary",
    "write_report_files",
]
