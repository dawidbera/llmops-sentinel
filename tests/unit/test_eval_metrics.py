"""Unit tests for evaluation metrics and pluggable backend adapters."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from llmops.eval.metrics import DeterministicEvalBackend, get_eval_backend
from llmops.models import DatasetEntry


def _sample_entry() -> DatasetEntry:
    return DatasetEntry(
        id="case_1",
        query="What is the company policy on remote work equipment reimbursement?",
        expected_output=(
            "The company reimburses up to $500 for home office equipment "
            "upon submission of receipts within 30 days."
        ),
        retrieved_context=[
            "Employees are eligible for a one-time home office allowance of $500. "
            "Receipts must be filed in the portal within 30 days of purchase.",
            "Annual performance reviews occur every January.",
        ],
    )


def test_deterministic_backend_scores_grounded_output_high() -> None:
    """Grounded, relevant answer with top-ranked context passes all thresholds."""
    backend = DeterministicEvalBackend()
    entry = _sample_entry()
    scores = backend.score_case(entry, entry.expected_output)

    assert scores.faithfulness >= 0.85
    assert scores.answer_relevance >= 0.80
    assert scores.context_precision >= 0.75


def test_deterministic_backend_penalizes_hallucination_and_offtopic() -> None:
    """Fabricated numbers and unrelated claims drop faithfulness and relevance sharply."""
    backend = DeterministicEvalBackend()
    entry = _sample_entry()
    hallucinated = "The company pays $9999 for luxury cruises and helicopters with no receipts."
    scores = backend.score_case(entry, hallucinated)

    assert scores.faithfulness < 0.50
    assert scores.answer_relevance < 0.35


def test_deterministic_context_precision_penalizes_noise_ranked_first() -> None:
    """Putting irrelevant chunks ahead of the relevant chunk lowers context precision."""
    backend = DeterministicEvalBackend()
    entry = DatasetEntry(
        id="case_rank",
        query="What is the API timeout?",
        expected_output="The API timeout is 30 seconds.",
        retrieved_context=[
            "Cafeteria lunch starts at noon every Tuesday.",
            "Parking permits are renewed annually.",
            "Gateway configuration specifies a 30-second hard timeout for API requests.",
        ],
    )
    scores = backend.score_case(entry, entry.expected_output)
    assert scores.context_precision < 0.50


def test_get_eval_backend_unknown_raises() -> None:
    """Requesting an unknown backend raises ValueError."""
    with pytest.raises(ValueError, match="Unsupported evaluation backend"):
        get_eval_backend("unknown-backend")


def test_deepeval_backend_adapter_with_fake_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """DeepEvalBackend delegates cleanly when deepeval modules are available."""

    class _FakeMetric:
        def __init__(self, model: str) -> None:
            self.model = model
            self.score = 0.92

        def measure(self, _case: object) -> None:
            return None

    fake_metrics = SimpleNamespace(
        FaithfulnessMetric=_FakeMetric,
        AnswerRelevancyMetric=_FakeMetric,
        ContextualPrecisionMetric=_FakeMetric,
    )
    fake_test_case = SimpleNamespace(LLMTestCase=lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setitem(sys.modules, "deepeval.metrics", fake_metrics)
    monkeypatch.setitem(sys.modules, "deepeval.test_case", fake_test_case)

    backend = get_eval_backend("deepeval")
    entry = _sample_entry()
    scores = backend.score_case(entry, entry.expected_output)
    assert scores.faithfulness == pytest.approx(0.92)
    assert scores.answer_relevance == pytest.approx(0.92)
    assert scores.context_precision == pytest.approx(0.92)
