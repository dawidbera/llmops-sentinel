"""Evaluation metric backends (Deterministic, DeepEval, and Ragas adapters)."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from typing import Any, Protocol

from llmops.models import DatasetEntry

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "per",
        "that",
        "the",
        "to",
        "what",
        "when",
        "which",
        "with",
        "within",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMBER_RE = re.compile(r"\$?\d+(?:[.,]\d+)?%?")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class EvalScores:
    """Computed quality scores for a single evaluation test case."""

    faithfulness: float
    answer_relevance: float
    context_precision: float


class EvalBackend(Protocol):
    """Protocol implemented by all evaluation metric backends."""

    name: str

    def score_case(self, entry: DatasetEntry, actual_output: str) -> EvalScores:
        """Compute quality metrics for ``entry`` given ``actual_output``."""
        ...


def _stem_token(token: str) -> str:
    """Apply lightweight suffix stripping for deterministic morphological matching."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix in ("ings", "ment", "tion", "ing", "ies", "es", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            return f"{stem}y" if suffix == "ies" else stem
    return token


def _content_tokens(text: str) -> set[str]:
    """Extract normalized, lightly stemmed non-stopword alphanumeric tokens."""
    return {
        _stem_token(token)
        for token in _TOKEN_RE.findall(text.lower())
        if token not in _STOPWORDS and len(token) > 1
    }


def _extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric literals (ignoring currency symbols) from text."""
    return {match.lstrip("$").rstrip("%").replace(",", "") for match in _NUMBER_RE.findall(text)}


class DeterministicEvalBackend:
    """Fast, offline deterministic metric engine for CI and regression tests.

    Computes Faithfulness, Answer Relevance, and Context Precision without
    calling external LLM APIs, while preserving strong discrimination against
    hallucinations, off-topic answers, and poorly ranked retrieval chunks.
    """

    name = "deterministic"

    def score_case(self, entry: DatasetEntry, actual_output: str) -> EvalScores:
        """Compute deterministic scores in ``[0.0, 1.0]`` for a test case."""
        faithfulness = self._score_faithfulness(actual_output, entry.retrieved_context)
        relevance = self._score_answer_relevance(
            query=entry.query,
            expected_output=entry.expected_output,
            actual_output=actual_output,
        )
        precision = self._score_context_precision(
            query=entry.query,
            expected_output=entry.expected_output,
            contexts=entry.retrieved_context,
        )
        return EvalScores(
            faithfulness=round(faithfulness, 4),
            answer_relevance=round(relevance, 4),
            context_precision=round(precision, 4),
        )

    @staticmethod
    def _score_faithfulness(actual_output: str, contexts: list[str]) -> float:
        """Measure ratio of claims/tokens in ``actual_output`` grounded in ``contexts``."""
        if not actual_output.strip() or not contexts:
            return 0.0

        joined_context = " ".join(contexts)
        context_tokens = _content_tokens(joined_context)
        context_numbers = _extract_numbers(joined_context)
        if not context_tokens:
            return 0.0

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(actual_output) if s.strip()]
        if not sentences:
            return 0.0

        supported = 0.0
        for sentence in sentences:
            sent_tokens = _content_tokens(sentence)
            sent_numbers = _extract_numbers(sentence)
            if not sent_tokens and not sent_numbers:
                continue
            numbers_ok = sent_numbers.issubset(context_numbers)
            overlap_ratio = len(sent_tokens & context_tokens) / max(1, len(sent_tokens))
            if not numbers_ok:
                continue
            if overlap_ratio >= 0.40:
                bonus = min(1.0, (overlap_ratio - 0.40) / 0.35)
                supported += 0.85 + 0.15 * bonus
            elif overlap_ratio >= 0.25:
                supported += overlap_ratio

        return max(0.0, min(1.0, supported / len(sentences)))

    @staticmethod
    def _score_answer_relevance(query: str, expected_output: str, actual_output: str) -> float:
        """Measure semantic/lexical alignment of ``actual_output`` with query & ground truth."""
        if not actual_output.strip():
            return 0.0

        actual_tokens = _content_tokens(actual_output)
        expected_tokens = _content_tokens(expected_output)
        query_tokens = _content_tokens(query)
        if not actual_tokens:
            return 0.0

        # F1 overlap with expected ground-truth output
        if expected_tokens:
            tp = len(actual_tokens & expected_tokens)
            precision = tp / len(actual_tokens)
            recall = tp / len(expected_tokens)
            f1_expected = (
                (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
            )
        else:
            f1_expected = 0.0

        # Query topic coverage
        query_coverage = (
            len(actual_tokens & query_tokens) / len(query_tokens) if query_tokens else 1.0
        )

        # Penalize unsupported numbers when expected_output carries concrete numbers
        expected_nums = _extract_numbers(expected_output)
        actual_nums = _extract_numbers(actual_output)
        number_match = 1.0
        if expected_nums:
            number_match = len(expected_nums & actual_nums) / len(expected_nums)

        score = 0.65 * f1_expected + 0.20 * query_coverage + 0.15 * number_match
        return max(0.0, min(1.0, score))

    @staticmethod
    def _score_context_precision(query: str, expected_output: str, contexts: list[str]) -> float:
        """Compute rank-weighted Precision@K over retrieved context chunks."""
        if not contexts:
            return 0.0

        reference_tokens = _content_tokens(query) | _content_tokens(expected_output)
        expected_tokens = _content_tokens(expected_output)
        if not reference_tokens:
            return 0.0

        relevant_flags: list[int] = []
        for chunk in contexts:
            chunk_tokens = _content_tokens(chunk)
            if not chunk_tokens:
                relevant_flags.append(0)
                continue
            expected_recall = (
                len(chunk_tokens & expected_tokens) / len(expected_tokens)
                if expected_tokens
                else 0.0
            )
            ref_overlap = len(chunk_tokens & reference_tokens) / max(1, len(reference_tokens))
            relevant_flags.append(1 if (expected_recall >= 0.35 or ref_overlap >= 0.30) else 0)

        total_relevant = sum(relevant_flags)
        if total_relevant == 0:
            return 0.0

        weighted_precision = 0.0
        running_relevant = 0
        for rank, is_relevant in enumerate(relevant_flags, start=1):
            if is_relevant:
                running_relevant += 1
                weighted_precision += running_relevant / rank

        return max(0.0, min(1.0, weighted_precision / total_relevant))


class DeepEvalBackend:
    """Adapter wrapping DeepEval Faithfulness, AnswerRelevancy, and ContextualPrecision metrics."""

    name = "deepeval"

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        try:
            self._metrics_mod: Any = importlib.import_module("deepeval.metrics")
            self._test_case_mod: Any = importlib.import_module("deepeval.test_case")
        except ImportError as exc:
            raise RuntimeError(
                "DeepEval is not installed. Install optional dependencies with "
                "`pip install -e '.[eval-frameworks]'`."
            ) from exc

    def score_case(self, entry: DatasetEntry, actual_output: str) -> EvalScores:
        """Evaluate a test case using DeepEval LLM-as-a-judge metrics."""
        test_case = self._test_case_mod.LLMTestCase(
            input=entry.query,
            actual_output=actual_output,
            expected_output=entry.expected_output,
            retrieval_context=entry.retrieved_context,
        )
        faithfulness = self._metrics_mod.FaithfulnessMetric(model=self.model)
        relevance = self._metrics_mod.AnswerRelevancyMetric(model=self.model)
        precision = self._metrics_mod.ContextualPrecisionMetric(model=self.model)

        faithfulness.measure(test_case)
        relevance.measure(test_case)
        precision.measure(test_case)

        return EvalScores(
            faithfulness=float(faithfulness.score or 0.0),
            answer_relevance=float(relevance.score or 0.0),
            context_precision=float(precision.score or 0.0),
        )


class RagasBackend:
    """Adapter wrapping Ragas evaluation metrics."""

    name = "ragas"

    def __init__(self) -> None:
        try:
            self._ragas_mod: Any = importlib.import_module("ragas")
            self._metrics_mod: Any = importlib.import_module("ragas.metrics")
            self._datasets_mod: Any = importlib.import_module("datasets")
        except ImportError as exc:
            raise RuntimeError(
                "Ragas is not installed. Install optional dependencies with "
                "`pip install -e '.[eval-frameworks]'`."
            ) from exc

    def score_case(self, entry: DatasetEntry, actual_output: str) -> EvalScores:
        """Evaluate a test case using Ragas single-row Dataset evaluation."""
        dataset = self._datasets_mod.Dataset.from_dict(
            {
                "question": [entry.query],
                "answer": [actual_output],
                "contexts": [entry.retrieved_context],
                "ground_truth": [entry.expected_output],
            }
        )
        result = self._ragas_mod.evaluate(
            dataset=dataset,
            metrics=[
                self._metrics_mod.faithfulness,
                self._metrics_mod.answer_relevancy,
                self._metrics_mod.context_precision,
            ],
        )
        scores = dict(result)
        return EvalScores(
            faithfulness=float(scores.get("faithfulness", 0.0)),
            answer_relevance=float(scores.get("answer_relevancy", 0.0)),
            context_precision=float(scores.get("context_precision", 0.0)),
        )


def get_eval_backend(name: str = "deterministic") -> EvalBackend:
    """Factory returning the configured evaluation backend by name."""
    normalized = name.strip().lower()
    if normalized == "deterministic":
        return DeterministicEvalBackend()
    if normalized == "deepeval":
        return DeepEvalBackend()
    if normalized == "ragas":
        return RagasBackend()
    raise ValueError(
        f"Unsupported evaluation backend '{name}'. Choose from: deterministic, deepeval, ragas."
    )
