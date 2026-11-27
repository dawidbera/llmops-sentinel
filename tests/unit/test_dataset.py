"""Unit tests for golden benchmark dataset loading and schema validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmops.dataset import DatasetLoadError, load_golden_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_repo_golden_dataset() -> None:
    """Bundled golden_dataset.jsonl loads cleanly and contains expected schema fields."""
    entries = load_golden_dataset(REPO_ROOT / "benchmarks" / "golden_dataset.jsonl")
    assert len(entries) >= 10
    first = entries[0]
    assert first.id == "eval_case_001"
    assert "remote work" in first.query.lower()
    assert len(first.retrieved_context) >= 1
    assert "hr_policies" in first.tags


def test_load_dataset_normalizes_input_query_alias(tmp_path: Path) -> None:
    """Entries using `input_query` (spec.md §1.1) normalize cleanly to `query`."""
    dataset_file = tmp_path / "alias.jsonl"
    record = {
        "id": "alias_001",
        "input_query": "What is the API timeout?",
        "expected_output": "The API timeout is 30 seconds.",
        "retrieved_context": ["Gateway timeout is configured to 30 seconds."],
        "metadata": {"category": "api"},
    }
    dataset_file.write_text(json.dumps(record) + "\n", encoding="utf-8")

    entries = load_golden_dataset(dataset_file)
    assert len(entries) == 1
    assert entries[0].query == "What is the API timeout?"
    assert entries[0].metadata == {"category": "api"}


def test_load_dataset_missing_file_raises(tmp_path: Path) -> None:
    """Missing file raises DatasetLoadError with clear path context."""
    with pytest.raises(DatasetLoadError, match="not found"):
        load_golden_dataset(tmp_path / "does_not_exist.jsonl")


def test_load_dataset_invalid_json_raises(tmp_path: Path) -> None:
    """Malformed JSON line raises DatasetLoadError mentioning line number."""
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text("{not valid json\n", encoding="utf-8")

    with pytest.raises(DatasetLoadError, match=":1:"):
        load_golden_dataset(bad_file)


def test_load_dataset_empty_file_raises(tmp_path: Path) -> None:
    """Empty JSONL dataset raises DatasetLoadError."""
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n\n", encoding="utf-8")

    with pytest.raises(DatasetLoadError, match="empty"):
        load_golden_dataset(empty_file)
