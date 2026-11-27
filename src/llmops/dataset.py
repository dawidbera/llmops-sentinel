"""Golden benchmark dataset loader and JSONL validation helpers."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from llmops.models import DatasetEntry


class DatasetLoadError(ValueError):
    """Raised when a golden dataset file cannot be read or fails schema validation."""


def load_golden_dataset(path: Path | str) -> list[DatasetEntry]:
    """Load and validate a JSONL golden benchmark dataset.

    Args:
        path: Path to the ``.jsonl`` file containing evaluation records.

    Returns:
        Ordered list of validated ``DatasetEntry`` objects.

    Raises:
        DatasetLoadError: If the file does not exist, is empty, contains invalid JSON,
            or fails ``DatasetEntry`` validation.
    """
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise DatasetLoadError(f"Golden dataset file not found: {dataset_path}")

    entries: list[DatasetEntry] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DatasetLoadError(
                    f"Invalid JSON at {dataset_path}:{line_number}: {exc.msg}"
                ) from exc

            if not isinstance(payload, dict):
                raise DatasetLoadError(
                    f"Expected JSON object at {dataset_path}:{line_number}, "
                    f"got {type(payload).__name__}"
                )

            try:
                entries.append(DatasetEntry.model_validate(payload))
            except ValidationError as exc:
                raise DatasetLoadError(
                    f"Schema validation failed at {dataset_path}:{line_number}: {exc}"
                ) from exc

    if not entries:
        raise DatasetLoadError(f"Golden dataset file is empty: {dataset_path}")

    return entries
