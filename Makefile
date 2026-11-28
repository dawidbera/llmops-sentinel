.PHONY: venv install lint format typecheck test eval demo docker-build clean

VENV := .venv
PYTHON := $(VENV)/bin/python
PYTEST := $(VENV)/bin/pytest
RUFF := $(VENV)/bin/ruff
MYPY := $(VENV)/bin/mypy

venv:
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip

install: venv
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(RUFF) check src tests
	$(RUFF) format --check src tests

format:
	$(RUFF) check --fix src tests
	$(RUFF) format src tests

typecheck:
	$(MYPY) src

test:
	$(PYTEST) -v

eval:
	$(PYTHON) -m llmops.eval --dataset benchmarks/golden_dataset.jsonl --thresholds config/eval_thresholds.yaml --output-json output/eval_report.json --output-md output/eval_summary.md

demo:
	vhs docs/vhs/demo.tape

docker-build:
	docker build -t llmops-pipeline:latest .

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache output/*.json output/*.md
