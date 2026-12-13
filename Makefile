# Optional shortcuts. Every target is a thin wrapper around the `tinylm` CLI or
# a script, so nothing here is required: on Windows, use .venv\Scripts\python.
SHELL := /bin/bash
PY ?= .venv/bin/python
BOARD ?= sim
SUITE ?= smoke
MODEL ?= lm-r3-8b-d16-l1

.PHONY: help setup data train quantize export sim bench report test lint fmt clean

help: ## show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

setup: ## create .venv and install the [bench] extra from requirements.lock
	./setup.sh

data: ## regenerate data/generated/{train,val,test,ood}.jsonl
	$(PY) scripts/gen_dataset.py --config config/task.yaml --out data/generated

train: ## train one model of the ladder (MODEL=<id>)
	$(PY) scripts/train.py --model config/models/$(MODEL).yaml

quantize: ## quantize a trained run (MODEL=<id>)
	$(PY) scripts/quantize.py --model config/models/$(MODEL).yaml

export: ## export a quantized model as C headers
	$(PY) scripts/export_c.py --model config/models/$(MODEL).yaml

sim: ## guided run on the virtual device (no board needed)
	$(PY) -m tinylm run --board sim --suite $(SUITE)

bench: ## guided run on real hardware
	$(PY) -m tinylm run --board auto --suite $(SUITE)

report: ## rebuild tables, figures and the latest report from results/raw
	$(PY) scripts/make_report.py --latest

test: ## run the test suite (no board required)
	$(PY) -m pytest

lint: ## ruff check + format check
	$(PY) -m ruff check src scripts tests
	$(PY) -m ruff format --check src scripts tests

fmt: ## apply ruff formatting
	$(PY) -m ruff format src scripts tests

clean: ## remove build outputs (never touches backups/ or results/)
	rm -rf build dist .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
