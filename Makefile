.PHONY: install dev test lint fmt typecheck check demo clean

install:        ## Install the package
	pip install -e .

dev:            ## Install with dev + optional dependencies
	pip install -e ".[dev,all]"

test:           ## Run the test suite
	pytest

lint:           ## Lint with ruff
	ruff check .

fmt:            ## Format with ruff
	ruff format .

typecheck:      ## Type-check with mypy
	mypy src

check: lint typecheck test  ## Run all checks (what CI runs)

demo:           ## Run the offline example
	python examples/basic_optimize.py

clean:          ## Remove build/test artifacts
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
