.PHONY: help test acceptance check benchmark compile clean

PYTHON ?= python3

help:
	@echo "Targets:"
	@echo "  make test       Run the unittest suite"
	@echo "  make acceptance Run end-to-end acceptance and throughput gate"
	@echo "  make check      Run tests and acceptance"
	@echo "  make benchmark  Run the 1.5M-transition benchmark"
	@echo "  make compile    Byte-compile package and tests"
	@echo "  make clean      Remove caches and build artifacts"

compile:
	$(PYTHON) -m compileall -q state_transitions tests acceptance.py

test: compile
	$(PYTHON) -m unittest discover -s tests -v

acceptance: compile
	$(PYTHON) acceptance.py

check: test acceptance

benchmark:
	$(PYTHON) benchmarks/bench_throughput.py

clean:
	find . -path ./.git -prune -o -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache *.egg-info build dist
