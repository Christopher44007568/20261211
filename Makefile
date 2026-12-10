PYTHON ?= python3

.PHONY: test acceptance bench example all clean

test:
	$(PYTHON) -m unittest discover -s tests -v

acceptance:
	$(PYTHON) acceptance.py

bench:
	$(PYTHON) -m chunk_f1.cli bench --tokens 1000000 --chunk-size 1024 --repeats 5 --strict --output artifacts/benchmark-report.json

example:
	$(PYTHON) examples/quickstart.py

all: test acceptance bench example

clean:
	rm -rf __pycache__ chunk_f1/__pycache__ tests/__pycache__ .pytest_cache *.egg-info build dist
