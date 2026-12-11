.PHONY: build test acceptance check example bench clean

build:
	python3 tools/build_native.py

test:
	python3 -m unittest discover -s tests -v

acceptance:
	python3 acceptance.py

check: test acceptance

example:
	python3 examples/basic_usage.py

bench:
	python3 -m dcgn.benchmark --repeats 7 --json artifacts/benchmark-report.json

clean:
	rm -rf build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
