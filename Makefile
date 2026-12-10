.PHONY: native test acceptance quick clean

native:
	python3 scripts/build_native.py

test: native
	python3 -m unittest discover -s tests -v

acceptance: native
	python3 acceptance.py --profile full --output artifacts/acceptance-report.json

quick: native
	python3 acceptance.py --profile quick --output artifacts/acceptance-quick.json

clean:
	rm -f stringdict/libstringdict.so
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
