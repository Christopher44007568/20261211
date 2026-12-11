.PHONY: test acceptance bench

test:
	python3 -m unittest discover -s tests -v

acceptance:
	python3 acceptance.py

bench:
	python3 -m group_equal_opportunity.benchmark
