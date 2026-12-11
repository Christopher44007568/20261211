#!/usr/bin/env bash
set -euo pipefail
python3 -m unittest discover -s tests -v
python3 acceptance.py
python3 -m group_equal_opportunity.benchmark
