#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

make test
python3 acceptance.py
