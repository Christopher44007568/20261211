#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

make lib
python3 acceptance.py
