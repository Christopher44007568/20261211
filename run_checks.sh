#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
mkdir -p artifacts

# The differential oracle optionally uses mpmath from the shared user site.
# The production package itself remains standard-library only.
if ! python3 -c 'import mpmath' >/dev/null 2>&1; then
  USER_SITE="/home/hj/.local/lib/python3.12/site-packages"
  if [[ -d "$USER_SITE/mpmath" ]]; then
    export PYTHONPATH="$USER_SITE${PYTHONPATH:+:$PYTHONPATH}"
  fi
fi

python3 -m compileall -q bayes_factor tests acceptance.py
python3 -m unittest discover -s tests -p 'test_*.py'
python3 acceptance.py 2>&1 | tee artifacts/acceptance-run.log
