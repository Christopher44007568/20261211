#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"
mkdir -p artifacts

# The DCGN runtime and acceptance gate use only the Python standard library and
# the built C++ kernel.  The shared evaluation image may keep optional NumPy and
# PyTorch in the real user's site-packages; expose them when the isolated HOME
# does not already enable user-site discovery.
if ! python3 -c 'import numpy' >/dev/null 2>&1; then
  for site_dir in \
    "/home/hj/.local/lib/python3.12/site-packages" \
    "/usr/local/lib/python3.12/dist-packages"; do
    if [ -d "${site_dir}" ]; then
      export PYTHONPATH="${site_dir}${PYTHONPATH:+:${PYTHONPATH}}"
      break
    fi
  done
fi

python3 -m compileall -q dcgn tests acceptance.py tools
python3 -m unittest discover -s tests -v 2>&1 | tee artifacts/unit-tests.log
python3 acceptance.py 2>&1 | tee artifacts/acceptance-run.log

echo "All DCGN checks completed."
