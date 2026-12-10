#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# The evaluation container can use an isolated HOME while PyTorch/pytest are
# installed in the ordinary user site-packages.  The Python runner also has a
# bootstrap, but exporting PYTHONPATH makes direct pytest/module calls work.
if ! python3 -c "import torch" >/dev/null 2>&1; then
  for site in /home/*/.local/lib/python3.12/site-packages \
              "$HOME/.local/lib/python3.12/site-packages"; do
    if [ -d "$site/torch" ]; then
      export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
      break
    fi
  done
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

echo "== environment =="
python3 -V
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

bash "$ROOT/scripts/build_native.sh"
python3 "$ROOT/run_all_tests.py"
