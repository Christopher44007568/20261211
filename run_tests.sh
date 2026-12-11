#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

GO_BIN="${GO:-}"
if [[ -z "${GO_BIN}" ]]; then
  if command -v go >/dev/null 2>&1; then
    GO_BIN="$(command -v go)"
  elif [[ -x /home/hj/.local/bin/go ]]; then
    GO_BIN="/home/hj/.local/bin/go"
  elif [[ -x /home/hj/go/bin/go ]]; then
    GO_BIN="/home/hj/go/bin/go"
  elif [[ -x /usr/local/go/bin/go ]]; then
    GO_BIN="/usr/local/go/bin/go"
  else
    echo "go executable not found" >&2
    exit 127
  fi
fi

unformatted="$(gofmt -l $(find . -name '*.go' -not -path './.git/*' -print))"
if [[ -n "${unformatted}" ]]; then
  echo "The following Go files are not formatted:" >&2
  echo "${unformatted}" >&2
  exit 1
fi

"${GO_BIN}" vet ./...
"${GO_BIN}" test -count=1 ./...
