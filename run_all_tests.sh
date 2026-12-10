#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

TOOLCHAIN_CARGO="/home/hj/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin"
if [[ -x "${TOOLCHAIN_CARGO}/cargo" ]]; then
  export PATH="${TOOLCHAIN_CARGO}:${PATH}"
fi

python3 acceptance.py
