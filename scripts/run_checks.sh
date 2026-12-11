#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -d /home/hj/.rustup ] && [ -z "${RUSTUP_HOME:-}" ]; then
  export RUSTUP_HOME=/home/hj/.rustup
fi
if [ -d /home/hj/.cargo ] && [ -z "${CARGO_HOME:-}" ]; then
  export CARGO_HOME=/home/hj/.cargo
fi

cargo fmt --all -- --check
cargo test --release --all-targets
python3 acceptance.py
