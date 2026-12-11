#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# The feedback image can expose a rustup shim whose isolated HOME has no
# default toolchain.  Prefer an installed stable cargo when the normal PATH
# cannot run cargo.
if ! cargo --version >/dev/null 2>&1; then
    for candidate in \
        "$HOME"/.rustup/toolchains/*/bin/cargo \
        /home/hj/.rustup/toolchains/*/bin/cargo; do
        if [ -x "$candidate" ]; then
            export PATH="$(dirname "$candidate"):$PATH"
            break
        fi
    done
fi

if [ -d /home/hj/.rustup/toolchains ]; then
    export RUSTUP_HOME=/home/hj/.rustup
    export CARGO_HOME=/home/hj/.cargo
fi

cargo fmt --all -- --check
cargo clippy --all-targets --release -- -D warnings
cargo test --release --all-targets
python3 acceptance.py

cargo build --release --bin toml-stream
python3 scripts/differential_fuzz.py --docs 128

cargo build --release --bin toml-stream-bench
./target/release/toml-stream-bench \
    --bytes 100MB \
    --mode records \
    --rounds 5 \
    --chunk-size 65536 \
    --gate 120 \
    --check \
    --report artifacts/benchmark-report.json

echo "ALL CHECKS PASSED"
