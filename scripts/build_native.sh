#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/gradient_codec/native"
CC="${CC:-gcc}"
"$CC" -O3 -std=c11 -fPIC -shared -Wall -Wextra \
  -o "$ROOT/gradient_codec/native/libgradient_codec.so" \
  "$ROOT/gradient_codec/native/gradient_codec.c" \
  -lm
echo "Built $ROOT/gradient_codec/native/libgradient_codec.so"
