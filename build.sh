#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CXX="${CXX:-g++}"
BUILD_DIR="${ROOT_DIR}/build"
mkdir -p "${BUILD_DIR}"

CXX_FLAGS=(-std=c++17 -O3 -Wall -Wextra -Wpedantic)

"${CXX}" "${CXX_FLAGS[@]}" -fPIC -shared \
    "${ROOT_DIR}/native/ranking_core.cpp" \
    -o "${BUILD_DIR}/libranking_native.so"

"${CXX}" "${CXX_FLAGS[@]}" \
    "${ROOT_DIR}/native/bench_native.cpp" \
    "${ROOT_DIR}/native/ranking_core.cpp" \
    -o "${BUILD_DIR}/ranking_native_bench"

echo "built ${BUILD_DIR}/libranking_native.so and ${BUILD_DIR}/ranking_native_bench"
