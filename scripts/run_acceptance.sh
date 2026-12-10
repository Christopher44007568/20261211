#!/usr/bin/env bash
set -u
set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CXX="${CXX:-g++}"
ARTIFACTS="artifacts"
BUILD="build"
mkdir -p "$ARTIFACTS" "$BUILD"

failures=0

fail() {
    echo "ACCEPTANCE FAILED: $*" >&2
    failures=1
}

build_or_fail() {
    local output_log="$1"
    shift
    echo "+ $*"
    if ! "$@" >"$output_log" 2>&1; then
        tail -n 120 "$output_log" >&2 || true
        fail "build/command failed, see $output_log"
        return 1
    fi
}

echo "== 1/7 Build optimized test and benchmark =="
build_or_fail "$ARTIFACTS/build-test.log" \
    "$CXX" -std=c++17 -O2 -Wall -Wextra -Wpedantic -pthread \
    -I"$ROOT/include" tests/test_rope.cpp -o "$BUILD/test_rope" || exit 1

build_or_fail "$ARTIFACTS/build-bench.log" \
    "$CXX" -std=c++17 -O3 -Wall -Wextra -Wpedantic -pthread \
    -I"$ROOT/include" benchmarks/bench_rope.cpp -o "$BUILD/bench_rope" || exit 1

echo "== 2/7 Correctness, boundary, property, reader and concurrency tests =="
if ! "$BUILD/test_rope" >"$ARTIFACTS/test.log" 2>&1; then
    tail -n 160 "$ARTIFACTS/test.log" >&2 || true
    fail "correctness tests failed"
fi
tail -n 12 "$ARTIFACTS/test.log"

echo "== 3/7 Default performance and memory gate (8 MiB, 4 KiB blocks) =="
benchmark_ok=0
for attempt in 1 2 3; do
    if "$BUILD/bench_rope" \
        --warmup 3000 --repeats 20000 \
        --json-out "$ARTIFACTS/benchmark-default.json" \
        >"$ARTIFACTS/benchmark-default.log" 2>&1; then
        if python3 scripts/check_benchmark.py \
            "$ARTIFACTS/benchmark-default.json" | tee "$ARTIFACTS/benchmark-check.txt"; then
            benchmark_ok=1
            break
        fi
    fi
    tail -n 40 "$ARTIFACTS/benchmark-default.log" || true
    echo "Default benchmark gate retry $attempt"
    sleep 1
done

if [[ "$benchmark_ok" -ne 1 ]]; then
    fail "default p99 or memory gate failed after retries"
fi
tail -n 14 "$ARTIFACTS/benchmark-default.log"

echo "== 4/7 Small-block memory profile (1 MiB, 256 B blocks) =="
if "$BUILD/bench_rope" \
    --block-bytes 256 --blocks 4096 \
    --warmup 500 --repeats 5000 \
    --json-out "$ARTIFACTS/benchmark-block256.json" \
    >"$ARTIFACTS/benchmark-block256.log" 2>&1; then
    python3 scripts/check_benchmark.py "$ARTIFACTS/benchmark-block256.json" \
        | tee "$ARTIFACTS/benchmark-block256-check.txt"
else
    tail -n 80 "$ARTIFACTS/benchmark-block256.log" >&2 || true
    fail "256-byte block profile/gate failed"
fi

echo "== 5/7 AddressSanitizer + UndefinedBehaviorSanitizer =="
if build_or_fail "$ARTIFACTS/build-asan.log" \
    "$CXX" -std=c++17 -O1 -g \
    -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Wpedantic -pthread \
    -I"$ROOT/include" tests/test_rope.cpp -o "$BUILD/test_rope_asan"; then
    if ! ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
        UBSAN_OPTIONS=print_stacktrace=1 \
        "$BUILD/test_rope_asan" >"$ARTIFACTS/test-asan.log" 2>&1; then
        tail -n 160 "$ARTIFACTS/test-asan.log" >&2 || true
        fail "ASan/UBSan tests failed"
    fi
    tail -n 8 "$ARTIFACTS/test-asan.log"
fi

echo "== 6/7 ThreadSanitizer =="
tsan_build_log="$ARTIFACTS/build-tsan.log"
tsan_first_build_log="$ARTIFACTS/build-tsan-first.log"
tsan_built=0
if "$CXX" -std=c++17 -O1 -g -fsanitize=thread -fno-omit-frame-pointer \
    -Wall -Wextra -Wpedantic -pthread \
    -I"$ROOT/include" tests/test_rope.cpp \
    -o "$BUILD/test_rope_tsan" >"$tsan_build_log" 2>&1; then
    tsan_built=1
else
    mv "$tsan_build_log" "$tsan_first_build_log"
    # The relocated GCC toolchain in this image can have a broken dynamic
    # libtsan symlink. Link the available runtime explicitly in that case.
    if "$CXX" -std=c++17 -O1 -g -fsanitize=thread -fno-omit-frame-pointer \
        -Wall -Wextra -Wpedantic -pthread \
        -I"$ROOT/include" tests/test_rope.cpp \
        -o "$BUILD/test_rope_tsan" -ltsan >"$tsan_build_log" 2>&1; then
        tsan_built=1
    fi
fi

if [[ "$tsan_built" -ne 1 ]]; then
    tail -n 120 "$tsan_build_log" >&2 || true
    fail "ThreadSanitizer build failed"
else
    tsan_runner=("$BUILD/test_rope_tsan")
    if command -v setarch >/dev/null 2>&1; then
        tsan_runner=(setarch "$(uname -m)" -R env
            TSAN_OPTIONS=halt_on_error=1:history_size=7
            ROPE_TEST_THREADS=16 ROPE_TEST_ITERATIONS=1200
            "$BUILD/test_rope_tsan")
    fi
    if ! "${tsan_runner[@]}" >"$ARTIFACTS/test-tsan.log" 2>&1; then
        tail -n 160 "$ARTIFACTS/test-tsan.log" >&2 || true
        fail "ThreadSanitizer tests failed"
    fi
    tail -n 8 "$ARTIFACTS/test-tsan.log"
fi

echo "== 7/7 Aggregate report =="
python3 scripts/acceptance_report.py
report_status=$?
if [[ "$report_status" -ne 0 ]]; then
    failures=1
fi

if [[ "$failures" -ne 0 ]]; then
    echo "ACCEPTANCE FAILED" >&2
    exit 1
fi

echo "ACCEPTANCE PASSED"
