CXX ?= g++
CXX_STANDARD := -std=c++20
WARNINGS := -Wall -Wextra -Wpedantic
OPTIMIZE ?= -O3 -DNDEBUG -march=native
SANITIZE_FLAGS ?= -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all
CPPFLAGS := -Iinclude

BUILD_DIR := build
ARTIFACT_DIR := artifacts
LOG_DIR := $(ARTIFACT_DIR)/logs
ACCEPTANCE_BIN := $(BUILD_DIR)/swq_acceptance
BENCH_BIN := $(BUILD_DIR)/swq_benchmark
ASAN_BIN := $(BUILD_DIR)/swq_acceptance_asan
CHURN_BIN := $(BUILD_DIR)/swq_churn_stress

.PHONY: all test bench asan churn check clean

all: $(ACCEPTANCE_BIN) $(BENCH_BIN) $(CHURN_BIN)

$(BUILD_DIR):
	mkdir -p $@

$(LOG_DIR):
	mkdir -p $@

$(ACCEPTANCE_BIN): src/acceptance.cpp include/swq/stable_weight_queue.hpp | $(BUILD_DIR)
	$(CXX) $(CXX_STANDARD) $(OPTIMIZE) $(WARNINGS) $(CPPFLAGS) $< -o $@

$(BENCH_BIN): src/benchmark.cpp include/swq/stable_weight_queue.hpp | $(BUILD_DIR)
	$(CXX) $(CXX_STANDARD) $(OPTIMIZE) $(WARNINGS) $(CPPFLAGS) $< -o $@

$(ASAN_BIN): src/acceptance.cpp include/swq/stable_weight_queue.hpp | $(BUILD_DIR)
	$(CXX) $(CXX_STANDARD) $(SANITIZE_FLAGS) $(WARNINGS) $(CPPFLAGS) $< -o $@

$(CHURN_BIN): src/churn_stress.cpp include/swq/stable_weight_queue.hpp | $(BUILD_DIR)
	$(CXX) $(CXX_STANDARD) $(OPTIMIZE) $(WARNINGS) $(CPPFLAGS) $< -o $@

test: $(ACCEPTANCE_BIN) $(LOG_DIR)
	./$(ACCEPTANCE_BIN) --json $(ARTIFACT_DIR)/acceptance-report.json > $(LOG_DIR)/acceptance-final.log 2>&1
	@tail -n 14 $(LOG_DIR)/acceptance-final.log

bench: $(BENCH_BIN) $(LOG_DIR)
	@if command -v taskset >/dev/null 2>&1; then \
		taskset -c 0 ./$(BENCH_BIN) --json $(ARTIFACT_DIR)/benchmark-report.json > $(LOG_DIR)/benchmark-final.log 2>&1; \
	else \
		./$(BENCH_BIN) --json $(ARTIFACT_DIR)/benchmark-report.json > $(LOG_DIR)/benchmark-final.log 2>&1; \
	fi
	@cat $(LOG_DIR)/benchmark-final.log

asan: $(ASAN_BIN) $(LOG_DIR)
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
	UBSAN_OPTIONS=print_stacktrace=1 \
	SWQ_ACCEPTANCE_STEPS=40000 \
	./$(ASAN_BIN) --json $(ARTIFACT_DIR)/acceptance-asan.json > $(LOG_DIR)/acceptance-asan.log 2>&1
	@tail -n 14 $(LOG_DIR)/acceptance-asan.log

churn: $(CHURN_BIN) $(LOG_DIR)
	./$(CHURN_BIN) > $(LOG_DIR)/churn-check.log 2>&1
	@tail -n 8 $(LOG_DIR)/churn-check.log

check: test bench asan churn
	python3 scripts/check_reports.py

clean:
	rm -rf $(BUILD_DIR)
