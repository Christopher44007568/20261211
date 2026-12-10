#include "ranking_core.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

double now_seconds() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

int main(int argc, char **argv) {
    int64_t candidates = 1'000'000;
    int users = 20'000;
    int rounds = 3;
    const char *output_path = nullptr;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--candidates" && i + 1 < argc) {
            candidates = std::stoll(argv[++i]);
        } else if (arg == "--users" && i + 1 < argc) {
            users = std::stoi(argv[++i]);
        } else if (arg == "--rounds" && i + 1 < argc) {
            rounds = std::stoi(argv[++i]);
        } else if (arg == "--output" && i + 1 < argc) {
            output_path = argv[++i];
        } else if (arg == "--help") {
            std::printf("usage: ranking_native_bench [--candidates N] [--users U] [--rounds R] [--output PATH]\n");
            return 0;
        }
    }

    const int per_user = static_cast<int>(candidates / users);
    std::vector<RankingRecordC> records;
    records.reserve(static_cast<size_t>(candidates));
    std::mt19937_64 rng(20261211ULL);
    std::uniform_real_distribution<double> score_distribution(0.0, 10.0);
    std::uniform_real_distribution<double> roll_distribution(0.0, 1.0);

    for (int user = 0; user < users; ++user) {
        for (int candidate = 0; candidate < per_user; ++candidate) {
            double roll = roll_distribution(rng);
            double relevance = 0.0;
            uint8_t has_relevance = 1;
            if (roll < 0.18) {
                relevance = 1.0;
            } else if (roll < 0.27) {
                relevance = 2.0;
            } else if (roll < 0.42) {
                has_relevance = 0;
            } else {
                relevance = 0.0;
            }
            RankingRecordC record{};
            record.user_kind = 0;
            record.user_num = user;
            record.candidate_kind = 0;
            record.candidate_num = candidate;
            record.score = std::round(score_distribution(rng) * 4.0) / 4.0;
            record.relevance = relevance;
            record.has_relevance = has_relevance;
            records.push_back(record);
        }
    }
    std::shuffle(records.begin(), records.end(), rng);

    std::vector<double> end_to_end_rates;
    std::vector<double> update_rates;
    std::vector<double> finalize_seconds;
    char *last_json = nullptr;

    // Warm up allocators, caches and CPU frequency before measured rounds.
    {
        RankingEngine *warmup = ranking_engine_new(-1, 0, 0, 0);
        ranking_engine_update(warmup, records.data(), static_cast<int64_t>(records.size()));
        char *warmup_json = ranking_engine_finalize_json(warmup, 0);
        ranking_free_string(warmup_json);
        ranking_engine_free(warmup);
    }

    for (int round = 0; round < rounds; ++round) {
        RankingEngine *engine = ranking_engine_new(-1, 0, 0, 0);
        double start = now_seconds();
        int64_t updated = ranking_engine_update(engine, records.data(),
                                               static_cast<int64_t>(records.size()));
        double after_update = now_seconds();
        char *json = ranking_engine_finalize_json(engine, 0);
        double after_finalize = now_seconds();

        double update_seconds = after_update - start;
        double finalize_time = after_finalize - after_update;
        double total_seconds = after_finalize - start;
        update_rates.push_back(static_cast<double>(updated) / update_seconds);
        end_to_end_rates.push_back(static_cast<double>(records.size()) / total_seconds);
        finalize_seconds.push_back(finalize_time);

        if (round + 1 == rounds) {
            last_json = json;
        } else {
            ranking_free_string(json);
        }
        ranking_engine_free(engine);
    }

    std::sort(end_to_end_rates.begin(), end_to_end_rates.end());
    std::sort(update_rates.begin(), update_rates.end());
    double median_end_to_end = end_to_end_rates[end_to_end_rates.size() / 2];
    double median_update = update_rates[update_rates.size() / 2];

    std::FILE *output = stdout;
    if (output_path != nullptr) {
        output = std::fopen(output_path, "w");
        if (output == nullptr) {
            std::perror("fopen");
            return 1;
        }
    }

    std::fprintf(output,
                 "{\n"
                 "  \"tool\": \"ranking_native_bench\",\n"
                 "  \"candidates\": %lld,\n"
                 "  \"users\": %d,\n"
                 "  \"rounds\": %d,\n"
                 "  \"median_end_to_end_per_second\": %.3f,\n"
                 "  \"median_update_per_second\": %.3f,\n"
                 "  \"end_to_end_rates\": [",
                 static_cast<long long>(candidates), users, rounds,
                 median_end_to_end, median_update);
    for (size_t i = 0; i < end_to_end_rates.size(); ++i) {
        std::fprintf(output, "%s%.3f", i ? ", " : "", end_to_end_rates[i]);
    }
    std::fprintf(output, "],\n  \"update_rates\": [");
    for (size_t i = 0; i < update_rates.size(); ++i) {
        std::fprintf(output, "%s%.3f", i ? ", " : "", update_rates[i]);
    }
    std::fprintf(output,
                 "],\n  \"finalize_seconds\": [");
    for (size_t i = 0; i < finalize_seconds.size(); ++i) {
        std::fprintf(output, "%s%.6f", i ? ", " : "", finalize_seconds[i]);
    }
    std::fprintf(output,
                 "],\n  \"passed\": %s,\n"
                 "  \"json_bytes\": %zu\n"
                 "}\n",
                 median_end_to_end >= 1'000'000.0 ? "true" : "false",
                 last_json ? std::strlen(last_json) : 0);

    if (output != stdout) {
        std::fclose(output);
    }
    ranking_free_string(last_json);
    return median_end_to_end >= 1'000'000.0 ? 0 : 3;
}
