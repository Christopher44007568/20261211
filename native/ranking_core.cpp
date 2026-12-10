#include "ranking_core.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct Id {
    int kind = 0;
    int64_t number = 0;
    std::string text;

    bool operator==(const Id &other) const {
        return kind == other.kind && number == other.number && text == other.text;
    }
};

struct IdHash {
    size_t operator()(const Id &id) const noexcept {
        uint64_t hash = 0x9e3779b97f4a7c15ULL;
        hash ^= static_cast<uint64_t>(std::hash<int>{}(id.kind)) + 0x9e3779b97f4a7c15ULL
                + (hash << 6) + (hash >> 2);
        hash ^= static_cast<uint64_t>(std::hash<int64_t>{}(id.number)) + 0x9e3779b97f4a7c15ULL
                + (hash << 6) + (hash >> 2);
        hash ^= static_cast<uint64_t>(std::hash<std::string>{}(id.text))
                + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
        return static_cast<size_t>(hash);
    }
};

struct Candidate {
    double score = 0.0;
    double relevance = 0.0;
    bool has_relevance = false;
    uint64_t occurrences = 1;
};

struct UserState {
    std::unordered_map<Id, Candidate, IdHash> candidates;
    uint64_t observations = 0;
};

struct EngineState {
    int k;
    int gain_policy;       // 0 exponential, 1 linear
    int empty_user_policy; // 0 include_zero, 1 exclude
    int duplicate_conflict;
    std::unordered_map<Id, UserState, IdHash> users;
};

Id make_id(int kind, int64_t number, const char *bytes, int32_t length) {
    Id id;
    id.kind = kind;
    id.number = number;
    if (kind != 0 && bytes != nullptr && length > 0) {
        id.text.assign(bytes, static_cast<size_t>(length));
    }
    return id;
}

int compare_ids(const Id &left, const Id &right) {
    if (left.kind != right.kind) {
        return left.kind < right.kind ? -1 : 1;
    }
    if (left.kind == 0) {
        if (left.number != right.number) {
            return left.number < right.number ? -1 : 1;
        }
        return 0;
    }
    return left.text.compare(right.text);
}

std::string json_escape(const std::string &value) {
    std::string result;
    result.reserve(value.size() + 8);
    for (unsigned char ch : value) {
        switch (ch) {
            case '"': result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\b': result += "\\b"; break;
            case '\f': result += "\\f"; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default:
                if (ch < 0x20) {
                    char buffer[7];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", ch);
                    result += buffer;
                } else {
                    result.push_back(static_cast<char>(ch));
                }
        }
    }
    return result;
}

std::string json_id(const Id &id) {
    if (id.kind == 0) {
        return std::to_string(id.number);
    }
    return "\"" + json_escape(id.text) + "\"";
}

std::string json_number(double value) {
    if (!std::isfinite(value)) {
        return "null";
    }
    std::ostringstream stream;
    stream << std::setprecision(17) << value;
    return stream.str();
}

double gain_value(const Candidate &candidate, int gain_policy) {
    if (!candidate.has_relevance) {
        return 0.0;
    }
    if (gain_policy == 1) {
        return candidate.relevance;
    }
    return std::exp2(candidate.relevance) - 1.0;
}

struct RankedEntry {
    Id id;
    Candidate candidate;
    double gain;
};

std::string metric_json(const Id &user_id, const UserState &user, const EngineState &config,
                       bool include_ranking) {
    std::vector<RankedEntry> entries;
    entries.reserve(user.candidates.size());
    uint64_t occurrence_total = 0;
    uint64_t labeled_count = 0;
    uint64_t positive_count = 0;

    for (const auto &[candidate_id, candidate] : user.candidates) {
        entries.push_back(RankedEntry{candidate_id, candidate, gain_value(candidate, config.gain_policy)});
        occurrence_total += candidate.occurrences;
        if (candidate.has_relevance) {
            ++labeled_count;
            if (candidate.relevance > 0.0) {
                ++positive_count;
            }
        }
    }

    std::sort(entries.begin(), entries.end(), [](const RankedEntry &left, const RankedEntry &right) {
        if (left.candidate.score != right.candidate.score) {
            return left.candidate.score > right.candidate.score;
        }
        return compare_ids(left.id, right.id) < 0;
    });

    const size_t unique_count = entries.size();
    const uint64_t duplicate_count = occurrence_total - unique_count;
    std::string json;
    json += "{";
    json += "\"user_id\":" + json_id(user_id);
    json += ",\"candidate_count\":" + std::to_string(occurrence_total);
    json += ",\"unique_candidate_count\":" + std::to_string(unique_count);
    json += ",\"duplicate_observations\":" + std::to_string(duplicate_count);
    json += ",\"labeled_candidate_count\":" + std::to_string(labeled_count);
    json += ",\"positive_relevance_count\":" + std::to_string(positive_count);

    if (unique_count == 0) {
        const bool included = config.empty_user_policy == 0;
        json += ",\"dcg\":0.0,\"idcg\":0.0";
        json += included ? ",\"ndcg\":0.0,\"hit_rate\":0.0,\"effective\":true"
                         : ",\"ndcg\":null,\"hit_rate\":null,\"effective\":false,\"exclusion_reason\":\"empty_user\"";
        if (include_ranking) {
            json += ",\"ranked_candidates\":[]";
        }
        json += "}";
        return json;
    }

    const size_t cutoff = config.k > 0 ? std::min<size_t>(static_cast<size_t>(config.k), unique_count)
                                       : unique_count;
    std::vector<double> discounts(unique_count);
    for (size_t i = 0; i < unique_count; ++i) {
        discounts[i] = 1.0 / std::log2(static_cast<double>(i + 2));
    }

    long double dcg = 0.0L;
    std::vector<double> gains;
    gains.reserve(unique_count);
    for (size_t i = 0; i < unique_count; ++i) {
        gains.push_back(entries[i].gain);
        if (i < cutoff) {
            dcg += static_cast<long double>(entries[i].gain) * discounts[i];
        }
    }

    std::vector<double> ideal_gains = gains;
    std::sort(ideal_gains.begin(), ideal_gains.end(), std::greater<double>());
    if (config.k > 0) {
        ideal_gains.resize(cutoff);
    }

    long double idcg = 0.0L;
    for (size_t i = 0; i < ideal_gains.size(); ++i) {
        idcg += static_cast<long double>(ideal_gains[i]) * discounts[i];
    }

    double hit_rate = 0.0;
    for (size_t i = 0; i < cutoff; ++i) {
        if (gains[i] > 0.0) {
            hit_rate = 1.0;
            break;
        }
    }

    double ndcg = idcg == 0.0L ? 0.0 : static_cast<double>(dcg / idcg);
    json += ",\"dcg\":" + json_number(static_cast<double>(dcg));
    json += ",\"idcg\":" + json_number(static_cast<double>(idcg));
    json += ",\"ndcg\":" + json_number(ndcg);
    json += ",\"hit_rate\":" + json_number(hit_rate);
    json += ",\"effective\":true";
    if (include_ranking) {
        json += ",\"ranked_candidates\":[";
        for (size_t i = 0; i < entries.size(); ++i) {
            if (i > 0) {
                json += ",";
            }
            const RankedEntry &entry = entries[i];
            json += "{\"rank\":" + std::to_string(i + 1);
            json += ",\"candidate_id\":" + json_id(entry.id);
            json += ",\"score\":" + json_number(entry.candidate.score);
            if (entry.candidate.has_relevance) {
                json += ",\"relevance\":" + json_number(entry.candidate.relevance);
            } else {
                json += ",\"relevance\":null";
            }
            json += ",\"gain\":" + json_number(entry.gain) + "}";
        }
        json += "]";
    }
    json += "}";
    return json;
}

}  // namespace

struct RankingEngine {
    EngineState state;
};

extern "C" RankingEngine *ranking_engine_new(int k, int gain_policy, int empty_user_policy,
                                             int duplicate_conflict) {
    RankingEngine *engine = new RankingEngine();
    engine->state.k = k;
    engine->state.gain_policy = gain_policy;
    engine->state.empty_user_policy = empty_user_policy;
    engine->state.duplicate_conflict = duplicate_conflict;
    return engine;
}

extern "C" void ranking_engine_free(RankingEngine *engine) {
    delete engine;
}

extern "C" int64_t ranking_engine_update(RankingEngine *engine, const RankingRecordC *records,
                                         int64_t count) {
    if (engine == nullptr || records == nullptr || count < 0) {
        return -1;
    }
    for (int64_t i = 0; i < count; ++i) {
        const RankingRecordC &record = records[i];
        Id user_id = make_id(record.user_kind, record.user_num, record.user_bytes,
                            record.user_len);
        Id candidate_id = make_id(record.candidate_kind, record.candidate_num,
                                 record.candidate_bytes, record.candidate_len);

        UserState &user = engine->state.users[user_id];
        ++user.observations;
        auto [it, inserted] = user.candidates.try_emplace(candidate_id);
        if (inserted) {
            it->second.score = record.score;
            it->second.relevance = record.relevance;
            it->second.has_relevance = record.has_relevance != 0;
            it->second.occurrences = 1;
        } else {
            ++it->second.occurrences;
            // The default contract deduplicates repeated submissions. Inconsistent
            // payloads use the same conservative ignore policy as the Python API.
        }
    }
    return count;
}

extern "C" void ranking_engine_declare_user(RankingEngine *engine, int kind, int64_t numeric_id,
                                            const char *bytes_id, int32_t length) {
    if (engine == nullptr) {
        return;
    }
    Id user_id = make_id(kind, numeric_id, bytes_id, length);
    engine->state.users.try_emplace(user_id);
}

extern "C" char *ranking_engine_finalize_json(const RankingEngine *engine, int include_ranking) {
    if (engine == nullptr) {
        return nullptr;
    }
    const EngineState &config = engine->state;
    std::vector<Id> user_ids;
    user_ids.reserve(config.users.size());
    uint64_t total_observations = 0;
    uint64_t unique_candidates = 0;
    uint64_t empty_users = 0;

    for (const auto &[user_id, user] : config.users) {
        user_ids.push_back(user_id);
        total_observations += user.observations;
        unique_candidates += user.candidates.size();
        if (user.candidates.empty()) {
            ++empty_users;
        }
    }
    std::sort(user_ids.begin(), user_ids.end(), [](const Id &left, const Id &right) {
        return compare_ids(left, right) < 0;
    });

    size_t effective_users = 0;
    std::string metrics_json;
    metrics_json.reserve(user_ids.size() * 128);

    for (size_t i = 0; i < user_ids.size(); ++i) {
        const Id &user_id = user_ids[i];
        const UserState &user = config.users.find(user_id)->second;
        std::string metric = metric_json(user_id, user, config, include_ranking != 0);
        if (i > 0) {
            metrics_json += ",";
        }
        metrics_json += metric;

        const bool effective = user.candidates.empty()
                                  ? config.empty_user_policy == 0
                                  : true;
        if (effective) {
            ++effective_users;
        }
    }

    std::string json;
    json += "{";
    json += "\"schema\":\"ranking-metrics-native/1\",";
    json += "\"config\":{\"k\":" + (config.k < 0 ? std::string("null") : std::to_string(config.k))
            + ",\"gain_policy\":" + std::to_string(config.gain_policy)
            + ",\"empty_user_policy\":" + std::to_string(config.empty_user_policy)
            + ",\"duplicate_conflict\":" + std::to_string(config.duplicate_conflict) + "},";
    json += "\"user_count\":" + std::to_string(user_ids.size()) + ",";
    json += "\"empty_user_count\":" + std::to_string(empty_users) + ",";
    json += "\"effective_user_count\":" + std::to_string(effective_users) + ",";
    json += "\"total_observations\":" + std::to_string(total_observations) + ",";
    json += "\"duplicate_observations\":" + std::to_string(total_observations - unique_candidates) + ",";
    json += "\"unique_candidates\":" + std::to_string(unique_candidates) + ",";
    json += "\"mean_ndcg\":null,\"mean_hit_rate\":null,";
    json += "\"user_metrics\":[" + metrics_json + "]}";

    char *output = new char[json.size() + 1];
    std::memcpy(output, json.data(), json.size());
    output[json.size()] = '\0';
    return output;
}

extern "C" void ranking_free_string(char *value) {
    delete[] value;
}

extern "C" int64_t ranking_engine_user_count(const RankingEngine *engine) {
    return engine == nullptr ? -1 : static_cast<int64_t>(engine->state.users.size());
}

extern "C" int64_t ranking_engine_candidate_count(const RankingEngine *engine) {
    if (engine == nullptr) {
        return -1;
    }
    int64_t count = 0;
    for (const auto &[user_id, user] : engine->state.users) {
        count += static_cast<int64_t>(user.candidates.size());
    }
    return count;
}
