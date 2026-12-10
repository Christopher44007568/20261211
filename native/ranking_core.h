#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RankingEngine RankingEngine;

/*
 * Compact batch record ABI.
 *
 * Integer IDs use user_kind/candidate_kind == 0 and the *_num field.
 * Byte/string IDs use kind == 1 and the *_bytes pointer with *_len. The
 * pointer is only borrowed for the duration of ranking_engine_update.
 */
typedef struct {
    int32_t user_kind;
    int64_t user_num;
    const char *user_bytes;
    int32_t user_len;

    int32_t candidate_kind;
    int64_t candidate_num;
    const char *candidate_bytes;
    int32_t candidate_len;

    double score;
    double relevance;
    uint8_t has_relevance;
} RankingRecordC;

RankingEngine *ranking_engine_new(
    int k,
    int gain_policy,
    int empty_user_policy,
    int duplicate_conflict
);

void ranking_engine_free(RankingEngine *engine);

int64_t ranking_engine_update(
    RankingEngine *engine,
    const RankingRecordC *records,
    int64_t count
);

void ranking_engine_declare_user(
    RankingEngine *engine,
    int kind,
    int64_t numeric_id,
    const char *bytes_id,
    int32_t length
);

char *ranking_engine_finalize_json(const RankingEngine *engine, int include_ranking);

void ranking_free_string(char *value);

int64_t ranking_engine_user_count(const RankingEngine *engine);

int64_t ranking_engine_candidate_count(const RankingEngine *engine);

#ifdef __cplusplus
}
#endif
