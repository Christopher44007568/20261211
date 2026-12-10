#ifndef UBBP_REPORT_H
#define UBBP_REPORT_H

#include <stdio.h>

#include "ubbp.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ubbp_report ubbp_report;

ubbp_report *ubbp_report_new(void);
void ubbp_report_free(ubbp_report *report);

int ubbp_report_callback(void *user_data, const ubbp_event *event);
void ubbp_report_set_totals(ubbp_report *report, uint64_t bytes, uint64_t code_points);
void ubbp_report_sort_pairs(ubbp_report *report);
size_t ubbp_report_diagnostic_count(const ubbp_report *report);
size_t ubbp_report_pair_count(const ubbp_report *report);

int ubbp_report_write_json(FILE *stream, const ubbp_report *report,
                          size_t parser_state_bytes, const ubbp_error *fatal_error,
                          int pretty);

char *ubbp_report_canonical_json(const ubbp_report *report,
                                 size_t parser_state_bytes,
                                 const ubbp_error *fatal_error);

#ifdef __cplusplus
}
#endif

#endif
