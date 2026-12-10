#ifndef UBBP_WORKLOAD_H
#define UBBP_WORKLOAD_H

#include <stddef.h>
#include <stdint.h>

#define UBBP_WORKLOAD_BLOCK_BYTES 65536u

void ubbp_build_workload_block(uint8_t *buffer, size_t capacity);

#endif
