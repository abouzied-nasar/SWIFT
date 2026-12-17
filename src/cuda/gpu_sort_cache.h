#ifndef CUDA_GPU_SORT_CACHE_H
#define CUDA_GPU_SORT_CACHE_H

#include <stddef.h>
#include <cuda_runtime.h>

struct cell;
struct gpu_sort_cache_record {
  const struct cell *cell;
  int sid;
  int count;
  size_t offset;
};

/* Shared storage for cell-local CPU sorting entries, including sentinels */
int gpu_sort_cache_init(size_t entry_capacity, size_t record_capacity);
/* Reserve one contiguous destination for a whole runner batch */
int gpu_sort_cache_reserve(size_t entries, size_t records, size_t *offset, size_t *first_record);
/* Caller must have completed the batch H2D copy before publishing */
int gpu_sort_cache_publish(size_t first_record, const struct gpu_sort_cache_record *records, size_t count);
/* Lookup is valid only after publication; offsets are entry offsets */
int gpu_sort_cache_lookup(const struct cell *cell, int sid, size_t *offset, int *count);
/* Device pointer remains stable until destroy; no allocations during a step */
void *gpu_sort_cache_destination(size_t offset, size_t count);
/* Only at a confirmed step boundary after all runners and kernels finish */
void gpu_sort_cache_reset(void);
void gpu_sort_cache_destroy(void);

#endif
