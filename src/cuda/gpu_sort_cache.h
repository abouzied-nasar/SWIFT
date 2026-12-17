#ifndef CUDA_GPU_SORT_CACHE_H
#define CUDA_GPU_SORT_CACHE_H

#include <stddef.h>

struct cell;

/* Each record identifies one cell-direction sort in the shared GPU pool
  *The particle indices in the sorting data remain local to their cell */
struct gpu_sort_cache_record {
  const struct cell *cell;
  int sid;
  int count;
  size_t offset;
};

/* A reservation contains the entire runner batch, including all directions */
struct gpu_sort_cache_batch {
  size_t sort_offset;
  size_t sort_entries;
  size_t metadata_offset;
  size_t metadata_count;
};

/* Call once before runners start, with capacities budgeted against GPU memory */
int gpu_sort_cache_init(size_t sort_entries_capacity, size_t sort_metadata_capacity);

/* Reserve disjoint storage for one complete runner batch */
int gpu_sort_cache_reserve(size_t sort_entries, size_t metadata_count, struct gpu_sort_cache_batch *batch);

/* Device destination for the reserved batch; no device copy occurs here */
void *gpu_sort_cache_destination(const struct gpu_sort_cache_batch *batch);

/* Call only after a successful synchronous host-to-device copy
  *All records become visible together, and may not subsequently change */
int gpu_sort_cache_publish(const struct gpu_sort_cache_batch *batch, const struct gpu_sort_cache_record *records);

/* CPU-side lookup for subsequent GPU leaf metadata packing */
int gpu_sort_cache_lookup(const struct cell *cell, int sid, size_t *offset, int *count);

/**
 * @brief Return the device pointer for the persistent sorting pool
 *
 * @return Device pointer, or NULL before initialization
 */
const void *gpu_sort_cache_device_entries(void);

/* Reset bookkeeping at the verified step boundary, without clearing GPU memory */
void gpu_sort_cache_reset(void);

/* Call only after all runners and GPU work have completed */
void gpu_sort_cache_destroy(void);

#endif
