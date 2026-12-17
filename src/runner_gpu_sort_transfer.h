#ifndef SWIFT_RUNNER_GPU_SORT_TRANSFER_H
#define SWIFT_RUNNER_GPU_SORT_TRANSFER_H

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "cuda/gpu_sort_cache.h"
#include "cuda/gpu_sort_structs.h"
#include "runner_gpu_sort_pack.h"

#include <stddef.h>

/**
 * @brief Copy a complete runner-private CPU sorting batch into the shared GPU pool
 *
 * This function is synchronous and publishes all cell-direction records only
 * after the entire transfer succeeds. Each entry retains its cell-local index
 * and the extra sentinel entry already packed by gpu_sort_pack_cell
 *
 * The caller must initialize the shared cache before invoking this function
 * and must not reuse or reset the CPU batch until the function returns
 * A successful return does not complete sort-offload scheduler tasks
 *
 * @param b Runner-private packed sorting arrays and cell-direction descriptors
 * @return 0 on success, -1 on allocation, bounds or CUDA transfer failure
 */
static inline int runner_gpu_sort_transfer_batch(const struct gpu_sort_pack_batch *b) {
  if (!b || !b->count || !b->nr_entries || !b->data || !b->entries) return -1;
  if (sizeof(struct sort_entry) != sizeof(struct gpu_sort_entry) || offsetof(struct sort_entry, d) != offsetof(struct gpu_sort_entry, d) || offsetof(struct sort_entry, i) != offsetof(struct gpu_sort_entry, i)) return -1;
  if (b->count > SIZE_MAX / sizeof(struct sort_entry) || b->nr_entries > SIZE_MAX / sizeof(struct gpu_sort_cache_record)) return -1;

  /* Validate the entire batch before consuming shared GPU capacity */
  for (size_t i = 0; i < b->nr_entries; i++) {
    const struct gpu_sort_pack_entry *p = &b->entries[i];
    if (!p->cell || p->sid < 0 || p->sid >= 13 || p->count < 0 || p->offset > b->count || (size_t)p->count + 1 > b->count - p->offset) return -1;
  }

  struct gpu_sort_cache_record *records = malloc(b->nr_entries * sizeof(*records));
  if (!records) return -1;
  struct gpu_sort_cache_batch reservation;
  if (gpu_sort_cache_reserve(b->count, b->nr_entries, &reservation)) { free(records); return -1; }
  void *destination = gpu_sort_cache_destination(&reservation);
  if (!destination) { free(records); return -1; }

  /* The reservation remains private until the full synchronous copy finishes */
  cudaError_t status = cudaMemcpy(destination, b->data, b->count * sizeof(struct sort_entry), cudaMemcpyHostToDevice);
  if (status != cudaSuccess) { free(records); return -1; }

  for (size_t i = 0; i < b->nr_entries; i++) {
    const struct gpu_sort_pack_entry *p = &b->entries[i];
    records[i] = (struct gpu_sort_cache_record){p->cell, p->sid, p->count, reservation.sort_offset + p->offset};
  }
  int result = gpu_sort_cache_publish(&reservation, records);
  free(records);
  return result;
}

#endif
