#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "cuda/gpu_sort_cache.h"
#include "cuda/gpu_sort_structs.h"

/* Reserved slots are not visible until the complete batch has been copied */
struct gpu_sort_cache_slot {
  struct gpu_sort_cache_record record;
  int published;
};

static pthread_mutex_t sort_cache_mutex = PTHREAD_MUTEX_INITIALIZER;
static struct gpu_sort_entry *gpu_sort_entries = NULL;
static struct gpu_sort_cache_slot *sort_metadata = NULL;
static size_t sort_entries_capacity = 0;
static size_t sort_metadata_capacity = 0;
static size_t sort_entries_used = 0;
static size_t sort_metadata_used = 0;

/* Allocate a single device pool and a CPU metadata array */
/**
 * @brief Allocate shared GPU sorting storage and host metadata
 *
 * @param entry_capacity Maximum sorting entries in the device pool
 * @param metadata_capacity Maximum cell-direction records
 * @return 0 on success, -1 on failure
 */
int gpu_sort_cache_init(size_t entry_capacity, size_t metadata_capacity) {
  if (!entry_capacity || !metadata_capacity || entry_capacity > SIZE_MAX / sizeof(struct gpu_sort_entry) || metadata_capacity > SIZE_MAX / sizeof(struct gpu_sort_cache_slot)) return -1;
  pthread_mutex_lock(&sort_cache_mutex);
  if (gpu_sort_entries || sort_metadata) { pthread_mutex_unlock(&sort_cache_mutex); return -1; }
  struct gpu_sort_cache_slot *metadata = calloc(metadata_capacity, sizeof(*metadata));
  if (!metadata) { pthread_mutex_unlock(&sort_cache_mutex); return -1; }
  struct gpu_sort_entry *data = NULL;
  if (cudaMalloc((void **)&data, entry_capacity * sizeof(*data)) != cudaSuccess) { free(metadata); pthread_mutex_unlock(&sort_cache_mutex); return -1; }
  gpu_sort_entries = data;
  sort_metadata = metadata;
  sort_entries_capacity = entry_capacity;
  sort_metadata_capacity = metadata_capacity;
  sort_entries_used = 0;
  sort_metadata_used = 0;
  pthread_mutex_unlock(&sort_cache_mutex);
  return 0;
}

/* The mutex protects only counters, not packing or transfers */
/**
 * @brief Reserve disjoint sorting and metadata regions for one runner batch
 *
 * @param entries Number of sorting entries including sentinels
 * @param count Number of cell-direction records
 * @param batch Output reservation
 * @return 0 on success, -1 if the pool is unavailable or exhausted
 */
int gpu_sort_cache_reserve(size_t entries, size_t count, struct gpu_sort_cache_batch *batch) {
  if (!entries || !count || !batch) return -1;
  pthread_mutex_lock(&sort_cache_mutex);
  if (!gpu_sort_entries || entries > sort_entries_capacity - sort_entries_used || count > sort_metadata_capacity - sort_metadata_used) { pthread_mutex_unlock(&sort_cache_mutex); return -1; }
  *batch = (struct gpu_sort_cache_batch){sort_entries_used, entries, sort_metadata_used, count};
  sort_entries_used += entries;
  sort_metadata_used += count;
  pthread_mutex_unlock(&sort_cache_mutex);
  return 0;
}

/**
 * @brief Get the device address of a reserved sorting batch
 *
 * @param batch Batch reservation
 * @return Device pointer, or NULL if the range is invalid
 */
void *gpu_sort_cache_destination(const struct gpu_sort_cache_batch *batch) {
  if (!batch) return NULL;
  pthread_mutex_lock(&sort_cache_mutex);
  void *destination = NULL;
  if (gpu_sort_entries && batch->sort_entries && batch->sort_offset <= sort_entries_used && batch->sort_entries <= sort_entries_used - batch->sort_offset) destination = gpu_sort_entries + batch->sort_offset;
  pthread_mutex_unlock(&sort_cache_mutex);
  return destination;
}

/* A single lock ensures no reader observes a partially published batch */
/**
 * @brief Publish a complete batch after its host-to-device copy finishes
 *
 * @param batch Batch reservation
 * @param records Cell-direction records with absolute pool offsets
 * @return 0 on success, -1 for invalid or duplicate records
 */
int gpu_sort_cache_publish(const struct gpu_sort_cache_batch *batch, const struct gpu_sort_cache_record *records) {
  if (!batch || !records || !batch->sort_entries || !batch->metadata_count) return -1;
  pthread_mutex_lock(&sort_cache_mutex);
  if (!sort_metadata || batch->sort_offset > sort_entries_used || batch->sort_entries > sort_entries_used - batch->sort_offset || batch->metadata_offset > sort_metadata_used || batch->metadata_count > sort_metadata_used - batch->metadata_offset) { pthread_mutex_unlock(&sort_cache_mutex); return -1; }
  for (size_t i = 0; i < batch->metadata_count; i++) {
    const struct gpu_sort_cache_record *r = &records[i];
    if (!r->cell || r->sid < 0 || r->sid >= 13 || r->count < 0 || r->offset < batch->sort_offset || r->offset - batch->sort_offset >= batch->sort_entries || (size_t)r->count >= batch->sort_entries - (r->offset - batch->sort_offset) || sort_metadata[batch->metadata_offset + i].published) { pthread_mutex_unlock(&sort_cache_mutex); return -1; }
    for (size_t j = 0; j < sort_metadata_used; j++) if (sort_metadata[j].published && sort_metadata[j].record.cell == r->cell && sort_metadata[j].record.sid == r->sid) { pthread_mutex_unlock(&sort_cache_mutex); return -1; }
    for (size_t j = 0; j < i; j++) if (records[j].cell == r->cell && records[j].sid == r->sid) { pthread_mutex_unlock(&sort_cache_mutex); return -1; }
  }
  for (size_t i = 0; i < batch->metadata_count; i++) {
    sort_metadata[batch->metadata_offset + i].record = records[i];
    sort_metadata[batch->metadata_offset + i].published = 1;
  }
  pthread_mutex_unlock(&sort_cache_mutex);
  return 0;
}

/* This lookup runs on the CPU; kernels receive offsets in leaf metadata */
/**
 * @brief Find a published cell-direction sorting array on the CPU
 *
 * @param cell Cell owning the sorting array
 * @param sid Sorting direction
 * @param offset Output offset in sorting entries
 * @param count Output number of particles excluding sentinel
 * @return 0 if found, -1 otherwise
 */
int gpu_sort_cache_lookup(const struct cell *cell, int sid, size_t *offset, int *count) {
  if (!cell || sid < 0 || sid >= 13 || !offset || !count) return -1;
  pthread_mutex_lock(&sort_cache_mutex);
  for (size_t i = 0; i < sort_metadata_used; i++) {
    if (sort_metadata[i].published && sort_metadata[i].record.cell == cell && sort_metadata[i].record.sid == sid) {
      *offset = sort_metadata[i].record.offset;
      *count = sort_metadata[i].record.count;
      pthread_mutex_unlock(&sort_cache_mutex);
      return 0;
    }
  }
  pthread_mutex_unlock(&sort_cache_mutex);
  return -1;
}

/* The SWIFT step boundary must guarantee that no previous kernel is running */
/**
 * @brief Invalidate step-local sorting data without reallocating GPU memory
 *
 * The caller must guarantee all runners and GPU consumers have finished
 */
void gpu_sort_cache_reset(void) {
  pthread_mutex_lock(&sort_cache_mutex);
  for (size_t i = 0; i < sort_metadata_used; i++) sort_metadata[i].published = 0;
  sort_entries_used = 0;
  sort_metadata_used = 0;
  pthread_mutex_unlock(&sort_cache_mutex);
}

/**
 * @brief Release shared sorting storage at shutdown
 *
 * The caller must guarantee all runners and GPU consumers have finished
 */
void gpu_sort_cache_destroy(void) {
  pthread_mutex_lock(&sort_cache_mutex);
  if (gpu_sort_entries) cudaFree(gpu_sort_entries);
  free(sort_metadata);
  gpu_sort_entries = NULL;
  sort_metadata = NULL;
  sort_entries_capacity = 0;
  sort_metadata_capacity = 0;
  sort_entries_used = 0;
  sort_metadata_used = 0;
  pthread_mutex_unlock(&sort_cache_mutex);
}

/**
 * @brief Return the fixed device allocation for the current cache lifetime
 *
 * @return Device pointer, or NULL when the cache is not initialized
 */
const void *gpu_sort_cache_device_entries(void) {
  pthread_mutex_lock(&sort_cache_mutex);
  const void *entries = gpu_sort_entries;
  pthread_mutex_unlock(&sort_cache_mutex);
  return entries;
}
