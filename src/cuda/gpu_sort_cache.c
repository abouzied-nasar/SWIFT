#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "cuda/gpu_sort_cache.h"
#include "cuda/gpu_sort_structs.h"

static pthread_mutex_t gpu_sort_cache_mutex = PTHREAD_MUTEX_INITIALIZER;
static struct gpu_sort_entry *gpu_sort_cache_data = NULL;
static struct gpu_sort_cache_record *gpu_sort_cache_records = NULL;
static unsigned char *gpu_sort_cache_ready = NULL;
static size_t gpu_sort_cache_entry_capacity = 0;
static size_t gpu_sort_cache_record_capacity = 0;
static size_t gpu_sort_cache_entries_used = 0;
static size_t gpu_sort_cache_records_used = 0;

int gpu_sort_cache_init(size_t entry_capacity, size_t record_capacity) {
  if (!entry_capacity || !record_capacity || entry_capacity > SIZE_MAX / sizeof(struct gpu_sort_entry) || record_capacity > SIZE_MAX / sizeof(struct gpu_sort_cache_record)) return -1;
  pthread_mutex_lock(&gpu_sort_cache_mutex);
  if (gpu_sort_cache_data || gpu_sort_cache_records) { pthread_mutex_unlock(&gpu_sort_cache_mutex); return -1; }
  struct gpu_sort_cache_record *records = calloc(record_capacity, sizeof(*records));
  unsigned char *ready = calloc(record_capacity, sizeof(*ready));
  if (!records || !ready) { free(records); free(ready); pthread_mutex_unlock(&gpu_sort_cache_mutex); return -1; }
  struct gpu_sort_entry *data = NULL;
  cudaError_t status = cudaMalloc((void **)&data, entry_capacity * sizeof(*data));
  if (status != cudaSuccess) { free(records); free(ready); pthread_mutex_unlock(&gpu_sort_cache_mutex); return -1; }
  gpu_sort_cache_data = data;
  gpu_sort_cache_records = records;
  gpu_sort_cache_ready = ready;
  gpu_sort_cache_entry_capacity = entry_capacity;
  gpu_sort_cache_record_capacity = record_capacity;
  gpu_sort_cache_entries_used = 0;
  gpu_sort_cache_records_used = 0;
  pthread_mutex_unlock(&gpu_sort_cache_mutex);
  return 0;
}

int gpu_sort_cache_reserve(size_t entries, size_t records, size_t *offset, size_t *first_record) {
  if (!entries || !records || !offset || !first_record) return -1;
  pthread_mutex_lock(&gpu_sort_cache_mutex);
  if (!gpu_sort_cache_data || entries > gpu_sort_cache_entry_capacity - gpu_sort_cache_entries_used || records > gpu_sort_cache_record_capacity - gpu_sort_cache_records_used) { pthread_mutex_unlock(&gpu_sort_cache_mutex); return -1; }
  *offset = gpu_sort_cache_entries_used;
  *first_record = gpu_sort_cache_records_used;
  gpu_sort_cache_entries_used += entries;
  gpu_sort_cache_records_used += records;
  pthread_mutex_unlock(&gpu_sort_cache_mutex);
  return 0;
}

void *gpu_sort_cache_destination(size_t offset, size_t count) {
  pthread_mutex_lock(&gpu_sort_cache_mutex);
  void *result = NULL;
  if (gpu_sort_cache_data && count && offset <= gpu_sort_cache_entries_used && count <= gpu_sort_cache_entries_used - offset) result = gpu_sort_cache_data + offset;
  pthread_mutex_unlock(&gpu_sort_cache_mutex);
  return result;
}

int gpu_sort_cache_publish(size_t first_record, const struct gpu_sort_cache_record *records, size_t count) {
  if (!records || !count) return -1;
  pthread_mutex_lock(&gpu_sort_cache_mutex);
  if (!gpu_sort_cache_records || first_record > gpu_sort_cache_records_used || count > gpu_sort_cache_records_used - first_record) { pthread_mutex_unlock(&gpu_sort_cache_mutex); return -1; }
  for (size_t i = 0; i < count; i++) {
    const struct gpu_sort_cache_record *p = &records[i];
    if (!p->cell || p->sid < 0 || p->sid >= 13 || p->count <= 0 || p->offset > gpu_sort_cache_entries_used || (size_t)p->count + 1 > gpu_sort_cache_entries_used - p->offset || gpu_sort_cache_ready[first_record + i]) { pthread_mutex_unlock(&gpu_sort_cache_mutex); return -1; }
    for (size_t j = 0; j < gpu_sort_cache_records_used; j++) if (gpu_sort_cache_ready[j] && gpu_sort_cache_records[j].cell == p->cell && gpu_sort_cache_records[j].sid == p->sid) { pthread_mutex_unlock(&gpu_sort_cache_mutex); return -1; }
    for (size_t j = 0; j < i; j++) if (records[j].cell == p->cell && records[j].sid == p->sid) { pthread_mutex_unlock(&gpu_sort_cache_mutex); return -1; }
  }
  memcpy(gpu_sort_cache_records + first_record, records, count * sizeof(*records));
  for (size_t i = 0; i < count; i++) gpu_sort_cache_ready[first_record + i] = 1;
  pthread_mutex_unlock(&gpu_sort_cache_mutex);
  return 0;
}

int gpu_sort_cache_lookup(const struct cell *cell, int sid, size_t *offset, int *count) {
  if (!cell || sid < 0 || sid >= 13 || !offset || !count) return -1;
  pthread_mutex_lock(&gpu_sort_cache_mutex);
  for (size_t i = 0; i < gpu_sort_cache_records_used; i++) {
    if (gpu_sort_cache_ready[i] && gpu_sort_cache_records[i].cell == cell && gpu_sort_cache_records[i].sid == sid) {
      *offset = gpu_sort_cache_records[i].offset;
      *count = gpu_sort_cache_records[i].count;
      pthread_mutex_unlock(&gpu_sort_cache_mutex);
      return 0;
    }
  }
  pthread_mutex_unlock(&gpu_sort_cache_mutex);
  return -1;
}

void gpu_sort_cache_reset(void) {
  /* Only after the step barrier and completion of all GPU work */
  pthread_mutex_lock(&gpu_sort_cache_mutex);
  gpu_sort_cache_entries_used = 0;
  gpu_sort_cache_records_used = 0;
  if (gpu_sort_cache_ready) memset(gpu_sort_cache_ready, 0, gpu_sort_cache_record_capacity);
  pthread_mutex_unlock(&gpu_sort_cache_mutex);
}

void gpu_sort_cache_destroy(void) {
  /* Caller must guarantee no outstanding GPU users */
  pthread_mutex_lock(&gpu_sort_cache_mutex);
  if (gpu_sort_cache_data) cudaFree(gpu_sort_cache_data);
  free(gpu_sort_cache_records);
  free(gpu_sort_cache_ready);
  gpu_sort_cache_data = NULL;
  gpu_sort_cache_records = NULL;
  gpu_sort_cache_ready = NULL;
  gpu_sort_cache_entry_capacity = 0;
  gpu_sort_cache_record_capacity = 0;
  gpu_sort_cache_entries_used = 0;
  gpu_sort_cache_records_used = 0;
  pthread_mutex_unlock(&gpu_sort_cache_mutex);
}
