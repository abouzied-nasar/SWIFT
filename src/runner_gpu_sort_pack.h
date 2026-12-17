#ifndef SWIFT_RUNNER_GPU_SORT_PACK_H
#define SWIFT_RUNNER_GPU_SORT_PACK_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include "cell.h"
#include "sort_part.h"

/* Runner-private CPU staging; transfers are performed by runner_gpu_sort_transfer.h */
struct gpu_sort_pack_entry {
  const struct cell *cell;
  int sid;
  int count;
  size_t offset;
};

struct task;

struct gpu_sort_pack_batch {
  struct sort_entry *data;
  size_t count;
  size_t capacity;
  struct gpu_sort_pack_entry *entries;
  size_t nr_entries;
  size_t entries_capacity;
  size_t leaf_count;
  struct task **tasks;
  size_t nr_tasks;
  size_t tasks_capacity;
};

/**
 * @brief Initialize an empty runner-private sorting batch
 *
 * @param b Batch to initialize
 */
static inline void gpu_sort_pack_init(struct gpu_sort_pack_batch *b) { memset(b, 0, sizeof(*b)); }

/**
 * @brief Discard the current batch contents without releasing its capacity
 *
 * @param b Batch whose contents have already been transferred
 */
static inline void gpu_sort_pack_reset(struct gpu_sort_pack_batch *b) {
  b->count = 0;
  b->nr_entries = 0;
  b->leaf_count = 0;
  b->nr_tasks = 0;
}

/**
 * @brief Release the runner-private CPU sorting buffers
 *
 * @param b Batch to release
 */
static inline void gpu_sort_pack_free(struct gpu_sort_pack_batch *b) {
  free(b->data);
  free(b->entries);
  free(b->tasks);
  memset(b, 0, sizeof(*b));
}

/**
 * @brief Grow CPU staging buffers to accommodate the requested entries
 *
 * @param b Runner-private batch
 * @param n Required number of sorting entries
 * @param entries Required number of cell-direction descriptors
 * @return 0 on success, -1 on allocation or size overflow
 */
static inline int gpu_sort_pack_reserve(struct gpu_sort_pack_batch *b, size_t n, size_t entries) {
  if (n > SIZE_MAX / sizeof(struct sort_entry) || entries > SIZE_MAX / sizeof(struct gpu_sort_pack_entry)) return -1;
  if (n > b->capacity) {
    size_t cap = b->capacity ? b->capacity : 1024;
    while (cap < n) { if (cap > SIZE_MAX / 2) { cap = n; break; } cap *= 2; }
    struct sort_entry *p = realloc(b->data, cap * sizeof(*p));
    if (!p) return -1;
    b->data = p;
    b->capacity = cap;
  }
  if (entries > b->entries_capacity) {
    size_t cap = b->entries_capacity ? b->entries_capacity : 64;
    while (cap < entries) { if (cap > SIZE_MAX / 2) { cap = entries; break; } cap *= 2; }
    struct gpu_sort_pack_entry *p = realloc(b->entries, cap * sizeof(*p));
    if (!p) return -1;
    b->entries = p;
    b->entries_capacity = cap;
  }
  return 0;
}

/**
 * @brief Recursively pack all available sorting directions of a cell subtree
 *
 * @param b Runner-private batch
 * @param c Root cell of the subtree to pack
 * @return 0 on success, -1 on allocation or inconsistent sort data
 */
/**
 * @brief Associate a complete sort-offload task with the current CPU batch
 *
 * The task remains unfinished until the entire batch has been uploaded
 *
 * @param b Runner-private sorting batch
 * @param t Sort-offload task to complete after transfer
 * @return 0 on success, -1 if task storage cannot be grown
 */
static inline int gpu_sort_pack_add_task(struct gpu_sort_pack_batch *b, struct task *t) {
  if (b->nr_tasks == b->tasks_capacity) {
    if (b->tasks_capacity > SIZE_MAX / (2 * sizeof(*b->tasks))) return -1;
    size_t capacity = b->tasks_capacity ? 2 * b->tasks_capacity : 16;
    struct task **tasks = realloc(b->tasks, capacity * sizeof(*tasks));
    if (!tasks) return -1;
    b->tasks = tasks;
    b->tasks_capacity = capacity;
  }
  b->tasks[b->nr_tasks++] = t;
  return 0;
}

static inline int gpu_sort_pack_cell(struct gpu_sort_pack_batch *b, const struct cell *c) {
  const uint16_t mask = c->hydro.sorted & c->hydro.sort_allocated & 0x1fff;
  const size_t count = (size_t)c->hydro.count + 1;
  if (mask && c->hydro.sort == NULL) return -1;
  for (int sid = 0; sid < 13; sid++) {
    if (!(mask & (1u << sid))) continue;
    if (count > SIZE_MAX - b->count || b->nr_entries == SIZE_MAX) return -1;
    if (gpu_sort_pack_reserve(b, b->count + count, b->nr_entries + 1)) return -1;
    memcpy(b->data + b->count, cell_get_hydro_sorts(c, sid), count * sizeof(struct sort_entry));
    b->entries[b->nr_entries++] = (struct gpu_sort_pack_entry){c, sid, c->hydro.count, b->count};
    b->count += count;
  }
  if (c->split) {
    int has_children = 0;
    for (int k = 0; k < 8; k++) if (c->progeny[k]) { has_children = 1; if (gpu_sort_pack_cell(b, c->progeny[k])) return -1; }
    if (!has_children) b->leaf_count++;
  } else b->leaf_count++;
  return 0;
}

#endif
