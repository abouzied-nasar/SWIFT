#ifndef SWIFT_RUNNER_GPU_SORT_PACK_H
#define SWIFT_RUNNER_GPU_SORT_PACK_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include "cell.h"
#include "sort_part.h"

/* Runner-private staging; no device transfers in P17.2 */
struct gpu_sort_pack_entry {
  const struct cell *cell;
  int sid;
  int count;
  size_t offset;
};

struct gpu_sort_pack_batch {
  struct sort_entry *data;
  size_t count;
  size_t capacity;
  struct gpu_sort_pack_entry *entries;
  size_t nr_entries;
  size_t entries_capacity;
};

static inline void gpu_sort_pack_init(struct gpu_sort_pack_batch *b) { memset(b, 0, sizeof(*b)); }

static inline void gpu_sort_pack_reset(struct gpu_sort_pack_batch *b) {
  b->count = 0;
  b->nr_entries = 0;
}

static inline void gpu_sort_pack_free(struct gpu_sort_pack_batch *b) {
  free(b->data);
  free(b->entries);
  memset(b, 0, sizeof(*b));
}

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
  if (c->split) for (int k = 0; k < 8; k++) if (c->progeny[k]) if (gpu_sort_pack_cell(b, c->progeny[k])) return -1;
  return 0;
}

#endif
