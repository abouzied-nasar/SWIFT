#ifndef CUDA_GPU_TARGET_PRUNING_CUH
#define CUDA_GPU_TARGET_PRUNING_CUH

#include "gpu_sort_structs.h"
#include "gpu_target_pruning_structs.h"

/* Per-leaf conservative reaches, in the projection coordinate system */


/* Compute sorted pair target ranges after the projection and sorting kernels
 * Self leaves have negative sort starts and are deliberately left unchanged */
__global__ void gpu_prune_pair_targets(const struct gpu_sort_entry *sort_entries,
    struct gpu_leaf_sort_metadata *leaf_sorts, const struct gpu_target_pruning_reach *reaches,
    const struct gpu_sort_entry *cached_entries, const struct gpu_cached_leaf_sort_metadata *cached_leaves,
    const int leaf_count, const int block_size, int *leaf_block_counts) {
  const int leaf = blockIdx.x * blockDim.x + threadIdx.x;
  if (leaf >= leaf_count) return;
  struct gpu_leaf_sort_metadata metadata = leaf_sorts[leaf];
  if (metadata.ci_sort_start < 0 || metadata.cj_sort_start < 0) {
    leaf_block_counts[leaf] = -1;
    return;
  }
  const struct gpu_target_pruning_reach reach = reaches[leaf];
  const int ni = metadata.ci_sort_count;
  const int nj = metadata.cj_sort_count;
  if (ni <= 0 || nj <= 0) {
    metadata.ci_first = ni;
    metadata.cj_last = -1;
    leaf_block_counts[leaf] = 0;
    leaf_sorts[leaf] = metadata;
    return;
  }
  const struct gpu_cached_leaf_sort_metadata *cached = &cached_leaves[leaf];
  const int use_cached = gpu_cached_leaf_sort_available(cached_entries, cached);
  const struct gpu_sort_entry *entries = use_cached ? cached_entries : sort_entries;
  const int ci_sort_start = use_cached ? cached->ci_sort_start : metadata.ci_sort_start;
  const int cj_sort_start = use_cached ? cached->cj_sort_start : metadata.cj_sort_start;
  const float first_j = entries[cj_sort_start].d;
  const float last_i = entries[ci_sort_start + ni - 1].d;
  int first_i = ni;
  while (first_i > 0 && entries[ci_sort_start + first_i - 1].d + reach.ci_reach + metadata.dx_max - metadata.rshift > first_j) first_i--;
  int last_j = -1;
  while (last_j < nj - 1 && entries[cj_sort_start + last_j + 1].d - reach.cj_reach - metadata.dx_max + metadata.rshift < last_i) last_j++;
  metadata.ci_first = first_i;
  metadata.cj_last = last_j;
  metadata.max_reach = fmaxf(reach.ci_reach, reach.cj_reach);
  leaf_sorts[leaf] = metadata;
  const int targets = max(ni - first_i, last_j + 1);
  leaf_block_counts[leaf] = (targets + block_size - 1) / block_size;
}

#endif
