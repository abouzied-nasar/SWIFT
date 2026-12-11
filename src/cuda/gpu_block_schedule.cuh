#ifndef CUDA_GPU_BLOCK_SCHEDULE_CUH
#define CUDA_GPU_BLOCK_SCHEDULE_CUH

#include "gpu_sort_structs.h"

/* Construct compact block mappings in leaf order
 * Self leaves retain their conservative block count supplied by packing
 * Pair leaves use the target-pruning result when target parallelism is valid
 * The caller must supply a conservative count for source-parallel pair leaves */
__global__ void gpu_compact_block_schedule(const int *leaf_block_counts,
    const int *leaf_corner_flags, const int *self_block_counts, const int leaf_count, const int capacity,
    int4 *block_leaf_id, int *total_blocks, int *overflow) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int offset = 0;
  for (int leaf = 0; leaf < leaf_count; leaf++) {
    const int count = leaf_block_counts[leaf] < 0 ? self_block_counts[leaf] : leaf_block_counts[leaf];
    if (count < 0 || count > capacity - offset) {
      *overflow = 1;
      *total_blocks = 0;
      return;
    }
    for (int b = 0; b < count; b++) {
      int4 mapping;
      mapping.x = leaf;
      mapping.y = offset;
      mapping.z = leaf_corner_flags[leaf];
      mapping.w = 0;
      block_leaf_id[offset + b] = mapping;
    }
    offset += count;
  }
  *overflow = 0;
  *total_blocks = offset;
}

#endif
