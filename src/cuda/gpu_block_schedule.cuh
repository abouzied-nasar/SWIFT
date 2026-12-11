#ifndef CUDA_GPU_BLOCK_SCHEDULE_CUH
#define CUDA_GPU_BLOCK_SCHEDULE_CUH

#include "gpu_sort_structs.h"

/* Construct compact block mappings in leaf order
 * Self leaves retain their conservative block count supplied by packing
 * Pair leaves use pruned target counts, but retain the source-parallel
 * block requirement when the interaction kernel can select that path */
__global__ void gpu_compact_block_schedule(const int *leaf_block_counts,
    const int *leaf_corner_flags, const int *self_block_counts,
    const int *source_parallel_counts, const int leaf_count, const int capacity,
    int4 *block_leaf_id, int *total_blocks, int *overflow) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int offset = 0;
  for (int leaf = 0; leaf < leaf_count; leaf++) {
    const int target_count = leaf_block_counts[leaf];
    const int count = target_count < 0 ? self_block_counts[leaf] : max(target_count, source_parallel_counts[leaf]);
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
