#ifndef CUDA_GPU_BLOCK_SCHEDULE_CUH
#define CUDA_GPU_BLOCK_SCHEDULE_CUH

#include "gpu_sort_structs.h"

/* Initialise the compact schedule in the same stream as the pruning kernels */
__global__ void gpu_reset_block_schedule(int *total_blocks, int *overflow) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *total_blocks = 0;
    *overflow = 0;
  }
}

/* Schedule independent leaves in parallel, then write their block mappings
 * The atomic reservation guarantees non-overlapping ranges without a scan
 * Leaf ordering is not required: mapping.y records the first block of each leaf */
__global__ void gpu_compact_block_schedule(const int *leaf_block_counts,
    const int *leaf_corner_flags, const int *self_block_counts,
    const int leaf_count, const int capacity,
    int4 *block_leaf_id, int *total_blocks, int *overflow) {
  const int leaf = blockIdx.x;
  if (leaf >= leaf_count) return;
  __shared__ int offset;
  __shared__ int count;
  if (threadIdx.x == 0) {
    const int targets = leaf_block_counts[leaf];
    count = targets < 0 ? self_block_counts[leaf] : targets;
    if (count < 0 || count > capacity) {
      atomicExch(overflow, 1);
      count = 0;
    }
    offset = count > 0 ? atomicAdd(total_blocks, count) : 0;
    if (count > capacity - offset) atomicExch(overflow, 1);
  }
  __syncthreads();
  if (count > capacity - offset) return;
  for (int b = threadIdx.x; b < count; b += blockDim.x) {
    int4 mapping;
    mapping.x = leaf;
    mapping.y = offset;
    mapping.z = leaf_corner_flags[leaf];
    mapping.w = 0;
    block_leaf_id[offset + b] = mapping;
  }
}

#endif
