#ifndef CUDA_GPU_SORT_CACHE_KERNELS_CUH
#define CUDA_GPU_SORT_CACHE_KERNELS_CUH

#include "gpu_sort_structs.h"

/* Persistent entries contain a cell-local index, not a runner packed index
 * The caller must establish cache validity and cross-stream dependencies */
struct gpu_cached_sort_entry {
  float d;
  int local_index;
};

/* Copy a sorted runner list into a persistent cell-direction slot
 * This must only run after sorting has completed on the producing stream */
__global__ void gpu_store_sorted_cell(const struct gpu_sort_entry *sorted,
    struct gpu_cached_sort_entry *cache, const int sorted_start, const int packed_start,
    const int cache_start, const int count) {
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += blockDim.x * gridDim.x) {
    const struct gpu_sort_entry entry = sorted[sorted_start + k];
    cache[cache_start + k].d = entry.d;
    cache[cache_start + k].local_index = entry.i - packed_start;
  }
}

/* Materialise cached sorting into the current runner's packed index space
 * The caller must ensure the cell's particle membership and positions match */
__global__ void gpu_load_sorted_cell(const struct gpu_cached_sort_entry *cache,
    struct gpu_sort_entry *sorted, const int cache_start, const int sorted_start,
    const int packed_start, const int count) {
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += blockDim.x * gridDim.x) {
    const struct gpu_cached_sort_entry entry = cache[cache_start + k];
    sorted[sorted_start + k].d = entry.d;
    sorted[sorted_start + k].i = packed_start + entry.local_index;
  }
}

#endif
