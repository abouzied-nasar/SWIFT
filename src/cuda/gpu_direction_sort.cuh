#ifndef CUDA_GPU_DIRECTION_SORT_CUH
#define CUDA_GPU_DIRECTION_SORT_CUH

#include "gpu_sort_structs.h"

/* Compare projections with deterministic packed-index tie breaking */
__device__ __forceinline__ int gpu_direction_sort_less(const struct gpu_sort_entry a, const struct gpu_sort_entry b) {
  return a.d < b.d || (a.d == b.d && a.i < b.i);
}

/* Retain selection sort for small partitions */
__device__ __forceinline__ void gpu_direction_selection_sort(struct gpu_sort_entry *entries, int first, int last) {
  for (int i = first; i < last; i++) {
    int smallest = i;
    for (int j = i + 1; j <= last; j++)
      if (gpu_direction_sort_less(entries[j], entries[smallest])) smallest = j;
    const struct gpu_sort_entry tmp = entries[i];
    entries[i] = entries[smallest];
    entries[smallest] = tmp;
  }
}

/* Median of three under the same total ordering used by partitioning */
__device__ __forceinline__ int gpu_direction_median_pivot(const struct gpu_sort_entry *entries, const int first, const int last) {
  const int middle = first + (last - first) / 2;
  const struct gpu_sort_entry a = entries[first];
  const struct gpu_sort_entry b = entries[middle];
  const struct gpu_sort_entry c = entries[last];
  if (gpu_direction_sort_less(a, b)) {
    if (gpu_direction_sort_less(b, c)) return middle;
    return gpu_direction_sort_less(a, c) ? last : first;
  }
  if (gpu_direction_sort_less(a, c)) return first;
  return gpu_direction_sort_less(b, c) ? last : middle;
}

/* Cooperatively partition one cell-direction list using a parallel block scan
 * Requires exactly 128 threads per block, as used by gpu_launch_direction_sort
 * All threads execute every barrier, including those with no input elements */
__device__ __forceinline__ void gpu_direction_cooperative_quicksort(struct gpu_sort_entry *entries,
    struct gpu_sort_entry *scratch, const int count) {
  __shared__ int stack_first[64];
  __shared__ int stack_last[64];
  __shared__ int stack_size;
  __shared__ int first;
  __shared__ int last;
  __shared__ int active;
  __shared__ int pivot_index;
  __shared__ int partition_left;
  __shared__ int left_count[128];
  __shared__ int right_count[128];
  __shared__ int left_offset[128];
  __shared__ int right_offset[128];
  __shared__ struct gpu_sort_entry pivot;

  if (threadIdx.x == 0) {
    stack_size = count > 1 ? 1 : 0;
    stack_first[0] = 0;
    stack_last[0] = count - 1;
  }
  __syncthreads();

  while (1) {
    if (threadIdx.x == 0) {
      active = stack_size > 0;
      if (active) {
        stack_size--;
        first = stack_first[stack_size];
        last = stack_last[stack_size];
        pivot_index = gpu_direction_median_pivot(entries, first, last);
        pivot = entries[pivot_index];
      }
    }
    __syncthreads();
    if (!active) break;

    const int length = last - first + 1;
    if (length <= 16) {
      if (threadIdx.x == 0) gpu_direction_selection_sort(entries, first, last);
      __syncthreads();
      continue;
    }

    int less = 0;
    int greater = 0;
    for (int k = first + threadIdx.x; k <= last; k += blockDim.x) {
      if (k == pivot_index) continue;
      if (gpu_direction_sort_less(entries[k], pivot)) less++;
      else greater++;
    }
    left_count[threadIdx.x] = less;
    right_count[threadIdx.x] = greater;
    __syncthreads();

    /* Inclusive Hillis-Steele scans, then convert to exclusive offsets
     * Both arrays are updated in parallel with a barrier between steps */
    for (int stride = 1; stride < 128; stride *= 2) {
      const int left_add = threadIdx.x >= stride ? left_count[threadIdx.x - stride] : 0;
      const int right_add = threadIdx.x >= stride ? right_count[threadIdx.x - stride] : 0;
      __syncthreads();
      left_count[threadIdx.x] += left_add;
      right_count[threadIdx.x] += right_add;
      __syncthreads();
    }
    if (threadIdx.x == 0) partition_left = left_count[127];
    left_offset[threadIdx.x] = threadIdx.x == 0 ? 0 : left_count[threadIdx.x - 1];
    right_offset[threadIdx.x] = threadIdx.x == 0 ? 0 : right_count[threadIdx.x - 1];
    __syncthreads();

    int write_left = left_offset[threadIdx.x];
    int write_right = right_offset[threadIdx.x];
    for (int k = first + threadIdx.x; k <= last; k += blockDim.x) {
      if (k == pivot_index) continue;
      const struct gpu_sort_entry entry = entries[k];
      if (gpu_direction_sort_less(entry, pivot)) scratch[first + write_left++] = entry;
      else scratch[first + partition_left + 1 + write_right++] = entry;
    }
    if (threadIdx.x == 0) scratch[first + partition_left] = pivot;
    __syncthreads();

    for (int k = first + threadIdx.x; k <= last; k += blockDim.x) entries[k] = scratch[k];
    __syncthreads();

    if (threadIdx.x == 0) {
      const int middle = first + partition_left;
      const int left_length = middle - first;
      const int right_length = last - middle;
      if (left_length > right_length) {
        if (left_length > 1) {
          stack_first[stack_size] = first;
          stack_last[stack_size++] = middle - 1;
        }
        if (right_length > 1) {
          stack_first[stack_size] = middle + 1;
          stack_last[stack_size++] = last;
        }
      } else {
        if (right_length > 1) {
          stack_first[stack_size] = middle + 1;
          stack_last[stack_size++] = last;
        }
        if (left_length > 1) {
          stack_first[stack_size] = first;
          stack_last[stack_size++] = middle - 1;
        }
      }
    }
    __syncthreads();
  }
}

#endif
