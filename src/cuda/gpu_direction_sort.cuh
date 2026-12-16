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

/* Inclusive warp scan without shared-memory barriers */
__device__ __forceinline__ int gpu_direction_warp_scan(int value) {
  const int lane = threadIdx.x & 31;
  for (int delta = 1; delta < 32; delta *= 2) {
    const int previous = __shfl_up_sync(0xffffffffu, value, delta);
    if (lane >= delta) value += previous;
  }
  return value;
}

/* Alternate input/output buffers while using warp scans for partition offsets
 * Requires 128 threads per block, four complete warps and disjoint job buffers */
__device__ __forceinline__ void gpu_direction_cooperative_quicksort(struct gpu_sort_entry *entries,
    struct gpu_sort_entry *scratch, const int count) {
  __shared__ int stack_first[64];
  __shared__ int stack_last[64];
  __shared__ int stack_source_scratch[64];
  __shared__ int stack_size;
  __shared__ int first;
  __shared__ int last;
  __shared__ int active;
  __shared__ int source_scratch;
  __shared__ int pivot_index;
  __shared__ int partition_left;
  __shared__ int warp_left_totals[4];
  __shared__ int warp_right_totals[4];
  __shared__ int warp_left_bases[4];
  __shared__ int warp_right_bases[4];
  __shared__ struct gpu_sort_entry pivot;

  if (threadIdx.x == 0) {
    stack_size = count > 1 ? 1 : 0;
    stack_first[0] = 0;
    stack_last[0] = count - 1;
    stack_source_scratch[0] = 0;
  }
  __syncthreads();

  while (1) {
    if (threadIdx.x == 0) {
      active = stack_size > 0;
      if (active) {
        stack_size--;
        first = stack_first[stack_size];
        last = stack_last[stack_size];
        source_scratch = stack_source_scratch[stack_size];
        const struct gpu_sort_entry *source = source_scratch ? scratch : entries;
        pivot_index = gpu_direction_median_pivot(source, first, last);
        pivot = source[pivot_index];
      }
    }
    __syncthreads();
    if (!active) break;

    struct gpu_sort_entry *source = source_scratch ? scratch : entries;
    struct gpu_sort_entry *destination = source_scratch ? entries : scratch;
    const int length = last - first + 1;
    if (length <= 16) {
      if (threadIdx.x == 0) gpu_direction_selection_sort(source, first, last);
      __syncthreads();
      if (source_scratch) {
        for (int k = first + threadIdx.x; k <= last; k += blockDim.x) entries[k] = scratch[k];
      }
      __syncthreads();
      continue;
    }

    int less = 0;
    int greater = 0;
    for (int k = first + threadIdx.x; k <= last; k += blockDim.x) {
      if (k == pivot_index) continue;
      if (gpu_direction_sort_less(source[k], pivot)) less++;
      else greater++;
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int left_scan = gpu_direction_warp_scan(less);
    const int right_scan = gpu_direction_warp_scan(greater);
    if (lane == 31) {
      warp_left_totals[warp] = left_scan;
      warp_right_totals[warp] = right_scan;
    }
    __syncthreads();

    /* Four warp totals are scanned by one warp, then broadcast via shared memory */
    if (warp == 0) {
      const int left_total = lane < 4 ? warp_left_totals[lane] : 0;
      const int right_total = lane < 4 ? warp_right_totals[lane] : 0;
      const int left_prefix = gpu_direction_warp_scan(left_total);
      const int right_prefix = gpu_direction_warp_scan(right_total);
      if (lane < 4) {
        warp_left_bases[lane] = left_prefix - left_total;
        warp_right_bases[lane] = right_prefix - right_total;
      }
      if (lane == 3) partition_left = left_prefix;
    }
    __syncthreads();

    int write_left = warp_left_bases[warp] + left_scan - less;
    int write_right = warp_right_bases[warp] + right_scan - greater;
    for (int k = first + threadIdx.x; k <= last; k += blockDim.x) {
      if (k == pivot_index) continue;
      const struct gpu_sort_entry entry = source[k];
      if (gpu_direction_sort_less(entry, pivot)) destination[first + write_left++] = entry;
      else destination[first + partition_left + 1 + write_right++] = entry;
    }
    if (threadIdx.x == 0) destination[first + partition_left] = pivot;
    __syncthreads();

    /* The pivot is final and must reside in the interaction buffer */
    if (threadIdx.x == 0 && !source_scratch) entries[first + partition_left] = pivot;
    __syncthreads();

    if (threadIdx.x == 0) {
      const int middle = first + partition_left;
      const int left_length = middle - first;
      const int right_length = last - middle;
      const int next_source_scratch = !source_scratch;
      if (left_length > right_length) {
        if (left_length > 1) {
          stack_first[stack_size] = first;
          stack_last[stack_size] = middle - 1;
          stack_source_scratch[stack_size++] = next_source_scratch;
        } else if (left_length == 1 && next_source_scratch) entries[first] = destination[first];
        if (right_length > 1) {
          stack_first[stack_size] = middle + 1;
          stack_last[stack_size] = last;
          stack_source_scratch[stack_size++] = next_source_scratch;
        } else if (right_length == 1 && next_source_scratch) entries[last] = destination[last];
      } else {
        if (right_length > 1) {
          stack_first[stack_size] = middle + 1;
          stack_last[stack_size] = last;
          stack_source_scratch[stack_size++] = next_source_scratch;
        } else if (right_length == 1 && next_source_scratch) entries[last] = destination[last];
        if (left_length > 1) {
          stack_first[stack_size] = first;
          stack_last[stack_size] = middle - 1;
          stack_source_scratch[stack_size++] = next_source_scratch;
        } else if (left_length == 1 && next_source_scratch) entries[first] = destination[first];
      }
    }
    __syncthreads();
  }
}

#endif
