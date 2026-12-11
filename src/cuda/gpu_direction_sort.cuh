#ifndef CUDA_GPU_DIRECTION_SORT_CUH
#define CUDA_GPU_DIRECTION_SORT_CUH

#include "gpu_sort_structs.h"

/* Compare projection values with deterministic particle-index tie breaking */
__device__ __forceinline__ int gpu_direction_sort_less(const struct gpu_sort_entry a, const struct gpu_sort_entry b) {
  return a.d < b.d || (a.d == b.d && a.i < b.i);
}

/* Selection sort is used for small partitions */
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

/* In-place quicksort with bounded recursion and selection-sort leaves */
__device__ __forceinline__ void gpu_direction_quicksort(struct gpu_sort_entry *entries, int first, int last) {
  while (last - first > 15) {
    const struct gpu_sort_entry pivot = entries[first + (last - first) / 2];
    int i = first;
    int j = last;
    while (i <= j) {
      while (gpu_direction_sort_less(entries[i], pivot)) i++;
      while (gpu_direction_sort_less(pivot, entries[j])) j--;
      if (i <= j) {
        const struct gpu_sort_entry tmp = entries[i];
        entries[i] = entries[j];
        entries[j] = tmp;
        i++;
        j--;
      }
    }
    if (j - first < last - i) {
      if (first < j) gpu_direction_quicksort(entries, first, j);
      first = i;
    } else {
      if (i < last) gpu_direction_quicksort(entries, i, last);
      last = j;
    }
  }
  if (first < last) gpu_direction_selection_sort(entries, first, last);
}

#endif
