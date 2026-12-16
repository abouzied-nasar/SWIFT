#ifndef CUDA_GPU_DIRECTION_JOBS_H
#define CUDA_GPU_DIRECTION_JOBS_H

/* CPU-side job descriptor with the same layout as the CUDA projection descriptor */
struct gpu_direction_job {
  int packed_start;
  int particle_count;
  int sort_start;
  int sid;
};

/* Deduplicate by unique packed-cell offset and direction within a batch
 * Returns the existing job index, or appends one if capacity permits
 * Negative results indicate invalid input or insufficient capacity */
static inline int gpu_direction_job_add(struct gpu_direction_job *jobs, const int count,
    const int capacity, const int packed_start, const int particle_count, const int sort_start, const int sid) {
  if (jobs == 0 || count < 0 || capacity < 0 || packed_start < 0 || particle_count <= 0 || sort_start < 0 || sid < 0 || sid >= 13) return -1;
  for (int k = 0; k < count; k++) {
    if (jobs[k].packed_start == packed_start && jobs[k].sid == sid) {
      if (jobs[k].particle_count != particle_count) return -1;
      return k;
    }
  }
  if (count >= capacity) return -1;
  jobs[count].packed_start = packed_start;
  jobs[count].particle_count = particle_count;
  jobs[count].sort_start = sort_start;
  jobs[count].sid = sid;
  return count;
}

#endif
