#ifndef CUDA_GPU_DIRECTION_PROJECTION_CUH
#define CUDA_GPU_DIRECTION_PROJECTION_CUH

#include "gpu_part_structs.h"
#include "gpu_sort_structs.h"

/* One work item identifies a unique packed cell and one of SWIFT's 13 directions */
struct gpu_direction_projection_job {
  int packed_start;
  int particle_count;
  int sort_start;
  int sid;
};

/* Use SWIFT's double-precision direction constants before storing float projections */
__device__ __constant__ double gpu_direction_vectors[13][3] = {
    {0.5773502691896258, 0.5773502691896258, 0.5773502691896258},
    {0.7071067811865475, 0.7071067811865475, 0.0},
    {0.5773502691896258, 0.5773502691896258, -0.5773502691896258},
    {0.7071067811865475, 0.0, 0.7071067811865475},
    {1.0, 0.0, 0.0},
    {0.7071067811865475, 0.0, -0.7071067811865475},
    {0.5773502691896258, -0.5773502691896258, 0.5773502691896258},
    {0.7071067811865475, -0.7071067811865475, 0.0},
    {0.5773502691896258, -0.5773502691896258, -0.5773502691896258},
    {0.0, 0.7071067811865475, 0.7071067811865475},
    {0.0, 1.0, 0.0},
    {0.0, 0.7071067811865475, -0.7071067811865475},
    {0.0, 0.0, 1.0}
};

/* Generate projection and absolute packed index without reading cell-position sentinels */
template <typename PartSend>
__global__ void gpu_generate_direction_projections(const PartSend *parts, const struct gpu_direction_projection_job *jobs,
    const int job_count, struct gpu_sort_entry *entries) {
  const int job_id = blockIdx.x;
  if (job_id >= job_count) return;
  const struct gpu_direction_projection_job job = jobs[job_id];
  if (job.sid < 0 || job.sid >= 13 || job.particle_count <= 0) return;
  for (int k = threadIdx.x; k < job.particle_count; k += blockDim.x) {
    const int packed_id = job.packed_start + k;
    const double2 xy = parts[packed_id].p_data.x_y;
    const double2 zh = parts[packed_id].p_data.z_h;
    const double d = xy.x * gpu_direction_vectors[job.sid][0] + xy.y * gpu_direction_vectors[job.sid][1] + zh.x * gpu_direction_vectors[job.sid][2];
    entries[job.sort_start + k].d = (float)d;
    entries[job.sort_start + k].i = packed_id;
  }
}

#endif
