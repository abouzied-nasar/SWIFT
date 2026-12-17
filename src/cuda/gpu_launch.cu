/*******************************************************************************
 * This file is part of SWIFT.
 * Copyright (c) 2025 Abouzied M. A. Nasar (abouzied.nasar@manchester.ac.uk)
 *                    Mladen Ivkovic (mladen.ivkovic@durham.ac.uk)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published
 * by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 ******************************************************************************/

/*******************************************************************************
 * This file contains functions used to setup and execute GPU tasks from within
 * runner_main.c. Consider this a translator allowing .cu based functions to be
 * called from within runner_main.c
 ******************************************************************************/

/*TODO: Figure out why this only works when included from here.
 * When included in cuda_particle_kernels.cuh compiler complains with
 * error: this declaration may not have extern "C" linkage */
#include <cuda_pipeline.h>
/* Needs to be here as it has templates and can't have C linkage */
#include "gpu_direction_projection.cuh"
#include "gpu_direction_sort.cuh"
#include "gpu_target_pruning.cuh"
#include "gpu_block_schedule.cuh"

/* ifdef __cplusplus prevents name mangling. C code sees exact names
 of functions rather than mangled template names produced by C++ */
#ifdef __cplusplus
extern "C" {
#endif

/* Required header files */
#include "cuda_config.h"
#include "cuda_particle_kernels.cuh"
#include "gpu_launch.h"
#include <config.h>
#include <cuda.h>
/* #include <cuda_device_runtime_api.h> */
/* #include <cuda_profiler_api.h> */
/* #include <cuda_runtime.h> */

/**
 * @brief Launch the density computation on the GPU for a bundle of leaf cells.
 *
 * @param d_parts_send array on device containing particle data
 * @param d_parts_recv array on device to write results into
 * @param d_a current cosmological scale factor
 * @param d_H current Hubble constant
 * @param stream cuda stream to use
 * @param num_blockx_x number of thread blocks to use in x-dimension
 * @param num_blockx_y number of thread blocks to use in y-dimension
 * @param bundle_first_part index of first particle of this bundle in the
 * d_parts_* arrays
 * @param bundle_n_parts nr of particles in this bundle
 */
void gpu_launch_density(
    const struct gpu_part_send_d* __restrict__ d_parts_send,
    struct gpu_part_recv_d* __restrict__ d_parts_recv,
    const float d_a, const float d_H,
    int num_blocks_x,
    const int4* __restrict__ d_cell_i_j_start_end,
    const int4* __restrict__ d_block_leaf_id,
    const struct gpu_sort_entry* __restrict__ d_sort_entries,
    const struct gpu_leaf_sort_metadata* __restrict__ d_leaf_sort_metadata,
    const struct gpu_sort_entry *__restrict__ d_cached_sort_entries,
    const struct gpu_cached_leaf_sort_metadata *__restrict__ d_cached_leaf_sort_metadata,
    const double3 space_dim,
    cudaStream_t stream, const int tester_param){

	static_assert(
	    GPU_THREAD_BLOCK_SIZE > 0 &&
	    (GPU_THREAD_BLOCK_SIZE &
	     (GPU_THREAD_BLOCK_SIZE - 1)) == 0,
	    "GPU_THREAD_BLOCK_SIZE must be a power of two");
  /* Shared memory allocation. Need two tiles as another tile (1) is
   used for prefetching while tile 0 is used for computations and vice-versa*/
//  const size_t sh_mem = 2 * GPU_THREAD_BLOCK_SIZE * (sizeof(struct gpu_part_data_d));//(sizeof(float4) + sizeof(float4)); // 2048 bytes when TILE_J=64

  const size_t density_tiling_shared_bytes =
      2 * GPU_THREAD_BLOCK_SIZE * (sizeof(struct gpu_part_data_d));
  const size_t density_reduction_shared_bytes = GPU_THREAD_BLOCK_SIZE * sizeof(density_block_partial);

  const size_t sh_mem = density_tiling_shared_bytes > density_reduction_shared_bytes ?
		  density_tiling_shared_bytes : density_reduction_shared_bytes;

  cuda_kernel_density<<<num_blocks_x, GPU_THREAD_BLOCK_SIZE, sh_mem, stream>>>(
      d_parts_send, d_parts_recv, d_cell_i_j_start_end, d_block_leaf_id, d_sort_entries,
      d_leaf_sort_metadata, d_cached_sort_entries, d_cached_leaf_sort_metadata, space_dim, tester_param);

}

/**
 * @brief Launch the gradient computation on the GPU for a bundle of leaf cells.
 *
 * @param d_parts_send array on device containing particle data
 * @param d_parts_recv array on device to write results into
 * @param d_a current cosmological scale factor
 * @param d_H current Hubble constant
 * @param stream cuda stream to use
 * @param num_blockx_x number of thread blocks to use in x-dimension
 * @param num_blockx_y number of thread blocks to use in y-dimension
 * @param bundle_first_part index of first particle of this bundle in the
 * d_parts_* arrays
 * @param bundle_n_parts nr of particles in this bundle
 */
void gpu_launch_gradient(
    const struct gpu_part_send_g* __restrict__ d_parts_send,
    struct gpu_part_recv_g*      __restrict__ d_parts_recv,
    const float d_a, const float d_H,
    int num_blocks_x,
    const int4* __restrict__ d_cell_i_j_start_end,
    const int4* __restrict__ d_block_leaf_id,
    const struct gpu_sort_entry* __restrict__ d_sort_entries,
    const struct gpu_leaf_sort_metadata* __restrict__ d_leaf_sort_metadata,
    const struct gpu_sort_entry *__restrict__ d_cached_sort_entries,
    const struct gpu_cached_leaf_sort_metadata *__restrict__ d_cached_leaf_sort_metadata,
    const double3 space_dim,
    cudaStream_t stream, const int tester_param)
{

  static_assert(
	    GPU_THREAD_BLOCK_SIZE > 0 &&
	    (GPU_THREAD_BLOCK_SIZE &
	     (GPU_THREAD_BLOCK_SIZE - 1)) == 0,
	    "GPU_THREAD_BLOCK_SIZE must be a power of two");

  const size_t gradient_tiling_shared_bytes = 2 * GPU_THREAD_BLOCK_SIZE * sizeof(gpu_part_data_g);
  const size_t gradient_reduction_shared_bytes =
      GPU_THREAD_BLOCK_SIZE *
      sizeof(gradient_block_partial);

  const size_t sh_mem =
      gradient_tiling_shared_bytes >
      gradient_reduction_shared_bytes
          ? gradient_tiling_shared_bytes
          : gradient_reduction_shared_bytes;
	/* Shared memory allocation. Need two tiles as another tile (1) is
     used for prefetching while tile 0 is used for computations and vice-versa*/
//    const size_t sh_mem = 2 * GPU_THREAD_BLOCK_SIZE * sizeof(struct gpu_part_data_g);  // 3072 bytes when TILE_J=64

    cuda_kernel_gradient<<<num_blocks_x, GPU_THREAD_BLOCK_SIZE, sh_mem, stream>>>(
        d_parts_send, d_parts_recv, d_a, d_H,
        d_cell_i_j_start_end, d_block_leaf_id, d_sort_entries,
        d_leaf_sort_metadata, d_cached_sort_entries, d_cached_leaf_sort_metadata, space_dim, tester_param);
}

/**
 * @brief Launch the force computation on the GPU for a bundle of leaf cells.
 *
 * @param d_parts_send array on device containing particle data
 * @param d_parts_recv array on device to write results into
 * @param d_a current cosmological scale factor
 * @param d_H current Hubble constant
 * @param stream cuda stream to use
 * @param num_blockx_x number of thread blocks to use in x-dimension
 * @param num_blockx_y number of thread blocks to use in y-dimension
 * @param bundle_first_part index of first particle of this bundle in the
 * d_parts_* arrays
 * @param bundle_n_parts nr of particles in this bundle
 */
void gpu_launch_force(
    const struct gpu_part_send_f* __restrict__ d_parts_send,
    struct gpu_part_recv_f*      __restrict__ d_parts_recv,
    const float d_a, const float d_H,
    int num_blocks_x,
    const int4* __restrict__ d_cell_i_j_start_end,
    const int4* __restrict__ d_block_leaf_id,
    const struct gpu_sort_entry* __restrict__ d_sort_entries,
    const struct gpu_leaf_sort_metadata* __restrict__ d_leaf_sort_metadata,
    const struct gpu_sort_entry *__restrict__ d_cached_sort_entries,
    const struct gpu_cached_leaf_sort_metadata *__restrict__ d_cached_leaf_sort_metadata,
    const double3 space_dim,
    cudaStream_t stream, const int tester_param)
{

	static_assert(
	    (GPU_THREAD_BLOCK_SIZE &
	     (GPU_THREAD_BLOCK_SIZE - 1)) == 0,
	    "GPU_THREAD_BLOCK_SIZE must be a power of two");
	/* Shared memory allocation. Need two tiles as another tile (1) is
	     used for prefetching while tile 0 is used for computations and vice-versa*/
	const size_t original_shared_bytes =
	    2 * GPU_THREAD_BLOCK_SIZE * sizeof(struct gpu_part_data_f);
//	    (
//	        sizeof(double2) +
//	        sizeof(double2) +
//	        sizeof(float4)  +
//	        sizeof(float4)  +
//	        sizeof(float4)  +
//	        sizeof(int2)
//	    );

	const size_t reduction_shared_bytes =
	    GPU_THREAD_BLOCK_SIZE *
	    sizeof(force_block_partial);

	const size_t shmem =
	    max(original_shared_bytes, reduction_shared_bytes);

//    const size_t shmem = 2 * GPU_THREAD_BLOCK_SIZE * sizeof(struct gpu_part_data_f);

    cuda_kernel_force<<<num_blocks_x, GPU_THREAD_BLOCK_SIZE, shmem, stream>>>(
        d_parts_send, d_parts_recv, d_a, d_H,
        d_cell_i_j_start_end, d_block_leaf_id, d_sort_entries,
        d_leaf_sort_metadata, d_cached_sort_entries, d_cached_leaf_sort_metadata, space_dim, tester_param);
}

#ifdef __cplusplus
}
#endif

/* Generate directional projections for independently scheduled cell-direction jobs */
extern "C" cudaError_t gpu_launch_direction_projections_density(const struct gpu_part_send_d *parts,
    const struct gpu_direction_projection_job *jobs, int job_count, struct gpu_sort_entry *entries, cudaStream_t stream) {
  if (job_count <= 0) return cudaSuccess;
  gpu_generate_direction_projections<<<job_count, GPU_THREAD_BLOCK_SIZE, 0, stream>>>(parts, jobs, job_count, entries);
  return cudaGetLastError();
}

extern "C" cudaError_t gpu_launch_direction_projections_gradient(const struct gpu_part_send_g *parts,
    const struct gpu_direction_projection_job *jobs, int job_count, struct gpu_sort_entry *entries, cudaStream_t stream) {
  if (job_count <= 0) return cudaSuccess;
  gpu_generate_direction_projections<<<job_count, GPU_THREAD_BLOCK_SIZE, 0, stream>>>(parts, jobs, job_count, entries);
  return cudaGetLastError();
}

extern "C" cudaError_t gpu_launch_direction_projections_force(const struct gpu_part_send_f *parts,
    const struct gpu_direction_projection_job *jobs, int job_count, struct gpu_sort_entry *entries, cudaStream_t stream) {
  if (job_count <= 0) return cudaSuccess;
  gpu_generate_direction_projections<<<job_count, GPU_THREAD_BLOCK_SIZE, 0, stream>>>(parts, jobs, job_count, entries);
  return cudaGetLastError();
}

/* One cooperative CUDA block per unique cell-direction job */
__global__ void gpu_sort_direction_jobs(struct gpu_sort_entry *entries,
    struct gpu_sort_entry *scratch, const struct gpu_direction_projection_job *jobs, const int job_count) {
  const int job_id = blockIdx.x;
  if (job_id >= job_count) return;
  const struct gpu_direction_projection_job job = jobs[job_id];
  if (job.particle_count > 1)
    gpu_direction_cooperative_quicksort(entries + job.sort_start, scratch + job.sort_start, job.particle_count);
}

/* Sorting is ordered after projection generation on the same stream */
extern "C" cudaError_t gpu_launch_direction_sort(struct gpu_sort_entry *entries,
    struct gpu_sort_entry *scratch, const struct gpu_direction_projection_job *jobs,
    const int job_count, cudaStream_t stream) {
  if (job_count <= 0) return cudaSuccess;
  gpu_sort_direction_jobs<<<job_count, 128, 0, stream>>>(entries, scratch, jobs, job_count);
  return cudaGetLastError();
}

/* Calculate pair target ranges on the GPU after sorting in the same stream */
extern "C" cudaError_t gpu_launch_target_pruning(const struct gpu_sort_entry *entries,
    struct gpu_leaf_sort_metadata *leaf_sorts, const struct gpu_target_pruning_reach *reaches,
    const struct gpu_sort_entry *cached_entries, const struct gpu_cached_leaf_sort_metadata *cached_leaves,
    int leaf_count, int *leaf_block_counts, cudaStream_t stream) {
  if (leaf_count <= 0) return cudaSuccess;
  const int threads = 128;
  gpu_prune_pair_targets<<<(leaf_count + threads - 1) / threads, threads, 0, stream>>>(
      entries, leaf_sorts, reaches, cached_entries, cached_leaves, leaf_count, GPU_THREAD_BLOCK_SIZE, leaf_block_counts);
  return cudaGetLastError();
}

/* Compact pruned pair and unpruned self block mappings in stream order */
extern "C" cudaError_t gpu_launch_compact_block_schedule(const int *leaf_block_counts,
    const int *leaf_corner_flags, const int *self_block_counts,
    int leaf_count,
    int capacity, int4 *block_leaf_id, int *total_blocks, int *overflow, cudaStream_t stream) {
  if (leaf_count <= 0) return cudaSuccess;
  gpu_reset_block_schedule<<<1, 1, 0, stream>>>(total_blocks, overflow);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  gpu_compact_block_schedule<<<leaf_count, GPU_THREAD_BLOCK_SIZE, 0, stream>>>(leaf_block_counts,
      leaf_corner_flags, self_block_counts, leaf_count, capacity, block_leaf_id, total_blocks, overflow);
  return cudaGetLastError();
}
