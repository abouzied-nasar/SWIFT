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

/**
 * @file cuda/gpu_offload_data.c
 * @brief functions related to the gpu_offload_data struct, containing data
 * required for offloading
 */

#ifdef __cplusplus
extern "C" {
#endif

#include "gpu_offload_data.h"

#include "cuda_config.h"

#include "error.h"
#include "task.h"

#include <cuda.h>
#include <cuda_runtime.h>

/**
 * @brief initialise GPU data buffers (including their associated metadata)
 *
 * @param buf: the buffers to be initialised
 * @param params: global gpu packing parameters
 * @param send_struct_size: size of struct used for send arrays (both host and
 * device)
 * @param recv_struct_size: size of struct used for recv arrays (both host and
 * device)
 */
void gpu_data_buffers_init(struct gpu_offload_data *buf,
                           const struct gpu_global_pack_params *params,
                           const size_t send_struct_size,
                           const size_t recv_struct_size) {

  /* Grab some handles */
  /*TODO: Do this properly rather than set it to 1*/
  const size_t n_bundles = 1;//params->n_bundles;
  const size_t part_buffer_size = params->part_buffer_size;

  /* Initialise and set up metadata */
  struct gpu_pack_metadata *md = &(buf->md);
  gpu_pack_metadata_init(md, params);

  /* Now allocate arrays */
  cudaError_t cu_error;

  /* Now allocate memory for Buffer and GPU particle arrays */
  cu_error = cudaMalloc((void **)&buf->d_parts_send_d,
                        part_buffer_size * send_struct_size);
  swift_assert(cu_error == cudaSuccess);

  cu_error = cudaMalloc((void **)&buf->d_parts_recv_d,
                        part_buffer_size * recv_struct_size);
  swift_assert(cu_error == cudaSuccess);

  cu_error = cudaMallocHost((void **)&buf->parts_send_d,
                            part_buffer_size * send_struct_size);
  swift_assert(cu_error == cudaSuccess);

  cu_error = cudaMallocHost((void **)&buf->parts_recv_d,
                            part_buffer_size * recv_struct_size);
  swift_assert(cu_error == cudaSuccess);

  /* Create space for cuda events */
  buf->event_end = (cudaEvent_t *)malloc(n_bundles * sizeof(cudaEvent_t));

  for (size_t i = 0; i < n_bundles; i++) {
    cu_error = cudaEventCreate(&(buf->event_end[i]));
    swift_assert(cu_error == cudaSuccess);
  }

#ifdef SWIFT_DEBUG_CHECKS
  md->send_struct_size = send_struct_size;
  md->recv_struct_size = recv_struct_size;
#endif

  /* Now allocate arrays GPU-only metadata arrays*/

  /*Data required for unique sorting*/
  int size_of_cell_start_end = sizeof(int4) * params->cell_start_end_buffer_size;

  /*Allocate memory for cell start and end data on host*/
  cu_error = cudaMallocHost((void **)&buf->gpu_md.cell_i_j_start_end,
                            size_of_cell_start_end);
  swift_assert(cu_error == cudaSuccess);

  /*Allocate memory for cell start and end data on device*/
  cu_error = cudaMalloc((void **)&buf->gpu_md.d_cell_i_j_start_end,
                            size_of_cell_start_end);
  swift_assert(cu_error == cudaSuccess);

  /*Maximum number of CUDA blocks we require to work on an offload*/
  const size_t n_blocks = params->cuda_blockid_buffer_size;

  /*Allocate memory for array containing
   * leaf_computation_id for each cuda block*/
  cu_error = cudaMallocHost((void **)&buf->gpu_md.block_leaf_id,
                            n_blocks * sizeof(int4));
  swift_assert(cu_error == cudaSuccess);

  /*Repeat for device copy*/
  cu_error = cudaMalloc((void **)&buf->gpu_md.d_block_leaf_id,
                            n_blocks * sizeof(int4));
  swift_assert(cu_error == cudaSuccess);

  /* Each pair leaf requires ni + nj sort entries and ni + nj is at most
    *twice the particle count used to calculate number of CUDA blocks we need.
    *Still an estimate since we don't know how many parts will be in a
    *a cell, could be 10s or 1000s*/
  const size_t sort_buffer_size = 2 * n_blocks * GPU_THREAD_BLOCK_SIZE;

  /* Allocate host memory for compact directional sort entries */
  cu_error = cudaMallocHost(
      (void **)&buf->gpu_md.sort_entries,
      sort_buffer_size * sizeof(struct gpu_sort_entry));
  swift_assert(cu_error == cudaSuccess);

  /* At most two new cell-direction jobs per packed leaf */
  cu_error = cudaMallocHost((void **)&buf->gpu_md.direction_jobs,
      2 * params->leaf_buffer_size * sizeof(struct gpu_direction_job));
  swift_assert(cu_error == cudaSuccess);
  cu_error = cudaMalloc((void **)&buf->gpu_md.d_direction_jobs,
      2 * params->leaf_buffer_size * sizeof(struct gpu_direction_job));
  swift_assert(cu_error == cudaSuccess);

  const size_t leaf_capacity = params->leaf_buffer_size;
  cu_error = cudaMallocHost((void **)&buf->gpu_md.target_reaches, leaf_capacity * sizeof(struct gpu_target_pruning_reach));
  swift_assert(cu_error == cudaSuccess);
  cu_error = cudaMalloc((void **)&buf->gpu_md.d_target_reaches, leaf_capacity * sizeof(struct gpu_target_pruning_reach));
  swift_assert(cu_error == cudaSuccess);
  cu_error = cudaMallocHost((void **)&buf->gpu_md.leaf_corner_flags, leaf_capacity * sizeof(int));
  swift_assert(cu_error == cudaSuccess);
  cu_error = cudaMalloc((void **)&buf->gpu_md.d_leaf_corner_flags, leaf_capacity * sizeof(int));
  swift_assert(cu_error == cudaSuccess);
  cu_error = cudaMallocHost((void **)&buf->gpu_md.leaf_self_blocks, leaf_capacity * sizeof(int));
  swift_assert(cu_error == cudaSuccess);
  cu_error = cudaMalloc((void **)&buf->gpu_md.d_leaf_self_blocks, leaf_capacity * sizeof(int));
  swift_assert(cu_error == cudaSuccess);
  cu_error = cudaMalloc((void **)&buf->gpu_md.d_leaf_target_blocks, leaf_capacity * sizeof(int));
  swift_assert(cu_error == cudaSuccess);
  cu_error = cudaMalloc((void **)&buf->gpu_md.d_total_blocks, sizeof(int));
  swift_assert(cu_error == cudaSuccess);
  cu_error = cudaMalloc((void **)&buf->gpu_md.d_schedule_overflow, sizeof(int));
  swift_assert(cu_error == cudaSuccess);

  /* Allocate one sort metadata entry per leaf computation */
  cu_error = cudaMallocHost(
      (void **)&buf->gpu_md.leaf_sort_metadata,
      params->leaf_buffer_size *
          sizeof(struct gpu_leaf_sort_metadata));
  swift_assert(cu_error == cudaSuccess);

  /* Allocate device memory for the compact directional sort entries */
  cu_error = cudaMalloc(
      (void **)&buf->gpu_md.d_sort_entries,
      sort_buffer_size * sizeof(struct gpu_sort_entry));
  swift_assert(cu_error == cudaSuccess);

  /* Cooperative sorting needs one disjoint scratch entry per sort entry */
  cu_error = cudaMalloc((void **)&buf->gpu_md.d_sort_scratch,
      sort_buffer_size * sizeof(struct gpu_sort_entry));
  swift_assert(cu_error == cudaSuccess);

  /* Match the leaf capacity and lifetime of the existing sort metadata */
  const size_t cached_metadata_bytes = (size_t)params->leaf_buffer_size * sizeof(struct gpu_cached_leaf_sort_metadata);
  cu_error = cudaMallocHost((void **)&buf->gpu_md.cached_leaf_sort_metadata, cached_metadata_bytes);
  if (cu_error != cudaSuccess) error("CUDA cached leaf sort host allocation failed: %s", cudaGetErrorString(cu_error));
  cu_error = cudaMalloc((void **)&buf->gpu_md.d_cached_leaf_sort_metadata, cached_metadata_bytes);
  if (cu_error != cudaSuccess) error("CUDA cached leaf sort device allocation failed: %s", cudaGetErrorString(cu_error));

  /* Allocate device memory for the sort metadata of each leaf computation */
  cu_error = cudaMalloc(
      (void **)&buf->gpu_md.d_leaf_sort_metadata,
      params->leaf_buffer_size *
          sizeof(struct gpu_leaf_sort_metadata));
  swift_assert(cu_error == cudaSuccess);

}

/**
 * @brief perform the initialisations required at the start of each step
 */
void gpu_data_buffers_init_step(struct gpu_offload_data *buf) {

  struct gpu_pack_metadata *md = &buf->md;
  gpu_pack_metadata_init_step(md);
  gpu_data_buffers_reset(buf);
}

/**
 * @brief reset (zero out) the data buffers.
 */
void gpu_data_buffers_reset(struct gpu_offload_data *buf) {

#ifdef SWIFT_DEBUG_CHECKS

  /* In principle, if our book-keeping is correct, we shouldn't ever
   * need to zero out the contents. So we don't do it outside of debug
   * mode. */

  const struct gpu_global_pack_params pars = buf->md.params;
  const struct gpu_pack_metadata md = buf->md;

  memset(buf->parts_send_d, 0, pars.part_buffer_size * md.send_struct_size);
  memset(buf->parts_recv_d, 0, pars.part_buffer_size * md.recv_struct_size);

  /* Can't do this from the host side, would need to launch cuda kernel
   * We can actually. cudaMemSet() */
  /* initialise to just some meaningless value to silence the compiler */
//  cudaError_t cu_error = cudaErrorMemoryAllocation;
//
//  cu_error =
//      cudaMemset(&buf->d_parts_send_d,
//      0, pars.part_buffer_size * md.send_struct_size);
//  swift_assert(cu_error == cudaSuccess);
//
//  cu_error =
//      cudaMemset(&buf->d_parts_recv_d,
//      0, pars.part_buffer_size * md.recv_struct_size);
//  swift_assert(cu_error == cudaSuccess);

#endif
}

/**
 * @brief Free everything you allocated.
 */
void gpu_data_buffers_free(struct gpu_offload_data *buf) {

  struct gpu_pack_metadata *md = &(buf->md);
  gpu_pack_metadata_free(md);

  cudaError_t cu_error = cudaErrorMemoryAllocation;

  cu_error = cudaFree(buf->d_parts_send_d);
  swift_assert(cu_error == cudaSuccess);

  cu_error = cudaFree(buf->d_parts_recv_d);
  swift_assert(cu_error == cudaSuccess);

  cu_error = cudaFreeHost(buf->parts_send_d);
  swift_assert(cu_error == cudaSuccess);

  cu_error = cudaFreeHost(buf->parts_recv_d);
  swift_assert(cu_error == cudaSuccess);

  free((void *)buf->event_end);

  cu_error = cudaFreeHost(buf->gpu_md.direction_jobs);
  swift_assert(cu_error == cudaSuccess);
  cu_error = cudaFree(buf->gpu_md.d_direction_jobs);
  swift_assert(cu_error == cudaSuccess);

  cudaFreeHost(buf->gpu_md.target_reaches);
  cudaFree(buf->gpu_md.d_target_reaches);
  cudaFreeHost(buf->gpu_md.leaf_corner_flags);
  cudaFree(buf->gpu_md.d_leaf_corner_flags);
  cudaFreeHost(buf->gpu_md.leaf_self_blocks);
  cudaFree(buf->gpu_md.d_leaf_self_blocks);
  cudaFree(buf->gpu_md.d_leaf_target_blocks);
  cudaFree(buf->gpu_md.d_total_blocks);
  cudaFree(buf->gpu_md.d_schedule_overflow);

  cu_error = cudaFreeHost(buf->gpu_md.sort_entries);
  swift_assert(cu_error == cudaSuccess);

  cu_error = cudaFreeHost(buf->gpu_md.leaf_sort_metadata);
  swift_assert(cu_error == cudaSuccess);

  cu_error = cudaFree(buf->gpu_md.d_sort_scratch);
  swift_assert(cu_error == cudaSuccess);

  cu_error = cudaFree(buf->gpu_md.d_sort_entries);
  swift_assert(cu_error == cudaSuccess);

  cu_error = cudaFreeHost(buf->gpu_md.cached_leaf_sort_metadata);
  if (cu_error != cudaSuccess) error("CUDA cached leaf sort host free failed: %s", cudaGetErrorString(cu_error));
  cu_error = cudaFree(buf->gpu_md.d_cached_leaf_sort_metadata);
  if (cu_error != cudaSuccess) error("CUDA cached leaf sort device free failed: %s", cudaGetErrorString(cu_error));

  cu_error = cudaFree(buf->gpu_md.d_leaf_sort_metadata);
  swift_assert(cu_error == cudaSuccess);
}

#ifdef __cplusplus
}
#endif
