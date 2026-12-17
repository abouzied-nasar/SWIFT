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
#ifndef CUDA_GPU_LAUNCH_H
#define CUDA_GPU_LAUNCH_H

#ifdef __cplusplus
extern "C" {
#endif
#include "gpu_part_structs.h"

#include <cuda_runtime.h>

/* Device job descriptors are defined in gpu_direction_projection.cuh */
struct gpu_direction_projection_job;
struct gpu_cached_leaf_sort_metadata;

cudaError_t gpu_launch_compact_block_schedule(const int *leaf_block_counts,
    const int *leaf_corner_flags, const int *self_block_counts,
    int leaf_count,
    int capacity, int4 *block_leaf_id, int *total_blocks, int *overflow, cudaStream_t stream);

struct gpu_target_pruning_reach;
cudaError_t gpu_launch_target_pruning(const struct gpu_sort_entry *entries,
    struct gpu_leaf_sort_metadata *leaf_sorts, const struct gpu_target_pruning_reach *reaches,
    const struct gpu_sort_entry *cached_entries, const struct gpu_cached_leaf_sort_metadata *cached_leaves,
    int leaf_count, int *leaf_block_counts, cudaStream_t stream);

cudaError_t gpu_launch_direction_sort(struct gpu_sort_entry *entries,
    struct gpu_sort_entry *scratch, const struct gpu_direction_projection_job *jobs,
    int job_count, cudaStream_t stream);

cudaError_t gpu_launch_direction_projections_density(const struct gpu_part_send_d *parts,
    const struct gpu_direction_projection_job *jobs, int job_count, struct gpu_sort_entry *entries, cudaStream_t stream);
cudaError_t gpu_launch_direction_projections_gradient(const struct gpu_part_send_g *parts,
    const struct gpu_direction_projection_job *jobs, int job_count, struct gpu_sort_entry *entries, cudaStream_t stream);
cudaError_t gpu_launch_direction_projections_force(const struct gpu_part_send_f *parts,
    const struct gpu_direction_projection_job *jobs, int job_count, struct gpu_sort_entry *entries, cudaStream_t stream);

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
    cudaStream_t stream, const int tester_param);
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
    cudaStream_t stream, const int tester_param);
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
    cudaStream_t stream, const int tester_param);

#ifdef __cplusplus
}
#endif

#endif  // CUDA_GPU_LAUNCH_H
