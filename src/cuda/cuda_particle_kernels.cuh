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
#ifndef CUDA_PARTICLE_KERNELS_CUH
#define CUDA_PARTICLE_KERNELS_CUH

/**
 * @file cuda/cuda_particle_kernels.cuh
 * @brief contains the actual particle interaction kernels executed on device
 * TODO: This needs to become SPH flavour specific. Currently contains SPHENIX.
 */

#ifdef __cplusplus
extern "C" {
#endif

#include "cuda_config.h"
#include "device_functions.cuh"
#include "gpu_part_structs.h"
#include "gpu_sort_structs.h"
#include "inline.h"

#include <config.h>
#include <stdio.h>
#include <cfloat>
#include <limits.h>

#define GPU_DENSITY_SMALL_SORT_SIZE 128

#ifdef __cplusplus
}
#endif

/**
 * @brief Generate density directional sort keys, values and segment offsets
 *
 * @param d_parts_send Packed density particle data
 * @param d_sort_requests Compact directional sort requests
 * @param d_sort_keys Input projection keys for the segmented sort
 * @param d_sort_values Input packed particle indices for the segmented sort
 * @param d_sort_offsets Contiguous segmented sort boundaries
 * @param n_sort_requests Number of unique directional sort requests
 */
template <typename PartSend>
__global__ void cuda_kernel_prepare_directional_sort_inputs(
    const PartSend *__restrict__ d_parts_send,
    const struct gpu_sort_request *__restrict__ d_sort_requests,
    float *__restrict__ d_sort_keys_in,
    int *__restrict__ d_sort_values_in,
    float *__restrict__ d_sort_keys_out,
    int *__restrict__ d_sort_values_out,
    int *__restrict__ d_sort_offsets,
	int *__restrict__ d_sort_begin_offsets,
	int *__restrict__ d_sort_end_offsets,
    const int n_sort_requests) {

  const int request_id = blockIdx.x;
  if (request_id >= n_sort_requests) return;

  const struct gpu_sort_request request = d_sort_requests[request_id];
  const int tid = threadIdx.x;

  if (tid == 0) {
    d_sort_offsets[request_id] = request.sort_start;
    if (request_id == n_sort_requests - 1) d_sort_offsets[n_sort_requests] = request.sort_start + request.count;

    /* Skip small segments in CUB as they are already sorted */
    d_sort_begin_offsets[request_id] = request.sort_start;
    d_sort_end_offsets[request_id] = request.count <= GPU_DENSITY_SMALL_SORT_SIZE ?
    		request.sort_start : request.sort_start + request.count;
  }

  if (request.count <= GPU_DENSITY_SMALL_SORT_SIZE) {
    __shared__ float s_keys[GPU_DENSITY_SMALL_SORT_SIZE];
    __shared__ int s_values[GPU_DENSITY_SMALL_SORT_SIZE];

    /* Generate directional projections directly in shared memory */
    if (tid < GPU_DENSITY_SMALL_SORT_SIZE) {
      if (tid < request.count) {
        const int packed_id = request.packed_start + tid;
        const auto part = d_parts_send[packed_id].p_data;
        const double d = part.x_y.x * gpu_runner_shift[request.sid][0] + part.x_y.y * gpu_runner_shift[request.sid][1] + part.z_h.x * gpu_runner_shift[request.sid][2];
        s_keys[tid] = (float)d;
        s_values[tid] = packed_id;
      } else {
        /* Pad unused entries */
        s_keys[tid] = FLT_MAX;
        s_values[tid] = INT_MAX;
      }
    }
    __syncthreads();

    /* Sort key-value pairs using bitonic sorting */
    for (int k = 2; k <= GPU_DENSITY_SMALL_SORT_SIZE; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        if (tid < GPU_DENSITY_SMALL_SORT_SIZE) {

          const int partner = tid ^ j;
          if (partner > tid) {

            const bool ascending = ((tid & k) == 0);
            const float key_a = s_keys[tid];
            const float key_b = s_keys[partner];
            if ((key_a > key_b) == ascending) {

              s_keys[tid] = key_b;
              s_keys[partner] = key_a;
              const int value_a = s_values[tid];
              s_values[tid] = s_values[partner];
              s_values[partner] = value_a;
            }
          }
        }
        __syncthreads();
      }
    }

    /* Write sorted projections and particle indices */
    if (tid < request.count) {

      const int sort_position = request.sort_start + tid;
      d_sort_keys_out[sort_position] = s_keys[tid];
      d_sort_values_out[sort_position] = s_values[tid];
    }

  } else {
    /* Generate projections for larger segments to be sorted by CUB */
    for (int local_id = tid; local_id < request.count; local_id += blockDim.x) {

      const int packed_id = request.packed_start + local_id;
      const int sort_position = request.sort_start + local_id;
      const auto part = d_parts_send[packed_id].p_data;
      const double d = part.x_y.x * gpu_runner_shift[request.sid][0] + part.x_y.y * gpu_runner_shift[request.sid][1] + part.z_h.x * gpu_runner_shift[request.sid][2];
      d_sort_keys_in[sort_position] = (float)d;
      d_sort_values_in[sort_position] = packed_id;
    }
  }
}

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Derive density target ranges from fresh GPU directional sort keys
 *
 * @param d_sort_keys GPU-generated sorted directional projection keys
 * @param d_leaf_sort_metadata Per-leaf directional sort metadata
 * @param n_leaves Number of packed leaf computations
 */
__global__ void cuda_kernel_prepare_density_target_ranges(
    const float *__restrict__ d_sort_keys,
    struct gpu_leaf_sort_metadata *__restrict__ d_leaf_sort_metadata,
    const int n_leaves) {
  const int leaf_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (leaf_id >= n_leaves) return;
  struct gpu_leaf_sort_metadata leaf_sort = d_leaf_sort_metadata[leaf_id];
  if (leaf_sort.ci_sort_start < 0 || leaf_sort.cj_sort_start < 0) return;
  const float ci_limit = d_sort_keys[leaf_sort.cj_sort_start] - leaf_sort.ci_reach + leaf_sort.rshift;
  int left = 0;
  int right = leaf_sort.ci_sort_count;
  while (left < right) {
    const int middle = left + (right - left) / 2;
    if (d_sort_keys[leaf_sort.ci_sort_start + middle] <= ci_limit)
      left = middle + 1;
    else
      right = middle;
  }
  leaf_sort.ci_first = left;
  const float cj_limit = d_sort_keys[leaf_sort.ci_sort_start + leaf_sort.ci_sort_count - 1] + leaf_sort.cj_reach - leaf_sort.rshift;
  left = 0;
  right = leaf_sort.cj_sort_count;
  while (left < right) {
    const int middle = left + (right - left) / 2;
    if (d_sort_keys[leaf_sort.cj_sort_start + middle] < cj_limit)
      left = middle + 1;
    else
      right = middle;
  }
  leaf_sort.cj_last = left - 1;
  leaf_sort.dx_max = 0.f;
  d_leaf_sort_metadata[leaf_id] = leaf_sort;
}

/**
 * @brief Calculate the number of density CUDA blocks required by each leaf
 *
 * @param d_cell_i_j_start_end Packed cell start and end metadata
 * @param d_leaf_sort_metadata Per-leaf directional sort metadata
 * @param d_leaf_block_counts Number of CUDA blocks required by each leaf
 * @param n_leaves Number of packed leaf computations
 */
__global__ void cuda_kernel_prepare_density_block_counts(
 const int4 *__restrict__ d_cell_i_j_start_end,
 const struct gpu_leaf_sort_metadata *__restrict__ d_leaf_sort_metadata,
 int *__restrict__ d_leaf_block_counts,
 const int n_leaves) {

  const int leaf_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (leaf_id >= n_leaves) return;

  const int4 cell_se = d_cell_i_j_start_end[leaf_id];
  const int ci_start = cell_se.x;
  const int ci_end = cell_se.y;
  const int cj_start = cell_se.z;

  /* Self computations do not have directional sorts */
  if (ci_start == cj_start) {
    const int count = ci_end - ci_start - 1;
    d_leaf_block_counts[leaf_id] = (count + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;
    return;
  }

  const struct gpu_leaf_sort_metadata leaf_sort = d_leaf_sort_metadata[leaf_id];
  const int ci_target_count = leaf_sort.ci_sort_count - leaf_sort.ci_first;
  const int cj_target_count = leaf_sort.cj_last + 1;
  const int ci_blocks = (ci_target_count + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;
  const int cj_blocks = (cj_target_count + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;

  d_leaf_block_counts[leaf_id] = max(ci_blocks, cj_blocks);
}

/**
 * @brief Calculate the total number of pruned density CUDA blocks
 *
 * @param d_leaf_block_counts Number of blocks required by each leaf
 * @param d_leaf_block_offsets Exclusive block offset for each leaf
 * @param d_n_density_blocks Exact total number of density blocks
 * @param n_leaves Number of packed leaf computations
 */
__global__ void cuda_kernel_prepare_density_block_total(
 const int *__restrict__ d_leaf_block_counts,
 const int *__restrict__ d_leaf_block_offsets,
 int *__restrict__ d_n_density_blocks,
 const int n_leaves) {

  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  if (n_leaves == 0) {
    d_n_density_blocks[0] = 0;
    return;
  }

  const int last_leaf = n_leaves - 1;
  d_n_density_blocks[0] = d_leaf_block_offsets[last_leaf] +
      d_leaf_block_counts[last_leaf];
}

/**
 * @brief Populate the compact density CUDA block worklist
 *
 * @param d_leaf_block_counts Number of blocks required by each leaf
 * @param d_leaf_block_offsets Exclusive block offset for each leaf
 * @param d_block_leaf_id Compact density block worklist
 * @param n_leaves Number of packed leaf computations
 */
__global__ void cuda_kernel_prepare_density_block_worklist(
 const int *__restrict__ d_leaf_block_counts,
 const int *__restrict__ d_leaf_block_offsets,
 int4 *__restrict__ d_block_leaf_id,
 const int n_leaves) {

  const int leaf_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (leaf_id >= n_leaves) return;

  const int leaf_blocks = d_leaf_block_counts[leaf_id];
  const int block_start = d_leaf_block_offsets[leaf_id];
  for (int local_block = 0; local_block < leaf_blocks; local_block++)
    d_block_leaf_id[block_start + local_block] = make_int4(leaf_id, local_block, 0, 0);
}

/**
 * @brief Pack density sort keys and values into gpu_sort_entry for validation
 *
 * @param d_sort_keys Sorted directional projection keys
 * @param d_sort_values Sorted packed particle indices
 * @param d_sort_entries Output validation entries
 * @param n_sort_entries Number of entries to pack
 */
__global__ void cuda_kernel_pack_density_sort_entries(
    const float *__restrict__ d_sort_keys,
    const int *__restrict__ d_sort_values,
    struct gpu_sort_entry *__restrict__ d_sort_entries,
    const int n_sort_entries) {
  const int sort_position = blockIdx.x * blockDim.x + threadIdx.x;
  if (sort_position >= n_sort_entries) return;
  d_sort_entries[sort_position].d = d_sort_keys[sort_position];
  d_sort_entries[sort_position].i = d_sort_values[sort_position];
}

/**
 * @brief Naive kernel computing the density interactions of a single particle
 * assigning one CUDA thread to each particle in cell i and looping over cell j
 * particles
 *
 * @param pid index of particle to compute density for in the data arrays
 * @param d_pars_send array of particle data received from CPU
 * @param d_parts_recv array of particle data to write results into
 * @param d_a current cosmological expansion factor
 * @param d_H current Hubble constant
 */
// TODO: When changing the file cuda_particle_kernels.cuh and then recompiling
// the compiler doesn't realise the file has changed
__device__ __forceinline__ void neighbour_interactions_density(
    const struct gpu_part_send_d *__restrict__ d_parts_send,
    struct gpu_part_recv_d *__restrict__ d_parts_recv, int i_start, int i_end,
    int j_start, int j_end, const double3 shift_i_d, const double3 shift_j_d,
    int b_id_local, int tid) {

  /*Declare a variable to use up allocated shared memory*/
  extern __shared__ unsigned char smem[];
  /*Assign range of memory to use for x, y, z and h*/
  double2 *s_x_y = reinterpret_cast<double2 *>(smem);
  double2 *s_z_h =
      reinterpret_cast<double2 *>(s_x_y + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for velocity (u, v, w) and mass*/
  float4 *s_vx_m =
      reinterpret_cast<float4 *>(s_z_h + 2 * GPU_THREAD_BLOCK_SIZE);

  /*Map this thread to its i-particle*/
  const int i_id = b_id_local * GPU_THREAD_BLOCK_SIZE + tid + i_start;
  /*Is the particle i_id in the cell we need to work on?*/
  const bool i_in_range = (i_id < i_end);
  int i_has_neighbour = 0;

  /* Initialise particle i's data. Needed since we require definition
   * before checking if i_in_range below */
  float xi = 0.f, yi = 0.f, zi = 0.f, hi = 0.f;
  float vxi = 0.f, vyi = 0.f, vzi = 0.f;
  float hig2 = 0.f, hi_inv = 0.f;

  /*Do not do any calculation if i_id is not in cell i range of particles*/
  if (i_in_range) {

    /* First, grab handles. */
    const struct gpu_part_data_d pi = d_parts_send[i_id].p_data;
    /*Calculate i's position local to the cell*/
    xi = (pi.x_y.x - shift_i_d.x);
    yi = (pi.x_y.y - shift_i_d.y);
    zi = (pi.z_h.x - shift_i_d.z);
    /*Get particle i smoothing length*/
    hi = (pi.z_h.y);
    /*Find my velocities, mass not needed for particle i*/
    vxi = pi.vx_m.x;
    vyi = pi.vx_m.y;
    vzi = pi.vx_m.z;

    /*Calculate smoothing length related parameters*/
    hig2 = (hi * hi) * kernel_gamma2;
    hi_inv = 1.0f / hi;
  }

  /* Prep output */
  /* rho, rho_dh, wcount, wcount_dh */
  float4 res_rho = make_float4(0.f, 0.f, 0.f, 0.f);
  /* curl of velocity (3 coordinates), velocity divergence */
  float4 res_rot = make_float4(0.f, 0.f, 0.f, 0.f);

  /*const to avoid div by zero*/
  //  constexpr float eps = 1e-24f;

  /* Number of tiles. How many times to de we need to load GPU_
   * THREAD_BLOCK_SIZE particles to get through this cell? */
  const int numTiles =
      (j_end - j_start + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;

  /* Prefetch tile 0 into buffer 0 */
  if (numTiles > 0) {
    const int base0 = j_start;
    const int tileCount0 = min(GPU_THREAD_BLOCK_SIZE, j_end - base0);

    for (int t = tid; t < tileCount0; t += GPU_THREAD_BLOCK_SIZE) {
      const int gj = base0 + t;
      __pipeline_memcpy_async(&s_x_y[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.x_y, sizeof(double2));
      __pipeline_memcpy_async(&s_z_h[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.z_h, sizeof(double2));
      __pipeline_memcpy_async(&s_vx_m[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.vx_m, sizeof(float4));
    }
    __pipeline_commit();
  }
  /* Loop over tiles prefetching of "next" tile while computing "current" */
  for (int tile = 0; tile < numTiles; ++tile) {

    /*Is this tile 0 or 1 (ping-pong tile execution and prefetching)*/
    const int buf = tile & 1;  // 0 or 1 (ping-pong)
    const int base = j_start + tile * GPU_THREAD_BLOCK_SIZE;
    const int tileCount = min(GPU_THREAD_BLOCK_SIZE, j_end - base);

    /* Make sure the current tile (already committed) is resident in shared
     * memory */
    __pipeline_wait_prior(0);
    __syncthreads();

    /* Initiate prefetch for the next tile (overlaps with compute further in the
     * loop) */
    const int nextTile = tile + 1;
    if (nextTile < numTiles) {

      /*If nextTile & 1 == 0. nextTile is even. If nextTile & 1 == 1, nextTile
       * is odd*/
      const int nextBuf = nextTile & 1;
      /*Where does the next tile begin in the buffer array?*/
      const int nextBase = j_start + nextTile * GPU_THREAD_BLOCK_SIZE;
      /*What is the number of required threads in the next tile? If we are at
       * the end of cell j's range in the buffer only read to the end of the
       * range*/
      const int nextCnt = min(GPU_THREAD_BLOCK_SIZE, j_end - nextBase);

      /*Now issue pre-fetch for next data set*/
      for (int t = tid; t < nextCnt; t += GPU_THREAD_BLOCK_SIZE) {
        const int gj = nextBase + t;
        __pipeline_memcpy_async(&s_x_y[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.x_y, sizeof(double2));
        __pipeline_memcpy_async(&s_z_h[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.z_h, sizeof(double2));
        __pipeline_memcpy_async(&s_vx_m[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.vx_m, sizeof(float4));
      }
      /*Commit but don't sync, syncing is done at the end of computations*/
      __pipeline_commit();
    }
    /* Run computations on the current tile (buf)*/
    if (i_in_range) {
      /* Start the neighbour interactions */
#pragma unroll 4
      for (int t = 0; t < tileCount; ++t) {

        /*grab the particle's index in the buffer array*/
        const int j_idx = base + t;
        /* Exclude self contribution. This happens at a later step. */
        if (j_idx == i_id) continue;

        /* First, grab handles. */
        const double2 pj_x_y =
            s_x_y[buf * GPU_THREAD_BLOCK_SIZE + t];  // unshifted
        const double2 pj_z_h =
            s_z_h[buf * GPU_THREAD_BLOCK_SIZE + t];  // unshifted
        const float4 pj_vel = s_vx_m[buf * GPU_THREAD_BLOCK_SIZE + t];

        const float xj = (pj_x_y.x - shift_j_d.x);
        const float yj = (pj_x_y.y - shift_j_d.y);
        const float zj = (pj_z_h.x - shift_j_d.z);

        /* Now get stuff done*/
        const float xij = xi - xj;
        const float yij = yi - yj;
        const float zij = zi - zj;

        const float r2 = fmaf(xij, xij, fmaf(yij, yij, zij * zij));
        if (r2 >= hig2) continue;

        const float inv_r = rsqrtf(r2);
        /* Recover some data */
        const float r = r2 * inv_r;
        /* Get the kernel for hi. */
        const float ui = r * hi_inv;
        float wi, wi_dx;
        d_kernel_deval(ui, &wi, &wi_dx);

        const float mj = pj_vel.w;
        const float tmp = (hydro_dimension * wi + ui * wi_dx);

        /* Add to sums of rho, rho_dh, wcount and wcount_dh */
        res_rho.x += mj * wi;
        res_rho.y -= mj * tmp;
        res_rho.z += wi;
        res_rho.w -= tmp;

        const float faci = mj * wi_dx * inv_r;

        /* Compute dv dot r */
        const float dvx = vxi - pj_vel.x;
        const float dvy = vyi - pj_vel.y;
        const float dvz = vzi - pj_vel.z;
        const float dvdr = fmaf(dvx, xij, fmaf(dvy, yij, dvz * zij));
        /* Compute dv cross r */
        const float curlrx = fmaf(dvy, zij, -dvz * yij);
        const float curlry = fmaf(dvz, xij, -dvx * zij);
        const float curlrz = fmaf(dvx, yij, -dvy * xij);

        res_rot.x = fmaf(faci, curlrx, res_rot.x);
        res_rot.y = fmaf(faci, curlry, res_rot.y);
        res_rot.z = fmaf(faci, curlrz, res_rot.z);
        res_rot.w = fmaf(-faci, dvdr, res_rot.w);
        i_has_neighbour = 1;
      }
    } /*Loop through parts in cell j and in current tile*/
    /* Ensure no thread is still reading from the current buffer before it may
     * be overwritten next */
    __syncthreads();
  }

  /*Conditional to prevent writing out of bounds of this computation*/
  if (i_in_range && i_has_neighbour) {
    /* Write results. */
    atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.x, res_rho.x);
    atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.y, res_rho.y);
    atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.z, res_rho.z);
    atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.w, res_rho.w);

    atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.x, res_rot.x);
    atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.y, res_rot.y);
    atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.z, res_rot.z);
    atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.w, res_rot.w);
  }
}
/*For use in optimising the kernel in-case we have greatly disparate cell-sizes:
 * Instead of using shared memory for pre-fetching we use shared memory for
 * thread-block-wise reductions before writing to global memory*/
struct density_block_partial {
  /* rho, rho_dh, wcount, wcount_dh */
  float4 rho;
  /* curl of velocity and velocity divergence */
  float4 rot;
  /*Do any "j" particles in this block interact with the particle i we are reducing values for?*/
  int has_neighbour;
};

/* Get the conservative source boundary for one sorted target particle */
__device__ __forceinline__ float get_sorted_source_boundary(const float i_sort_d, const float i_reach, const float dx_max,
    const float rshift, const bool source_from_left, const bool i_in_range) {
  if (source_from_left)
    return i_in_range ? i_sort_d + i_reach + dx_max - rshift : -FLT_MAX;
  else
    return i_in_range ? i_sort_d - i_reach - dx_max + rshift : FLT_MAX;
}

/* Find the sorted source range required by the targets in this CUDA block */
__device__ __forceinline__ void get_sorted_source_range_entries(const struct gpu_sort_entry * __restrict__ d_sort_entries,
    float *s_boundary, const int j_sort_start, const int j_sort_count, const float i_source_boundary, const bool source_from_left,
    const int tid, int *block_j_first, int *block_j_last) {

  /* Store one source boundary per target thread */
  s_boundary[tid] = i_source_boundary;
  __syncthreads();

  /* Reduce the target boundaries to the source range required by this CUDA block */
  for (int offset = GPU_THREAD_BLOCK_SIZE >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      if (source_from_left)
        s_boundary[tid] = fmaxf(s_boundary[tid], s_boundary[tid + offset]);
      else
        s_boundary[tid] = fminf(s_boundary[tid], s_boundary[tid + offset]);
    }
    __syncthreads();
  }

  /* Find the sorted source range required by at least one target in this CUDA block */
  if (tid == 0) {
    if (source_from_left) {
      int left = 0;
      int right = j_sort_count;
      while (left < right) {
        const int middle = left + (right - left) / 2;
        if (d_sort_entries[j_sort_start + middle].d < s_boundary[0])
          left = middle + 1;
        else
          right = middle;
      }
      *block_j_first = 0;
      *block_j_last = left;
    } else {
      int left = 0;
      int right = j_sort_count;
      while (left < right) {
        const int middle = left + (right - left) / 2;
        if (d_sort_entries[j_sort_start + middle].d <= s_boundary[0])
          left = middle + 1;
        else
          right = middle;
      }
      *block_j_first = left;
      *block_j_last = j_sort_count;
    }
  }

  __syncthreads();
}

/* Find the sorted source range required by the targets in this CUDA block */
__device__ __forceinline__ void get_sorted_source_range_keys(const float *__restrict__ d_sort_keys, float *s_boundary, const int j_sort_start, const int j_sort_count, const float i_source_boundary, const bool source_from_left, const int tid, int *block_j_first, int *block_j_last) {
  /* Store one source boundary per target thread */
  s_boundary[tid] = i_source_boundary;
  __syncthreads();

  /* Reduce the target boundaries to the source range required by this CUDA block */
  for (int offset = GPU_THREAD_BLOCK_SIZE >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      if (source_from_left)
        s_boundary[tid] = fmaxf(s_boundary[tid], s_boundary[tid + offset]);
      else
        s_boundary[tid] = fminf(s_boundary[tid], s_boundary[tid + offset]);
    }
    __syncthreads();
  }

  /* Find the sorted source range required by at least one target in this CUDA block */
  if (tid == 0) {
    if (source_from_left) {
      int left = 0;
      int right = j_sort_count;

      while (left < right) {
        const int middle = left + (right - left) / 2;

        if (d_sort_keys[j_sort_start + middle] < s_boundary[0])
          left = middle + 1;
        else
          right = middle;
      }

      *block_j_first = 0;
      *block_j_last = left;

    } else {
      int left = 0;
      int right = j_sort_count;

      while (left < right) {
        const int middle = left + (right - left) / 2;

        if (d_sort_keys[j_sort_start + middle] <= s_boundary[0])
          left = middle + 1;
        else
          right = middle;
      }

      *block_j_first = left;
      *block_j_last = j_sort_count;
    }
  }

  __syncthreads();
}

/**
 * @brief Naive kernel computing the density interactions of a single particle
 * assigning one CUDA thread to each particle in cell i and looping over cell j
 * particles
 *
 * @param pid index of particle to compute density for in the data arrays
 * @param d_pars_send array of particle data received from CPU
 * @param d_parts_recv array of particle data to write results into
 * @param d_a current cosmological expansion factor
 * @param d_H current Hubble constant
 */
// TODO: When changing the file cuda_particle_kernels.cuh and then recompiling
// the compiler doesn't realise the file has changed
__device__ __forceinline__ void neighbour_interactions_density_sorted(
    const struct gpu_part_send_d *__restrict__ d_parts_send,
    struct gpu_part_recv_d *__restrict__ d_parts_recv,
    const float *__restrict__ d_sort_keys,
    const int *__restrict__ d_sort_values,
    int i_sort_start, int i_sort_first, int i_sort_count,
    int j_sort_start, int j_sort_count,
    const float dx_max, const float rshift, const bool source_from_left,
    const double3 shift_i_d, const double3 shift_j_d,
    int b_id_local, int tid) {

  /*Declare a variable to use up allocated shared memory*/
  extern __shared__ unsigned char smem[];
  /* Use the start of shared memory to reduce the target source boundaries */
  float *s_boundary = reinterpret_cast<float *>(smem);
  /* Store the source range required by all targets in this CUDA block */
  __shared__ int block_j_first;
  __shared__ int block_j_last;
  /*Assign range of memory to use for x, y, z and h*/
  double2 *s_x_y = reinterpret_cast<double2 *>(smem);
  double2 *s_z_h =
      reinterpret_cast<double2 *>(s_x_y + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for velocity (u, v, w) and mass*/
  float4 *s_vx_m =
      reinterpret_cast<float4 *>(s_z_h + 2 * GPU_THREAD_BLOCK_SIZE);

  /* Map this thread to its position in the reduced sorted target list */
  const int i_target_id = b_id_local * GPU_THREAD_BLOCK_SIZE + tid;
  /* Check that this thread maps to a candidate target particle */
  const bool i_in_range = (i_target_id < i_sort_count);
  /* Map the reduced target index back into the complete sorted list */
  const int i_sort_id = i_sort_first + i_target_id;
  /* Get the target particle's absolute index in the packed particle buffer */
  int i_id = -1;
  /* Get the target particle's position along the pair sort direction */
  float i_sort_d = 0.f;

  if (i_in_range) {

  const int i_sort_position = i_sort_start + i_sort_id;
  i_id = d_sort_values[i_sort_position];
  i_sort_d = d_sort_keys[i_sort_position];

  }

  int i_has_neighbour = 0;

  /* Initialise particle i's data. Needed since we require definition
   * before checking if i_in_range below */
  float xi = 0.f, yi = 0.f, zi = 0.f, hi = 0.f;
  float vxi = 0.f, vyi = 0.f, vzi = 0.f;
  float hig2 = 0.f, hi_inv = 0.f;

  /*Do not do any calculation if i_id is not in cell i range of particles*/
  if (i_in_range) {

    /* First, grab handles. */
    const struct gpu_part_data_d pi = d_parts_send[i_id].p_data;
    /*Calculate i's position local to the cell*/
    xi = (pi.x_y.x - shift_i_d.x);
    yi = (pi.x_y.y - shift_i_d.y);
    zi = (pi.z_h.x - shift_i_d.z);
    /*Get particle i smoothing length*/
    hi = (pi.z_h.y);
    /*Find my velocities, mass not needed for particle i*/
    vxi = pi.vx_m.x;
    vyi = pi.vx_m.y;
    vzi = pi.vx_m.z;

    /*Calculate smoothing length related parameters*/
    hig2 = (hi * hi) * kernel_gamma2;
    hi_inv = 1.0f / hi;
  }

  /* Calculate the furthest sorted source position which can interact with this target */
  const float i_reach = hi * kernel_gamma;
  const float i_source_boundary = get_sorted_source_boundary(i_sort_d, i_reach, dx_max, rshift,
      source_from_left, i_in_range);

  /* Find the source range required by the targets in this CUDA block */
  get_sorted_source_range_keys(d_sort_keys, s_boundary, j_sort_start, j_sort_count, i_source_boundary,
      source_from_left, tid, &block_j_first, &block_j_last);

  /* Prep output */
  /* rho, rho_dh, wcount, wcount_dh */
  float4 res_rho = make_float4(0.f, 0.f, 0.f, 0.f);
  /* curl of velocity (3 coordinates), velocity divergence */
  float4 res_rot = make_float4(0.f, 0.f, 0.f, 0.f);

  /*const to avoid div by zero*/
  //  constexpr float eps = 1e-24f;

  /* Number of tiles. How many times to de we need to load GPU_
   * THREAD_BLOCK_SIZE particles to get through this cell? */
  const int numTiles = (block_j_last - block_j_first + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;

  /* Prefetch tile 0 into buffer 0 */
  if (numTiles > 0) {
    const int base0 = block_j_first;
    const int tileCount0 = min(GPU_THREAD_BLOCK_SIZE, block_j_last - base0);

    for (int t = tid; t < tileCount0; t += GPU_THREAD_BLOCK_SIZE) {
      const int j_sort_id = base0 + t;
      const int gj = d_sort_values[j_sort_start + j_sort_id];
      __pipeline_memcpy_async(&s_x_y[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.x_y, sizeof(double2));
      __pipeline_memcpy_async(&s_z_h[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.z_h, sizeof(double2));
      __pipeline_memcpy_async(&s_vx_m[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.vx_m, sizeof(float4));
    }
    __pipeline_commit();
  }
  /* Loop over tiles prefetching of "next" tile while computing "current" */
  for (int tile = 0; tile < numTiles; ++tile) {

    /*Is this tile 0 or 1 (ping-pong tile execution and prefetching)*/
    const int buf = tile & 1;  // 0 or 1 (ping-pong)
    const int base = block_j_first + tile * GPU_THREAD_BLOCK_SIZE;
    const int tileCount = min(GPU_THREAD_BLOCK_SIZE, block_j_last - base);

    /* Make sure the current tile (already committed) is resident in shared
     * memory */
    __pipeline_wait_prior(0);
    __syncthreads();

    /* Initiate prefetch for the next tile (overlaps with compute further in the
     * loop) */
    const int nextTile = tile + 1;
    if (nextTile < numTiles) {

      /*If nextTile & 1 == 0. nextTile is even. If nextTile & 1 == 1, nextTile
       * is odd*/
      const int nextBuf = nextTile & 1;
      /*Where does the next tile begin in the buffer array?*/
      const int nextBase = block_j_first + nextTile * GPU_THREAD_BLOCK_SIZE;
      /*What is the number of required threads in the next tile? If we are at
       * the end of cell j's range in the buffer only read to the end of the
       * range*/
      const int nextCnt = min(GPU_THREAD_BLOCK_SIZE, block_j_last - nextBase);

      /*Now issue pre-fetch for next data set*/
      for (int t = tid; t < nextCnt; t += GPU_THREAD_BLOCK_SIZE) {
        const int j_sort_id = nextBase + t;
        const int gj = d_sort_values[j_sort_start + j_sort_id];
        __pipeline_memcpy_async(&s_x_y[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.x_y, sizeof(double2));
        __pipeline_memcpy_async(&s_z_h[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.z_h, sizeof(double2));
        __pipeline_memcpy_async(&s_vx_m[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.vx_m, sizeof(float4));
      }
      /*Commit but don't sync, syncing is done at the end of computations*/
      __pipeline_commit();
    }
    /* Run computations on the current tile (buf)*/
    if (i_in_range) {
      /* Start the neighbour interactions */
#pragma unroll 4
      for (int t = 0; t < tileCount; ++t) {

        /* Get the source particle's sorted position and packed particle index */
        const int j_sort_id = base + t;
        const int j_sort_position = j_sort_start + j_sort_id;
        const float j_sort_d = d_sort_keys[j_sort_position];
        const int j_idx = d_sort_values[j_sort_position];

        /* Skip source particles which cannot reach this target particle */
        if (source_from_left) {
          if (j_sort_d >= i_source_boundary) continue;
        } else {
          if (j_sort_d <= i_source_boundary) continue;
        }

        /* Exclude self contribution. This happens at a later step. */
        if (j_idx == i_id) continue;

        /* First, grab handles. */
        const double2 pj_x_y =
            s_x_y[buf * GPU_THREAD_BLOCK_SIZE + t];  // unshifted
        const double2 pj_z_h =
            s_z_h[buf * GPU_THREAD_BLOCK_SIZE + t];  // unshifted
        const float4 pj_vel = s_vx_m[buf * GPU_THREAD_BLOCK_SIZE + t];

        const float xj = (pj_x_y.x - shift_j_d.x);
        const float yj = (pj_x_y.y - shift_j_d.y);
        const float zj = (pj_z_h.x - shift_j_d.z);

        /* Now get stuff done*/
        const float xij = xi - xj;
        const float yij = yi - yj;
        const float zij = zi - zj;

        const float r2 = fmaf(xij, xij, fmaf(yij, yij, zij * zij));
        if (r2 >= hig2) continue;

        const float inv_r = rsqrtf(r2);
        /* Recover some data */
        const float r = r2 * inv_r;
        /* Get the kernel for hi. */
        const float ui = r * hi_inv;
        float wi, wi_dx;
        d_kernel_deval(ui, &wi, &wi_dx);

        const float mj = pj_vel.w;
        const float tmp = (hydro_dimension * wi + ui * wi_dx);

        /* Add to sums of rho, rho_dh, wcount and wcount_dh */
        res_rho.x += mj * wi;
        res_rho.y -= mj * tmp;
        res_rho.z += wi;
        res_rho.w -= tmp;

        const float faci = mj * wi_dx * inv_r;

        /* Compute dv dot r */
        const float dvx = vxi - pj_vel.x;
        const float dvy = vyi - pj_vel.y;
        const float dvz = vzi - pj_vel.z;
        const float dvdr = fmaf(dvx, xij, fmaf(dvy, yij, dvz * zij));
        /* Compute dv cross r */
        const float curlrx = fmaf(dvy, zij, -dvz * yij);
        const float curlry = fmaf(dvz, xij, -dvx * zij);
        const float curlrz = fmaf(dvx, yij, -dvy * xij);

        res_rot.x = fmaf(faci, curlrx, res_rot.x);
        res_rot.y = fmaf(faci, curlry, res_rot.y);
        res_rot.z = fmaf(faci, curlrz, res_rot.z);
        res_rot.w = fmaf(-faci, dvdr, res_rot.w);
        i_has_neighbour = 1;
      }
    } /*Loop through parts in cell j and in current tile*/
    /* Ensure no thread is still reading from the current buffer before it may
     * be overwritten next */
    __syncthreads();
  }

  /*Conditional to prevent writing out of bounds of this computation*/
  if (i_in_range && i_has_neighbour) {
    /* Write results. */
    atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.x, res_rho.x);
    atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.y, res_rho.y);
    atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.z, res_rho.z);
    atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.w, res_rho.w);

    atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.x, res_rot.x);
    atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.y, res_rot.y);
    atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.z, res_rot.z);
    atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.w, res_rot.w);
  }
}

/**
 * @brief Compute i <- j density interactions while assigning one particle
 * from cell j to each CUDA thread in case count j >> count i.
 * The mathematical interaction direction remains i <- j. The difference from
 * neighbour_interactions_density() is that CUDA threads are distributed over
 * the source j cell rather than the target i cell.
 * Each block handles up to GPU_THREAD_BLOCK_SIZE particles from cell j. For
 * each target particle in cell i, the contributions from those j particles
 * are reduced within the block. Thread zero atomically adds the block result
 * to the target particle.
 * Shared memory is used only for block-wise accumulation. Particle i data is
 * read directly from global memory.
 * The block mapping must be based on the number of particles in cell j.
 *
 * This path should only be used when cell i is substantially smaller than
 * cell j because one block reduction is required for every target i (highly
 * inefficient if count_i >= count_j).
 *
 * @param d_pars_send Array of particle data received from CPU
 * @param d_parts_recv Array of particle data to write results into
 * @param i_start, i_end. First and last particles of cell i
 * @param i_start, i_end. First and last particles of cell i
 * @param shift_*_d position Spatial shifts needed to bring particle positions
 * within cell position frame of reference
 * @param b_id_local ID of the block we use to count particles relative to
 * the first block we use to count particles in the cell
 * @param t_id ID of the CUDA thread
 */
// TODO: When changing the file cuda_particle_kernels.cuh and then recompiling
// the compiler doesn't realise the file has changed
__device__ __forceinline__ void neighbour_interactions_density_j_parallel(
    const struct gpu_part_send_d *__restrict__ d_parts_send,
    struct gpu_part_recv_d *__restrict__ d_parts_recv, int i_start, int i_end,
    int j_start, int j_end, const double3 shift_i_d, const double3 shift_j_d,
    int b_id_local, int tid) {

  /* Declare shared memory used for block reduction. */
  extern __shared__ __align__(16) unsigned char smem[];
  density_block_partial *const s_partial =
      reinterpret_cast<density_block_partial *>(smem);

  /* Map this thread to one particle in cell j. We scatter sum from particles in
   * cell j to particles in cell i */
  const int j_id = j_start + b_id_local * GPU_THREAD_BLOCK_SIZE + tid;
  /*Is the particle j_id in the cell we need to work on? Needed to prevent
   * un-necessary/stray threads from reading/writing OOB.*/
  const bool j_in_range = j_id < j_end;

  /* Load the source j particle once and retain it in registers while this
   * thread loops over all target particles in cell i.
   * Out-of-range threads retain zero values but must still participate in
   * every block-wide synchronisation and reduction (otherwise code hangs). */
  float xj = 0.f;
  float yj = 0.f;
  float zj = 0.f;
  float vxj = 0.f;
  float vyj = 0.f;
  float vzj = 0.f;
  float mj = 0.f;

  /*Get properties (position, velocity, mass) needed for particle j*/
  if (j_in_range) {
    const struct gpu_part_data_d pj = d_parts_send[j_id].p_data;
    xj = (float)(pj.x_y.x - shift_j_d.x);
    yj = (float)(pj.x_y.y - shift_j_d.y);
    zj = (float)(pj.z_h.x - shift_j_d.z);
    vxj = pj.vx_m.x;
    vyj = pj.vx_m.y;
    vzj = pj.vx_m.z;
    mj = pj.vx_m.w;
  }

  /* Every block (of j particles) loops over all target particles in cell i. */
  for (int i_id = i_start; i_id < i_end; ++i_id) {

    /* All threads read the same target particle directly from global
     * memory. No shared-memory tiling is used in this path. */

    /* First, grab handles. */
    const struct gpu_part_data_d pi = d_parts_send[i_id].p_data;
    const float xi = (float)(pi.x_y.x - shift_i_d.x);
    const float yi = (float)(pi.x_y.y - shift_i_d.y);
    const float zi = (float)(pi.z_h.x - shift_i_d.z);
    const float hi = (float)pi.z_h.y;
    const float vxi = pi.vx_m.x;
    const float vyi = pi.vx_m.y;
    const float vzi = pi.vx_m.z;
    const float hig2 = hi * hi * kernel_gamma2;
    const float hi_inv = 1.0f / hi;

    /* This thread's contribution from its source j particle to the
     * current target i particle. Results of contribution j->i will be
     * summed into these containers*/
    density_block_partial local;
    local.rho = make_float4(0.f, 0.f, 0.f, 0.f);
    local.rot = make_float4(0.f, 0.f, 0.f, 0.f);
    local.has_neighbour = 0;

    if (j_in_range && j_id != i_id) {

      /* Now get stuff done*/
      const float xij = xi - xj;
      const float yij = yi - yj;
      const float zij = zi - zj;

      const float r2 = fmaf(xij, xij, fmaf(yij, yij, zij * zij));

      /* Density SPH interactions are directional. Interaction criterion is
       * based on the target particle's smoothing length hi. */
      if (r2 < hig2) {

        const float inv_r = rsqrtf(r2);
        /* Recover some data */
        const float r = r2 * inv_r;
        /* Get the kernel for hi. */
        const float ui = r * hi_inv;
        float wi;
        float wi_dx;
        d_kernel_deval(ui, &wi, &wi_dx);

        const float tmp = hydro_dimension * wi + ui * wi_dx;

        /* Add to rho, rho_dh, wcount and wcount_dh. */
        local.rho.x += mj * wi;
        local.rho.y -= mj * tmp;
        local.rho.z += wi;
        local.rho.w -= tmp;

        const float faci = mj * wi_dx * inv_r;

        /* Compute dv dot r.*/
        const float dvx = vxi - vxj;
        const float dvy = vyi - vyj;
        const float dvz = vzi - vzj;
        const float dvdr = fmaf(dvx, xij, fmaf(dvy, yij, dvz * zij));
        /* Compute dv cross r. */
        const float curlrx = fmaf(dvy, zij, -dvz * yij);
        const float curlry = fmaf(dvz, xij, -dvx * zij);
        const float curlrz = fmaf(dvx, yij, -dvy * xij);

        local.rot.x = fmaf(faci, curlrx, local.rot.x);
        local.rot.y = fmaf(faci, curlry, local.rot.y);
        local.rot.z = fmaf(faci, curlrz, local.rot.z);
        local.rot.w = fmaf(-faci, dvdr, local.rot.w);
        local.has_neighbour = 1;
      }
    }

    /* Store one partial density result per CUDA thread. */
    s_partial[tid] = local;
    /* Now sync threads to ensure all threads have written their contribution*/
    __syncthreads();

    /* Block-wide reduction to s_partial[0]:
     * GPU_THREAD_BLOCK_SIZE must be a power of two and blockDim.x must equal
     * GPU_THREAD_BLOCK_SIZE. GPU_THREAD_BLOCK_SIZE >> 1 is bitwise shift
     * (essentially division by two) offset >>= 1 is offset = offset >> 1 for
     * each iteration we divide the offset by two and then add the sum to tid
     * finally ending in s_partial[0] containing the sum of BLOCK_SIZE elements
     */
    for (int offset = GPU_THREAD_BLOCK_SIZE >> 1; offset > 0; offset >>= 1) {
      if (tid < offset) {
        s_partial[tid].rho.x += s_partial[tid + offset].rho.x;
        s_partial[tid].rho.y += s_partial[tid + offset].rho.y;
        s_partial[tid].rho.z += s_partial[tid + offset].rho.z;
        s_partial[tid].rho.w += s_partial[tid + offset].rho.w;
        s_partial[tid].rot.x += s_partial[tid + offset].rot.x;
        s_partial[tid].rot.y += s_partial[tid + offset].rot.y;
        s_partial[tid].rot.z += s_partial[tid + offset].rot.z;
        s_partial[tid].rot.w += s_partial[tid + offset].rot.w;
        /* OR-reduce the neighbour flags so s_partial[0].has_neighbour is 1 if any
         * thread in this block found a j-particle that interacts with the current
         * target particle i. This lets us avoid global atomics when no block/i-particle
         * interactions are found. */
        s_partial[tid].has_neighbour |= s_partial[tid + offset].has_neighbour;
      }
      __syncthreads();
    }

    if (tid == 0) {
      const density_block_partial result = s_partial[0];
      if(result.has_neighbour){
        atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.x, result.rho.x);
        atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.y, result.rho.y);
        atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.z, result.rho.z);
        atomicAdd(&d_parts_recv[i_id].rho_rhodh_wcount_wcount_dh.w, result.rho.w);
        atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.x, result.rot.x);
        atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.y, result.rot.y);
        atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.z, result.rot.z);
        atomicAdd(&d_parts_recv[i_id].rot_vx_div_v.w, result.rot.w);
      }
    }

    /* Ensure thread zero has finished reading s_partial[0] before the
     * shared-memory array is reused for the next target particle. */
    __syncthreads();
  }
}
/*minimum number of blocks to use target-parallel implementation*/
#ifndef MIN_TARGET_BLOCKS
#define MIN_TARGET_BLOCKS 1
#endif

/*minimum number of blocks to use source-parallel implementation*/
#ifndef MIN_SOURCE_BLOCKS
#define MIN_SOURCE_BLOCKS 8
#endif

/*minimum cell particle count ratio to use source-parallel implementation*/
#ifndef DENSITY_CELL_COUNT_RATIO
#define DENSITY_CELL_COUNT_RATIO 16
#endif

__global__ void cuda_kernel_density(
    const struct gpu_part_send_d *__restrict__ d_parts_send,
    struct gpu_part_recv_d *__restrict__ d_parts_recv,
    const int4 *__restrict__ d_cell_i_j_start_end,
    const int4 *__restrict__ d_block_leaf_id,
    const float *__restrict__ d_sort_keys,
    const int *__restrict__ d_sort_values,
    const struct gpu_leaf_sort_metadata *__restrict__ d_leaf_sort_metadata,
    const double3 space_dim, const int tester_param) {

  /* Grab handles for path decision making parameters*/
  const int min_count_ratio_for_source_parallel(DENSITY_CELL_COUNT_RATIO), min_blocks_for_source_parallel(tester_param), min_blocks_for_target_parallel(MIN_TARGET_BLOCKS);
  /* Figure out which range of particles this block will work on. */
  const int bid = blockIdx.x;
  /* What is the leaf computation this block will work on? */
  const int leafid = d_block_leaf_id[bid].x;
  /* CUDA block index local to this leaf computation */
  const int b_id_local = d_block_leaf_id[bid].y;
  /* Get the directional sort metadata for this leaf computation */
  const struct gpu_leaf_sort_metadata leaf_sort = d_leaf_sort_metadata[leafid];

  /* Get the start and end positions of cells i and j. */
  const int4 cell_se = d_cell_i_j_start_end[leafid];

  /*Grab indices for where cells i and j start and end in d_parts_send array*/
  const int ci_start = cell_se.x;
  const int ci_end = cell_se.y;
  const int cj_start = cell_se.z;
  const int cj_end = cell_se.w;

  /*This thread's ID within the block*/
  const int tid = threadIdx.x;

  /* The final entry in each cell range stores the cell position and is not a particle.
   * ci_particle_end corresponds to the last particle in the array d_parts_send*/
  const int ci_particle_end = ci_end - 1;
  const int cj_particle_end = cj_end - 1;

  /*Find the number of particles in cells i and j. Needed for decision making later*/
  const int ni = ci_particle_end - ci_start;
  const int nj = cj_particle_end - cj_start;

  /* Self computations do not have directional sorts */
  const bool self_computation = (ci_start == cj_start);
  /* d_block_leaf_id is constructed using max(ni, nj). Therefore,
   * b_id_local maps over the larger cell for either path if assymetric (ni >> nj or vice-versa). */
  const bool ci_much_larger = ni >= min_count_ratio_for_source_parallel * nj;
  const bool cj_much_larger = nj >= min_count_ratio_for_source_parallel * ni;

  /*How many CUDA blocks can ci and cj be split to?*/
  const int ci_blocks = (ni + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;
  const int cj_blocks = (nj + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;

  /*For calculating the interaction ci->cj, check to see if:
   * a) ci is much larger. b) Using cj to parallelise work following standard "target" path will NOT create enough
   * blocks to be efficient. c) Using ci to parallelise following the "source" path will create enough blocks
   * to be efficient. If any condition is false, use source-parallel path.*/
  const bool use_ci_source_parallel = ci_much_larger && cj_blocks <= min_blocks_for_target_parallel &&
      ci_blocks >= min_blocks_for_source_parallel;
  /* Do the same (but opposite) for cj->ci */
  const bool use_cj_source_parallel = cj_much_larger && ci_blocks <= min_blocks_for_target_parallel &&
      cj_blocks >= min_blocks_for_source_parallel;

  /* Get cell positions. The cell position is stored as the final entry in
   * each cell's packed particle range. */
  const auto ci_loc = d_parts_send[ci_end - 1].c_loc;
  const auto cj_loc = d_parts_send[cj_end - 1].c_loc;

  /* Calculate the periodic shift between cells i and j if we have periodics */
  double3 shift = {0.0, 0.0, 0.0};
  const double distx = cj_loc.x.x - ci_loc.x.x;
  const double disty = cj_loc.x.y - ci_loc.x.y;
  const double distz = cj_loc.x.z - ci_loc.x.z;

  if (distx < -space_dim.x * 0.5)
    shift.x = space_dim.x;
  else if (distx > space_dim.x * 0.5)
    shift.x = -space_dim.x;

  if (disty < -space_dim.y * 0.5)
    shift.y = space_dim.y;
  else if (disty > space_dim.y * 0.5)
    shift.y = -space_dim.y;

  if (distz < -space_dim.z * 0.5)
    shift.z = space_dim.z;
  else if (distz > space_dim.z * 0.5)
    shift.z = -space_dim.z;

  /* Calculate shifts for case where we gather sums from cj (ci <- cj).
   * In this case ci is target, cj is source*/
  const double3 ci_target_shift = {shift.x + cj_loc.x.x, shift.y + cj_loc.x.y,
                                   shift.z + cj_loc.x.z};
  const double3 cj_source_shift = {cj_loc.x.x, cj_loc.x.y, cj_loc.x.z};

  /* Calculate shifts for cj <- ci. */
  const double3 cj_target_shift = {cj_loc.x.x, cj_loc.x.y, cj_loc.x.z};
  const double3 ci_source_shift = {shift.x + cj_loc.x.x, shift.y + cj_loc.x.y,
                                   shift.z + cj_loc.x.z};

  /* Self interaction: Only 1 kernel call is required */
  if (ci_start == cj_start) {
    neighbour_interactions_density(
        d_parts_send, d_parts_recv, ci_start, ci_particle_end, cj_start,
        cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid);
    return;
  }

  /* Get the number of sorted ci particles which can potentially reach cj */
  const int ci_target_count = leaf_sort.ci_sort_count - leaf_sort.ci_first;
  /* Get the number of sorted cj particles which can potentially reach ci */
  const int cj_target_count = leaf_sort.cj_last + 1;

  /* Get the number of CUDA blocks required by each pruned target range */
  const int ci_target_blocks = (ci_target_count + GPU_THREAD_BLOCK_SIZE - 1)
      /GPU_THREAD_BLOCK_SIZE;
  const int cj_target_blocks = (cj_target_count + GPU_THREAD_BLOCK_SIZE - 1)/
      GPU_THREAD_BLOCK_SIZE;

  /* Check that the reduced density target ranges are valid */
  if ((ci_target_count < 0 ||
       ci_target_count > leaf_sort.ci_sort_count ||
       cj_target_count < 0 ||
       cj_target_count > leaf_sort.cj_sort_count) &&
      b_id_local == 0 && tid == 0)
    printf(
        "Invalid reduced density target range leaf=%d "
        "ci_first=%d ci_count=%d ci_targets=%d "
        "cj_last=%d cj_count=%d cj_targets=%d\n",
        leafid,
        leaf_sort.ci_first,
        leaf_sort.ci_sort_count,
        ci_target_count,
        leaf_sort.cj_last,
        leaf_sort.cj_sort_count,
        cj_target_count);

  /*Testing to see if the kernel works*/
  /* Use sorted target particles for pair interactions */
  /* Interact the reduced ci target range with the complete cj source cell */

  if (b_id_local < ci_target_blocks)
    neighbour_interactions_density_sorted(d_parts_send, d_parts_recv, d_sort_keys, d_sort_values, leaf_sort.ci_sort_start,
        leaf_sort.ci_first, ci_target_count, leaf_sort.cj_sort_start, leaf_sort.cj_sort_count, leaf_sort.dx_max,
        leaf_sort.rshift, true /*Source range comes from the low end of cj*/, ci_target_shift, cj_source_shift,
        b_id_local, tid);

  /* Repeat for the opposite interaction direction */
  /* Interact the reduced cj target range with the complete ci source cell */

  if (b_id_local < cj_target_blocks)
    neighbour_interactions_density_sorted(d_parts_send, d_parts_recv, d_sort_keys, d_sort_values, leaf_sort.cj_sort_start,
        0, cj_target_count, leaf_sort.ci_sort_start, leaf_sort.ci_sort_count, leaf_sort.dx_max, leaf_sort.rshift,
        false /*Source range comes from the high end of ci*/, cj_target_shift, ci_source_shift, b_id_local, tid);
  return;

  /* Cell i is much larger than cell j: Blocks map over cell i. */
  if (use_ci_source_parallel) {

	/* Do ci <- cj: Cell i is the larger target, so use the target-parallel
	 * implementation.*/
	neighbour_interactions_density(
        d_parts_send, d_parts_recv, ci_start, ci_particle_end, cj_start,
        cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid);

    /* Do cj <- ci: Cell i is now the larger source. Continue to map threads over cell i
     * and reduce their contributions into target particles in cell j. */
	neighbour_interactions_density_j_parallel(
        d_parts_send, d_parts_recv, cj_start, cj_particle_end, ci_start,
        ci_particle_end, cj_target_shift, ci_source_shift, b_id_local, tid);

    return;
  }

  /* Cell j is much larger than cell i: Blocks map over cell j. */
  if (use_cj_source_parallel) {

	/* Do ci <- cj: Cell j is the larger source. Threads map over cell j and reduce their
	 * contributions into target particles in cell i. */
	neighbour_interactions_density_j_parallel(
        d_parts_send, d_parts_recv, ci_start, ci_particle_end, cj_start,
        cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid);

	/* Do cj <- ci: Cell j is then the larger target, so use the target-parallel
	 * implementation. */
	neighbour_interactions_density(
        d_parts_send, d_parts_recv, cj_start, cj_particle_end, ci_start,
        ci_particle_end, cj_target_shift, ci_source_shift, b_id_local, tid);

    return;
  }

  /* Similar cell sizes: Use the target-parallel implementation for both directions.
   * Since blocks are allocated using max(ni, nj), some blocks will contain no
   * valid per-thread target particles for the smaller cell. The functions
   * handles this through i_in_range to ignore OOB particles. */

  /* Blocks were allocated using max(ni, nj), so not every block is necessarily
   * required for both interaction directions.
   * Skip a calculation when b_id_local lies outside the
   * block range required by that target cell.
   * This is intended to minimise atomic contentions, etc.*/
  const bool do_ci_target = (b_id_local < ci_blocks);
  const bool do_cj_target = (b_id_local < cj_blocks);
  /*Do ci <- cj*/
  if(do_ci_target)
	  neighbour_interactions_density(
      d_parts_send, d_parts_recv, ci_start, ci_particle_end, cj_start,
      cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid);
  /*Now do cj <- ci*/
  if(do_cj_target)
	  neighbour_interactions_density(
      d_parts_send, d_parts_recv, cj_start, cj_particle_end, ci_start,
      ci_particle_end, cj_target_shift, ci_source_shift, b_id_local, tid);
}

/**
 * @brief Naive kernel computing the gradient interactions of a single particle
 *
 * @param d_parts_send array of particle data received from CPU
 * @param d_parts_recv array of particle data to write results into
 * @param i_start first particle in cell i
 * @param i_end last particle in cell i
 * @param j_start first particle in cell j
 * @param j_end last particle in cell j
 * @param shift_i shifts for particles in cell i
 * @param shift_j shifts for particles in cell j
 * @param b_id_local within the GPU thread blocks acting on this cell what is my
 * id. Needed to figure out which range of particles each CUDA block will work
 * on
 * @param t_id the current threads id in the list of threads in the block
 * @param d_a current cosmological expansion factor
 * @param d_H current Hubble constant
 */
__device__ __forceinline__ void neighbour_interactions_gradient(
    const struct gpu_part_send_g *__restrict__ d_parts_send,
    struct gpu_part_recv_g *__restrict__ d_parts_recv, int i_start, int i_end,
    int j_start, int j_end, const double3 shift_i_d, const double3 shift_j_d,
    int b_id_local, int tid, float d_a, float d_H) {

  /*Declare a variable to use up allocated shared memory*/
  extern __shared__ unsigned char smem[];
  /* TODO: Should add float2 in shared for avisc and vsig*/
  /*Assign range of memory to use for x, y, z and h*/
  double2 *s_x_y = reinterpret_cast<double2 *>(smem);
  double2 *s_z_h =
      reinterpret_cast<double2 *>(s_x_y + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for velocity (u, v, w) and mass*/
  float4 *s_vx_m =
      reinterpret_cast<float4 *>(s_z_h + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for energy u, density rho, speed of sound c,
   * alpha visc*/
  float4 *s_u_rho_c_aviscmax =
      reinterpret_cast<float4 *>(s_vx_m + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for energy u, density rho, speed of sound c,
   * alpha visc*/
  float4 *s_avisc_vsig = reinterpret_cast<float4 *>(s_u_rho_c_aviscmax +
                                                    2 * GPU_THREAD_BLOCK_SIZE);

  /*Map this thread to its i-particle*/
  const int i_id = b_id_local * GPU_THREAD_BLOCK_SIZE + tid + i_start;
  /*Is the id in the cell we need to work on?*/
  const bool i_in_range = (i_id < i_end);
  int i_has_neighbour = 0;

  /* Initialise particle i's data. Needed since we require definition
   * before checking if i_in_range below */
  float xi = 0.f, yi = 0.f, zi = 0.f, hi = 0.f;
  float vxi = 0.f, vyi = 0.f, vzi = 0.f;
  float energyi = 0.f, ci = 0.f;
  float vsigi = 0.f, lapui = 0.f, avisc_maxi = 0.f;
  float hi_inv = 0.f, hig2 = 0.f;

  /*Do not do any calculation if i_id is not in cell i range of particles*/
  if (i_in_range) {

    /* First, grab handles. */
    const struct gpu_part_data_g pi = d_parts_send[i_id].p_data;

    /*Calculate i's position local to the cell*/
    xi = (pi.x_y.x - shift_i_d.x);
    yi = (pi.x_y.y - shift_i_d.y);
    zi = (pi.z_h.x - shift_i_d.z);
    /*Get particle i smoothing length*/
    hi = (pi.z_h.y);
    /*Find my velocities, mass not needed for particle i*/
    vxi = pi.vx_m.x;
    vyi = pi.vx_m.y;
    vzi = pi.vx_m.z;

    /*Now get energy i and speed of sound from u_rho_c_aviscmax (u, rho, c,
     * aviscmax) rho not needed*/
    energyi = pi.u_rho_c_aviscmax.x;
    /*rhoi  = pi.u_rho_c_aviscmax.y;*/
    ci = pi.u_rho_c_aviscmax.z;
    /* Get previous value of avisc and vsig. lapu will be incremented while
     * for avisc we want to find the maximum. Set lapu to zero. We read the
     * actula avisc for i here not aviscmax*/
    avisc_maxi = pi.u_rho_c_aviscmax.w;
    /*Now get vsigi. avisc i not needed since we use aviscmax above*/
    vsigi = pi.avisc_vsig.y;
    /*lapui incremeneted at the end. Initialise to zero for j loop*/
    lapui = 0.f;
    /*Calculate smoothing length related parameters*/
    hi_inv = 1.0f / hi;
    hig2 = (hi * hi) * kernel_gamma2;
  }

  /* Cosmology terms for the signal velocity */
  const float fac_mu = d_pow_three_gamma_minus_five_over_two(d_a);
  const float a2_Hubble = d_a * d_a * d_H;

  /*const to avoid div by zero*/
  //  constexpr float eps = 1e-24f;

  /* Number of tiles. How many times to de we need to load GPU_
   * THREAD_BLOCK_SIZE particles to get through this cell? */
  const int numTiles =
      (j_end - j_start + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;

  /* Prefetch tile 0 into buffer 0 */
  if (numTiles > 0) {
    const int base0 = j_start;
    const int tileCount0 = min(GPU_THREAD_BLOCK_SIZE, j_end - base0);

    for (int t = tid; t < tileCount0; t += GPU_THREAD_BLOCK_SIZE) {
      const int gj = base0 + t;
      __pipeline_memcpy_async(&s_x_y[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.x_y, sizeof(double2));
      __pipeline_memcpy_async(&s_z_h[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.z_h, sizeof(double2));
      __pipeline_memcpy_async(&s_vx_m[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.vx_m, sizeof(float4));
      __pipeline_memcpy_async(
          &s_u_rho_c_aviscmax[0 * GPU_THREAD_BLOCK_SIZE + t],
          &d_parts_send[gj].p_data.u_rho_c_aviscmax, sizeof(float4));
      __pipeline_memcpy_async(&s_avisc_vsig[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.avisc_vsig,
                              sizeof(float4));
    }
    __pipeline_commit();
  }
  /* Loop over tiles prefetching of "next" tile while computing "current" */
  for (int tile = 0; tile < numTiles; ++tile) {

    /*Is this tile 0 or 1 (ping-pong tile execution and prefetching)*/
    const int buf = tile & 1;
    const int base = j_start + tile * GPU_THREAD_BLOCK_SIZE;
    const int tileCount = min(GPU_THREAD_BLOCK_SIZE, j_end - base);

    /* Make sure the current tile (already committed) is resident in shared
     * memory */
    __pipeline_wait_prior(0);
    __syncthreads();

    /* Initiate prefetch for the next tile (overlaps with compute further in the
     * loop) */
    const int nextTile = tile + 1;
    if (nextTile < numTiles) {
      /*If nextTile & 1 == 0. nextTile is even. If nextTile & 1 == 1, nextTile
       * is odd*/
      const int nextBuf = nextTile & 1;
      /*Where does the next tile begin in the buffer array?*/
      const int nextBase = j_start + nextTile * GPU_THREAD_BLOCK_SIZE;
      /*What is the number of required threads in the next tile? If we are at
       * the end of cell j's range in the buffer only read to the end of the
       * range*/
      const int nextCnt = min(GPU_THREAD_BLOCK_SIZE, j_end - nextBase);

      /*Now issue pre-fetch for next data set*/
      for (int t = tid; t < nextCnt; t += GPU_THREAD_BLOCK_SIZE) {
        const int gj = nextBase + t;
        __pipeline_memcpy_async(&s_x_y[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.x_y, sizeof(double2));
        __pipeline_memcpy_async(&s_z_h[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.z_h, sizeof(double2));
        __pipeline_memcpy_async(&s_vx_m[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.vx_m, sizeof(float4));
        __pipeline_memcpy_async(
            &s_u_rho_c_aviscmax[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
            &d_parts_send[gj].p_data.u_rho_c_aviscmax, sizeof(float4));
        __pipeline_memcpy_async(
            &s_avisc_vsig[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
            &d_parts_send[gj].p_data.avisc_vsig, sizeof(float4));
      }
      /*Commit but don't sync, syncing is done at the end of computations*/
      __pipeline_commit();
    }
    /* Run computations on the current tile (buf)*/
    if (i_in_range) {
      /* Start the neighbour interactions */
#pragma unroll 4
      for (int t = 0; t < tileCount; ++t) {

        /* We need to construct the maximal signal velocity between our particle
         * and all of it's neighbours */
        /*grab the particle's index in the buffer array*/
        const int j_idx = base + t;
        /* Exclude self contribution. This happens at a later step. */
        if (j_idx == i_id) continue;

        /* First, grab handles. */
        const double2 pj_x_y =
            s_x_y[buf * GPU_THREAD_BLOCK_SIZE + t];  // unshifted
        const double2 pj_z_h =
            s_z_h[buf * GPU_THREAD_BLOCK_SIZE + t];  // unshifted
        const float4 pj_vx_m = s_vx_m[buf * GPU_THREAD_BLOCK_SIZE + t];
        /*Get rho, visc, energy and speed of sound*/
        const float4 pj_u_rho_c_aviscmax =
            s_u_rho_c_aviscmax[buf * GPU_THREAD_BLOCK_SIZE + t];
        /*TODO: This is over-kill for since we only need avisc for particles j
         *  but leave as-is for now until I work out a better data arrangement:
         *  We need vsig from CPU for particle i but not it's neighbours
         *  and we need aviscmax and vsig for particle i and not it's
         * neighbours*/
        const float4 pj_avisc_vsig =
            s_avisc_vsig[buf * GPU_THREAD_BLOCK_SIZE + t];
        const float xj = (pj_x_y.x - shift_j_d.x);
        const float yj = (pj_x_y.y - shift_j_d.y);
        const float zj = (pj_z_h.x - shift_j_d.z);

        /*Find particle distances*/
        const float xij = xi - xj;
        const float yij = yi - yj;
        const float zij = zi - zj;

        const float r2 = fmaf(xij, xij, fmaf(yij, yij, zij * zij));
        if (!(r2 < hig2)) continue;

        const float vxj = pj_vx_m.x, vyj = pj_vx_m.y, vzj = pj_vx_m.z,
                    mj = pj_vx_m.w;

        const float energyj = pj_u_rho_c_aviscmax.x;
        const float rhoj = pj_u_rho_c_aviscmax.y;
        const float cj = pj_u_rho_c_aviscmax.z;

        const float aviscj = pj_avisc_vsig.x;

        avisc_maxi = fmaxf(avisc_maxi, aviscj);
        const float inv_r = rsqrtf(r2);
        const float r = r2 * inv_r;

        const float dvx = vxi - vxj;
        const float dvy = vyi - vyj;
        const float dvz = vzi - vzj;

        const float dvdr = fmaf(dvx, xij, fmaf(dvy, yij, dvz * zij));
        const float dvdr_Hubble = dvdr + a2_Hubble * r2;

        /* Are the particles moving towards each others ? */
        const float omega_ij = fminf(dvdr_Hubble, 0.f);
        const float mu_ij =
            fac_mu * inv_r * omega_ij; /* This is 0 or negative */

        /* Signal velocity (update running max across neighbors; initialised as
         * vsigi) */
        const float new_v_sig = ci + cj - const_viscosity_beta * mu_ij;
        /* Update if we need to */
        vsigi = fmaxf(vsigi, new_v_sig);

        /* Calculate Del^2 u for the thermal diffusion coefficient. */
        /* Need to get some kernel values F_ij = wi_dx */
        float wi, wi_dx;
        const float ui = r * hi_inv;
        d_kernel_deval(ui, &wi, &wi_dx);

        const float delta_u_factor = (energyi - energyj) * inv_r;
        lapui += mj * delta_u_factor * wi_dx * (1.0f / rhoj);
        i_has_neighbour = 1;
      }
    }

    __syncthreads();
  }

  /*Conditional to prevent writing out of bounds of this computation*/
  if (i_in_range && i_has_neighbour) {
    /*aviscmax*/
    atomicMaxFloat(&d_parts_recv[i_id].aviscmax_vsig_lapu.x, avisc_maxi);
    /*vsig*/
    atomicMaxFloat(&d_parts_recv[i_id].aviscmax_vsig_lapu.y, vsigi);
    /*lapu*/
    atomicAdd(&d_parts_recv[i_id].aviscmax_vsig_lapu.z, lapui);
  }
}

/**
 * @brief Naive kernel computing the gradient interactions of a single particle
 *
 * @param d_parts_send array of particle data received from CPU
 * @param d_parts_recv array of particle data to write results into
 * @param i_start first particle in cell i
 * @param i_end last particle in cell i
 * @param j_start first particle in cell j
 * @param j_end last particle in cell j
 * @param shift_i shifts for particles in cell i
 * @param shift_j shifts for particles in cell j
 * @param b_id_local within the GPU thread blocks acting on this cell what is my
 * id. Needed to figure out which range of particles each CUDA block will work
 * on
 * @param t_id the current threads id in the list of threads in the block
 * @param d_a current cosmological expansion factor
 * @param d_H current Hubble constant
 */
__device__ __forceinline__ void neighbour_interactions_gradient_sorted(
    const struct gpu_part_send_g *__restrict__ d_parts_send,
    struct gpu_part_recv_g *__restrict__ d_parts_recv,
    const struct gpu_sort_entry *__restrict__ d_sort_entries,
    int i_sort_start, int i_sort_first, int i_sort_count,
    int j_sort_start, int j_sort_count,
    const float dx_max, const float rshift, const bool source_from_left,
    const double3 shift_i_d, const double3 shift_j_d,
    int b_id_local, int tid, float d_a, float d_H) {

  /*Declare a variable to use up allocated shared memory*/
  extern __shared__ unsigned char smem[];
  /* Use the start of shared memory to reduce the target source boundaries */
  float *s_boundary = reinterpret_cast<float *>(smem);
  /* Store the source range required by all targets in this CUDA block */
  __shared__ int block_j_first;
  __shared__ int block_j_last;
  /* TODO: Should add float2 in shared for avisc and vsig*/
  /*Assign range of memory to use for x, y, z and h*/
  double2 *s_x_y = reinterpret_cast<double2 *>(smem);
  double2 *s_z_h =
      reinterpret_cast<double2 *>(s_x_y + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for velocity (u, v, w) and mass*/
  float4 *s_vx_m =
      reinterpret_cast<float4 *>(s_z_h + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for energy u, density rho, speed of sound c,
   * alpha visc*/
  float4 *s_u_rho_c_aviscmax =
      reinterpret_cast<float4 *>(s_vx_m + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for energy u, density rho, speed of sound c,
   * alpha visc*/
  float4 *s_avisc_vsig = reinterpret_cast<float4 *>(s_u_rho_c_aviscmax +
                                                    2 * GPU_THREAD_BLOCK_SIZE);

  /* Map this thread to its position in the reduced sorted target list */
  const int i_target_id = b_id_local * GPU_THREAD_BLOCK_SIZE + tid;
  /* Check that this thread maps to a candidate target particle */
  const bool i_in_range = (i_target_id < i_sort_count);
  /* Map the reduced target index back into the complete sorted list */
  const int i_sort_id = i_sort_first + i_target_id;
  /* Get the target particle's absolute index in the packed particle buffer */
  int i_id = -1;
  /* Get the target particle's position along the pair sort direction */
  float i_sort_d = 0.f;
  if (i_in_range) {
    const struct gpu_sort_entry i_sort = d_sort_entries[i_sort_start + i_sort_id];
    i_id = i_sort.i;
    i_sort_d = i_sort.d;
  }

  int i_has_neighbour = 0;

  /* Initialise particle i's data. Needed since we require definition
   * before checking if i_in_range below */
  float xi = 0.f, yi = 0.f, zi = 0.f, hi = 0.f;
  float vxi = 0.f, vyi = 0.f, vzi = 0.f;
  float energyi = 0.f, ci = 0.f;
  float vsigi = 0.f, lapui = 0.f, avisc_maxi = 0.f;
  float hi_inv = 0.f, hig2 = 0.f;

  /*Do not do any calculation if i_id is not in cell i range of particles*/
  if (i_in_range) {

    /* First, grab handles. */
    const struct gpu_part_data_g pi = d_parts_send[i_id].p_data;

    /*Calculate i's position local to the cell*/
    xi = (pi.x_y.x - shift_i_d.x);
    yi = (pi.x_y.y - shift_i_d.y);
    zi = (pi.z_h.x - shift_i_d.z);
    /*Get particle i smoothing length*/
    hi = (pi.z_h.y);
    /*Find my velocities, mass not needed for particle i*/
    vxi = pi.vx_m.x;
    vyi = pi.vx_m.y;
    vzi = pi.vx_m.z;

    /*Now get energy i and speed of sound from u_rho_c_aviscmax (u, rho, c,
     * aviscmax) rho not needed*/
    energyi = pi.u_rho_c_aviscmax.x;
    /*rhoi  = pi.u_rho_c_aviscmax.y;*/
    ci = pi.u_rho_c_aviscmax.z;
    /* Get previous value of avisc and vsig. lapu will be incremented while
     * for avisc we want to find the maximum. Set lapu to zero. We read the
     * actula avisc for i here not aviscmax*/
    avisc_maxi = pi.u_rho_c_aviscmax.w;
    /*Now get vsigi. avisc i not needed since we use aviscmax above*/
    vsigi = pi.avisc_vsig.y;
    /*lapui incremeneted at the end. Initialise to zero for j loop*/
    lapui = 0.f;
    /*Calculate smoothing length related parameters*/
    hi_inv = 1.0f / hi;
    hig2 = (hi * hi) * kernel_gamma2;
  }

  /* Calculate the furthest sorted source position which can interact with this target */
  const float i_reach = hi * kernel_gamma;
  const float i_source_boundary = get_sorted_source_boundary(i_sort_d, i_reach, dx_max, rshift, source_from_left, i_in_range);

  /* Find the source range required by the targets in this CUDA block */
  get_sorted_source_range_entries(d_sort_entries, s_boundary, j_sort_start, j_sort_count, i_source_boundary, source_from_left, tid, &block_j_first, &block_j_last);

  /* Cosmology terms for the signal velocity */
  const float fac_mu = d_pow_three_gamma_minus_five_over_two(d_a);
  const float a2_Hubble = d_a * d_a * d_H;

  /*const to avoid div by zero*/
  //  constexpr float eps = 1e-24f;

  /* Number of tiles. How many times to de we need to load GPU_
   * THREAD_BLOCK_SIZE particles to get through this cell? */
  const int numTiles = (block_j_last - block_j_first + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;

  /* Prefetch tile 0 into buffer 0 */
  if (numTiles > 0) {
    const int base0 = block_j_first;
    const int tileCount0 = min(GPU_THREAD_BLOCK_SIZE, block_j_last - base0);

    for (int t = tid; t < tileCount0; t += GPU_THREAD_BLOCK_SIZE) {
      const int j_sort_id = base0 + t;
      const int gj = d_sort_entries[j_sort_start + j_sort_id].i;
      __pipeline_memcpy_async(&s_x_y[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.x_y, sizeof(double2));
      __pipeline_memcpy_async(&s_z_h[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.z_h, sizeof(double2));
      __pipeline_memcpy_async(&s_vx_m[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.vx_m, sizeof(float4));
      __pipeline_memcpy_async(
          &s_u_rho_c_aviscmax[0 * GPU_THREAD_BLOCK_SIZE + t],
          &d_parts_send[gj].p_data.u_rho_c_aviscmax, sizeof(float4));
      __pipeline_memcpy_async(&s_avisc_vsig[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.avisc_vsig,
                              sizeof(float4));
    }
    __pipeline_commit();
  }
  /* Loop over tiles prefetching of "next" tile while computing "current" */
  for (int tile = 0; tile < numTiles; ++tile) {

    /*Is this tile 0 or 1 (ping-pong tile execution and prefetching)*/
    const int buf = tile & 1;
    const int base = block_j_first + tile * GPU_THREAD_BLOCK_SIZE;
    const int tileCount = min(GPU_THREAD_BLOCK_SIZE, block_j_last - base);

    /* Make sure the current tile (already committed) is resident in shared
     * memory */
    __pipeline_wait_prior(0);
    __syncthreads();

    /* Initiate prefetch for the next tile (overlaps with compute further in the
     * loop) */
    const int nextTile = tile + 1;
    if (nextTile < numTiles) {
      /*If nextTile & 1 == 0. nextTile is even. If nextTile & 1 == 1, nextTile
       * is odd*/
      const int nextBuf = nextTile & 1;
      /*Where does the next tile begin in the buffer array?*/
      const int nextBase = block_j_first + nextTile * GPU_THREAD_BLOCK_SIZE;
      /*What is the number of required threads in the next tile? If we are at
       * the end of cell j's range in the buffer only read to the end of the
       * range*/
      const int nextCnt = min(GPU_THREAD_BLOCK_SIZE, block_j_last - nextBase);

      /*Now issue pre-fetch for next data set*/
      for (int t = tid; t < nextCnt; t += GPU_THREAD_BLOCK_SIZE) {
        const int j_sort_id = nextBase + t;
        const int gj = d_sort_entries[j_sort_start + j_sort_id].i;
        __pipeline_memcpy_async(&s_x_y[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.x_y, sizeof(double2));
        __pipeline_memcpy_async(&s_z_h[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.z_h, sizeof(double2));
        __pipeline_memcpy_async(&s_vx_m[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.vx_m, sizeof(float4));
        __pipeline_memcpy_async(
            &s_u_rho_c_aviscmax[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
            &d_parts_send[gj].p_data.u_rho_c_aviscmax, sizeof(float4));
        __pipeline_memcpy_async(
            &s_avisc_vsig[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
            &d_parts_send[gj].p_data.avisc_vsig, sizeof(float4));
      }
      /*Commit but don't sync, syncing is done at the end of computations*/
      __pipeline_commit();
    }
    /* Run computations on the current tile (buf)*/
    if (i_in_range) {
      /* Start the neighbour interactions */
#pragma unroll 4
      for (int t = 0; t < tileCount; ++t) {

        /* We need to construct the maximal signal velocity between our particle
         * and all of it's neighbours */
        /*grab the particle's index in the buffer array*/
        const int j_sort_id = base + t;
        /* Get the source particle's sorted position and packed particle index */
        const struct gpu_sort_entry j_sort = d_sort_entries[j_sort_start + j_sort_id];
        /* Skip source particles which cannot reach this target particle */
        if (source_from_left) {
          if (j_sort.d >= i_source_boundary) continue;
        } else {
          if (j_sort.d <= i_source_boundary) continue;
        }
        const int j_idx = j_sort.i;
        /* Exclude self contribution. This happens at a later step. */
        if (j_idx == i_id) continue;

        /* First, grab handles. */
        const double2 pj_x_y =
            s_x_y[buf * GPU_THREAD_BLOCK_SIZE + t];  // unshifted
        const double2 pj_z_h =
            s_z_h[buf * GPU_THREAD_BLOCK_SIZE + t];  // unshifted
        const float4 pj_vx_m = s_vx_m[buf * GPU_THREAD_BLOCK_SIZE + t];
        /*Get rho, visc, energy and speed of sound*/
        const float4 pj_u_rho_c_aviscmax =
            s_u_rho_c_aviscmax[buf * GPU_THREAD_BLOCK_SIZE + t];
        /*TODO: This is over-kill for since we only need avisc for particles j
         *  but leave as-is for now until I work out a better data arrangement:
         *  We need vsig from CPU for particle i but not it's neighbours
         *  and we need aviscmax and vsig for particle i and not it's
         * neighbours*/
        const float4 pj_avisc_vsig =
            s_avisc_vsig[buf * GPU_THREAD_BLOCK_SIZE + t];
        const float xj = (pj_x_y.x - shift_j_d.x);
        const float yj = (pj_x_y.y - shift_j_d.y);
        const float zj = (pj_z_h.x - shift_j_d.z);

        /*Find particle distances*/
        const float xij = xi - xj;
        const float yij = yi - yj;
        const float zij = zi - zj;

        const float r2 = fmaf(xij, xij, fmaf(yij, yij, zij * zij));
        if (!(r2 < hig2)) continue;

        const float vxj = pj_vx_m.x, vyj = pj_vx_m.y, vzj = pj_vx_m.z,
                    mj = pj_vx_m.w;

        const float energyj = pj_u_rho_c_aviscmax.x;
        const float rhoj = pj_u_rho_c_aviscmax.y;
        const float cj = pj_u_rho_c_aviscmax.z;

        const float aviscj = pj_avisc_vsig.x;

        avisc_maxi = fmaxf(avisc_maxi, aviscj);
        const float inv_r = rsqrtf(r2);
        const float r = r2 * inv_r;

        const float dvx = vxi - vxj;
        const float dvy = vyi - vyj;
        const float dvz = vzi - vzj;

        const float dvdr = fmaf(dvx, xij, fmaf(dvy, yij, dvz * zij));
        const float dvdr_Hubble = dvdr + a2_Hubble * r2;

        /* Are the particles moving towards each others ? */
        const float omega_ij = fminf(dvdr_Hubble, 0.f);
        const float mu_ij =
            fac_mu * inv_r * omega_ij; /* This is 0 or negative */

        /* Signal velocity (update running max across neighbors; initialised as
         * vsigi) */
        const float new_v_sig = ci + cj - const_viscosity_beta * mu_ij;
        /* Update if we need to */
        vsigi = fmaxf(vsigi, new_v_sig);

        /* Calculate Del^2 u for the thermal diffusion coefficient. */
        /* Need to get some kernel values F_ij = wi_dx */
        float wi, wi_dx;
        const float ui = r * hi_inv;
        d_kernel_deval(ui, &wi, &wi_dx);

        const float delta_u_factor = (energyi - energyj) * inv_r;
        lapui += mj * delta_u_factor * wi_dx * (1.0f / rhoj);
        i_has_neighbour = 1;
      }
    }

    __syncthreads();
  }

  /*Conditional to prevent writing out of bounds of this computation*/
  if (i_in_range && i_has_neighbour) {
    /*aviscmax*/
    atomicMaxFloat(&d_parts_recv[i_id].aviscmax_vsig_lapu.x, avisc_maxi);
    /*vsig*/
    atomicMaxFloat(&d_parts_recv[i_id].aviscmax_vsig_lapu.y, vsigi);
    /*lapu*/
    atomicAdd(&d_parts_recv[i_id].aviscmax_vsig_lapu.z, lapui);
  }
}

/*For use in optimising the kernel in-case we have greatly disparate cell-sizes:
 * Instead of using shared memory for pre-fetching we use shared memory for
 * thread-block-wise reductions before writing to global memory*/
struct gradient_block_partial {
  /* Maximum neighbour viscosity parameter. */
  float aviscmax;
  /* Maximum signal velocity. */
  float vsig;
  /* Sum of the thermal diffusion Laplacian contribution. */
  float lapu;
  /*Do any "j" particles in this block interact with the particle i we are reducing values for?*/
  int has_neighbour;
};

/**
 * @brief Compute i <- j gradient interactions while assigning one particle
 * from cell j to each CUDA thread in case count j >> count i.
 * The mathematical interaction direction remains i <- j. The difference from
 * neighbour_interactions_density() is that CUDA threads are distributed over
 * the source j cell rather than the target i cell.
 * Each block handles up to GPU_THREAD_BLOCK_SIZE particles from cell j. For
 * each target particle in cell i, the contributions from those j particles
 * are reduced within the block. Thread zero atomically adds the block result
 * to the target particle.
 * Shared memory is used only for block-wise accumulation. Particle i data is
 * read directly from global memory.
 * The block mapping must be based on the number of particles in cell j.
 *
 * This path should only be used when cell i is substantially smaller than
 * cell j because one block reduction is required for every target i (highly
 * inefficient if count_i >= count_j).
 *
 * For every target particle i:
 *
 *   - each thread calculates the contribution from one source particle j;
 *   - aviscmax is reduced using a block-wise maximum;
 *   - vsig is reduced using a block-wise maximum;
 *   - lapu is reduced using a block-wise sum;
 *   - thread zero atomically accumulates the block result.
 *
 * Shared memory is used only for block-wise reduction. Particle data is read
 * directly from global memory.
 *
 * The block mapping must be based on the number of particles in larger source cell j.
 *
 * @param d_parts_send array of particle data received from CPU
 * @param d_parts_recv array of particle data to write results into
 * @param i_start first particle in cell i
 * @param i_end last particle in cell i
 * @param j_start first particle in cell j
 * @param j_end last particle in cell j
 * @param shift_i shifts for particles in cell i
 * @param shift_j shifts for particles in cell j
 * @param b_id_local within the GPU thread blocks acting on this cell what is my
 * id. Needed to figure out which range of particles each CUDA block will work
 * on
 * @param t_id the current threads id in the list of threads in the block
 * @param d_a current cosmological expansion factor
 * @param d_H current Hubble constant
 */
__device__ __forceinline__ void neighbour_interactions_gradient_j_parallel(
    const struct gpu_part_send_g *__restrict__ d_parts_send,
    struct gpu_part_recv_g *__restrict__ d_parts_recv, int i_start, int i_end,
    int j_start, int j_end, const double3 shift_i_d, const double3 shift_j_d,
    int b_id_local, int tid, float d_a, float d_H) {

  /* Declare shared memory used for block reduction. */
  extern __shared__ __align__(16) unsigned char smem[];
  gradient_block_partial *const s_partial =
      reinterpret_cast<gradient_block_partial *>(smem);

  /* Map this thread to one particle in cell j. We scatter sum from particles in
   * cell j to particles in cell i */
  const int j_id = j_start + b_id_local * GPU_THREAD_BLOCK_SIZE + tid;
  /*Is the particle j_id in the cell we need to work on? Needed to prevent
   * un-necessary/stray threads from reading/writing OOB.*/
  const bool j_in_range = (j_id < j_end);

  /* Load the source j particle once and retain it in registers while this
   * thread loops over all target particles in cell i.
   * Out-of-range threads retain zero values but must still participate in
   * every block-wide synchronisation and reduction (otherwise code hangs). */
  float xj = 0.f;
  float yj = 0.f;
  float zj = 0.f;
  float vxj = 0.f;
  float vyj = 0.f;
  float vzj = 0.f;
  float mj = 0.f;
  float energyj = 0.f;
  float rhoj = 0.f;
  float cj = 0.f;
  float aviscj = 0.f;

  /*Get properties (position, velocity, mass) needed for particle j*/
  if (j_in_range) {

    const struct gpu_part_data_g pj = d_parts_send[j_id].p_data;

    xj = (float)(pj.x_y.x - shift_j_d.x);
    yj = (float)(pj.x_y.y - shift_j_d.y);
    zj = (float)(pj.z_h.x - shift_j_d.z);

    vxj = pj.vx_m.x;
    vyj = pj.vx_m.y;
    vzj = pj.vx_m.z;

    mj = pj.vx_m.w;
    energyj = pj.u_rho_c_aviscmax.x;
    rhoj = pj.u_rho_c_aviscmax.y;
    cj = pj.u_rho_c_aviscmax.z;
    aviscj = pj.avisc_vsig.x;

  }

  /* Cosmology terms for the signal velocity. */
  const float fac_mu = d_pow_three_gamma_minus_five_over_two(d_a);
  const float a2_Hubble = d_a * d_a * d_H;

  /* Every block (of j particles) loops over all target particles in cell i. */
  for (int i_id = i_start; i_id < i_end; ++i_id) {

	/* All threads read the same target particle directly from global
	 * memory. No shared-memory tiling is used in this path. */

	/* First, grab handles. */
	const struct gpu_part_data_g pi = d_parts_send[i_id].p_data;
    const float xi = (float)(pi.x_y.x - shift_i_d.x);
    const float yi = (float)(pi.x_y.y - shift_i_d.y);
    const float zi = (float)(pi.z_h.x - shift_i_d.z);
    const float hi = (float)pi.z_h.y;
    const float vxi = pi.vx_m.x;
    const float vyi = pi.vx_m.y;
    const float vzi = pi.vx_m.z;
    const float energyi = pi.u_rho_c_aviscmax.x;
    const float ci = pi.u_rho_c_aviscmax.z;
    const float hi_inv = 1.0f / hi;
    const float hig2 = hi * hi * kernel_gamma2;

    /* These are the pre-existing target values with which the original
     * target-owned function initialises its running maxima. */
    const float initial_aviscmax = pi.u_rho_c_aviscmax.w;
    const float initial_vsig = pi.avisc_vsig.y;

    /* Include the target's initial maxima only once per block (for tid==0).
     * Initialising every thread with the same values would still produce the correct
     * maximum but would induce/perform redundant reduction work. */
    gradient_block_partial local;
    if (tid == 0) {
      local.aviscmax = initial_aviscmax;
      local.vsig = initial_vsig;
    } else {
      local.aviscmax = -FLT_MAX;
      local.vsig = -FLT_MAX;
    }

    /*Initialise Laplacian sum*/
    local.lapu = 0.f;
    local.has_neighbour = 0;

    if (j_in_range && j_id != i_id) {

      /* Now get stuff done*/
      const float xij = xi - xj;
      const float yij = yi - yj;
      const float zij = zi - zj;

      const float r2 = fmaf(xij, xij, fmaf(yij, yij, zij * zij));

      /* Gradient interactions are directional and use the smoothing
       * length of the target particle i. */
      if (r2 < hig2) {

        local.aviscmax = fmaxf(local.aviscmax, aviscj);

        const float inv_r = rsqrtf(r2);
        /* Recover some data */
        const float r = r2 * inv_r;
        /* Get the kernel for hi. */
        const float ui = r * hi_inv;
        float wi;
        float wi_dx;
        d_kernel_deval(ui, &wi, &wi_dx);

        const float dvx = vxi - vxj;
        const float dvy = vyi - vyj;
        const float dvz = vzi - vzj;
        const float dvdr = fmaf(dvx, xij, fmaf(dvy, yij, dvz * zij));
        const float dvdr_Hubble = dvdr + a2_Hubble * r2;

        /* Are the particles moving towards each other? */
        const float omega_ij = fminf(dvdr_Hubble, 0.f);
        const float mu_ij = fac_mu * inv_r * omega_ij;

        /* Signal velocity (update running max across neighbors; initialised as
         * vsigi) */
        const float new_v_sig = ci + cj - const_viscosity_beta * mu_ij;
        /* Update if we need to */
        local.vsig = fmaxf(local.vsig, new_v_sig);

        /* Calculate Del^2 u for the thermal diffusion coefficient. */
        const float delta_u_factor = (energyi - energyj) * inv_r;
        local.lapu += mj * delta_u_factor * wi_dx * (1.0f / rhoj);
        local.has_neighbour = 1;
      }
    }

    /* Store one partial gradient result per CUDA thread. */
    s_partial[tid] = local;
    /* Now sync threads to ensure all threads have written their contribution*/
    __syncthreads();

    /* Block-wide reduction to s_partial[0]:
     * GPU_THREAD_BLOCK_SIZE must be a power of two and blockDim.x must equal
     * GPU_THREAD_BLOCK_SIZE. GPU_THREAD_BLOCK_SIZE >> 1 is bitwise shift
     * (essentially division by two) offset >>= 1 is offset = offset >> 1 for
     * each iteration we divide the offset by two and then add the sum to tid
     * finally ending in s_partial[0] containing the sum of BLOCK_SIZE elements
     * The two maximum quantities use fmaxf(), while lapu is summed. */
    for (int offset = GPU_THREAD_BLOCK_SIZE >> 1; offset > 0; offset >>= 1) {
      if (tid < offset) {
        s_partial[tid].aviscmax =
            fmaxf(s_partial[tid].aviscmax, s_partial[tid + offset].aviscmax);
        s_partial[tid].vsig =
            fmaxf(s_partial[tid].vsig, s_partial[tid + offset].vsig);
        s_partial[tid].lapu += s_partial[tid + offset].lapu;
        /* OR-reduce the neighbour flags so s_partial[0].has_neighbour is 1 if any
         * thread in this block found a j-particle that interacts with the current
         * target particle i. This lets us avoid global atomics when no block/i-particle
         * interactions are found. */
        s_partial[tid].has_neighbour |= s_partial[tid + offset].has_neighbour;
      }
      __syncthreads();
    }

    /* Different blocks process different ranges of cell j. Consequently,
     * the block-reduced results must still be atomically accumulated into
     * the target particle. */
    if (tid == 0) {
      const gradient_block_partial result = s_partial[0];
      if(result.has_neighbour){
        atomicMaxFloat(&d_parts_recv[i_id].aviscmax_vsig_lapu.x, result.aviscmax);
        atomicMaxFloat(&d_parts_recv[i_id].aviscmax_vsig_lapu.y, result.vsig);
        atomicAdd(&d_parts_recv[i_id].aviscmax_vsig_lapu.z, result.lapu);
      }
    }

    /* Ensure thread zero has finished reading s_partial[0] before the
     * shared-memory array is reused for the next target particle. */
    __syncthreads();
  }
}

#ifndef GRADIENT_CELL_COUNT_RATIO
#define GRADIENT_CELL_COUNT_RATIO 8
#endif

__global__ void cuda_kernel_gradient(
    const struct gpu_part_send_g *__restrict__ d_parts_send,
    struct gpu_part_recv_g *__restrict__ d_parts_recv, const float d_a,
    const float d_H, const int4 *__restrict__ d_cell_i_j_start_end,
    const int4 *__restrict__ d_block_leaf_id,
    const struct gpu_sort_entry *__restrict__ d_sort_entries,
    const struct gpu_leaf_sort_metadata *__restrict__ d_leaf_sort_metadata,
    const double3 space_dim, const int tester_param) {


  /* Grab handles for path decision making parameters*/
  const int min_count_ratio_for_source_parallel(GRADIENT_CELL_COUNT_RATIO), min_blocks_for_source_parallel(tester_param), min_blocks_for_target_parallel(MIN_TARGET_BLOCKS);

  /* Figure out which range of particles this block will work on. */
  const int bid = blockIdx.x;
  /* What is the leaf computation this block will work on? */
  const int leafid = d_block_leaf_id[bid].x;
  /*In case we need more than one block to run this leaf computation we need to
   * know where in the group of blocks acting on a cell we are. bid_0 is the id
   * of the first block acting on this cell*/
  const int bid_0 = d_block_leaf_id[bid].y;
  const int corner_computation = d_block_leaf_id[bid].z;
  /* Get the directional sort metadata for this leaf computation */
  const struct gpu_leaf_sort_metadata leaf_sort = d_leaf_sort_metadata[leafid];

  /* Get the start and end positions of cells i and j. */
  const int4 cell_se = d_cell_i_j_start_end[leafid];

  /*Grab indices for where cells i and j start and end in d_parts_send array*/
  const int ci_start = cell_se.x;
  const int ci_end = cell_se.y;
  const int cj_start = cell_se.z;
  const int cj_end = cell_se.w;

  /*We can now find our block index in a local reference to this cell*/
  /* Block index local to this leaf computation. */
  const int b_id_local = bid - bid_0;
  /*This thread's ID within the block*/
  const int tid = threadIdx.x;

  /* The final entry in each cell range stores the cell position and is not a particle.
   * ci_particle_end corresponds to the last particle in the array d_parts_send*/
  const int ci_particle_end = ci_end - 1;
  const int cj_particle_end = cj_end - 1;

  /*Find the number of particles in cells i and j. Needed for decision making later*/
  const int ni = ci_particle_end - ci_start;
  const int nj = cj_particle_end - cj_start;

  /* d_block_leaf_id is constructed using max(ni, nj). Therefore,
   * b_id_local naturally maps over the larger cell for either path if assymetric (ni >> nj or vice-versa). */
  const bool ci_much_larger = ni >= min_count_ratio_for_source_parallel * nj;
  const bool cj_much_larger = nj >= min_count_ratio_for_source_parallel * ni;

  /*How many CUDA blocks can ci and cj be split to?*/
  const int ci_blocks = (ni + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;
  const int cj_blocks = (nj + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;

  /*For calculating the interaction ci->cj, check to see if:
   * a) ci is much larger. b) Using cj to parallelise work following standard "target" path will NOT create enough
   * blocks to be efficient. c) Using ci to parallelise following the "source" path will create enough blocks
   * to be efficient. If any condition is false, use source-parallel path.*/
  const bool use_ci_source_parallel = ci_much_larger && cj_blocks <= min_blocks_for_target_parallel &&
      ci_blocks >= min_blocks_for_source_parallel && !corner_computation;
   /* Do the same for cj->ci */
  const bool use_cj_source_parallel = cj_much_larger && ci_blocks <= min_blocks_for_target_parallel &&
      cj_blocks >= min_blocks_for_source_parallel && !corner_computation;

  /* Get cell positions. The cell position is stored as the final entry in
   * each cell's packed particle range. */
  const auto ci_loc = d_parts_send[ci_end - 1].c_loc;
  const auto cj_loc = d_parts_send[cj_end - 1].c_loc;

  /* Calculate the periodic shift between cells i and j if we have periodics */
  double3 shift = {0.0, 0.0, 0.0};
  const double distx = cj_loc.x.x - ci_loc.x.x;
  const double disty = cj_loc.x.y - ci_loc.x.y;
  const double distz = cj_loc.x.z - ci_loc.x.z;

  if (distx < -space_dim.x * 0.5)
    shift.x = space_dim.x;
  else if (distx > space_dim.x * 0.5)
    shift.x = -space_dim.x;

  if (disty < -space_dim.y * 0.5)
    shift.y = space_dim.y;
  else if (disty > space_dim.y * 0.5)
    shift.y = -space_dim.y;

  if (distz < -space_dim.z * 0.5)
    shift.z = space_dim.z;
  else if (distz > space_dim.z * 0.5)
    shift.z = -space_dim.z;

  /* Calculate shifts for case where we gather sums from cj (ci <- cj).
   * In this case ci is target, cj is source*/
  const double3 ci_target_shift = {shift.x + cj_loc.x.x, shift.y + cj_loc.x.y,
                                   shift.z + cj_loc.x.z};
  const double3 cj_source_shift = {cj_loc.x.x, cj_loc.x.y, cj_loc.x.z};

  /* Calculate shifts for cj <- ci. */
  const double3 cj_target_shift = {cj_loc.x.x, cj_loc.x.y, cj_loc.x.z};
  const double3 ci_source_shift = {shift.x + cj_loc.x.x, shift.y + cj_loc.x.y,
                                   shift.z + cj_loc.x.z};

  /* Self interaction: Only 1 kernel call is required */
  if (ci_start == cj_start) {
    neighbour_interactions_gradient(
    	d_parts_send, d_parts_recv, ci_start, ci_particle_end, cj_start,
		cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid, d_a, d_H);
    return;
  }

  /* Get the number of sorted ci particles which can potentially reach cj */
  const int ci_target_count = leaf_sort.ci_sort_count - leaf_sort.ci_first;

  /* Get the number of sorted cj particles which can potentially reach ci */
  const int cj_target_count = leaf_sort.cj_last + 1;

  /* Check that the reduced gradient target ranges are valid */
  if ((ci_target_count < 0 ||
       ci_target_count > leaf_sort.ci_sort_count ||
       cj_target_count < 0 ||
       cj_target_count > leaf_sort.cj_sort_count) &&
      b_id_local == 0 && tid == 0)
    printf(
        "Invalid reduced gradient target range leaf=%d "
        "ci_first=%d ci_count=%d ci_targets=%d "
        "cj_last=%d cj_count=%d cj_targets=%d\n",
        leafid,
        leaf_sort.ci_first,
        leaf_sort.ci_sort_count,
        ci_target_count,
        leaf_sort.cj_last,
        leaf_sort.cj_sort_count,
        cj_target_count);

  /* Use sorted target particles for pair interactions */
  /* Interact the reduced ci target range with the complete cj source cell */
  neighbour_interactions_gradient_sorted(d_parts_send, d_parts_recv, d_sort_entries, leaf_sort.ci_sort_start,
      leaf_sort.ci_first, ci_target_count, leaf_sort.cj_sort_start, leaf_sort.cj_sort_count, leaf_sort.dx_max,
      leaf_sort.rshift, true /*Source range comes from the low end of cj*/, ci_target_shift, cj_source_shift,
      b_id_local, tid, d_a, d_H);

  /* Repeat for the opposite interaction direction */
  /* Interact the reduced cj target range with the complete ci source cell */
  neighbour_interactions_gradient_sorted(d_parts_send, d_parts_recv, d_sort_entries, leaf_sort.cj_sort_start,
      0, cj_target_count, leaf_sort.ci_sort_start, leaf_sort.ci_sort_count, leaf_sort.dx_max, leaf_sort.rshift,
      false /*Source range comes from the high end of ci*/, cj_target_shift, ci_source_shift, b_id_local, tid, d_a, d_H);
  return;

  /* Cell i is much larger than cell j: Blocks map over cell i. */
  if (use_ci_source_parallel) {

	/* Do ci <- cj: Cell i is the larger target, so use the target-parallel
	 * implementation.*/
    neighbour_interactions_gradient(
    	d_parts_send, d_parts_recv, ci_start, ci_particle_end, cj_start,
		cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid, d_a,
		d_H);

    /* Do cj <- ci: Cell i is now the larger source. Continue to map threads over cell i
     * and reduce their contributions into target particles in cell j. */
    neighbour_interactions_gradient_j_parallel(
        d_parts_send, d_parts_recv, cj_start, cj_particle_end, ci_start,
        ci_particle_end, cj_target_shift, ci_source_shift, b_id_local, tid, d_a,
        d_H);

    return;
  }

  /* Cell j is much larger than cell i: Blocks map over cell j. */
  if (use_cj_source_parallel) {

	/* Do ci <- cj: Cell j is the larger source. Threads map over cell j and reduce their
	 * contributions into target particles in cell i. */
	neighbour_interactions_gradient_j_parallel(
        d_parts_send, d_parts_recv, ci_start, ci_particle_end, cj_start,
        cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid, d_a,
        d_H);

	/* Do cj <- ci: Cell j is then the larger target, so use the target-parallel
	 * implementation. */
    neighbour_interactions_gradient(
    	d_parts_send, d_parts_recv, cj_start, cj_particle_end, ci_start,
		ci_particle_end, cj_target_shift, ci_source_shift, b_id_local, tid, d_a,
		d_H);

    return;
  }

  /* Similar cell sizes: Use the target-parallel implementation for both directions.
   * Since blocks are allocated using max(ni, nj), some blocks will contain no
   * valid per-thread target particles for the smaller cell. The functions
   * handles this through i_in_range to ignore OOB particles. */

  /* Blocks were allocated using max(ni, nj), so not every block is necessarily
   * required for both interaction directions.
   * Skip a calculation when b_id_local lies outside the
   * block range required by that target cell.
   * This is intended to minimise atomic contentions, etc.*/
  const bool do_ci_target = (b_id_local < ci_blocks);
  const bool do_cj_target = (b_id_local < cj_blocks);
  /*Do ci <- cj*/
  if (do_ci_target)
	  neighbour_interactions_gradient(
	      d_parts_send, d_parts_recv, ci_start, ci_particle_end, cj_start,
		  cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid, d_a,
		  d_H);
  /*Now do cj <- ci*/
  if (do_cj_target)
	  neighbour_interactions_gradient(
	      d_parts_send, d_parts_recv, cj_start, cj_particle_end, ci_start,
		  ci_particle_end, cj_target_shift, ci_source_shift, b_id_local, tid, d_a,
		  d_H);
}

/**
 * @brief Naive kernel computing the force interactions of a single particle
 *
 * @param d_pars_send array of particle data received from CPU
 * @param d_parts_recv array of particle data to write results into
 * @param i_start first particle in cell i
 * @param i_end last particle in cell i
 * @param j_start first particle in cell j
 * @param j_end last particle in cell j
 * @param shift_i shifts for particles in cell i
 * @param shift_j shifts for particles in cell j
 * @param b_id_local within the GPU thread blocks acting on this cell what is my
 * id. Needed to figure out which range of particles each CUDA block will work
 * on
 * @param t_id the current threads id in the list of threads in the block
 * @param d_a current cosmological expansion factor
 * @param d_H current Hubble constant
 */
__device__ __forceinline__ void neighbour_interactions_force(
    const struct gpu_part_send_f *__restrict__ d_parts_send,
    struct gpu_part_recv_f *__restrict__ d_parts_recv,
    const struct gpu_sort_entry *__restrict__ d_sort_entries,
    const int i_sort_start, const int i_sort_first, const int i_sort_count,
    const int j_sort_start, const int j_sort_count, const bool reverse_sorted_pair,
    const float dx_max, const float rshift, const float max_reach,
    const bool use_sorted_targets, int i_start, int i_end, int j_start, int j_end,
    const double3 shift_i_d, const double3 shift_j_d,
    int b_id_local, int tid, float d_a, float d_H) {

  /*Declare a variable to use up allocated shared memory*/
  extern __shared__ __align__(16) unsigned char smem[];
  /* TODO: we need positions to be double so this needs re-working in the near
   * future!*/
  /*Assign range of memory to use for x, y, z and h*/
  double2 *s_x_y = reinterpret_cast<double2 *>(smem);
  double2 *s_z_h =
      reinterpret_cast<double2 *>(s_x_y + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for velocity (u, v, w) and mass*/
  float4 *s_vx_m =
      reinterpret_cast<float4 *>(s_z_h + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for energy u, density rho, smoothing length
   * constant f, pressure p*/
  float4 *s_u_r_f_p =
      reinterpret_cast<float4 *>(s_vx_m + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for balsara b, speed of sound c, alpha visc av
   * and diffusion ad*/
  float4 *s_b_c_av_ad =
      reinterpret_cast<float4 *>(s_u_r_f_p + 2 * GPU_THREAD_BLOCK_SIZE);
  /*Assign range of memory to use for balsara b, speed of sound c, alpha visc av
   * and diffusion ad*/
  int2 *s_tb_min_ngb_tb =
      reinterpret_cast<int2 *>(s_b_c_av_ad + 2 * GPU_THREAD_BLOCK_SIZE);

  /* Map this thread to its target particle */
  const int i_offset = b_id_local * GPU_THREAD_BLOCK_SIZE + tid;
  const bool i_in_range = use_sorted_targets ? i_offset < i_sort_count : i_start + i_offset < i_end;
  const int i_sort_position = i_sort_first + i_offset;
  const int i_id = i_in_range ? (use_sorted_targets ? d_sort_entries[i_sort_start + i_sort_position].i : i_start + i_offset) : i_start;

  /* Start with the full source range */
  int pruned_j_start = j_start;
  int pruned_j_end = j_end;

  /* Restrict the source range to particles which can interact with at least
   * one target assigned to this CUDA block */
  if (use_sorted_targets) {

    const int block_target_first = i_sort_first + b_id_local * GPU_THREAD_BLOCK_SIZE;
    const int block_target_count = min(GPU_THREAD_BLOCK_SIZE, i_sort_count - b_id_local * GPU_THREAD_BLOCK_SIZE);

    if (block_target_count > 0) {

      if (!reverse_sorted_pair) {

        /* ci <- cj: Use the lowest projected ci position in this block */
        const float target_d = d_sort_entries[i_sort_start + block_target_first].d;
        int j_last = j_sort_count - 1;

        while (j_last >= 0 && d_sort_entries[j_sort_start + j_last].d - max_reach - dx_max + rshift >= target_d)
          j_last--;

        pruned_j_end = j_start + j_last + 1;

      } else {

        /* cj <- ci: Use the highest projected cj position in this block */
        const int block_target_last = block_target_first + block_target_count - 1;
        const float target_d = d_sort_entries[i_sort_start + block_target_last].d;
        int j_first = 0;

        while (j_first < j_sort_count && d_sort_entries[j_sort_start + j_first].d + max_reach + dx_max - rshift <= target_d)
          j_first++;

        pruned_j_start = j_start + j_first;
      }
    }
  }

  /* Initialise particle i's data. Needed since we require definition
   * before checking if i_in_range below */
  float xi = 0.f, yi = 0.f, zi = 0.f, hi = 0.f;
  float vxi = 0.f, vyi = 0.f, vzi = 0.f, mi = 0.f;
  float fi = 0.f, balsi = 0.f, rhoi = 0.f, pressurei = 0.f;
  float ci = 0.f, energyi = 0.f, avisci = 0.f, adiffi = 0.f;
  int min_ngb_tbi = INT_MAX;
  int i_has_neighbour = 0;

  float hi_inv = 0.f, hid_inv = 0.f, mi_inv = 0.f, rhoi_inv = 0.f,
        rhoi_inv2 = 0.f, hig2 = 0.f;
  /*Do not do any calculation if i_id is not in cell i range of particles*/
  if (i_in_range) {
    /* First, grab handles. */
    const struct gpu_part_data_f pi = d_parts_send[i_id].p_data;

    /*Calculate i's position local to the cell*/
    xi = (pi.x_y.x - shift_i_d.x);
    yi = (pi.x_y.y - shift_i_d.y);
    zi = (pi.z_h.x - shift_i_d.z);
    /*Get particle i smoothing length*/
    hi = (pi.z_h.y);

    /*Find my velocities, mass not needed for particle i*/
    vxi = pi.vx_m.x;
    vyi = pi.vx_m.y;
    vzi = pi.vx_m.z;
    mi = pi.vx_m.w;

    /*Now get energy i and the rest of the variables we need*/
    energyi = pi.u_rho_f_p.x;
    rhoi = pi.u_rho_f_p.y;
    fi = pi.u_rho_f_p.z;
    pressurei = pi.u_rho_f_p.w;

    balsi = pi.bals_c_avisc_adiff.x;
    ci = pi.bals_c_avisc_adiff.y;
    avisci = pi.bals_c_avisc_adiff.z;
    adiffi = pi.bals_c_avisc_adiff.w;

    //		min_ngb_tbi = pi.timebin_minngbtimebin.y;

    const int old_min_ngb_tbi = pi.timebin_minngbtimebin.y;
    min_ngb_tbi = old_min_ngb_tbi > 0 ? old_min_ngb_tbi : INT_MAX;

    /*If no CUDA thread has written to it yet, the result will be zero.
     * So, initialise to the value we got from the CPU. Otherwise, leave as-is.
     * TODO: Do we need to check if min_ngb_tbi > 0?*/
    atomicCAS(&d_parts_recv[i_id].minngbtb, 0, min_ngb_tbi);

    /* Get the kernel for hi. */
    hi_inv = 1.0f / hi;
    hid_inv = d_pow_dimension_plus_one(hi_inv); /* 1/h^(d+1) */
    mi_inv = 1.0f / mi;
    rhoi_inv = 1.0f / rhoi;
    rhoi_inv2 = rhoi_inv * rhoi_inv;
    hig2 = (hi * hi) * kernel_gamma2;
  }

  /*Accumulators (results) for acceleration and everything else*/
  float3 res_ahydro = {0.f, 0.f, 0.f};
  float2 res_udt_hdt = {0.f, 0.f};

  /* Cosmology terms for the signal velocity */
  const float fac_mu = d_pow_three_gamma_minus_five_over_two(d_a);
  const float a2_Hubble = d_a * d_a * d_H;
  /*const to avoid div by zero*/
  //	constexpr float eps = 1e-24f;

  /* Sorted pair interactions traverse a block-common source sort range while
   * self interactions traverse the contiguous packed particle range */
  if (tid == 0) {

    int source_first = use_sorted_targets ? 0 : j_start;
    int source_end = use_sorted_targets ? j_sort_count : j_end;

    if (use_sorted_targets) {

      const int block_target_offset = b_id_local * GPU_THREAD_BLOCK_SIZE;
      const int block_target_count = min(GPU_THREAD_BLOCK_SIZE, i_sort_count - block_target_offset);

      if (block_target_count > 0) {

        const int block_target_first = i_sort_first + block_target_offset;
        const int block_target_last = block_target_first + block_target_count - 1;

        if (!reverse_sorted_pair) {

          /* ci <- cj: Retain source particles below the largest projected
           * target reach in this block */
          const float target_d_max = d_sort_entries[i_sort_start + block_target_last].d;
          const float source_d_max = target_d_max + max_reach + dx_max - rshift;

          source_end = 0;
          while (source_end < j_sort_count && d_sort_entries[j_sort_start + source_end].d < source_d_max) source_end++;

        } else {

          /* cj <- ci: Retain source particles above the smallest projected
           * target reach in this block */
          const float target_d_min = d_sort_entries[i_sort_start + block_target_first].d;
          const float source_d_min = target_d_min - max_reach - dx_max + rshift;

          source_first = 0;
          while (source_first < j_sort_count && d_sort_entries[j_sort_start + source_first].d <= source_d_min) source_first++;
        }

      } else {

        /* This CUDA block has no targets in this interaction direction */
        source_first = 0;
        source_end = 0;
      }
    }

    s_tb_min_ngb_tb[0].x = source_first;
    s_tb_min_ngb_tb[0].y = source_end;
  }

  __syncthreads();

  const int source_first = s_tb_min_ngb_tb[0].x;
  const int source_end = s_tb_min_ngb_tb[0].y;

  __syncthreads();

  /* Number of source tiles required by this CUDA block */
  const int numTiles = (source_end - source_first + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;

  /* Prefetch tile 0 into buffer 0 */
  if (numTiles > 0) {
    const int base0 = source_first;
    const int tileCount0 = min(GPU_THREAD_BLOCK_SIZE, source_end - base0);

    for (int t = tid; t < tileCount0; t += GPU_THREAD_BLOCK_SIZE) {
      const int source_position = base0 + t;
      const int gj = use_sorted_targets ? d_sort_entries[j_sort_start + source_position].i : source_position;
      __pipeline_memcpy_async(&s_x_y[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.x_y, sizeof(double2));
      __pipeline_memcpy_async(&s_z_h[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.z_h, sizeof(double2));
      __pipeline_memcpy_async(&s_vx_m[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.vx_m, sizeof(float4));
      __pipeline_memcpy_async(&s_u_r_f_p[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.u_rho_f_p,
                              sizeof(float4));
      __pipeline_memcpy_async(&s_b_c_av_ad[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.bals_c_avisc_adiff,
                              sizeof(float4));
      __pipeline_memcpy_async(&s_tb_min_ngb_tb[0 * GPU_THREAD_BLOCK_SIZE + t],
                              &d_parts_send[gj].p_data.timebin_minngbtimebin,
                              sizeof(int2));
    }
    __pipeline_commit();
  }

  /* Loop over tiles prefetching of "next" tile while computing "current" */
  for (int tile = 0; tile < numTiles; ++tile) {

    /*Is this tile 0 or 1 (ping-pong tile execution and prefetching)*/
    const int buf = tile & 1;
    const int base = source_first + tile * GPU_THREAD_BLOCK_SIZE;
    const int tileCount = min(GPU_THREAD_BLOCK_SIZE, source_end - base);

    /* Make sure the current tile is resident in shared memory */
    __pipeline_wait_prior(0);
    __syncthreads();

    /* Initiate prefetch for the next tile */
    const int nextTile = tile + 1;
    if (nextTile < numTiles) {
      /*If nextTile & 1 == 0. nextTile is even. If nextTile & 1 == 1, nextTile
       * is odd*/
      const int nextBuf = nextTile & 1;
      /*Where does the next tile begin in the buffer array?*/
      const int nextBase = source_first + nextTile * GPU_THREAD_BLOCK_SIZE;
      /*What is the number of required threads in the next tile? If we are at
       * the end of cell j's range in the buffer only read to the end of the
       * range*/
      const int nextCnt = min(GPU_THREAD_BLOCK_SIZE, source_end - nextBase);

      for (int t = tid; t < nextCnt; t += GPU_THREAD_BLOCK_SIZE) {
        const int source_position = nextBase + t;
        const int gj = use_sorted_targets ? d_sort_entries[j_sort_start + source_position].i : source_position;
        __pipeline_memcpy_async(&s_x_y[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.x_y, sizeof(double2));
        __pipeline_memcpy_async(&s_z_h[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.z_h, sizeof(double2));
        __pipeline_memcpy_async(&s_vx_m[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.vx_m, sizeof(float4));
        __pipeline_memcpy_async(&s_u_r_f_p[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
                                &d_parts_send[gj].p_data.u_rho_f_p, sizeof(float4));
        __pipeline_memcpy_async(
            &s_b_c_av_ad[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
            &d_parts_send[gj].p_data.bals_c_avisc_adiff, sizeof(float4));
        __pipeline_memcpy_async(
            &s_tb_min_ngb_tb[nextBuf * GPU_THREAD_BLOCK_SIZE + t],
            &d_parts_send[gj].p_data.timebin_minngbtimebin, sizeof(int2));
      }
      __pipeline_commit();
    }

    /* Run computations on the current source tile */
    if (i_in_range) {
      /* Start the neighbour interactions */
#pragma unroll 4
      for (int t = 0; t < tileCount; ++t) {

        /* We need to construct the maximal signal velocity between our particle
         * and all of it's neighbours */
        /* Self interactions use packed particle positions directly */
        if (!use_sorted_targets && base + t == i_id) continue;

        /* First, grab handles */
        const double2 pj_x_y =
            s_x_y[buf * GPU_THREAD_BLOCK_SIZE + t];
        const double2 pj_z_h =
            s_z_h[buf * GPU_THREAD_BLOCK_SIZE + t];

        /* Calculate particle position relative to cell position and get
         * smoothing length */
        const float xj = (pj_x_y.x - shift_j_d.x);
        const float yj = (pj_x_y.y - shift_j_d.y);
        const float zj = (pj_z_h.x - shift_j_d.z);
        const float hj = pj_z_h.y;

        /* Find particle distances */
        const float xij = xi - xj;
        const float yij = yi - yj;
        const float zij = zi - zj;

        const float r2 = fmaf(xij, xij, fmaf(yij, yij, zij * zij));
        const float hjg2 = (hj * hj) * kernel_gamma2;

        if (!((r2 < hig2) || (r2 < hjg2))) continue;

        /* Grab remaining required handles */
        const float4 pj_vx_m = s_vx_m[buf * GPU_THREAD_BLOCK_SIZE + t];
        const float4 pj_u_r_f_p = s_u_r_f_p[buf * GPU_THREAD_BLOCK_SIZE + t];
        const float4 pj_b_c_av_ad =
            s_b_c_av_ad[buf * GPU_THREAD_BLOCK_SIZE + t];
        const int2 pj_tb_min_ngb_tb =
            s_tb_min_ngb_tb[buf * GPU_THREAD_BLOCK_SIZE + t];

        const float vxj = pj_vx_m.x;
        const float vyj = pj_vx_m.y;
        const float vzj = pj_vx_m.z, mj = pj_vx_m.w;

        const float energyj = pj_u_r_f_p.x;
        const float rhoj = pj_u_r_f_p.y;
        const float fj = pj_u_r_f_p.z;
        const float pressurej = pj_u_r_f_p.w;

        const float balsj = pj_b_c_av_ad.x;
        const float cj = pj_b_c_av_ad.y;
        const float aviscj = pj_b_c_av_ad.z;
        const float adiffj = pj_b_c_av_ad.w;

        /* Second condition is a fix for if min_ngb_tbi is zero.
         * Unsure why that would be but hey ho */
        if (pj_tb_min_ngb_tb.x > 0)
          min_ngb_tbi = min(pj_tb_min_ngb_tb.x, min_ngb_tbi);

        const float inv_r = rsqrtf(r2);
        const float r = r2 * inv_r;

        /* Get the kernel for hj */
        float wi, wi_dx, wj, wj_dx;

        const float ui = r * hi_inv;
        d_kernel_deval(ui, &wi, &wi_dx);
        const float wi_dr = hid_inv * wi_dx;

        const float hj_inv = 1.0f / hj;
        const float hjd_inv = d_pow_dimension_plus_one(hj_inv);
        const float uj = r * hj_inv;
        d_kernel_deval(uj, &wj, &wj_dx);
        const float wj_dr = hjd_inv * wj_dx;

        /* Compute dv dot r. */
        const float dvx = vxi - vxj;
        const float dvy = vyi - vyj;
        const float dvz = vzi - vzj;
        const float dvdr = fmaf(dvx, xij, fmaf(dvy, yij, dvz * zij));

        /* Includes the hubble flow term; not used for du/dt */
        const float dvdr_Hubble = dvdr + a2_Hubble * r2;

        /* Are the particles moving towards each other ? */
        const float omega_ij = fminf(dvdr_Hubble, 0.f);
        const float mu_ij =
            fac_mu * inv_r * omega_ij; /* This is 0 or negative */

        /* Compute sound speeds and signal velocity */
        const float v_sig = ci + cj - const_viscosity_beta * mu_ij;

        /* Variable smoothing length term */
        const float f_ij = 1.f - fi * (1.f / mj);
        const float f_ji = 1.f - fj * mi_inv;

        /* Construct the full viscosity term */
        const float rhoij = rhoi + rhoj;
        const float rhoij_inv = 1.f / rhoij;
        const float alpha = avisci + aviscj;
        const float visc =
            -0.25f * alpha * v_sig * mu_ij * (balsi + balsj) * rhoij_inv;

        /* Convolve with the kernel */
        const float visc_acc_term =
            0.5f * visc * (wi_dr * f_ij + wj_dr * f_ji) * inv_r;

        /* Compute gradient terms */
        const float rhoj2 = rhoj * rhoj;
        const float rhoj_inv = 1.f / rhoj;
        const float P_over_rho2_i = pressurei * rhoi_inv2 * f_ij;
        const float P_over_rho2_j = pressurej * (1.f / rhoj2) * f_ji;

        const float sph_acc_term =
            (P_over_rho2_i * wi_dr + P_over_rho2_j * wj_dr) * inv_r;

        /* Adaptive softening acceleration term */
        const float acc = sph_acc_term + visc_acc_term;

        /* Assemble the acceleration */
        res_ahydro.x -= mj * acc * xij;
        res_ahydro.y -= mj * acc * yij;
        res_ahydro.z -= mj * acc * zij;

        /* Get the time derivative for u */
        const float sph_du_term_i = P_over_rho2_i * dvdr * inv_r * wi_dr;

        /* Viscosity term */
        const float visc_du_term = 0.5f * visc_acc_term * dvdr_Hubble;

        /* Diffusion term */
        /* Combine the alpha_diff into a pressure-based switch -- this allows
         * the alpha from the highest pressure particle to dominate, so that the
         * diffusion limited particles always take precedence - another trick to
         * allow the scheme to work with thermal feedback. */
        float alpha_diff = (pressurei * adiffi + pressurej * adiffj) / (pressurei + pressurej);
        const float v_diff =
            alpha_diff * 0.5f *
            (sqrtf(2.f * fabsf(pressurei - pressurej) * rhoij_inv) +
             fabsf(fac_mu * inv_r * dvdr_Hubble));
        /* wi_dx + wj_dx / 2 is F_ij */
        const float diff_du_term =
            v_diff * (energyi - energyj) *
            (f_ij * wi_dr * rhoi_inv + f_ji * wj_dr * rhoj_inv);

        /* Assemble the energy equation term */
        const float du_dt_i = sph_du_term_i + visc_du_term + diff_du_term;

        /* Internal energy time derivative */
        res_udt_hdt.x += du_dt_i * mj;

        /* Get the time derivative for h. */
        res_udt_hdt.y -= mj * dvdr * inv_r * rhoj_inv * wi_dr;
        i_has_neighbour = 1;
      }
    }

    __syncthreads();
  }

  /*Conditional to prevent writing out of bounds */
  if (i_in_range && i_has_neighbour) {

    atomicAdd(&d_parts_recv[i_id].a_hydro.x, res_ahydro.x);
    atomicAdd(&d_parts_recv[i_id].a_hydro.y, res_ahydro.y);
    atomicAdd(&d_parts_recv[i_id].a_hydro.z, res_ahydro.z);
    atomicAdd(&d_parts_recv[i_id].udt_hdt.x, res_udt_hdt.x);
    atomicAdd(&d_parts_recv[i_id].udt_hdt.y, res_udt_hdt.y);
    /* If minimum timebin calculated in this loop is not zero,
     * compare with the global result and set to the minimum */
    if (min_ngb_tbi > 0) atomicMin(&d_parts_recv[i_id].minngbtb, min_ngb_tbi);
  }
}

/*For use in optimising the kernel in-case we have greatly disparate cell-sizes:
 * Instead of using shared memory for pre-fetching we use shared memory for
 * thread-block-wise reductions before writing to global memory*/
struct force_block_partial {
  /*Accelerations*/
  float ax;
  float ay;
  float az;
  /*Rate of change of internal energy*/
  float udt;
  /*Rate of change of h*/
  float hdt;
  /*Minimum neighbour time bin*/
  int min_ngb_tb;
  /*Do any "j" particles in this block interact with the particle i we are reducing values for?*/
  int has_neighbour;
};

/**
 * @brief Compute i <- j gradient interactions while assigning one particle
 * from cell j to each CUDA thread in case count j >> count i.
 * The mathematical interaction direction remains i <- j. The difference from
 * neighbour_interactions_density() is that CUDA threads are distributed over
 * the source j cell rather than the target i cell.
 * Each block handles up to GPU_THREAD_BLOCK_SIZE particles from cell j. For
 * each target particle in cell i, the contributions from those j particles
 * are reduced within the block. Thread zero atomically adds the block result
 * to the target particle.
 * Shared memory is used only for block-wise accumulation. Particle i data is
 * read directly from global memory.
 * The block mapping must be based on the number of particles in cell j.
 *
 * This path should only be used when cell i is substantially smaller than
 * cell j because one block reduction is required for every target i (highly
 * inefficient if count_i >= count_j).
 *
 * Shared memory is used only for block-wise reduction. Particle data is read
 * directly from global memory.
 *
 * The block mapping must be based on the number of particles in larger source cell j.
 *
 * @param d_parts_send array of particle data received from CPU
 * @param d_parts_recv array of particle data to write results into
 * @param i_start first particle in cell i
 * @param i_end last particle in cell i
 * @param j_start first particle in cell j
 * @param j_end last particle in cell j
 * @param shift_i shifts for particles in cell i
 * @param shift_j shifts for particles in cell j
 * @param b_id_local within the GPU thread blocks acting on this cell what is my
 * id. Needed to figure out which range of particles each CUDA block will work
 * on
 * @param t_id the current threads id in the list of threads in the block
 * @param d_a current cosmological expansion factor
 * @param d_H current Hubble constant
 */
__device__ __forceinline__ void neighbour_interactions_force_j_parallel(
    const struct gpu_part_send_f *__restrict__ d_parts_send,
    struct gpu_part_recv_f *__restrict__ d_parts_recv, int i_start, int i_end,
    int j_start, int j_end, const double3 shift_i_d, const double3 shift_j_d,
    int b_id_local, int tid, float d_a, float d_H) {

  /* Declare shared memory used for block reduction. */
  extern __shared__ __align__(16) unsigned char smem[];
  force_block_partial *const s_partial =
      reinterpret_cast<force_block_partial *>(smem);

  /* Map this thread to one particle in cell j. We scatter sum from particles in
   * cell j to particles in cell i */
  const int j_id = j_start + b_id_local * GPU_THREAD_BLOCK_SIZE + tid;
  /*Is the particle j_id in the cell we need to work on? Needed to prevent
   * un-necessary/stray threads from reading/writing OOB.*/
  const bool j_in_range = (j_id < j_end);

  /* Load the source j particle once and retain it in registers while this
   * thread loops over all target particles in cell i.
   * Out-of-range threads retain zero values but must still participate in
   * every block-wide synchronisation and reduction (otherwise code hangs). */
  float xj = 0.f, yj = 0.f, zj = 0.f, hj = 0.f;
  float vxj = 0.f, vyj = 0.f, vzj = 0.f, mj = 0.f;
  float energyj = 0.f, rhoj = 0.f, fj = 0.f, pressurej = 0.f;
  float balsj = 0.f, cj = 0.f, aviscj = 0.f, adiffj = 0.f;
  int timebin_j = 0;

  /*Get properties (position, velocity, mass, etc.) needed for particle j*/
  if (j_in_range) {

    const struct gpu_part_data_f pj = d_parts_send[j_id].p_data;

    xj = (float)(pj.x_y.x - shift_j_d.x);
    yj = (float)(pj.x_y.y - shift_j_d.y);
    zj = (float)(pj.z_h.x - shift_j_d.z);
    hj = (float)pj.z_h.y;

    vxj = pj.vx_m.x;
    vyj = pj.vx_m.y;
    vzj = pj.vx_m.z;
    mj = pj.vx_m.w;

    energyj = pj.u_rho_f_p.x;
    rhoj = pj.u_rho_f_p.y;
    fj = pj.u_rho_f_p.z;
    pressurej = pj.u_rho_f_p.w;

    balsj = pj.bals_c_avisc_adiff.x;
    cj = pj.bals_c_avisc_adiff.y;
    aviscj = pj.bals_c_avisc_adiff.z;
    adiffj = pj.bals_c_avisc_adiff.w;

    timebin_j = pj.timebin_minngbtimebin.x;

  }

  /* Cosmology terms for the signal velocity. */
  const float fac_mu = d_pow_three_gamma_minus_five_over_two(d_a);
  const float a2_Hubble = d_a * d_a * d_H;

  /* Every block (of j particles) loops over all target particles in cell i. */
  for (int i_id = i_start; i_id < i_end; ++i_id) {

	/* All threads read the same target particle directly from global
	 * memory. No shared-memory tiling is used in this path. */

	/* First, grab handles. */
    const struct gpu_part_data_f pi = d_parts_send[i_id].p_data;
    const float xi = (float)(pi.x_y.x - shift_i_d.x);
    const float yi = (float)(pi.x_y.y - shift_i_d.y);
    const float zi = (float)(pi.z_h.x - shift_i_d.z);
    const float hi = (float)pi.z_h.y;
    const float vxi = pi.vx_m.x;
    const float vyi = pi.vx_m.y;
    const float vzi = pi.vx_m.z;
    const float mi = pi.vx_m.w;
    const float energyi = pi.u_rho_f_p.x;
    const float rhoi = pi.u_rho_f_p.y;
    const float fi = pi.u_rho_f_p.z;
    const float pressurei = pi.u_rho_f_p.w;
    const float balsi = pi.bals_c_avisc_adiff.x;
    const float ci = pi.bals_c_avisc_adiff.y;
    const float avisci = pi.bals_c_avisc_adiff.z;
    const float adiffi = pi.bals_c_avisc_adiff.w;
    const int old_min_ngb_tbi = pi.timebin_minngbtimebin.y;
    const int initial_min_ngb_tbi =
        old_min_ngb_tbi > 0 ? old_min_ngb_tbi : INT_MAX;

    /* Only one thread per block needs to attempt the initialisation.
     * Multiple blocks may attempt it, but atomicCAS only replaces zero. */
    if (tid == 0)
      atomicCAS(&d_parts_recv[i_id].minngbtb, 0, initial_min_ngb_tbi);

    /*Pre-calculations
     * TODO: Should we move this to after the distance condition?*/
    const float hi_inv = 1.0f / hi;
    const float hid_inv = d_pow_dimension_plus_one(hi_inv);
    const float mi_inv = 1.0f / mi;
    const float rhoi_inv = 1.0f / rhoi;
    const float rhoi_inv2 = rhoi_inv * rhoi_inv;
    const float hig2 = hi * hi * kernel_gamma2;

    /*Initialise sums and time bin calcs*/
    force_block_partial local;
    local.ax = 0.f;
    local.ay = 0.f;
    local.az = 0.f;
    local.udt = 0.f;
    local.hdt = 0.f;
    local.min_ngb_tb = INT_MAX;
    local.has_neighbour = 0;

    if (j_in_range && j_id != i_id) {

      /* Now get stuff done*/
      const float xij = xi - xj;
      const float yij = yi - yj;
      const float zij = zi - zj;

      const float r2 = fmaf(xij, xij, fmaf(yij, yij, zij * zij));

      const float hjg2 = hj * hj * kernel_gamma2;

      if ((r2 < hig2) || (r2 < hjg2)) {

        if (timebin_j > 0) local.min_ngb_tb = timebin_j;

        const float inv_r = rsqrtf(r2);
        /* Recover some data */
        const float r = r2 * inv_r;
        /* Get the kernel for hi */
        float wi, wi_dx;
        float wj, wj_dx;
        const float ui = r * hi_inv;
        d_kernel_deval(ui, &wi, &wi_dx);
        const float wi_dr = hid_inv * wi_dx;
        /*Now for hj*/
        const float hj_inv = 1.0f / hj;
        const float hjd_inv = d_pow_dimension_plus_one(hj_inv);
        const float uj = r * hj_inv;
        d_kernel_deval(uj, &wj, &wj_dx);
        const float wj_dr = hjd_inv * wj_dx;

        /* Compute dv dot r. */
        const float dvx = vxi - vxj;
        const float dvy = vyi - vyj;
        const float dvz = vzi - vzj;
        const float dvdr = fmaf(dvx, xij, fmaf(dvy, yij, dvz * zij));
        const float dvdr_Hubble = dvdr + a2_Hubble * r2;

        /* Are the particles moving towards each other? */
        const float omega_ij = fminf(dvdr_Hubble, 0.f);
        const float mu_ij = fac_mu * inv_r * omega_ij;

        /* Compute sound speeds and signal velocity. */
        const float v_sig = ci + cj - const_viscosity_beta * mu_ij;

        /* Variable smoothing-length terms. */
        const float f_ij = 1.f - fi * (1.f / mj);
        const float f_ji = 1.f - fj * mi_inv;

        /* Construct the full viscosity term. */
        const float rhoij = rhoi + rhoj;
        const float rhoij_inv = 1.f / rhoij;
        const float alpha = avisci + aviscj;
        const float visc =
            -0.25f * alpha * v_sig * mu_ij * (balsi + balsj) * rhoij_inv;

        /* Convolve with the kernel. */
        const float visc_acc_term =
            0.5f * visc * (wi_dr * f_ij + wj_dr * f_ji) * inv_r;

        /* Compute gradient terms. */
        const float rhoj2 = rhoj * rhoj;
        const float rhoj_inv = 1.f / rhoj;
        const float P_over_rho2_i = pressurei * rhoi_inv2 * f_ij;
        const float P_over_rho2_j = pressurej * (1.f / rhoj2) * f_ji;

        const float sph_acc_term =
            (P_over_rho2_i * wi_dr + P_over_rho2_j * wj_dr) * inv_r;

        /*Now add the accelerations terms and add to sum*/
        const float acc = sph_acc_term + visc_acc_term;
        local.ax -= mj * acc * xij;
        local.ay -= mj * acc * yij;
        local.az -= mj * acc * zij;

        /* Get the time derivative for u. */
        const float sph_du_term_i = P_over_rho2_i * dvdr * inv_r * wi_dr;

        /* Viscosity term. */
        const float visc_du_term = 0.5f * visc_acc_term * dvdr_Hubble;

        /* Diffusion term */
        /* Combine the alpha_diff into a pressure-based switch -- this allows
         * the alpha from the highest pressure particle to dominate, so that the
         * diffusion limited particles always take precedence - another trick to
         * allow the scheme to work with thermal feedback. */
        const float alpha_diff =
            (pressurei * adiffi + pressurej * adiffj) / (pressurei + pressurej);

        const float v_diff =
            alpha_diff * 0.5f *
            (sqrtf(2.f * fabsf(pressurei - pressurej) * rhoij_inv) +
             fabsf(fac_mu * inv_r * dvdr_Hubble));

        const float diff_du_term =
            v_diff * (energyi - energyj) *
            (f_ij * wi_dr * rhoi_inv + f_ji * wj_dr * rhoj_inv);

        /* Assemble the energy equation term */
        const float du_dt_i = sph_du_term_i + visc_du_term + diff_du_term;

        /* Internal energy time derivative. */
        local.udt += du_dt_i * mj;

        /* Get the time derivative for h. */
        local.hdt -= mj * dvdr * inv_r * rhoj_inv * wi_dr;
        local.has_neighbour = 1;
      }
    }

    /* Store one partial result per thread. */
    s_partial[tid] = local;
    /* Now sync threads to ensure all threads have written their contribution*/
    __syncthreads();

    /* Block-wide reduction to s_partial[0]:
     * GPU_THREAD_BLOCK_SIZE must be a power of two and blockDim.x must equal
     * GPU_THREAD_BLOCK_SIZE. GPU_THREAD_BLOCK_SIZE >> 1 is bitwise shift
     * (essentially division by two) offset >>= 1 is offset = offset >> 1 for
     * each iteration we divide the offset by two and then add the sum to tid
     * finally ending in s_partial[0] containing the sum of BLOCK_SIZE elements
     * The two maximum quantities use fmaxf(), while lapu is summed. */
    for (int offset = GPU_THREAD_BLOCK_SIZE >> 1; offset > 0; offset >>= 1) {
      if (tid < offset) {
        s_partial[tid].ax += s_partial[tid + offset].ax;
        s_partial[tid].ay += s_partial[tid + offset].ay;
        s_partial[tid].az += s_partial[tid + offset].az;
        s_partial[tid].udt += s_partial[tid + offset].udt;
        s_partial[tid].hdt += s_partial[tid + offset].hdt;
        s_partial[tid].min_ngb_tb =
            min(s_partial[tid].min_ngb_tb, s_partial[tid + offset].min_ngb_tb);
        /* OR-reduce the neighbour flags so s_partial[0].has_neighbour is 1 if any
         * thread in this block found a j-particle that interacts with the current
         * target particle i. This lets us avoid global atomics when no block/i-particle
         * interactions are found. */
        s_partial[tid].has_neighbour |= s_partial[tid + offset].has_neighbour;
      }
      __syncthreads();
    }

    /* Different blocks process different ranges of cell j. Consequently,
     * the block-reduced results must still be atomically accumulated into
     * the target particle. */
    if (tid == 0) {
      const force_block_partial result = s_partial[0];
  	  if(result.has_neighbour){
        atomicAdd(&d_parts_recv[i_id].a_hydro.x, result.ax);
        atomicAdd(&d_parts_recv[i_id].a_hydro.y, result.ay);
        atomicAdd(&d_parts_recv[i_id].a_hydro.z, result.az);
        atomicAdd(&d_parts_recv[i_id].udt_hdt.x, result.udt);
        atomicAdd(&d_parts_recv[i_id].udt_hdt.y, result.hdt);
        if (result.min_ngb_tb > 0 && result.min_ngb_tb != INT_MAX)
        	atomicMin(&d_parts_recv[i_id].minngbtb, result.min_ngb_tb);
  	  }
    }

    /* Ensure thread zero has finished reading s_partial[0] before the
     * shared-memory array is reused for the next target particle. */
    __syncthreads();
  }
}

#ifndef FORCE_CELL_COUNT_RATIO
#define FORCE_CELL_COUNT_RATIO 8
#endif

__global__ void cuda_kernel_force(
    const struct gpu_part_send_f *__restrict__ d_parts_send,
    struct gpu_part_recv_f *__restrict__ d_parts_recv, const float d_a,
    const float d_H, const int4 *__restrict__ d_cell_i_j_start_end,
    const int4 *__restrict__ d_block_leaf_id,
    const struct gpu_sort_entry *__restrict__ d_sort_entries,
    const struct gpu_leaf_sort_metadata *__restrict__ d_leaf_sort_metadata,
    const double3 space_dim, const int tester_param) {

  /*TODO: Refactor this as it is repeated in all kernels*/
  /*FROM HERE*************************************************************/
  /* Grab handles for path decision making parameters*/
  const int min_count_ratio_for_source_parallel(FORCE_CELL_COUNT_RATIO), min_blocks_for_source_parallel(tester_param),
      min_blocks_for_target_parallel(MIN_TARGET_BLOCKS);
  /* Figure out which range of particles this block will work on. */
  const int bid = blockIdx.x;
  /* What is the leaf computation this block will work on? */
  const int leafid = d_block_leaf_id[bid].x;
  /*In case we need more than one block to run this leaf computation we need to
   * know where in the group of blocks acting on a cell we are. bid_0 is the id
   * of the first block acting on this cell*/
  const int bid_0 = d_block_leaf_id[bid].y;
  /* Get the start and end positions of cells i and j. */
  const int4 cell_se = d_cell_i_j_start_end[leafid];

  /*Grab indices for where cells i and j start and end in d_parts_send array*/
  const int ci_start = cell_se.x;
  const int ci_end = cell_se.y;
  const int cj_start = cell_se.z;
  const int cj_end = cell_se.w;

  /*We can now find our block index in a local reference to this cell*/
  /* Block index local to this leaf computation. */
  const int b_id_local = bid - bid_0;
  /*This thread's ID within the block*/
  const int tid = threadIdx.x;

  /* The final entry in each cell range stores the cell position and is not a particle.
   * ci_particle_end corresponds to the last particle in the array d_parts_send*/
  const int ci_particle_end = ci_end - 1;
  const int cj_particle_end = cj_end - 1;

  /*Find the number of particles in cells i and j. Needed for decision making later*/
  const int ni = ci_particle_end - ci_start;
  const int nj = cj_particle_end - cj_start;

  /* d_block_leaf_id is constructed using max(ni, nj). Therefore,
   * b_id_local naturally maps over the larger cell for either path if assymetric (ni >> nj or vice-versa). */
  const bool ci_much_larger = ni >= min_count_ratio_for_source_parallel * nj;
  const bool cj_much_larger = nj >= min_count_ratio_for_source_parallel * ni;

  /*How many CUDA blocks can ci and cj be split to?*/
  const int ci_blocks = (ni + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;
  const int cj_blocks = (nj + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;

  /*For calculating the interaction ci->cj, check to see if:
   * a) ci is much larger. b) Using cj to parallelise work following standard "target" path will NOT create enough
   * blocks to be efficient. c) Using ci to parallelise following the "source" path will create enough blocks
   * to be efficient. If any condition is false, use source-parallel path.*/
  const bool use_ci_source_parallel = ci_much_larger && cj_blocks <= min_blocks_for_target_parallel &&
      ci_blocks >= min_blocks_for_source_parallel;
  /* Do the same for cj->ci */
  const bool use_cj_source_parallel = cj_much_larger && ci_blocks <= min_blocks_for_target_parallel &&
      cj_blocks >= min_blocks_for_source_parallel;

  /* Get cell positions. The cell position is stored as the final entry in
   * each cell's packed particle range. */
  const auto ci_loc = d_parts_send[ci_end - 1].c_loc;
  const auto cj_loc = d_parts_send[cj_end - 1].c_loc;

  /* Calculate the periodic shift between cells i and j if we have periodics */
  double3 shift = {0.0, 0.0, 0.0};
  const double distx = cj_loc.x.x - ci_loc.x.x;
  const double disty = cj_loc.x.y - ci_loc.x.y;
  const double distz = cj_loc.x.z - ci_loc.x.z;

  if (distx < -space_dim.x * 0.5)
    shift.x = space_dim.x;
  else if (distx > space_dim.x * 0.5)
    shift.x = -space_dim.x;

  if (disty < -space_dim.y * 0.5)
    shift.y = space_dim.y;
  else if (disty > space_dim.y * 0.5)
    shift.y = -space_dim.y;

  if (distz < -space_dim.z * 0.5)
    shift.z = space_dim.z;
  else if (distz > space_dim.z * 0.5)
    shift.z = -space_dim.z;

  /* Calculate shifts for case where we gather sums from cj (ci <- cj).
   * In this case ci is target, cj is source*/
  const double3 ci_target_shift = {shift.x + cj_loc.x.x, shift.y + cj_loc.x.y,
                                   shift.z + cj_loc.x.z};
  const double3 cj_source_shift = {cj_loc.x.x, cj_loc.x.y, cj_loc.x.z};

  /* Calculate shifts for cj <- ci. */
  const double3 cj_target_shift = {cj_loc.x.x, cj_loc.x.y, cj_loc.x.z};
  const double3 ci_source_shift = {shift.x + cj_loc.x.x, shift.y + cj_loc.x.y,
                                   shift.z + cj_loc.x.z};

  /*TO HERE***************************************************************/
  /*TODO: Come to think of it, this file is only compiled in CUDA so might be possible to template it
   * and/or the neighbour_interaction functions so we only have one cuda_kernel function instead of 3*/
  /* Self interaction: Only 1 kernel call is required */
  if (ci_start == cj_start) {
    neighbour_interactions_force(d_parts_send, d_parts_recv, d_sort_entries, 0, 0, 0, 0, 0, false, 0.f, 0.f, 0.f, false, ci_start,
        ci_particle_end, cj_start, cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid, d_a, d_H);
    return;
  }

  /* Get the directional sort metadata for this leaf computation */
  const struct gpu_leaf_sort_metadata leaf_sort = d_leaf_sort_metadata[leafid];

  /* Get the reduced target ranges for both interaction directions */
  const int ci_target_count = leaf_sort.ci_sort_count - leaf_sort.ci_first;
  const int cj_target_count = leaf_sort.cj_last + 1;

  /* Use sorted target particles for pair interactions */
  neighbour_interactions_force(d_parts_send, d_parts_recv, d_sort_entries, leaf_sort.ci_sort_start, leaf_sort.ci_first,
      ci_target_count, leaf_sort.cj_sort_start, leaf_sort.cj_sort_count, false, leaf_sort.dx_max, leaf_sort.rshift, leaf_sort.max_reach,
      true, ci_start, ci_particle_end, cj_start, cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid, d_a, d_H);

  neighbour_interactions_force(d_parts_send, d_parts_recv, d_sort_entries, leaf_sort.cj_sort_start, 0, cj_target_count,
      leaf_sort.ci_sort_start, leaf_sort.ci_sort_count, true, leaf_sort.dx_max, leaf_sort.rshift, leaf_sort.max_reach,
      true, cj_start, cj_particle_end, ci_start, ci_particle_end, cj_target_shift, ci_source_shift, b_id_local, tid, d_a, d_H);

  return;

//  /* Cell i is much larger than cell j: Blocks map over cell i. */
//  if (use_ci_source_parallel) {
//
//    /* Do ci <- cj: Cell i is the larger target, so use the target-parallel
//     * implementation.*/
//    neighbour_interactions_force(d_parts_send, d_parts_recv, d_sort_entries, 0, 0, 0, false, ci_start, ci_particle_end,
//        cj_start, cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid, d_a, d_H);
//
//    /* Do cj <- ci: Cell i is now the larger source. Continue to map threads over cell i
//     * and reduce their contributions into target particles in cell j. */
//    neighbour_interactions_force_j_parallel(
//        d_parts_send, d_parts_recv, cj_start, cj_particle_end, ci_start,
//        ci_particle_end, cj_target_shift, ci_source_shift, b_id_local, tid, d_a,
//        d_H);
//
//    return;
//  }
//
//  /* Cell j is much larger than cell i: Blocks map over cell j. */
//  if (use_cj_source_parallel) {
//
//    /* Do ci <- cj: Cell j is the larger source. Threads map over cell j and reduce their
//     * contributions into target particles in cell i. */
//    neighbour_interactions_force_j_parallel(
//        d_parts_send, d_parts_recv, ci_start, ci_particle_end, cj_start,
//        cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid, d_a,
//        d_H);
//
//    /* Do cj <- ci: Cell j is then the larger target, so use the target-parallel
//     * implementation. */
//    neighbour_interactions_force(d_parts_send, d_parts_recv, d_sort_entries, 0, 0, 0, false, cj_start, cj_particle_end,
//        ci_start, ci_particle_end, cj_target_shift, ci_source_shift, b_id_local, tid, d_a, d_H);
//
//    return;
//  }
//
//  /* Similar cell sizes: Use the target-parallel implementation for both directions.
//   * Since blocks are allocated using max(ni, nj), some blocks will contain no
//   * valid per-thread target particles for the smaller cell. The functions
//   * handles this through i_in_range to ignore OOB particles. */
//
//  /* Blocks were allocated using max(ni, nj), so not every block is necessarily
//   * required for both interaction directions.
//   * Skip a calculation when b_id_local lies outside the
//   * block range required by that target cell.
//   * This is intended to minimise atomic contentions, etc.*/
//  const bool do_ci_target = (b_id_local < ci_blocks);
//  const bool do_cj_target = (b_id_local < cj_blocks);
//
//  /*Do ci <- cj*/
//  if(do_ci_target)
//    neighbour_interactions_force(d_parts_send, d_parts_recv, d_sort_entries, 0, 0, 0, false, ci_start, ci_particle_end,
//        cj_start, cj_particle_end, ci_target_shift, cj_source_shift, b_id_local, tid, d_a, d_H);
//
//  /*Now do cj <- ci*/
//  if(do_cj_target)
//    neighbour_interactions_force(d_parts_send, d_parts_recv, d_sort_entries, 0, 0, 0, false, cj_start, cj_particle_end,
//        ci_start, ci_particle_end, cj_target_shift, ci_source_shift, b_id_local, tid, d_a, d_H);
}

#ifdef __cplusplus
}
#endif

#endif /* CUDA_PARTICLE_KERNELS_CUH */
