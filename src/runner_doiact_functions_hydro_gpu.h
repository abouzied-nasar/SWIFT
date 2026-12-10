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
#ifndef RUNNER_DOIACT_FUNCTIONS_HYDRO_GPU_H
#define RUNNER_DOIACT_FUNCTIONS_HYDRO_GPU_H

#ifdef __cplusplus
extern "C" {
#endif

#include "active.h"
#include "error.h"
#include "inline.h"
#include "runner.h"
#include "runner_gpu_pack_functions.h"
#include "scheduler.h"
#include "space_getsid.h"
#include "task.h"
#include "timers.h"
#include "sort_part.h"
#include <string.h>
#include <math.h>

#ifdef WITH_CUDA
#include "cuda/cuda_config.h"
#include "cuda/gpu_launch.h"
#include "cuda/gpu_offload_data.h"

#include <cuda.h>
#include <cuda_runtime.h>
#else
#endif

#ifdef WITH_HIP
#include "hip/gpu_runner_functions.h"
#include "hip/hip_config.h"
#endif

/**
 * @brief recurse into a pair of cells and recusrively identify all cell-cell
 * interactions.
 *
 * @param r The #runner
 * @param s The #scheduler
 * @param buf the data buffers
 * @param ci the first #cell to be interacted recursively
 * @param cj the second #cell to be interacted recursively
 * @param depth current recursion depth
 * @param timer are we timing this?
 */
static void runner_dopair_gpu_recurse(const struct runner *r,
                                      const struct scheduler *s,
                                      struct gpu_offload_data *restrict buf,
                                      struct cell *ci, struct cell *cj,
                                      const int depth, const char timer) {

  /* Note: Can't inline a recursive function... */

  TIMER_TIC;

  /* Should we even bother? */
  const struct engine *e = r->e;
  if (!cell_is_active_hydro(ci, e) && !cell_is_active_hydro(cj, e)) return;
  if (ci->hydro.count == 0 || cj->hydro.count == 0) return;

  /* Grab some handles. */
  /* packing data and metadata */
  struct gpu_pack_metadata *md = &buf->md;

  /* Arrays for leaf cells */
  struct cell **ci_leaves = md->ci_leaves;
  struct cell **cj_leaves = md->cj_leaves;

  /* Get the type of pair and flip ci/cj if needed. */
  double shift[3];
  const int sid = space_getsid_and_swap_cells(e->s, &ci, &cj, shift);

  /* Recurse? */
  if (cell_can_recurse_in_pair_hydro_task(ci) &&
      cell_can_recurse_in_pair_hydro_task(cj)) {

    struct cell_split_pair *csp = &cell_split_pairs[sid];

    for (int k = 0; k < csp->count; k++) {
      const int pid = csp->pairs[k].pid;
      const int pjd = csp->pairs[k].pjd;
      if (ci->progeny[pid] != NULL && cj->progeny[pjd] != NULL) {
        runner_dopair_gpu_recurse(r, s, buf, ci->progeny[pid], cj->progeny[pjd],
                                  depth + 1, /*timer=*/0);
      }
    }
  } else {

    /* At this point, we found leaves with work to do. Add them to list. */
    /* Note: We leave md->n_leaves unmodified during the recursion. So the
     * correct cell index will be md->n_leaves + how many new leaf cells we've
     * found for this task's recursion, which is stored in md->task_n_leaves. */
    const int ind = md->n_leaves + md->task_n_leaves;

    if (ind >= md->params.leaf_buffer_size) {
      error(
          "Found more leaf cells (%d) than expected (%d), depth=%i;\n"
          "Increase array size through Scheduler:gpu_recursion_max_depth",
          ind, md->params.leaf_buffer_size, depth);
    }

#ifdef SWIFT_DEBUG_CHECKS
  if (sid < 0 || sid >= 13)
    error("Invalid GPU pair-leaf sort direction sid=%d.", sid);
#endif

    ci_leaves[ind] = ci;
    cj_leaves[ind] = cj;
    md->leaf_sid[ind] = sid;
    md->leaf_rshift[ind] =
        shift[0] * runner_shift[sid][0] +
        shift[1] * runner_shift[sid][1] +
        shift[2] * runner_shift[sid][2];

    /* Increment the counter. */
    md->task_n_leaves++;
  }

  if (timer) TIMER_TOC(timer_gpu_pair_recurse);
}

/**
 * @brief recurse into a cell and recursively identify all leaf cell
 * interactions needed in this step.
 *
 * @param r The #runner
 * @param s The #scheduler
 * @param buf the data buffers
 * @param ci the #cell to be interacted recursively
 * @param depth current recursion depth
 * @param timer are we timing this?
 */
static void runner_doself_gpu_recurse(const struct runner *r,
                                      const struct scheduler *s,
                                      struct gpu_offload_data *restrict buf,
                                      struct cell *ci, const int depth,
                                      const char timer) {

  /* Note: Can't inline a recursive function... */

  TIMER_TIC;

  /* Should we even bother? */
  const struct engine *e = r->e;
  if (!cell_is_active_hydro(ci, e)) return;
  if (ci->hydro.count == 0) return;

  /* Grab some handles. */
  /* packing data and metadata */
  struct gpu_pack_metadata *md = &buf->md;

  /* Arrays for leaf cells */
  struct cell **ci_leaves = md->ci_leaves;
  struct cell **cj_leaves = md->cj_leaves;

  /* Recurse? */
  if (cell_can_recurse_in_self_hydro_task(ci)) {

    for (int k = 0; k < 8; k++) {
      if (ci->progeny[k] != NULL) {
        runner_doself_gpu_recurse(r, s, buf, ci->progeny[k], depth + 1,
                                  /*timer=*/0);
        for (int j = k + 1; j < 8; j++) {
          if (ci->progeny[j] != NULL) {
            runner_dopair_gpu_recurse(r, s, buf, ci->progeny[k], ci->progeny[j],
                                      depth + 1, /*timer=*/0);
          }
        }
      }
    }

  } else {

    /* At this point, we found a leaf with work to do. Add it to list. */
    /* Note: We leave md->n_leaves unmodified during the recursion. So the
     * correct cell index will be md->n_leaves + how many new leaf cells we've
     * found for this task's recursion, which is stored in md->task_n_leaves. */
    const int ind = md->n_leaves + md->task_n_leaves;

    if (ind >= md->params.leaf_buffer_size) {
      error(
          "Found more leaf cells (%d) than expected (%d), depth=%i;\n"
          "Increase array size through Scheduler:gpu_recursion_max_depth",
          ind, md->params.leaf_buffer_size, depth);
    }

    /* Not a typo: Store same cell in ci and cj leaf arrays */
    ci_leaves[ind] = ci;
    cj_leaves[ind] = ci;
    /* Again, not a typo! If we get here we have called self recurse and this
     * is a self computation. Mark it as such! */
    md->leaf_sid[ind] = -1;
    md->leaf_rshift[ind] = 0.0;

    /* Increment the counter. */
    md->task_n_leaves++;
  }

  if (timer) TIMER_TOC(timer_gpu_self_recurse);
}

/**
 * @brief recurse into a pair of cells found from self recursion and count
 * the number of cell-cell interactions needed for self tasks in this step.
 *
 * @param r The #runner
 * @param s The #scheduler
 * @param buf the data buffers
 * @param ci the first #cell to be interacted recursively
 * @param cj the second #cell to be interacted recursively
 * @param depth current recursion depth
 * @param timer are we timing this?
 */
static void runner_pair_recurse_and_test_active(const struct runner *r,
                                      const struct scheduler *s,
                                      struct gpu_offload_data *restrict buf,
                                      struct cell *ci, struct cell *cj,
                                      const int depth, const char timer) {

  /* Note: Can't inline a recursive function... */

  TIMER_TIC;

  /* Should we even bother? */
  const struct engine *e = r->e;
  if (!cell_is_active_hydro(ci, e) && !cell_is_active_hydro(cj, e)) return;
  if (ci->hydro.count == 0 || cj->hydro.count == 0) return;

  /* Grab some handles. */
  /* packing data and metadata */
  struct gpu_pack_metadata *md = &buf->md;

  /* Get the type of pair and flip ci/cj if needed. */
  double shift[3];
  const int sid = space_getsid_and_swap_cells(e->s, &ci, &cj, shift);

  /* Recurse? */
  if (cell_can_recurse_in_pair_hydro_task(ci) &&
      cell_can_recurse_in_pair_hydro_task(cj)) {

    struct cell_split_pair *csp = &cell_split_pairs[sid];

    for (int k = 0; k < csp->count; k++) {
      const int pid = csp->pairs[k].pid;
      const int pjd = csp->pairs[k].pjd;
      if (ci->progeny[pid] != NULL && cj->progeny[pjd] != NULL) {
        runner_pair_recurse_and_test_active(r, s, buf, ci->progeny[pid], cj->progeny[pjd],
                                  depth + 1, /*timer=*/0);
      }
    }
  } else {

    /* At this point, we found leaves with work to do. Add them to list. */
    /* Note: We leave md->n_leaves unmodified during the recursion. So the
     * correct cell index will be md->n_leaves + how many new leaf cells we've
     * found for this task's recursion, which is stored in md->task_n_leaves. */
    /* Increment the counter. */
    md->n_active_leaves++;
  }

  if (timer) TIMER_TOC(timer_gpu_pair_recurse);
}

/**
 * @brief recurse into a cell and recursively identify how many leaf cell
 * interactions needed in this step.
 *
 * @param r The #runner
 * @param s The #scheduler
 * @param buf the data buffers
 * @param ci the #cell to be interacted recursively
 * @param depth current recursion depth
 * @param timer are we timing this?
 */
static void runner_self_recurse_and_test_active(const struct runner *r,
                                      const struct scheduler *s,
                                      struct gpu_offload_data *restrict buf,
                                      struct cell *ci, const int depth,
                                      const char timer) {

  /* Note: Can't inline a recursive function... */

  TIMER_TIC;

  /* Should we even bother? */
  const struct engine *e = r->e;
  if (!cell_is_active_hydro_inc_tops(ci, e)) return;
  if (ci->hydro.count == 0) return;

  /* Grab some handles. */
  /* packing data and metadata */
  struct gpu_pack_metadata *md = &buf->md;

  /* Recurse? */
  if (cell_can_recurse_in_self_hydro_task(ci)) {

    for (int k = 0; k < 8; k++) {
      if (ci->progeny[k] != NULL) {
        runner_self_recurse_and_test_active(r, s, buf, ci->progeny[k], depth + 1,
                                  /*timer=*/0);
        for (int j = k + 1; j < 8; j++) {
          if (ci->progeny[j] != NULL) {
            runner_pair_recurse_and_test_active(r, s, buf, ci->progeny[k], ci->progeny[j],
                                      depth + 1, /*timer=*/0);
          }
        }
      }
    }

  } else {

    /* Increment the counter. */
    md->n_active_leaves++;
  }

  if (timer) TIMER_TOC(timer_gpu_self_recurse);
}

/**
 * @brief Atomically reserve a GPU task for CPU execution.
 *
 * A GPU task may only be moved to the CPU path if at least one other GPU task
 * of the same type remains assigned to this queue. This guarantees that the
 * CPU execution cannot consume the final GPU task needed to launch any packed
 * leftovers held by this runner.
 *
 * The counter is decremented here when reservation is successful. The runner
 * must not decrement it again after executing the task on the CPU.
 *
 * @param counter Pointer to the queue's gpu_tasks_left counter.
 *
 * @return 1 if the task was reserved for CPU execution, otherwise 0.
 */
__attribute__((always_inline)) INLINE static int
runner_reserve_gpu_task_for_cpu(int *counter) {

  int current_n_left =
      __atomic_load_n(counter, __ATOMIC_ACQUIRE);

  /* Only reserve this task for CPU execution if another GPU task is in the queue.
   *
   * This CAS races safely with GPU-task stealing, which modifies the same
   * counter atomically. */
  while (current_n_left > 1) {

    const int new_n_left = current_n_left - 1;
    if (__atomic_compare_exchange_n(
            counter, &current_n_left, new_n_left,
            /*weak=*/1, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
      return 1;
  }

  return 0;
}

/**
 * @brief Decide if we will offload this time step.
 * Recurse through all local top level cells and see if we
 * have enough leaf level computations to offload.
 *
 * @param r The #runner
 * @param s The #scheduler
 * @param e The #engine
 * @param buf the data buffers
 * @param timer are we timing this?
 */
__attribute__((always_inline)) INLINE static int runner_GPU_offload_switch(const struct runner *r,
                                      const struct scheduler *s,
									  struct engine *e,
                                      struct gpu_offload_data *restrict buf,
                                      const char timer) {

//  TIMER_TIC;

  buf->md.n_active_leaves = 0;
  /*TODO: Need to time this separately to ensure we are not wasting too much time here*/
  for(int i = 0; i < e->s->nr_local_cells; i++){
	runner_self_recurse_and_test_active(r, s, buf, &e->s->cells_top[i], /*depth=*/0, /*timer=*/1);
  }
  /* We want to have at least one full pack of leaf computations per thread
   * If we do not have enough run on the CPU.
   * TODO: Need to check that this is a good estimate*/
  return buf->md.n_active_leaves > e->gpu_pack_params.pack_size * e->nr_threads;

//  if (timer) TIMER_TOC(timer_gpu_self_recurse);

}
/*TODO: Move all hash_table code into hash_cell_pointers.c or something*/
/* Simple hash function for pointers */
__attribute__((always_inline)) INLINE static int hash_func(const struct cell *ptr, const int hash_size) {
    return ((uintptr_t)ptr) % hash_size;
}

/* Insert into hash table. No need for probing as we will
 * only store one cell in each index of hash table*/
__attribute__((always_inline)) INLINE static void hash_insert(const struct cell *restrict c, const int unique_count, const int h_id, struct hash_entry * ht) {
    ht[h_id].c = (struct cell*)c;
    /*This is where the cell will be located in the unique_cells array*/
    ht[h_id].index = unique_count;
    ht[h_id].occupied = 1;
}

/* Lookup in hash table */
__attribute__((always_inline)) INLINE static void hash_lookup_and_pack(const struct cell *restrict c, const int hash_size,
        struct hash_entry *restrict ht, struct gpu_offload_data *restrict buf, const int ij,
        const enum task_subtypes task_subtype) {

  /*Get the hash using the cell's pointer address*/
  struct gpu_pack_metadata *md = &buf->md;
  int h_id = hash_func(c, hash_size);
  int start = h_id;
  const int n_leaves_packed = md->n_leaves_packed;
  int unique_count = md->n_unique;
  /*Do a linear probe of hash table
   * TODO: If this becomes a large overhead look into
   * optimising the hashing*/
  while(ht[h_id].occupied){
    /*If we already have a cell hashed to h_id.
     * Return it's index in the array of
     * unique cells*/
    if (ht[h_id].c == c){
      /*We found this cell's hash value exists -> Not unique.
       * The hash_lookup returns it's position in the sorted list
       * (not in the hash table)*/
      /*Check if this is ci*/
      if(ij == 0){
        md->my_index[n_leaves_packed].x = ht[h_id].index;
      }
      /*cell is cj*/
      else{
        md->my_index[n_leaves_packed].y = ht[h_id].index;
      }
      return;
    }
    //Add one to the cells pointer after converting to int and hash again
    h_id = (h_id + 1) % hash_size;
    if(h_id == start)
        error("hash table full");
  }
  if(h_id > hash_size)
      error("Ran over hash table");

  /*unique_cells is different from hash table.
   * This is just an array to keep track of
   * unique cells. Used for debugging but no longer necessary
   * TODO: Remove unique_cells if no longer needed*/
  md->unique_cells[unique_count] = (struct cell *)c;
  md->hash_table.count++;
  int c_count = c->hydro.count;
  /*Store where ci starts*/
  md->unique_start_end[unique_count].x = md->count_parts_unique;
  /*Store where ci ends*/
  md->unique_start_end[unique_count].y = md->count_parts_unique + c_count + 1;

  if(ij == 0){ /*This is ci and it is unique*/
    /*This cell has not been found yet.
     * Add to unique_cells and store it's index ascending
     * from index where we last inserted a unique cell*/
    md->my_index[n_leaves_packed].x = unique_count;
    /*Now pack the particles since this cell is unique*/
    if(task_subtype == task_subtype_gpu_density)
      gpu_pack_part_density(c, buf->parts_send_d, md->count_parts_unique);
    else if(task_subtype == task_subtype_gpu_gradient)
      gpu_pack_part_gradient(c, buf->parts_send_g, md->count_parts_unique);
    else if(task_subtype == task_subtype_gpu_force)
      gpu_pack_part_force(c, buf->parts_send_f, md->count_parts_unique);
    /*Add one as we have packed the cells position in index count_parts_unique + cii_count*/
    md->count_parts_unique += c_count + 1;
  }
  else{ /*This is cj and it is unique*/
    /*This cell has not been found yet.
     * Add to unique_cells and store it's index ascending
     * from index where we last inserted a unique cell*/
    md->my_index[n_leaves_packed].y = unique_count;
    /*Now pack the particles since this cell is unique*/
    if(task_subtype == task_subtype_gpu_density)
      gpu_pack_part_density(c, buf->parts_send_d, md->count_parts_unique);
    else if(task_subtype == task_subtype_gpu_gradient)
      gpu_pack_part_gradient(c, buf->parts_send_g, md->count_parts_unique);
    else if(task_subtype == task_subtype_gpu_force)
      gpu_pack_part_force(c, buf->parts_send_f, md->count_parts_unique);
    /*Add one as we have packed the cells position in index count_parts_unique + cii_count*/
    md->count_parts_unique += c_count + 1;
  }

  /*Store pointers for this unique cell, update it's unique index in array of unique cells*/
  hash_insert(c, unique_count, h_id, ht);
  md->n_unique++;

}

/* Get conservative interaction reaches for a sorted pair computation */
__attribute__((always_inline)) INLINE static void gpu_get_sorted_pair_reaches(const struct cell *cii, const struct cell *cjj,
    const enum task_subtypes task_subtype, struct gpu_sorted_pair_range *range) {

  if (task_subtype == task_subtype_gpu_density || task_subtype == task_subtype_gpu_gradient) {
    range->ci_reach = cii->hydro.h_max * kernel_gamma;
    range->cj_reach = cjj->hydro.h_max * kernel_gamma;
  } else if (task_subtype == task_subtype_gpu_force) {
    const float pair_reach = max(cii->hydro.h_max, cjj->hydro.h_max) * kernel_gamma;
    range->ci_reach = pair_reach;
    range->cj_reach = pair_reach;
  } else {
    error("Unsupported task subtype while calculating sorted pair reaches subtype=%s", subtaskID_names[task_subtype]);
  }
}

/* Calculate conservative pruned target ranges for one pair leaf */
__attribute__((always_inline)) INLINE static struct gpu_sorted_pair_range gpu_get_sorted_pair_range(const struct cell *cii, const struct cell *cjj,
    const struct gpu_pack_metadata *md, const int leaf_id, struct gpu_sorted_pair_range range) {

  const int cii_count = cii->hydro.count;
  const int cjj_count = cjj->hydro.count;
  const int sid = md->leaf_sid[leaf_id];

#ifdef SWIFT_DEBUG_CHECKS
  if (cii == cjj)
    error("Attempting to calculate a directional sorted range for a self leaf leaf_id=%d", leaf_id);

  if (cii_count <= 0 || cjj_count <= 0)
    error("Attempting to calculate a directional sorted range for empty cells leaf_id=%d ci_count=%d cj_count=%d", leaf_id, cii_count, cjj_count);

  if (sid < 0 || sid >= 13)
    error("Invalid sort direction while calculating sorted target ranges leaf_id=%d sid=%d", leaf_id, sid);
#endif

  const struct sort_entry *sort_i = cell_get_hydro_sorts(cii, sid);
  const struct sort_entry *sort_j = cell_get_hydro_sorts(cjj, sid);

#ifdef SWIFT_DEBUG_CHECKS
  if (sort_i == NULL || sort_j == NULL)
    error("Missing CPU directional sort while calculating sorted target ranges leaf_id=%d sid=%d", leaf_id, sid);
#endif

  /* Get the total movement since the cells were last sorted */
  const float dx_max = cii->hydro.dx_max_sort + cjj->hydro.dx_max_sort;

  /* Find the first sorted ci particle which can potentially reach cj */
  int ci_first = cii_count;
  while (ci_first > 0 && sort_i[ci_first - 1].d + range.ci_reach + dx_max - md->leaf_rshift[leaf_id] > sort_j[0].d)
    ci_first--;

  /* Find the last sorted cj particle which can potentially reach ci */
  int cj_last = -1;
  while (cj_last < cjj_count - 1 && sort_j[cj_last + 1].d - range.cj_reach - dx_max + md->leaf_rshift[leaf_id] < sort_i[cii_count - 1].d)
    cj_last++;

  range.ci_first = ci_first;
  range.cj_last = cj_last;
  range.ci_target_count = cii_count - ci_first;
  range.cj_target_count = cj_last + 1;

#ifdef SWIFT_DEBUG_CHECKS
  if (range.ci_first < 0 || range.ci_first > cii_count)
    error("Invalid first sorted ci target particle leaf=%d ci_first=%d count=%d", leaf_id, range.ci_first, cii_count);

  if (range.cj_last < -1 || range.cj_last >= cjj_count)
    error("Invalid last sorted cj target particle leaf=%d cj_last=%d count=%d", leaf_id, range.cj_last, cjj_count);

  if (range.ci_target_count < 0 || range.ci_target_count > cii_count)
    error("Invalid ci density target count leaf=%d target_count=%d count=%d", leaf_id, range.ci_target_count, cii_count);

  if (range.cj_target_count < 0 || range.cj_target_count > cjj_count)
    error("Invalid cj density target count leaf=%d target_count=%d count=%d", leaf_id, range.cj_target_count, cjj_count);
#endif

  return range;
}

/**
 * @brief Copy a CPU directional sort into a GPU sort buffer
 *
 * @param sort CPU directional sort entries
 * @param count Number of particles in the cell
 * @param packed_start Where the cell starts in the packed particle buffer
 * @param gpu_md GPU metadata
 * @param sort_start First entry to write in the GPU sort buffer
 */
__attribute__((always_inline)) INLINE static void gpu_pack_cell_sort(
    const struct sort_entry *sort, const int count, const int packed_start,
    const struct gpu_md *gpu_md, const int sort_start) {

  for (int k = 0; k < count; k++) {

#ifdef SWIFT_DEBUG_CHECKS
    if (sort[k].i < 0 || sort[k].i >= count)
      error(
          "Invalid CPU directional sort index while packing GPU sort: "
          "k=%d sort_index=%d count=%d",
          k, sort[k].i, count);
#endif

    /* Store the projected particle position */
    gpu_md->sort_entries[sort_start + k].d = sort[k].d;

    /* Convert the cell-local CPU particle index into the absolute
      *index in the packed GPU particle buffer */
    gpu_md->sort_entries[sort_start + k].i =
        packed_start + sort[k].i;
  }
}

/**
 * @brief Find or pack a directional sort for one unique cell
 *
 * @param sort CPU directional sort entries
 * @param count Number of particles in the cell
 * @param packed_start Where the cell starts in the packed particle buffer
 * @param unique_index Index of the cell in the unique cell list
 * @param sid Directional sort index
 * @param pack_cpu_sort Whether to copy the existing CPU sort into sort_entries
 * @param md GPU packing metadata
 * @param gpu_md GPU metadata
 *
 * @return First entry belonging to the directional sort in sort_entries
 */
__attribute__((always_inline)) INLINE static int gpu_get_or_register_cell_sort(
    const struct sort_entry *sort, const int count, const int packed_start,
    const int unique_index, const int sid, const int pack_cpu_sort,
    struct gpu_pack_metadata *md, struct gpu_md *gpu_md) {
#ifdef SWIFT_DEBUG_CHECKS
  if (unique_index < 0 || unique_index >= 2 * md->params.leaf_buffer_size)
    error(
        "Invalid unique cell index while registering GPU sort request: "
        "unique_index=%d capacity=%d",
        unique_index, 2 * md->params.leaf_buffer_size);
  if (sid < 0 || sid >= 13)
    error(
        "Invalid sort direction while registering GPU sort request: "
        "unique_index=%d sid=%d",
        unique_index, sid);
#endif
  const int lookup_index = unique_index * 13 + sid;
  const int existing_request = gpu_md->sort_request_index[lookup_index];
  if (existing_request >= 0) {
#ifdef SWIFT_DEBUG_CHECKS
    const struct gpu_sort_request *request =
        &gpu_md->sort_requests[existing_request];
    if (request->packed_start != packed_start || request->count != count ||
        request->sid != sid)
      error(
          "Inconsistent existing GPU sort request: "
          "request=%d unique_index=%d sid=%d packed_start=%d/%d count=%d/%d",
          existing_request, unique_index, sid, request->packed_start,
          packed_start, request->count, count);
#endif
    return gpu_md->sort_requests[existing_request].sort_start;
  }
  const int request_index = gpu_md->n_sort_requests;
  if (request_index >= 2 * md->params.leaf_buffer_size)
    error(
        "Exceeded GPU sort request capacity: "
        "requests=%d capacity=%d",
        request_index, 2 * md->params.leaf_buffer_size);
  const size_t sort_buffer_size =
      2 * (size_t)md->params.cuda_blockid_buffer_size *
      GPU_THREAD_BLOCK_SIZE;
  if ((size_t)md->n_sort_entries_packed + count > sort_buffer_size)
    error(
        "Exceeded GPU directional sort buffer capacity while registering "
        "sort request: packed=%d required=%d capacity=%zu",
        md->n_sort_entries_packed, count, sort_buffer_size);
  const int sort_start = md->n_sort_entries_packed;
  if (pack_cpu_sort)
    gpu_pack_cell_sort(sort, count, packed_start, gpu_md, sort_start);
  gpu_md->sort_requests[request_index].packed_start = packed_start;
  gpu_md->sort_requests[request_index].count = count;
  gpu_md->sort_requests[request_index].sort_start = sort_start;
  gpu_md->sort_requests[request_index].sid = sid;
  if (count > gpu_md->max_sort_request_count)
    gpu_md->max_sort_request_count = count;
  gpu_md->sort_request_index[lookup_index] = request_index;
  gpu_md->n_sort_requests++;
  md->n_sort_entries_packed += count;
  return sort_start;
}

__attribute__((always_inline)) INLINE static void pack_cell_particles_in_unique_list(const struct runner *r,
                                      const struct scheduler *s,
                                      struct gpu_offload_data *restrict buf,
                                      const char timer, const struct task * t, const struct cell *restrict cii,
                                      const struct cell *restrict cjj, const enum task_subtypes task_subtype,
                                      const struct gpu_sorted_pair_range range, const int n_blocks_current) {

#ifdef SWIFT_DEBUG_CHECKS
  if (cii == NULL) error("Got NULL cell ci?");
  if (cjj == NULL) error("Got NULL cell cj?");
#endif
  /* Grab some handles. */
  /* packing data and metadata */
  struct gpu_pack_metadata *md = &buf->md;
  struct gpu_md *gpu_md = &buf->gpu_md;
  const int cii_count = cii->hydro.count;
  const int cjj_count = cjj->hydro.count;

  const int leaf_id = md->n_leaves_packed;

#ifdef SWIFT_DEBUG_CHECKS
  /* Anything to do here? */
  if (cii_count == 0 || cjj_count == 0)
    error("Empty cells should've been excluded during the recursion.");
#endif

  /* Check that the directional sorts for this pair fit in the sort buffer */
  if (cii != cjj) {

    const size_t sort_buffer_size =
        2 * (size_t)md->params.cuda_blockid_buffer_size *
        GPU_THREAD_BLOCK_SIZE;

    const size_t required_sort_entries =
        (size_t)cii_count + cjj_count;

    if ((size_t)md->n_sort_entries_packed +
            required_sort_entries >
        sort_buffer_size)
      error(
          "Exceeded GPU directional sort buffer capacity: "
          "packed=%d required=%zu capacity=%zu",
          md->n_sort_entries_packed,
          required_sort_entries,
          sort_buffer_size);
  }

  /* Get how many particles we've packed until now */
  int pack_ind = md->count_parts_unique;

  /* Remember we have an extra slot for the cell position. Add 1 to count*/
  int next_ind = pack_ind + cii_count + 1;
  if (cii != cjj) next_ind += cjj_count + 1; /* packing pair interaction */
  if (next_ind > md->params.part_buffer_size) {
    error(
        "Exceeded particle buffer size. Increase "
        "Scheduler:gpu_part_buffer_size."
        "ind=%d, counts=%d %d, buffer_size=%ld, task_subtype=%s, is self "
        "task?=%d",
        pack_ind, cii_count, cjj_count, md->params.part_buffer_size,
        subtaskID_names[task_subtype], cii == cjj);
  }

  /*Figure out where cells start for controlling GPU computations*/
  /*How many blocks have we packed so far?
   * Each cell is split into count/BS chunks so that
   * multiple cuda blocks work on particles in each cell if cell is big enough*/
  const int n_blocks_packed = md->n_blocks_packed;

  const int n_blocks_max = md->params.cuda_blockid_buffer_size;

  if (n_blocks_packed + n_blocks_current > n_blocks_max)
    error(
        "Exceeded n_block_max "
        "(gpu_part_buffer_size/GPU_THREAD_BLOCK_SIZE = %i). "
        "n_blocks_current %i. n_blocks_packed %i. "
        "Possibly due to cell(s) much larger than anticipated in a deep "
        "hierarchy. Increasing gpu_part_buffer_size in the parameter file "
        "could help.",
        n_blocks_max, n_blocks_current, n_blocks_packed);

  /*Let the CUDA blocks know which parts of the data we send they need to work on*/
  for(int b = 0; b < n_blocks_current; b++){
      gpu_md->block_leaf_id[n_blocks_packed + b].x = md->n_leaves_packed;
      gpu_md->block_leaf_id[n_blocks_packed + b].y = n_blocks_packed;
      gpu_md->block_leaf_id[n_blocks_packed + b].z = t->corner_pair_task;
      gpu_md->block_leaf_id[n_blocks_packed + b].w = 0;
  }

  md->n_blocks_packed += n_blocks_current;
  /*Get a pointer to the full hash table and it's size
   * TODO: Make this a dynamically sized hash table
   * to use load factor to resize so that it is only ever 50% full*/
  struct hash_entry * ht = md->hash_table.entry;
  const int hash_size = md->hash_size;

  /*Check if ci has already been found.
   * If so, return where it's unique copy
   * is found in the hash table
   * Otherwise, add cell to hash table*/
  /*Flag that we're testing ci*/
  int ij = 0;
  hash_lookup_and_pack(cii, hash_size, ht, buf, ij, task_subtype);
  /*Same for cj. For self tasks this will point to ci's location*/
  /*Flag that we're testing cj*/
  ij = 1;
  hash_lookup_and_pack(cjj, hash_size, ht, buf, ij, task_subtype);

  struct gpu_leaf_sort_metadata *leaf_sort = &gpu_md->leaf_sort_metadata[leaf_id];

  /* Self computations use the existing unsorted interactions. Mark them as such
   * Also, if we have no work for a pair task n_blocks_current == 0 so we don't need to pack metadata*/
  if (cii == cjj || n_blocks_current == 0) {

    leaf_sort->ci_sort_start = -1;
    leaf_sort->ci_sort_count = 0;
    leaf_sort->cj_sort_start = -1;
    leaf_sort->cj_sort_count = 0;
    leaf_sort->ci_first = 0;
    leaf_sort->cj_last = -1;
    leaf_sort->dx_max = 0.f;
    leaf_sort->rshift = 0.f;
    leaf_sort->ci_reach = 0.f;
    leaf_sort->cj_reach = 0.f;
    leaf_sort->max_reach = 0.f;

  } else {

    const int sid = md->leaf_sid[leaf_id];

#ifdef SWIFT_DEBUG_CHECKS
    if (sid < 0 || sid >= 13)
      error(
          "Invalid sort direction while packing GPU leaf: "
          "leaf_id=%d sid=%d",
          leaf_id, sid);
#endif

    const int pack_cpu_sort = 0;
    const struct sort_entry *sort_i =
        pack_cpu_sort ? cell_get_hydro_sorts(cii, sid) : NULL;
    const struct sort_entry *sort_j =
        pack_cpu_sort ? cell_get_hydro_sorts(cjj, sid) : NULL;
#ifdef SWIFT_DEBUG_CHECKS
    if (pack_cpu_sort && (sort_i == NULL || sort_j == NULL))
      error(
          "Missing CPU directional sort while packing GPU leaf: " "leaf_id=%d sid=%d",
          leaf_id, sid);
#endif

    /* Get the cells' index in the unique list of cells*/
    const int unique_i = md->my_index[leaf_id].x;
    const int unique_j = md->my_index[leaf_id].y;
    /*Where do they start and end in the buffers?*/
    const int ci_packed_start = md->unique_start_end[unique_i].x;
    const int cj_packed_start = md->unique_start_end[unique_j].x;

    const int ci_sort_start = gpu_get_or_register_cell_sort(
        sort_i, cii_count, ci_packed_start, unique_i, sid, pack_cpu_sort, md, gpu_md);
    const int cj_sort_start = gpu_get_or_register_cell_sort(
        sort_j, cjj_count, cj_packed_start, unique_j, sid, pack_cpu_sort, md, gpu_md);

    /*Take notes*/
    leaf_sort->ci_sort_start = ci_sort_start;
    leaf_sort->ci_sort_count = cii_count;
    leaf_sort->cj_sort_start = cj_sort_start;
    leaf_sort->cj_sort_count = cjj_count;
    leaf_sort->ci_first = range.ci_first;
    leaf_sort->cj_last = range.cj_last;
    leaf_sort->dx_max = task_subtype == task_subtype_gpu_density ? 0.f :
        cii->hydro.dx_max_sort + cjj->hydro.dx_max_sort;
    leaf_sort->rshift = md->leaf_rshift[leaf_id];
    leaf_sort->ci_reach = range.ci_reach;
    leaf_sort->cj_reach = range.cj_reach;
    leaf_sort->max_reach = max(range.ci_reach, range.cj_reach);


#ifdef SWIFT_DEBUG_CHECKS
    if (pack_cpu_sort) {

      /* Check that ci's packed directional sort remains ordered */
      for (int k = 1; k < cii_count; k++)
        if (gpu_md->sort_entries[ci_sort_start + k].d < gpu_md->sort_entries[ci_sort_start + k - 1].d)
          error("Packed ci sort is not ordered: leaf=%d sid=%d k=%d", leaf_id, sid, k);

      /* Check that cj's packed directional sort remains ordered */
      for (int k = 1; k < cjj_count; k++)
        if (gpu_md->sort_entries[cj_sort_start + k].d < gpu_md->sort_entries[cj_sort_start + k - 1].d)
          error("Packed cj sort is not ordered: leaf=%d sid=%d k=%d", leaf_id, sid, k);

    }
#endif
  }

  /* Now finish up bookkeeping*/
  /* Update incremented pack length accordingly */
  if (cii == cjj) {
	  /* We packed a self interaction */
	  md->count_parts += cii_count;
  } else {
	  /* We packed a pair interaction */
	  md->count_parts += cii_count + cjj_count;
  }
  /* Record that we have now packed a new leaf cell (pair) & increment number
   * of leaf cells to offload */
  md->n_leaves_packed++;

}

/**
 * @brief Validate GPU-generated density directional sorts
 *
 * @param buf GPU offload buffers
 */
__attribute__((always_inline)) INLINE static void gpu_validate_density_sorts(
    const struct gpu_offload_data *restrict buf) {

  const struct gpu_md *gpu_md = &buf->gpu_md;
  for (int request_id = 0; request_id < gpu_md->n_sort_requests; request_id++) {

    const struct gpu_sort_request *request = &gpu_md->sort_requests[request_id];
    for (int local_id = 0; local_id < request->count; local_id++) {

      const struct gpu_sort_entry entry = gpu_md->sort_entries[request->sort_start + local_id];
      if (entry.i < request->packed_start || entry.i >= request->packed_start + request->count)
        error("GPU directional sort contains an invalid particle index: request=%d sid=%d local_id=%d entry_i=%d packed_start=%d count=%d", request_id, request->sid, local_id, entry.i, request->packed_start, request->count);

      const struct gpu_part_data_d part = buf->parts_send_d[entry.i].p_data;
      const double d = part.x_y.x * runner_shift[request->sid][0] + part.x_y.y * runner_shift[request->sid][1] + part.z_h.x * runner_shift[request->sid][2];
      const float expected_d = (float)d;
      const float tolerance = 1e-6f * (1.f + fabsf(expected_d));
      if (fabsf(entry.d - expected_d) > tolerance)
        error("GPU directional sort contains an incorrect projection: request=%d sid=%d local_id=%d entry_d=%g expected_d=%g difference=%g tolerance=%g", request_id, request->sid, local_id, entry.d, expected_d, fabsf(entry.d - expected_d), tolerance);

      if (local_id > 0) {

        const struct gpu_sort_entry previous = gpu_md->sort_entries[request->sort_start + local_id - 1];
        if (previous.d > entry.d)
          error("GPU directional sort is not ordered: request=%d sid=%d local_id=%d previous=(%g,%d) current=(%g,%d)", request_id, request->sid, local_id, previous.d, previous.i, entry.d, entry.i);

      }
    }
#ifdef SWIFT_DEBUG_CHECKS
    for (int cell_local_id = 0; cell_local_id < request->count; cell_local_id++) {

      const int expected_i = request->packed_start + cell_local_id;
      int occurrences = 0;

      for (int local_id = 0; local_id < request->count; local_id++)
        occurrences += gpu_md->sort_entries[request->sort_start + local_id].i == expected_i;

      if (occurrences != 1)
        error("GPU directional sort does not contain each particle exactly once: request=%d sid=%d particle=%d occurrences=%d", request_id, request->sid, expected_i, occurrences);

    }
#endif
  }

}

/**
 * @brief Generic function to launch GPU computations: Copies CPU buffer data
 * asynchronously over to the GPU, calls the solver, then copies data back.
 *
 * @param r the #runner
 * @param buf struct holding buffer arrays
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 * @param task_subtype the current task's subtype
 */
__attribute__((always_inline)) INLINE static void runner_gpu_launch(
    const struct runner *r, struct gpu_offload_data *restrict buf,
    cudaStream_t *stream, const float d_a, const float d_H,
    const enum task_subtypes task_subtype) {

  /* Grab handles */
  struct gpu_pack_metadata *md = &buf->md;

  /* How many leaves have we packed? */
  const int leaves_packed = md->n_leaves_packed;

  /*Get the number of cuda blocks we need to launch. No need for calculation here as
   * this is calculated while we pack*/
  const int n_blocks = md->n_blocks_packed;

#ifdef SWIFT_DEBUG_CHECKS
  message(
      "GPU sort requests: leaves=%d requests=%d entries=%d max_count=%d",
      leaves_packed, buf->gpu_md.n_sort_requests,
      md->n_sort_entries_packed, buf->gpu_md.max_sort_request_count);
#endif

  /*Send to GPU to have an idea of space size for periodics*/
  double3 space_dim;
  space_dim.x = r->e->s->dim[0];
  space_dim.y = r->e->s->dim[1];
  space_dim.z = r->e->s->dim[2];

  /*Grab a pointer to GPU destined metadata*/
  const struct gpu_md *gpu_md = &buf->gpu_md;

  const int tester_param = md->params.tester_param;

  /* initialise to just some meaningless value to silence the compiler */
  cudaError_t cu_error = cudaErrorMemoryAllocation;

  /*Check that something hasn't gone terribly wrong and we've somehow run over our buffer sizes for metadata*/
  if (leaves_packed > md->params.cell_start_end_buffer_size)
    error(
        "Attempting to launch with more cell metadata entries than allocated. "
        "leaves_packed=%d capacity=%d task_subtype=%s cpuid=%d",
        leaves_packed, md->params.cell_start_end_buffer_size,
        subtaskID_names[task_subtype], r->cpuid);
  if (md->n_blocks_packed > md->params.cuda_blockid_buffer_size)
    error(
        "Attempting to launch with more CUDA block metadata entries than "
        "allocated. n_blocks_packed=%d capacity=%d task_subtype=%s cpuid=%d",
        md->n_blocks_packed, md->params.cuda_blockid_buffer_size,
        subtaskID_names[task_subtype], r->cpuid);
  /*Check that we have not gone over the capacity of the sorting metadata */
  const size_t sort_buffer_size = 2 * (size_t)md->params.cuda_blockid_buffer_size * GPU_THREAD_BLOCK_SIZE;

  if ((size_t)md->n_sort_entries_packed > sort_buffer_size)
    error("Attempting to launch with more directional sort entries than "
        "allocated packed=%d capacity=%zu task_subtype=%s cpuid=%d",
        md->n_sort_entries_packed, sort_buffer_size,
        subtaskID_names[task_subtype], r->cpuid);

  if (leaves_packed > md->params.leaf_buffer_size)
    error("Attempting to launch with more leaf sort metadata entries than "
        "allocated leaves_packed=%d capacity=%d task_subtype=%s cpuid=%d",
        leaves_packed, md->params.leaf_buffer_size,
        subtaskID_names[task_subtype], r->cpuid);
  /* A fully pruned batch can contain leaves but require no CUDA blocks */
  if (n_blocks == 0) {
#ifdef SWIFT_DEBUG_CHECKS
    if (task_subtype != task_subtype_gpu_density && task_subtype != task_subtype_gpu_gradient && task_subtype != task_subtype_gpu_force)
      error("Found zero CUDA blocks for unsupported task subtype=%s leaves_packed=%d", subtaskID_names[task_subtype], leaves_packed);
#endif
    if (task_subtype == task_subtype_gpu_density)
      memset(&buf->parts_recv_d[0], 0, md->count_parts_unique * sizeof(struct gpu_part_recv_d));
    else if (task_subtype == task_subtype_gpu_gradient)
      memset(&buf->parts_recv_g[0], 0, md->count_parts_unique * sizeof(struct gpu_part_recv_g));
    else if (task_subtype == task_subtype_gpu_force)
      memset(&buf->parts_recv_f[0], 0, md->count_parts_unique * sizeof(struct gpu_part_recv_f));
    return;
  }
  /*Copy the tasks' metadata to the GPU. Send it using stream[0] for now. N.B. this is not default stream ;).
   * TODO: Make this one asynchronous copy via events to stop kernel launch before this happens
   * NOTE: This could be removed outside conditionals since it's name, type and size are the same
   *  for all task subtypes*/
  cu_error =
      cudaMemcpyAsync(&buf->gpu_md.d_cell_i_j_start_end[0],
          &buf->gpu_md.cell_i_j_start_end[0],
          leaves_packed * sizeof(int4),
          cudaMemcpyHostToDevice, stream[0]);

  if (cu_error != cudaSuccess)
    error(
        "CUDA cell metadata copy failed: CUDA error '%s' for task_subtype %s: "
        "cpuid=%i leaves_packed=%i capacity=%i",
        cudaGetErrorString(cu_error), subtaskID_names[task_subtype],
        r->cpuid, leaves_packed,
        md->params.cell_start_end_buffer_size);

  /*Copy the metadata to GPU telling each cuda block what sections of the unique particle data to work on.*/
  cu_error =
      cudaMemcpyAsync(&buf->gpu_md.d_block_leaf_id[0],
          &buf->gpu_md.block_leaf_id[0],
          md->n_blocks_packed * sizeof(int4),
          cudaMemcpyHostToDevice, stream[0]);

  if (cu_error != cudaSuccess)
    error(
        "CUDA block metadata copy failed: CUDA error '%s' for task_subtype %s: "
        "cpuid=%i n_blocks_packed=%i capacity=%i copy_size=%zu",
        cudaGetErrorString(cu_error), subtaskID_names[task_subtype],
        r->cpuid, md->n_blocks_packed,
        md->params.cuda_blockid_buffer_size,
        (size_t)md->n_blocks_packed * sizeof(int4));

  /* Copy the sort metadata for the packed leaf computations */
  cu_error = cudaMemcpyAsync(
      &buf->gpu_md.d_leaf_sort_metadata[0],
      &buf->gpu_md.leaf_sort_metadata[0],
      leaves_packed *
          sizeof(struct gpu_leaf_sort_metadata),
      cudaMemcpyHostToDevice, stream[0]);

  if (cu_error != cudaSuccess)
    error(
        "CUDA leaf sort metadata copy failed: CUDA error '%s' for "
        "task_subtype %s cpuid=%d leaves_packed=%d capacity=%d",
        cudaGetErrorString(cu_error),
        subtaskID_names[task_subtype], r->cpuid,
        leaves_packed, md->params.leaf_buffer_size);

  /* Copy the compact directional sort requests */
  if (gpu_md->n_sort_requests > 0) {
    cu_error = cudaMemcpyAsync(&buf->gpu_md.d_sort_requests[0], &buf->gpu_md.sort_requests[0],
        gpu_md->n_sort_requests * sizeof(struct gpu_sort_request), cudaMemcpyHostToDevice, stream[0]);
    if (cu_error != cudaSuccess)
      error(
          "CUDA directional sort request copy failed: CUDA error '%s' for "
          "task_subtype %s cpuid=%d sort_requests=%d capacity=%d",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid,
          gpu_md->n_sort_requests, 2 * md->params.leaf_buffer_size);
  }

  /* Copy the directional sort entries required by pair computations. Do this only if we
   * have packed at least 1 pair task. If all tasks packed are selfs then sort_entries_packed
   * will be zero */
  if (0 && md->n_sort_entries_packed > 0) {

    cu_error = cudaMemcpyAsync(
        &buf->gpu_md.d_sort_entries[0],
        &buf->gpu_md.sort_entries[0],
        md->n_sort_entries_packed *
            sizeof(struct gpu_sort_entry),
        cudaMemcpyHostToDevice, stream[0]);

    if (cu_error != cudaSuccess)
      error(
          "CUDA directional sort copy failed: CUDA error '%s' for "
          "task_subtype %s cpuid=%d sort_entries=%d capacity=%zu",
          cudaGetErrorString(cu_error),
          subtaskID_names[task_subtype], r->cpuid,
          md->n_sort_entries_packed, sort_buffer_size);
  }

  /*TODO: Refactor this if at all possible*/
  if (task_subtype == task_subtype_gpu_density){

    /*"What's gone and what's past help. Should be past grief"
     *Re-set sums to zero on GPU before launching kernel*/
    cu_error =
        cudaMemsetAsync(&buf->d_parts_recv_d[0],
        0, md->count_parts_unique * sizeof(struct gpu_part_recv_d),
        stream[0]);

    if (cu_error != cudaSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * CUDA. */
      error(
          "CUDA memset: CUDA error '%s' for task_subtype %s: cpuid=%i ",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }

    /*"Give to a gracious message a host of tongues"
     * Copy the unique particle data to the GPU*/
    cu_error =
        cudaMemcpyAsync(&buf->d_parts_send_d[0],
            &buf->parts_send_d[0],
            md->count_parts_unique * sizeof(struct gpu_part_send_d),
            cudaMemcpyHostToDevice, stream[0]);

    if (cu_error != cudaSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * CUDA. */
      error(
          "H2D memcpy: CUDA error '%s' for task_subtype %s: cpuid=%i ",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }

    /* Construct and sort fresh density directional keys and values on the GPU */
    cu_error = gpu_launch_prepare_density_sorts(buf->d_parts_send_d, gpu_md->d_sort_requests,
        gpu_md->d_density_sort_keys_in, gpu_md->d_density_sort_keys_out, gpu_md->d_density_sort_values_in,
        gpu_md->d_density_sort_values_out, gpu_md->d_density_sort_offsets, buf->gpu_md.d_density_sort_begin_offsets,
		buf->gpu_md.d_density_sort_end_offsets, gpu_md->d_density_sort_temp_storage,
        gpu_md->density_sort_temp_storage_bytes, md->n_sort_entries_packed, gpu_md->n_sort_requests, stream[0]);
    if (cu_error != cudaSuccess)
      error("CUDA density segmented sort failed: CUDA error '%s' for task_subtype %s cpuid=%d sort_entries=%d sort_requests=%d",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid, md->n_sort_entries_packed,
          gpu_md->n_sort_requests);

    /* Derive density target ranges from the fresh GPU sort keys */
    gpu_launch_prepare_density_target_ranges(gpu_md->d_density_sort_keys_out, gpu_md->d_leaf_sort_metadata,
        leaves_packed, stream[0]);

    /* Calculate the exact number of pruned density blocks required by each leaf */
    gpu_launch_prepare_density_block_counts(gpu_md->d_cell_i_j_start_end, gpu_md->d_leaf_sort_metadata,
        gpu_md->d_density_leaf_block_counts, leaves_packed, stream[0]);

    /* Scan the per-leaf block counts and calculate the exact total block count */
    cu_error = gpu_launch_scan_density_block_counts(gpu_md->d_density_leaf_block_counts, gpu_md->d_density_leaf_block_offsets,
        gpu_md->d_density_n_blocks, gpu_md->d_density_sort_temp_storage, gpu_md->density_sort_temp_storage_bytes, leaves_packed,
        stream[0]);

    if (cu_error != cudaSuccess)
      error("CUDA density block-count scan failed: CUDA error '%s' for task_subtype %s cpuid=%d leaves=%d",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid, leaves_packed);

    /* Populate the compact density block worklist */
    gpu_launch_prepare_density_block_worklist(gpu_md->d_density_leaf_block_counts, gpu_md->d_density_leaf_block_offsets,
        gpu_md->d_block_leaf_id, leaves_packed, stream[0]);

    cu_error = cudaGetLastError();
    if (cu_error != cudaSuccess)
      error("CUDA density block worklist preparation failed: CUDA error '%s' for task_subtype %s cpuid=%d leaves=%d",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid, leaves_packed);

    /* Copy back the exact density block count required for the kernel launch */
    int n_density_blocks = 0;
    cu_error = cudaMemcpyAsync(&n_density_blocks, gpu_md->d_density_n_blocks, sizeof(int), cudaMemcpyDeviceToHost, stream[0]);
    if (cu_error != cudaSuccess)
      error("CUDA density block-count copy failed: CUDA error '%s' for task_subtype %s cpuid=%d leaves=%d",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid, leaves_packed);

    /* Wait for the exact density block count before launching the interaction kernel */
    cu_error = cudaStreamSynchronize(stream[0]);
    if (cu_error != cudaSuccess)
      error("CUDA density block preparation failed: CUDA error '%s' for task_subtype %s cpuid=%d leaves=%d",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid, leaves_packed);

#ifdef SWIFT_DEBUG_CHECKS

    if (n_density_blocks < 0 || n_density_blocks > n_blocks)
      error("Invalid pruned density block count: pruned=%d conservative=%d leaves=%d cpuid=%d", n_density_blocks, n_blocks, leaves_packed, r->cpuid);

    message("GPU density blocks: conservative=%d pruned=%d leaves=%d", n_blocks, n_density_blocks, leaves_packed);

#endif
    /*"Once more unto the breach dear friends, once more!"
     *Issue instruction to launch GPU computations*/
    if (n_density_blocks > 0)
      gpu_launch_density(buf->d_parts_send_d, buf->d_parts_recv_d, d_a, d_H, n_density_blocks, gpu_md->d_cell_i_j_start_end, gpu_md->d_block_leaf_id,
          gpu_md->d_density_sort_keys_out, gpu_md->d_density_sort_values_out, gpu_md->d_leaf_sort_metadata, space_dim, stream[0], tester_param);

    /*"The wheel is come full circle; I am here"
     *  Results are ready to copy back to CPU BUFFERS */
    cudaMemcpyAsync(&buf->parts_recv_d[0],
        &buf->d_parts_recv_d[0],
        md->count_parts_unique * sizeof(struct gpu_part_recv_d),
        cudaMemcpyDeviceToHost, stream[0]);

#ifdef SWIFT_DEBUG_CHECKS
    /* Pack the density SoA directional sorts for CPU validation */
    if (md->n_sort_entries_packed > 0) {

      gpu_launch_pack_density_sort_entries(gpu_md->d_density_sort_keys_out, gpu_md->d_density_sort_values_out, gpu_md->d_sort_entries, md->n_sort_entries_packed, stream[0]);
      cu_error = cudaGetLastError();
      if (cu_error != cudaSuccess)
        error(
            "CUDA density directional sort validation packing failed: CUDA error '%s' for "
            "task_subtype %s cpuid=%d sort_entries=%d",
            cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid,
            md->n_sort_entries_packed);

      /* Copy the GPU directional sorts back for validation */
      cu_error = cudaMemcpyAsync(&gpu_md->sort_entries[0], &gpu_md->d_sort_entries[0], md->n_sort_entries_packed * sizeof(struct gpu_sort_entry), cudaMemcpyDeviceToHost, stream[0]);
      if (cu_error != cudaSuccess)
        error(
            "CUDA directional sort validation copy failed: CUDA error '%s' for "
            "task_subtype %s cpuid=%d sort_entries=%d",
            cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid,
            md->n_sort_entries_packed);

    }
#endif

  }
  else if (task_subtype == task_subtype_gpu_gradient){

    /*"What's gone and what's past help. Should be past grief"
     *Re-set sums to zero on GPU before launching kernel*/
    cu_error =
        cudaMemsetAsync(&buf->d_parts_recv_g[0],
        0, md->count_parts_unique * sizeof(struct gpu_part_recv_g),
        stream[0]);
    if (cu_error != cudaSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * CUDA. */
      error(
          "CUDA memset: CUDA error '%s' for task_subtype %s: cpuid=%i ",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }
      /*"Give to a gracious message a host of tongues"
       * Copy the unique particle data to the GPU*/
      cu_error =
          cudaMemcpyAsync(&buf->d_parts_send_g[0],
            &buf->parts_send_g[0],
            md->count_parts_unique * sizeof(struct gpu_part_send_g),
            cudaMemcpyHostToDevice, stream[0]);

      if (cu_error != cudaSuccess) {
        /* If we're here, assume something's messed up with our code, not with
         * CUDA. */
        error(
            "H2D memcpy pair: CUDA error '%s' for task_subtype %s: cpuid=%i ",
            cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
      }

      /*"Once more unto the breach dear friends, once more!"
       *Issue instruction to launch GPU computations*/
    /* Build fresh directional sorts for the packed gradient cells */
    cu_error = gpu_launch_prepare_gradient_sorts(buf->d_parts_send_g, gpu_md->d_sort_requests,
        gpu_md->d_density_sort_keys_in, gpu_md->d_density_sort_keys_out, gpu_md->d_density_sort_values_in,
        gpu_md->d_density_sort_values_out, gpu_md->d_density_sort_offsets, gpu_md->d_density_sort_begin_offsets,
        gpu_md->d_density_sort_end_offsets, gpu_md->d_density_sort_temp_storage,
        gpu_md->density_sort_temp_storage_bytes, md->n_sort_entries_packed, gpu_md->n_sort_requests, stream[0]);
    
    if (cu_error != cudaSuccess)
      error("CUDA gradient segmented sort failed: %s", cudaGetErrorString(cu_error));
    
    gpu_launch_prepare_density_target_ranges(gpu_md->d_density_sort_keys_out, gpu_md->d_leaf_sort_metadata,
        leaves_packed, stream[0]);
    gpu_launch_pack_density_sort_entries(gpu_md->d_density_sort_keys_out, gpu_md->d_density_sort_values_out,
        gpu_md->d_sort_entries, md->n_sort_entries_packed, stream[0]);
    cu_error = cudaGetLastError();

    if (cu_error != cudaSuccess)
      error("CUDA gradient sort entry packing failed: %s", cudaGetErrorString(cu_error));

    gpu_launch_gradient(buf->d_parts_send_g, buf->d_parts_recv_g, d_a, d_H,
        n_blocks, gpu_md->d_cell_i_j_start_end,
        gpu_md->d_block_leaf_id, gpu_md->d_sort_entries,
        gpu_md->d_leaf_sort_metadata, space_dim, stream[0], tester_param);

    /*"The wheel is come full circle; I am here"
     *  Results are ready to copy back to CPU BUFFERS */
    cu_error =
          cudaMemcpyAsync(&buf->parts_recv_g[0],
                          &buf->d_parts_recv_g[0],
                          md->count_parts_unique * sizeof(struct gpu_part_recv_g),
                          cudaMemcpyDeviceToHost, stream[0]);

  }
  else if (task_subtype == task_subtype_gpu_force){

    /*What's gone and what's past help. Should be past grief
     *Re-set sums to zero on GPU before launching kernel*/
    cu_error =
        cudaMemsetAsync(&buf->d_parts_recv_f[0],
        0, md->count_parts_unique * sizeof(struct gpu_part_recv_f),
        stream[0]);
    if (cu_error != cudaSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * CUDA. */
      error(
          "CUDA memset: CUDA error '%s' for task_subtype %s: cpuid=%i ",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }

    /*"Give to a gracious message a host of tongues"
     *Copy the unique particle data to the GPU*/
    cu_error =
        cudaMemcpyAsync(&buf->d_parts_send_f[0],
            &buf->parts_send_f[0],
            md->count_parts_unique * sizeof(struct gpu_part_send_f),
            cudaMemcpyHostToDevice, stream[0]);

    if (cu_error != cudaSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * CUDA. */
      error(
          "H2D memcpy pair: CUDA error '%s' for task_subtype %s: cpuid=%i ",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }

    /*"Once more unto the breach dear friends, once more!"
     *Issue instruction to launch GPU computations*/
    /* Build fresh directional sorts for the packed force cells */
    cu_error = gpu_launch_prepare_force_sorts(buf->d_parts_send_f, gpu_md->d_sort_requests,
        gpu_md->d_density_sort_keys_in, gpu_md->d_density_sort_keys_out, gpu_md->d_density_sort_values_in,
        gpu_md->d_density_sort_values_out, gpu_md->d_density_sort_offsets, gpu_md->d_density_sort_begin_offsets,
        gpu_md->d_density_sort_end_offsets, gpu_md->d_density_sort_temp_storage,
        gpu_md->density_sort_temp_storage_bytes, md->n_sort_entries_packed, gpu_md->n_sort_requests, stream[0]);
    if (cu_error != cudaSuccess)
      error("CUDA force segmented sort failed: %s", cudaGetErrorString(cu_error));
    gpu_launch_prepare_density_target_ranges(gpu_md->d_density_sort_keys_out, gpu_md->d_leaf_sort_metadata,
        leaves_packed, stream[0]);
    gpu_launch_pack_density_sort_entries(gpu_md->d_density_sort_keys_out, gpu_md->d_density_sort_values_out,
        gpu_md->d_sort_entries, md->n_sort_entries_packed, stream[0]);
    cu_error = cudaGetLastError();
    if (cu_error != cudaSuccess)
      error("CUDA force sort entry packing failed: %s", cudaGetErrorString(cu_error));

    gpu_launch_force(buf->d_parts_send_f, buf->d_parts_recv_f, d_a, d_H,
        n_blocks, gpu_md->d_cell_i_j_start_end,
        gpu_md->d_block_leaf_id, gpu_md->d_sort_entries,
        gpu_md->d_leaf_sort_metadata, space_dim, stream[0], tester_param);

    /*"The wheel is come full circle; I am here."
     * Copy results back to CPU BUFFERS */
    cu_error =
        cudaMemcpyAsync(&buf->parts_recv_f[0],
            &buf->d_parts_recv_f[0],
            md->count_parts_unique * sizeof(struct gpu_part_recv_f),
            cudaMemcpyDeviceToHost, stream[0]);
    if (cu_error != cudaSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * CUDA. */
      error(
          "D2H memcpy: CUDA error '%s' for task_subtype %s: cpuid=%i ",
          cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }
  }
#ifdef SWIFT_DEBUG_CHECKS
  else {
    error("Unknown GPU task subtype %s", subtaskID_names[task_subtype]);
  }
#endif
  /*"All things are ready, if our mind be so..."
   * Make sure CPU has synchronised with GPU before moving on*/
  cu_error =
      cudaStreamSynchronize(stream[0]);

  if (cu_error != cudaSuccess) {
    /* If we're here, assume something's messed up with our code, not with
     * CUDA. */
    error(
        "Stream synchronize: CUDA error '%s' for task_subtype %s: cpuid=%i ",
        cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
  }

#ifdef SWIFT_DEBUG_CHECKS
if (task_subtype == task_subtype_gpu_density && gpu_md->n_sort_requests > 0)
  gpu_validate_density_sorts(buf);
#endif

  /*Check to see if the kernel returned any errors.
   * If we get here without crashing due to "error" call
   * Then the error is not related to memcpys or memsets*/
  cu_error = cudaGetLastError();
  if (cu_error != cudaSuccess) {
    /* If we're here, assume something's messed up with our code, not with
     * CUDA. */
    error(
        "kernel launch: CUDA error '%s' for task_subtype %s: cpuid=%i "
        "n_blocks=%i",
        cudaGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid,
        n_blocks);
  }

}

__attribute__((always_inline)) INLINE static void finalise_gpu_metadata(
    struct gpu_offload_data *restrict buf) {

  const struct gpu_pack_metadata *md = &buf->md;
  struct gpu_md *gpu_md = &buf->gpu_md;
  /*Use tic for packing and tic2 for launch timing*/
  TIMER_TIC;
  for(int i = 0; i < md->n_leaves_packed; i++){
	  int index_i = md->my_index[i].x;
	  int index_j = md->my_index[i].y;
	  gpu_md->cell_i_j_start_end[i].x = md->unique_start_end[index_i].x;
	  gpu_md->cell_i_j_start_end[i].y = md->unique_start_end[index_i].y;
	  gpu_md->cell_i_j_start_end[i].z = md->unique_start_end[index_j].x;
	  gpu_md->cell_i_j_start_end[i].w = md->unique_start_end[index_j].y;
  }
  TIMER_TOC(timer_gpu_pack_f);
}

/**
 * @brief Wrapper to launch density tasks on the GPU.
 *
 * @param r the #runner
 * @param buf struct holding buffer arrays
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
__attribute__((always_inline)) INLINE static void runner_gpu_launch_density(
    const struct runner *r, struct gpu_offload_data *restrict buf,
    cudaStream_t *stream, const float d_a, const float d_H) {

  /*Expand the start/end list from only the unique_start_end array into
   * the full metadata required by GPU threads.
   * This counts as packing but can only be done once we're ready to launch*/
  finalise_gpu_metadata(buf);

  timers_gpu_wall_start();
  TIMER_TIC;

  runner_gpu_launch(r, buf, stream, d_a, d_H, task_subtype_gpu_density);

  TIMER_TOC(timer_gpu_launch_d);
  timers_gpu_wall_stop();
}

/**
 * @brief Wrapper to launch gradient tasks on the GPU.
 *
 * @param r the #runner
 * @param buf struct holding buffer arrays
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
__attribute__((always_inline)) INLINE static void runner_gpu_launch_gradient(
    const struct runner *r, struct gpu_offload_data *restrict buf,
    cudaStream_t *stream, const float d_a, const float d_H) {

  /*Expand the start/end list from only the unique_start_end array into
    * the full metadata required by GPU threads.
	* This counts as packing but can only be done once we're ready to launch*/
  finalise_gpu_metadata(buf);

  timers_gpu_wall_start();
  TIMER_TIC;

  runner_gpu_launch(r, buf, stream, d_a, d_H, task_subtype_gpu_gradient);

  TIMER_TOC(timer_gpu_launch_g);
  timers_gpu_wall_stop();
}

/**
 * @brief Wrapper to launch force tasks on the GPU.
 *
 * @param r the #runner
 * @param buf struct holding buffer arrays
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
__attribute__((always_inline)) INLINE static void runner_gpu_launch_force(
    const struct runner *r, struct gpu_offload_data *restrict buf,
    cudaStream_t *stream, const float d_a, const float d_H) {

  /*Expand the start/end list from only the unique_start_end array into
    * the full metadata required by GPU threads.
	* This counts as packing but can only be done once we're ready to launch*/
  finalise_gpu_metadata(buf);

  timers_gpu_wall_start();
  TIMER_TIC;

  runner_gpu_launch(r, buf, stream, d_a, d_H, task_subtype_gpu_force);

  TIMER_TOC(timer_gpu_launch_f);
  timers_gpu_wall_stop();
}

/**
 * @brief Generic function to pack tasks's data and launch them on the device
 * depending on the task subtype.
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param buf the buffer to use for offloading
 * @param t the #task
 * @param stream array of cuda streams to use for offloading
 * @param d_a current expansion scale factor
 * @param d_H current Hubble constant
 */
__attribute__((always_inline)) INLINE static void runner_gpu_pack_and_launch(
    const struct runner *r, struct scheduler *s,
    struct gpu_offload_data *restrict buf, struct task *t, cudaStream_t *stream,
    const float d_a, const float d_H) {

  /* Grab handles */
  struct gpu_pack_metadata *md = &buf->md;
  int *task_first_packed_leaf = md->task_first_packed_leaf;
  int *task_last_packed_leaf = md->task_last_packed_leaf;

  /* Should we early exit? */
  if ((md->task_n_leaves == 0) &&
      (!md->launch_leftovers ||
       (md->launch_leftovers && md->n_leaves_packed == 0))) {
    /* Exception-handle the case where we found an active task with no cells
     * that need interacting. This can happen for a pair task when either one
     * or both cells involved are active, but their respective leaf cells are
     * too far apart to actually interact with each other.
     * If we're not launching leftovers, we can just skip doing any work on
     * this task. So just mark it as completed. However, if we're unlucky and
     * have to launch leftovers currently stored in the buffer, they may never
     * get launched otherwise. So only early-exit if we're not launching
     * leftovers too.
     * The third option to skip launching is if we're launching a single
     * leftover task that has no interacting cells and we have no previously
     * packed tasks. Not exception-handling this scenario leads to errors down
     * the line (e.g. bundle_size = 0). */

#ifdef SWIFT_DEBUG_CHECKS
    /* This could be benign if I failed to account for some weird scenario, but
     * an active self task should have at least one active self cell to do work
     * on. */

    if (t->type == task_type_self)
      error("Found active self task with zero interactions.");
#endif

    /* Unlock this task's resources. */
    task_unlock(t);

    /* No work left for this task, close it up. */
    scheduler_enqueue_dependencies(s, t);

    /* Tell the scheduler's bookkeeping that this task is done */
    pthread_mutex_lock(&s->sleep_mutex);
    atomic_dec(&s->waiting);
    pthread_cond_broadcast(&s->sleep_cond);
    pthread_mutex_unlock(&s->sleep_mutex);

    /* We're done here. */
    return;
  }

  /* Nr of super-level tasks we've accounted for in the meda-data arrays. */
  int tind = md->tasks_in_list;

#ifdef SWIFT_DEBUG_CHECKS
  /* Check whether we'll be writing out of bounds. Allow for the special case
   * where we find a task with zero leaf cell pair interactions */

  if (tind > md->params.pack_size ||
      ((tind == md->params.pack_size && md->task_n_leaves != 0)))
    error(
        "Runner %d: Writing out of task_list array bounds: "
        "%d/%d, n_leaves_packed=%d, task_n_leaves=%d",
        r->id, tind, md->params.pack_size, md->n_leaves_packed,
        md->task_n_leaves);
#endif

  /* Keep track of index of first leaf cell pairs in lists per super-level pair
   * task in case we are packing more than one super-level task into this
   * buffer. */

  task_first_packed_leaf[tind] = md->n_leaves_packed;
  /* Same for the first particle index in particle buffers */
  md->task_first_packed_part[tind] = md->count_parts;

  /* Get pointer to task. Needed to enqueue dependencies after we're done. */
  md->task_list[tind] = t;

  /* Increment how many tasks we've accounted for */
  md->tasks_in_list++;

#ifdef SWIFT_DEBUG_CHECKS
  /* At this point, md->n_leaves_packed and md->n_leaves should be identical.
   * They will diverge during the main offloading loop below, but if they
   * aren't equal here, then something's wrong with our bookkeeping. */
  if (md->n_leaves_packed != md->n_leaves)
    error("Found leaf_pairs_packed=%d and n_leaves=%d", md->n_leaves_packed,
          md->n_leaves);

#endif

  /* Update the total number of leaf interactions we found through the
   * recursion. */

  md->n_leaves += md->task_n_leaves;

  /* How many leaf cell interactions do we want to, or can, offload at once? */
  const int target_n_leaves_metadata = min(md->params.cell_start_end_buffer_size,
		  md->params.leaf_buffer_size);
  const int target_n_leaves = min(md->params.pack_size, target_n_leaves_metadata);
#ifdef SWIFT_DEBUG_CHECKS
  if (target_n_leaves <= 0){
	  error("GPU leaf launch capacity is invalid: target=%d pack_size=%d "
			  "cell_capacity=%d leaf_capacity=%d", target_n_leaves, md->params.pack_size,
			  md->params.cell_start_end_buffer_size, md->params.leaf_buffer_size);
  }
#endif
  /* Maximum number of block metadata entries that can be held by one
   * offload buffer */
  const int n_blocks_max = md->params.cuda_blockid_buffer_size;
  /* Maximum number of directional sort entries that can be held by one offload buffer */
  const size_t sort_buffer_size = 2 * (size_t)md->params.cuda_blockid_buffer_size * GPU_THREAD_BLOCK_SIZE;

  /* Number of leaves from the current task processed so far. */
  int npacked = 0;

  /* Is this task's cell data currently unlocked? It comes in locked, but we
   * may unlock it during the offloading. */

  char unlocked = 0;

  /* Do we have a task with no active cells, but are launching leftovers? */
  char launch_empty_task_leftovers =
      (md->task_n_leaves == 0) && md->launch_leftovers;

  /* Pack and launch until every leaf interaction belonging to this task has
   * been processed */
  while ((npacked < md->task_n_leaves) || launch_empty_task_leftovers) {

    /* We only need this for the first entry into the main loop. */
    launch_empty_task_leftovers = 0;

    /* Inside this loop, we're always working on the last task in our list. But
     * if we launch within this loop, we will shift data back to index 0
     * afterwards, so read the correct up-to-date task index here each time. */
    tind = md->tasks_in_list - 1;

    /* Re-acquire the task locks if they were released for the previous GPU
     * launch */
    if (unlocked) {
      /* Spin until you get the lock. */
      while (task_lock(t) != 1) {
      };

      unlocked = 0;
    }

    /* Set when the current leaf fits in an empty buffer but does not fit in
     * the partially filled buffer. In that case, launch the existing batch
     * and retry the same leaf after the buffers have been reset */
    char launch_before_over_filling = 0;

    if (md->task_n_leaves > 0) {

#ifdef SWIFT_DEBUG_CHECKS
      if (md->n_leaves_packed >= md->params.leaf_buffer_size)
        error(
            "Writing out of ci_leaves array bounds: %d/%d",
            md->n_leaves_packed, md->params.leaf_buffer_size);
#endif

      /* Grab handles. */
      struct cell *cii = md->ci_leaves[md->n_leaves_packed];
      struct cell *cjj = md->cj_leaves[md->n_leaves_packed];

#ifdef SWIFT_DEBUG_CHECKS
      if (cii == NULL)
        error(
            "Found NULL cell cii while packing leaf %d/%d.",
            md->n_leaves_packed, md->n_leaves);

      if (cjj == NULL)
        error(
            "Found NULL cell cjj while packing leaf %d/%d.",
            md->n_leaves_packed, md->n_leaves);

      if (cii->hydro.count == 0)
        error(
            "Found cell cii with particle count=0 during packing. "
            "It should have been excluded during the recursion.");

      if (cjj->hydro.count == 0)
        error(
            "Found cell cjj with particle count=0 during packing. "
            "It should have been excluded during the recursion.");
#endif

      /* Number of blocks needed by this individual leaf interaction.
       * This uses the larger cell because block_leaf_id currently assigns
       * enough blocks to cover max(cii_count, cjj_count) */
      struct gpu_sorted_pair_range range;
      range.ci_first = 0;
      range.cj_last = cjj->hydro.count - 1;
      range.ci_target_count = cii->hydro.count;
      range.cj_target_count = cjj->hydro.count;
      range.ci_reach = 0.f;
      range.cj_reach = 0.f;

      /* Calculate target ranges for sorted pair computations */
      if (cii != cjj && (t->subtype == task_subtype_gpu_density ||
          t->subtype == task_subtype_gpu_gradient ||
          t->subtype == task_subtype_gpu_force)) {
        /*Calculate how far ci can see into cj and vice-versa */
        gpu_get_sorted_pair_reaches(cii, cjj, t->subtype, &range);
        /* Fresh GPU sorts are generated after packing, so use full conservative target ranges here */
      }

      /*How many cuda blocks do we need for the larger (conservative) pruned target range?*/
      const int n_pruned_targets = max(range.ci_target_count, range.cj_target_count);
      const int n_blocks_current = (n_pruned_targets + GPU_THREAD_BLOCK_SIZE - 1) / GPU_THREAD_BLOCK_SIZE;
      /* Number of sort entries required by this leaf */
      const size_t n_sort_entries_current = cii != cjj && n_blocks_current > 0 ? (size_t)cii->hydro.count + cjj->hydro.count : 0;

#ifdef SWIFT_DEBUG_CHECKS
      /* A single leaf interaction should always fit in an empty buffer unless the buffer is pathologically miniscule.
       * Instead a failure here indicates a pathologically large cell containing > tens of thousands of particles */
      if (n_blocks_current > n_blocks_max)
        error(
            "A single GPU leaf interaction exceeds block buffer capacity. Something is up with how the run was setup!!!"
            "ci_count=%d cj_count=%d required_blocks=%d capacity=%d thread_block_size=%d ci_depth=%d cj_depth=%d self=%d.",
            cii->hydro.count, cjj->hydro.count, n_blocks_current, n_blocks_max, GPU_THREAD_BLOCK_SIZE, cii->depth, cjj->depth,
            cii == cjj);
      /* Safety check */
      if (n_sort_entries_current > sort_buffer_size)
        error(
            "Pathological GPU leaf interaction: a single leaf exceeds the "
            "sort buffer size. ci_count=%d cj_count=%d required_sort_entries=%zu "
            "capacity=%zu. Check the cell hierarchy depth and GPU buffer configuration.",
            cii->hydro.count, cjj->hydro.count, n_sort_entries_current, sort_buffer_size);
#endif

      /* Safety check */
      if (n_blocks_current > n_blocks_max)
        error(
            "Pathological GPU leaf interaction: a single leaf exceeds the "
            "block buffer. ci_count=%d cj_count=%d required_blocks=%d "
            "capacity=%d thread_block_size=%d. Check the cell hierarchy and "
            "GPU buffer configuration.",
            cii->hydro.count, cjj->hydro.count, n_blocks_current,
            n_blocks_max, GPU_THREAD_BLOCK_SIZE);
      /* Check whether this leaf fits in the remaining block and sort metadata buffers */
      const int block_buffer_full = md->n_blocks_packed + n_blocks_current > n_blocks_max;
      const int sort_buffer_full = (size_t)md->n_sort_entries_packed + n_sort_entries_current > sort_buffer_size;
      /* The current leaf fits in an empty buffer. Does it also fit in the current partially filled buffer? */
      if (block_buffer_full || sort_buffer_full) {

#ifdef SWIFT_DEBUG_CHECKS
        /* The leaf fits in an empty buffer, failure to fit here must mean that the current buffer already contains packed work */
        if (md->n_blocks_packed == 0)
          error(
              "GPU block capacity check is inconsistent: current leaf "
              "requires %d/%d blocks but does not fit in an empty buffer.",
              n_blocks_current, n_blocks_max);

        if (md->n_leaves_packed == 0)
          error(
              "GPU block metadata contains %d packed blocks but no packed "
              "leaves.",
              md->n_blocks_packed);
#endif

        /* Do not pack this leaf and do not increment npacked. Launch the
         * existing buffer, reset it, and retry this same leaf */
        launch_before_over_filling = 1;

      } else {

        TIMER_TIC;

        /* The current leaf fits. Pack it normally. This increments count_parts, count_parts_unique,
         * n_blocks_packed and n_leaves_packed */
        pack_cell_particles_in_unique_list(
            r, s, buf, /*timer=*/1, t, cii, cjj, t->subtype, range, n_blocks_current);

        /* Record packing time. */
        if (t->subtype == task_subtype_gpu_density) {

          TIMER_TOC(timer_gpu_pack_d);

        } else if (t->subtype == task_subtype_gpu_gradient) {

          TIMER_TOC(timer_gpu_pack_g);

        } else if (t->subtype == task_subtype_gpu_force) {

          TIMER_TOC(timer_gpu_pack_f);
        }
#ifdef SWIFT_DEBUG_CHECKS
        else {
          error(
              "Unknown task subtype %s",
              subtaskID_names[t->subtype]);
        }
#endif

        /* Only increment this after the leaf has actually been packed. In particular, do not increment it when launching before
         * overfilling, because that leaf must be retried after reset */
        npacked++;
      }
    }

    /* Update the last packed leaf index belonging to this task. If the current leaf was deferred due to block capacity,
     * leave with the previous value */
    task_last_packed_leaf[tind] = md->n_leaves_packed;

    /* Can we launch? */
    if (md->n_leaves_packed >= target_n_leaves) md->launch = 1;

    /* Launch when:
     * 1. The normal packing target has been reached.
     * 2. We are flushing leftovers and have packed all leaves from this task.
     * 3. The current leaf would overfill the partially occupied block or sort buffers */
    if (md->launch ||
        (md->launch_leftovers && (npacked == md->task_n_leaves)) || launch_before_over_filling) {

#ifdef SWIFT_DEBUG_CHECKS
      /* A capacity-triggered launch must contain some previously packed work */
      if (launch_before_over_filling && md->n_leaves_packed == 0)
        error(
            "Attempting capacity-triggered GPU launch with no packed leaves. Something is seriously wrong!");
#endif

      /* Let others touch data while we're doing GPU computations.
       * We need this task's data released for the unpacking procedure: If
       * there is another task in the list we're offloading which requires data
       * of a cell that this current task is locking, then we'll deadlock. */
      task_unlock(t);
      /* Take note that we unlocked this task. */
      unlocked = 1;

      if (t->subtype == task_subtype_gpu_density) {

        /* Launch the GPU offload */
        runner_gpu_launch_density(r, buf, stream, d_a, d_H);

        /* Unpack the results into CPU memory */
        runner_gpu_unpack_density(r, s, buf, npacked);

      } else if (t->subtype == task_subtype_gpu_gradient) {

        /* Launch the GPU offload */
        runner_gpu_launch_gradient(r, buf, stream, d_a, d_H);

        /* Unpack the results into CPU memory */
        runner_gpu_unpack_gradient(r, s, buf, npacked);

      } else if (t->subtype == task_subtype_gpu_force) {

        /* Launch the GPU offload */
        runner_gpu_launch_force(r, buf, stream, d_a, d_H);

        /* Unpack the results into CPU memory */
        runner_dopair_gpu_unpack_force(r, s, buf, npacked);
      }
#ifdef SWIFT_DEBUG_CHECKS
      else {
        error(
            "Unknown task subtype %s", subtaskID_names[t->subtype]);
      }
#endif

      if (npacked == md->task_n_leaves) {

        /* We have launched, finished all leaf cell pairs, and are done. */
        /* Reset all buffers and counters. */
        gpu_pack_metadata_reset(md, /*reset_leaves_lists=*/1);
        gpu_data_buffers_reset(buf);

      } else {

        /* We'll continue with this packing and offloading loop. Clear out the
         * buffers and the metadata, then fill in whatever's necessary for us
         * to continue. After this operation, there will be no packed data in
         * the buffers. The only thing we need is the list of leaf cells that
         * are yet to be packed and offloaded, and associated counters.
         * This includes the capacity-triggered path where the
         * current leaf was deliberately not packed.*/

        /* Store this before it's gone. */
        /* How many leaves do we still need to go through? */
        const int n_leaves_new =
            md->n_leaves - md->n_leaves_packed;

        /* How many leaves does this task have in total? */
        const int task_n_leaves = md->task_n_leaves;

        /* Store launch_leftovers in case we still need to do that after we
         * finish packing all leaf cell pairs */
        const char launch_leftovers = md->launch_leftovers;

#ifdef SWIFT_DEBUG_CHECKS
        if (n_leaves_new <= 0)
          error(
              "GPU packing bookkeeping inconsistent: npacked=%d "
              "task_n_leaves=%d, but no unpacked leaves remain.",
              npacked, md->task_n_leaves);
#endif

        /* Shift the leaf cells down to index 0 in their arrays. */
        /* Reminder: md->n_leaves_packed is the current number of leaf pairs
         * in the buffers. md->n_leaves is the total number of leaf pairs we
         * have identified for offloading, including all of this task's leaves */
        for (int i = md->n_leaves_packed; i < md->n_leaves; i++) {

          const int shift_ind = i - md->n_leaves_packed;

          md->ci_leaves[shift_ind] = md->ci_leaves[i];
          md->cj_leaves[shift_ind] = md->cj_leaves[i];
          md->leaf_sid[shift_ind] = md->leaf_sid[i];
          md->leaf_rshift[shift_ind] = md->leaf_rshift[i];

#ifdef SWIFT_DEBUG_CHECKS
          if (shift_ind != i) {
            md->ci_leaves[i] = NULL;
            md->cj_leaves[i] = NULL;
            md->leaf_sid[i] = -1;
            md->leaf_rshift[i] = 0.0;
          }
#endif
        }

        /* Reset all the buffers and metadata. We still need the rest of the
         * leaf cells we found during the recursion but haven't packed yet, so
         * don't reset those. */

        gpu_pack_metadata_reset(md, /*reset_leaves_lists=*/0);
        gpu_data_buffers_reset(buf);

        /* Now fill in relevant data. At this point, nothing is packed. */
        md->launch = 0;
        md->launch_leftovers = launch_leftovers;
        md->task_list[0] = t;
        md->n_leaves = n_leaves_new;
        md->task_n_leaves = task_n_leaves;
        md->tasks_in_list = 1;

        /* Whatever the remaining leaf cells are, they will belong to the
        * current task. Any previous task will already have been offloaded. */
        task_first_packed_leaf[0] = 0; /* First index is now 0 */
        task_last_packed_leaf[0] = 0;  /* Nothing's packed yet. */
        /* Same for first particle index of task */
        md->task_first_packed_part[0] = 0;
      }/* Launched, but not finished packing */
    }/* if launch or launch_leftovers */
  }/* while npacked < md->task_n_leaves */

  /* We're done with this task's data: Everything we'll need has been copied
   * into buffers. So we can release the cell locks now. */
  if (!unlocked) task_unlock(t);

  /* Reset flags too. */
  md->launch_leftovers = 0;
  md->launch = 0;
}

/**
 * @brief Run the hydro density self tasks on GPU
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param buf the buffer to use for offloading
 * @param t the #task
 * @param stream array of cuda streams to use for offloading
 * @param d_a current expansion scale factor
 * @param d_H current Hubble constant
 */
static void runner_doself_gpu_density(const struct runner *r,
                                      struct scheduler *s,
                                      struct gpu_offload_data *buf,
                                      struct task *t, cudaStream_t *stream,
                                      const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Collect cell interaction data recursively*/
  runner_doself_gpu_recurse(r, s, buf, t->ci, /*depth=*/0, /*timer=*/1);

  /* Check to see if this is the last task in the queue. If so, set
   * launch_leftovers to 1 and pack and launch on GPU */
  unsigned int qid = r->qid;
  /* atomic_dec returns previously held value; So subtract 1 from it again */
//  while(lock_trylock(&s->queues[qid].lock) == 0);
  int count =
      atomic_dec(&s->queues[qid].gpu_tasks_left[gpu_task_type_hydro_density]) -
      1;
//  if (lock_unlock(&s->queues[qid].lock) != 0) error("Unlocking our queue failed");
  if (count < 1) buf->md.launch_leftovers = 1;

  /* pack the data and run, if enough data has been gathered */
  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);
}

/**
 * @brief Run the hydro gradient self tasks on GPU
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param buf the buffer to use for offloading
 * @param t the #task
 * @param stream array of cuda streams to use for offloading
 * @param d_a current expansion scale factor
 * @param d_H current Hubble constant
 */
static void runner_doself_gpu_gradient(const struct runner *r,
                                       struct scheduler *s,
                                       struct gpu_offload_data *buf,
                                       struct task *t, cudaStream_t *stream,
                                       const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Pack the data. */
  runner_doself_gpu_recurse(r, s, buf, t->ci, /*depth=*/0, /*timer=*/1);

  /* Check to see if this is the last task in the queue. If so, set
   * launch_leftovers to 1 and pack and launch on GPU */
  unsigned int qid = r->qid;
  /* atomic_dec returns previously held value; So subtract 1 from it again */
//  while(lock_trylock(&s->queues[qid].lock) == 0);
  int count =
      atomic_dec(&s->queues[qid].gpu_tasks_left[gpu_task_type_hydro_gradient]) -
      1;
//  if (lock_unlock(&s->queues[qid].lock) != 0) error("Unlocking our queue failed");
  if (count < 1) buf->md.launch_leftovers = 1;

  /* pack the data and run, if enough data has been gathered */
  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);
}

/**
 * @brief Run the hydro force self tasks on GPU
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param buf the buffer to use for offloading
 * @param t the #task
 * @param stream array of cuda streams to use for offloading
 * @param d_a current expansion scale factor
 * @param d_H current Hubble constant
 */
static void runner_doself_gpu_force(const struct runner *r, struct scheduler *s,
                                    struct gpu_offload_data *buf,
                                    struct task *t, cudaStream_t *stream,
                                    const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Collect cell interaction data recursively*/
  runner_doself_gpu_recurse(r, s, buf, t->ci, /*depth=*/0, /*timer=*/1);

  /* Check to see if this is the last task in the queue. If so, set
   * launch_leftovers to 1 and pack and launch on GPU */
  unsigned int qid = r->qid;
  /* atomic_dec returns previously held value; So subtract 1 from it again */
//  while(lock_trylock(&s->queues[qid].lock) == 0);
  int count =
      atomic_dec(&s->queues[qid].gpu_tasks_left[gpu_task_type_hydro_force]) - 1;
//  if (lock_unlock(&s->queues[qid].lock) != 0) error("Unlocking our queue failed");
  if (count < 1) buf->md.launch_leftovers = 1;
  /* pack the data and run, if enough data has been gathered */
  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);

}

/**
 * @brief Top level runner function to solve hydro density pair tasks on GPU.
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param ci first #cell to interact
 * @param cj second #cell to interact
 * @param buf struct holding buffer arrays
 * @param t the current task
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
static void runner_dopair_gpu_density(const struct runner *r,
                                      struct scheduler *s, struct cell *ci,
                                      struct cell *cj,
                                      struct gpu_offload_data *restrict buf,
                                      struct task *t, cudaStream_t *stream,
                                      const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Collect cell interaction data recursively*/
  runner_dopair_gpu_recurse(r, s, buf, ci, cj, /*depth=*/0, /*timer=*/1);

  /* Check to see if this is the last task in the queue. If so, set
   * launch_leftovers to 1 to pack and launch on GPU */
  unsigned int qid = r->qid;
  /* atomic_dec returns previously held value; So subtract 1 from it again */
//  while(lock_trylock(&s->queues[qid].lock) == 0);
  int count =
      atomic_dec(&s->queues[qid].gpu_tasks_left[gpu_task_type_hydro_density]) -
      1;
//  if (lock_unlock(&s->queues[qid].lock) != 0) error("Unlocking our queue failed");
  if (count < 1) buf->md.launch_leftovers = 1;

  /* pack the data and run, if enough data has been gathered */
  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);
}

/**
 * @brief Top level runner function to solve hydro gradient pair tasks on GPU.
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param ci first #cell to interact
 * @param cj second #cell to interact
 * @param buf struct holding buffer arrays
 * @param t the current task
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
static void runner_dopair_gpu_gradient(const struct runner *r,
                                       struct scheduler *s, struct cell *ci,
                                       struct cell *cj,
                                       struct gpu_offload_data *restrict buf,
                                       struct task *t, cudaStream_t *stream,
                                       const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Collect cell interaction data recursively */
  runner_dopair_gpu_recurse(r, s, buf, ci, cj, /*depth=*/0, /*timer=*/1);

  /* Check to see if this is the last task in the queue. If so, set
   * launch_leftovers to 1 to pack and launch on GPU */
  unsigned int qid = r->qid;
  /* atomic_dec returns previously held value; So subtract 1 from it again */
//  while(lock_trylock(&s->queues[qid].lock) == 0);
  int count =
      atomic_dec(&s->queues[qid].gpu_tasks_left[gpu_task_type_hydro_gradient]) -
      1;
//  if (lock_unlock(&s->queues[qid].lock) != 0) error("Unlocking our queue failed");
  if (count < 1) buf->md.launch_leftovers = 1;

  /* pack the data and run, if enough data has been gathered */
  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);
}

/**
 * @brief Top level runner function to solve hydro force pair tasks on GPU.
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param ci first #cell to interact
 * @param cj second #cell to interact
 * @param buf struct holding buffer arrays
 * @param t the current task
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
static void runner_dopair_gpu_force(const struct runner *r, struct scheduler *s,
                                    struct cell *ci, struct cell *cj,
                                    struct gpu_offload_data *restrict buf,
                                    struct task *t, cudaStream_t *stream,
                                    const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Collect cell interaction data recursively*/
  runner_dopair_gpu_recurse(r, s, buf, ci, cj, /*depth=*/0, /*timer=*/1);

  /* Check to see if this is the last task in the queue. If so, set
   * launch_leftovers to 1 to pack and launch on GPU */
  unsigned int qid = r->qid;
  /* atomic_dec returns previously held value; So subtract 1 from it again */
//  while(lock_trylock(&s->queues[qid].lock) == 0);
  int count =
      atomic_dec(&s->queues[qid].gpu_tasks_left[gpu_task_type_hydro_force]) - 1;
//  if (lock_unlock(&s->queues[qid].lock) != 0) error("Unlocking our queue failed");
  if (count < 1) buf->md.launch_leftovers = 1;

  /* pack the data and run, if enough data has been gathered */
  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);
}

#ifdef __cplusplus
}
#endif

#endif /* RUNNER_GPU_PACK_FUNCTIONS_H */
