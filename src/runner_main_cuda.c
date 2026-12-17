/*******************************************************************************
 * This file is part of SWIFT.
 * Copyright (c) 2012 Pedro Gonnet (pedro.gonnet@durham.ac.uk)
 *                    Matthieu Schaller (schaller@strw.leidenuniv.nl)
 *               2015 Peter W. Draper (p.w.draper@durham.ac.uk)
 *               2022 Abouzied M. A. Nasar (abouzied.nasar@manchester.ac.uk)
 *               2025 Mladen Ivkovic (mladen.ivkovic@durham.ac.uk)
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

#ifdef WITH_CUDA

#ifdef __cplusplus
extern "C" {
#endif

/* Config parameters. */
#include "../config.h"

/* MPI headers. */
#ifdef WITH_MPI
#include <mpi.h>
#endif

/* Cuda headers */
#ifdef WITH_CUDA

#include <cuda.h>
#include <cuda_runtime.h>

#endif

/* This object's header. */
#include "runner.h"

/* Local headers. */
#include "cuda/cuda_config.h"

/*Needs to be here to see that CUDA_PROFILER has been defined in cuda_config.h*/
#ifdef CUDA_PROFILER
#include <cuda_profiler_api.h>
#endif

#include "cuda/gpu_offload_data.h"
#include "cuda/gpu_utils.h"
#include "engine.h"
#include "feedback.h"
#include "runner_doiact_functions_hydro_gpu.h"
#include "scheduler.h"
#include "space_getsid.h"
#include "timers.h"

/* Import the gravity loop functions. */
#include "runner_doiact_grav.h"

/* Import the density loop functions. */
#define FUNCTION density
#define FUNCTION_TASK_LOOP TASK_LOOP_DENSITY
#include "runner_doiact_hydro.h"
#include "runner_gpu_sort_pack.h"
#include "runner_gpu_sort_transfer.h"
#include "cuda/gpu_sort_cache.h"
#include "runner_doiact_undef.h"

/* Import the gradient loop functions (if required). */
#ifdef EXTRA_HYDRO_LOOP
#define FUNCTION gradient
#define FUNCTION_TASK_LOOP TASK_LOOP_GRADIENT
#include "runner_doiact_hydro.h"
#include "runner_doiact_undef.h"
#endif

/* Import the force loop functions. */
#define FUNCTION force
#define FUNCTION_TASK_LOOP TASK_LOOP_FORCE
#include "runner_doiact_hydro.h"
#include "runner_doiact_undef.h"

/* Import the limiter loop functions. */
#define FUNCTION limiter
#define FUNCTION_TASK_LOOP TASK_LOOP_LIMITER
#include "runner_doiact_limiter.h"
#include "runner_doiact_undef.h"

/* Import the stars density loop functions. */
#define FUNCTION density
#define FUNCTION_TASK_LOOP TASK_LOOP_DENSITY
#include "runner_doiact_stars.h"
#include "runner_doiact_undef.h"

#ifdef EXTRA_STAR_LOOPS

/* Import the stars prepare1 loop functions. */
#define FUNCTION prep1
#define FUNCTION_TASK_LOOP TASK_LOOP_STARS_PREP1
#include "runner_doiact_stars.h"
#include "runner_doiact_undef.h"

/* Import the stars prepare2 loop functions. */
#define FUNCTION prep2
#define FUNCTION_TASK_LOOP TASK_LOOP_STARS_PREP2
#include "runner_doiact_stars.h"
#include "runner_doiact_undef.h"

#endif /* EXTRA_STAR_LOOPS */

/* Import the stars feedback loop functions. */
#define FUNCTION feedback
#define FUNCTION_TASK_LOOP TASK_LOOP_FEEDBACK
#include "runner_doiact_stars.h"
#include "runner_doiact_undef.h"

/* Import the black hole density loop functions. */
#define FUNCTION density
#define FUNCTION_TASK_LOOP TASK_LOOP_DENSITY
#include "runner_doiact_black_holes.h"
#include "runner_doiact_undef.h"

/* Import the black hole feedback loop functions. */
#define FUNCTION swallow
#define FUNCTION_TASK_LOOP TASK_LOOP_SWALLOW
#include "runner_doiact_black_holes.h"
#include "runner_doiact_undef.h"

/* Import the black hole feedback loop functions. */
#define FUNCTION feedback
#define FUNCTION_TASK_LOOP TASK_LOOP_FEEDBACK
#include "runner_doiact_black_holes.h"
#include "runner_doiact_undef.h"

/* Import the sink density loop functions. */
#define FUNCTION density
#define FUNCTION_TASK_LOOP TASK_LOOP_DENSITY
#include "runner_doiact_sinks.h"
#include "runner_doiact_undef.h"

/* Import the sink swallow loop functions. */
#define FUNCTION swallow
#define FUNCTION_TASK_LOOP TASK_LOOP_SWALLOW
#include "runner_doiact_sinks.h"
#include "runner_doiact_undef.h"

/* Import the RT gradient loop functions */
#define FUNCTION rt_gradient
#define FUNCTION_TASK_LOOP TASK_LOOP_RT_GRADIENT
#include "runner_doiact_hydro.h"
#include "runner_doiact_undef.h"

/* Import the RT transport (force) loop functions. */
#define FUNCTION rt_transport
#define FUNCTION_TASK_LOOP TASK_LOOP_RT_TRANSPORT
#include "runner_doiact_hydro.h"
#include "runner_doiact_undef.h"

/**
 * @brief Transfer a complete sorting batch and finish its sort-offload tasks
 *
 * All sort-offload tasks in this runner-private batch are completed only
 * after the synchronous GPU transfer and metadata publication succeed
 * The CPU fallback never places tasks in this batch
 *
 * @param sched SWIFT scheduler
 * @param batch Runner-private CPU sorting batch and pending tasks
 */
static inline void runner_gpu_sort_finish_batch(struct scheduler *sched, struct gpu_sort_pack_batch *batch) {
  if (!batch->nr_tasks) return;
  if (batch->nr_entries && runner_gpu_sort_transfer_batch(batch)) error("Failed to upload complete CPU sorting batch");
  for (size_t i = 0; i < batch->nr_tasks; i++) scheduler_done(sched, batch->tasks[i]);
  gpu_sort_pack_reset(batch);
}

/**
 * @brief The #runner main thread routine.
 *
 * @param data A pointer to this thread's data.
 */
void *runner_main_cuda(void *data) {

  struct runner *r = (struct runner *)data;
  struct engine *e = r->e;
  struct scheduler *sched = &e->sched;

  /* Initialise cuda context for this thread. */
  gpu_init_thread(e, r->cpuid);

  /* Wait here until we have correctly assigned part_buffer_size
   * This ensures that we do not try to allocate GPU memory while other threads
   * are trying to figure out how much memory is available*/
  swift_barrier_wait(&(e->gpu_barrier));

  /* Get estimates for array sizes et al. */
  const struct gpu_global_pack_params gpu_pack_params = e->gpu_pack_params;

  /* Declare and allocate GPU launch control data structures which need to be in
   * scope */
  struct gpu_offload_data gpu_buf_dens;
  struct gpu_offload_data gpu_buf_grad;
  struct gpu_offload_data gpu_buf_forc;

  gpu_data_buffers_init(&gpu_buf_dens, &gpu_pack_params,
                        sizeof(struct gpu_part_send_d),
                        sizeof(struct gpu_part_recv_d));
  gpu_data_buffers_init(&gpu_buf_grad, &gpu_pack_params,
                        sizeof(struct gpu_part_send_g),
                        sizeof(struct gpu_part_recv_g));
  gpu_data_buffers_init(&gpu_buf_forc, &gpu_pack_params,
                        sizeof(struct gpu_part_send_f),
                        sizeof(struct gpu_part_recv_f));

  /* Create streams so that we can off-load different batches of work in
   * different streams and get some con-CURRENCY! Events used to maximise
   * asynchrony further*/
  cudaStream_t stream[gpu_pack_params.n_bundles];

  for (int i = 0; i < gpu_pack_params.n_bundles; i++)
    cudaStreamCreateWithFlags(&stream[i], cudaStreamNonBlocking);

  /* Declare some global variables */
#ifdef CUDA_PROFILER
  int step = 0;
#endif

  /*TODO: Barrier here to ensure we report the correct remaining memory?*/
  swift_barrier_wait(&(e->gpu_barrier));
  /* Tell me how much memory we're using. */
  gpu_print_free_mem(e, r->cpuid);

  /* The shared cache is allocated once after every runner has allocated its
   * density, gradient and force buffers. Keep the sorting pool within a
   * conservative fraction of the remaining device memory */
  if (r->cpuid == 0) {
    size_t free_bytes, total_bytes;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) error("Unable to query GPU sorting cache memory");
    const size_t sort_entries = (free_bytes / 10) / sizeof(struct gpu_sort_entry);
    const size_t sort_records = sort_entries / 16;
    if (gpu_sort_cache_init(sort_entries, sort_records)) error("Unable to initialize shared GPU sorting cache");
  }
  swift_barrier_wait(&(e->gpu_barrier));

  struct gpu_sort_pack_batch sort_pack;
  gpu_sort_pack_init(&sort_pack);

  /* Main loop. */
  while (1) {

    /* Wait at the barrier. */
    engine_barrier(e);

    /* Can we go home yet? */
    if (e->step_props & engine_step_prop_done) break;

    /* Check how many leaf level cells we need to work on.
     * If we have enough, flag that we should offload to GPU
     * Currently we use gpu_buf_dens to hold md->n_active_leaves.
     * Could use any of the other buffers*/
    int offload = 0;
    /*TODO: Could this be what is adding to idle time at the start of each step???*/
    offload = runner_GPU_offload_switch(r, sched, e, &gpu_buf_dens, /*timer off 0, on 1*/1);
    e->gpu_used = offload;

    /* All GPU work from the previous step is complete at this barrier
     * Reset only the shared allocation counters, not the device memory */
    if (r->cpuid == 0) gpu_sort_cache_reset();
    swift_barrier_wait(&(e->gpu_barrier));
    gpu_sort_pack_reset(&sort_pack);
    gpu_data_buffers_init_step(&gpu_buf_dens);
    gpu_data_buffers_init_step(&gpu_buf_grad);
    gpu_data_buffers_init_step(&gpu_buf_forc);

    /* Get some global variables' values for this step */
    const float d_a = e->cosmology->a;
    const float d_H = e->cosmology->H;

    /* Re-set the pointer to the previous task, as there is none. */
    struct task *t = NULL;
    struct task *prev = NULL;

#ifdef CUDA_PROFILER
    if (step == 1) cudaProfilerStart();
    step++;
#endif

    /* Loop while there are tasks... */
    while (1) {

      /* Get qid for bookkeeping of remaining enqueued GPU tasks later. */
      int qid = r->qid;
      /* If there's no old task, try to get a new one. */
      if (t == NULL) {

        /* Continue accumulating work while the scheduler has ready tasks
         * If no task is immediately available, flush pending sorting data
         * before entering the blocking scheduler path */
        TIMER_TIC
        if (offload && sort_pack.nr_tasks) {
          t = scheduler_trygettask(sched, qid, prev);
          if (t == NULL) {
            runner_gpu_sort_finish_batch(sched, &sort_pack);
            t = scheduler_gettask(sched, qid, prev);
          }
        } else t = scheduler_gettask(sched, qid, prev);
        TIMER_TOC(timer_gettask);

        /* Did I get anything? */
        if (t == NULL) break;
      }

      /* Get the cells. */
      struct cell *ci = t->ci;
      struct cell *cj = t->cj;
#ifdef SWIFT_DEBUG_CHECKS
      if (ci == NULL) error("This cannot be");
#endif

#ifdef SWIFT_DEBUG_TASKS
      /* Mark the thread we run on */
      t->rid = r->cpuid;
      /* And recover the pair direction */
      if (t->type == task_type_pair) {
        struct cell *ci_temp = ci;
        struct cell *cj_temp = cj;
        double shift[3];
        t->sid = space_getsid_and_swap_cells(e->s, &ci_temp, &cj_temp, shift);
      } else {
        t->sid = -1;
      }
#endif
      /* We need this for the GPU code so move outside of debug checks */
      /*Check if this is a corner task. If so, mark corner_check as 1*/
      int corner_pair_task = 0;
      /*Mark task as offloaded for when we increment counters and set task markers
       * at the end of the task*/
      int task_offloaded = 0;
      /* And recover the pair direction */
      if (t->type == task_type_pair) {
        struct cell *ci_temp = ci;
        struct cell *cj_temp = cj;
        double shift[3];
        int sid = space_getsid_but_not_swap_cells(e->s, &ci_temp, &cj_temp, shift);
        if(sid == 0 || sid == 2 || sid == 6 || sid == 8)
        	corner_pair_task = 1;
      }
      t->corner_pair_task = corner_pair_task;

#ifdef SWIFT_DEBUG_CHECKS
      /* Check that we haven't scheduled an inactive task */
      t->ti_run = e->ti_current;
      /* Store the task that will be running (for debugging only) */
      r->t = t;
#endif

      const ticks task_beg = getticks();
      /* Different types of tasks... */
      switch (t->type) {

        case task_type_self:
          if (t->subtype == task_subtype_grav)
            runner_doself_recursive_grav(r, ci, 1);
          else if (t->subtype == task_subtype_external_grav)
            runner_do_grav_external(r, ci, 1);
          else if (t->subtype == task_subtype_density) {
#ifndef GPUOFFLOAD_DENSITY
            runner_dosub_self1_density(r, ci, /*below_h_max=*/0, 1);
#endif
          } else if (t->subtype == task_subtype_gpu_density) {
#ifdef GPUOFFLOAD_DENSITY
            /* Do we have enough active tasks worth running on the GPU? */
            if(offload){
              runner_doself_gpu_density(r, sched, &gpu_buf_dens, t, stream, d_a,
                                        d_H);
              task_offloaded = 1;
            }else{
              runner_dosub_self1_density(r, ci, /*below_h_max=*/0, 0);
              int count = atomic_dec(&sched->queues[qid].gpu_tasks_left[gpu_task_type_hydro_density]) -
                1;
              if (count < 1) gpu_buf_dens.md.launch_leftovers = 1;
            }
#endif
          } else if (t->subtype == task_subtype_gpu_gradient) {
#ifdef GPUOFFLOAD_GRADIENT
            if(offload){
              runner_doself_gpu_gradient(r, sched, &gpu_buf_grad, t, stream, d_a,
                  d_H);
              task_offloaded = 1;
            }else{
#ifdef EXTRA_HYDRO_LOOP_TYPE2
              runner_dosub_self2_gradient(r, ci, /*below_h_max=*/0, 0);
#else
              runner_dosub_self1_gradient(r, ci, /*below_h_max=*/0, 0);
#endif
              int count = atomic_dec(&sched->queues[qid].gpu_tasks_left[gpu_task_type_hydro_gradient]) -
                  1;
              if (count < 1) gpu_buf_grad.md.launch_leftovers = 1;
            }
#endif
          } else if (t->subtype == task_subtype_gpu_force) {
#ifdef GPUOFFLOAD_FORCE
            if(offload){
              runner_doself_gpu_force(r, sched, &gpu_buf_forc, t, stream, d_a,
                  d_H);
              task_offloaded = 1;
            }else{
              runner_dosub_self2_force(r, ci, /*below_h_max=*/0, 0);
              int count = atomic_dec(&sched->queues[qid].gpu_tasks_left[gpu_task_type_hydro_force]) -
                  1;
              if (count < 1) gpu_buf_forc.md.launch_leftovers = 1;
            }
#endif
          }
#ifdef EXTRA_HYDRO_LOOP
          else if (t->subtype == task_subtype_gradient) {
#ifndef GPUOFFLOAD_GRADIENT
#ifdef EXTRA_HYDRO_LOOP_TYPE2
            runner_dosub_self2_gradient(r, ci, /*below_h_max=*/0, 1);
#else
            runner_dosub_self1_gradient(r, ci, /*below_h_max=*/0, 1);
#endif
#endif
          }
#endif
          else if (t->subtype == task_subtype_force) {
#ifndef GPUOFFLOAD_FORCE
            runner_dosub_self2_force(r, ci, /*below_h_max=*/0, 1);
#endif
          } else if (t->subtype == task_subtype_limiter)
            runner_dosub_self1_limiter(r, ci, /*below_h_max=*/0, 1);
          else if (t->subtype == task_subtype_stars_density)
            runner_dosub_self_stars_density(r, ci, /*below_h_max=*/0, 1);
#ifdef EXTRA_STAR_LOOPS
          else if (t->subtype == task_subtype_stars_prep1)
            runner_dosub_self_stars_prep1(r, ci, /*below_h_max=*/0, 1);
          else if (t->subtype == task_subtype_stars_prep2)
            runner_dosub_self_stars_prep2(r, ci, /*below_h_max=*/0, 1);
#endif
          else if (t->subtype == task_subtype_stars_feedback)
            runner_dosub_self_stars_feedback(r, ci, /*below_h_max=*/0, 1);
          else if (t->subtype == task_subtype_bh_density)
            runner_dosub_self_bh_density(r, ci, 1);
          else if (t->subtype == task_subtype_bh_swallow)
            runner_dosub_self_bh_swallow(r, ci, 1);
          else if (t->subtype == task_subtype_do_gas_swallow)
            runner_do_gas_swallow_self(r, ci, 1);
          else if (t->subtype == task_subtype_do_bh_swallow)
            runner_do_bh_swallow_self(r, ci, 1);
          else if (t->subtype == task_subtype_bh_feedback)
            runner_dosub_self_bh_feedback(r, ci, 1);
          else if (t->subtype == task_subtype_rt_gradient)
            runner_dosub_self1_rt_gradient(r, ci, /*below_h_max=*/0, 1);
          else if (t->subtype == task_subtype_rt_transport)
            runner_dosub_self2_rt_transport(r, ci, /*below_h_max=*/0, 1);
          else if (t->subtype == task_subtype_sink_density)
            runner_dosub_self_sinks_density(r, ci, 1);
          else if (t->subtype == task_subtype_sink_swallow)
            runner_dosub_self_sinks_swallow(r, ci, 1);
          else if (t->subtype == task_subtype_sink_do_gas_swallow)
            runner_do_sinks_gas_swallow_self(r, ci, 1);
          else if (t->subtype == task_subtype_sink_do_sink_swallow)
            runner_do_sinks_sink_swallow_self(r, ci, 1);
          else
            error("Unknown/invalid task subtype (%s/%s).",
                  taskID_names[t->type], subtaskID_names[t->subtype]);
          break;

        case task_type_pair:
          if (t->subtype == task_subtype_grav)
            runner_dopair_recursive_grav(r, ci, cj, 1);
          else if (t->subtype == task_subtype_density) {
#ifndef GPUOFFLOAD_DENSITY
            runner_dosub_pair1_density(r, ci, cj, /*below_h_max=*/0, 1);
#endif
          }
          /* GPU WORK */
          else if (t->subtype == task_subtype_gpu_density) {
#ifdef GPUOFFLOAD_DENSITY
            if (offload) {
              /* Non-corner tasks always use the GPU.
               * A corner task may use the CPU only if we can atomically reserve it
               * without consuming the final GPU task assigned to this queue. */
              const int run_on_cpu = corner_pair_task &&
                  runner_reserve_gpu_task_for_cpu(&sched->queues[qid].gpu_tasks_left[gpu_task_type_hydro_density]);

              if (!run_on_cpu) {
                runner_dopair_gpu_density(r, sched, ci, cj, &gpu_buf_dens, t, stream, d_a, d_H);
                task_offloaded = 1;
              } else {
                /* The GPU-task counter was already decremented by
                 * runner_reserve_gpu_task_for_cpu(). */
                runner_dosub_pair1_density(r, ci, cj, /*below_h_max=*/0, 0);
              }

            } else {
              runner_dosub_pair1_density(r, ci, cj, /*below_h_max=*/0, 0);
              const int count = atomic_dec(&sched->queues[qid].gpu_tasks_left[gpu_task_type_hydro_density]) - 1;

            #ifdef SWIFT_DEBUG_CHECKS
              if (count < 0)
                error("Negative density GPU-task counter for queue %d: %d",
                      qid, count);
            #endif

              if (count < 1) gpu_buf_dens.md.launch_leftovers = 1;
            }
#endif
          } else if (t->subtype == task_subtype_gpu_gradient) {
#ifdef GPUOFFLOAD_GRADIENT
            if (offload) {

              const int run_on_cpu = corner_pair_task &&
                  runner_reserve_gpu_task_for_cpu(&sched->queues[qid].gpu_tasks_left[gpu_task_type_hydro_gradient]);
              if (!run_on_cpu) {
                runner_dopair_gpu_gradient(r, sched, ci, cj, &gpu_buf_grad, t, stream, d_a, d_H);
                task_offloaded = 1;
              } else {
                /* The GPU-task counter was already decremented by
                 * runner_reserve_gpu_task_for_cpu().*/
#ifdef EXTRA_HYDRO_LOOP_TYPE2
                runner_dosub_pair2_gradient(r, ci, cj, /*below_h_max=*/0, 0);
#else
                runner_dosub_pair1_gradient(r, ci, cj, /*below_h_max=*/0, 0);
#endif
              }

            } else {

#ifdef EXTRA_HYDRO_LOOP_TYPE2
              runner_dosub_pair2_gradient(r, ci, cj, /*below_h_max=*/0, 0);
#else
              runner_dosub_pair1_gradient(r, ci, cj, /*below_h_max=*/0, 0);
#endif

              const int count = atomic_dec(&sched->queues[qid].gpu_tasks_left[gpu_task_type_hydro_gradient]) - 1;
#ifdef SWIFT_DEBUG_CHECKS
              if (count < 0)
                error("Negative gradient GPU-task counter for queue %d: %d",
                      qid, count);
#endif
              if (count < 1) gpu_buf_grad.md.launch_leftovers = 1;
            }
#endif
          } else if (t->subtype == task_subtype_gpu_force) {
#ifdef GPUOFFLOAD_FORCE
            if (offload) {

              const int run_on_cpu = corner_pair_task && runner_reserve_gpu_task_for_cpu(&sched->queues[qid].gpu_tasks_left[gpu_task_type_hydro_force]);
              if (!run_on_cpu) {

                runner_dopair_gpu_force(r, sched, ci, cj, &gpu_buf_forc, t, stream, d_a, d_H);
                task_offloaded = 1;
              } else {
                /* The GPU-task counter was already decremented by
                 * runner_reserve_gpu_task_for_cpu().*/
                runner_dosub_pair2_force(r, ci, cj, /*below_h_max=*/0, 0);
              }
            } else {

              runner_dosub_pair2_force(r, ci, cj, /*below_h_max=*/0, 0);
              const int count = atomic_dec(&sched->queues[qid].gpu_tasks_left[gpu_task_type_hydro_force]) - 1;
            #ifdef SWIFT_DEBUG_CHECKS
              if (count < 0)
                error("Negative force GPU-task counter for queue %d: %d",
                      qid, count);
            #endif
              if (count < 1) gpu_buf_forc.md.launch_leftovers = 1;
            }
#endif
          }

#ifdef EXTRA_HYDRO_LOOP
          else if (t->subtype == task_subtype_gradient) {
#ifndef GPUOFFLOAD_GRADIENT
#ifdef EXTRA_HYDRO_LOOP_TYPE2
            runner_dosub_pair2_gradient(r, ci, cj, /*below_h_max=*/0, 1);
#else
            runner_dosub_pair1_gradient(r, ci, cj, /*below_h_max=*/0, 1);
#endif  // EXTRA_HYDRO_LOOP_TYPE2
#endif  // GPUOFFLOAD_GRADIENT
          }
#endif  // EXTRA_HYDRO_LOOP
          else if (t->subtype == task_subtype_force) {
#ifndef GPUOFFLOAD_FORCE
            runner_dosub_pair2_force(r, ci, cj, /*below_h_max=*/0, 1);
#endif  // GPUOFFLOAD_FORCE
          } else if (t->subtype == task_subtype_limiter)
            runner_dosub_pair1_limiter(r, ci, cj, /*below_h_max=*/0, 1);
          else if (t->subtype == task_subtype_stars_density)
            runner_dosub_pair_stars_density(r, ci, cj, /*below_h_max=*/0, 1);
#ifdef EXTRA_STAR_LOOPS
          else if (t->subtype == task_subtype_stars_prep1)
            runner_dosub_pair_stars_prep1(r, ci, cj, /*below_h_max=*/0, 1);
          else if (t->subtype == task_subtype_stars_prep2)
            runner_dosub_pair_stars_prep2(r, ci, cj, /*below_h_max=*/0, 1);
#endif
          else if (t->subtype == task_subtype_stars_feedback)
            runner_dosub_pair_stars_feedback(r, ci, cj, /*below_h_max=*/0, 1);
          else if (t->subtype == task_subtype_bh_density)
            runner_dosub_pair_bh_density(r, ci, cj, 1);
          else if (t->subtype == task_subtype_bh_swallow)
            runner_dosub_pair_bh_swallow(r, ci, cj, 1);
          else if (t->subtype == task_subtype_do_gas_swallow)
            runner_do_gas_swallow_pair(r, ci, cj, 1);
          else if (t->subtype == task_subtype_do_bh_swallow)
            runner_do_bh_swallow_pair(r, ci, cj, 1);
          else if (t->subtype == task_subtype_bh_feedback)
            runner_dosub_pair_bh_feedback(r, ci, cj, 1);
          else if (t->subtype == task_subtype_rt_gradient)
            runner_dosub_pair1_rt_gradient(r, ci, cj, /*below_h_max=*/0, 1);
          else if (t->subtype == task_subtype_rt_transport)
            runner_dosub_pair2_rt_transport(r, ci, cj, /*below_h_max=*/0, 1);
          else if (t->subtype == task_subtype_sink_density)
            runner_dosub_pair_sinks_density(r, ci, cj, 1);
          else if (t->subtype == task_subtype_sink_swallow)
            runner_dosub_pair_sinks_swallow(r, ci, cj, 1);
          else if (t->subtype == task_subtype_sink_do_gas_swallow)
            runner_do_sinks_gas_swallow_pair(r, ci, cj, 1);
          else if (t->subtype == task_subtype_sink_do_sink_swallow)
            runner_do_sinks_sink_swallow_pair(r, ci, cj, 1);
          else
            error("Unknown/invalid task subtype (%s/%s).",
                  taskID_names[t->type], subtaskID_names[t->subtype]);
          break;

        case task_type_sort_offload: {
          /* Pack the complete super-cell before making its task eligible for
           * completion. The counter counts tasks yet to be processed, not
           * transfers or outstanding scheduler dependencies */
          if (offload) {
            if (gpu_sort_pack_cell(&sort_pack, ci)) error("Failed to pack CPU hydro sorting data");
            if (gpu_sort_pack_add_task(&sort_pack, t)) error("Failed to retain sort-offload task");
          }

          /* queue_stealtask transfers ownership of this counter to qid
           * Decrement even for the CPU fallback so it cannot remain stale */
          const int remaining = atomic_dec(&sched->queues[qid].gpu_tasks_left[gpu_task_type_sort_offload]) - 1;
          if (remaining < 0) error("Negative sort-offload task counter");
          if (offload && (sort_pack.leaf_count >= (size_t)gpu_pack_params.pack_size || remaining == 0)) runner_gpu_sort_finish_batch(sched, &sort_pack);
          break;
        }
        case task_type_sort:
          /* Cleanup only if any of the indices went stale. */
          runner_do_hydro_sort(
              r, ci, t->flags,
              ci->hydro.dx_max_sort_old > space_maxreldx * ci->dmin,
              /*lock=*/0, cell_get_flag(ci, cell_flag_rt_requests_sort),
              /*clock=*/1);
          /* Reset the sort flags as our work here is done. */
          t->flags = 0;
          break;
        case task_type_rt_sort:
          /* Cleanup only if any of the indices went stale.
           * NOTE: we check whether we reset the sort flags when the
           * recv tasks are running. Cells without an RT recv task
           * don't have rt_sort tasks. */
          runner_do_hydro_sort(
              r, ci, t->flags,
              ci->hydro.dx_max_sort_old > space_maxreldx * ci->dmin,
              /*lock=*/0, /*rt_requests_sort=*/1, /*clock=*/1);
          /* Reset the sort flags as our work here is done. */
          t->flags = 0;
          break;
        case task_type_stars_sort:
          /* Cleanup only if any of the indices went stale. */
          runner_do_stars_sort(
              r, ci, t->flags,
              ci->stars.dx_max_sort_old > space_maxreldx * ci->dmin, 1);
          /* Reset the sort flags as our work here is done. */
          t->flags = 0;
          break;
        case task_type_init_grav:
          runner_do_init_grav(r, ci, 1);
          break;
        case task_type_ghost:
          runner_do_ghost(r, ci, 1);
          break;
#ifdef EXTRA_HYDRO_LOOP
        case task_type_extra_ghost:
          runner_do_extra_ghost(r, ci, 1);
          break;
#endif
        case task_type_stars_ghost:
          runner_do_stars_ghost(r, ci, 1);
          break;
        case task_type_bh_density_ghost:
          runner_do_black_holes_density_ghost(r, ci, 1);
          break;
        case task_type_bh_swallow_ghost3:
          runner_do_black_holes_swallow_ghost(r, ci, 1);
          break;
        case task_type_sink_density_ghost:
          runner_do_sinks_density_ghost(r, ci, 1);
          break;
        case task_type_drift_part:
          runner_do_drift_part(r, ci, 1);
          break;
        case task_type_drift_spart:
          runner_do_drift_spart(r, ci, 1);
          break;
        case task_type_drift_sink:
          runner_do_drift_sink(r, ci, 1);
          break;
        case task_type_drift_bpart:
          runner_do_drift_bpart(r, ci, 1);
          break;
        case task_type_drift_gpart:
          runner_do_drift_gpart(r, ci, 1);
          break;
        case task_type_kick1:
          runner_do_kick1(r, ci, 1);
          break;
        case task_type_kick2:
          runner_do_kick2(r, ci, 1);
          break;
        case task_type_end_hydro_force:
          runner_do_end_hydro_force(r, ci, 1);
          break;
        case task_type_end_grav_force:
          runner_do_end_grav_force(r, ci, 1);
          break;
        case task_type_csds:
          runner_do_csds(r, ci, 1);
          break;
        case task_type_timestep:
          runner_do_timestep(r, ci, 1);
          break;
        case task_type_timestep_limiter:
          runner_do_limiter(r, ci, 0, 1);
          break;
        case task_type_timestep_sync:
          runner_do_sync(r, ci, 0, 1);
          break;
        case task_type_collect:
          runner_do_timestep_collect(r, ci, 1);
          break;
        case task_type_rt_collect_times:
          runner_do_collect_rt_times(r, ci, 1);
          break;
#ifdef WITH_MPI
        case task_type_send:
          if (t->subtype == task_subtype_tend) {
            free(t->buff);
          } else if (t->subtype == task_subtype_sf_counts) {
            free(t->buff);
          } else if (t->subtype == task_subtype_grav_counts) {
            free(t->buff);
          } else if (t->subtype == task_subtype_part_swallow) {
            free(t->buff);
          } else if (t->subtype == task_subtype_bpart_merger) {
            free(t->buff);
          } else if (t->subtype == task_subtype_limiter) {
            free(t->buff);
          } else if (t->subtype == task_subtype_gpart) {
            free(t->buff);
          } else if (t->subtype == task_subtype_fof) {
            free(t->buff);
          }
          break;
        case task_type_recv:
          if (t->subtype == task_subtype_tend) {
            cell_unpack_end_step(ci, (struct pcell_step *)t->buff);
            free(t->buff);
          } else if (t->subtype == task_subtype_sf_counts) {
            cell_unpack_sf_counts(ci, (struct pcell_sf_stars *)t->buff);
            cell_clear_stars_sort_flags(ci, /*clear_unused_flags=*/0);
            free(t->buff);
          } else if (t->subtype == task_subtype_grav_counts) {
            cell_unpack_grav_counts(ci, (struct pcell_sf_grav *)t->buff);
            free(t->buff);
          } else if (t->subtype == task_subtype_xv) {
            runner_do_recv_part(r, ci, 1, 1);
          } else if (t->subtype == task_subtype_rho) {
            runner_do_recv_part(r, ci, 0, 1);
          } else if (t->subtype == task_subtype_gradient) {
            runner_do_recv_part(r, ci, 0, 1);
          } else if (t->subtype == task_subtype_rt_gradient) {
            runner_do_recv_part(r, ci, 2, 1);
          } else if (t->subtype == task_subtype_rt_transport) {
            runner_do_recv_part(r, ci, -1, 1);
          } else if (t->subtype == task_subtype_part_swallow) {
            cell_unpack_part_swallow(ci,
                                     (struct black_holes_part_data *)t->buff);
            free(t->buff);
          } else if (t->subtype == task_subtype_bpart_merger) {
            cell_unpack_bpart_swallow(ci,
                                      (struct black_holes_bpart_data *)t->buff);
            free(t->buff);
          } else if (t->subtype == task_subtype_limiter) {
            /* Nothing to do here. Unpacking done in a separate task */
          } else if (t->subtype == task_subtype_gpart) {
            runner_do_recv_gpart(r, ci, 1);
          } else if (t->subtype == task_subtype_fof) {
            /* Nothing to do here. */
          } else if (t->subtype == task_subtype_spart_density) {
            runner_do_recv_spart(r, ci, 1, 1);
          } else if (t->subtype == task_subtype_part_prep1) {
            runner_do_recv_part(r, ci, 0, 1);
          } else if (t->subtype == task_subtype_spart_prep2) {
            runner_do_recv_spart(r, ci, 0, 1);
          } else if (t->subtype == task_subtype_bpart_rho) {
            runner_do_recv_bpart(r, ci, 1, 1);
          } else if (t->subtype == task_subtype_bpart_feedback) {
            runner_do_recv_bpart(r, ci, 0, 1);
          } else {
            error("Unknown/invalid task subtype (%d).", t->subtype);
          }
          break;

        case task_type_pack:
          if (t->subtype == task_subtype_limiter) {
            runner_do_pack_limiter(r, ci, &t->buff, 1);
            task_get_unique_dependent(t)->buff = t->buff;
          } else if (t->subtype == task_subtype_gpart) {
            runner_do_pack_gpart(r, ci, &t->buff, 1);
            task_get_unique_dependent(t)->buff = t->buff;
          } else if (t->subtype == task_subtype_fof) {
            runner_do_pack_fof(r, ci, &t->buff, 1);
            task_get_unique_dependent(t)->buff = t->buff;
          } else {
            error("Unknown/invalid task subtype (%d).", t->subtype);
          }
          break;
        case task_type_unpack:
          if (t->subtype == task_subtype_limiter) {
            runner_do_unpack_limiter(r, ci, t->buff, 1);
          } else {
            error("Unknown/invalid task subtype (%d).", t->subtype);
          }
          break;
#endif
        case task_type_grav_down:
          runner_do_grav_down(r, t->ci, 1);
          break;
        case task_type_grav_long_range:
          runner_do_grav_long_range(r, t->ci, 1);
          break;
        case task_type_grav_mm:
          runner_dopair_grav_mm_progenies(r, t->flags, t->ci, t->cj);
          break;
        case task_type_cooling:
          runner_do_cooling(r, t->ci, 1);
          break;
        case task_type_star_formation:
          runner_do_star_formation(r, t->ci, 1);
          break;
        case task_type_star_formation_sink:
          runner_do_star_formation_sink(r, t->ci, 1);
          break;
        case task_type_stars_resort:
          runner_do_stars_resort(r, t->ci, 1);
          break;
        case task_type_sink_formation:
          runner_do_sink_formation(r, t->ci);
          break;
        case task_type_fof_self:
          runner_do_fof_search_self(r, t->ci, 1);
          break;
        case task_type_fof_pair:
          runner_do_fof_search_pair(r, t->ci, t->cj, 1);
          break;
        case task_type_fof_attach_self:
          runner_do_fof_attach_self(r, t->ci, 1);
          break;
        case task_type_fof_attach_pair:
          runner_do_fof_attach_pair(r, t->ci, t->cj, 1);
          break;
        case task_type_neutrino_weight:
          runner_do_neutrino_weighting(r, ci, 1);
          break;
        case task_type_rt_ghost1:
          runner_do_rt_ghost1(r, t->ci, 1);
          break;
        case task_type_rt_ghost2:
          runner_do_rt_ghost2(r, t->ci, 1);
          break;
        case task_type_rt_tchem:
          runner_do_rt_tchem(r, t->ci, 1);
          break;
        case task_type_rt_advance_cell_time:
          runner_do_rt_advance_cell_time(r, t->ci, 1);
          break;
        default:
          error("Unknown/invalid task type (%d).", t->type);
      }
      r->active_time += (getticks() - task_beg);

/* Mark that we have run this task on these cells */
#ifdef SWIFT_DEBUG_CHECKS
      if (ci != NULL) {
        ci->tasks_executed[t->type]++;
        ci->subtasks_executed[t->subtype]++;
      }
      if (cj != NULL) {
        cj->tasks_executed[t->type]++;
        cj->subtasks_executed[t->subtype]++;
      }

      /* This runner is not doing a task anymore */
      r->t = NULL;
#endif

      /* We're done with this task, see if we get a next one. */
      prev = t;
      if (t->subtype == task_subtype_gpu_density) {
#ifdef GPUOFFLOAD_DENSITY
        if(task_offloaded){
          /* Don't enqueue dependencies yet. Just signal the runners */
          t->skip = 1;
          t->toc = getticks();
          t->total_ticks += t->toc - t->tic;
          t = NULL;
        }
        else
          t = scheduler_done(sched, t);
#else
        t = scheduler_done(sched, t);
#endif
      } else if (t->subtype == task_subtype_gpu_gradient) {
#ifdef GPUOFFLOAD_GRADIENT
        if(task_offloaded){
          /* Don't enqueue dependencies yet. Just signal the runners */
          t->skip = 1;
          t->toc = getticks();
          t->total_ticks += t->toc - t->tic;
          t = NULL;
        }
        else
          t = scheduler_done(sched, t);
#else
        t = scheduler_done(sched, t);
#endif
      } else if (t->subtype == task_subtype_gpu_force) {
#ifdef GPUOFFLOAD_FORCE
        if(task_offloaded){
          /* Don't enqueue dependencies yet. Just signal the runners */
          t->skip = 1;
          t->toc = getticks();
          t->total_ticks += t->toc - t->tic;
          t = NULL;
        }
        else
          t = scheduler_done(sched, t);
#else
        t = scheduler_done(sched, t);
#endif
      } else if (t->type == task_type_sort_offload && offload) {
        /* Completion is deferred until the whole sorting batch is resident */
        t = NULL;
      } else {
        t = scheduler_done(sched, t);
      }
    } /* Loop while there are tasks */

    /* Flush the final incomplete batch before the next simulation step */
    if (offload && sort_pack.nr_tasks) runner_gpu_sort_finish_batch(sched, &sort_pack);
#ifdef CUDA_PROFILER
    if (step == 4) cudaProfilerStop();
#endif
  } /* main loop. */

  swift_barrier_wait(&(e->gpu_barrier));
  if (r->cpuid == 0) gpu_sort_cache_destroy();
  swift_barrier_wait(&(e->gpu_barrier));

  /* Release the bytes back into the wilderness */
  gpu_sort_pack_free(&sort_pack);
  gpu_data_buffers_free(&gpu_buf_dens);
  gpu_data_buffers_free(&gpu_buf_grad);
  gpu_data_buffers_free(&gpu_buf_forc);

  for (int i = 0; i < gpu_pack_params.n_bundles; i++)
    cudaStreamDestroy(stream[i]);
  /* Be kind, rewind. */
  return NULL;
}

ticks runner_get_active_time(const struct runner *restrict r) {
  return r->active_time;
}

void runner_reset_active_time(struct runner *restrict r) { r->active_time = 0; }

#ifdef __cplusplus
}
#endif

#endif  // WITH_CUDA
