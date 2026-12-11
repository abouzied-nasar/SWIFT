#ifndef CUDA_GPU_TARGET_PRUNING_STRUCTS_H
#define CUDA_GPU_TARGET_PRUNING_STRUCTS_H

/* Conservative interaction reaches for one leaf pair */
struct gpu_target_pruning_reach {
  float ci_reach;
  float cj_reach;
};

#endif
