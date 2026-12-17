#ifndef BACKEND_H
#define BACKEND_H

#include "star_data.h"

#ifdef __cplusplus
extern "C" {
#endif

void multi_core_basic(StarData* Galaxy);
void single_core_basic(StarData* Galaxy);

void multi_core_naive(StarData* Galaxy);
void single_core_naive(StarData* Galaxy);

void multi_core_simd(StarData* Galaxy);
void single_core_simd(StarData* Galaxy);

#ifdef OPENMP_GPU
void gpu_openmp_prepare(const StarData* Galaxy);
void gpu_openmp_step(StarData* Galaxy);
void gpu_openmp_sync_to_host(StarData* Galaxy);
void gpu_openmp_cleanup(void);
#endif

#ifdef SYCL_GPU
void gpu_sycl_prepare(const StarData* Galaxy);
void gpu_sycl_step(StarData* Galaxy);
void gpu_sycl_sync_to_host(StarData* Galaxy);
void gpu_sycl_cleanup(void);
#endif

#ifdef CUDA_GPU
void gpu_cuda_prepare(const StarData* Galaxy);
void gpu_cuda_step(StarData* Galaxy);
void gpu_cuda_sync_to_host(StarData* Galaxy);
void gpu_cuda_cleanup(void);
#endif

#ifdef __cplusplus
}
#endif

#endif
