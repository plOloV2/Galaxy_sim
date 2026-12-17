#ifndef GPU_SYCL_H
#define GPU_SYCL_H

#include <stdint.h>
#include "star_data.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Drop-in equivalent to gpu_openmp(): uploads, runs 1 step, downloads. */
void gpu_sycl(StarData* Galaxy);

/* Preferred for benchmarks/simulations: uploads once, runs `steps` on iGPU, downloads once. */
void gpu_sycl_steps(StarData* Galaxy, uint32_t steps);

/* Frees persistent SYCL queue and USM buffers cleanly before exit. */
void gpu_sycl_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif
