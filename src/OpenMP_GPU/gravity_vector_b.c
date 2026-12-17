#include "backend.h"
#include "star_data.h"
#include "const.h"
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define UNROL_INNER 8

#pragma omp declare target
static inline void g_force_vec_gpu(
    _Float32 x1, _Float32 x2,
    _Float32 y1, _Float32 y2,
    _Float32 z1, _Float32 z2,
    _Float32 m1, _Float32 m2,
    _Float32* f_vec_x, _Float32* f_vec_y, _Float32* f_vec_z)
{
    _Float32 dx = x2 - x1;
    _Float32 dy = y2 - y1;
    _Float32 dz = z2 - z1;

    _Float32 r  = sqrtf(dx*dx + dy*dy + dz*dz + DIST_BARIER);
    _Float32 nr = 1.0f / r;
    _Float32 g  = G_const * m1 * m2 * nr * nr * nr;

    *f_vec_x += dx * g;
    *f_vec_y += dy * g;
    *f_vec_z += dz * g;
}
#pragma omp end declare target

typedef struct {
    _Float32* d[NUM_TABLES];
    size_t    capacity;
    uint32_t  active_n;
    int       dev;
} OmpGpuContext;

static OmpGpuContext g_omp_ctx = {.capacity = 0, .active_n = 0, .dev = -1};

void gpu_openmp_cleanup(void) {
    if (g_omp_ctx.capacity == 0) return;

    for (size_t k = 0; k < NUM_TABLES; k++) {
        if (g_omp_ctx.d[k] != nullptr) {
            omp_target_free(g_omp_ctx.d[k], g_omp_ctx.dev);
            g_omp_ctx.d[k] = nullptr;
        }
    }
    g_omp_ctx.capacity = 0;
    g_omp_ctx.active_n = 0;
}

void gpu_openmp_prepare(const StarData* Galaxy) {
    if (Galaxy == nullptr || Galaxy->N_stars < 2) return;

    const uint32_t N = Galaxy->N_stars;
    const size_t bytes = (size_t)N * sizeof(_Float32);
    const int dev  = omp_get_default_device();
    const int host = omp_get_initial_device();

    if (N > g_omp_ctx.capacity || g_omp_ctx.dev != dev) {
        gpu_openmp_cleanup();
        g_omp_ctx.dev = dev;
        for (size_t k = 0; k < NUM_TABLES; k++) {
            g_omp_ctx.d[k] = (_Float32*)omp_target_alloc(bytes, dev);
            if (g_omp_ctx.d[k] == nullptr) {
                fprintf(stderr, "ERROR: omp_target_alloc failed for table %zu.\n", k);
                gpu_openmp_cleanup();
                exit(EXIT_FAILURE);
            }
        }
        g_omp_ctx.capacity = N;
    }

    _Float32* src[NUM_TABLES] = {
        Galaxy->pos_x, Galaxy->pos_y, Galaxy->pos_z,
        Galaxy->v_x,   Galaxy->v_y,   Galaxy->v_z,
        Galaxy->mass
    };

    for (size_t k = 0; k < NUM_TABLES; k++) {
        omp_target_memcpy(g_omp_ctx.d[k], src[k], bytes, 0, 0, dev, host);
    }
    g_omp_ctx.active_n = N;
}

void gpu_openmp_step(StarData* Galaxy) {
    (void)Galaxy;
    const uint32_t N = g_omp_ctx.active_n;
    if (N < 2) return;

    _Float32* pos_x = g_omp_ctx.d[0];
    _Float32* pos_y = g_omp_ctx.d[1];
    _Float32* pos_z = g_omp_ctx.d[2];
    _Float32* v_x   = g_omp_ctx.d[3];
    _Float32* v_y   = g_omp_ctx.d[4];
    _Float32* v_z   = g_omp_ctx.d[5];
    _Float32* mass  = g_omp_ctx.d[6];

    #pragma omp target teams distribute parallel for \
        is_device_ptr(pos_x, pos_y, pos_z, v_x, v_y, v_z, mass)
    for (uint32_t i = 0; i < N; i++) {
        _Float32 local_fx = 0.0f;
        _Float32 local_fy = 0.0f;
        _Float32 local_fz = 0.0f;

        #pragma omp unroll partial(UNROL_INNER)
        for (uint32_t j = 0; j < N; j++) {
            g_force_vec_gpu(
                pos_x[i], pos_x[j],
                pos_y[i], pos_y[j],
                pos_z[i], pos_z[j],
                mass[i],  mass[j],
                &local_fx, &local_fy, &local_fz
            );
        }

        _Float32 mass_over = 1.0f / mass[i];
        v_x[i] += local_fx * mass_over;
        v_y[i] += local_fy * mass_over;
        v_z[i] += local_fz * mass_over;
    }

    #pragma omp target teams distribute parallel for \
        is_device_ptr(pos_x, pos_y, pos_z, v_x, v_y, v_z)
    for (uint32_t i = 0; i < N; i++) {
        pos_x[i] += v_x[i];
        pos_y[i] += v_y[i];
        pos_z[i] += v_z[i];
    }
}

void gpu_openmp_sync_to_host(StarData* Galaxy) {
    if (Galaxy == nullptr || g_omp_ctx.active_n < 2) return;

    const size_t bytes = (size_t)g_omp_ctx.active_n * sizeof(_Float32);
    const int dev  = g_omp_ctx.dev;
    const int host = omp_get_initial_device();

    _Float32* dst[6] = {
        Galaxy->pos_x, Galaxy->pos_y, Galaxy->pos_z,
        Galaxy->v_x,   Galaxy->v_y,   Galaxy->v_z
    };

    for (size_t k = 0; k < 6; k++) {
        omp_target_memcpy(dst[k], g_omp_ctx.d[k], bytes, 0, 0, host, dev);
    }
}
