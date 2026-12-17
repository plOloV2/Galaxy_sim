#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

/*
 * Compatibility guard in case icpx in C++ mode does not expose C23 _Float32
 * when parsing star_data.h. Both map to IEEE-754 binary32.
 */
#if defined(__cplusplus) && !defined(__FLT32_MAX__)
using _Float32 = float;
#endif

#include "backend.h"
extern "C" {
#include "const.h"
}

static_assert(sizeof(_Float32) == sizeof(float), "_Float32 must match IEEE-754 float");

namespace {

constexpr size_t TILE_SIZE = 256;
constexpr size_t SUB_GROUP_SIZE = 16;

class NBodyForceKernel;
class NBodyIntegrateKernel;

/* Prefer the Intel integrated GPU (vendor 0x8086 + unified memory) on hybrid laptops. */
int select_intel_igpu(const sycl::device& dev) {
    if (!dev.is_gpu()) {
        return -1;
    }
    const auto vendor_id = dev.get_info<sycl::info::device::vendor_id>();
    const bool unified   = dev.has(sycl::aspect::usm_host_allocations) &&
                           dev.get_info<sycl::info::device::host_unified_memory>();

    if (vendor_id == 0x8086 && unified) return 1000; /* Core Ultra 155H Arc iGPU */
    if (vendor_id == 0x8086)            return 500;  /* Other Intel GPU */
    return 100;                                      /* Fallback GPU */
}

struct SyclNBodyContext {
    sycl::queue q;
    size_t capacity = 0;
    size_t active_n = 0;

    float* pos_x = nullptr;
    float* pos_y = nullptr;
    float* pos_z = nullptr;
    float* v_x   = nullptr;
    float* v_y   = nullptr;
    float* v_z   = nullptr;
    float* mass  = nullptr;

    SyclNBodyContext()
        : q(select_intel_igpu, sycl::property::queue::in_order{}) {}

    ~SyclNBodyContext() {
        release_buffers();
    }

    void release_buffers() {
        auto free_ptr = [&](float*& p) {
            if (p != nullptr) {
                sycl::free(p, q);
                p = nullptr;
            }
        };
        free_ptr(pos_x);
        free_ptr(pos_y);
        free_ptr(pos_z);
        free_ptr(v_x);
        free_ptr(v_y);
        free_ptr(v_z);
        free_ptr(mass);
        capacity = 0;
        active_n = 0;
    }

    void ensure_capacity(size_t n) {
        if (n <= capacity) return;

        release_buffers();
        pos_x = sycl::malloc_device<float>(n, q);
        pos_y = sycl::malloc_device<float>(n, q);
        pos_z = sycl::malloc_device<float>(n, q);
        v_x   = sycl::malloc_device<float>(n, q);
        v_y   = sycl::malloc_device<float>(n, q);
        v_z   = sycl::malloc_device<float>(n, q);
        mass  = sycl::malloc_device<float>(n, q);
        capacity = n;
    }

    void upload(const StarData* galaxy, size_t n) {
        const size_t bytes = n * sizeof(float);
        q.memcpy(pos_x, galaxy->pos_x, bytes);
        q.memcpy(pos_y, galaxy->pos_y, bytes);
        q.memcpy(pos_z, galaxy->pos_z, bytes);
        q.memcpy(v_x,   galaxy->v_x,   bytes);
        q.memcpy(v_y,   galaxy->v_y,   bytes);
        q.memcpy(v_z,   galaxy->v_z,   bytes);
        q.memcpy(mass,  galaxy->mass,  bytes);
    }

    void download(StarData* galaxy, size_t n) {
        const size_t bytes = n * sizeof(float);
        q.memcpy(galaxy->pos_x, pos_x, bytes);
        q.memcpy(galaxy->pos_y, pos_y, bytes);
        q.memcpy(galaxy->pos_z, pos_z, bytes);
        q.memcpy(galaxy->v_x,   v_x,   bytes);
        q.memcpy(galaxy->v_y,   v_y,   bytes);
        q.memcpy(galaxy->v_z,   v_z,   bytes);
        q.wait();
    }

    void enqueue_step(size_t n) {
        const size_t global_size = ((n + TILE_SIZE - 1) / TILE_SIZE) * TILE_SIZE;
        const float g_const      = static_cast<float>(G_const);
        const float dist_barrier = static_cast<float>(DIST_BARIER);

        float* d_px = pos_x;
        float* d_py = pos_y;
        float* d_pz = pos_z;
        float* d_vx = v_x;
        float* d_vy = v_y;
        float* d_vz = v_z;
        const float* d_m = mass;

        /* Pass 1: SLM-tiled gravitational acceleration + velocity update */
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> tile_x(sycl::range<1>(TILE_SIZE), h);
            sycl::local_accessor<float, 1> tile_y(sycl::range<1>(TILE_SIZE), h);
            sycl::local_accessor<float, 1> tile_z(sycl::range<1>(TILE_SIZE), h);
            sycl::local_accessor<float, 1> tile_m(sycl::range<1>(TILE_SIZE), h);

            h.parallel_for<NBodyForceKernel>(
                sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(TILE_SIZE)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SUB_GROUP_SIZE)]] {
                    const size_t gid = item.get_global_id(0);
                    const size_t lid = item.get_local_id(0);
                    const bool active = (gid < n);

                    const float xi = active ? d_px[gid] : 0.0f;
                    const float yi = active ? d_py[gid] : 0.0f;
                    const float zi = active ? d_pz[gid] : 0.0f;

                    float ax = 0.0f;
                    float ay = 0.0f;
                    float az = 0.0f;

                    for (size_t tile_start = 0; tile_start < n; tile_start += TILE_SIZE) {
                        const size_t j = tile_start + lid;
                        if (j < n) {
                            tile_x[lid] = d_px[j];
                            tile_y[lid] = d_py[j];
                            tile_z[lid] = d_pz[j];
                            tile_m[lid] = d_m[j];
                        } else {
                            tile_x[lid] = 0.0f;
                            tile_y[lid] = 0.0f;
                            tile_z[lid] = 0.0f;
                            tile_m[lid] = 0.0f;
                        }

                        sycl::group_barrier(item.get_group());

                        #pragma unroll 8
                        for (size_t k = 0; k < TILE_SIZE; ++k) {
                            const float dx = tile_x[k] - xi;
                            const float dy = tile_y[k] - yi;
                            const float dz = tile_z[k] - zi;

                            const float dist_sq = dx * dx + dy * dy + dz * dz + dist_barrier;
                            const float inv_r   = sycl::rsqrt(dist_sq);
                            const float inv_r3  = inv_r * inv_r * inv_r;
                            const float scale   = tile_m[k] * inv_r3;

                            ax += dx * scale;
                            ay += dy * scale;
                            az += dz * scale;
                        }

                        sycl::group_barrier(item.get_group());
                    }

                    if (active) {
                        d_vx[gid] += ax * g_const;
                        d_vy[gid] += ay * g_const;
                        d_vz[gid] += az * g_const;
                    }
                }
            );
        });

        /* Pass 2: Position update (in-order queue guarantees Pass 1 completes first) */
        q.parallel_for<NBodyIntegrateKernel>(
            sycl::range<1>(n),
            [=](sycl::id<1> idx) {
                const size_t i = idx[0];
                d_px[i] += d_vx[i];
                d_py[i] += d_vy[i];
                d_pz[i] += d_vz[i];
            }
        );
    }
};

/* Heap-allocated singleton so gpu_sycl_cleanup() can tear down before Level Zero unloads. */
SyclNBodyContext* g_ctx = nullptr;

SyclNBodyContext& get_context() {
    if (g_ctx == nullptr) {
        g_ctx = new SyclNBodyContext();
    }
    return *g_ctx;
}

} /* namespace */

extern "C" {

void gpu_sycl_prepare(const StarData* Galaxy) {
    if (Galaxy == nullptr || Galaxy->N_stars < 2) {
        return;
    }

    const size_t n = static_cast<size_t>(Galaxy->N_stars);
    SyclNBodyContext& ctx = get_context();

    ctx.ensure_capacity(n);
    ctx.upload(Galaxy, n);
    ctx.q.wait();
    ctx.active_n = n;
}

void gpu_sycl_step(StarData* /*Galaxy*/) {
    if (g_ctx == nullptr || g_ctx->active_n < 2) {
        return;
    }

    g_ctx->enqueue_step(g_ctx->active_n);
    g_ctx->q.wait();
}

void gpu_sycl_sync_to_host(StarData* Galaxy) {
    if (g_ctx == nullptr || Galaxy == nullptr || g_ctx->active_n < 2) {
        return;
    }

    g_ctx->download(Galaxy, g_ctx->active_n);
}

void gpu_sycl_cleanup(void) {
    delete g_ctx;
    g_ctx = nullptr;
}

}
