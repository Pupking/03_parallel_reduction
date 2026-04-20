#pragma once

// Layer 2 — Parallel Reduction: common types, host reference, launcher contract.

#include "common/bench_harness.h"

#include <cstdint>
#include <random>

struct ReductionParams {
    int          N;
    const float* dInput;
    float*       dOutput;     // 1-element sum result
    float*       dPartial;    // workspace for block/warp-partials (~N/256)
    void*        dTemp;       // CUB scratch
    std::size_t  tempBytes;   // CUB scratch capacity
};

using ReductionLaunch = void (*)(const ReductionParams&);

inline void fill_uniform(float* buf, std::size_t n,
                         float lo, float hi, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (std::size_t i = 0; i < n; ++i) buf[i] = dist(rng);
}

// Audit §L2.1.2: CPU reference must be more accurate than the GPU.
// Kahan compensation bounds forward-sum error at O(eps), not O(N*eps).
inline float cpu_reduction_kahan(const float* data, std::size_t N) {
    double sum = 0.0, comp = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double y = double(data[i]) - comp;
        double t = sum + y;
        comp = (t - sum) - y;
        sum  = t;
    }
    return static_cast<float>(sum);
}
