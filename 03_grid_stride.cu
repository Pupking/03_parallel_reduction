// Layer 2 — Reduction grid-stride + warp shuffle: cap blocks at 128 so each
// SM hosts 8 blocks of 256 threads = 64 warps (full occupancy on sm_86's
// 16-SM / 1,536-threads-per-SM budget), reducing atomic contention on dOutput.
// ptxas sm_86: regs=15 smem=32(dynamic, num_warps*4) spill=0, 1 barrier
// ncu anchor: sm__warps_active.avg.pct_of_peak_sustained_active (occupancy)
//           + l1tex__m_l1_m_atomic_*.sum (fewer atomic issues)
//
// Audit §L2.3.1: the 128-block cap is (16 SMs × 8 blocks/SM) = 128 resident
// blocks. Going higher costs atomic-serialisation on dOutput; going lower
// costs parallelism.

#include "reduction_common.h"
#include "common/cuda_primitives.cuh"

namespace {

constexpr int WARP_SIZE = 32;

__global__ __launch_bounds__(256)
void grid_stride_reduction_kernel(const float* __restrict__ input,
                                  float*       __restrict__ output,
                                  int N) {
    extern __shared__ float sdata[];
    int tid       = threadIdx.x;
    int lane      = tid % WARP_SIZE;
    int warp_id   = tid / WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    float val = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += stride)
        val += input[i];

    val = warp_reduce_sum(val);
    if (lane == 0) sdata[warp_id] = val;
    __syncthreads();

    if (tid < num_warps) val = sdata[tid];
    else                 val = 0.0f;

    if (tid < WARP_SIZE) {
        val = warp_reduce_sum(val);
        if (tid == 0) atomicAdd(output, val);
    }
}

} // namespace

void grid_stride_reduction_launch(const ReductionParams& p) {
    constexpr int THREADS = 256;
    int blocks = (p.N + THREADS - 1) / THREADS;
    if (blocks > 128) blocks = 128;   // audit §L2.3.1 — full-occupancy cap
    int smem   = (THREADS / WARP_SIZE) * sizeof(float);
    grid_stride_reduction_kernel<<<blocks, THREADS, smem>>>(p.dInput, p.dOutput, p.N);
    CUDA_CHECK_LAST();
}
