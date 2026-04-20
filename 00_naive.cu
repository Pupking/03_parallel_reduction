// Layer 2 — Reduction naive: interleaved addressing with modulo-based branch.
// Active threads decimate geometrically (tid % (2*s) == 0), diverging within warps.
// ptxas sm_86: regs=15 smem=1024(dynamic) spill=0, 1 barrier
// ncu anchor: smsp__thread_inst_executed_pred_on_per_inst_executed.ratio (warp efficiency)

#include "reduction_common.h"

namespace {

__global__ __launch_bounds__(256)
void naive_reduction_kernel(const float* __restrict__ input,
                            float*       __restrict__ output,
                            int N) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < N) ? input[i] : 0.0f;
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) atomicAdd(output, sdata[0]);
}

} // namespace

void naive_reduction_launch(const ReductionParams& p) {
    constexpr int THREADS = 256;
    int blocks = (p.N + THREADS - 1) / THREADS;
    int smem   = THREADS * sizeof(float);
    naive_reduction_kernel<<<blocks, THREADS, smem>>>(p.dInput, p.dOutput, p.N);
    CUDA_CHECK_LAST();
}
