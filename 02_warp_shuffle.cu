// Layer 2 — Reduction warp shuffle: the last 32-way fold uses __shfl_xor_sync
// instead of SMEM + __syncthreads, saving one barrier per block.
// Uses the butterfly warp_reduce_sum from common/cuda_primitives.cuh.
// ptxas sm_86: regs=14 smem=32(dynamic, num_warps*4) spill=0, 1 barrier
// ncu anchor: smsp__inst_executed_pipe_lsu_op_lds.sum (LDS drops vs sequential)

#include "reduction_common.h"
#include "common/cuda_primitives.cuh"

namespace {

constexpr int WARP_SIZE = 32;

__global__ __launch_bounds__(256)
void warp_shuffle_reduction_kernel(const float* __restrict__ input,
                                   float*       __restrict__ output,
                                   int N) {
    extern __shared__ float sdata[];
    int tid      = threadIdx.x;
    int i        = blockIdx.x * (blockDim.x * 2) + threadIdx.x;
    int lane     = tid % WARP_SIZE;
    int warp_id  = tid / WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    float val = 0.0f;
    if (i < N)              val  = input[i];
    if (i + blockDim.x < N) val += input[i + blockDim.x];

    val = warp_reduce_sum(val);

    if (lane == 0) sdata[warp_id] = val;
    __syncthreads();

    if (tid < num_warps)      val = sdata[tid];
    else                      val = 0.0f;

    if (tid < WARP_SIZE) {
        val = warp_reduce_sum(val);
        if (tid == 0) atomicAdd(output, val);
    }
}

} // namespace

void warp_shuffle_reduction_launch(const ReductionParams& p) {
    constexpr int THREADS = 256;
    int blocks = (p.N + THREADS * 2 - 1) / (THREADS * 2);
    int smem   = (THREADS / WARP_SIZE) * sizeof(float);
    warp_shuffle_reduction_kernel<<<blocks, THREADS, smem>>>(p.dInput, p.dOutput, p.N);
    CUDA_CHECK_LAST();
}
