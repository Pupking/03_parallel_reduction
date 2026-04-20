// Layer 2 — CUB reference launchers. Three flavors registered as baselines:
//   cub_device  : cub::DeviceReduce::Sum (single-pass, libcuda dispatches)
//   cub_block   : cub::BlockReduce per block + DeviceReduce on partials
//   cub_warp    : cub::WarpReduce per warp + DeviceReduce on partials
// Audit §L2.1.4: CUB scratch is pre-allocated in main.cu (dTemp/tempBytes);
// no cudaMalloc/cudaFree in the timed path.

#include "reduction_common.h"
#include <cub/cub.cuh>

void cub_device_reduction_launch(const ReductionParams& p) {
    CUDA_CHECK(cub::DeviceReduce::Sum(
        p.dTemp, const_cast<std::size_t&>(p.tempBytes),
        p.dInput, p.dOutput, p.N));
}

namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int BLOCK_ITEMS   = 8;

__global__ __launch_bounds__(BLOCK_THREADS)
void cub_block_reduce_kernel(const float* __restrict__ input,
                             float*       __restrict__ partials,
                             int N) {
    using BlockReduce = cub::BlockReduce<float, BLOCK_THREADS>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    int block_offset = blockIdx.x * (BLOCK_THREADS * BLOCK_ITEMS);
    float thread_sum = 0.0f;

    #pragma unroll
    for (int i = 0; i < BLOCK_ITEMS; i++) {
        int idx = block_offset + threadIdx.x + i * BLOCK_THREADS;
        if (idx < N) thread_sum += input[idx];
    }

    float block_sum = BlockReduce(temp_storage).Sum(thread_sum);
    if (threadIdx.x == 0) partials[blockIdx.x] = block_sum;
}

constexpr int WARP_THREADS    = 256;
constexpr int WARP_ITEMS      = 8;
constexpr int WARPS_PER_BLOCK = WARP_THREADS / 32;

__global__ __launch_bounds__(WARP_THREADS)
void cub_warp_reduce_kernel(const float* __restrict__ input,
                            float*       __restrict__ partials,
                            int N) {
    using WarpReduce = cub::WarpReduce<float>;
    __shared__ typename WarpReduce::TempStorage temp_storage[WARPS_PER_BLOCK];

    int warp_id     = threadIdx.x / 32;
    int lane_id     = threadIdx.x % 32;
    int global_warp = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    int warp_offset = global_warp * (32 * WARP_ITEMS);

    float thread_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < WARP_ITEMS; i++) {
        int idx = warp_offset + lane_id + i * 32;
        if (idx < N) thread_sum += input[idx];
    }

    float warp_sum = WarpReduce(temp_storage[warp_id]).Sum(thread_sum);
    if (lane_id == 0) partials[global_warp] = warp_sum;
}

} // namespace

void cub_block_reduction_launch(const ReductionParams& p) {
    int items_per_block = BLOCK_THREADS * BLOCK_ITEMS;
    int num_blocks      = (p.N + items_per_block - 1) / items_per_block;

    cub_block_reduce_kernel<<<num_blocks, BLOCK_THREADS>>>(
        p.dInput, p.dPartial, p.N);
    CUDA_CHECK_LAST();

    CUDA_CHECK(cub::DeviceReduce::Sum(
        p.dTemp, const_cast<std::size_t&>(p.tempBytes),
        p.dPartial, p.dOutput, num_blocks));
}

void cub_warp_reduction_launch(const ReductionParams& p) {
    int items_per_warp = 32 * WARP_ITEMS;
    int total_warps    = (p.N + items_per_warp - 1) / items_per_warp;
    int num_blocks     = (total_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

    cub_warp_reduce_kernel<<<num_blocks, WARP_THREADS>>>(
        p.dInput, p.dPartial, p.N);
    CUDA_CHECK_LAST();

    CUDA_CHECK(cub::DeviceReduce::Sum(
        p.dTemp, const_cast<std::size_t&>(p.tempBytes),
        p.dPartial, p.dOutput, total_warps));
}
