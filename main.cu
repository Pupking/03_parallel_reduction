// Layer 2 driver. 4 custom reductions + 3 CUB baselines at N = 16 M.
// CPU reference is Kahan-summed (audit §L2.1.2). dOutput zeroed inside the
// bench lambda so setup overhead is included in the measurement uniformly.

#include "common/bench_harness.h"
#include "reduction_common.h"
#include <cub/cub.cuh>

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

void naive_reduction_launch(const ReductionParams& p);
void sequential_reduction_launch(const ReductionParams& p);
void warp_shuffle_reduction_launch(const ReductionParams& p);
void grid_stride_reduction_launch(const ReductionParams& p);
void cub_device_reduction_launch(const ReductionParams& p);
void cub_block_reduction_launch(const ReductionParams& p);
void cub_warp_reduction_launch(const ReductionParams& p);

namespace {

struct Args {
    int N       = 1 << 24;      // 16 M
    int warmup  = 3;
    int iters   = 20;
    int runs    = 5;
    unsigned seed = 0xC0FFEEu;
    std::string kernel = "all";
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if      (k == "--N")      a.N      = std::atoi(next("--N"));
        else if (k == "--warmup") a.warmup = std::atoi(next("--warmup"));
        else if (k == "--iters")  a.iters  = std::atoi(next("--iters"));
        else if (k == "--runs")   a.runs   = std::atoi(next("--runs"));
        else if (k == "--seed")   a.seed   = (unsigned)std::strtoul(next("--seed"), nullptr, 0);
        else if (k == "--kernel") a.kernel = next("--kernel");
        else { std::fprintf(stderr, "unknown arg: %s\n", k.c_str()); std::exit(2); }
    }
    return a;
}

double gbps_of(int N, double median_ms) {
    const double bytes = (double)N * sizeof(float);
    return (bytes / 1.0e9) / (median_ms / 1.0e3);
}

} // namespace

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    const int N = args.N;
    const std::size_t bytes = (std::size_t)N * sizeof(float);

    std::vector<float> hInput(N);
    fill_uniform(hInput.data(), hInput.size(), -1.0f, 1.0f, args.seed);
    const float ref = cpu_reduction_kahan(hInput.data(), N);

    float *dInput, *dOutput, *dPartial;
    CUDA_CHECK(cudaMalloc(&dInput,   bytes));
    CUDA_CHECK(cudaMalloc(&dOutput,  sizeof(float)));
    int max_partials = (N + 255) / 256;
    if (max_partials < 1024) max_partials = 1024;
    CUDA_CHECK(cudaMalloc(&dPartial, (std::size_t)max_partials * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dInput, hInput.data(), bytes, cudaMemcpyHostToDevice));

    // CUB scratch — size once via null-ptr query (uses max of device/block/warp paths).
    std::size_t temp_bytes_a = 0, temp_bytes_b = 0;
    CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, temp_bytes_a, dInput,   dOutput, N));
    CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, temp_bytes_b, dPartial, dOutput, max_partials));
    std::size_t temp_bytes = temp_bytes_a > temp_bytes_b ? temp_bytes_a : temp_bytes_b;
    void* dTemp = nullptr;
    CUDA_CHECK(cudaMalloc(&dTemp, temp_bytes));

    ReductionParams p{N, dInput, dOutput, dPartial, dTemp, temp_bytes};

    KernelRegistry<ReductionLaunch> registry;
    registry.emplace_back("naive",        naive_reduction_launch);
    registry.emplace_back("sequential",   sequential_reduction_launch);
    registry.emplace_back("warp_shuffle", warp_shuffle_reduction_launch);
    registry.emplace_back("grid_stride",  grid_stride_reduction_launch);
    registry.emplace_back("cub_device",   cub_device_reduction_launch);
    registry.emplace_back("cub_block",    cub_block_reduction_launch);
    registry.emplace_back("cub_warp",     cub_warp_reduction_launch);

    // Audit §L2.1.1: tighten verify to rtol 1e-4 (Kahan ref error ≤ O(eps)).
    const float atol = 1e-4f;
    const float rtol = 1e-4f;

    std::printf("%-16s  %10s  %10s  %7s  %8s  %s\n",
                "kernel", "median(ms)", "stddev(ms)", "min(ms)", "GB/s", "verify");
    std::printf("%-16s  %10s  %10s  %7s  %8s  %s\n",
                "----------------", "----------", "----------", "-------", "------", "------");

    for (auto& entry : registry) {
        const std::string& name = entry.first;
        ReductionLaunch launch = entry.second;
        if (args.kernel != "all" && args.kernel != name) continue;

        // Verify pass.
        poison_output(dOutput, 1);
        CUDA_CHECK(cudaMemset(dOutput, 0, sizeof(float)));
        launch(p);
        CUDA_CHECK(cudaDeviceSynchronize());
        float got = 0.0f;
        CUDA_CHECK(cudaMemcpy(&got, dOutput, sizeof(float), cudaMemcpyDeviceToHost));
        const bool pass = verify_close<float>(&ref, &got, 1, atol, rtol);

        // Bench pass. Zero inside the lambda so the per-iter setup cost is
        // uniform across kernels (and the atomic-output design is honestly
        // counted, not hidden).
        BenchStats stats = benchmark_kernel(
            [&]() {
                cudaMemsetAsync(dOutput, 0, sizeof(float));
                launch(p);
            },
            args.warmup, args.iters, args.runs);

        std::printf("%-16s  %10.4f  %10.4f  %7.4f  %8.1f  %s\n",
                    name.c_str(),
                    stats.median_ms, stats.stddev_ms, stats.min_ms,
                    gbps_of(N, stats.median_ms),
                    pass ? "PASS" : "FAIL");
    }

    CUDA_CHECK(cudaFree(dTemp));
    CUDA_CHECK(cudaFree(dPartial));
    CUDA_CHECK(cudaFree(dOutput));
    CUDA_CHECK(cudaFree(dInput));
    return 0;
}
