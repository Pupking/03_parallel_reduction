add_executable(reduction_bench
    main.cu
    00_naive.cu
    01_sequential.cu
    02_warp_shuffle.cu
    03_grid_stride.cu
    cub_reduction.cu
)

target_link_libraries(reduction_bench PRIVATE portfolio_common)
# Layer 2 uses CUB (header-only, shipped with CUDAToolkit).
