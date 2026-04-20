#!/usr/bin/env bash
# Layer-2 (parallel reduction) profile capture.
set -euo pipefail
cd "$(dirname "$0")/.."

LAYER=03_parallel_reduction \
BENCH=./build/bin/reduction_bench \
SHAPE="--N 16777216" \
KERNELS="naive sequential warp_shuffle grid_stride cub_device cub_block cub_warp" \
    ./scripts/profile_layer.sh
