# 03_parallel_reduction - tree-of-sums primitive on Ampere

A four-step walk from a divergent interleaved reduction to a grid-strided
warp-shuffle that saturates DRAM bandwidth. Each step is justified by a
Nsight Compute counter that moved. Three CUB variants are registered as
references. The primitive in its final form — `warp_reduce_sum` plus the
shuffle-in-warp / smem-across-warps / shuffle-in-first-warp tree-fold — is
reused verbatim by Layer 3 (softmax) and Layer 4 (attention).

Per-kernel profile details: **[docs/03_parallel_reduction.md](../../docs/03_parallel_reduction.md)**.

## Deep Dive Contents

- Warp divergence in the naive interleaved fold and the LSU pipe saturation it causes.
- Sequential addressing: how the same fold rewritten as `tid < s` unlocks bandwidth.
- Warp-shuffle final stage: skipping one `__syncthreads` and one SMEM round-trip.
- Grid-stride accumulation: pinning the block count to match SM resident capacity.
- Why CUB and our `grid_stride` both land at ≈97% of peak DRAM bandwidth.

## Results

|                    | naive | sequential | warp_shuffle | grid_stride | cub_device | cub_block | cub_warp |
|--------------------|------:|-----------:|-------------:|------------:|-----------:|----------:|---------:|
| **ms @ N = 16 M**  | 2.059 |    0.646   |        0.360 |   **0.361** |      0.363 |     0.365 |    0.370 |
| **GB/s**           |  32.6 |    103.9   |        186.5 |   **185.8** |      185.1 |     183.7 |    181.4 |
| **% peak DRAM**    |    17 |       54   |           97 |      **97** |         96 |        96 |       94 |

Peak DRAM is 192 GB/s (128-bit × 6.00 GHz × 2 DDR).

| step                                                | what changed                                             | counter that moved               | step gain |
|-----------------------------------------------------|----------------------------------------------------------|----------------------------------|-----------|
| [00_naive.cu](00_naive.cu)                          | 1 elem/thread, interleaved fold with `tid % (2s) == 0`   | DRAM 13 % → 43 %                 | —         |
| [01_sequential.cu](01_sequential.cu)                | 2 elems/thread on load, fold by `tid < s` (no divergence)| DRAM 43 % → 88 %                 | 3.19×     |
| [02_warp_shuffle.cu](02_warp_shuffle.cu)            | final 32-way fold via `__shfl_xor_sync`                  | LDS instructions drop (smem off) | 1.79×     |
| [03_grid_stride.cu](03_grid_stride.cu)              | cap blocks to 128 (8/SM × 16 SMs), grid-stride the load  | DRAM 88 % → 97 %                 | 1.00×     |

The step between `warp_shuffle` and `grid_stride` does not move runtime
at this size — both saturate DRAM. `grid_stride` is kept for two reasons:
(a) it removes the atomic contention proportional to block count, which
matters at other `N` or in a multi-stream deployment; (b) its kernel is
what Layer 3 and Layer 4 reuse. Framed as a *primitive introduction*, not
a perf win over `warp_shuffle`.

## Experimental Setup

<details>
<summary>Click for more details <code>cudaGetDeviceProperties</code> / <code>cudaDeviceGetAttribute</code> </summary>

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (GA107), sm_86, 16 SMs
- Per-SM: 65,536 registers, 1,536 threads, 100 KB shared memory (48 KB static, 99 KB opt-in), 128 KB unified L1/TEX
- Off-chip: 3.68 GB VRAM, 128-bit bus, **192 GB/s peak DRAM** (128 b × 6.00 GHz × 2)
- Toolkit / driver: CUDA 13.0.88, driver 580.82.09, compiled `-O3 --gpu-architecture=sm_86`
- CUB: 3.00.01 (shipped with CUDA 13.0.88)
- Shape: N = 2²⁴ = 16,777,216 floats = 64 MB input. Reduction reads the input once and writes a single float; the arithmetic intensity is `2·N-1` adds per `4·N` bytes = 0.5 flops/byte. Memory-bound at every design point.

</details>

## Summary

**Row 0 → Row 1 — get the fold out of the LSU pipe.** `naive` leaves 73.99 %
of LSU pipe cycles busy — not on reduction work but on shared-memory loads
and stores in the tree fold, repeated at every `s` step. The modulo-2
branch also forces geometric drop-off in active lanes per warp; the pipe
stays busy because the branches still issue. `sequential` rewrites the
fold so active threads are contiguous (`tid < s`); the same number of
reductions happen, but the branch no longer splits lanes within a warp.
LSU pipe drops 73.99 → 43.00 %; scheduler Issue Active % rises 54.59 → 90.45 %;
DRAM climbs 13.37 → 42.57 % because less time is spent in SMEM trees
and more time streaming input.

**Row 1 → Row 2 — move the last fold out of shared memory.** Inside a
warp, `__shfl_xor_sync` moves a 32-entry reduction with a single
instruction per step (5 instructions total for 32 lanes), no SMEM round-
trip, no `__syncthreads` before the last step. `warp_shuffle` lifts DRAM
42.57 → 88.08 %. LSU pipe drops 43.00 → 35.02 % because the cross-warp
SMEM round-trip is now only one 8-lane warp-wide fold instead of five
256-lane rounds. The warp efficiency counter drops slightly 91 → 76 %
because the final warp-shuffle folds run with increasingly few active
lanes (16 → 8 → 4 → 2 → 1), and the naked `tid < WARP_SIZE` guard masks
off the upper 7/8 of the block — localised divergence that does not
affect throughput at this N.

**Row 2 → Row 3 — cap grid size to resident capacity.** `warp_shuffle`
launches `N / 512 = 32,768` blocks at `N = 16 M`, each of which
atomicAdds into `dOutput` once. With 16 SMs × 8 blocks/SM = 128
resident blocks, the rest queue serially; the atomic contention scales
with total block count. `grid_stride` caps at exactly 128 blocks and
each block accumulates its full share via a grid-stride loop before
a single atomicAdd. DRAM climbs 88.08 → 96.58 %, essentially peak
bandwidth. Atomic contention drops 256× with no change in reduction work.

**Rows 2/3 → CUB.** `cub_device` / `cub_block` / `cub_warp` all land at
96–97 % of peak, statistically indistinguishable from `grid_stride`.
CUB uses 20 % warp-active vs our 16 % (a marginally larger block-per-SM
fit at `regs=20`), and a two-pass partials structure rather than a final
atomicAdd. Both variants are memory-bound, which is what the reduction
should look like.

## Verification

- Cross-checked against a Kahan-summed CPU reference (audit §L2.1.2)
  with `atol = 1e-4, rtol = 1e-4`. The reference's error bound is O(eps),
  below the verify tolerance; the naive forward-sum reference used
  upstream (error O(N·eps) ≈ 1.9) was noisier than the GPU output and
  would have turned false positives under rtol=1e-4.
- Output is poisoned with `0xFF` (NaN) before `cudaMemset(dOutput, 0, 4)`
  each launch, so an atomic-less kernel (for example, an off-by-one in
  the tid==0 gate) cannot pass verify by reading a stale zero.
- `cudaMemsetAsync(dOutput, 0, 4)` is inside the bench lambda so the
  reset cost is part of every measurement uniformly (audit §L2.1.3 —
  the reference kernels were resetting *inside* the launcher, which
  conflated setup with the timed kernel work).
- CUB scratch is allocated once at process init and passed through
  `ReductionParams::dTemp` (audit §L2.1.4 — the reference was doing
  `cudaMalloc/cudaFree` per iter, which handicapped CUB by 2–5 μs/call).

## Reproducing

**Build:**
```bash
rm -rf build && mkdir build && cd build
cmake .. && cmake --build . --parallel
cd ..
```

**Run the Layer-2 sweep:**
```bash
./build/bin/reduction_bench --N 16777216 --iters 20 --runs 5 --warmup 3
```

**Capture profiles** (Nsight Compute 2025.3+):
```bash
./scripts/profile_layer3.sh
```

## Scope

- **Single precision, single shape.** Every number is at `N = 16 M`. Smaller
  `N` (≤ 1 M) shifts the bottleneck into launch + atomic contention; larger
  `N` (> 256 M) starts to see L2 effects on the grid-stride stripe. The
  four variants target one middle-of-the-curve point.
- **Tree reduction, not segmented or multi-reduce.** CUB's
  `DeviceSegmentedReduce` and multi-output reductions are a different
  bottleneck class (launch overhead becomes relevant for many short
  segments). Out of scope here.
- **Sum only.** Replacing `+` with `max` / `min` is lexical, but FP max
  near overflow has a different stability story than sum. Not tested.
