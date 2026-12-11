# HIP Mastery Plan

Goal: go from zero to confident HIP/ROCm kernel author on AMD Instinct (CDNA) GPUs, covering execution model, memory hierarchy, wavefront mechanics, memory coalescing, streams/graphs, matrix cores, atomics/occupancy, numerical precision, cross-lane data movement, runtime compilation, deliberate debugging practice, production-grade MFMA tiling, and a capstone GPU sorting algorithm.

Primary references:
- `amd-rocm-optimization-guide` (chapters cited per phase)
- `rocm-examples` repo (HIP-Basic/, HIP-Optimization/, Libraries/)
- `../MLSE.LIB.Git.Training-master` (numbered training modules, cited per phase from Phase 6 onward)
- `../mergesort` (tuned reference merge-sort implementation, capstone phase)

Status legend: `[ ]` not started, `[~]` in progress, `[x]` done

**Part 1 (Phases 1-5): done.** Execution model through matrix cores / roofline. Full annotated log below, unchanged.
**Part 2 (Phases 6-10): new, continues from here.** Fills gaps Part 1 didn't touch (atomics, occupancy, FP precision, cross-lane DPP/swizzle/bpermute, hipRTC, debugging practice, multi-tile MFMA) and ends in a capstone project (GPU merge sort) that integrates everything.

---

## Phase 1: Execution Model & Memory Primitives (Days 1-3)
Goal: host/device separation, thread-grid mapping, error checking.

Read: https://rocm.docs.amd.com/projects/HIP/en/latest/understand/programming_model.html (host/device split, kernel launch, thread/warp/block/grid hierarchy), then https://rocm.docs.amd.com/projects/HIP/en/latest/understand/performance_optimization.html (memory hierarchy: registers → LDS → L1 → L2 → HBM). Note: the cloned amd-rocm-optimization-guide repo's `docs/conceptual/introduction/*.rst` files are stubs pulled from ROCm/rocm-systems at Sphinx build time — read the hosted pages above instead of the raw repo files.
Run: `HIP-Basic/device_query`. No `HIP-Basic/vector_addition` exists in this repo checkout — closest reference is `HIP-Basic/saxpy` (uses bounds-check indexing, not grid-stride; `HIP_CHECK` macro pattern lives in `rocm-examples/Common/example_utils.hpp:58`).

- [x] Run `device_query`; record warpSize (64 on CDNA), maxThreadsPerBlock (1024), sharedMemPerBlock (64/128 KB), multiProcessorCount (CU count)
  - GPU: AMD Instinct MI210, gcnArchName gfx90a:sramecc+:xnack-, 64 GiB HBM, clockRate 1700 MHz. `GPU_ARCH=gfx90a` exported in `~/.bashrc`.
- [~] Write `vec_add.cpp` from scratch:
  - [ ] `CHECK_HIP(hipError_t err)` macro — abort with file/line on failure
  - [ ] Grid-stride loop kernel
  - [ ] `hipMalloc` + `hipMemcpy`, every call checked
- [ ] Compile: `hipcc --offload-arch=$GPU_ARCH -O3 vec_add.cpp -o vec_add` and run

## Phase 2: Compute Units, LDS, Wavefront-64 Mechanics (Days 4-6)
Goal: intra-block communication via LDS and intra-wavefront shuffles.

Read: amd-rocm-optimization-guide/docs/patterns/examples/reduction.rst (full local chapter, not a stub; reference code docs/tools/example_codes/reduction.hip), then docs/compiler-builtins/cross-arch/wavefront-builtins.rst + wavefront-ref/shuffle-builtins.rst.
Run: `HIP-Basic/shared_memory`, `HIP-Basic/warp_shuffle` (note: repo path is `HIP-Basic`, not `HIP-Optimization`)

Key facts: wavefront = 64 lanes (vs NVIDIA's 32-thread warp); LDS has 32 banks, 4 bytes/bank; bank conflicts = different lanes hitting different addresses in same bank.

- [x] `reduction.cpp` Version A (LDS-based): `__shared__ float sdata[256]`, `__syncthreads()`, power-of-two stride reduction
- [x] `reduction.cpp` Version B (shuffle-based): below 64 active threads, switch to `__shfl_down(val, offset, warpSize)` loop — no `__syncthreads()`, no LDS
- [x] Benchmark A vs B on 10^8 floats (N=2^27≈134M floats; A≈61ms, B≈56ms)

## Phase 3: Global Memory Coalescing & Vectorized Access (Days 7-9)
Goal: approach peak HBM bandwidth.

Read: amd-rocm-optimization-guide/docs/patterns/examples/matrix-multiply-optimization.rst (real, complete chapter - not a stub; framed around GEMM but covers LDS bank-conflict/padding ~line 212, coalescing-to-cache-line math ~line 600, and vectorized loads ~line 615. PLAN.md's original "Ch. Memory Coalescing/Cache Hierarchy/Bandwidth Optimization" chapters don't exist as separate docs in this checkout.)
Run: no `HIP-Optimization/matrix_transpose` in this rocm-examples checkout (that directory doesn't exist) - closest reference is `rocm-examples/Programming-Guide/Tutorials/Performance-Optimization/tiling_matrix_transpose/tiling_matrix_transpose.hip`, used only if stuck after writing your own.

Key fact: a 64-thread wavefront issues 128/256-byte burst transactions; divergent lane addresses serialize requests.

- [x] Matrix transpose NxN naive (coalesced read, uncoalesced write)
- [x] Tiled LDS version: `__shared__ float tile[32][32]`, sync, coalesced write-out
- [x] Padding fix: `tile[32][33]` to kill bank conflicts (N=4096: naive 150 GB/s, tiled unpadded 507 GB/s, tiled padded 581 GB/s — confirmed real 13% gain from padding once timing bug was fixed, see below)
- [x] Vectorize `vec_add.cpp` with `float4` loads/stores (`vecAddFloat4`, N4=N/4 grid-stride loop)
- [x] Verify via disassembly: `global_load_dword` → `global_load_dwordx4` confirmed. Note: `hipcc`'s `.o` is a fat binary (host x86-64 + embedded offload bundle) — `llvm-objdump -d --mcpu=$GPU_ARCH` directly on it just force-decodes host bytes as garbage GCN. Correct flow:
  ```
  hipcc -O3 --offload-arch=$GPU_ARCH -c vec_add.cpp -o vec_add.o
  /opt/rocm/llvm/bin/llvm-objdump --offloading vec_add.o   # extracts vec_add.o.0.hipv4-amdgcn-amd-amdhsa--<arch>
  /opt/rocm/llvm/bin/llvm-objdump -d vec_add.o.0.hipv4-amdgcn-amd-amdhsa--<arch> | grep -E "global_load|global_store|v_add"
  ```
  Result: `vecAdd` emits `global_load_dword`/`global_store_dword` + `v_add_f32`; `vecAddFloat4` emits `global_load_dwordx4`/`global_store_dwordx4` plus `v_pk_add_f32` (CDNA packed-FP32, 2 floats/op) instead of 4 scalar adds — vectorization won on both the memory and arithmetic side. Also learned: first-kernel-in-process timing absorbs GPU warm-up/context-init cost — always add an untimed warm-up launch before comparing kernel timings (13x bogus gap collapsed to a real ~1.3x once warmed up).

## Phase 4: Overlapping Compute & Transfers (Days 10-11)
Goal: hide H2D/D2H latency, remove CPU launch bottlenecks.

Read: no dedicated "Concurrency/Streams/Graphs/Host-to-Device Latency" chapter exists in this `amd-rocm-optimization-guide` checkout (verified - it's compiler-builtin/MFMA/WMMA heavy, plus a few `patterns/examples/*` docs on histogram/reduction/matmul; nothing on streams or graphs). Use `rocm-examples/HIP-Basic/streams/README.md` instead (concise, covers pinned memory + `hipStreamCreate`/`hipMemcpyAsync`/`hipDeviceSynchronize` application flow) plus the source comments in the graph example below.
Run: `rocm-examples/HIP-Basic/streams/main.hip` (2-stream transpose example). `HIP-Basic/hip_graphs` does NOT exist in this checkout - correct path is `rocm-examples/HIP-Doc/Tutorials/graph_api/src/main_graph_capture.hip` (stream-capture based graph construction) and `main_graph_creation.hip` (manual node-based graph construction).

- [x] Pinned host memory via `hipHostMalloc`
- [x] 4 streams (`hipStreamCreate`), 4-way chunked ring pipeline: H2D async -> kernel -> D2H async per stream (`streams.cpp`, N=2^25, 16 chunks). Two real bugs found/fixed: kernel launch args were `<<<blockDim, gridDim>>>` (swapped) with `block_size/NUM_CHUNKS` instead of a fixed block size — invalid launch config, silent because `hipGetLastError()` was commented out; and no warm-up kernel before timing (same pitfall as Phase 3).
- [x] Capture pipeline into a HIP Graph: `hipStreamBeginCapture` / `hipStreamEndCapture` / `hipGraphInstantiate` / `hipGraphLaunch`, implemented in separate file `streams_graph.cpp` (kept separate from `streams.cpp` to avoid bloat), using a fork/join event pattern across the 4 streams so `hipStreamEndCapture` sees one connected DAG instead of 3 dangling branches.
  - Two real bugs found/fixed during implementation: (1) segfault from using `forkEvent`/`doneEvent[]` in `hipEventRecord`/`hipStreamWaitEvent` without ever calling `hipEventCreate` on them — uninitialized `hipEvent_t` handles passed straight into the HIP runtime, crashing immediately inside capture; (2) captured chunk loop was initially bounded by `NUM_STREAMS` (4) instead of `NUM_CHUNKS` (16), so the graph only ever replayed 1/4 of the pipeline.
  - Benchmark (N=2^25, 16 chunks/4 streams, 100 iterations after fixes): graph replay (`hipGraphLaunch` loop) = 1418.62ms total (14.19ms/iter) vs raw API chunk-loop replayed directly = 1139.36ms total (11.39ms/iter). **Graph replay is ~25% slower, not faster.**
  - Conclusion: this pipeline is PCIe-bandwidth-bound (see the chunked-vs-naive finding above), not CPU-dispatch-bound — the CPU overhead HIP Graphs amortize (avoiding ~48 separate API calls/iteration) is on the order of tens of microseconds, negligible next to multi-millisecond transfer time, so there's no dispatch-overhead win available to capture on this workload. Worse, the fork/join event handshake needed to pull all 4 streams into one capturable DAG gets re-executed on every single `hipGraphLaunch`, adding real per-replay cross-stream synchronization cost that the raw back-to-back loop never pays — the likely source of the regression. HIP Graphs would help on a workload with many *cheap* GPU ops dominated by CPU dispatch cost, not this one.
  - `rocprofv3 --sys-trace` (Perfetto/pftrace format) confirmed correct behavior: each stream shows 4 kernel dispatches per graph replay (chunks assigned round-robin via `chunkIdx % NUM_STREAMS`) × 100 replays = 400 dispatches/stream — expected from the chunk-to-stream assignment, not a bug. To separate the graph-replay window from the raw-loop baseline window in the same trace: search the host API track for `hipGraphLaunch` (present only in the graph phase, ~100 slices, tightly clustered); the baseline phase has zero `hipGraphLaunch` calls and instead shows ~4800 individual `hipMemcpyAsync`/kernel-launch slices. A CPU-only gap with no GPU activity (the host-side verification loop scanning `h_c`) marks the boundary between the two phases.

**Phase 4 complete** — all 4 checkboxes done.
- [x] Profile: `rocprofv3 --sys-trace -- ./streams` (note the `--` before the binary — `--sys-trace` takes an optional bool value, so without `--` it swallows the binary path as that value and fails with `ValueError: invalid truth value ./streams`), confirm compute/transfer overlap visually. Result: **chunked pipeline is slower than naive, and it's not primarily a lack-of-overlap problem.**
  - Benchmark (N=2^25, MI210): chunked (16 chunks/4 streams) = 20.5ms, naive single-shot = 14.4ms.
  - Chunk-count sweep confirms host dispatch overhead dominates, not transfer-hiding: chunked time scales almost linearly with chunk count (4→14.8ms, 8→16.9ms, 16→19.7ms, 32→21.5ms) while naive stays flat ~14.3ms. Even at 4 chunks, chunked never beats naive.
  - `rocprofv3` sqlite trace (`rocpd_kernel_dispatch`/`rocpd_memory_copy` tables, queried via `python3 sqlite3` — no `sqlite3` CLI installed) shows two distinct problems:
    1. **Cold-start serialization**: the first 4 chunks (one per stream) run in strict lockstep with *zero* overlap — each chunk's H2D(~300us)+kernel(~27us) is followed by a ~3ms stall before its D2H even starts, and the next chunk's H2D doesn't begin until the previous chunk's D2H finishes. This ~3.5ms/chunk cold-start tax across the first round (~14ms) is a large chunk of the total 20ms runtime.
    2. **Bandwidth-bound, not engine-bound, once overlap does kick in**: from chunk 5 onward, multiple streams' copies do run concurrently (3-4 overlapping `hipMemcpyAsync` calls visible in the trace), so the earlier DMA-engine-count hypothesis was too pessimistic — but each individual copy's duration balloons ~3-4x (300us → 900-1200us) when run concurrently with others. This is classic PCIe-bandwidth contention: concurrent copies share the same physical link rather than parallelizing it, so total transfer time doesn't improve even when overlap is genuinely happening.
  - Conclusion: there's too little compute per chunk to hide transfer latency behind (confirmed), *and* the chunking itself pays real host-dispatch and queue cold-start costs that the naive version avoids entirely. HIP Graph capture (next TODO) targets the dispatch-overhead piece specifically, not the PCIe-bandwidth piece.
  - **Follow-up fix, confirmed**: root cause of the cold-start tax was traced via `rocpd_region` (HIP API call durations) to lazy per-stream, per-direction hardware copy-queue creation inside ROCm — `hipStreamCreate()` only sets up a stream's compute queue; the first H2D and first D2H `hipMemcpyAsync` on each stream separately pay ~3.6-4ms to lazily stand up that stream's copy queue, dropping to 8-30us afterward. Fix: added a warm-up pass that runs the full chunk loop once (touching all 4 streams) before `hipEventRecord(start, 0)`. Result: **chunked = 14.21ms, naive = 14.37ms — now essentially tied**, confirming the cold-start tax (not lack of overlap, not bandwidth) was the dominant cost before the fix; the remaining PCIe-bandwidth-contention effect caps the upside at "matches naive" rather than "beats naive" for this workload (too little compute per chunk to hide transfer time behind).

## Phase 5: Matrix Cores, MFMA, Math Libraries (Days 12-14)
Goal: tap CDNA Matrix Core TFLOPs via intrinsics and tuned GEMM libs.

Read: Ch. Matrix Core Instructions (MFMA/WMMA) & Compute Unit Occupancy
Run: `Libraries/rocBLAS/gemm`, `Libraries/hipBLASLt`

- [x] Baseline GEMM GFLOPS/TFLOPS via rocBLAS — **blocked on the MI210 box** (`hipMallocAsync`'s VMM allocator fails `hsa_amd_vmem_address_reserve` because the out-of-tree `amdgpu-dkms` driver matching this ROCm 7.1 userspace was removed, leaving the generic in-tree kernel module whose KFD ioctl surface doesn't support rocBLAS's VMM reservation path; root-caused via `AMD_LOG_LEVEL=4` trace, not a code/GPU-memory issue, 68.5GB free confirmed). Fix on this box requires `sudo apt-get install --reinstall amdgpu-dkms` + reboot — not pursued, shared machine, needs coordination.
  - **Resolved by running on a separately-reserved MI300A node instead** (internal GPU cluster node, SLURM job, `gfx942`): confirmed `amdgpu-dkms` is properly installed there (vs. removed on the MI210 box) — this directly confirms the MI210 diagnosis was an environment/driver issue, not a code bug. That node's default `/opt/rocm` is a pared-down custom build missing `rocblas.h`/HIP dev headers, so built against a full ROCm 7.2 install from a cluster-wide module path instead: `hipcc --offload-arch=gfx942 -O3 rocblas_gemm_bench.cpp -o rocblas_gemm_bench -I$ROCM_PATH/include -L$ROCM_PATH/lib -lrocblas -Wl,-rpath,$ROCM_PATH/lib`.
  - **Result: 62,135 GFLOPS (≈62.1 TFLOPS)**, FP32 `rocblas_sgemm`, M=N=K=4096, 50 iterations, alpha=1/beta=0. No VMM error, ran cleanly.
  - **Size sweep** (M=N=K, same box/build): N=512→26.9 TFLOPS, 1024→53.2, 2048→98.2, 4096→62.2 (dip), 8192→112.2. The N=4096 dip reproduced identically across 4 reruns — rules out noisy-neighbor contention (node is shared with other SLURM jobs; contention would vary run-to-run) and confirms a deterministic rocBLAS/Tensile kernel-selection cliff: the library picks a worse-fitting tuned "solution" for that exact shape than for its neighbors, a known phenomenon in heuristically-tuned GEMM libraries, not a bug.
  - **Roofline for this GEMM** (MI300A, sourced from AMD's official datasheet: FP32 Matrix peak 122.6 TFLOPS, HBM3 bandwidth 5.3 TB/s → matrix-core ridge ≈ 23.1 FLOPs/byte). N=512, assuming on-chip reuse (LDS/register blocking, single read of each A/B element + single C write): bytes = 3×(512×512×4B) = 3,145,728 → AI = 268,435,456/3,145,728 ≈ **85.3 FLOPs/byte** → compute-bound (~3.7x past ridge). Same FLOPs with *zero* on-chip reuse (every multiply-add re-fetches A/B straight from HBM): bytes ≈ 1.07GB → AI ≈ **0.25 FLOPs/byte** → deeply memory-bound — a ~340x swing in AI for identical math, purely from the implementation's memory-access pattern. Confirmed empirically: the naive-AI bandwidth-bound ceiling would cap throughput at ~1.3 TFLOPS, but measured was 26.9 TFLOPS at N=512 — proof rocBLAS's kernel is in fact doing on-chip blocking, not naive re-fetching.
- [x] Explore `__builtin_amdgcn_mfma_*` intrinsics (gfx90a): `mfma_basic.cpp` — single-wavefront, single-tile `__builtin_amdgcn_mfma_f32_16x16x16f16`, 16x16x16 FP16->FP32, K=16 single pass (no accumulation loop). Confirmed plain HIP (`hipMalloc` + MFMA builtins, no rocBLAS) runs fine on this box, isolating the above blocker to rocBLAS's VMM allocator path specifically.
  - Fragment layout derived from first principles, generalizing the FP64 `MfmaCdna2F64Policy::load_a`/`load_b` pattern (`matrix_multiply_cdna2_mfma.hip`) from scalar-per-lane-plus-4x-loop to vector-per-lane-no-loop: lane split `g = lane/16` (4 groups), `p = lane%16`. A (row-major M×K): row = p, K = 4g+k. B (row-major K×N, not transposed): K = 4g+k (row), col = p. Accumulator scatter: output row = 4g+r, col = p.
  - Result: **PASS, exact match (max abs diff = 0)**, confirmed stable across 5 runs.
- [x] Classify kernels as memory-bound vs compute-bound using roofline reasoning from the optimization guide
  - No real roofline chapter in this `amd-rocm-optimization-guide` checkout (the `:ref:`roofline_model`` cross-reference in `matrix-multiply-optimization.rst:102` is dangling, no target defined; no MI210 peak TFLOPS/bandwidth figures anywhere in-repo). Used public AMD MI210 datasheet numbers instead (external, not in-repo): 104 CUs @ 1700 MHz, ~22.6 TFLOPS peak FP32 vector, ~181 TFLOPS peak FP16 matrix-core, ~1.6 TB/s peak HBM2e bandwidth → vector ridge point ≈ 22.6e12/1.6e12 ≈ **14 FLOPs/byte**; matrix-core ridge point ≈ 181e12/1.6e12 ≈ **113 FLOPs/byte**.
  - **`vecAdd`**: 1 FLOP, 12 bytes (2 reads + 1 write, no reuse) → AI ≈ 0.083 FLOPs/byte → deeply memory-bound (~170x below vector ridge). Bandwidth-bound ceiling ≈ 133 GFLOPS vs 22.6 TFLOPS peak. (At N=2^20 the kernel is more likely launch-latency-bound than actually bandwidth-saturated — Phase 3's N=4096 transpose numbers are the better empirical confirmation of hitting the memory-bound ceiling in practice.)
  - **`reduceLDS`**: only the first load touches global memory once per element, and only one write happens per 256-element block (tree-reduction adds operate on already-resident LDS data — genuine reuse). AI = 255/(256×4B read + 4B write) ≈ 0.248 FLOPs/byte — ~3x higher than `vecAdd`, still far below the 14 ridge, so still memory-bound, just less extremely.
  - **`transpose`**: AI = 0 (pure data movement, zero arithmetic). The naive→tiled→padded progression (150→507→581 GB/s, Phase 3) has AI=0 throughout — the win is % of peak bandwidth achieved via coalescing, not arithmetic intensity. LDS doesn't reduce total bytes moved here; it fixes coalescing (the index-flip happens on-chip, where only bank conflicts risk — fixed by padding — instead of a strided/scattered global write).
  - **`mfma_basic`** (single 16×16×16 tile, K=16, no accumulation loop, no LDS staging): FLOPs = 2×16×16×16 = 8192; bytes = A(256×2B fp16) + B(256×2B fp16) + D(256×4B fp32, write-once) = 512+512+1024 = 2048 → AI = 4 FLOPs/byte. Far higher than the vector kernels, but still well below the matrix-core ridge (113) — because a single isolated tile has no reuse.
    - K-loop variant (same 16×16 output, K=128, 8 MFMA calls accumulating in registers, D written once): FLOPs=65536, bytes=A(4096)+B(4096)+D(1024, write-once)=9216 → AI ≈ 7.1. Register accumulation only amortizes the **C/D** term (collapses 8× read-modify-write round-trips, 16384B, down to one 1024B write — without it AI would be ≈2.67, worse than the single-tile case); it cannot reduce A/B bytes because each K-slice is genuinely new data, never re-read.
    - M/N-blocking variant (4× 16×16 output tiles = 32×32 output, same K=128, A row-blocks/B col-blocks shared across the 2 output tiles that need them instead of reloaded per-tile): FLOPs=262144, bytes=2×4096(A)+2×4096(B)+4×1024(D)=20480 → AI ≈ 12.8, nearly double the no-block-reuse case (7.1) for the same FLOPs — confirms AI scales with the output tile grid's reuse, not the K-loop. Production GEMM kernels (rocBLAS/CK) stack both axes — LDS-staged M/N blocking (large tiles, e.g. 128×128+) to amortize A/B traffic, plus register-accumulated K-loops to amortize C/D traffic — which is how real kernels approach the 113 ridge; this course's `mfma_basic.cpp` intentionally has neither, to isolate learning the bare intrinsic.
  - Streams/graph kernels (Phase 4) judged out of scope for this checkbox — those are about overlap/dispatch overhead, not compute vs. memory boundedness.

**Phase 5 complete** except the rocBLAS baseline, which remains environment-blocked (see checkbox above) pending a system-level decision on reinstalling `amdgpu-dkms`.

---

## Phase 6: Atomics & Occupancy (Days 15-17)
Goal: understand atomic-contention cost, and reason about occupancy as a quantifiable tuning lever (API-reported, not guessed).

Read: https://rocm.docs.amd.com/projects/HIP/en/latest/doxygen/html/group___occupancy.html
Run:
- `../MLSE.LIB.Git.Training-master/004_cooperation_between_threads/lecture_examples/histo.cpp` — `FauxHisto` (racy `dBins[myBin]++`) vs `SimpleHisto` (`atomicAdd`); first atomics exposure in this curriculum, Phases 1-5 never used them.
- `../MLSE.LIB.Git.Training-master/015_latency_and_occupancy/` — `ex1_latency.cpp`, `ex2_occupancy.cpp`, `ex3_vadd.cpp` (Boost program_options CLI, e.g. `./ex1_latency --N $((2**20))`).

- [x] Run `FauxHisto` enough times to see wrong/nondeterministic bin counts from the race; fix by switching to `SimpleHisto`'s `atomicAdd`; measure throughput vs bin count (16 bins = heavy contention per bin vs e.g. 256 bins) to quantify the atomic-serialization cost — done in `histo_bench.cpp`: race demo confirms nondeterministic lost updates (sum well under 65536, varies run to run); `benchmarkHisto` sweeps binCount {16,64,256,1024,4096} at arraySize=2^26, correctness-verified against a host reference; timing trend confirms smaller binCount = more atomic contention = slower (10.25ms @ 16 bins down to 1.45ms @ 4096 bins)
- [x] `ex1_latency`: measure empty-kernel launch latency as a function of block size and LDS usage — done in `latency_bench.cpp`: blockSize sweep {32..1024} and ldsBytes sweep {0,4096,16384,32768,65536} at N=1, both come out flat (~1.4us/launch). Confirmed via a throwaway oversubscribed-grid test (6656 blocks, 104 CUs) that the LDS flatness isn't a bug — an empty-body kernel finishes instantly regardless of concurrent block residency, so there's no "wait for a CU slot" cost for LDS-driven occupancy limits to show up in. The occupancy effect needs either the API-based approach (`ex2_occupancy`) or a real workload with measurable duration (`ex3_vadd`) to actually observe.
- [x] `ex2_occupancy`: on a hand-written vector-add kernel, use `hipOccupancyMaxActiveBlocksPerMultiprocessor` / `hipOccupancyMaxPotentialBlockSize`; cross-check the API's reported occupancy against `hipcc --save-temps` (.s file register counts) and `-Rpass-analysis=kernel-resource-usage`; also probe the max-threads-per-block ceiling and launch-bounds behavior — done in `occupancy_bench.cpp`:
  - `vecAdd` correctness-verified vs host reference.
  - `hipOccupancyMaxActiveBlocksPerMultiprocessor` swept over blockSize {32..1024} (ldsBytes=0) and over ldsBytes {0,4096,16384,32768,65536} (blockSize=256). blockSize sweep hits occupancy frac 1.0 (fully saturated, maxThreadsPerCU=2048) for every blockSize except 32 (frac 0.5 — see wavefront-packing note below). LDS sweep confirms the expected drop as LDS-per-block eats the 64KB/CU budget: frac 1.0 → 1.0 → 0.5 → 0.25 → 0.125 at 0/4096/16384/32768/65536 bytes — this is the occupancy signal `ex1_latency`'s timing-based LDS sweep couldn't show (direct resource-budget query vs. a zero-work timing measurement).
  - `hipOccupancyMaxPotentialBlockSize` recommended blockSize=1024, minGridSize=208 at ldsBytes=0.
  - Deliberate `maxThreadsPerBlock+1` launch (2049 on this box, no HIP_CHECK abort) returned `hipErrorInvalidConfiguration` ("invalid configuration argument"), confirming the runtime hard-rejects over-the-ceiling launches rather than clamping silently.
  - `__launch_bounds__(256,4)` variant (`vecAddBounded`): launched fine at blockSize=256 (matches bound); launched at blockSize=512 (2x bound) reliably failed, but the *error type* was order-dependent across runs — `hipErrorInvalidConfiguration` (sync pre-flight rejection) when tried cold, `hipErrorLaunchFailure`/"unspecified launch failure" (async, GPU actually faulted mid-execution) when preceded by a successful 256 launch in the same process. Either way, exceeding the declared launch_bounds max is never silently tolerated — confirms it's enforced, not just an optimizer hint.
  - Cross-checked `-Rpass-analysis=kernel-resource-usage` against the API: `vecAdd` reports `TotalSGPRs:17, VGPRs:10, LDS:0, Occupancy[waves/SIMD]:8`. Derived from the API's own data (blockSize=256: numBlocks=8 × 256 threads = 2048 = maxThreadsPerCU → 2048/64=32 waves/CU → ÷4 SIMD/CU = 8 waves/SIMD) that this *is* the hardware's absolute per-SIMD ceiling — the compiler's number and the API's fraction=1 results are the same fact in different units (vecAdd's register footprint is so light it never bottlenecks occupancy). The one exception, blockSize=32 (frac 0.5, numBlocks=32), isn't a register limit either — it's wavefront-packing: a 32-thread block still occupies one full 64-lane wavefront slot (half idle), so blocks/CU is capped by max-wavefronts/CU (32) rather than max-threads/CU: confirmed by blockSize=64 (exactly 1 full wavefront/block) measuring numBlocks=32, frac=1.0, no wasted lanes.
- [ ] `ex3_vadd`: inflate LDS usage in vecAdd to deliberately drop occupancy, measure the resulting perf curve — ties back to Phase 2/3 LDS kernels (`reduction.cpp`, `transpose.cpp`) which never varied LDS footprint to probe this tradeoff

## Phase 7: Floating-Point Precision & Cross-Lane Data Movement (Days 18-20)
Goal: two self-contained half-day topics bundled together — numerical precision limits, and the DPP/swizzle/bpermute toolbox beyond the `__shfl_down` already used in Phase 2.

Read: `../MLSE.LIB.Git.Training-master/006_fp_arithmetic/README.md` (Basel problem), `../MLSE.LIB.Git.Training-master/012_cross_lane_exercise/readme.md` + inline comments in `cross_lane_example.cpp` (goals section: LDS/swizzle/dpp/bpermute methods)
Run: `006_fp_arithmetic/ex1_single_thread.cpp`, `ex2_multithread.cpp` (+ your own ex3/ex4 reversed-summation variants); `012_cross_lane_exercise/cross_lane_example.cpp` (`./cross_lane_example <0-3>`, build with `--save-temps` to inspect emitted DPP/swizzle instructions)

- [ ] Ex1: single-thread FP32 sum of $\sum 1/x^2$ vs FP64 reference — find the *n* where error plateaus, explain why (once the running sum's magnitude dwarfs the next term, the FP32 mantissa can't represent the addition — the term is rounded away to zero)
- [ ] Ex2: multithread partial-sum-then-reduce version — compare relative error vs single-thread (different summation/reduction order changes accumulated rounding)
- [ ] Ex3/Ex4: reversed summation (small terms first) for both single- and multi-thread — explain the accuracy improvement (summing small-to-large keeps each addition's two operands closer in magnitude, reducing information loss per step)
- [ ] Implement all 4 cross-lane methods (LDS, `__builtin_amdgcn_ds_swizzle`, DPP, `__builtin_amdgcn_ds_bpermute`) for the "swap neighbor lanes, +1" exercise; validate each; benchmark all 4, then rerun at 1000 trials and note how the ranking changes (if it does)
- [ ] Answer the readme's food-for-thought questions in your own words: why the double (8-byte) case still works (compiler splits hi/lo 32-bit halves across two registers per lane, each half moved independently), and why the f16 neighbor-swap case needs `__builtin_amdgcn_perm` instead of cross-lane ops (the two f16 elements already share one lane — the data movement needed is intra-lane, not cross-lane)

## Phase 8: hipRTC & Deliberate Debugging Practice (Days 21-22)
Goal: runtime kernel compilation, and fast triage of HIP's distinct failure modes (segfault vs host-side assert vs silent wrong-answer).

Read: `../MLSE.LIB.Git.Training-master/007_hiprtc/README.md`; https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html
Run: `007_hiprtc/transpose_main.cpp` + `transpose_kernel.h`; `008_debugging/MatAdd_1_GPUSegFault.cpp` through `MatAdd_4_BigData.cpp` (reference fix in `MatAddFinal.cpp` — don't open it until you've diagnosed each one yourself)

- [ ] Convert `do_transpose` from a `hipcc`-compiled kernel to hipRTC: `hiprtcCreateProgram` → `hiprtcCompileProgram` → `hiprtcGetCode` → `hipModuleLoadData` → `hipModuleGetFunction` → `hipModuleLaunchKernel`. Watch for C++ name mangling — give the kernel `extern "C"` linkage if `hipModuleGetFunction` can't find it. No type safety on launch args here (unlike `<<<>>>`), so double-check each argument's type/size manually.
- [ ] Diagnose and fix `MatAdd_1_GPUSegFault.cpp` independently (don't peek at `MatAddFinal.cpp` first)
- [ ] Diagnose and fix `MatAdd_2_CPUAssert.cpp` independently
- [ ] Diagnose and fix `MatAdd_3_ArraySize.cpp` independently
- [ ] Diagnose and fix `MatAdd_4_BigData.cpp` independently
- [ ] Only after fixing all 4 yourself, diff each against `MatAddFinal.cpp` to confirm the same root cause was found

## Phase 9: Advanced MFMA — Tiling, Datatypes, Layouts (Days 23-25)
Goal: close the gap flagged when `mfma_basic.cpp` was written in Phase 5 — that kernel was intentionally a single isolated 16x16x16 tile with no M/N output-tile blocking and no K-loop register accumulation. This phase builds the real pattern and remeasures the AI numbers computed analytically back in Phase 5 (4 → 7.1 → 12.8 FLOPs/byte) as actual throughput.

Read: `../MLSE.LIB.Git.Training-master/011_mfma_exercise/readme.md` (exercises 2-4 + food-for-thought on multi-wave/multi-block-per-wave mapping); https://github.com/ROCm/amd_matrix_instruction_calculator (instruction layout reference, referenced in the readme)
Run: `011_mfma_exercise/01_simple_hgemm.cpp` → `04_simple_hgemm_16x16.cpp` progression (`hipcc <file>.cpp -o <name> -DNDEBUG=1`)

- [ ] 01: build/run as-is (BlockMNK=16x16x16, layoutsABC = col/row/col), confirm it validates, understand the baseline fragment layout
- [ ] 02: modify to BlockMNK=(32,32,8), validate
- [ ] 03/04: add FP32 support at BlockMNK=(16,16,4); separately, rewrite for layoutsABC = row/row/row *without* LDS; validate both
- [ ] Extend your own `mfma_basic.cpp` from Phase 5 with the K-loop register-accumulation and M/N output-tile blocking ideas that were only reasoned about analytically before (AI 4 → 7.1 → 12.8 FLOPs/byte) — actually implement the 32x32 (4-tile-output) version and measure real GFLOPS, not just AI
- [ ] Answer the readme's multi-wave (256-thread block, 4 waves) mapping question in your own words: thread-id mod 64 to re-derive the lane id, and how waves sharing a workgroup row/column can co-load A/B into LDS instead of each wave reloading independently

## Phase 10 (Capstone): GPU Merge Sort (Days 26-29)
Goal: integrate LDS, cooperation between threads, coalescing/bank-conflict avoidance, and occupancy into one real sorting algorithm — then compare your design against a production-tuned reference (`../mergesort`) you deliberately avoid reading until your own version is correct.

Primary exercise — design and implement a two-kernel merge sort from scratch, **without reading `../mergesort/src/merge_sort_optimal.cpp` until your own version passes correctness**:
- Kernel 1: sort fixed-size chunks in LDS (bitonic sort or odd-even merge sort within a block), chunk size bounded by the SMEM budget established in Phase 1's `device_query` run (64 KB/block on this MI210 — note `../mergesort`'s `TARGET_MI300` branch also targets 64 KB, so that's the relevant reference branch here, not the larger-SMEM branch tuned for newer hardware)
- Kernel 2: iterative global merge passes, doubling the sorted-run length each pass (classic bottom-up merge sort), one kernel launch per level
- Correctness: verify against host `std::sort` (full compare or checksum) before any benchmarking
- Benchmark: FP32 keys, N=2^26 and N=2^28, 2 warm-up + 10 timed runs (same methodology as `../mergesort/README.md`), report ms and GElements/s

- [ ] Your from-scratch two-kernel merge sort, correctness-verified
- [ ] Benchmark your version at both sizes
- [ ] Compare against rocPRIM's `merge_sort` (either `rocm-examples/Libraries/rocPRIM` or a thin wrapper like `../mergesort/src/merge_sort_clean_rocm.cpp`) at the same sizes
- [ ] Now read `../mergesort/src/merge_sort_optimal.cpp` and identify every technique it uses that yours doesn't: the fetch-next/merge-current/write-previous tile pipeline, `K1_HOPS` (multiple chunks sorted per block), register-held last-level merge outputs (`K1_IN_REGS`/`K2_IN_REGS`) to amortize global read-modify-write traffic, and the per-target SMEM-budget branch for different hardware generations
- [ ] Pick one technique from the reference and retrofit it into your own implementation; remeasure
- [ ] Write a short comparison table — your naive version, your retrofitted version, rocPRIM, and `merge_sort_optimal` — same N, same GPU, same methodology

---

## Open questions / running notes
(append as they come up)
