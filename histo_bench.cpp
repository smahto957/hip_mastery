#include <hip/hip_runtime.h>

#include <iostream>
#include <random>
#include <vector>

#define HIP_CHECK(call)                                                                \
    do {                                                                               \
        hipError_t err = call;                                                         \
        if (err != hipSuccess) {                                                       \
            std::cerr << "HIP Error: " << hipGetErrorString(err)                       \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;           \
            std::exit(EXIT_FAILURE);                                                   \
        }                                                                               \
    } while (0)

// Reference kernels, verbatim from
// MLSE.LIB.Git.Training-master/004_cooperation_between_threads/lecture_examples/histo.cpp
__global__ void FauxHisto(unsigned int *dBins, const int *dIn, const int binCount) {
    int myId = threadIdx.x + blockDim.x * blockIdx.x;
    int myItem = dIn[myId];
    int myBin = myItem % binCount;
    dBins[myBin]++;
}

__global__ void SimpleHisto(unsigned int *dBins, const int *dIn, const int binCount) {
    int myId = threadIdx.x + blockDim.x * blockIdx.x;
    int myItem = dIn[myId];
    int myBin = myItem % binCount;
    atomicAdd(&(dBins[myBin]), 1);
}

// TODO: run FauxHisto once on a small input (reuse the original demo's
// arraySize=65536, binCount=16) and print the bin counts. Confirm they don't
// sum to 65536 / each come out short of the expected 4096/bin — that's the
// lost-update race, not a bug in your code.

// TODO: write a timed benchmark function, something like:
//   double benchmarkHisto(int arraySize, int binCount, int blockSize, int iters)
// that:
//   - generates `arraySize` random ints on the host (std::mt19937 is fine;
//     the kernels bin via `% binCount` so the actual value range doesn't matter)
//   - hipMallocs dIn/dBins, copies input once
//   - launches SimpleHisto with grid = arraySize / blockSize (pick blockSize
//     independent of binCount, e.g. 256 -- see note above)
//   - does ONE untimed warm-up launch before timing (Phase 3/4 lesson: the
//     first kernel launch in a process eats GPU warm-up/context-init cost)
//   - times `iters` launches with hipEvent_t start/stop, hipEventElapsedTime
//   - returns avg ms per launch
//   - frees device memory

// TODO: in main(), sweep binCount over something like {16, 64, 256, 1024, 4096}
// at a fixed large arraySize (e.g. 1 << 26, so the kernel runtime is long
// enough to measure reliably -- 65536 elements is too small to show a signal).
// Print binCount vs avg ms, and look for the expected trend: smaller binCount
// -> more atomic collisions per address -> slower.

// TODO (optional correctness check): for one binCount, compute the expected
// histogram on the host and compare against SimpleHisto's device result --
// should match exactly, unlike FauxHisto.

int main() {
    // TODO: call your race demo, then your timed sweep, print results.
    return 0;
}
