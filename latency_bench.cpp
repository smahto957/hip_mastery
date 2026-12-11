#include <hip/hip_runtime.h>

#include <iostream>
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

// Reference kernel, verbatim from
// MLSE.LIB.Git.Training-master/015_latency_and_occupancy/ex1_latency.cpp
// NB: this kernel contains no bugs -- it deliberately does nothing, so any
// timing you measure is pure launch/dispatch overhead, not real work.
__global__ void emptykernel() {}

// TODO: write a timed latency function, something like:
//   double measureLaunchLatency(int N, int blockSize, int ldsBytes, int iters)
// that:
//   - computes gridSize = ceil(N / blockSize)
//   - does ONE untimed warm-up launch (same warm-up lesson as histo_bench)
//     -- remember the third <<<>>> launch parameter is dynamic shared memory
//        bytes: emptykernel<<<gridSize, blockSize, ldsBytes>>>()
//   - times `iters` launches with hipEvent_t start/stop, hipEventElapsedTime
//   - returns avg ms per launch

double measureLaunchLatency(int N, int blockSize, int ldsBytes, int iters){

    int grid_size = (N + blockSize -1)/blockSize;//ceil(n / BLOCK_SIZE);

    emptykernel<<<grid_size, blockSize, ldsBytes>>>();
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    HIP_CHECK(hipEventRecord(start, 0));

    for(int i=0; i<iters;i++){
        emptykernel<<<grid_size, blockSize, ldsBytes>>>();
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsedtime = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsedtime, start, stop));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    return static_cast<double>(elapsedtime/iters);
}
// TODO: in main(), sweep blockSize over something like
// {32, 64, 128, 256, 512, 1024} at a fixed small N (e.g. N=1, ldsBytes=0) and
// print blockSize vs avg launch latency. Expect this to be mostly flat --
// launch overhead is a fixed dispatch cost, not proportional to thread count.

// TODO: separately, sweep ldsBytes over something like
// {0, 4096, 16384, 32768, 65536} at a fixed blockSize (e.g. 256) and print
// ldsBytes vs avg latency. Think about *why* this might or might not move:
// the kernel itself still does zero work regardless of LDS size, but more
// LDS reserved per block can reduce how many blocks the hardware schedules
// concurrently per CU -- that's an occupancy effect, not the empty kernel
// suddenly taking longer to run.

int main() {
    // TODO: call your two sweeps, print results.
    int N = 1;
    int ldsBytes = 0;
    int iters = 1000;
    int blockSize = 256;
    for(int i=32; i<=1024; i=i<<1){
        double elapsed_time = measureLaunchLatency(N, i, ldsBytes, iters);
        std::cout << " blockSize : " << i << " , latency : " << elapsed_time << std::endl;
    }

    int arr_sweep[5] = {0, 4096, 16384, 32768, 65536}; 
    for(int i=0; i<5; i++){
        double elapsed_time = measureLaunchLatency(N, blockSize, arr_sweep[i], iters);
        std::cout << " ldsBytes : " << arr_sweep[i] << " , latency : " << elapsed_time << std::endl;
    }

    return 0;
}
