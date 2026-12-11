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

// Plain vector-add, grid-stride loop (same shape as vec_add.cpp's scalar
// version). No LDS used here -- LDS inflation to deliberately tank occupancy
// is ex3_vadd's job, not this file's. Here, LDS is only ever a hypothetical
// "what if" number fed to the occupancy *query* APIs below, not something the
// kernel body touches.
__global__ void vecAdd(const float *a, const float *b, float *c, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        c[i] = a[i] + b[i];
    }
}

// TODO: a second variant with __launch_bounds__(maxThreads, minBlocksPerMP)
// attached, e.g.:
//   __global__ void __launch_bounds__(256, 4) vecAddBounded(...)  { same body }
// __launch_bounds__ tells the compiler "optimize register allocation so that
// at most 256 threads/block will ever be launched, and try to keep at least
// 4 blocks resident per CU simultaneously" -- it's a compile-time hint that
// changes how many VGPRs/SGPRs the compiler is willing to spend per thread
// (fewer registers/thread = more concurrent threads fit in the register
// file = higher occupancy, at the cost of possibly spilling registers to
// memory if the kernel actually needed more).
__global__ void __launch_bounds__(256,4) vecAddBounded(const float *a, const float *b, float *c, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        c[i] = a[i] + b[i];
    }
}
//
// TODO (exploration, don't look up the answer first): deliberately launch
// vecAddBounded with a blockSize LARGER than the declared bound (e.g. 512
// when the bound says 256) and see what happens. Does it refuse to launch?
// Silently run anyway? Something else? Form a guess, then confirm with a
// real run.

void probeLaunchBounds(){
    const int N = 1024; // ~1M elements
    const size_t bytes = N * sizeof(float);

    // TODO: Allocate and initialize host vectors h_a, h_b, h_c (std::vector<float>)
    // Fill h_a and h_b with known values so you can verify the result on host.
    std::vector<float> h_a(N, 2.0f);
    std::vector<float> h_b(N, 3.0f);
    std::vector<float> h_c(N, 4.0f);

    // TODO: Allocate device buffers d_a, d_b, d_c with hipMalloc. Check every call.
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    HIP_CHECK(hipMalloc(&d_A, bytes));
    HIP_CHECK(hipMalloc(&d_B, bytes));
    HIP_CHECK(hipMalloc(&d_C, bytes));

    // TODO: Copy h_a -> d_a and h_b -> d_b with hipMemcpy (hipMemcpyHostToDevice). Check every call.
    HIP_CHECK(hipMemcpy(d_A, h_a.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_b.data(), bytes, hipMemcpyHostToDevice));

    const int block_size_1 = 256;
    const int grid_size_1 = (N + block_size_1 - 1) / block_size_1;
    vecAddBounded<<<grid_size_1, block_size_1>>>(d_A, d_B, d_C, N);
    hipError_t err_1 = hipGetLastError();
    if (err_1 != hipSuccess) {
        std::cout << "probeLaunchBounds : blockSize " << block_size_1
                << " -> " << hipGetErrorString(err_1) << std::endl;
    } else {
        HIP_CHECK(hipDeviceSynchronize());
        std::cout << "probeLaunchBounds : blockSize " << block_size_1 << " -> launched OK" << std::endl;
    }

    // TODO: Choose block_size and grid_size, e.g.:
    const int block_size = 512;
    const int grid_size = (N + block_size - 1) / block_size;
    vecAddBounded<<<grid_size, block_size>>>(d_A, d_B, d_C, N); 
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::cout << "probeLaunchBounds : blockSize " << block_size
                << " -> " << hipGetErrorString(err) << std::endl;
    } else {
        HIP_CHECK(hipDeviceSynchronize());
        std::cout << "probeLaunchBounds : blockSize " << block_size << " -> launched OK" << std::endl;
    }
    //HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
}
// TODO: write a correctness check:
//   - generate small host a/b vectors, compute c_ref on host
//   - hipMalloc + hipMemcpy a/b, launch vecAdd, copy c back, compare vs c_ref
//   - do this once, un-timed, before any of the occupancy probing below
void checkCorrectness(){
    const int N = 1024; // ~1M elements
    const size_t bytes = N * sizeof(float);

    // TODO: Allocate and initialize host vectors h_a, h_b, h_c (std::vector<float>)
    // Fill h_a and h_b with known values so you can verify the result on host.
    std::vector<float> h_a(N, 2.0f);
    std::vector<float> h_b(N, 3.0f);
    std::vector<float> h_c(N, 4.0f);

    // TODO: Allocate device buffers d_a, d_b, d_c with hipMalloc. Check every call.
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    HIP_CHECK(hipMalloc(&d_A, bytes));
    HIP_CHECK(hipMalloc(&d_B, bytes));
    HIP_CHECK(hipMalloc(&d_C, bytes));

    // TODO: Copy h_a -> d_a and h_b -> d_b with hipMemcpy (hipMemcpyHostToDevice). Check every call.
    HIP_CHECK(hipMemcpy(d_A, h_a.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_b.data(), bytes, hipMemcpyHostToDevice));

    // TODO: Choose block_size and grid_size, e.g.:
    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;
    vecAdd<<<grid_size, block_size>>>(d_A, d_B, d_C, N); 
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_c.data(), d_C, bytes, hipMemcpyDeviceToHost));
    // TODO: Verify h_c against expected values on the host (loop + compare, e.g. with a tolerance
    // if using floats). Print PASS/FAIL.
    bool success = true;
    for(int i=0;i<N;i++){
        if(h_c[i] != 5.0f){
            std::cerr << "checkCorrectness : Verification failed at index " << i << ": " << h_c[i] << std::endl;
            success = false;
            break;
        }
        if(i == (N-1)){
            std::cout << " checkCorrectness : Success " << std::endl;
        }
    }

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
}
// TODO: write a function that sweeps blockSize over {32, 64, 128, 256, 512,
// 1024} and, for each, calls:
//   int numBlocks = 0;
//   HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, vecAdd,
//                                                           blockSize,
//                                                           dynamicSMemBytes));
// Note vecAdd is passed directly (HIP has a template overload that accepts
// the kernel name itself -- no function-pointer cast needed).
// Print blockSize vs numBlocks (active blocks/CU), and also convert to
// occupancy-as-a-fraction: (numBlocks * blockSize) / maxThreadsPerCU, where
// maxThreadsPerCU you can hardcode from device_query's output or re-query via
// hipGetDeviceProperties (prop.maxThreadsPerMultiProcessor).
void sweepOccupancyByBlockSize(int ldsBytes){
    int numBlocks = 0;
    int deviceId = 0;
    hipDeviceProp_t prop;
    hipError_t err = hipGetDeviceProperties(&prop, deviceId);
    
    int maxThreadsPerCU = prop.maxThreadsPerMultiProcessor;
    for(int i=32; i<=1024; i=i<<1){
        HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, vecAdd, i, ldsBytes));
        std::cout << " sweepOccupancyByBlockSize : blocksize : " << i << " , numBlocks (active blocks/CU) : " << numBlocks << " , occupany frac : " << (numBlocks * i)/static_cast<float>(maxThreadsPerCU) << std::endl;
    }
}
//
// TODO: repeat the same sweep but varying dynamicSMemBytes instead (e.g.
// {0, 4096, 16384, 32768, 65536} at a fixed blockSize like 256) -- this is
// where you should actually SEE numBlocks drop as LDS-per-block grows and
// eats into the 64KB/CU budget. (Contrast with ex1_latency: that sweep
// couldn't show an LDS effect on *measured latency* because the kernel did
// no work. This is a direct API query, not a timing measurement, so it
// doesn't have that blind spot -- numBlocks should visibly drop.)
void sweepOccupancyByLds(int blockSize){
    int numBlocks = 0;
    int deviceId = 0;
    hipDeviceProp_t prop;
    hipError_t err = hipGetDeviceProperties(&prop, deviceId);
    int arr[5] = {0, 4096,16384, 32768,65536};
    int maxThreadsPerCU = prop.maxThreadsPerMultiProcessor;
    for(int i=0; i<5; i++){
        HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, vecAdd, blockSize, arr[i]));
        std::cout << " sweepOccupancyByLds : dynamicSMemBytes : " << arr[i] << " , numBlocks (active blocks/CU) : " << numBlocks << " , occupany frac : " << (numBlocks * blockSize)/static_cast<float>(maxThreadsPerCU) << std::endl;
    }

}
// TODO: call hipOccupancyMaxPotentialBlockSize once:
//   int minGridSize = 0, blockSize = 0;
//   HIP_CHECK(hipOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize,
//                                                vecAdd, dynamicSMemBytes,
//                                                0 /* no block size limit */));
// Print what it recommends. Does its recommended blockSize match whichever
// blockSize gave the best numBlocks*blockSize product in your manual sweep
// above?
void reportMaxPotentialBlockSize(int ldsBytes){
    int minGridSize = 0, blockSize = 0;

    HIP_CHECK(hipOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, vecAdd, ldsBytes, 0 /* no block size limit */));

    std::cout << " reportMaxPotentialBlockSize : minGidSize : " << minGridSize << " , blockSize : " << blockSize << " , ldsBytes : " << ldsBytes << std::endl;

}
// TODO: query prop.maxThreadsPerBlock (hipGetDeviceProperties, same call
// device_query.cpp already makes) and then deliberately launch vecAdd with
// blockSize = maxThreadsPerBlock + 1. Don't use HIP_CHECK's abort-on-error
// here -- call hipGetLastError() yourself, print the error string, and let
// the program keep running. What error do you get?
void probeMaxThreadsPerBlockOverflow(){
    const int N = 1024; // ~1M elements
    const size_t bytes = N * sizeof(float);
    int deviceId = 0;
    hipDeviceProp_t prop;
    hipError_t err = hipGetDeviceProperties(&prop, deviceId);
    int maxThreadsPerCU = prop.maxThreadsPerMultiProcessor;
    // TODO: Allocate and initialize host vectors h_a, h_b, h_c (std::vector<float>)
    // Fill h_a and h_b with known values so you can verify the result on host.
    std::vector<float> h_a(N, 2.0f);
    std::vector<float> h_b(N, 3.0f);
    std::vector<float> h_c(N, 4.0f);
        
    // TODO: Allocate device buffers d_a, d_b, d_c with hipMalloc. Check every call.
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    HIP_CHECK(hipMalloc(&d_A, bytes));
    HIP_CHECK(hipMalloc(&d_B, bytes));
    HIP_CHECK(hipMalloc(&d_C, bytes));

    // TODO: Copy h_a -> d_a and h_b -> d_b with hipMemcpy (hipMemcpyHostToDevice). Check every call.
    HIP_CHECK(hipMemcpy(d_A, h_a.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_b.data(), bytes, hipMemcpyHostToDevice));

    // TODO: Choose block_size and grid_size, e.g.:
    const int block_size = maxThreadsPerCU + 1;
    const int grid_size = (N + block_size - 1) / block_size;
    vecAdd<<<grid_size, block_size>>>(d_A, d_B, d_C, N); // warm-up, untimed
    err = hipGetLastError();
    if (err != hipSuccess) {
        std::cout << "probeMaxThreadsPerBlockOverflow : blockSize " << block_size
                << " -> " << hipGetErrorString(err) << std::endl;
    } else {
        HIP_CHECK(hipDeviceSynchronize());
        std::cout << "probeMaxThreadsPerBlockOverflow : blockSize " << block_size << " -> launched OK" << std::endl;
    }
    //HIP_CHECK(hipDeviceSynchronize());
    
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
}

int main() {
    // TODO: call your correctness check, then your two
    // hipOccupancyMaxActiveBlocksPerMultiprocessor sweeps (blockSize,
    // ldsBytes), then hipOccupancyMaxPotentialBlockSize, then the
    // maxThreadsPerBlock-overflow probe, then the launch_bounds probe.
    checkCorrectness();

    sweepOccupancyByBlockSize(0);
    sweepOccupancyByLds(256);

    reportMaxPotentialBlockSize(0);

    probeMaxThreadsPerBlockOverflow();
    probeLaunchBounds();

    return 0;
}

// After it runs, cross-check two ways (both are build-time, not runtime --
// rerun hipcc with these flags, don't change the binary's behavior):
//
// 1. Register counts via --save-temps:
//      hipcc --offload-arch=$GPU_ARCH -O3 --save-temps occupancy_bench.cpp -o occupancy_bench
//    This drops a bunch of intermediate files next to the source, including
//    a `*.s` GCN assembly file per kernel. Look for
//    `.amdhsa_next_free_vgpr` / `.amdhsa_next_free_sgpr` directives near the
//    kernel's `.amdhsa_kernel` block -- that's the register count the
//    compiler actually used. Compare vecAdd's vs vecAddBounded's.
//
// 2. Compiler-reported occupancy via -Rpass-analysis:
//      hipcc --offload-arch=$GPU_ARCH -O3 -Rpass-analysis=kernel-resource-usage \
//            occupancy_bench.cpp -o occupancy_bench
//    This prints resource-usage remarks straight to stderr at compile time
//    (VGPRs, SGPRs, LDS bytes, occupancy estimate) -- no .s file needed.
//    Does its occupancy estimate agree with what
//    hipOccupancyMaxActiveBlocksPerMultiprocessor reported at runtime for the
//    same blockSize/LDS combo?
