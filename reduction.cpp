#include <hip/hip_runtime.h>

#include <cstdlib>
#include <iostream>
#include <numeric>
#include <vector>

#define HIP_CHECK(call)                                                       \
    do {                                                                     \
        hipError_t err = call;                                               \
        if (err != hipSuccess) {                                            \
            std::cerr << "HIP Error: " << hipGetErrorString(err)             \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE);                                             \
        }                                                                    \
    } while (0)

constexpr int BLOCK_SIZE = 256; // must be a power of two

// --------------------------------------------------------------------------
// Version A: LDS-based block reduction.
//
// TODO:
//   __shared__ float sdata[BLOCK_SIZE];
//   - Each thread loads one element from global memory (`in`) into sdata,
//     using a grid-stride loop if n > total number of threads so every
//     element gets added into some thread's slot first (accumulate locally
//     before writing to sdata, don't just overwrite).
//   - __syncthreads()
//   - Tree reduction in shared memory:
//       for (int s = blockDim.x / 2; s > 0; s >>= 1) {
//           if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
//           __syncthreads();
//       }
//   - Thread 0 writes sdata[0] to out[blockIdx.x] (one partial sum per block).
// --------------------------------------------------------------------------
__global__ void reduceLDS(const float* in, float* out, int n) {
    // TODO: implement as described above.
    __shared__ float sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockDim.x * blockIdx.x + tid;
    sdata[tid] = (gid < n) ? in[gid] : 0.0f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if(tid == 0){
        out[blockIdx.x] = sdata[0];
    }
}

// --------------------------------------------------------------------------
// Version B: LDS reduction down to one wavefront (64), then finish with
// __shfl_down instead of continuing __syncthreads()/LDS.
//
// TODO:
//   - Same local-load + LDS tree reduction as Version A, but stop the loop
//     once s == 32 (i.e. once only 64 threads / one wavefront remain active
//     to do the next step) instead of going all the way to s == 0.
//   - Have the first warpSize (64) threads load their value from sdata,
//     then reduce with:
//       for (int offset = warpSize / 2; offset > 0; offset /= 2) {
//           val += __shfl_down(val, offset, warpSize);
//       }
//   - No __syncthreads() needed during the shuffle phase - all lanes in a
//     wavefront execute in lockstep.
//   - Thread 0 writes the final `val` to out[blockIdx.x].
// --------------------------------------------------------------------------
__global__ void reduceShuffle(const float* in, float* out, int n) {
    // TODO: implement as described above.
    __shared__ float sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockDim.x * blockIdx.x + tid;
    sdata[tid] = (gid < n) ? in[gid] : 0.0f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    int warpSize = 64;
    if(tid < warpSize){
        float val = sdata[tid];
        for (int offset = warpSize / 2; offset > 0; offset /= 2) {
            val += __shfl_down(val, offset, warpSize);
        }
    
        if(tid == 0){
            out[blockIdx.x] = val;
        }
    }
}

// --------------------------------------------------------------------------
// Host-side driver: launches one of the kernels above to produce
// grid_size partial sums, then finishes the reduction (either with a second
// kernel launch, or by copying back and summing the small partials array on
// the host - simplest option to start with).
// --------------------------------------------------------------------------
float reduceOnDevice(const std::vector<float>& h_in, bool useShuffle) {
    const int n = static_cast<int>(h_in.size());
    const size_t bytes = n * sizeof(float);

    // TODO: hipMalloc d_in (n floats), copy h_in into it.
    float *d_in = nullptr;
    HIP_CHECK(hipMalloc(&d_in, bytes));
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), bytes, hipMemcpyHostToDevice));
    // TODO: choose grid_size = ceil(n / BLOCK_SIZE); hipMalloc d_partials
    // (grid_size floats).
    int grid_size = (n+ BLOCK_SIZE -1)/BLOCK_SIZE;//ceil(n / BLOCK_SIZE);
    float *d_partials = nullptr;
    HIP_CHECK(hipMalloc(&d_partials, grid_size * sizeof(float)));
    // TODO: launch reduceLDS or reduceShuffle depending on `useShuffle`,
    // with <<<grid_size, BLOCK_SIZE>>>(d_in, d_partials, n).
    if(!useShuffle){
        reduceLDS<<<grid_size, BLOCK_SIZE>>>(d_in, d_partials, n);
    }else{
        reduceShuffle<<<grid_size, BLOCK_SIZE>>>(d_in, d_partials, n);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> h_out(grid_size, 10.0f);
    // TODO: copy d_partials back to host (grid_size floats) and sum them
    // with std::accumulate to get the final scalar result.
    HIP_CHECK(hipMemcpy(h_out.data(), d_partials, grid_size * sizeof(float), hipMemcpyDeviceToHost));
    // TODO: hipFree d_in, d_partials.
    float sum = std::accumulate(h_out.begin(), h_out.end(), 0.0f);
    if(sum == n){
        std::cout << "Success "<< std::endl;
    }else{
        std::cerr << " Test Failing : Sum : " << sum << std::endl;
    }
    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_partials));
    return 0.0f; // placeholder
}

int main() {
    const int N = 1 << 27; // ~128M floats, per the "10^8 floats" benchmark ask

    std::vector<float> h_in(N, 1.0f); // sum should equal N

    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    HIP_CHECK(hipEventRecord(start, 0));
    float temp = reduceOnDevice(h_in, false);
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsedtime = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsedtime, start, stop));
    // TODO: time Version A (useShuffle=false) with hipEvent_t start/stop
    // (hipEventCreate, hipEventRecord, hipEventElapsedTime) around the call
    // to reduceOnDevice. Print result and elapsed ms.

    // TODO: time Version B (useShuffle=true) the same way. Print result and
    // elapsed ms.
    HIP_CHECK(hipEventRecord(start, 0));
    float temp_1 = reduceOnDevice(h_in, true);
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsedtime_v2 = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsedtime_v2, start, stop));

    // TODO: compare the two timings and print the speedup ratio.
    std::cout << "Version A timing : " << elapsedtime << " Version B timing : " << elapsedtime_v2 << std::endl;

    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    return 0;
}
