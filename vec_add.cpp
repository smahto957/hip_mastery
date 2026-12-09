#include <hip/hip_runtime.h>

#include <cstdlib>
#include <iostream>
#include <vector>

// TODO: Define CHECK_HIP(expression) as a macro that:
//   - evaluates `expression` into a hipError_t
//   - if it is not hipSuccess, prints hipGetErrorString(error), __FILE__, and __LINE__
//   - aborts the program (std::exit or abort())
//
#define HIP_CHECK(call)                                                                \
    do {                                                                               \
        hipError_t err = call;                                                         \
        if (err != hipSuccess) {                                                       \
            std::cerr << "HIP Error: " << hipGetErrorString(err)                       \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;           \
            exit(EXIT_FAILURE);                                                        \
        }                                                                              \
    } while (0)

// TODO: Write the vecAdd kernel using a grid-stride loop.
__global__ void vecAdd(const float* a, const float* b, float* c, int n){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < n; i += stride){
        c[i] = a[i] + b[i];
    }
}

// --------------------------------------------------------------------------
// Vectorized version: same grid-stride loop as vecAdd, but each thread
// processes 4 consecutive floats per iteration via float4, so the compiler
// should emit a single 128-bit load/store instead of four 32-bit ones.
//
// TODO:
//   - Reinterpret a/b/c as const float4* / float4* at the call site (N must
//     be a multiple of 4 - true for N = 1<<20 here, so skip bounds handling
//     for the remainder for now).
//   - n4 = n / 4 elements of float4 instead of n elements of float.
//   - tid/stride same pattern as vecAdd, indexing into the float4 arrays.
//   - Load av = a[i], bv = b[i] (each a float4).
//   - Add component-wise: cv.x/y/z/w = av.x/y/z/w + bv.x/y/z/w.
//   - Store c[i] = cv.
// --------------------------------------------------------------------------
__global__ void vecAddFloat4(const float4* a, const float4* b, float4* c, int n4){
    // TODO: implement as described above.
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < n4; i += stride){
        float4 av = a[i];
        float4 bv = b[i];
        float4 cv;
        cv.x = av.x + bv.x;
        cv.y = av.y + bv.y;
        cv.z = av.z + bv.z;
        cv.w = av.w + bv.w;
        c[i] = cv;
    }
}

int main() {
    const int N = 1 << 20; // ~1M elements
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
    vecAdd<<<grid_size, block_size>>>(d_A, d_B, d_C, N); // warm-up, untimed
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    HIP_CHECK(hipEventRecord(start, 0));
    vecAdd<<<grid_size, block_size>>>(d_A, d_B, d_C, N);
    // Check hipGetLastError() after the launch.
    
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));

    float elapsedtime = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsedtime, start, stop));
    //HIP_CHECK(hipEventDestroy(start));
    //HIP_CHECK(hipEventDestroy(stop));

    // TODO: Copy d_c -> h_c with hipMemcpy (hipMemcpyDeviceToHost). Check the call.
    HIP_CHECK(hipMemcpy(h_c.data(), d_C, bytes, hipMemcpyDeviceToHost));
    // TODO: Verify h_c against expected values on the host (loop + compare, e.g. with a tolerance
    // if using floats). Print PASS/FAIL.
    bool success = true;
    for(int i=0;i<N;i++){
        if(h_c[i] != 5.0f){
            std::cerr << "Verification failed at index " << i << ": " << h_c[i] << std::endl;
            success = false;
            break;
        }
        if(i == (N-1)){
            std::cout << " Success " << std::endl;
        }
    }



    // TODO: Launch vecAddFloat4 on the same d_A/d_B/d_C buffers, reinterpret_cast
    //   to const float4*/float4*, with n4 = N/4 and a grid sized off n4.
    //   Check hipGetLastError()/hipDeviceSynchronize(), copy d_C back to a
    //   second host vector, and verify against 5.0f same as above.
    //
    int N4 = N/4;
    const int grid_size4 = (N4 + block_size - 1) / block_size;
    vecAddFloat4<<<grid_size4, block_size>>>(reinterpret_cast<const float4*>(d_A), reinterpret_cast<const float4*>(d_B), reinterpret_cast<float4*>(d_C), N4);
    // Check hipGetLastError() after the launch.

    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(start, 0));
    //int N4 = N/4;
    //const int grid_size4 = (N4 + block_size - 1) / block_size;
    vecAddFloat4<<<grid_size4, block_size>>>(reinterpret_cast<const float4*>(d_A), reinterpret_cast<const float4*>(d_B), reinterpret_cast<float4*>(d_C), N4);
    // Check hipGetLastError() after the launch.

    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));

    float elapsedtime_v2 = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsedtime_v2, start, stop));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    // TODO: Copy d_c -> h_c with hipMemcpy (hipMemcpyDeviceToHost). Check the call.
    HIP_CHECK(hipMemcpy(h_c.data(), d_C, bytes, hipMemcpyDeviceToHost));
    // TODO: Verify h_c against expected values on the host (loop + compare, e.g. with a tolerance
    // if using floats). Print PASS/FAIL.
    success = true;
    for(int i=0;i<N;i++){
        if(h_c[i] != 5.0f){
            std::cerr << "Verification failed at index " << i << ": " << h_c[i] << std::endl;
            success = false;
            break;
        }
        if(i == (N-1)){
            std::cout << " Success " << std::endl;
        }
    }
    // TODO: Time both vecAdd and vecAddFloat4 with hipEvent_t start/stop
    //   (same pattern as transpose.cpp - bracket only the kernel launch +
    //   hipDeviceSynchronize, not the memcpy/verification). Print both
    //   elapsed times; at N=1<<20 (4MB per buffer) expect this kernel to be
    //   latency/launch-overhead bound rather than bandwidth-bound, so don't
    //   be surprised if the float4 version isn't dramatically faster here -
    //   the real point of this exercise is the disassembly check below.
    //
    // TODO: Verify via disassembly that scalar loads became vector loads:
    //   hipcc -O3 --offload-arch=$GPU_ARCH -c vec_add.cpp -o vec_add.o
    //   /opt/rocm/llvm/bin/llvm-objdump -d --mcpu=$GPU_ARCH vec_add.o | grep -E "global_load|global_store|v_add"
    //   Expect global_load_dword/global_store_dword for vecAdd, and
    //   global_load_dwordx4/global_store_dwordx4 for vecAddFloat4.

    // TODO: Free device memory with hipFree. Check every call.
    std::cout << "Version A timing : " << elapsedtime << " Version B timing : " << elapsedtime_v2 << std::endl;
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    return 0;
}
