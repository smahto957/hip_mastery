#include <hip/hip_runtime.h>

#include <cstdlib>
#include <iostream>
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

constexpr int NUM_STREAMS = 4;

// --------------------------------------------------------------------------
// A simple elementwise kernel - reuse something cheap (e.g. c[i] = a[i] +
// b[i], like vec_add.cpp) so the point of this exercise stays on the
// streaming/overlap structure, not the compute. Grid-stride loop over a
// single CHUNK (not the whole array) - see TODO in main() for how chunk
// offsets get passed in.
// --------------------------------------------------------------------------
__global__ void vecAddChunk(const float* a, const float* b, float* c, int chunkN) {
    // TODO: same pattern as vecAdd in vec_add.cpp - grid-stride loop, one
    // add per element, over `chunkN` elements starting at whatever offset
    // the caller already applied to the a/b/c pointers before launch.
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < chunkN; i += stride){
        c[i] = a[i] + b[i];
    }
}

// --------------------------------------------------------------------------
// Host-side driver.
//
// Goal: instead of one big H2D copy -> one big kernel -> one big D2H copy
// (fully serialized), split the N-element array into NUM_CHUNKS pieces and
// cycle them through NUM_STREAMS streams, so that while stream 0 is still
// copying chunk 4 back to the host, stream 1 can already be running its
// kernel on chunk 5, and stream 2 can already be copying chunk 6 in from
// the host. The transfers and compute overlap instead of serializing.
//
// TODO:
//   1. Pick N (try something big enough that H2D/D2H time is comparable to
//      kernel time, e.g. 1<<25 floats / 128MB per buffer - small buffers
//      won't show any overlap benefit) and NUM_CHUNKS (must divide N
//      evenly for now - no remainder handling needed yet).
//
//   2. Allocate h_a, h_b, h_c as PINNED host memory with hipHostMalloc
//      (NOT std::vector/malloc) - pageable host memory can't be copied
//      asynchronously; hipMemcpyAsync silently falls back to synchronous
//      behavior on pageable memory, which would defeat this whole exercise.
//      Free with hipHostFree (not plain free/delete) when done.
//
//   3. Allocate d_a, d_b, d_c on device with hipMalloc, sized for the FULL
//      N elements (chunks are just offsets into these single buffers).
//
//   4. Create NUM_STREAMS streams with hipStreamCreate.
//
//   5. Loop over chunks (chunkIdx = 0..NUM_CHUNKS-1):
//      - stream = streams[chunkIdx % NUM_STREAMS]
//      - offset = chunkIdx * chunkSize
//      - hipMemcpyAsync(d_a + offset, h_a + offset, chunkBytes,
//        hipMemcpyHostToDevice, stream) - same for d_b
//      - launch vecAddChunk<<<grid, block, 0, stream>>>(d_a + offset,
//        d_b + offset, d_c + offset, chunkSize)
//      - hipMemcpyAsync(h_c + offset, d_c + offset, chunkBytes,
//        hipMemcpyDeviceToHost, stream)
//      (Do NOT call hipDeviceSynchronize inside this loop - that would
//      serialize everything and defeat the point. All the async calls
//      queue onto their stream and return immediately.)
//
//   6. After the loop, hipDeviceSynchronize() ONCE to wait for every stream
//      to finish, then verify h_c on the host same as vec_add.cpp.
//
//   7. Time the whole chunked-pipeline loop (steps 5-6) with hipEvent_t,
//      and compare against a plain single hipMemcpy H2D + single kernel +
//      single hipMemcpy D2H baseline (same pattern as vec_add.cpp / Phase
//      1, just at this larger N) to see the overlap win.
//
//   8. Destroy streams with hipStreamDestroy, free device memory with
//      hipFree, free pinned host memory with hipHostFree.
int main() {
    // TODO: implement as described above.
    
    const int N = 1 << 25;                  // 33,554,432 floats (~128 MB per buffer)
    const size_t totalBytes = N * sizeof(float);
    const int NUM_CHUNKS = 16;              // Must divide N evenly
    const int chunkSize = N / NUM_CHUNKS;
    const size_t chunkBytes = chunkSize * sizeof(float);

    float *h_a = nullptr, *h_b = nullptr, *h_c = nullptr;
    HIP_CHECK(hipHostMalloc(&h_a, totalBytes));
    HIP_CHECK(hipHostMalloc(&h_b, totalBytes));
    HIP_CHECK(hipHostMalloc(&h_c, totalBytes));

    for (int i = 0; i < N; ++i) {
        h_a[i] = 2.0f;
        h_b[i] = 3.0f;
        h_c[i] = 0.0f;
    }

    // 3. Allocate FULL device buffers
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    HIP_CHECK(hipMalloc(&d_a, totalBytes));
    HIP_CHECK(hipMalloc(&d_b, totalBytes));
    HIP_CHECK(hipMalloc(&d_c, totalBytes));

    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;
    //int grid_chnksize = grid_size/NUM_CHUNKS;
    int blocksPerChunk = (chunkSize + block_size - 1) / block_size;
    hipStream_t streams[NUM_STREAMS];
    for (int i = 0; i < NUM_STREAMS; ++i) {
        HIP_CHECK(hipStreamCreate(&streams[i]));
    }
    
    //warm -up
    HIP_CHECK(hipMemcpy(d_a, h_a, totalBytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, h_b, totalBytes, hipMemcpyHostToDevice));
    vecAddChunk<<<grid_size, block_size, 0>>>(
            d_a, d_b, d_c, N);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    for (int chunkIdx = 0; chunkIdx < NUM_STREAMS; chunkIdx += 1) { //chunkSize) {
        hipStream_t stream = streams[chunkIdx % NUM_STREAMS];
        size_t offset = static_cast<size_t>(chunkIdx) * chunkSize;

        HIP_CHECK(hipMemcpyAsync(d_a + offset, h_a + offset, chunkBytes,
                                 hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_b + offset, h_b + offset, chunkBytes,
                                 hipMemcpyHostToDevice, stream));

        vecAddChunk<<<blocksPerChunk, block_size, 0, stream>>>(
            d_a + offset, d_b + offset, d_c + offset, chunkSize);

        HIP_CHECK(hipMemcpyAsync(h_c + offset, d_c + offset, chunkBytes,
                                 hipMemcpyDeviceToHost, stream));
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    //actual run
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    HIP_CHECK(hipEventRecord(start, 0));
    for (int chunkIdx = 0; chunkIdx < NUM_CHUNKS; ++chunkIdx) {
        hipStream_t stream = streams[chunkIdx % NUM_STREAMS];
        size_t offset = static_cast<size_t>(chunkIdx) * chunkSize;

        HIP_CHECK(hipMemcpyAsync(d_a + offset, h_a + offset, chunkBytes,
                                 hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_b + offset, h_b + offset, chunkBytes,
                                 hipMemcpyHostToDevice, stream));

        vecAddChunk<<<blocksPerChunk, block_size, 0, stream>>>(
            d_a + offset, d_b + offset, d_c + offset, chunkSize);

        HIP_CHECK(hipMemcpyAsync(h_c + offset, d_c + offset, chunkBytes,
                                 hipMemcpyDeviceToHost, stream));
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));
    

    float elapsedtime = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsedtime, start, stop));
    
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

    HIP_CHECK(hipEventRecord(start, 0));
    HIP_CHECK(hipMemcpy(d_a, h_a, totalBytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, h_b, totalBytes, hipMemcpyHostToDevice));
    vecAddChunk<<<grid_size, block_size, 0>>>(
            d_a, d_b, d_c, N);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_c, d_c, totalBytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));

    float elapsedtime_1 = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsedtime_1, start, stop));

    success = true;
    for(int i=0;i<N;i++){
        if(h_c[i] != 5.0f){
            std::cerr << "Verification_1 failed at index " << i << ": " << h_c[i] << std::endl;
            success = false;
            break;
        }
        if(i == (N-1)){
            std::cout << " Success_1 " << std::endl;
        }
    }
    
    std::cout << "Version A timing : " << elapsedtime << " Version B timing : " << elapsedtime_1 << std::endl;

    for (int i = 0; i < NUM_STREAMS; ++i) {
        HIP_CHECK(hipStreamDestroy(streams[i]));
    }
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_c));

    HIP_CHECK(hipHostFree(h_a));
    HIP_CHECK(hipHostFree(h_b));
    HIP_CHECK(hipHostFree(h_c));

    // --- Next step after this works, per PLAN.md Phase 4 ---
    // Capture the chunked loop (step 5) into a HIP Graph instead of
    // replaying the raw API calls each time:
    //   hipStreamBeginCapture(captureStream, hipStreamCaptureModeGlobal)
    //   ... run the same chunk loop, but launch everything on captureStream
    //       (or use hipStreamBeginCapture per-stream with cross-stream
    //       dependencies via hipEventRecord/hipStreamWaitEvent - see
    //       rocm-examples/HIP-Doc/Tutorials/graph_api/src/main_graph_capture.hip
    //       for the exact pattern if stuck) ...
    //   hipStreamEndCapture(captureStream, &graph)
    //   hipGraphInstantiate(&graphExec, graph, ...)
    //   hipGraphLaunch(graphExec, captureStream)
    // Then time hipGraphLaunch in a loop (e.g. 100 iterations) vs replaying
    // the raw chunk loop 100 times, to see the CPU-launch-overhead savings
    // a graph gives you by replacing many small API calls with one launch.
    //
    // Finally, profile with:
    //   rocprofv3 --sys-trace ./streams
    // and inspect the trace to confirm compute and transfer actually
    // overlap in time (not just that the code compiles and runs).

    return 0;
}
