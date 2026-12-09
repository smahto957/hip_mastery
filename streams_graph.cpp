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

// Same kernel as streams.cpp - not the focus of this exercise.
__global__ void vecAddChunk(const float* a, const float* b, float* c, int chunkN) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < chunkN; i += stride) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    // --- Boilerplate: identical to the working chunked pipeline in
    // streams.cpp. Copy that setup here (pinned h_a/h_b/h_c, device
    // d_a/d_b/d_c, NUM_STREAMS streams, block_size/blocksPerChunk, and a
    // warm-up pass over all 4 streams before any timing) so the cold-start
    // lazy-queue-creation tax doesn't contaminate what you're about to
    // measure. This part teaches you nothing new - get it compiling and
    // verified first, then move to the TODOs below. ---

    const int N = 1 << 25;
    const size_t totalBytes = N * sizeof(float);
    const int NUM_CHUNKS = 16;
    const int chunkSize = N / NUM_CHUNKS;
    const size_t chunkBytes = chunkSize * sizeof(float);

    // TODO: hipHostMalloc h_a/h_b/h_c, hipMalloc d_a/d_b/d_c, init h_a/h_b,
    // create NUM_STREAMS streams, compute block_size/blocksPerChunk, and run
    // one untimed warm-up pass over all 4 streams (same loop body as below,
    // chunkIdx 0..NUM_STREAMS-1) before anything else.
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

    hipGraph_t graph;
    hipEvent_t forkEvent;
    hipEvent_t doneEvent[NUM_STREAMS];
    HIP_CHECK(hipEventCreate(&forkEvent));
    for(int i=0; i< NUM_STREAMS; ++i){
        HIP_CHECK(hipEventCreate(&doneEvent[i]));
    }

    HIP_CHECK(hipStreamBeginCapture(streams[0], hipStreamCaptureModeGlobal));
    HIP_CHECK(hipEventRecord(forkEvent, streams[0]));

    for(int i=0; i< NUM_STREAMS; ++i){
        HIP_CHECK(hipStreamWaitEvent(streams[i], forkEvent, 0));
    }

    for (int chunkIdx = 0; chunkIdx < NUM_CHUNKS; chunkIdx += 1) { //chunkSize) {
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

    for(int i=0; i< NUM_STREAMS; ++i){
        HIP_CHECK(hipEventRecord(doneEvent[i], streams[i]));
        HIP_CHECK(hipStreamWaitEvent(streams[0], doneEvent[i], 0));
    }
    
    hipGraphExec_t graphExec;
    HIP_CHECK(hipStreamEndCapture(streams[0], &graph));
    HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
    
    int NUM_ITER = 100;
    
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    HIP_CHECK(hipEventRecord(start, 0));

    for(int i=0; i< NUM_ITER; i++){
        HIP_CHECK(hipGraphLaunch(graphExec, streams[0]));
    }
    HIP_CHECK(hipStreamSynchronize(streams[0]));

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
    for(int i=0; i<NUM_ITER; i++){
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
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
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
        HIP_CHECK(hipEventDestroy(doneEvent[i]));
    }
    HIP_CHECK(hipEventDestroy(forkEvent));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    HIP_CHECK(hipGraphExecDestroy(graphExec));
    HIP_CHECK(hipGraphDestroy(graph));
    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_c));

    HIP_CHECK(hipHostFree(h_a));
    HIP_CHECK(hipHostFree(h_b));
    HIP_CHECK(hipHostFree(h_c));
    // --------------------------------------------------------------------
    // NEW: HIP Graph capture via stream capture.
    //
    // Goal: record the chunked loop (H2D -> kernel -> D2H, 16 chunks across
    // 4 streams) once as a hipGraph_t, instantiate it once, then replay it
    // with hipGraphLaunch many times - no more per-chunk API call overhead
    // on replay. Compare CPU-side launch cost of hipGraphLaunch-in-a-loop
    // vs. raw-API-chunk-loop-in-a-loop.
    //
    // Mechanics - stream capture needs ONE capturing stream, but you have
    // 4 streams doing real work. HIP only captures ops it can see are
    // causally connected to the capturing stream, so you need an explicit
    // fork/join around the chunk loop:
    //
    //   TODO 1. Pick streams[0] as the capture stream (or add a 5th stream
    //      dedicated to capture - either is fine, just be consistent).
    //
    //   TODO 2. hipStreamBeginCapture(streams[0], hipStreamCaptureModeGlobal)
    //
    //   TODO 3. FORK: hipEventRecord(forkEvent, streams[0]), then for each
    //      of the other 3 streams: hipStreamWaitEvent(streams[i], forkEvent, 0)
    //      This tells HIP "everything these streams do next depends on
    //      streams[0]'s capture", pulling them into the capture.
    //
    //   TODO 4. Run the exact same chunk loop body as the working version
    //      in streams.cpp (hipMemcpyAsync d_a/d_b, vecAddChunk launch,
    //      hipMemcpyAsync h_c, keyed by streams[chunkIdx % NUM_STREAMS]) -
    //      still no hipDeviceSynchronize anywhere in here.
    //
    //   TODO 5. JOIN: for each of the other 3 streams, hipEventRecord a
    //      per-stream "done" event, then hipStreamWaitEvent(streams[0],
    //      doneEvent_i, 0) for each one. This closes the DAG back onto the
    //      capturing stream so hipStreamEndCapture sees one connected graph
    //      instead of 3 dangling branches.
    //
    //   TODO 6. hipGraph_t graph; hipStreamEndCapture(streams[0], &graph)
    //
    //   TODO 7. hipGraphExec_t graphExec;
    //      hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0)
    //      Do this ONCE, outside any timing loop - this is the expensive
    //      compile-the-DAG step you're trying to amortize.
    //
    // --------------------------------------------------------------------
    // TODO 8. Benchmark:
    //   (a) time a loop of ~100x hipGraphLaunch(graphExec, streams[0]),
    //       hipStreamSynchronize(streams[0]) once after the loop (not per
    //       iteration - you're measuring total replay cost).
    //   (b) time a loop of ~100x the raw chunk loop (same code as TODO 4,
    //       called directly instead of captured), hipDeviceSynchronize once
    //       after.
    //   Compare the two - the gap is CPU dispatch overhead saved by the
    //   graph, not GPU throughput (the GPU work is identical either way).
    //
    // TODO 9. Verify h_c is correct after the graph-launch benchmark (same
    //   check as streams.cpp: every element should be 5.0f).
    //
    // TODO 10. Cleanup: hipGraphExecDestroy(graphExec), hipGraphDestroy(graph),
    //   destroy fork/join events, then the usual hipStreamDestroy /
    //   hipFree / hipHostFree teardown.
    //
    // TODO 11. Profile: rocprofv3 --sys-trace -- ./streams_graph and confirm
    //   in the trace that hipGraphLaunch shows as a single API call on the
    //   host timeline instead of NUM_CHUNKS*3 separate hipMemcpyAsync/kernel
    //   launch calls.

    return 0;
}
