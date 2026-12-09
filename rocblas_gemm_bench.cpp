#include <rocblas/rocblas.h>

#include <hip/hip_runtime.h>

#include <chrono>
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

#define ROCBLAS_CHECK(call)                                                   \
    do {                                                                     \
        rocblas_status status = call;                                        \
        if (status != rocblas_status_success) {                             \
            std::cerr << "rocBLAS Error: " << rocblas_status_to_string(status) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE);                                             \
        }                                                                    \
    } while (0)

// --------------------------------------------------------------------------
// Goal: measure achieved GFLOPS/TFLOPS of a square FP32 GEMM
// (C = alpha*A*B + beta*C) via rocblas_sgemm, large enough to be
// compute-bound rather than dominated by kernel-launch/transfer overhead.
// This is the ceiling your own MFMA-intrinsic kernel (next PLAN.md step)
// gets compared against.
// --------------------------------------------------------------------------

int main() {
    // TODO: pick a square size that's comfortably compute-bound, not
    // launch/transfer-bound. 4096 is a reasonable starting point - small
    // enough to allocate/init quickly, big enough that GEMM's O(n^3) work
    // dominates O(n^2) transfer cost. Try a couple of sizes once this
    // works if you want to see how achieved GFLOPS scales with N.
    const int M = 4096;
    const int N = 4096;
    const int K = 4096;
    const size_t bytes_a = M * K * sizeof(float);
    const size_t bytes_b = K * N * sizeof(float);
    const size_t bytes_c = M * N * sizeof(float);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // TODO: allocate host vectors h_a (M*K), h_b (K*N), h_c (M*N) and fill
    // with some simple deterministic values (e.g. all 1s, or random floats
    // via <random>). Exact values don't matter here - this is a throughput
    // benchmark, not a correctness check (rocm-examples' gemm example
    // already covers correctness).
    std::vector<float> h_a(M * K, 1.0f);
    std::vector<float> h_b(K * N, 1.0f);
    std::vector<float> h_c(M * N, 1.0f);

    // TODO: hipMalloc device buffers d_a, d_b, d_c sized to match, matching
    // the HIP_CHECK pattern used elsewhere in this repo.
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    HIP_CHECK(hipMalloc(&d_a, bytes_a));
    HIP_CHECK(hipMalloc(&d_b, bytes_b));
    HIP_CHECK(hipMalloc(&d_c, bytes_c));
    HIP_CHECK(hipMemcpy(d_a, h_a.data(), bytes_a, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, h_b.data(), bytes_b, hipMemcpyHostToDevice));

    // TODO: hipMemcpy h_a/h_b/h_c -> d_a/d_b/d_c (H2D). This copy happens
    // once, outside the timed region - we're only timing the GEMM itself.

    // TODO: create a rocblas_handle via rocblas_create_handle, and set
    // pointer mode to rocblas_pointer_mode_host (alpha/beta live on the
    // host here, as plain floats above) via rocblas_set_pointer_mode.
    rocblas_handle handle;
    ROCBLAS_CHECK(rocblas_create_handle(&handle));
    ROCBLAS_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
    // TODO: figure out leading dimensions (lda, ldb, ldc) for row count of
    // each matrix assuming rocblas_operation_none (no transpose) on both
    // A and B - see rocm-examples' gemm main.cpp for the lda/ldb/ldc
    // convention (column-major under the hood, same math as before).
    const rocblas_int lda = M;
    const rocblas_int ldb = K;
    const rocblas_int ldc = M;
    // TODO: warm-up call - run rocblas_sgemm once and hipDeviceSynchronize
    // before starting the timer. Same lesson as every prior phase: the
    // first kernel/library call on a fresh handle/stream pays one-time
    // setup cost (JIT, kernel selection, etc.) that would otherwise pollute
    // the measurement.
    const rocblas_operation transA = rocblas_operation_none;
    const rocblas_operation transB = rocblas_operation_none;

    ROCBLAS_CHECK(rocblas_sgemm(handle, transA, transB, M, N, K, &alpha, d_a, lda, d_b, ldb, &beta, d_c, ldc));
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    // TODO: timed loop - run rocblas_sgemm some fixed number of iterations
    // (e.g. 20-50), hipDeviceSynchronize once after the loop (not per
    // iteration - rocblas_sgemm is asynchronous w.r.t. the host by
    // default), measure elapsed wall-clock time with
    // std::chrono::high_resolution_clock.
    const int NUM_ITER = 50;
    auto tStart = std::chrono::high_resolution_clock::now();
    for(int i=0; i < NUM_ITER; i++){
        ROCBLAS_CHECK(rocblas_sgemm(handle, transA, transB, M, N, K, &alpha, d_a, lda, d_b, ldb, &beta, d_c, ldc));
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    auto tStop = std::chrono::high_resolution_clock::now();
    HIP_CHECK(hipMemcpy(h_c.data(), d_c, bytes_c, hipMemcpyDeviceToHost));
    // TODO: compute and print GFLOPS. GEMM does 2*M*N*K FLOPs (one
    // multiply + one add per output-element-per-k-step). Divide total
    // FLOPs across all iterations by total elapsed seconds, convert to
    // GFLOPS (1e9) or TFLOPS (1e12) for a readable number.
    const double flopsMoved = 2.0 * M * N * K * NUM_ITER;
    std::chrono::duration<double> elapsed = tStop - tStart;
    double elapsed_time = elapsed.count();
    double GFLOPS = (flopsMoved/elapsed_time) / 1e9;
    std::cout << " GFLOPS : " << GFLOPS << " , total time : " << elapsed_time << std::endl;
    // TODO: rocblas_destroy_handle, hipFree all device buffers.
    ROCBLAS_CHECK(rocblas_destroy_handle(handle));
    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_c));

    return 0;
}
