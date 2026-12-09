#include <hip/hip_runtime.h>

#include <cmath>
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

// Single-wave, single-tile exercise: one 16x16x16 MFMA call computes an
// entire 16x16 output tile from one 16x16 A-tile and one 16x16 B-tile in
// one shot (K=16 is a single pass, no loop over K needed). Launch is
// <<<1, 64>>> - one wavefront, one lane per thread.
constexpr int TILE_M = 16;
constexpr int TILE_N = 16;
constexpr int TILE_K = 16;

// NOTE: the doc's `[[clang::ext_vector_type(4)]]` attribute syntax is
// silently ignored by this hipcc build (warns "unknown attribute", falls
// back to a scalar type, which then breaks the MFMA call's argument
// types). Use the GNU attribute form instead:
typedef _Float16 v4half __attribute__((ext_vector_type(4)));
typedef float v4float __attribute__((ext_vector_type(4)));

// --------------------------------------------------------------------------
// Kernel: one wavefront (64 lanes), one call to
// __builtin_amdgcn_mfma_f32_16x16x16f16, computing D = A * B (C = 0 for this
// exercise - no accumulation loop, this is a single K=16 pass).
//
// Reference: amd-rocm-optimization-guide/docs/compiler-builtins/cdna/
//   cdna2-dense-mfma-builtins.rst
//   - "FP16 matrix inputs" section + mfma-ref/f32-16x16x16f16.rst for the
//     builtin signature: v4float __builtin_amdgcn_mfma_f32_16x16x16f16(
//       v4half srcA, v4half srcB, v4float srcC, int cbsz, int abid, int blgp)
//     cbsz and abid must be 0 for this builtin -> only block 0 is used
//     (single block, matches v4float being exactly M*N/64 = 4 accVGPRs).
//   - matrix_multiply_cdna2_mfma.hip's ComputePolicy (the FP64
//     16x16x4f64 example) shows the general pattern for the INPUT
//     fragments: 64 lanes split into 4 groups of 16 via g = lane/16;
//     lane%16 selects the A-row / B-col within the group; group g selects
//     a K-slice. That example packs ONE double per lane per group
//     (k_step=4, one MFMA call per K-strip, looped 4x for K=16).
//
// TODO (input fragments - work out the K=16/v4half analog of the FP64
// pattern above: v4half packs 4 elements per lane instead of 1, so does
// group g still need an outer loop, or can one group cover 4 K-positions
// directly in a single call? figure out the indexing from that):
//   int lane = threadIdx.x;
//   v4half fragA; // A[row][...] for this lane - which row, which 4 of the
//                 // 16 K-elements, depends on the group mapping above.
//   v4half fragB; // same idea, transposed: column instead of row.
//
// TODO (accumulator - this part follows directly from the "Conversely"
// formula in the accumulator-layout section with b=0, already given to you
// here since it's unambiguous once block=0 is fixed):
//   v4float srcC = {0.0f, 0.0f, 0.0f, 0.0f};
//   v4float d = __builtin_amdgcn_mfma_f32_16x16x16f16(fragA, fragB, srcC,
//                                                      0, 0, 0);
//   for (int r = 0; r < 4; ++r) {
//       int i = 4 * (lane / 16) + r;   // output row
//       int j = lane % 16;             // output col
//       D[i * TILE_N + j] = d[r];
//   }
// --------------------------------------------------------------------------
__global__ void mfmaTile16x16x16(const _Float16* A, const _Float16* B,
                                  float* D) {
    // TODO: implement as described above.
    v4half fragA;
    v4half fragB;
    int lane = threadIdx.x;
    int g = lane/16;
    for(int k=0; k<4; k++){
        fragA[k] = A[(lane%16)*TILE_M + 4*(lane/16)+k];
        fragB[k] = B[(4*(lane/16)+k)*TILE_K + (lane%16)];
    }
    v4float srcC = {0.0f, 0.0f, 0.0f, 0.0f};
    v4float d = __builtin_amdgcn_mfma_f32_16x16x16f16(fragA, fragB, srcC, 0, 0, 0);
    for(int k=0; k<4; k++){
        int row = 4*g + k;
        int col = lane%16;
        D[row*TILE_N + col] = d[k];
    }

}

// --------------------------------------------------------------------------
// CPU reference: same rounding as the device path (inputs pre-rounded to
// fp16 before this is called), accumulated in float to match the hardware's
// fp32 accumulator.
// --------------------------------------------------------------------------
static void cpuReference(const std::vector<_Float16>& A,
                          const std::vector<_Float16>& B,
                          std::vector<float>& D) {
    for (int i = 0; i < TILE_M; ++i) {
        for (int j = 0; j < TILE_N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < TILE_K; ++k) {
                acc += static_cast<float>(A[i * TILE_K + k]) *
                       static_cast<float>(B[k * TILE_N + j]);
            }
            D[i * TILE_N + j] = acc;
        }
    }
}

int main() {
    std::vector<float> hA_f(TILE_M * TILE_K), hB_f(TILE_K * TILE_N);
    for (auto& v : hA_f) v = static_cast<float>(rand() % 9 - 4);  // [-4, 4]
    for (auto& v : hB_f) v = static_cast<float>(rand() % 9 - 4);

    std::vector<_Float16> hA(hA_f.begin(), hA_f.end());
    std::vector<_Float16> hB(hB_f.begin(), hB_f.end());

    std::vector<float> hD_ref(TILE_M * TILE_N);
    cpuReference(hA, hB, hD_ref);

    std::vector<float> hD(TILE_M * TILE_N, 0.0f);

    // TODO: hipMalloc d_A, d_B (TILE_M*TILE_K / TILE_K*TILE_N _Float16
    //       elements) and d_D (TILE_M*TILE_N floats); copy hA/hB in.
    // TODO: launch mfmaTile16x16x16<<<1, 64>>>(d_A, d_B, d_D);
    //       HIP_CHECK(hipGetLastError()); HIP_CHECK(hipDeviceSynchronize());
    // TODO: copy d_D back into hD; hipFree all three.
    
    _Float16 *d_A = nullptr, *d_B = nullptr;
    float *d_D = nullptr;
    HIP_CHECK(hipMalloc(&d_A, (TILE_M * TILE_K * sizeof(_Float16))));
    HIP_CHECK(hipMalloc(&d_B, (TILE_K * TILE_N * sizeof(_Float16))));
    HIP_CHECK(hipMalloc(&d_D, (TILE_M * TILE_N * sizeof(float))));
    HIP_CHECK(hipMemcpy(d_A, hA.data(), (TILE_M * TILE_K * sizeof(_Float16)), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, hB.data(), (TILE_K * TILE_N * sizeof(_Float16)), hipMemcpyHostToDevice));
    
    mfmaTile16x16x16<<<1, 64>>>(d_A, d_B, d_D);

    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    
    HIP_CHECK(hipMemcpy(hD.data(), d_D, (TILE_M * TILE_N * sizeof(float)), hipMemcpyDeviceToHost));

    double maxAbsDiff = 0.0;
    for (int i = 0; i < TILE_M * TILE_N; ++i) {
        maxAbsDiff = std::max(maxAbsDiff,
                               std::abs(static_cast<double>(hD[i]) - hD_ref[i]));
    }
    std::cout << "Max abs diff vs CPU reference: " << maxAbsDiff << std::endl;
    std::cout << ((maxAbsDiff < 1e-2) ? "PASS" : "FAIL") << std::endl;
    
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_D));
    return 0;
}
