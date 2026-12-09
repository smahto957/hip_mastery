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

constexpr int TILE_DIM = 32; // block is TILE_DIM x TILE_DIM threads

// --------------------------------------------------------------------------
// Version A: naive transpose, one element per thread.
//
// TODO:
//   - row = blockIdx.y * blockDim.y + threadIdx.y
//     col = blockIdx.x * blockDim.x + threadIdx.x
//   - Read in[row * N + col] into a register.
//     (This read is coalesced: as threadIdx.x increments, col increments,
//     so consecutive lanes touch consecutive addresses.)
//   - Write out[col * N + row] = that value.
//     (This write is NOT coalesced: consecutive lanes still differ by
//     threadIdx.x, i.e. by col, but col is now the ROW index of out, so
//     consecutive lanes write addresses that are N floats apart.)
// --------------------------------------------------------------------------
__global__ void transposeNaive(const float* in, float* out, int N) {
    // TODO: implement as described above.
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float val = in[row * N + col];
    out[col * N + row] = val;
}

// --------------------------------------------------------------------------
// Version B: tiled transpose via LDS - two coalesced passes instead of one
// coalesced + one strided pass.
//
// TODO:
//   __shared__ float tile[TILE_DIM][TILE_DIM];
//
//   Phase 1 (coalesced read):
//     row = blockIdx.y * TILE_DIM + threadIdx.y
//     col = blockIdx.x * TILE_DIM + threadIdx.x
//     tile[threadIdx.y][threadIdx.x] = in[row * N + col];
//     __syncthreads();
//
//   Phase 2 (coalesced write):
//       outRow = blockIdx.x * TILE_DIM + threadIdx.y
//       outCol = blockIdx.y * TILE_DIM + threadIdx.x
//     out[outRow * N + outCol] = tile[threadIdx.x][threadIdx.y];
//     (Both swaps here are required for CORRECTNESS, not just performance -
//     dropping either one breaks the result for every off-diagonal block
//     (blockIdx.x != blockIdx.y), confirmed by testing it. The tile-index
//     swap transposes the TILE_DIM x TILE_DIM tile's contents; the
//     block-index swap relocates that tile to its mirrored position across
//     the matrix diagonal - a tile read from block (by, bx) must be written
//     to block (bx, by). Skip the block swap and every off-diagonal tile
//     gets written back to the wrong block (only diagonal blocks, where
//     bx == by, still happen to land correctly). The reason outRow uses
//     threadIdx.y and outCol uses threadIdx.x - rather than the reverse -
//     is what additionally keeps the write coalesced: consecutive lanes
//     (varying threadIdx.x) still produce consecutive addresses.)
//
//   Once this version is implemented, verified, and benchmarked against
//   Version A, come back and change the declaration to:
//       __shared__ float tile[TILE_DIM][TILE_DIM + 1];
//   and re-benchmark. The extra padding column staggers which LDS bank
//   each row starts in, so that reading a COLUMN of the tile in Phase 2
//   (tile[threadIdx.x][threadIdx.y], where threadIdx.x varies across
//   lanes) no longer has every lane land in the same bank.
// --------------------------------------------------------------------------
__global__ void transposeTiled(const float* in, float* out, int N) {
    // TODO: implement as described above.
    __shared__ float tile[TILE_DIM][TILE_DIM+1];
    int row = blockIdx.y * TILE_DIM + threadIdx.y;
    int col = blockIdx.x * TILE_DIM + threadIdx.x;

    tile[threadIdx.y][threadIdx.x] = in[row * N + col];
    __syncthreads();

    int outrow = blockIdx.x * TILE_DIM + threadIdx.y;
    int outcol = blockIdx.y * TILE_DIM + threadIdx.x;
    out[outrow * N + outcol] = tile[threadIdx.x][threadIdx.y];

}

// --------------------------------------------------------------------------
// Host-side driver: allocates N*N input/output, launches one of the kernels,
// verifies out[j*N+i] == in[i*N+j] for all i,j, and times the kernel.
// --------------------------------------------------------------------------
float transposeOnDevice(const std::vector<float>& h_in, int N, bool tiled) {
    // TODO: hipMalloc d_in / d_out (N*N floats each); copy h_in into d_in.
    // TODO: dim3 block(TILE_DIM, TILE_DIM);
    //       dim3 grid(N / TILE_DIM, N / TILE_DIM);
    //       (N is an exact multiple of TILE_DIM here, so no bounds checks
    //       needed yet - add them later if you want a non-multiple N.)
    // TODO: launch transposeNaive<<<grid, block>>> or transposeTiled, based
    //       on `tiled`.
    // TODO: hipGetLastError() + hipDeviceSynchronize(), same as reduction.cpp.
    // TODO: copy d_out back to a host vector, verify h_out[j*N+i] ==
    //       h_in[i*N+j] for all i,j; print Success / Test Failing.
    // TODO: time the kernel launch with hipEvent_t start/stop (same pattern
    //       as reduction.cpp - don't forget hipEventSynchronize(stop) before
    //       hipEventElapsedTime, and hipEventDestroy both events before
    //       returning).
    // TODO: hipFree d_in, d_out.

    const size_t bytes = N*N * sizeof(float);

    float *d_in = nullptr;
    HIP_CHECK(hipMalloc(&d_in, bytes));
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), bytes, hipMemcpyHostToDevice));

    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid(N / TILE_DIM, N / TILE_DIM);
    float *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_out, N * N * sizeof(float)));

    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    HIP_CHECK(hipEventRecord(start, 0));
    if(!tiled){
        transposeNaive<<<grid, block>>>(d_in, d_out, N);
    }else{
        transposeTiled<<<grid, block>>>(d_in, d_out, N);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));

    float elapsedtime = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsedtime, start, stop));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    std::vector<float> h_out(N*N, 10.0f);
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, N*N * sizeof(float), hipMemcpyDeviceToHost));
    bool success = true;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if(h_out[j*N + i] != (i*N+j)){
                std::cerr << " Test Failing : Out : " << h_out[j*N + i] << " , In : " << (i*N+j) << std::endl;
                success = false;
                break;
            }
        }
        if (!success) break;
    }
    if(success){
        std::cout << "Success "<< std::endl;
    }
    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    return elapsedtime;
}

int main() {
    const int N = 4096; // 4096x4096 floats = 64 MB each way

    std::vector<float> h_in(static_cast<size_t>(N) * N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            h_in[static_cast<size_t>(i) * N + j] = static_cast<float>(i * N + j);
        }
    }
    
    // TODO: time Version A (tiled=false). Print result and elapsed ms.

    // TODO: time Version B (tiled=true). Print result and elapsed ms.

    // TODO: print the speedup ratio A/B, and the achieved effective
    // bandwidth in GB/s for each (2 * N*N*sizeof(float) bytes moved -
    // one read + one write - divided by elapsed seconds).

    float elapsedtime = transposeOnDevice(h_in, N, false);
    float elapsedtime_v2 = transposeOnDevice(h_in, N, true);

    const double bytesMoved = 2.0 * N * N * sizeof(float);
    std::cout << "Version A timing : " << elapsedtime << " Version B timing : " << elapsedtime_v2 << std::endl;
    std::cout << " Speedup ratio : " << (elapsedtime/elapsedtime_v2)
               << " , bandwidth in GB/s version A : " << (bytesMoved / (elapsedtime * 1e6))
               << " , version B : " << (bytesMoved / (elapsedtime_v2 * 1e6)) << std::endl;

    return 0;
}
