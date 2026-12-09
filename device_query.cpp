#include <hip/hip_runtime.h>
#include <iostream>

int main() {
    int count = 0;
    hipError_t err = hipGetDeviceCount(&count);
    if (err != hipSuccess || count == 0) {
        std::cerr << "No HIP devices found: " << hipGetErrorString(err) << std::endl;
        return 1;
    }

    std::cout << "Found " << count << " HIP device(s)\n\n";
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop;
        hipGetDeviceProperties(&prop, i);
        std::cout << "Device " << i << ": " << prop.name << "\n"
                  << "  Architecture (gcnArchName): " << prop.gcnArchName << "\n"
                  << "  Compute Units (SMs):        " << prop.multiProcessorCount << "\n"
                  << "  Total Global Memory:        " << (prop.totalGlobalMem / (1024 * 1024)) << " MB\n"
                  << "  Shared Mem / Block (LDS):   " << (prop.sharedMemPerBlock / 1024) << " KB\n"
                  << "  Warp/Wavefront Size:        " << prop.warpSize << "\n"
                  << "  Max Threads / Block:        " << prop.maxThreadsPerBlock << "\n"
                  << "  Max Block Dimensions:       [" << prop.maxThreadsDim[0] << ", "
                                                       << prop.maxThreadsDim[1] << ", "
                                                       << prop.maxThreadsDim[2] << "]\n"
                  << "  Max Grid Dimensions:        [" << prop.maxGridSize[0] << ", "
                                                       << prop.maxGridSize[1] << ", "
                                                       << prop.maxGridSize[2] << "]\n\n";
    }
    return 0;
}
