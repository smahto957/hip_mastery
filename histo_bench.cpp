#include <hip/hip_runtime.h>

#include <iostream>
#include <random>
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

// Reference kernels, verbatim from
// MLSE.LIB.Git.Training-master/004_cooperation_between_threads/lecture_examples/histo.cpp
__global__ void FauxHisto(unsigned int *dBins, const int *dIn, const int binCount) {
    int myId = threadIdx.x + blockDim.x * blockIdx.x;
    int myItem = dIn[myId];
    int myBin = myItem % binCount;
    dBins[myBin]++;
}

__global__ void SimpleHisto(unsigned int *dBins, const int *dIn, const int binCount) {
    int myId = threadIdx.x + blockDim.x * blockIdx.x;
    int myItem = dIn[myId];
    int myBin = myItem % binCount;
    atomicAdd(&(dBins[myBin]), 1);
}

void run_FauxHisto_demo(){
    int n= 65536;
    int binCount = 16;
    std::vector<int> h_In(n, 0);
    std::vector<int> h_Bins(binCount, 0);
    for(int i=0;i < n; i++){
        h_In[i] = i % binCount;
    }

    int *dIn = nullptr;
    HIP_CHECK(hipMalloc(&dIn, n * sizeof(int)));
    HIP_CHECK(hipMemcpy(dIn, h_In.data(), n*sizeof(int), hipMemcpyHostToDevice));
    int blockSize = 256;
    int grid_size = (n+ blockSize -1)/blockSize;//ceil(n / BLOCK_SIZE);
    unsigned int *dBins = nullptr;
    HIP_CHECK(hipMalloc(&dBins, binCount * sizeof(unsigned int)));
    HIP_CHECK(hipMemset(dBins, 0, binCount * sizeof(unsigned int)));

    FauxHisto<<<grid_size, blockSize>>>(dBins, dIn, binCount);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    
    HIP_CHECK(hipMemcpy(h_Bins.data(), dBins, binCount * sizeof(unsigned int), hipMemcpyDeviceToHost));
    
    int sum = 0;
    for(int i=0; i<binCount; i++){
        sum += h_Bins[i];
        std::cout << " FauxHisto : Bins count for i : " << i << " is " << h_Bins[i] << std::endl;
    }

    if(sum == 65536){
        std::cerr << " FauxHisto : Test motivation failed "<< std::endl;
    }else{
        std::cout << " FauxHisto : Test Passing : Sum : " << sum << std::endl;
    }
    HIP_CHECK(hipFree(dIn));
    HIP_CHECK(hipFree(dBins));
    return;

}
// TODO: run FauxHisto once on a small input (reuse the original demo's
// arraySize=65536, binCount=16) and print the bin counts. Confirm they don't
// sum to 65536 / each come out short of the expected 4096/bin — that's the
// lost-update race, not a bug in your code.

// TODO: write a timed benchmark function, something like:
//   double benchmarkHisto(int arraySize, int binCount, int blockSize, int iters)
// that:
//   - generates `arraySize` random ints on the host (std::mt19937 is fine;
//     the kernels bin via `% binCount` so the actual value range doesn't matter)
//   - hipMallocs dIn/dBins, copies input once
//   - launches SimpleHisto with grid = arraySize / blockSize (pick blockSize
//     independent of binCount, e.g. 256 -- see note above)
//   - does ONE untimed warm-up launch before timing (Phase 3/4 lesson: the
//     first kernel launch in a process eats GPU warm-up/context-init cost)
//   - times `iters` launches with hipEvent_t start/stop, hipEventElapsedTime
//   - returns avg ms per launch
//   - frees device memory

// TODO: in main(), sweep binCount over something like {16, 64, 256, 1024, 4096}
// at a fixed large arraySize (e.g. 1 << 26, so the kernel runtime is long
// enough to measure reliably -- 65536 elements is too small to show a signal).
// Print binCount vs avg ms, and look for the expected trend: smaller binCount
// -> more atomic collisions per address -> slower.

// TODO (optional correctness check): for one binCount, compute the expected
// histogram on the host and compare against SimpleHisto's device result --
// should match exactly, unlike FauxHisto.

double benchmarkHisto(int arraySize, int binCount, int blockSize, int iters){
    int n= arraySize;
    std::vector<int> h_In(n, 0);
    std::vector<unsigned int> h_Bins(binCount, 0);
    std::mt19937 gen(42);
    std::uniform_int_distribution<int> dist(0, 1000000);

    for(int i=0;i < n; i++){
        h_In[i] = dist(gen) % binCount;
    }

    int *dIn = nullptr;
    HIP_CHECK(hipMalloc(&dIn, n * sizeof(int)));
    HIP_CHECK(hipMemcpy(dIn, h_In.data(), n*sizeof(int), hipMemcpyHostToDevice));
    //int blockSize = 256;
    int grid_size = (n+ blockSize -1)/blockSize;//ceil(n / BLOCK_SIZE);
    unsigned int *dBins = nullptr;
    HIP_CHECK(hipMalloc(&dBins, binCount * sizeof(unsigned int)));
    HIP_CHECK(hipMemset(dBins, 0, binCount * sizeof(unsigned int)));

    SimpleHisto<<<grid_size, blockSize>>>(dBins, dIn, binCount);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    HIP_CHECK(hipEventRecord(start, 0));

    for(int i=0; i<iters;i++){
        SimpleHisto<<<grid_size, blockSize>>>(dBins, dIn, binCount);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsedtime = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsedtime, start, stop));

    HIP_CHECK(hipMemset(dBins, 0, binCount * sizeof(unsigned int)));
    SimpleHisto<<<grid_size, blockSize>>>(dBins, dIn, binCount);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_Bins.data(), dBins, binCount * sizeof(unsigned int), hipMemcpyDeviceToHost));

    std::vector<unsigned int> h_Bins_ref(binCount, 0);
    for(int i =0;i<n; i++){
        int value = h_In[i];
        h_Bins_ref[value % binCount]++;
    }

    if(h_Bins[0] != h_Bins_ref[0]){
        std::cerr << " SimpleHisto : Test failed, h_Bins[0] : " << h_Bins[0] << " and h_Bins_ref[0] : " << h_Bins_ref[0] << std::endl;
    }else{
        std::cout << " SimpleHisto : Test Passing, h_Bins[0] : " << h_Bins[0] << std::endl;
    }
    HIP_CHECK(hipFree(dIn));
    HIP_CHECK(hipFree(dBins));
    return static_cast<double>(elapsedtime);
}

int main() {
    // TODO: call your race demo, then your timed sweep, print results.
    run_FauxHisto_demo();
    int arraySize = 1 << 26;
    int blockSize = 256;
    int iters = 1000;

    double elapsedTime = 0.0f;
    for(int i = 16; i<=4096; i=i<<2){
        elapsedTime = benchmarkHisto(arraySize, i, blockSize, iters);
        std::cout << "time taken for binCount : " << i << " is " << (elapsedTime/iters) << std::endl;
    }
    return 0;
}
