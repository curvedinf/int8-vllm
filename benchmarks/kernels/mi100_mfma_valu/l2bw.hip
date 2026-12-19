// l2bw.hip — cost of L2-resident reads at the power cap, for the two access patterns of the
// W4A8 kernels: FULL = 64 lanes read 16 consecutive 16-B pieces each (16 lines, 100% used, as
// the block-shared code loads and the per-column weight loads); HALF = each lane reads 16 B of
// its own 64-B line (32 lines per instruction, 50% used, as the 32-bytes-per-lane loads).
// Usage: l2bw <bytes> <reps> <grid> FULL|HALF
#include <hip/hip_runtime.h>
#include <rocm_smi/rocm_smi.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <atomic>
#include <vector>
typedef int v4i __attribute__((ext_vector_type(4)));

template <int PAT>
__global__ void __launch_bounds__(256) l2read(const v4i *__restrict__ src, float *__restrict__ dst, size_t n16, int reps) {
  const size_t gstride = (size_t)gridDim.x * 256;
  v4i acc = {0, 0, 0, 0};
  for (int r = 0; r < reps; ++r) {
    if (PAT == 0) {          // lane t reads element i; consecutive lanes consecutive elements
      for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n16; i += gstride) {
        const v4i a = src[i], b = src[i + gstride < n16 ? i + gstride : i];
        acc.x ^= a.x ^ b.x; acc.y ^= a.y ^ b.y; acc.z ^= a.z ^ b.z; acc.w ^= a.w ^ b.w;
      }
    } else {                 // lane t reads line i's 16-B piece (t & 3): 64 lanes touch 64 lines
      const int part = (threadIdx.x & 3) ^ (r & 3);
      for (size_t i = blockIdx.x * 256 + threadIdx.x; i * 4 < n16; i += gstride) {
        const size_t e0 = i * 4 + part;
        const size_t e1 = (i + gstride) * 4 < n16 ? (i + gstride) * 4 + part : e0;
        const v4i a = src[e0], b = src[e1];
        acc.x ^= a.x ^ b.x; acc.y ^= a.y ^ b.y; acc.z ^= a.z ^ b.z; acc.w ^= a.w ^ b.w;
      }
    }
  }
  float s = (float)(acc.x ^ acc.y ^ acc.z ^ acc.w);
  if (s == 12345.f) dst[threadIdx.x] = s;
}

int main(int argc, char **argv) {
  const size_t bytes = argc > 1 ? strtoull(argv[1], 0, 10) : (4u << 20);
  const int reps = argc > 2 ? atoi(argv[2]) : 200, grid = argc > 3 ? atoi(argv[3]) : 480;
  const int pat = (argc > 4 && !strcmp(argv[4], "HALF")) ? 1 : 0;
  rsmi_init(0);
  uint32_t nd = 0; rsmi_num_monitor_devices(&nd);
  v4i *src; float *dst; hipMalloc(&src, bytes); hipMalloc(&dst, 4096); hipMemset(src, 1, bytes);
  auto L = [&] { if (pat == 0) hipLaunchKernelGGL(l2read<0>, dim3(grid), dim3(256), 0, 0, src, dst, bytes / 16, reps);
                 else hipLaunchKernelGGL(l2read<1>, dim3(grid), dim3(256), 0, 0, src, dst, bytes / 16, reps); };
  L(); hipDeviceSynchronize();
  hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
  for (int r = 0; r < 4; ++r) {
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    double mh = 0, pw = 0; int ns = 0;
    std::atomic<bool> run{true};
    std::thread samp([&] { while (run.load()) { uint64_t p = 0; rsmi_frequencies_t f{}; rsmi_dev_power_ave_get(0, 0, &p); rsmi_dev_gpu_clk_freq_get(0, RSMI_CLK_TYPE_SYS, &f); mh += f.frequency[f.current] / 1e6; pw += p / 1e6; ++ns; std::this_thread::sleep_for(std::chrono::milliseconds(2)); } });
    hipEventRecord(e0); L(); hipEventRecord(e1); hipEventSynchronize(e1);
    run = false; samp.join();
    float ms; hipEventElapsedTime(&ms, e0, e1);
    const double gb = (double)bytes * reps * (pat ? 0.5 : 2.0) / 1e9;   // bytes each pattern moves per rep
    printf("%s bytes=%zu reps=%d grid=%d: %8.1f us  %7.1f GB/s  %4.0f MHz %5.1f W\n", pat ? "HALF" : "FULL", bytes, reps, grid, ms * 1e3,
           gb / (ms * 1e-3), mh / ns, pw / ns);
  }
  hipEventDestroy(e0); hipEventDestroy(e1); rsmi_shut_down();
}
