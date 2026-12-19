// accvgpr_micro.hip — what do MFMA issue and accumulator-register read/write cost per wavefront?
// Per iteration, on four int8 32x32x8 MFMA accumulators (independent within the iteration,
// dependent across iterations):
//   MODE 0: four MFMAs only
//   MODE 1: four MFMAs, then 64 v_accvgpr_read (forces waiting for the MFMAs)
//   MODE 2: 64 v_accvgpr_write (zero-init), then four MFMAs
//   MODE 3: writes, MFMAs, reads
//   MODE 4: 64 v_accvgpr_read of registers that no MFMA writes (read cost alone)
//   MODE 5: 64 v_add on ordinary VGPRs (VALU baseline)
// Everything computed is stored after the loop. Printed: core cycles per iteration of the
// slowest wavefront (clock64), at several wavefronts per CU.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <algorithm>
#include <vector>
typedef int v16i __attribute__((ext_vector_type(16)));

template <int MODE>
__global__ void k(int iters, unsigned long long *__restrict__ cyc, unsigned *__restrict__ out) {
  int a = threadIdx.x * 0x01010101 + 1, b = threadIdx.x * 7 + 3;
  v16i acc[4], fixed[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) { acc[c] = (v16i){(int)threadIdx.x + c}; fixed[c] = (v16i){(int)threadIdx.x * 3 + c}; }
  unsigned s = 0, v[64];
#pragma unroll
  for (int j = 0; j < 64; ++j) v[j] = threadIdx.x + j;
  unsigned long long t0 = clock64();
  for (int i = 0; i < iters; ++i) {
    if constexpr (MODE == 2 || MODE == 3) {
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int j = 0; j < 16; ++j) acc[c][j] = (int)(i & 1);  // compiler cannot fold: i is runtime
    }
    if constexpr (MODE <= 3) {
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[c] = __builtin_amdgcn_mfma_i32_32x32x8i8(a + i, b, acc[c], 0, 0, 0);
    }
    if constexpr (MODE == 1 || MODE == 3) {
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int j = 0; j < 16; ++j) s += (unsigned)acc[c][j];
    }
    if constexpr (MODE == 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int j = 0; j < 16; ++j) s += (unsigned)fixed[c][j];
    }
    if constexpr (MODE == 5) {
#pragma unroll
      for (int j = 0; j < 64; ++j) s += v[j] + i;
    }
  }
  unsigned long long t1 = clock64();
  cyc[blockIdx.x] = t1 - t0;
  unsigned r = s + a;
#pragma unroll
  for (int c = 0; c < 4; ++c)
#pragma unroll
    for (int j = 0; j < 16; ++j) r += (unsigned)acc[c][j] + (unsigned)fixed[c][j];
  out[blockIdx.x * 64 + threadIdx.x] = r;
}

template <int MODE>
void run(const char *name, int ncu) {
  printf("%-44s", name);
  unsigned long long *cyc; unsigned *o;
  hipMalloc(&cyc, 1 << 20); hipMalloc(&o, 1 << 22);
  for (int w : {1, 2, 4, 8, 16, 32}) {
    int blocks = ncu * w, iters = 4096;
    hipLaunchKernelGGL(k<MODE>, dim3(blocks), dim3(64), 0, 0, iters, cyc, o);
    hipDeviceSynchronize();
    std::vector<unsigned long long> h(blocks);
    hipMemcpy(h.data(), cyc, blocks * 8, hipMemcpyDeviceToHost);
    double c = (double)*std::max_element(h.begin(), h.end()) / iters;
    printf(" | w%-2d %6.1f", w, c);
  }
  printf("  cycles/iter\n");
  hipFree(cyc); hipFree(o);
}

int main() {
  hipSetDevice(0);
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  int ncu = p.multiProcessorCount;
  printf("%s: cycles per iteration of the slowest wavefront (4 x v_mfma_i32_32x32x8i8 = 32768 MACs)\n", p.name);
  run<0>("4 MFMA only", ncu);
  run<1>("4 MFMA + 64 accvgpr reads", ncu);
  run<2>("64 accvgpr writes + 4 MFMA", ncu);
  run<3>("writes + 4 MFMA + reads", ncu);
  run<4>("64 accvgpr reads only (no MFMA)", ncu);
  run<5>("64 v_add on VGPRs only", ncu);
  return 0;
}
