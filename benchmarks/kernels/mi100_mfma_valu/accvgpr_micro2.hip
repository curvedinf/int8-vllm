// accvgpr_micro2.hip — per wavefront: does independent VALU work overlap a wave's own in-flight
// MFMAs, and what does each v_accvgpr_read of an MFMA result cost?
//   MODE 1: 4 MFMAs + K reads of their accumulators       (K = 16, 32, 48, 64)
//   MODE 2: 4 MFMAs + K independent v_add on VGPRs        (K = 64, 128, 256, 512)
//   MODE 3: 4 MFMAs + 64 VALU adds placed BEFORE the MFMAs (adds don't depend on MFMA)
// Cycles per iteration of the slowest wavefront (clock64), one wavefront per CU.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <algorithm>
#include <vector>
typedef int v16i __attribute__((ext_vector_type(16)));
template <int MODE>
__global__ void k(int iters, int kk, unsigned long long *__restrict__ cyc, unsigned *__restrict__ out) {
  int a = threadIdx.x * 0x01010101 + 1, b = threadIdx.x * 7 + 3;
  v16i acc[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) acc[c] = (v16i){(int)threadIdx.x + c};
  unsigned s = 0, v[64];
#pragma unroll
  for (int j = 0; j < 64; ++j) v[j] = threadIdx.x + j;
  unsigned long long t0 = clock64();
  for (int i = 0; i < iters; ++i) {
    if constexpr (MODE == 3) {
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int j = 0; j < 64; ++j) v[j] += 1 + i;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[c] = __builtin_amdgcn_mfma_i32_32x32x8i8(a + i, b, acc[c], 0, 0, 0);
    if constexpr (MODE == 1) {
      for (int j = 0; j < kk; ++j) s += (unsigned)acc[j >> 4][j & 15];  // kk <= 64, each register once
    }
    if constexpr (MODE == 2) {
      for (int r = 0; r < kk; r += 64)
#pragma unroll
        for (int j = 0; j < 64; ++j) v[j] += 1 + i;
    }
  }
  unsigned long long t1 = clock64();
  cyc[blockIdx.x] = t1 - t0;
  unsigned r = s + a;
#pragma unroll
  for (int j = 0; j < 64; ++j) r += v[j];
#pragma unroll
  for (int c = 0; c < 4; ++c)
#pragma unroll
    for (int j = 0; j < 16; ++j) r += (unsigned)acc[c][j];
  out[blockIdx.x * 64 + threadIdx.x] = r;
}
template <int MODE>
void run(const char *name, int ncu) {
  printf("%-52s", name);
  unsigned long long *cyc; unsigned *o;
  hipMalloc(&cyc, 1 << 20); hipMalloc(&o, 1 << 22);
  double base = -1;
  for (int kk : {16, 32, 48, 64, 128, 256, 512}) {
    if (MODE == 1 && kk > 64) break;
    int blocks = ncu, iters = 2048;
    hipLaunchKernelGGL(k<MODE>, dim3(blocks), dim3(64), 0, 0, iters, kk, cyc, o);
    hipDeviceSynchronize();
    std::vector<unsigned long long> h(blocks);
    hipMemcpy(h.data(), cyc, blocks * 8, hipMemcpyDeviceToHost);
    double c = (double)*std::max_element(h.begin(), h.end()) / iters;
    printf(" | K=%-3d %6.1f", kk, c);
  }
  printf("  cycles/iter\n");
  hipFree(cyc); hipFree(o);
}
int main() {
  hipSetDevice(0); hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("%s, one wavefront per CU, 4 chained-independent 32x32x8 int8 MFMAs per iteration (alone: 257 cycles)\n", p.name);
  run<1>("MFMAs + K accvgpr reads of their results", p.multiProcessorCount);
  run<2>("MFMAs + K independent VALU adds after", p.multiProcessorCount);
  run<3>("4x64 VALU adds before + MFMAs", p.multiProcessorCount);
}
