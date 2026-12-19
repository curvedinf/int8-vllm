// fmamix_micro.hip — issue rate of v_fma_mix_f32 (what clang emits for these fmaf chains on
// gfx908) versus v_fma_f32 and v_cvt_f32_i32 / v_accvgpr_read, per wavefront, 16 independent chains.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <algorithm>
#include <vector>
typedef int v16i __attribute__((ext_vector_type(16)));
template <int MODE>
__global__ void k(int iters, unsigned long long *__restrict__ cyc, float *__restrict__ out) {
  float a[16], b[16], c[16];
  for (int j = 0; j < 16; ++j) { a[j] = threadIdx.x * 0.001f + j; b[j] = 1.0001f + j * 1e-4f; c[j] = 0.5f * j; }
  unsigned long long t0 = clock64();
  for (int i = 0; i < iters; ++i) {
    if constexpr (MODE == 0) {          // compiler's choice for fmaf
#pragma unroll
      for (int j = 0; j < 16; ++j) c[j] = __builtin_fmaf(a[j], b[j], c[j]);
    } else if constexpr (MODE == 1) {   // explicit v_fma_f32
#pragma unroll
      for (int j = 0; j < 16; ++j) asm("v_fma_f32 %0, %1, %2, %3" : "=v"(c[j]) : "v"(a[j]), "v"(b[j]), "v"(c[j]));
    } else if constexpr (MODE == 2) {   // explicit v_fma_mix_f32 (scalar use, as emitted for the epilogue)
#pragma unroll
      for (int j = 0; j < 16; ++j) asm("v_fma_mix_f32 %0, %1, %2, %3 op_sel:[0,0,0] op_sel_hi:[0,0,0]" : "=v"(c[j]) : "v"(a[j]), "v"(b[j]), "v"(c[j]));
    } else {                            // 16 cvt + 16 fma (epilogue-like)
#pragma unroll
      for (int j = 0; j < 16; ++j) { float t = (float)__builtin_bit_cast(int, __builtin_bit_cast(float, a[j])) ; c[j] = __builtin_fmaf(t, b[j], c[j]); }
    }
  }
  unsigned long long t1 = clock64();
  cyc[blockIdx.x] = t1 - t0;
  float s = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) s += c[j];
  out[blockIdx.x * 64 + threadIdx.x] = s;
}
template <int MODE>
void run(const char *name, int ncu) {
  printf("%-34s", name);
  unsigned long long *cyc; float *o; hipMalloc(&cyc, 1 << 20); hipMalloc(&o, 1 << 22);
  for (int w : {1, 2, 4, 8}) {
    int iters = 2048;
    hipLaunchKernelGGL(k<MODE>, dim3(ncu * w), dim3(64), 0, 0, iters, cyc, o);
    hipDeviceSynchronize();
    std::vector<unsigned long long> h(ncu * w);
    hipMemcpy(h.data(), cyc, ncu * w * 8, hipMemcpyDeviceToHost);
    printf(" | w%d %5.1f cy/i", w, (double)*std::max_element(h.begin(), h.end()) / iters);
  }
  printf("   (16 fma per iteration: ideal ~16)\n");
}
int main() { hipSetDevice(0); hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  run<0>("fmaf (compiler choice)", p.multiProcessorCount);
  run<1>("v_fma_f32", p.multiProcessorCount);
  run<2>("v_fma_mix_f32", p.multiProcessorCount);
  run<3>("cvt + fmaf", p.multiProcessorCount);
}
