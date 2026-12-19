// probe3: what do the gfx908 MFMA shapes and sudot4 actually compute?
// All-operand-ones MFMA runs: the sum over every accumulator of every lane
// is the number of MACs one wave-instruction performs. sudot4 runs on known
// bytes so its nibble semantics can be read off the printed values.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v16i __attribute__((ext_vector_type(16)));
typedef int v32i __attribute__((ext_vector_type(32)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v16f __attribute__((ext_vector_type(16)));
typedef float v32f __attribute__((ext_vector_type(32)));
typedef _Float16 v4f16 __attribute__((ext_vector_type(4)));
typedef short v2s __attribute__((ext_vector_type(2)));
typedef unsigned short v2us __attribute__((ext_vector_type(2)));
typedef short v4s __attribute__((ext_vector_type(4)));

#define ONE(NAME, ACC, AT, BT, CALL)                                            \
  __global__ void k_##NAME(ACC *__restrict__ out, AT a, BT b) {                \
    ACC c = {};                                                                 \
    ACC r = CALL;                                                               \
    out[threadIdx.x] = r;                                                       \
  }
ONE(i8_32x32x8, v16i, int, int, __builtin_amdgcn_mfma_i32_32x32x8i8(a, b, c, 0, 0, 0))
ONE(i8_16x16x16, v4i, int, int, __builtin_amdgcn_mfma_i32_16x16x16i8(a, b, c, 0, 0, 0))
ONE(i8_4x4x4, v4i, int, int, __builtin_amdgcn_mfma_i32_4x4x4i8(a, b, c, 0, 0, 0))
ONE(i4_32x32x4, v32i, int, int, __builtin_amdgcn_mfma_i32_32x32x4i8(a, b, c, 0, 0, 0))
ONE(i4_16x16x4, v16i, int, int, __builtin_amdgcn_mfma_i32_16x16x4i8(a, b, c, 0, 0, 0))
ONE(f16_32x32x8, v16f, v4f16, v4f16, __builtin_amdgcn_mfma_f32_32x32x8f16(a, b, c, 0, 0, 0))
ONE(f16_16x16x16, v4f, v4f16, v4f16, __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0))
ONE(f16_32x32x4, v32f, v4f16, v4f16, __builtin_amdgcn_mfma_f32_32x32x4f16(a, b, c, 0, 0, 0))
ONE(f16_16x16x4, v16f, v4f16, v4f16, __builtin_amdgcn_mfma_f32_16x16x4f16(a, b, c, 0, 0, 0))
ONE(bf16_32x32x2, v32f, v2s, v2s, __builtin_amdgcn_mfma_f32_32x32x2bf16(a, b, c, 0, 0, 0))
ONE(bf16_16x16x2, v16f, v2s, v2s, __builtin_amdgcn_mfma_f32_16x16x2bf16(a, b, c, 0, 0, 0))
ONE(bf16_16x16x8, v4f, v2s, v2s, __builtin_amdgcn_mfma_f32_16x16x8bf16(a, b, c, 0, 0, 0))
ONE(bf16_32x32x4, v16f, v2s, v2s, __builtin_amdgcn_mfma_f32_32x32x4bf16(a, b, c, 0, 0, 0))
ONE(f32_32x32x1, v32f, float, float, __builtin_amdgcn_mfma_f32_32x32x1f32(a, b, c, 0, 0, 0))
ONE(f32_16x16x4, v4f, float, float, __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, c, 0, 0, 0))

// sudot4 on host-chosen inputs: pair i uses a[i], b[i], for each select combo
__global__ void sd4(const unsigned *__restrict__ a, const unsigned *__restrict__ b,
                    int *__restrict__ out) {
  int i = threadIdx.x % 8;
  unsigned x = a[i], y = b[i];
  out[i + 0] = __builtin_amdgcn_udot4(x, y, 0, false);
  out[i + 8] = __builtin_amdgcn_udot4(x & 0x0F0F0F0Fu, y & 0x0F0F0F0Fu, 0, false);
  out[i + 16] = __builtin_amdgcn_sdot4((int)x, (int)y, 0, false);
  out[i + 24] = __builtin_amdgcn_udot8(x, y, 0, false);
  out[i + 32] = __builtin_amdgcn_sdot8((int)x, (int)y, 0, false);
  out[i + 40] = __builtin_amdgcn_udot2(__builtin_bit_cast(v2us, x), __builtin_bit_cast(v2us, y), 0, false);
  out[i + 48] = __builtin_amdgcn_sdot2(__builtin_bit_cast(v2s, x), __builtin_bit_cast(v2s, y), 0, false);
}

template <class ACC>
static void report(const char *name, void (*kern)(ACC *, int, int), int a, int b) {
  ACC *d;
  hipMalloc(&d, sizeof(ACC) * 64);
  hipLaunchKernelGGL(kern, dim3(1), dim3(64), 0, 0, d, a, b);
  std::vector<ACC> h(64);
  hipMemcpy(h.data(), d, sizeof(ACC) * 64, hipMemcpyDeviceToHost);
  int n = sizeof(ACC) / 4, nz = 0;
  long long sum = 0, mn = 1LL << 60, mx = -(1LL << 60);
  for (int l = 0; l < 64; ++l)
    for (int i = 0; i < n; ++i) {
      long long v = __builtin_bit_cast(int, h[l][i]);
      if (v) ++nz;
      sum += v;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
  printf("%-14s acc/lane %2d  nonzero %5d of %5d  per-acc value %lld..%lld  sum %8lld\n",
         name, n, nz, 64 * n, mn, mx, sum);
  hipFree(d);
}
int main() {
  v4f16 one4 = {1, 1, 1, 1};
  v2s bf1 = {(short)0x3F80, (short)0x3F80};
  printf("== all operands 1: sum over all accumulators = MACs per wave-instruction ==\n");
  for (int op : {0x01010101, 0x11111111}) {
    printf("(int operands 0x%08x)\n", op);
    report("i8_32x32x8", k_i8_32x32x8, op, op);
    report("i8_16x16x16", k_i8_16x16x16, op, op);
    report("i8_4x4x4", k_i8_4x4x4, op, op);
    report("i4_32x32x4", k_i4_32x32x4, op, op);
    report("i4_16x16x4", k_i4_16x16x4, op, op);
  }
#define REPF(NAME, AT, BT, A, B)                                                 \
  {                                                                              \
    ACC_t_##NAME *d;                                                             \
    hipMalloc(&d, sizeof(ACC_t_##NAME) * 64);                                    \
    hipLaunchKernelGGL(k_##NAME, dim3(1), dim3(64), 0, 0, d, A, B);              \
    std::vector<ACC_t_##NAME> h(64);                                             \
    hipMemcpy(h.data(), d, sizeof(ACC_t_##NAME) * 64, hipMemcpyDeviceToHost);    \
    long long sum = 0;                                                           \
    int nz = 0, n = sizeof(ACC_t_##NAME) / 4;                                    \
    for (int l = 0; l < 64; ++l)                                                 \
      for (int i = 0; i < n; ++i) {                                              \
        float v = h[l][i];                                                       \
        if (v != 0.f) ++nz;                                                      \
        sum += (long long)v;                                                     \
      }                                                                          \
    printf("%-14s acc/lane %2d  nonzero %5d of %5d  sum %8lld\n", #NAME, n, nz,   \
           64 * n, sum);                                                         \
    hipFree(d);                                                                  \
  }
#define ACC_t_f16_32x32x8 v16f
#define ACC_t_f16_16x16x16 v4f
#define ACC_t_f16_32x32x4 v32f
#define ACC_t_f16_16x16x4 v16f
#define ACC_t_bf16_32x32x2 v32f
#define ACC_t_bf16_16x16x2 v16f
#define ACC_t_bf16_16x16x8 v4f
#define ACC_t_bf16_32x32x4 v16f
#define ACC_t_f32_32x32x1 v32f
#define ACC_t_f32_16x16x4 v4f
  REPF(f16_32x32x8, v4f16, v4f16, one4, one4)
  REPF(f16_16x16x16, v4f16, v4f16, one4, one4)
  REPF(f16_32x32x4, v4f16, v4f16, one4, one4)
  REPF(f16_16x16x4, v4f16, v4f16, one4, one4)
  REPF(bf16_32x32x2, v2s, v2s, bf1, bf1)
  REPF(bf16_16x16x2, v2s, v2s, bf1, bf1)
  REPF(bf16_16x16x8, v2s, v2s, bf1, bf1)
  REPF(bf16_32x32x4, v2s, v2s, bf1, bf1)
  REPF(f32_32x32x1, float, float, 1.0f, 1.0f)
  REPF(f32_16x16x4, float, float, 1.0f, 1.0f)

  printf("\n== dot ops on test bytes (byte 0 = least significant) ==\n");
  unsigned A[8] = {0x04030201u, 0x76543210u, 0xFEDCBA98u, 0x80706050u, 0x0F0B0301u, 0x11111111u, 0x00000000u, 0xFFFFFFFFu};
  unsigned B[8] = {0x01020304u, 0x01234567u, 0x89ABCDEFu, 0x0F1E2D3Cu, 0x01010101u, 0x11111111u, 0x12345678u, 0xFFFFFFFFu};
  unsigned *da, *db;
  int *o;
  hipMalloc(&da, 64); hipMalloc(&db, 64); hipMalloc(&o, 4096);
  hipMemcpy(da, A, 64, hipMemcpyHostToDevice);
  hipMemcpy(db, B, 64, hipMemcpyHostToDevice);
  hipLaunchKernelGGL(sd4, dim3(1), dim3(64), 0, 0, da, db, o);
  int h[7][8];
  hipMemcpy(h, o, sizeof(h), hipMemcpyDeviceToHost);
  const char *nm[7] = {"udot4", "udot4 lo-mask", "sdot4", "udot8", "sdot8", "udot2", "sdot2"};
  printf("%-10s %-9s |", "a", "b");
  for (int k = 0; k < 7; ++k) printf(" %12s", nm[k]);
  printf("\n");
  for (int i = 0; i < 8; ++i) {
    printf("%08x  %08x  |", A[i], B[i]);
    for (int k = 0; k < 7; ++k) printf(" %12d", h[k][i]);
    printf("\n");
  }
  hipDeviceSynchronize();
  return 0;
}
