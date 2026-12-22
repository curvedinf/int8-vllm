// A streaming-GEMM inner loop that works four half-blocks (4 KB of weights a wavefront) an iteration:
// one wait, the two new blocks staged into LDS, one barrier, four stages of loads issued, then 32
// MFMAs from two independent groups (their latencies overlap).  The weight ring is four deep: an
// iteration outlasts the memory latency.  Code pieces are read straight from L1.  Measured on one
// MI100 at the 105 W cap (gate_up's per-rank weight, 33.2 MB): 583 GB/s, against 312-368 for the
// kernel's structure (wpattern2.hip) and 731 for the pure loads (wpattern.hip); the served kernel
// reads 247-272.  batch4<8> and batch8<16> here are ill-formed (stages beyond four are loaded and
// never consumed) and batch8<8> spills as compiled (49 VGPR, scratch traffic: 233 GB/s): they are
// kept for the record, not as designs.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
typedef int v4i __attribute__((ext_vector_type(4)));
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("%s -> %s\n", #x, hipGetErrorString(e)); return 1; } } while (0)

// One wavefront a block, 16 columns its own; the row's half-blocks in groups of four.
template <int DEPTH>   // stages in the weight ring: 8 (two iterations of cover) or 4
__global__ void __launch_bounds__(64, 2) batch4(const uint8_t *__restrict__ W, int wstride, int nhb, int splitk,
                                             const int8_t *__restrict__ X, unsigned *__restrict__ out) {
  static_assert(DEPTH % 4 == 0, "a multiple of four stages");
  constexpr int HB = 4;                                   // half-blocks an iteration
  __shared__ __align__(16) uint32_t ldw[2][16][32];       // the two block-parity buffers
  const int lane = threadIdx.x & 63, cl = lane & 15, kg = lane >> 4, r4 = cl & 3;
  const int n = blockIdx.x * 16 + cl;
  const int per = (nhb / splitk) & ~1, jlo = blockIdx.y * per, nh = per;   // whole blocks a split
  const uint8_t *wb = W + (int64_t)n * wstride;
  v4i rw[DEPTH][2];
  auto issue = [&](int i, int st) {                       // the two lines of half-block i's block
    const int64_t off = (int64_t)128 * ((jlo + i) >> 1) + 16 * kg;
    rw[st][0] = *(const v4i *)(wb + off);
    rw[st][1] = *(const v4i *)(wb + off + 64);
  };
  for (int s = 0; s < DEPTH && s < nh; s += 2) issue(s, s);          // a block's lines go with its even half-block
  v4i g0[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}}, g1[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  float outv = 0.f;
#define HALF(ST, I)                                                                                  \
  {                                                                                                  \
    const int i = (I), j = jlo + i, buf = (j >> 1) & 1;                                              \
    if ((j & 1) == 0) {   /* a new block: its eight dwords, both lines */                            \
      const uint32_t w0[4] = {(uint32_t)rw[ST][0].x, (uint32_t)rw[ST][0].y, (uint32_t)rw[ST][0].z,   \
                              (uint32_t)rw[ST][0].w};                                                \
      const uint32_t w1[4] = {(uint32_t)rw[ST][1].x, (uint32_t)rw[ST][1].y, (uint32_t)rw[ST][1].z,   \
                              (uint32_t)rw[ST][1].w};                                                \
      _Pragma("unroll")                                                                              \
      for (int q = 0; q < 4; ++q) {                                                                  \
        ldw[buf][cl][8 * ((q + r4) & 3) + kg] = w0[q];                                               \
        ldw[buf][cl][8 * ((q + r4) & 3) + kg + 4] = w1[q];                                           \
      }                                                                                              \
    }                                                                                                \
  }
#define KSTEPS(ST, I, G)                                                                             \
  {                                                                                                  \
    const int i = (I), j = jlo + i, buf = (j >> 1) & 1;                                              \
    const v4i a0 = *(const v4i *)(X + (j & 1) * 1024 + lane * 16);                                   \
    const int bp = 8 * ((kg + r4) & 3);                                                              \
    const v4i b0 = *(const v4i *)&ldw[buf][cl][bp], b1 = *(const v4i *)&ldw[buf][cl][bp + 4];        \
    _Pragma("unroll")                                                                                 \
    for (int s = 0; s < 8; ++s) {                                                                     \
      const uint32_t d = (s < 4) ? ((const uint32_t *)&b0)[s] : ((const uint32_t *)&b1)[s - 4];      \
      const int b = (int)(((j & 1) ? (d >> 4) : d) & 0x0F0F0F0Fu);                                   \
      const int a = ((const uint32_t *)&a0)[s & 3];                                                  \
      G[s & 1] = __builtin_amdgcn_mfma_i32_16x16x16i8(a, b, G[s & 1], 0, 0, 0);                      \
    }                                                                                                \
    if (j & 1) {   /* the group that ends here */                                                    \
      outv = __builtin_fmaf((float)(G[0].x + G[1].y) * 0.01f, 0.02f, outv);                          \
      G[0] = (v4i){0, 0, 0, 0}; G[1] = (v4i){0, 0, 0, 0};                                            \
    }                                                                                                \
  }
#define BATCH(I)                                                                                     \
  {                                                                                                  \
    const int base = (I);                                                                            \
    /* the loads of these four stages were issued two iterations ago (DEPTH = 8): all older ones    \
       are done when only the previous iteration's (four lines) may remain */                        \
    if (base + HB + DEPTH - HB <= nh) asm volatile("s_waitcnt vmcnt(4)" ::: "memory");               \
    else asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                                            \
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");   /* the readers of the buffers are done */   \
    HALF(0, base); HALF(1, base + 1); HALF(2, base + 2); HALF(3, base + 3);                          \
    __syncthreads();                                                                                 \
    if (base + HB + DEPTH - HB < nh) issue(base + DEPTH, 0);                                         \
    if (base + HB + DEPTH - HB + 1 < nh) issue(base + DEPTH + 1, 1);                                 \
    if (base + HB + DEPTH - HB + 2 < nh) issue(base + DEPTH + 2, 2);                                 \
    if (base + HB + DEPTH - HB + 3 < nh) issue(base + DEPTH + 3, 3);                                 \
    KSTEPS(0, base, g0); KSTEPS(1, base + 1, g0);                                                    \
    KSTEPS(2, base + 2, g1); KSTEPS(3, base + 3, g1);                                                \
  }
  for (int i = 0; i + HB <= nh; i += HB) BATCH(i);
#undef BATCH
#undef KSTEPS
#undef HALF
  out[0] = (unsigned)outv;
}

// One wavefront a block, 16 columns its own; the row's half-blocks in groups of four.
template <int DEPTH>   // stages in the weight ring: 8 (two iterations of cover) or 4
__global__ void __launch_bounds__(64, 2) batch8(const uint8_t *__restrict__ W, int wstride, int nhb, int splitk,
                                             const int8_t *__restrict__ X, unsigned *__restrict__ out) {
  static_assert(DEPTH % 8 == 0, "a multiple of eight stages");
  constexpr int HB = 8;                                   // half-blocks an iteration
  __shared__ __align__(16) uint32_t ldw[2][16][32];       // the two block-parity buffers
  const int lane = threadIdx.x & 63, cl = lane & 15, kg = lane >> 4, r4 = cl & 3;
  const int n = blockIdx.x * 16 + cl;
  const int per = (nhb / splitk) & ~1, jlo = blockIdx.y * per, nh = per;   // whole blocks a split
  const uint8_t *wb = W + (int64_t)n * wstride;
  v4i rw[DEPTH][2];
  auto issue = [&](int i, int st) {                       // the two lines of half-block i's block
    const int64_t off = (int64_t)128 * ((jlo + i) >> 1) + 16 * kg;
    rw[st][0] = *(const v4i *)(wb + off);
    rw[st][1] = *(const v4i *)(wb + off + 64);
  };
  for (int s = 0; s < DEPTH && s < nh; s += 2) issue(s, s);          // a block's lines go with its even half-block
  v4i g0[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}}, g1[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}}, g2[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}}, g3[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  float outv = 0.f;
#define HALF(ST, I)                                                                                  \
  {                                                                                                  \
    const int i = (I), j = jlo + i, buf = (j >> 1) & 1;                                              \
    if ((j & 1) == 0) {   /* a new block: its eight dwords, both lines */                            \
      const uint32_t w0[4] = {(uint32_t)rw[ST][0].x, (uint32_t)rw[ST][0].y, (uint32_t)rw[ST][0].z,   \
                              (uint32_t)rw[ST][0].w};                                                \
      const uint32_t w1[4] = {(uint32_t)rw[ST][1].x, (uint32_t)rw[ST][1].y, (uint32_t)rw[ST][1].z,   \
                              (uint32_t)rw[ST][1].w};                                                \
      _Pragma("unroll")                                                                              \
      for (int q = 0; q < 4; ++q) {                                                                  \
        ldw[buf][cl][8 * ((q + r4) & 3) + kg] = w0[q];                                               \
        ldw[buf][cl][8 * ((q + r4) & 3) + kg + 4] = w1[q];                                           \
      }                                                                                              \
    }                                                                                                \
  }
#define KSTEPS(ST, I, G)                                                                             \
  {                                                                                                  \
    const int i = (I), j = jlo + i, buf = (j >> 1) & 1;                                              \
    const v4i a0 = *(const v4i *)(X + (j & 1) * 1024 + lane * 16);                                   \
    const int bp = 8 * ((kg + r4) & 3);                                                              \
    const v4i b0 = *(const v4i *)&ldw[buf][cl][bp], b1 = *(const v4i *)&ldw[buf][cl][bp + 4];        \
    _Pragma("unroll")                                                                                 \
    for (int s = 0; s < 8; ++s) {                                                                     \
      const uint32_t d = (s < 4) ? ((const uint32_t *)&b0)[s] : ((const uint32_t *)&b1)[s - 4];      \
      const int b = (int)(((j & 1) ? (d >> 4) : d) & 0x0F0F0F0Fu);                                   \
      const int a = ((const uint32_t *)&a0)[s & 3];                                                  \
      G[s & 1] = __builtin_amdgcn_mfma_i32_16x16x16i8(a, b, G[s & 1], 0, 0, 0);                      \
    }                                                                                                \
    if (j & 1) {   /* the group that ends here */                                                    \
      outv = __builtin_fmaf((float)(G[0].x + G[1].y) * 0.01f, 0.02f, outv);                          \
      G[0] = (v4i){0, 0, 0, 0}; G[1] = (v4i){0, 0, 0, 0};                                            \
    }                                                                                                \
  }
#define BATCH(I)                                                                                     \
  {                                                                                                  \
    const int base = (I);                                                                            \
    if (base + 2 * HB <= nh) asm volatile("s_waitcnt vmcnt(8)" ::: "memory");                        \
    else asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                                            \
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");                                               \
    HALF(0, base); HALF(1, base + 1); HALF(2, base + 2); HALF(3, base + 3);                          \
    HALF(4, base + 4); HALF(5, base + 5); HALF(6, base + 6); HALF(7, base + 7);                      \
    __syncthreads();                                                                                 \
    if (base + 2 * HB <= nh) issue(base + HB, 0);                                                    \
    if (base + 2 * HB + 1 <= nh) issue(base + HB + 1, 1);                                            \
    if (base + 2 * HB + 2 <= nh) issue(base + HB + 2, 2);                                            \
    if (base + 2 * HB + 3 <= nh) issue(base + HB + 3, 3);                                            \
    if (base + 2 * HB + 4 <= nh) issue(base + HB + 4, 4);                                            \
    if (base + 2 * HB + 5 <= nh) issue(base + HB + 5, 5);                                            \
    if (base + 2 * HB + 6 <= nh) issue(base + HB + 6, 6);                                            \
    if (base + 2 * HB + 7 <= nh) issue(base + HB + 7, 7);                                            \
    KSTEPS(0, base, g0); KSTEPS(1, base + 1, g0);                                                    \
    KSTEPS(2, base + 2, g1); KSTEPS(3, base + 3, g1);                                                \
    KSTEPS(4, base + 4, g2); KSTEPS(5, base + 5, g2);                                                \
    KSTEPS(6, base + 6, g3); KSTEPS(7, base + 7, g3);                                                \
  }
  for (int i = 0; i + HB <= nh; i += HB) BATCH(i);
#undef BATCH
#undef KSTEPS
#undef HALF
  out[0] = (unsigned)outv;
}

template <int DEPTH>
int run(const char *name, int wstride, int nhb, int sk, std::vector<uint8_t *> &A, const int8_t *X, unsigned *out, hipEvent_t e0, hipEvent_t e1, int nbytes) {
  std::vector<float> ts;
  for (int r = 0; r < 24; ++r) {
    CK(hipEventRecord(e0));
    hipLaunchKernelGGL((batch4<DEPTH>), dim3(624, sk), dim3(64), 0, 0, A[r & 3], wstride, nhb, sk, X, out);
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
  }
  std::sort(ts.begin(), ts.end());
  printf("  %-52s %4.0f GB/s (%6.1f us for 33.2 MB)\n", name, nbytes / ts[ts.size() / 2] / 1e6, ts[ts.size() / 2] * 1000);
  return 0;
}

template <int DEPTH>
int run8(const char *name, int wstride, int nhb, int sk, std::vector<uint8_t *> &A, const int8_t *X, unsigned *out, hipEvent_t e0, hipEvent_t e1, int nbytes) {
  std::vector<float> ts;
  for (int r = 0; r < 24; ++r) {
    CK(hipEventRecord(e0));
    hipLaunchKernelGGL((batch8<DEPTH>), dim3(624, sk), dim3(64), 0, 0, A[r & 3], wstride, nhb, sk, X, out);
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
  }
  std::sort(ts.begin(), ts.end());
  printf("  %-52s %4.0f GB/s (%6.1f us for 33.2 MB)\n", name, nbytes / ts[ts.size() / 2] / 1e6, ts[ts.size() / 2] * 1000);
  return 0;
}

int main() {
  const int N = 9984, wstride = 3328, nhb = wstride / 64, nbytes = N * wstride;
  std::vector<uint8_t *> A(4);
  std::vector<uint8_t> h(nbytes, 3);
  for (int i = 0; i < 4; ++i) { CK(hipMalloc(&A[i], nbytes)); CK(hipMemcpy(A[i], h.data(), nbytes, hipMemcpyHostToDevice)); }
  int8_t *X; CK(hipMalloc(&X, 2048)); CK(hipMemset(X, 1, 2048));
  unsigned *out; CK(hipMalloc(&out, 1 << 20));
  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  run<8>("four half-blocks an iteration, ring 8 (one wavefront a block)", wstride, nhb, 1, A, X, out, e0, e1, nbytes);
  run<4>("four half-blocks an iteration, ring 4 (one wavefront a block)", wstride, nhb, 1, A, X, out, e0, e1, nbytes);
  run<8>("four half-blocks an iteration, ring 8, K in 2", wstride, nhb, 2, A, X, out, e0, e1, nbytes);
  run8<8>("eight half-blocks an iteration, ring 8 (one wavefront a block)", wstride, nhb, 1, A, X, out, e0, e1, nbytes);
  run8<16>("eight half-blocks an iteration, ring 16 (one wavefront a block)", wstride, nhb, 1, A, X, out, e0, e1, nbytes);
  return 0;
}
