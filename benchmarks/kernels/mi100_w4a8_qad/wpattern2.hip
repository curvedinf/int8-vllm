// Why does the weight-streaming GEMM read at 250 GB/s when its address sequence reads at 731 with
// nothing but loads (wpattern.hip)?  The kernel's structure, rebuilt around the same loads: a
// register ring issued STAGES half-blocks ahead, weights staged through LDS, a barrier an iteration,
// LDS reads, eight MFMAs.  Plain local arrays and constant stage indices (a STEP macro, as the real
// kernel): a dynamic ring index or a member array sends the ring to scratch and measures that.
// Variants: four wavefronts a block with a block-wide barrier (the kernel's), one wavefront a block
// (its barrier is free), rings of three and four, and two to eight times the wavefronts over K.
// Measured on one MI100 at the 105 W cap (gate_up's per-rank weight, 33.2 MB): 312 GB/s for the
// kernel's structure, 322-368 for one wavefront a block, 248-331 with more wavefronts.  Nothing here
// is a design: it locates the limit (the serial chain of each half-block) for wpattern3.hip.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
typedef int v4i __attribute__((ext_vector_type(4)));
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("%s -> %s\n", #x, hipGetErrorString(e)); return 1; } } while (0)

// NW wavefronts a block, each owning 16 columns; the ring STAGES deep (data for half-block i was
// issued at i - STAGES; at step i the loads of the previous STAGES - 1 steps may still be outstanding:
// an even step issues three (two weight lines and a code piece), an odd one the code piece).
template <int NW, int STAGES>
__global__ void __launch_bounds__(64 * NW) gemmlike(const uint8_t *__restrict__ W, int wstride, int nhb, int splitk,
                                                    const int8_t *__restrict__ X, unsigned *__restrict__ out) {
  constexpr int NP = (STAGES - 1) + 2 * ((STAGES - 1 + 1) / 2);
  __shared__ __align__(16) uint32_t ldw[NW][2][16][32];
  __shared__ __align__(16) uint32_t lda[NW][2][64][4];
  const int t = threadIdx.x, wave = t >> 6, lane = t & 63, cl = lane & 15, kg = lane >> 4, r4 = cl & 3;
  const int n = (blockIdx.x * NW + wave) * 16 + cl;
  const int per = nhb / splitk, jlo = blockIdx.y * per, nh = per;
  const uint8_t *wb = W + (int64_t)n * wstride;
  v4i rw[STAGES][2], ra[STAGES], acc[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  float outv = 0.f;
  auto issue = [&](int i, int st) {
    const int j = jlo + i;
    if (i == 0 || (j & 1) == 0) {
      const int64_t off = (int64_t)128 * (j >> 1) + 16 * kg;
      rw[st][0] = *(const v4i *)(wb + off);
      rw[st][1] = *(const v4i *)(wb + off + 64);
    }
    ra[st] = *(const v4i *)(X + (j & 1) * 1024 + lane * 16);
  };
#define STEP(SC, I)                                                                                   \
  {                                                                                                   \
    const int ii = (I), j = jlo + ii;   /* ii: the outer loop's i must stay visible */                                                                   \
    if (ii + STAGES - 1 < nh) asm volatile("s_waitcnt vmcnt(%0)" ::"n"(NP) : "memory");                \
    else asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                                             \
    const int buf = (j >> 1) & 1, abuf = j & 1;                                                       \
    if (ii == 0 || (j & 1) == 0) {                                                                     \
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");                                              \
      const uint32_t w0[4] = {(uint32_t)rw[SC][0].x, (uint32_t)rw[SC][0].y, (uint32_t)rw[SC][0].z,    \
                              (uint32_t)rw[SC][0].w};                                                 \
      const uint32_t w1[4] = {(uint32_t)rw[SC][1].x, (uint32_t)rw[SC][1].y, (uint32_t)rw[SC][1].z,    \
                              (uint32_t)rw[SC][1].w};                                                 \
      _Pragma("unroll")                                                                               \
      for (int q = 0; q < 4; ++q) {                                                                   \
        ldw[wave][buf][cl][8 * ((q + r4) & 3) + kg] = w0[q];                                          \
        ldw[wave][buf][cl][8 * ((q + r4) & 3) + kg + 4] = w1[q];                                      \
      }                                                                                               \
    }                                                                                                 \
    *(v4i *)&lda[wave][abuf][lane][0] = ra[SC];                                                       \
    __syncthreads();                                                                                  \
    if (ii + STAGES < nh) issue(ii + STAGES, SC);                                                       \
    const int bp = 8 * ((kg + r4) & 3);                                                               \
    const v4i b0 = *(const v4i *)&ldw[wave][buf][cl][bp], b1 = *(const v4i *)&ldw[wave][buf][cl][bp + 4]; \
    const v4i a0 = *(const v4i *)&lda[wave][abuf][lane ^ 8][0];                                       \
    _Pragma("unroll")                                                                                 \
    for (int s = 0; s < 8; ++s) {                                                                     \
      const uint32_t d = (s < 4) ? ((const uint32_t *)&b0)[s] : ((const uint32_t *)&b1)[s - 4];       \
      const int b = (int)(((j & 1) ? (d >> 4) : d) & 0x0F0F0F0Fu);                                    \
      const int a = ((const uint32_t *)&a0)[s & 3];                                                   \
      acc[s & 1] = __builtin_amdgcn_mfma_i32_16x16x16i8(a, b, acc[s & 1], 0, 0, 0);                   \
    }                                                                                                 \
    if (j & 1) {                                                                                      \
      outv = __builtin_fmaf((float)(acc[0].x + acc[1].y) * 0.01f, 0.02f, outv);                       \
      acc[0] = (v4i){0, 0, 0, 0}; acc[1] = (v4i){0, 0, 0, 0};                                         \
    }                                                                                                 \
  }
  for (int s = 0; s < STAGES && s < nh; ++s) issue(s, s);
  int i = 0;
  for (; i + STAGES <= nh; i += STAGES) {
#if STAGES == 3
    STEP(0, i); STEP(1, i + 1); STEP(2, i + 2);
#elif STAGES == 4
    STEP(0, i); STEP(1, i + 1); STEP(2, i + 2); STEP(3, i + 3);
#else
    STEP(0, i); STEP(1, i + 1); STEP(2, i + 2); STEP(3, i + 3); STEP(4, i + 4); STEP(5, i + 5);
#endif
  }
  if (i < nh) { STEP(0, i); ++i; }                      // the last steps, their stages in order
  if (i < nh) { STEP(1, i); ++i; }
  if constexpr (STAGES > 2) { if (i < nh) { STEP(2, i); ++i; } }
  if constexpr (STAGES > 3) { if (i < nh) { STEP(3, i); ++i; } }
  if constexpr (STAGES > 4) { if (i < nh) { STEP(4, i); ++i; } }
  if constexpr (STAGES > 5) { if (i < nh) { STEP(5, i); ++i; } }
#undef STEP
  if (outv == 1.25f) out[0] = (unsigned)outv;
}

template <int NW, int STAGES>
int run(const char *name, int wstride, int nhb, int sk, std::vector<uint8_t *> &A, const int8_t *X, unsigned *out, hipEvent_t e0, hipEvent_t e1, int nbytes) {
  std::vector<float> ts;
  const int blocks = 624 / NW;
  for (int r = 0; r < 24; ++r) {
    CK(hipEventRecord(e0));
    hipLaunchKernelGGL((gemmlike<NW, STAGES>), dim3(blocks, sk), dim3(64 * NW), 0, 0, A[r & 3], wstride, nhb, sk, X, out);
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
  run<4, 3>("the kernel's structure: 4 wavefronts a block, ring 3", wstride, nhb, 1, A, X, out, e0, e1, nbytes);
  run<1, 3>("one wavefront a block, ring 3", wstride, nhb, 1, A, X, out, e0, e1, nbytes);
  run<1, 4>("one wavefront a block, ring 4", wstride, nhb, 1, A, X, out, e0, e1, nbytes);
  run<1, 3>("one wavefront a block, ring 3, K in 2 (1248 wavefronts)", wstride, nhb, 2, A, X, out, e0, e1, nbytes);
  run<1, 4>("one wavefront a block, ring 4, K in 2 (1248 wavefronts)", wstride, nhb, 2, A, X, out, e0, e1, nbytes);
  run<1, 3>("one wavefront a block, ring 3, K in 4 (2496 wavefronts)", wstride, nhb, 4, A, X, out, e0, e1, nbytes);
  run<1, 4>("one wavefront a block, ring 4, K in 4 (2496 wavefronts)", wstride, nhb, 4, A, X, out, e0, e1, nbytes);
  run<1, 4>("one wavefront a block, ring 4, K in 8 (4992 wavefronts)", wstride, nhb, 8, A, X, out, e0, e1, nbytes);
  run<2, 4>("two wavefronts a block, ring 4, K in 2", wstride, nhb, 2, A, X, out, e0, e1, nbytes);
  return 0;
}
