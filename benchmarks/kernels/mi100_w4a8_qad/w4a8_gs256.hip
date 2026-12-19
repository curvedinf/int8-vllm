// w4a8_gs256.hip — Muse Glimmer 1.5 QAD W4A8 GEMM on gfx908 (MI100): group-256, coalesced pipeline.
//
// Numerics (Meta's q4_zpf16_a8 inference contract; the deployed checkpoint uses group size 256):
//   y[m,n] = a_scale[m] * sum_g scale[n,g] * ( dot_g(q[n,:], a[m,:]) + offset[n,g] * asum_g[m] )
//   q: uint4 codes; scale/offset fp16 [N, G], G = K/256; a: int8 codes [M, K]; a_scale fp16 [M].
//   dot_g and asum_g are exact int32; the group term is FP32; the output is BF16.
//   Here: t = fmaf(offset, asum, (float)dot); acc = fmaf(t, scale, acc); out = (bf16)(acc * (float)a_scale[m]).
//
// Inputs are consumed as the checkpoint stores them:
//   X [M, K] int8 row-major; W [N, K/2] uint8 "packed" layout (pack_q4_zpf16_linear): within
//   each 256-element block, byte j holds code j (low nibble) and code 128 + j (high nibble).
//   k-steps 0..15 of a block read low nibbles of bytes 8s + 4(l/32) .. +3; k-steps 16..31 read
//   the high nibbles of the same bytes. S, O fp16 [N, G] are paired into scale|offset words.
//
// MFMA register layouts (gfx908, wave64; measured in mfma_layout_probe.hip):
//   v_mfma_i32_32x32x8i8: A: lane = r%32 + 32*(k/4), byte k%4;  B: lane = c%32 + 32*(k/4), byte k%4;
//                        C: lane = c%32 + 32*((r%8)/4), slot j = 4*(r/8) + (r%8)%4.
//
// Structure (docs/gfx908_mfma_valu_benchmark.md and the ablations on this kernel):
//   - a wavefront runs one 32x32x8 MFMA at a time (64 cycles): four wavefronts per block, each
//     owning 32 rows x 128 columns (four MFMA per k-step), so every CU quad issues MFMA continuously;
//   - a stage is a quarter group (64 k). Activations and weights go global -> registers -> LDS
//     ring. Every global load instruction reads 1 KB of contiguous memory (64 lanes x 16 bytes =
//     16 rows or columns x their 64 stage bytes). Loading each lane's own bytes instead (16 of 64
//     bytes in 64 different rows per instruction) saturates L2/HBM with partial lines: the same
//     kernel then ran at 39 ms / 27 TOPS on 8192x9984x6656 instead of 29 ms / 37 TOPS;
//   - two register sets alternate every stage in front of a three-deep LDS ring, so each stage's
//     global loads are in flight for two whole stages before they are waited on;
//   - grid is column-tile fastest, so concurrently running blocks share activation rows in L2.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <rocm_smi/rocm_smi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v16i __attribute__((ext_vector_type(16)));

#define GS 256
#define TILE_M 128
#define TILE_N 128
#define SK 8             // k-steps of 8 per stage (a quarter of a group)
#define NBUF 3           // stages kept in LDS

struct StageRegs {
  v4i a[2], b[2];   // this thread's two 16-byte pieces of activations and of weights
  uint32_t so[2];   // scale|offset of the two weight columns when the stage starts a group
};

struct Params {
  const int8_t *X;
  const __half *AS;
  const uint8_t *W;
  const uint32_t *SO;   // [G][N] scale fp16 low | offset fp16 high
  __hip_bfloat16 *Y;
  int M, N, K;
};

__global__ void __launch_bounds__(256, 1) w4a8_gs256(Params p) {
  __shared__ __align__(16) uint32_t As[NBUF][2][SK][TILE_M];        // [buf][half l/32][k-step][row]: activation word
  __shared__ __align__(16) uint32_t Bs[NBUF][SK][2][TILE_N / 4][4]; // [buf][k-step][half][lrow][c']: packed weight word
  __shared__ __align__(16) uint32_t Sc[2][TILE_N / 4][4];           // [group parity][lrow][c']: scale|offset
  __shared__ __align__(16) uint32_t Asm[4][2][TILE_M / 4];          // [wave][group parity][row]: group sums

  const int t = threadIdx.x, wave = t >> 6, lane = t & 63;
  const int lrow = lane & 31, lh = lane >> 5;
  const int n0 = blockIdx.x * TILE_N, m0 = blockIdx.y * TILE_M;   // column tile fastest
  const int K = p.K, N = p.N, M = p.M, G = K / GS, nst = G * 4;

  // coalesced load mapping: 64 lanes x 16 bytes = 16 rows (or columns) x 64 stage bytes
  const int lsel = lane >> 2, lpiece = lane & 3;   // lane -> row/column within 16, 16-byte piece

  float out[4][16];
  v16i acc[4];
#pragma unroll
  for (int c = 0; c < 4; ++c)
#pragma unroll
    for (int j = 0; j < 16; ++j) out[c][j] = 0.f;

  int buf = 0, g = 0;   // set per stage; used by store_stage

  auto load_stage = [&](int st, StageRegs &r) {
    const int gg = st >> 2, q = st & 3, k0 = gg * GS + q * 64;
    // activations: wave w, pieces i = 0,1 -> rows m0 + 32w + 16i + lsel
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int m = m0 + wave * 32 + i * 16 + lsel;
      r.a[i] = (m < M && k0 + 64 <= K) ? *(const v4i *)(p.X + (int64_t)m * K + k0 + lpiece * 16) : (v4i){0, 0, 0, 0};
    }
    // weights: wave w, pieces i = 0,1 -> columns n0 + 32w + 16i + lsel
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int nc = n0 + wave * 32 + i * 16 + lsel;
      const uint8_t *wb = p.W + (int64_t)nc * (K / 2) + gg * 128 + (q & 1) * 64 + lpiece * 16;
      r.b[i] = (nc < N && k0 < K) ? *(const v4i *)wb : (v4i){0, 0, 0, 0};
      r.so[i] = (q == 0 && nc < N) ? *(const uint32_t *)&p.SO[(int64_t)gg * N + nc] : 0u;
    }
  };
  auto store_stage = [&](const StageRegs &r) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // 16 bytes = k-steps 2*lpiece, 2*lpiece+1; low half then high half
      const uint32_t wa[4] = {(uint32_t)r.a[i].x, (uint32_t)r.a[i].y, (uint32_t)r.a[i].z, (uint32_t)r.a[i].w};
      const int row = wave * 32 + i * 16 + lsel;
#pragma unroll
      for (int d = 0; d < 4; ++d) As[buf][d & 1][2 * lpiece + (d >> 1)][row] = wa[d];
      const uint32_t wb[4] = {(uint32_t)r.b[i].x, (uint32_t)r.b[i].y, (uint32_t)r.b[i].z, (uint32_t)r.b[i].w};
      const int col = wave * 32 + i * 16 + lsel, c = col >> 5, lr = col & 31;
#pragma unroll
      for (int d = 0; d < 4; ++d) Bs[buf][2 * lpiece + (d >> 1)][d & 1][lr][c] = wb[d];
      if (r.so[i]) Sc[g & 1][lr][c] = r.so[i];   // only set when the stage starts a group
    }
  };

  // Two register sets alternate every stage; a set is refilled only after its stage has been stored
  // to the ring, so each stage's global loads are in flight for two whole stages.
  StageRegs r[2];

  // One stage iteration. SLOT is the register set holding stage st+1 (loaded two stages earlier).
  int asum = 0;  // sum of the group's int8 codes over this lane's row (both halves)
  auto stage_body = [&](auto par, int st) {
    constexpr int SLOT = decltype(par)::value;
    const int q = st & 3;
    buf = (st + 1) % NBUF;
    g = (st + 1) >> 2;
    if (st + 1 < nst) store_stage(r[SLOT]);   // stage st+1 lands in the ring; its buffer held stage st-2
    if (st + 3 < nst) load_stage(st + 3, r[SLOT]);
    if (q == 0) asum = 0;
    const int myrow = wave * 32 + lrow;
    const uint32_t mask = 0x0F0F0F0Fu;
    const int cbuf = st % NBUF;
#pragma unroll
    for (int s = 0; s < SK; ++s) {
      v4i P = *(const v4i *)&Bs[cbuf][s][lh][lrow][0];
      const uint32_t aown = As[cbuf][lh][s][myrow], aoth = As[cbuf][lh ^ 1][s][myrow];
      asum += __builtin_amdgcn_sdot4((int)aown, 0x01010101, 0, false) + __builtin_amdgcn_sdot4((int)aoth, 0x01010101, 0, false);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t b = (q < 2) ? ((uint32_t)P[c] & mask) : (((uint32_t)P[c] >> 4) & mask);
        const v16i zero = (v16i){0};
        acc[c] = (q == 0 && s == 0) ? __builtin_amdgcn_mfma_i32_32x32x8i8((int)aown, (int)b, zero, 0, 0, 0)
                                    : __builtin_amdgcn_mfma_i32_32x32x8i8((int)aown, (int)b, acc[c], 0, 0, 0);
      }
    }
    if (q == 3) {  // ---- end of a group: epilogue ----
      const int gg = st >> 2;
      if (lh == 0) Asm[wave][gg & 1][lrow] = (uint32_t)asum;
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");  // the other lanes' group sums are visible
      v4i asum4[4];
#pragma unroll
      for (int qq = 0; qq < 4; ++qq) asum4[qq] = *(const v4i *)&Asm[wave][gg & 1][4 * lh + 8 * qq];
      v4i so = *(const v4i *)&Sc[gg & 1][lrow][0];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float sc = (float)__builtin_bit_cast(__half, (unsigned short)(so[c] & 0xFFFF));
        const float of = (float)__builtin_bit_cast(__half, (unsigned short)(so[c] >> 16));
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float tm = __builtin_fmaf(of, (float)asum4[j >> 2][j & 3], (float)acc[c][j]);
          out[c][j] = __builtin_fmaf(tm, sc, out[c][j]);
        }
      }
    }
    __syncthreads();
  };

  load_stage(0, r[0]);
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  store_stage(r[0]);
  if (nst > 1) {
    load_stage(1, r[0]);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  }
  if (nst > 2) load_stage(2, r[1]);
  __syncthreads();

  for (int st = 0; st < nst; ++st) {
    if (st & 1)
      stage_body(std::integral_constant<int, 1>{}, st);
    else
      stage_body(std::integral_constant<int, 0>{}, st);
  }

#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int m = m0 + wave * 32 + 4 * lh + (j & 3) + 8 * (j >> 2);
    if (m >= M) continue;
    const float as = (float)p.AS[m];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int n = n0 + 32 * c + lrow;
      if (n < N) p.Y[(int64_t)m * N + n] = __float2bfloat16(out[c][j] * as);
    }
  }
}

// ---------------------------------------------------------------------------
// Host: data in checkpoint layout, double-precision reference, Meta's bound, timing.
// ---------------------------------------------------------------------------
#define CHK(x)                                                                 \
  do {                                                                         \
    hipError_t e_ = (x);                                                       \
    if (e_ != hipSuccess) {                                                    \
      printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

struct Problem {
  int M, N, K, G;
  std::vector<uint8_t> w;         // [N][K/2] checkpoint packed layout
  std::vector<__half> sc, of;     // [N][G]
  std::vector<int8_t> a;          // [M][K]
  std::vector<__half> as;         // [M]
  std::vector<uint32_t> SO;       // [G][N]
  std::vector<uint8_t> q;         // [N][K] codes (reference only)
};

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static double rnd() {
  rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
  return (rng >> 11) * (1.0 / 9007199254740992.0);
}

static Problem make_problem(int M, int N, int K, bool extreme = false) {
  Problem p;
  p.M = M; p.N = N; p.K = K; p.G = K / GS;
  p.q.resize((size_t)N * K); p.sc.resize((size_t)N * p.G); p.of.resize((size_t)N * p.G);
  p.a.resize((size_t)M * K); p.as.resize(M);
  p.w.resize((size_t)N * (K / 2)); p.SO.resize((size_t)p.G * N);
  for (int n = 0; n < N; ++n)
    for (int g = 0; g < p.G; ++g) {
      float s = 0.004f + 0.076f * (float)rnd(), o = -1.f + 2.f * (float)rnd();
      if (extreme) { s = (rnd() < 0.5) ? 0.0005f : 0.25f; o = (rnd() < 0.5) ? -7.5f : 7.5f; }
      p.sc[(size_t)n * p.G + g] = __float2half(s);
      p.of[(size_t)n * p.G + g] = __float2half(o);
    }
  for (size_t i = 0; i < p.q.size(); ++i) p.q[i] = (uint8_t)(rnd() * 16);
  for (int n = 0; n < N; ++n)
    for (int b = 0; b < K / GS; ++b)
      for (int j = 0; j < GS / 2; ++j)  // byte j: code j low, code 128 + j high
        p.w[(size_t)n * (K / 2) + b * 128 + j] = p.q[(size_t)n * K + b * GS + j] | (uint8_t)(p.q[(size_t)n * K + b * GS + 128 + j] << 4);
  for (size_t i = 0; i < p.a.size(); ++i) p.a[i] = (int8_t)(rnd() * 255 - 127);
  for (int m = 0; m < M; ++m) p.as[m] = __float2half((float)(0.0005 + 0.02 * rnd()));
  for (int g = 0; g < p.G; ++g)
    for (int n = 0; n < N; ++n) {
      unsigned short sb, ob;
      __half hs = p.sc[(size_t)n * p.G + g], ho = p.of[(size_t)n * p.G + g];
      memcpy(&sb, &hs, 2); memcpy(&ob, &ho, 2);
      p.SO[(size_t)g * N + n] = (uint32_t)sb | ((uint32_t)ob << 16);
    }
  return p;
}

// Meta's q4_zpf16_a8_exact in double, its residual and bound (test_q4_zpf16_a8_linear.check_linear).
static double check(const Problem &p, const std::vector<__hip_bfloat16> &y, bool print) {
  const int M = p.M, N = p.N, G = p.G, K = p.K;
  std::vector<double> gsum((size_t)M * G), ex((size_t)M * N), res((size_t)M * N), colmax(N, 0.0);
  for (int m = 0; m < M; ++m)
    for (int g = 0; g < G; ++g) {
      int s = 0;
      for (int i = 0; i < GS; ++i) s += p.a[(size_t)m * K + g * GS + i];
      gsum[(size_t)m * G + g] = s;
    }
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0, r = 0;
      for (int g = 0; g < G; ++g) {
        double dot = 0;
        for (int i = 0; i < GS; ++i) dot += (double)p.a[(size_t)m * K + g * GS + i] * p.q[(size_t)n * K + g * GS + i];
        const double s = (double)(float)p.sc[(size_t)n * G + g], o = (double)(float)p.of[(size_t)n * G + g];
        acc += (dot + o * gsum[(size_t)m * G + g]) * s;
        r += std::abs(gsum[(size_t)m * G + g]) * std::abs(s * (o + 8));
      }
      const double as = (double)(float)p.as[m];
      ex[(size_t)m * N + n] = (double)(float)(acc * as);
      res[(size_t)m * N + n] = r * as;
      colmax[n] = std::max(colmax[n], std::abs(ex[(size_t)m * N + n]));
    }
  long bad = 0;
  double worst = -1e300;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      const float got = (float)y[(size_t)m * N + n];
      const double e = std::abs((double)got - ex[(size_t)m * N + n]);
      const double bound = std::abs(ex[(size_t)m * N + n]) * 0x1p-8 + res[(size_t)m * N + n] * 0x1p-21 + colmax[n] * 0x1p-16;
      worst = std::max(worst, e - bound);
      if (e > bound) ++bad;
    }
  if (print) printf("  M=%d N=%d K=%d: %ld outputs outside Meta's bound; worst (error - bound) = %.3g -> %s\n",
                    M, N, K, bad, worst, (bad == 0 && worst <= 0) ? "PASS" : "FAIL");
  return (bad == 0 && worst <= 0) ? 0.0 : worst;
}

struct Dev {
  int8_t *a; __half *as; uint8_t *w; uint32_t *so; __hip_bfloat16 *y;
  Params p;
  void alloc(const Problem &q) {
    CHK(hipMalloc(&a, q.a.size())); CHK(hipMalloc(&as, q.as.size() * 2));
    CHK(hipMalloc(&w, q.w.size())); CHK(hipMalloc(&so, q.SO.size() * 4)); CHK(hipMalloc(&y, (size_t)q.M * q.N * 2));
    CHK(hipMemcpy(a, q.a.data(), q.a.size(), hipMemcpyHostToDevice));
    CHK(hipMemcpy(as, q.as.data(), q.as.size() * 2, hipMemcpyHostToDevice));
    CHK(hipMemcpy(w, q.w.data(), q.w.size(), hipMemcpyHostToDevice));
    CHK(hipMemcpy(so, q.SO.data(), q.SO.size() * 4, hipMemcpyHostToDevice));
    p = Params{a, as, w, so, y, q.M, q.N, q.K};
  }
  void free_() { hipFree(a); hipFree(as); hipFree(w); hipFree(so); hipFree(y); }
};

static void run_kernel(const Problem &q, std::vector<__hip_bfloat16> &y) {
  Dev d; d.alloc(q);
  dim3 grid((q.N + TILE_N - 1) / TILE_N, (q.M + TILE_M - 1) / TILE_M);  // column tile fastest: L2 reuse
  hipLaunchKernelGGL(w4a8_gs256, grid, dim3(256), 0, 0, d.p);
  CHK(hipGetLastError());
  y.resize((size_t)q.M * q.N);
  CHK(hipMemcpy(y.data(), d.y, y.size() * 2, hipMemcpyDeviceToHost));
  d.free_();
}

static std::atomic<bool> g_stop{false};
static std::mutex g_mut;
static std::vector<std::pair<double, std::pair<int, double>>> g_s;
static void sampler(uint32_t dv) {
  while (!g_stop.load()) {
    uint64_t pw = 0; rsmi_frequencies_t f{};
    rsmi_dev_power_ave_get(dv, 0, &pw); rsmi_dev_gpu_clk_freq_get(dv, RSMI_CLK_TYPE_SYS, &f);
    double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    { std::lock_guard<std::mutex> lk(g_mut); g_s.push_back({now, {(int)(f.frequency[f.current] / 1000000), pw / 1e6}}); }
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
  }
}
struct Timed { double ms, mhz, w; };
static Timed time_kernel(const Problem &q, int reps = 5, double run_s = 0.4) {
  Dev d; d.alloc(q);
  dim3 grid((q.N + TILE_N - 1) / TILE_N, (q.M + TILE_M - 1) / TILE_M);  // column tile fastest: L2 reuse
  auto launch = [&] { hipLaunchKernelGGL(w4a8_gs256, grid, dim3(256), 0, 0, d.p); };
  hipEvent_t e0, e1; CHK(hipEventCreate(&e0)); CHK(hipEventCreate(&e1));
  launch(); CHK(hipDeviceSynchronize());
  std::vector<double> ts;
  for (int r = 0; r < 3; ++r) { CHK(hipEventRecord(e0)); launch(); CHK(hipEventRecord(e1)); CHK(hipEventSynchronize(e1)); float ms; CHK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms); }
  std::sort(ts.begin(), ts.end());
  const int iters = std::max(1, (int)(run_s / (ts[1] / 1e3)));
  std::vector<double> all;
  double mhz = 0, wsum = 0; int ns = 0;
  for (int r = 0; r < reps; ++r) {
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    for (int i = 0; i < std::max(1, iters / 4); ++i) launch();
    CHK(hipDeviceSynchronize());
    double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    CHK(hipEventRecord(e0));
    for (int i = 0; i < iters; ++i) launch();
    CHK(hipEventRecord(e1)); CHK(hipEventSynchronize(e1));
    double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    float ms; CHK(hipEventElapsedTime(&ms, e0, e1));
    all.push_back(ms / iters);
    std::vector<std::pair<double, std::pair<int, double>>> s;
    { std::lock_guard<std::mutex> lk(g_mut); for (auto &x : g_s) if (x.first >= t0 && x.first <= t1) s.push_back(x); }
    for (auto &x : s) { mhz += x.second.first; wsum += x.second.second; ++ns; }
  }
  std::sort(all.begin(), all.end());
  Timed t{(double)all[all.size() / 2], ns ? mhz / ns : 0.0, ns ? wsum / ns : 0.0};
  d.free_();
  return t;
}

int main(int argc, char **argv) {
  int mode = argc > 1 ? atoi(argv[1]) : 0;  // 0 test + bench, 1 test only, 2 bench only
  int gpu = 0;
  { const char *v = getenv("ROCR_VISIBLE_DEVICES"); if (v && v[0] >= '0' && v[0] <= '9' && !strchr(v, ',')) gpu = v[0] - '0'; }
  CHK(hipSetDevice(0));
  hipDeviceProp_t prop; CHK(hipGetDeviceProperties(&prop, 0));
  hipFuncAttributes fa; CHK(hipFuncGetAttributes(&fa, (const void *)w4a8_gs256));
  int nb = 0; CHK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void *)w4a8_gs256, 256, 0));
  printf("w4a8_gs256: %s  regs/thread %d  LDS %zu bytes  resident blocks/CU %d (x4 wavefronts)\n", prop.name, fa.numRegs,
         (size_t)fa.sharedSizeBytes, nb);

  if (mode == 0 || mode == 1) {
    printf("correctness (double reference, Meta's bound, group size 256, checkpoint packed layout):\n");
    for (bool extreme : {false, true})
      for (auto s : {std::vector<int>{256, 384, 256}, {200, 300, 512}, {129, 257, 768}, {128, 384, 6656}, {1024, 9984, 6656}}) {
        Problem p = make_problem(s[0], s[1], s[2], extreme);
        std::vector<__hip_bfloat16> y;
        run_kernel(p, y);
        if (check(p, y, true) > 0) { printf("STOP: correctness failure\n"); return 1; }
      }
    printf("correctness: PASS\n");
  }
  if (mode == 0 || mode == 2) {
    bool tel = rsmi_init(0) == RSMI_STATUS_SUCCESS;
    uint32_t nd = 0; if (tel) rsmi_num_monitor_devices(&nd);
    char bus[64]; hipDeviceGetPCIBusId(bus, sizeof bus, 0);
    uint32_t dv = (uint32_t)gpu;
    if (tel) for (uint32_t i = 0; i < nd; ++i) { uint64_t b = 0; rsmi_dev_pci_id_get(i, &b); if (((b >> 8) & 0xFF) == (unsigned)strtoul(bus + 5, nullptr, 16)) { dv = i; break; } }
    std::thread samp;
    if (tel) { samp = std::thread(sampler, dv); std::this_thread::sleep_for(std::chrono::seconds(1)); }
    const bool one = getenv("W4A8_ONE") != nullptr;
    printf("\nthroughput (GPU %d %s): 2*M*N*K per call, median of 5 x %.1f s runs\n", gpu, bus, one ? 0.15 : 0.4);
    printf("%6s %7s %6s | %10s | %8s %7s %6s | %10s\n", "M", "N", "K", "ms", "TOPS", "MFMA%", "W", "MACs/cy/CU");
    for (auto s : {std::vector<int>{8192, 9984, 6656}, {2048, 9984, 6656}, {512, 9984, 6656}, {128, 9984, 6656},
                   {8192, 6656, 5120}, {2048, 6656, 5120}, {2048, 50512, 6656}, {2048, 1280, 6656},
                   {256, 6656, 1024}, {32, 9984, 6656}}) {
      if (one && (s[0] != 8192 || s[1] != 9984)) continue;
      Problem p = make_problem(s[0], s[1], s[2]);
      Timed t = one ? time_kernel(p, 1, 0.15) : time_kernel(p);
      const double flops = 2.0 * p.M * p.N * p.K;
      const double mcy = flops / 2 / (t.ms / 1e3) / (t.mhz * 1e6) / prop.multiProcessorCount;
      printf("%6d %7d %6d | %10.3f | %8.2f %6.1f%% %6.1f | %10.1f\n", p.M, p.N, p.K, t.ms, flops / (t.ms / 1e3) / 1e12,
             100.0 * mcy / 512.0, t.w, mcy);
    }
    g_stop = true; if (samp.joinable()) samp.join(); if (tel) rsmi_shut_down();
  }
  return 0;
}
