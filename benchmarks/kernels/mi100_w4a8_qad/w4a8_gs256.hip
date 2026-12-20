// w4a8_tile_kernel.hip — test harness for the Muse Glimmer 1.5 QAD W4A8 tile GEMM (M > 64) on
// gfx908. The kernel is vllm/model_executor/layers/quantization/fractional_q4/kernels/
// w4a8_tile.hip; this file builds the data in the checkpoint layout, checks every output
// against Meta's bound around a double-precision reference and times the Glimmer shapes.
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

#include <rocm_smi/rocm_smi.h>

// relative to benchmarks/kernels/mi100_w4a8_qad/
#include "../../../vllm/model_executor/layers/quantization/fractional_q4/kernels/w4a8_tile.hip"

using Params = W4A8TileParams;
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
  std::vector<uint8_t> w;         // [N][K/2] linear kernel layout (byte j: code j low, 128 + j high)
  std::vector<__half> sc, of;     // [N][G]
  std::vector<int8_t> a;          // [M][K] codes (reference only)
  std::vector<__half> as;         // [M]
  std::vector<uint32_t> SO;       // [G][N]
  std::vector<uint8_t> q;         // [N][K] codes (reference only)
  // the K slice [k0, k0 + L) the kernel computes (k0 = 0, L = K: whole rows)
  int k0 = 0, L = 0, Gt = 0, b0 = 0;
  std::vector<int8_t> sa;         // [M][L] the slice's codes
  std::vector<uint32_t> tso;      // [Gt][N] scales | offsets of the touched groups
};

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static double rnd() {
  rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
  return (rng >> 11) * (1.0 / 9007199254740992.0);
}

static void set_shard(Problem &p, int k0, int L);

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
  set_shard(p, 0, K);
  return p;
}

// The K slice [k0, k0 + L) of a problem (both multiples of 128): the slice's codes, the scales
// of the full-row groups it touches, and the first byte of its first 256-code block.
static void set_shard(Problem &p, int k0, int L) {
  p.k0 = k0; p.L = L;
  const int g0 = k0 / GS;
  p.Gt = (L / 128 + ((k0 / 128) & 1) + 1) / 2;
  p.b0 = 128 * ((k0 / 128) >> 1);
  p.sa.assign((size_t)p.M * L, 0);
  for (int m = 0; m < p.M; ++m)
    for (int k = 0; k < L; ++k) p.sa[(size_t)m * L + k] = p.a[(size_t)m * p.K + k0 + k];
  p.tso.assign((size_t)p.Gt * p.N, 0);
  for (int g = 0; g < p.Gt; ++g)
    for (int n = 0; n < p.N; ++n) p.tso[(size_t)g * p.N + n] = p.SO[(size_t)(g0 + g) * p.N + n];
}

// Meta's q4_zpf16_a8_exact in double over the slice, its residual and bound
// (test_q4_zpf16_a8_linear.check_linear).
static double check(const Problem &p, const std::vector<__hip_bfloat16> &y, bool print) {
  const int M = p.M, N = p.N, K = p.K, k0 = p.k0, L = p.L;
  const int g0 = k0 / GS, G = p.Gt;
  std::vector<int> gsum((size_t)M * G, 0);
  std::vector<double> ex((size_t)M * N, 0.0), res((size_t)M * N, 0.0), colmax(N, 0.0);
  for (int g = 0; g < G; ++g) {   // the slice's part of each touched group
    const int lo = std::max(k0, (g0 + g) * GS), hi = std::min(k0 + L, (g0 + g) * GS + GS);
    for (int m = 0; m < M; ++m) {
      int s = 0;
      for (int k = lo; k < hi; ++k) s += p.a[(size_t)m * K + k];
      gsum[(size_t)m * G + g] = s;
    }
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double dot = 0;
        for (int k = lo; k < hi; ++k) dot += (double)p.a[(size_t)m * K + k] * p.q[(size_t)n * K + k];
        const double s = (double)(float)p.sc[(size_t)n * p.G + g0 + g], o = (double)(float)p.of[(size_t)n * p.G + g0 + g];
        ex[(size_t)m * N + n] += (dot + o * gsum[(size_t)m * G + g]) * s;
        res[(size_t)m * N + n] += std::abs((double)gsum[(size_t)m * G + g]) * std::abs(s * (o + 8));
      }
  }
  for (int m = 0; m < M; ++m) {
    const double as = (double)(float)p.as[m];
    for (int n = 0; n < N; ++n) {
      ex[(size_t)m * N + n] = (double)(float)(ex[(size_t)m * N + n] * as);
      res[(size_t)m * N + n] *= as;
      colmax[n] = std::max(colmax[n], std::abs(ex[(size_t)m * N + n]));
    }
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
  if (print) printf("  M=%d N=%d K=%d slice[%d,%d): %ld outputs outside Meta's bound; worst (error - bound) = %.3g -> %s\n",
                    M, N, K, k0, k0 + L, bad, worst, (bad == 0 && worst <= 0) ? "PASS" : "FAIL");
  return (bad == 0 && worst <= 0) ? 0.0 : worst;
}

struct Dev {
  int8_t *a; __half *as; uint8_t *w; uint32_t *so; __hip_bfloat16 *y;
  Params p;
  void alloc(const Problem &q) {
    CHK(hipMalloc(&a, q.sa.size())); CHK(hipMalloc(&as, q.as.size() * 2));
    CHK(hipMalloc(&w, q.w.size())); CHK(hipMalloc(&so, q.tso.size() * 4)); CHK(hipMalloc(&y, (size_t)q.M * q.N * 2));
    CHK(hipMemcpy(a, q.sa.data(), q.sa.size(), hipMemcpyHostToDevice));
    CHK(hipMemcpy(as, q.as.data(), q.as.size() * 2, hipMemcpyHostToDevice));
    CHK(hipMemcpy(w, q.w.data(), q.w.size(), hipMemcpyHostToDevice));
    CHK(hipMemcpy(so, q.tso.data(), q.tso.size() * 4, hipMemcpyHostToDevice));
    p = Params{a, as, w + q.b0, so, y, q.M, q.N, q.L, q.k0, q.K / 2};
  }
  void free_() { hipFree(a); hipFree(as); hipFree(w); hipFree(so); hipFree(y); }
};

static void run_kernel(const Problem &q, std::vector<__hip_bfloat16> &y) {
  Dev d; d.alloc(q);
  dim3 grid((q.N + TILE_N - 1) / TILE_N, (q.M + TILE_M - 1) / TILE_M);  // column tile fastest: L2 reuse
  hipLaunchKernelGGL(w4a8_tile_kernel, grid, dim3(256), 0, 0, d.p);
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
  auto launch = [&] { hipLaunchKernelGGL(w4a8_tile_kernel, grid, dim3(256), 0, 0, d.p); };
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
  hipFuncAttributes fa; CHK(hipFuncGetAttributes(&fa, (const void *)w4a8_tile_kernel));
  int nb = 0; CHK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void *)w4a8_tile_kernel, 256, 0));
  printf("w4a8_tile_kernel: %s  regs/thread %d  LDS %zu bytes  resident blocks/CU %d (x4 wavefronts)\n", prop.name, fa.numRegs,
         (size_t)fa.sharedSizeBytes, nb);

  if (mode == 0 || mode == 1) {
    printf("correctness (double reference, Meta's bound, group size 256, checkpoint packed layout):\n");
    // tuples: M, N, K[, k0, L]   (a K slice [k0, k0 + L), a tensor-parallel row shard)
    for (bool extreme : {false, true})
      for (auto s : {std::vector<int>{256, 384, 256}, {200, 300, 512}, {129, 257, 768}, {128, 384, 6656}, {1024, 9984, 6656},
                     {200, 300, 19968, 4992, 4992}, {129, 257, 19968, 14976, 4992}, {256, 384, 1024, 384, 640},
                     {1024, 9984, 19968, 0, 4992}, {1024, 9984, 19968, 9984, 4992}}) {
        Problem p = make_problem(s[0], s[1], s[2], extreme);
        if (s.size() > 3) set_shard(p, s[3], s[4]);
        std::vector<__hip_bfloat16> y;
        run_kernel(p, y);
        if (check(p, y, true) > 0) { printf("STOP: correctness failure\n"); return 1; }
      }
    printf("correctness: PASS\n");
  }
  if (mode == 8) {   // the per-rank serving shapes of the target at TP4: M = 128 (C32 x NS=3 verify),
    // 256 (NS=7) and 2048 (a prefill chunk). qkv, attn_gate (the attention output gate),
    // o, gate_up and down are the five layer GEMMs; lm_head is once per forward. Kshard is
    // the rank's K slice of a row-parallel GEMM.
    bool tel = rsmi_init(0) == RSMI_STATUS_SUCCESS;
    uint32_t nd = 0; if (tel) rsmi_num_monitor_devices(&nd);
    char bus[64]; hipDeviceGetPCIBusId(bus, sizeof bus, 0);
    uint32_t dv = (uint32_t)gpu;
    if (tel) for (uint32_t i = 0; i < nd; ++i) { uint64_t b = 0; rsmi_dev_pci_id_get(i, &b); if (((b >> 8) & 0xFF) == (unsigned)strtoul(bus + 5, nullptr, 16)) { dv = i; break; } }
    std::thread samp;
    if (tel) { samp = std::thread(sampler, dv); std::this_thread::sleep_for(std::chrono::seconds(1)); }
    printf("%4s %6s %7s %6s %6s | %9s | %7s %6s %5s %4s | %6s\n", "M", "N", "K", "Kshard", "layers", "ms", "TOPS", "MFMA%", "MHz", "W", "blocks");
    double sums[3] = {0, 0, 0}, lm[3] = {0, 0, 0}, gf[3] = {0, 0, 0};
    int mi = 0;
    for (int M : {128, 256, 2048}) {
      for (auto s : {std::vector<int>{1280, 6656, 0, 52}, {1024, 6656, 0, 52}, {6656, 1024, 0, 52}, {9984, 6656, 0, 52}, {6656, 19968, 4992, 52},
                     {50512, 6656, 0, 1}}) {
        Problem p = make_problem(M, s[0], s[1]);
        if (s[2]) set_shard(p, 0, s[2]);
        Timed t = time_kernel(p);
        const double flops = 2.0 * p.M * p.N * (s[2] ? s[2] : s[1]);
        const double mcy = flops / 2 / (t.ms / 1e3) / (t.mhz * 1e6) / prop.multiProcessorCount;
        const int blocks = ((p.N + TILE_N - 1) / TILE_N) * ((p.M + TILE_M - 1) / TILE_M);
        printf("%4d %6d %7d %6d %6d | %9.4f | %7.2f %6.1f %5.0f %4.0f | %6d\n", p.M, p.N, s[1], s[2] ? s[2] : s[1], s[3], t.ms,
               flops / (t.ms / 1e3) / 1e12, 100.0 * mcy / 512.0, t.mhz, t.w, blocks);
        if (s[3] > 1) { sums[mi] += s[3] * t.ms; gf[mi] += s[3] * flops; } else { lm[mi] += t.ms; gf[mi] += flops; }
      }
      mi++;
    }
    for (int i = 0; i < 3; ++i)
      printf("  M=%d: five layer GEMMs x52 = %.1f ms + lm_head %.2f ms = %.1f ms per forward (%.1f TOPS over %.2f TFLOP)\n",
             (int[]){128, 256, 2048}[i], sums[i], lm[i], sums[i] + lm[i], gf[i] / (sums[i] + lm[i]) / 1e9, gf[i] / 1e12);
    g_stop = true; if (samp.joinable()) samp.join(); if (tel) rsmi_shut_down();
    return 0;
  }
  if (mode == 7) {   // one shape a few times, for the profiler: argv[2] = M (default 512)
    const int m = argc > 2 ? atoi(argv[2]) : 512;
    Problem q = make_problem(m, 9984, 6656);
    Dev d; d.alloc(q);
    dim3 grid((q.N + TILE_N - 1) / TILE_N, (q.M + TILE_M - 1) / TILE_M);
    for (int r = 0; r < 6; ++r) { hipLaunchKernelGGL(w4a8_tile_kernel, grid, dim3(256), 0, 0, d.p); CHK(hipDeviceSynchronize()); }
    d.free_();
    return 0;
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
