// w4a8_stream.hip — test harness for the Muse Glimmer 1.5 QAD W4A8 weight-streaming GEMM
// (M <= 64) on gfx908. The kernel is vllm/model_executor/layers/quantization/fractional_q4/
// kernels/w4a8_stream.hip; this file builds the data in the checkpoint layout, checks every
// output against Meta's bound around a double-precision reference and times the Glimmer shapes.
//
// Run: w4a8_stream 0 (correctness + throughput), 1 (correctness), 2 (throughput), 3-6
// (controlled inputs), 7/8 (one shape a few times, for the profiler), 9 (position check).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>

#include <rocm_smi/rocm_smi.h>

// relative to benchmarks/kernels/mi100_w4a8_qad/
#include "../../../vllm/model_executor/layers/quantization/fractional_q4/kernels/w4a8_stream.hip"

using Params = W4A8StreamParams;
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
  int M, N, K;          // K: full row length (multiple of 256)
  std::vector<uint8_t> q;        // [N][K] codes (reference only)
  std::vector<__half> sc, of;    // [N][K/256]
  std::vector<int8_t> a;         // [M][K]
  std::vector<int8_t> xa;        // [M][K] the same codes in the kernel's A-operand order
  std::vector<__half> as;        // [M]
  std::vector<uint8_t> w;        // [N][K/2] checkpoint packed layout
  std::vector<uint32_t> SO;      // [K/256][N]
  // shard [K0, K0+L): views
  int K0 = 0, L = 0, G = 0, hi0 = 0;   // shard [K0, K0+L), touched groups, first half's nibble half
  std::vector<int32_t> asum;     // [M][G]
  std::vector<uint32_t> so;      // [G][N]
  const uint8_t *Wp = nullptr;   // first byte of the shard
  int wstride = 0, shard_bytes = 0;
  int split = 1;                // SPLIT_K the kernel ran with (reporting)
};

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static double rnd() {
  rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
  return (rng >> 11) * (1.0 / 9007199254740992.0);
}

// The kernel's code order: byte hb*128 + kg*32 + s*4 + b holds code hb*128 + s*16 + kg*4 + b.
static int xa_offset(int k) {
  const int hb = k / 128, r = k % 128, s = r / 16, kg = (r % 16) / 4, b = k % 4;
  return hb * 128 + kg * 32 + s * 4 + b;
}

static Problem make_problem(int M, int N, int K, bool extreme = false) {
  Problem p;
  p.M = M; p.N = N; p.K = K;
  const int G = K / 256;
  p.q.resize((size_t)N * K); p.sc.resize((size_t)N * G); p.of.resize((size_t)N * G);
  p.a.resize((size_t)M * K); p.xa.resize((size_t)M * K); p.as.resize(M);
  p.w.resize((size_t)N * (K / 2)); p.SO.resize((size_t)G * N);
  for (int n = 0; n < N; ++n)
    for (int g = 0; g < G; ++g) {
      float s = 0.004f + 0.076f * (float)rnd(), o = -1.f + 2.f * (float)rnd();
      if (extreme) { s = (rnd() < 0.5) ? 0.0005f : 0.25f; o = (rnd() < 0.5) ? -7.5f : 7.5f; }
      p.sc[(size_t)n * G + g] = __float2half(s);
      p.of[(size_t)n * G + g] = __float2half(o);
    }
  for (size_t i = 0; i < p.q.size(); ++i) p.q[i] = (uint8_t)(rnd() * 16);
  for (int n = 0; n < N; ++n)
    for (int b = 0; b < K / 256; ++b)
      for (int j = 0; j < 128; ++j)
        p.w[(size_t)n * (K / 2) + b * 128 + j] = p.q[(size_t)n * K + b * 256 + j] | (uint8_t)(p.q[(size_t)n * K + b * 256 + 128 + j] << 4);
  for (size_t i = 0; i < p.a.size(); ++i) p.a[i] = (int8_t)(rnd() * 255 - 127);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k) p.xa[(size_t)m * K + xa_offset(k)] = p.a[(size_t)m * K + k];
  for (int m = 0; m < M; ++m) p.as[m] = __float2half((float)(0.0005 + 0.02 * rnd()));
  for (int g = 0; g < G; ++g)
    for (int n = 0; n < N; ++n) {
      unsigned short sb, ob;
      __half hs = p.sc[(size_t)n * G + g], ho = p.of[(size_t)n * G + g];
      memcpy(&sb, &hs, 2); memcpy(&ob, &ho, 2);
      p.SO[(size_t)g * N + n] = (uint32_t)sb | ((uint32_t)ob << 16);
    }
  return p;
}

// Define the shard [K0, K0+L) of a problem: weight byte slice, group scales, activation sums.
static void set_shard(Problem &p, int K0, int L) {
  p.K0 = K0; p.L = L;
  p.hi0 = (K0 / HB) & 1;
  const int b0 = 128 * ((K0 / HB) >> 1);              // first byte of the shard's rows (a block boundary)
  const int b1 = 128 * (((K0 + L) / HB - 1) >> 1) + 128;   // end: last half-block's block
  p.shard_bytes = b1 - b0;          // bytes of each row the shard touches (block granularity)
  p.wstride = p.K / 2;              // the shard is an in-place slice: rows keep the full packed stride
  p.Wp = p.w.data() + b0;
  p.G = ((L / HB) + p.hi0 + 1) / 2;   // full-row groups touched
  p.so.assign((size_t)p.G * p.N, 0);
  p.asum.assign((size_t)p.M * p.G, 0);
  for (int g = 0; g < p.G; ++g) {
    const int gg = (K0 / 256) + g;   // full-row group index (K0/256 is the first touched group)
    for (int n = 0; n < p.N; ++n) p.so[(size_t)g * p.N + n] = p.SO[(size_t)gg * p.N + n];
    for (int m = 0; m < p.M; ++m) {
      int s = 0;
      const int lo = std::max(K0, 256 * gg), hi2 = std::min(K0 + L, 256 * gg + 256);
      for (int k = lo; k < hi2; ++k) s += p.a[(size_t)m * p.K + k];
      p.asum[(size_t)m * p.G + g] = s;
    }
  }
}

// Meta's exact result in double over the shard, its residual and bound; returns worst (error - bound).
static double check(const Problem &p, const std::vector<__hip_bfloat16> &y, bool print) {
  const int M = p.M, N = p.N, G = p.G;
  std::vector<double> ex((size_t)M * N, 0.0), res((size_t)M * N, 0.0), colmax(N, 0.0);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0, r = 0;
      for (int g = 0; g < G; ++g) {
        const int gg = (p.K0 / 256) + g;
        const int lo = std::max(p.K0, 256 * gg), hi2 = std::min(p.K0 + p.L, 256 * gg + 256);
        double dot = 0;
        int asum = 0;
        for (int k = lo; k < hi2; ++k) { dot += (double)p.a[(size_t)m * p.K + k] * p.q[(size_t)n * p.K + k]; asum += p.a[(size_t)m * p.K + k]; }
        const double s = (double)(float)p.sc[(size_t)n * (p.K / 256) + gg], o = (double)(float)p.of[(size_t)n * (p.K / 256) + gg];
        acc += (dot + o * asum) * s;
        r += std::abs((double)asum) * std::abs(s * (o + 8));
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
  if (print) printf("  M=%d N=%d K=%d shard[%d,%d) split=%d: %ld outputs outside Meta's bound; worst (error - bound) = %.3g -> %s\n",
                     M, N, p.K, p.K0, p.K0 + p.L, p.split, bad, worst, (bad == 0 && worst <= 0) ? "PASS" : "FAIL");
  return (bad == 0 && worst <= 0) ? 0.0 : worst;
}

static int mt_for(int M) { return M > 32 ? 4 : (M > 16 ? 2 : 1); }

// Device buffers for one problem (the full tensors; the shard is an in-place slice).
struct Dev {
  int8_t *xa = nullptr; __half *das = nullptr; uint8_t *w = nullptr; uint32_t *dso = nullptr; int32_t *dsum = nullptr;
  __hip_bfloat16 *dy = nullptr; float *dpart = nullptr;
  Params par{};
  int split = 1, mt = 1, used = 1;
  void alloc(const Problem &p, int split_) {
    split = split_; mt = mt_for(p.M);
    CHK(hipMalloc(&xa, p.xa.size())); CHK(hipMalloc(&das, p.as.size() * 2));
    CHK(hipMalloc(&w, p.w.size())); CHK(hipMalloc(&dso, p.so.size() * 4));
    CHK(hipMalloc(&dy, (size_t)p.M * p.N * 2));
    CHK(hipMemcpy(xa, p.xa.data(), p.xa.size(), hipMemcpyHostToDevice));
    CHK(hipMemcpy(das, p.as.data(), p.as.size() * 2, hipMemcpyHostToDevice));
    CHK(hipMemcpy(w, p.w.data(), p.w.size(), hipMemcpyHostToDevice));
    CHK(hipMemcpy(dso, p.so.data(), p.so.size() * 4, hipMemcpyHostToDevice));
    // ASUM [G][16 * MT], group-major with padded rows
    std::vector<int32_t> at((size_t)p.G * 16 * mt, 0);
    for (int g = 0; g < p.G; ++g)
      for (int m = 0; m < p.M; ++m) at[(size_t)g * 16 * mt + m] = p.asum[(size_t)m * p.G + g];
    CHK(hipMalloc(&dsum, at.size() * 4));
    CHK(hipMemcpy(dsum, at.data(), at.size() * 4, hipMemcpyHostToDevice));
    if (split > 1) CHK(hipMalloc(&dpart, (size_t)split * p.M * p.N * 4));
    // Meta's split layout: groups_per_split = cdiv(G, SPLIT_K); the last split may be shorter
    const int gps_ = (p.G + std::min(split, p.G) - 1) / std::min(split, p.G);
    used = (p.G + gps_ - 1) / gps_;   // splits with at least one group
    par = Params{xa, das, w + (p.Wp - p.w.data()), dso, dsum, dy, dpart, p.M, p.N, p.G, p.L / HB, p.wstride, p.K, p.hi0,
                 gps_, p.K0 / HB};
  }
  template <int MT>
  void launch1() const {
    dim3 grid((par.N + COLS_PER_BLOCK - 1) / COLS_PER_BLOCK, used);
    hipLaunchKernelGGL((w4a8_stream_kernel<MT>), grid, dim3(256), 0, 0, par);
    if (par.PART)
      hipLaunchKernelGGL(w4a8_splitk_reduce_kernel, dim3(std::min<int64_t>(64, ((int64_t)par.M * par.N + 255) / 256)), dim3(256), 0, 0,
                         par.PART, par.Y, (int64_t)par.M * par.N, used);
  }
  void launch() const {
    if (mt == 4) launch1<4>(); else if (mt == 2) launch1<2>(); else launch1<1>();
  }
  void free() {
    hipFree(xa); hipFree(das); hipFree(w); hipFree(dso); hipFree(dsum); hipFree(dy); hipFree(dpart);
  }
};

static void run_kernel(const Problem &p, std::vector<__hip_bfloat16> &y, int split) {
  Dev d;
  d.alloc(p, split);
  d.launch();
  CHK(hipGetLastError());
  CHK(hipDeviceSynchronize());
  y.resize((size_t)p.M * p.N);
  CHK(hipMemcpy(y.data(), d.dy, y.size() * 2, hipMemcpyDeviceToHost));
  d.free();
}

static std::atomic<bool> g_stop{false};
static std::mutex g_mut;
static std::vector<std::pair<double, std::pair<int, double>>> g_s;
static void sampler(uint32_t dv) {
  while (!g_stop.load()) {
    uint64_t pw = 0; rsmi_frequencies_t f{};
    rsmi_dev_power_ave_get(dv, 0, &pw); rsmi_dev_gpu_clk_freq_get(dv, RSMI_CLK_TYPE_SYS, &f);
    double now = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
    { std::lock_guard<std::mutex> lk(g_mut); g_s.push_back({now, {(int)(f.frequency[f.current] / 1000000), pw / 1e6}}); }
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
  }
}
struct Timed { double ms, mhz, w; };
static Timed time_dev(const Dev &d, int reps = 5, double run_s = 0.4) {
  d.launch(); CHK(hipDeviceSynchronize());
  hipEvent_t e0, e1; CHK(hipEventCreate(&e0)); CHK(hipEventCreate(&e1));
  std::vector<double> ts;
  for (int r = 0; r < 3; ++r) { CHK(hipEventRecord(e0)); d.launch(); CHK(hipEventRecord(e1)); CHK(hipEventSynchronize(e1)); float ms; CHK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms); }
  std::sort(ts.begin(), ts.end());
  const int iters = std::max(1, (int)(run_s / (ts[1] / 1e3)));
  std::vector<double> all;
  double mhz = 0, wsum = 0; int ns = 0;
  for (int r = 0; r < reps; ++r) {
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    for (int i = 0; i < std::max(1, iters / 4); ++i) d.launch();
    CHK(hipDeviceSynchronize());
    double t0 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
    CHK(hipEventRecord(e0));
    for (int i = 0; i < iters; ++i) d.launch();
    CHK(hipEventRecord(e1)); CHK(hipEventSynchronize(e1));
    double t1 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
    float ms; CHK(hipEventElapsedTime(&ms, e0, e1));
    all.push_back(ms / iters);
    std::vector<std::pair<double, std::pair<int, double>>> s;
    { std::lock_guard<std::mutex> lk(g_mut); for (auto &x : g_s) if (x.first >= t0 && x.first <= t1) s.push_back(x); }
    for (auto &x : s) { mhz += x.second.first; wsum += x.second.second; ++ns; }
  }
  std::sort(all.begin(), all.end());
  hipEventDestroy(e0); hipEventDestroy(e1);
  return {(double)all[all.size() / 2], ns ? mhz / ns : 0.0, ns ? wsum / ns : 0.0};
}

static int g_split_max = 4;   // largest SPLIT_K tried by the benchmark

int main(int argc, char **argv) {
  int mode = argc > 1 ? atoi(argv[1]) : 0;  // 0 test + bench, 1 test only, 2 bench only
  int gpu = 0;
  bool tel = rsmi_init(0) == RSMI_STATUS_SUCCESS;
  uint32_t nd = 0, dv = 0;
  if (tel) rsmi_num_monitor_devices(&nd);
  if (tel && nd > 0) {
    int dev = 0; hipGetDevice(&dev);
    hipDeviceProp_t pr; hipGetDeviceProperties(&pr, dev);
    char bus[32] = ""; snprintf(bus, sizeof bus, "0x%02x", pr.pciBusID);
    for (uint32_t i = 0; i < nd; ++i) { uint64_t b = 0; rsmi_dev_pci_id_get(i, &b); if (((b >> 8) & 0xFF) == (unsigned)strtoul(bus + 5, nullptr, 16)) { dv = i; break; } }
  }
  std::thread samp;
  if (tel && nd > 0) samp = std::thread(sampler, dv);
  hipDeviceProp_t prop; CHK(hipGetDeviceProperties(&prop, 0));
  printf("w4a8_stream: %s\n", prop.name);

  int fail = 0;
  if (mode == 7 || mode == 8) {   // one shape a few times, for the profiler: 7 = M32 big shard, 8 = M8 big shard
    Problem p = make_problem(mode == 7 ? 32 : 8, 9984, 6656);
    set_shard(p, 0, 6656);
    Dev d; d.alloc(p, 1);
    for (int r = 0; r < 4; ++r) { d.launch(); CHK(hipDeviceSynchronize()); }
    d.free();
    goto done;
  }
  if (mode == 9) {   // position check: q[n][k] = 1 iff k == n, offset 0, a[m][k] = (k % 13) - 6 -> y[m,n] = a_scale*sc*a[m][n]
    for (auto c : {std::vector<int>{8, 64, 256}, {16, 128, 512}, {32, 130, 768}, {20, 100, 6656, 0, 4992}, {16, 64, 1280, 128, 1152}}) {
      Problem p = make_problem(c[0], c[1], c[2]);
      const int Kc = c[2], Gc = Kc / 256;
      for (int n = 0; n < p.N; ++n) for (int k = 0; k < Kc; ++k) p.q[n * Kc + k] = (k == n) ? 1 : 0;
      for (int m = 0; m < p.M; ++m) for (int k = 0; k < Kc; ++k) p.a[m * Kc + k] = (int8_t)((k % 13) - 6);
      for (int n = 0; n < p.N; ++n) { std::fill(p.of.begin() + (size_t)n * Gc, p.of.begin() + (size_t)(n + 1) * Gc, __float2half(0.f)); }
      for (int n = 0; n < p.N; ++n) for (int b = 0; b < Gc; ++b) for (int j2 = 0; j2 < 128; ++j2)
        p.w[n * (Kc / 2) + b * 128 + j2] = p.q[n * Kc + b * 256 + j2] | (uint8_t)(p.q[n * Kc + b * 256 + 128 + j2] << 4);
      for (int g = 0; g < Gc; ++g) for (int n = 0; n < p.N; ++n) { unsigned short sb, ob; __half hs = p.sc[(size_t)n * Gc + g], ho = p.of[(size_t)n * Gc + g];
        memcpy(&sb, &hs, 2); memcpy(&ob, &ho, 2); p.SO[(size_t)g * p.N + n] = (uint32_t)sb | ((uint32_t)ob << 16); }
      for (int m = 0; m < p.M; ++m) for (int k = 0; k < Kc; ++k) p.xa[(size_t)m * Kc + xa_offset(k)] = p.a[(size_t)m * Kc + k];
      set_shard(p, c.size() > 4 ? c[3] : 0, c.size() > 4 ? c[4] : c[2]);
      for (int split : {1, 2, 4}) {
        std::vector<__hip_bfloat16> y;
        run_kernel(p, y, split);
        long bad = 0, tot = 0; int firstn = -1, firstm = -1; float firsty = 0, firstw = 0;
        for (int m = 0; m < p.M; ++m) for (int n = 0; n < p.N; ++n) {
          const int k = n;   // column n holds its one-hot at k = n
          if (k < p.K0 || k >= p.K0 + p.L) continue;
          ++tot;
          const double want = (double)(float)p.as[m] * (double)(float)p.sc[(size_t)n * Gc + k / 256] * (double)(int8_t)((k % 13) - 6);
          if (std::abs((float)y[m * p.N + n] - want) > 1e-3 * std::abs(want) + 1e-3) { ++bad; if (firstn < 0) { firstn = n; firstm = m; firsty = (float)y[m * p.N + n]; firstw = want; } }
        }
        printf("  mode 9 M=%d N=%d K=%d shard[%d,%d) split=%d: %ld/%ld wrong; first (m=%d n=%d k=%d): got %g want %g\n", p.M, p.N, Kc, p.K0, p.K0 + p.L, split, bad, tot,
               firstm, firstn, firstn, firsty, firstw);
      }
    }
    goto done;
  }

  if (mode >= 3 && mode <= 6) {   // controlled inputs: codes all 1 (-> 256 per group), or one-hot per k-step
    // modes: 3 all-ones K=256; 4 one-hot; 5 all-ones K=512; 6 all-ones shard [0,4992) of K=6656
    const int Kc = (mode == 6) ? 6656 : (mode == 5) ? 512 : 256;
    const int Mc = (mode == 6) ? 32 : 16;
    Problem p = make_problem(Mc, 64, Kc, false);
    std::fill(p.q.begin(), p.q.end(), 1);
    std::fill(p.a.begin(), p.a.end(), 1);
    if (mode == 4) { std::fill(p.q.begin(), p.q.end(), 0);
      for (int n = 0; n < 64; ++n) for (int k = 0; k < Kc; ++k) p.q[n * Kc + k] = ((k / 16) == (n % 16)) ? 1 : 0; }
    const int Gc = Kc / 256;
    for (int n = 0; n < 64; ++n) for (int g = 0; g < Gc; ++g) { p.sc[n * Gc + g] = __float2half(1.f); p.of[n * Gc + g] = __float2half(0.f); }
    for (int m = 0; m < Mc; ++m) p.as[m] = __float2half(1.f);
    for (int n = 0; n < 64; ++n) for (int b = 0; b < Gc; ++b) for (int j = 0; j < 128; ++j)
      p.w[n * (Kc / 2) + b * 128 + j] = p.q[n * Kc + b * 256 + j] | (uint8_t)(p.q[n * Kc + b * 256 + 128 + j] << 4);
    for (int g = 0; g < Gc; ++g) for (int n = 0; n < 64; ++n) { unsigned short sb, ob; __half hs = p.sc[n * Gc + g], ho = p.of[n * Gc + g];
      memcpy(&sb, &hs, 2); memcpy(&ob, &ho, 2); p.SO[g * 64 + n] = (uint32_t)sb | ((uint32_t)ob << 16); }
    for (int m = 0; m < Mc; ++m)
      for (int k = 0; k < Kc; ++k) p.xa[(size_t)m * Kc + xa_offset(k)] = p.a[(size_t)m * Kc + k];
    if (mode == 6) set_shard(p, 0, 4992); else set_shard(p, 0, Kc);
    for (int split : {1, 2, 4}) {
      std::vector<__hip_bfloat16> y;
      run_kernel(p, y, split);
      printf("mode %d split %d:", mode, split);
      for (int m = 0; m < std::min(Mc, 32); m += std::max(1, Mc / 4)) {
        printf("  m=%d:", m);
        for (int n = 0; n < 64; n += 4) printf(" %5.1f", (float)y[m * 64 + n]);
      }
      printf("\n");
    }
    goto done;
  }
  if (mode == 0 || mode == 1) {
    printf("correctness (double reference, Meta's bound, checkpoint packed layout):\n");
    // tuples: M, N, K[, K0, L]  (shard [K0, K0+L) of the row)
    for (auto c : {std::vector<int>{8, 64, 256}, {16, 128, 512}, {32, 192, 768}, {64, 320, 1024}, {20, 100, 6656}, {33, 96, 1280},
                   {32, 128, 6656, 0, 4992}, {32, 128, 6656, 128, 5120}, {32, 128, 6656, 384, 640}, {32, 128, 6656, 4992, 1664},
                   {40, 96, 1280, 1152, 128}, {9, 70, 1280, 128, 1152}, {64, 130, 2048, 256, 1536}}) {
      for (int split : {1, 2, 3, 4, 8}) {
        Problem p = make_problem(c[0], c[1], c[2], (c[0] == 33));
        set_shard(p, c.size() > 4 ? c[3] : 0, c.size() > 4 ? c[4] : c[2]);
        p.split = split;
        std::vector<__hip_bfloat16> y;
        run_kernel(p, y, split);
        if (check(p, y, true) > 0) { ++fail; if (mode == 0) { printf("STOP: correctness failure\n"); goto done; } }
      }
    }
    printf("correctness: %s\n", fail ? "FAIL" : "PASS");
  }
  if (mode == 0 || mode == 2) {
    printf("throughput (median of 5 runs; weight bytes = N x shard bytes; best SPLIT_K of 1..%d):\n", g_split_max);
    printf("   %8s %6s %6s %6s | %9s | %8s %6s %6s %5s | per-SPLIT_K ms | clock/power\n", "M", "N", "K", "L", "ms", "GB/s", "TOPS", "W", "split");
    // tuples: M, N, K[, K0, L]  — Glimmer 1.5 30B TP4 decode shapes (per rank)
    for (auto c : {std::vector<int>{1, 9984, 6656}, {2, 9984, 6656}, {4, 9984, 6656}, {8, 9984, 6656}, {16, 9984, 6656}, {32, 9984, 6656}, {64, 9984, 6656},
                   {1, 6656, 6656, 4992, 4992}, {1, 1280, 6656}, {1, 50512, 6656},
                   {32, 6656, 5120}, {32, 1280, 6656}, {32, 50512, 6656}, {32, 6656, 1024}, {32, 6656, 6656, 0, 4992}, {32, 6656, 6656, 4992, 1664}}) {
      Problem p = make_problem(c[0], c[1], c[2]);
      set_shard(p, c.size() > 4 ? c[3] : 0, c.size() > 4 ? c[4] : c[2]);
      Timed best{}; int bsplit = 1;
      std::vector<Timed> ts;
      for (int split = 1; split <= g_split_max; ++split) {
        if (split > p.G) break;
        Dev d; d.alloc(p, split);
        ts.push_back(time_dev(d));
        d.free();
      }
      for (size_t k = 0; k < ts.size(); ++k) if (k == 0 || ts[k].ms < best.ms) { best = ts[k]; bsplit = (int)k + 1; }
      const double bytes = (double)p.N * p.shard_bytes;
      const double macs = 2.0 * bytes * p.M;
      printf("  %8d %6d %6d %6d | %9.4f | %8.1f %6.1f %6.1f %5d |", p.M, p.N, p.K, p.L, best.ms * 1e3, bytes / (best.ms * 1e-3) / 1e9,
             macs / (best.ms * 1e-3) / 1e12, best.w, bsplit);
      for (auto &t : ts) printf(" %6.1f", t.ms * 1e3);
      printf(" | %4.0f MHz %5.1f W\n", best.mhz, best.w);
    }
  }
done:
  g_stop = true; if (samp.joinable()) samp.join(); if (tel) rsmi_shut_down();
  return fail ? 1 : 0;
}
