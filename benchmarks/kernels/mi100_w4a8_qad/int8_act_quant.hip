// int8_act_quant.hip — test harness for the Muse Glimmer 1.5 QAD activation quantizer on
// gfx908. The kernels are vllm/model_executor/layers/quantization/fractional_q4/kernels/
// int8_act_quant.hip; this file compares every output with an IEEE FP32 host reference on
// random and structured rows (mode 0) and times the two launches at the Glimmer shapes (mode 1).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include <rocm_smi/rocm_smi.h>

// relative to benchmarks/kernels/mi100_w4a8_qad/
#include "../../../vllm/model_executor/layers/quantization/fractional_q4/kernels/int8_act_quant.hip"

// ---------------------------------------------------------------------------
// Host: reference and test.
// ---------------------------------------------------------------------------
#define CHK(x)                                                                 \
  do {                                                                         \
    hipError_t e_ = (x);                                                       \
    if (e_ != hipSuccess) {                                                    \
      printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static uint64_t rng = 0x243F6A8885A308D3ull;
static double rnd() {
  rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
  return (rng >> 11) * (1.0 / 9007199254740992.0);
}
static float f32_from_bits(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static float nan_max(float a, float b) { return (a != a) ? a : (b != b ? b : (a > b ? a : b)); }   // host twin

static int xa_off(int k) {
  const int hb = k / 128, r = k % 128, s = r / 16, kg = (r % 16) / 4, b = k % 4;
  return hb * 128 + kg * 32 + s * 4 + b;
}

struct Ref {
  std::vector<int8_t> codes;
  std::vector<__half> scale;
  std::vector<int32_t> gsum;   // [M][G]
};

// The reference in IEEE fp32 on the host: amax, fp16(max(amax * fl(1/127), 2^-24)), rint(x / scale).
static Ref reference(const std::vector<__hip_bfloat16> &x, int M, int Kfull, int sx, int k0, int L,
                     const std::vector<float> *amax_in) {
  const int G = L / 256 + ((k0 % 256) ? 1 : 0);
  Ref r;
  r.codes.resize((size_t)M * L); r.scale.resize(M); r.gsum.assign((size_t)M * G, 0);
  const float inv127 = f32_from_bits(0x3c010204u);   // nearest fp32 to 1/127
  for (int m = 0; m < M; ++m) {
    float amax = 0.f;
    if (amax_in) amax = (*amax_in)[m];
    else for (int k = 0; k < L; ++k) { const float v = std::fabs((float)x[(size_t)m * sx + k0 + k]); amax = nan_max(amax, v); }
    float s = amax * inv127;   // IEEE multiply (host compiled without fast-math)
    s = (s != s) ? s : std::max(s, 0x1p-24f);
    const __half s16 = __float2half_rn(s);
    r.scale[m] = s16;
    const float sc = __half2float(s16);
    for (int k = 0; k < L; ++k) {
      const float xv = (float)x[(size_t)m * sx + k0 + k];
      float qf = xv / sc;
      qf = std::nearbyint(qf);   // default rounding mode: to nearest even
      if (qf != qf) qf = 0.f;
      qf = std::min(std::max(qf, -127.f), 127.f);
      const int8_t q = (int8_t)qf;
      r.codes[(size_t)m * L + k] = q;
      r.gsum[(size_t)m * G + (k0 + k) / 256 - k0 / 256] += q;
    }
  }
  return r;
}

// Runs the kernel in both modes on the host-side problem and compares with the reference.
static int test_case(int M, int Kfull, int k0, int L, int mt, int pattern, bool verbose) {
  const int G = L / 256 + ((k0 % 256) ? 1 : 0), rows = 16 * mt;
  std::vector<__hip_bfloat16> x((size_t)M * Kfull);
  for (size_t i = 0; i < x.size(); ++i) {
    double v = rnd() * 2.0 - 1.0;
    if (pattern == 1) v *= 1e-5;            // tiny rows: scale floor territory
    if (pattern == 2) v = (rnd() < 0.5) ? -1.0 : 1.0;   // large equal magnitudes
    if (pattern == 3) v = std::round(v * 127.0) / 127.0;   // exact code multiples
    x[i] = __float2bfloat16((float)v);
  }
  if (pattern == 4) for (int m = 0; m < M; ++m) for (int k = 0; k < Kfull; ++k) x[(size_t)m * Kfull + k] = __float2bfloat16(0.f);   // all zero
  if (pattern == 5 && M > 1) for (int k = 0; k < Kfull; ++k) x[(size_t)0 * Kfull + k] = __float2bfloat16(0.f);   // one zero row
  if (pattern == 6 && Kfull > 300) x[300] = __float2bfloat16(std::nanf(""));   // a NaN in row 0
  const int sx = Kfull;
  __hip_bfloat16 *dx; float *damax; int8_t *dc, *dct; __half *ds; int32_t *dg;
  CHK(hipMalloc(&dx, x.size() * 2)); CHK(hipMalloc(&damax, (size_t)M * 4)); CHK(hipMalloc(&dc, (size_t)M * L));
  CHK(hipMalloc(&dct, (size_t)M * L)); CHK(hipMalloc(&ds, (size_t)M * 2)); CHK(hipMalloc(&dg, (size_t)G * rows * 4));
  CHK(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  CHK(hipMemset(dg, 0, (size_t)G * rows * 4));
  const int wpr = std::max(1, std::min(16, 1024 / M));
  W4A8QuantParams full{dx + k0, sx, M, L, k0, damax, dc, dct, ds, damax, dg, rows};
  CHK(hipMemset(damax, 0, (size_t)M * 4));
  hipLaunchKernelGGL(w4a8_quant_amax_kernel, dim3(M * wpr), dim3(64), 0, 0, full, wpr);
  hipLaunchKernelGGL(w4a8_quant_kernel, dim3(M * wpr), dim3(64), 0, 0, full, wpr);
  CHK(hipGetLastError()); CHK(hipDeviceSynchronize());
  std::vector<int8_t> c((size_t)M * L), ct((size_t)M * L); std::vector<__half> sc(M); std::vector<int32_t> gs((size_t)G * rows);
  auto pull = [&] {
    CHK(hipMemcpy(c.data(), dc, c.size(), hipMemcpyDeviceToHost)); CHK(hipMemcpy(ct.data(), dct, ct.size(), hipMemcpyDeviceToHost));
    CHK(hipMemcpy(sc.data(), ds, M * 2, hipMemcpyDeviceToHost)); CHK(hipMemcpy(gs.data(), dg, gs.size() * 4, hipMemcpyDeviceToHost));
  };
  pull();
  Ref ref = reference(x, M, Kfull, sx, k0, L, nullptr);
  long bad = 0;
  auto compare = [&](const Ref &r, long &cnt) {
    long b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0;
    for (size_t i = 0; i < c.size(); ++i) if (c[i] != r.codes[i]) ++b1;
    for (int m = 0; m < M; ++m) for (int k = 0; k < L; ++k) if (ct[(size_t)m * L + xa_off(k)] != r.codes[(size_t)m * L + k]) ++b2;
    for (int m = 0; m < M; ++m) { const bool na = std::isnan((float)sc[m]), nb = std::isnan((float)r.scale[m]);
      if (na != nb) ++b3; else if (!na && memcmp(&sc[m], &r.scale[m], 2)) ++b3; }
    for (int g = 0; g < G; ++g) for (int m = 0; m < M; ++m) if (gs[(size_t)g * rows + m] != r.gsum[(size_t)m * G + g]) ++b4;
    for (int g = 0; g < G; ++g) for (int m = M; m < rows; ++m) if (gs[(size_t)g * rows + m] != 0) ++b5;
    cnt += b1 + b2 + b3 + b4 + b5;
    if (getenv("QDBG") && (b1 || b2 || b3 || b4 || b5)) { printf("     [codes %ld, codes_t %ld, scale %ld, gsum %ld, pad %ld]\n", b1, b2, b3, b4, b5);
      if (b4) { int shown = 0; for (int g = 0; g < G && shown < 4; ++g) for (int m = 0; m < M && shown < 4; ++m) if (gs[(size_t)g * rows + m] != r.gsum[(size_t)m * G + g]) { int hs = 0; for (int k = g * 256; k < g * 256 + 256; ++k) hs += c[(size_t)m * L + k];
          int fg = -1, fm = -1; for (int gg = 0; gg < G && fm < 0; ++gg) for (int mm = 0; mm < M; ++mm) if (r.gsum[(size_t)mm * G + gg] == gs[(size_t)g * rows + m]) { fg = gg; fm = mm; break; }
          printf("       g=%d m=%d kernel %d ref %d hostsum %d  (kernel value equals ref g=%d m=%d)\n", g, m, gs[(size_t)g * rows + m], r.gsum[(size_t)m * G + g], hs, fg, fm); ++shown; } } }
  };
  compare(ref, bad);
  std::vector<int8_t> c2, ct2; std::vector<int32_t> gs2;
  if (M >= 128) {   // and the fused kernel: identical outputs
    c2 = c; ct2 = ct; gs2 = gs;
    CHK(hipMemset(dg, 0, (size_t)G * rows * 4));
    hipLaunchKernelGGL(w4a8_quant_fused_kernel, dim3(M), dim3(64), 0, 0, full);
    CHK(hipGetLastError()); CHK(hipDeviceSynchronize());
    pull();
    Ref reff = reference(x, M, Kfull, sx, k0, L, nullptr);
    compare(reff, bad);
    for (size_t i = 0; i < c2.size(); ++i) if (c2[i] != c[i]) ++bad;
    for (size_t i = 0; i < ct2.size(); ++i) if (ct2[i] != ct[i]) ++bad;
    for (size_t i = 0; i < gs2.size(); ++i) if (gs2[i] != gs[i]) ++bad;
  }
  long bad_slice = 0;
  if (k0 != 0 || L != Kfull) {   // sliced mode with an externally supplied amax (here: the slice's own)
    W4A8QuantParams sliced{dx + k0, sx, M, L, k0, damax, dc, dct, ds, damax, dg, rows};
    CHK(hipMemset(damax, 0, (size_t)M * 4));
    hipLaunchKernelGGL(w4a8_quant_amax_kernel, dim3(M * wpr), dim3(64), 0, 0, sliced, wpr);
    CHK(hipGetLastError()); CHK(hipDeviceSynchronize());
    std::vector<float> am(M);
    CHK(hipMemcpy(am.data(), damax, (size_t)M * 4, hipMemcpyDeviceToHost));
    Ref ref2 = reference(x, M, Kfull, sx, k0, L, &am);
    hipLaunchKernelGGL(w4a8_quant_kernel, dim3(M * wpr), dim3(64), 0, 0, sliced, wpr);
    CHK(hipDeviceSynchronize());
    pull();
    compare(ref2, bad_slice);
  }
  if (verbose) {
    printf("   first row: scale %g (ref %g); k: x, kernel, ref, kernel_t, ref_t\n", (float)sc[0], (float)ref.scale[0]);
    for (int k = 0; k < 12; ++k) printf("    %d: %g %d %d %d %d\n", k, (float)x[k], c[k], ref.codes[k], ct[xa_off(k)], ref.codes[xa_off(k) == k ? k : k]);
  }
  if (verbose || bad || bad_slice)
    printf("  M=%d K=%d slice[%d,%d) pattern %d: full mode %ld mismatches, sliced mode %ld -> %s\\n", M, Kfull, k0, k0 + L, pattern, bad, bad_slice,
           (bad == 0 && bad_slice == 0) ? "PASS" : "FAIL");
  hipFree(dx); hipFree(damax); hipFree(dc); hipFree(dct); hipFree(ds); hipFree(dg);
  return (bad == 0 && bad_slice == 0) ? 0 : 1;
}

int main(int argc, char **argv) {
  int mode = argc > 1 ? atoi(argv[1]) : 0;   // 0 test, 1 time
  hipDeviceProp_t prop; CHK(hipGetDeviceProperties(&prop, 0));
  printf("int8_act_quant: %s\\n", prop.name);
  if (mode == 0) {
    int fail = 0;
    for (int pattern = 0; pattern <= 6; ++pattern)
      for (auto c : {std::vector<int>{8, 6656, 0, 6656}, {32, 6656, 0, 6656}, {64, 19968, 4992, 4992}, {20, 19968, 14976, 4992},
                     {5, 1024, 0, 1024}, {16, 2560, 768, 1280}, {33, 6656, 0, 6656}, {48, 4096, 1024, 1024}, {200, 1024, 0, 1024}})
        fail += test_case(c[0], c[1], c[2], c[3], std::max(1, (c[0] + 15) / 16), pattern, false);   // padded rows >= M
    printf("correctness: %s\\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
  }
  // timing: full-row kernel at the Glimmer shapes (M x K), median of 5 x 0.3 s
  printf("   %6s %6s | %8s | clock/power\\n", "M", "K", "us");
  for (auto c : {std::vector<int>{8, 6656}, {32, 6656}, {64, 6656}, {256, 6656}, {2048, 6656}, {32, 4992}, {256, 19968}}) {
    const int M = c[0], K = c[1], G = K / 256, rows = 16;
    __hip_bfloat16 *dx; int8_t *dc, *dct; __half *ds; int32_t *dg;
    CHK(hipMalloc(&dx, (size_t)M * K * 2)); CHK(hipMalloc(&dc, (size_t)M * K)); CHK(hipMalloc(&dct, (size_t)M * K));
    CHK(hipMalloc(&ds, (size_t)M * 2)); CHK(hipMalloc(&dg, (size_t)G * rows * 4));
    CHK(hipMemset(dx, 0x3c, (size_t)M * K * 2));
    float *da; CHK(hipMalloc(&da, (size_t)M * 4));
    const int wpr = std::max(1, std::min(16, 1024 / M));
    W4A8QuantParams q{dx, K, M, K, 0, da, dc, dct, ds, da, dg, rows};
    auto L = [&] { hipLaunchKernelGGL(w4a8_quant_amax_kernel, dim3(M * wpr), dim3(64), 0, 0, q, wpr);
                   hipLaunchKernelGGL(w4a8_quant_kernel, dim3(M * wpr), dim3(64), 0, 0, q, wpr); };
    L(); CHK(hipDeviceSynchronize());
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    std::vector<double> ts;
    for (int r = 0; r < 5; ++r) {
      const int iters = 2000;
      CHK(hipEventRecord(e0)); for (int i = 0; i < iters; ++i) L(); CHK(hipEventRecord(e1)); CHK(hipEventSynchronize(e1));
      float ms; CHK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms / iters);
    }
    std::sort(ts.begin(), ts.end());
    printf("  %6d %6d | %8.2f\\n", M, K, ts[2] * 1e3);
    hipFree(dx); hipFree(dc); hipFree(dct); hipFree(ds); hipFree(dg); hipFree(da);
  }
  return 0;
}
