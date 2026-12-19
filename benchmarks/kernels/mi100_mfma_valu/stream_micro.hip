// stream_micro.hip — ceiling of the per-lane weight-streaming pattern of w4a8_stream.hip on
// gfx908, one component at a time.
//
// Pattern: 156 blocks x 256 threads (4 wavefronts); a wavefront owns 16 columns of the packed
// [N][K/2] uint8 weight (N=9984, K=6656); lane (cl = lane%16, kg = lane/16) loads two 16-byte
// chunks of its column's 128-byte block per half-block (bytes 16kg and 64+16kg), i.e. 2 KB per
// wavefront-iteration, 52 iterations (K/128), 33.2 MB in total.
//
//   DEPTH : half-blocks in flight per wavefront (register ring, 8 regs per stage)
//   LDS   : 1 = each stage is written to a per-wavefront LDS buffer and read back (double buffer)
//   BAR   : 1 = __syncthreads() per iteration
//   MFMA  : 1 = 8 k-steps x MT 16x16x16 int8 MFMAs per half-block on the staged data
//   MT    : row tiles (16 rows each) for the MFMA option
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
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
#include <vector>

typedef int v4i __attribute__((ext_vector_type(4)));

#ifndef DEPTH
#define DEPTH 2
#endif
#ifndef LDS
#define LDS 0
#endif
#ifndef BAR
#define BAR 0
#endif
#ifndef MFMA
#define MFMA 0
#endif
#ifndef MT
#define MT 2
#endif
#ifndef BLOCKS
#define BLOCKS 156
#endif
#ifndef BTHREADS
#define BTHREADS 256
#endif
#ifndef NOLOAD
#define NOLOAD 0
#endif
#ifndef SKIP   // work units skipped between wavefronts (emulates split-K unit packing)
#define SKIP 1
#endif
#ifndef NHB
#define NHB 52
#endif

template <int D>
__global__ void __launch_bounds__(BTHREADS, 2) stream_micro(const uint8_t *__restrict__ W, int wstride, int nhb,
                                                        float *__restrict__ out) {
#if LDS
  __shared__ __align__(16) uint32_t ldw[4][2][32][16];
#endif
  const int t = threadIdx.x, wave = t >> 6, lane = t & 63;
  const int cl = lane & 15, kg = lane >> 4;
  const int n = (blockIdx.x * (BTHREADS / 64) + wave) * 16 * SKIP + cl;
  const uint8_t *wb = W + (int64_t)n * wstride;
  v4i ring[D][2];
  float acc[MT][4];
#pragma unroll
  for (int tt = 0; tt < MT; ++tt)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[tt][j] = 0.f;

  auto load = [&](int j) {
#if NOLOAD
    ring[j % D][0] = (v4i){j, kg, cl, wave};
    ring[j % D][1] = (v4i){j + 1, kg, cl, wave};
    return;
#endif
    const int64_t off = (int64_t)128 * (j >> 1) + 16 * kg;
#pragma unroll
    for (int h = 0; h < 2; ++h) ring[j % D][h] = *(const v4i *)(wb + off + 64 * h);
  };
#pragma unroll
  for (int j = 0; j < D; ++j)
    if (j < nhb) load(j);

  for (int j = 0; j < nhb; ++j) {
    asm volatile("s_waitcnt vmcnt(%0)" ::"n"(2 * (D - 1)) : "memory");
    v4i s0 = ring[j % D][0], s1 = ring[j % D][1];
    if (j + D < nhb) load(j + D);
#if LDS
    {
      const uint32_t w0[4] = {(uint32_t)s0.x, (uint32_t)s0.y, (uint32_t)s0.z, (uint32_t)s0.w};
      const uint32_t w1[4] = {(uint32_t)s1.x, (uint32_t)s1.y, (uint32_t)s1.z, (uint32_t)s1.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ldw[wave][j & 1][4 * kg + i][cl] = w0[i];
        ldw[wave][j & 1][16 + 4 * kg + i][cl] = w1[i];
      }
    }
#endif
#if MFMA
    v4i macc[MT];
#pragma unroll
    for (int tt = 0; tt < MT; ++tt) macc[tt] = (v4i){0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
#if LDS
      const int b = (int)ldw[wave][j & 1][4 * s + kg][cl];
#else
      const uint32_t d = (s < 4) ? ((uint32_t *)&s0)[s] : ((uint32_t *)&s1)[s - 4];
      const int b = (int)(d & 0x0F0F0F0Fu);
#endif
#pragma unroll
      for (int tt = 0; tt < MT; ++tt) {
        const int a = ((cl + tt + s) & 0x7F) * 0x01010101u;   // any activation bytes
        macc[tt] = __builtin_amdgcn_mfma_i32_16x16x16i8(a, b, macc[tt], 0, 0, 0);
      }
    }
#pragma unroll
    for (int tt = 0; tt < MT; ++tt)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[tt][q] += (float)macc[tt][q] * 1e-9f;
#else
    // consume: fold the 8 dwords so the loads are not dead
    uint32_t f = (uint32_t)s0.x ^ (uint32_t)s0.y ^ (uint32_t)s0.z ^ (uint32_t)s0.w ^ (uint32_t)s1.x ^
                 (uint32_t)s1.y ^ (uint32_t)s1.z ^ (uint32_t)s1.w;
    acc[0][0] += (float)(f & 1u);
#endif
#if LDS && BAR
    __syncthreads();   // protects the buffer reused next iteration (the real kernel's structure)
#endif
  }
  float r = 0.f;
#pragma unroll
  for (int tt = 0; tt < MT; ++tt)
#pragma unroll
    for (int q = 0; q < 4; ++q) r += acc[tt][q];
  if (r == 12345.f) out[n] = r;
}

template <int D>
void run(const uint8_t *dW, int wstride, int iters, float *dOut) {
  hipLaunchKernelGGL(stream_micro<D>, dim3(BLOCKS), dim3(BTHREADS), 0, 0, dW, wstride, NHB, dOut);
}

static std::atomic<bool> g_stop{false};
static std::mutex g_mut;
static std::vector<std::pair<int, double>> g_s;
static void sampler(uint32_t dv) {
  while (!g_stop.load()) {
    uint64_t pw = 0; rsmi_frequencies_t f{};
    rsmi_dev_power_ave_get(dv, 0, &pw); rsmi_dev_gpu_clk_freq_get(dv, RSMI_CLK_TYPE_SYS, &f);
    { std::lock_guard<std::mutex> lk(g_mut); g_s.push_back({(int)(f.frequency[f.current] / 1000000), pw / 1e6}); }
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
  }
}
// STRIDE 0: 16 B per lane, consecutive lanes consecutive 16 B (full lines);
// STRIDE s > 0: lane l reads 16 B at (i * 64 + l) * 16 + ((l % 4) * s) * 16  -- with s = 4 each
// group of 4 lanes touches a different 64 B line (16 B used of 64).
__global__ void __launch_bounds__(256) raw_read(const uint4 *__restrict__ src, uint4 *__restrict__ dst, size_t n16) {
#if STRIDE
  size_t i = (blockIdx.x * 256 + threadIdx.x) / 4;
  const size_t stride = (size_t)gridDim.x * 64;
  const int l = threadIdx.x & 3, l4 = threadIdx.x & 63;
  uint4 acc = {0, 0, 0, 0};
  for (; i + 3 * stride < n16 / 4; i += 4 * stride) {
    const uint4 a = src[(i * 4 + l4 / 4) * 1 + (l * STRIDE)], b = src[((i + stride) * 4 + l4 / 4) + (l * STRIDE)];
    const uint4 c = src[((i + 2 * stride) * 4 + l4 / 4) + (l * STRIDE)], d = src[((i + 3 * stride) * 4 + l4 / 4) + (l * STRIDE)];
    acc.x ^= a.x ^ b.x ^ c.x ^ d.x; acc.y ^= a.y ^ b.y ^ c.y ^ d.y;
    acc.z ^= a.z ^ b.z ^ c.z ^ d.z; acc.w ^= a.w ^ b.w ^ c.w ^ d.w;
  }
  if (acc.x == 0x12345678u) dst[i % 1024] = acc;
#else
  const size_t tid = blockIdx.x * (size_t)blockIdx.y * 256 + threadIdx.x;   // unused form; see below
  size_t i = (blockIdx.x * 256 + threadIdx.x);
  const size_t stride = (size_t)gridDim.x * 256;
  uint4 acc = {0, 0, 0, 0};
  for (; i + 3 * stride < n16; i += 4 * stride) {
    const uint4 a = src[i], b = src[i + stride], c = src[i + 2 * stride], d = src[i + 3 * stride];
    acc.x ^= a.x ^ b.x ^ c.x ^ d.x; acc.y ^= a.y ^ b.y ^ c.y ^ d.y;
    acc.z ^= a.z ^ b.z ^ c.z ^ d.z; acc.w ^= a.w ^ b.w ^ c.w ^ d.w;
  }
  if (acc.x == 0x12345678u) dst[i % 1024] = acc;
#endif
}

int main(int argc, char **argv) {
  const int iters = argc > 1 ? atoi(argv[1]) : 200;
  bool tel = rsmi_init(0) == RSMI_STATUS_SUCCESS;
  uint32_t nd = 0, dv = 0;
  if (tel) rsmi_num_monitor_devices(&nd);
  std::thread samp;
  if (tel && nd > 0) samp = std::thread(sampler, dv);
  auto clockw = [&]() {
    std::vector<std::pair<int, double>> s;
    { std::lock_guard<std::mutex> lk(g_mut); s = g_s; g_s.clear(); }
    double m = 0, w = 0; for (auto &x : s) { m += x.first; w += x.second; }
    char buf[64];
    if (s.empty()) { snprintf(buf, sizeof buf, "   clock n/a"); }
    else snprintf(buf, sizeof buf, "  %4.0f MHz  %5.1f W", m / s.size(), w / s.size());
    return std::string(buf);
  };
  if (argc > 2 && !strcmp(argv[2], "raw")) {   // raw read bandwidth ceiling at the power cap
    const size_t bytes = (argc > 4) ? (size_t)atoll(argv[4]) : ((size_t)1 << 30);   // 4 MiB stays in L2
    uint4 *src, *dst; hipMalloc(&src, bytes); hipMalloc(&dst, 4096); hipMemset(src, 1, bytes);
    const int grid = atoi(argv[3]);
    auto L = [&] { hipLaunchKernelGGL(raw_read, dim3(grid), dim3(256), 0, 0, src, dst, bytes / 16); };
    L(); hipDeviceSynchronize();
    const int iters = atoi(argv[3 + 0]) > 0 && argc > 5 ? atoi(argv[5]) : 1;   // argv[5]: launches per timed run (sustained)
    for (int r = 0; r < 5; ++r) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
      clockw();
      hipEventRecord(e0);
      for (int i = 0; i < iters; ++i) L();
      hipEventRecord(e1); hipEventSynchronize(e1);
      float ms; hipEventElapsedTime(&ms, e0, e1);
      printf("raw read grid=%d x%d: %7.1f GB/s (%.3f ms)%s\n", grid, iters, bytes / (ms / iters) / 1e6, ms, clockw().c_str());
    }
    g_stop = true; if (samp.joinable()) samp.join(); rsmi_shut_down();
    return 0;
  }
  const int N = 9984, K = 6656;
  uint8_t *dW;
  hipMalloc(&dW, (size_t)N * (K / 2) * SKIP);   // 52 half-blocks = 26 blocks of 128 B = K/2 bytes per row
  hipMemset(dW, 0x5a, (size_t)N * (K / 2) * SKIP);
  float *dOut;
  hipMalloc(&dOut, N * 4);
  hipDeviceSynchronize();
  run<DEPTH>(dW, K / 2, iters, dOut);
  hipDeviceSynchronize();
  for (int i = 0; i < iters / 4; ++i) run<DEPTH>(dW, K / 2, iters, dOut);
  hipDeviceSynchronize();
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  clockw();
  hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
  hipEventRecord(e0);
  for (int i = 0; i < iters; ++i) run<DEPTH>(dW, K / 2, iters, dOut);
  hipEventRecord(e1); hipEventSynchronize(e1);
  float ms; hipEventElapsedTime(&ms, e0, e1);
  const double us = ms * 1e3 / iters;
  const double bytes = (double)BLOCKS * 4 * NHB * 2048.0;
  hipFuncAttributes fa;
  hipFuncGetAttributes(&fa, (const void *)stream_micro<DEPTH>);
  printf("D=%d LDS=%d BAR=%d MFMA=%d MT=%d B=%dx%d skip=%d nl=%d | %7.1f us  %6.1f GB/s  regs %d  scratch %d  LDS %u\n", DEPTH,
         LDS, BAR, MFMA, MT, BLOCKS, BTHREADS, SKIP, NOLOAD, us, bytes / us / 1e3, fa.numRegs, fa.localSizeBytes, fa.sharedSizeBytes);
  printf("   %s\n", clockw().c_str());
  g_stop = true; if (samp.joinable()) samp.join(); if (tel) rsmi_shut_down();
  return 0;
}
