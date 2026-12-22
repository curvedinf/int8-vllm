// The weight-streaming GEMM reads its weights at 200-290 GB/s where a pure read on this card reaches
// 730-870.  Is it the address pattern?  The same 33 MB (gate_up's per-rank weight, 9984 x 3328 bytes)
// read by the same 624 wavefronts (a wavefront owns 16 columns, as the kernel's), three ways:
//   A  row-major, the GEMM's sequence: each lane-group reads its column's two 64-byte lines per
//      256-code block, the columns wstride apart, advancing 128 bytes a block;
//   B  the same bytes permuted so a wavefront's stream is contiguous ([wavefront][half-block][column][64]);
//   C  a plain contiguous stream a wavefront (all 64 lanes consecutive).
// Nothing but the loads (an unrolled sum keeps them alive), four rotating copies so the L2 cannot
// serve them twice, and 1 / 2 / 4 splits over K for more wavefronts in flight.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
typedef int v4i __attribute__((ext_vector_type(4)));
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("%s -> %s\n", #x, hipGetErrorString(e)); return 1; } } while (0)

__global__ void __launch_bounds__(64) rowmajor(const uint8_t *__restrict__ W, int wstride, int nhb, int splitk, unsigned *__restrict__ out) {
  const int lane = threadIdx.x & 63, cl = lane & 15, kg = lane >> 4;
  const int wf = blockIdx.x, n0 = (wf % 624) * 16, s = wf / 624, per = nhb / splitk;
  const uint8_t *wb = W + (int64_t)(n0 + cl) * wstride;
  unsigned acc = 0;
  for (int j0 = s * per; j0 < (s + 1) * per; j0 += 4) {
    v4i r[4];
#pragma unroll
    for (int u = 0; u < 4; u += 2) {         // two new 256-code blocks: both lines each
      const int64_t off = (int64_t)128 * ((j0 + u) >> 1) + 16 * kg;
      r[u] = *(const v4i *)(wb + off);
      r[u + 1] = *(const v4i *)(wb + off + 64);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) acc += r[u].x + r[u].y + r[u].z + r[u].w;
  }
  if (acc == 0x12345678u) out[wf] = acc;
}

__global__ void __launch_bounds__(64) tiled(const uint8_t *__restrict__ W, int nhb, int splitk, unsigned *__restrict__ out) {
  const int lane = threadIdx.x & 63, cl = lane & 15, kg = lane >> 4;
  const int wf = blockIdx.x, n0 = (wf % 624), s = wf / 624, per = nhb / splitk;
  const int64_t hb0 = (int64_t)n0 * nhb + (int64_t)s * per;     // in half-blocks of 16 columns x 64 bytes
  unsigned acc = 0;
  for (int j0 = 0; j0 < per; j0 += 4) {
    v4i r[4];
#pragma unroll
    for (int u = 0; u < 4; u += 2) {         // two new 256-code blocks: both lines each (consecutive half-blocks)
      const int64_t hb = hb0 + j0 + u;
      r[u] = *(const v4i *)(W + (hb * 16 + cl) * 64 + 16 * kg);
      r[u + 1] = *(const v4i *)(W + ((hb + 1) * 16 + cl) * 64 + 16 * kg);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) acc += r[u].x + r[u].y + r[u].z + r[u].w;
  }
  if (acc == 0x12345678u) out[wf] = acc;
}

__global__ void __launch_bounds__(64) stream(const uint8_t *__restrict__ W, int nbytes, int splitk, unsigned *__restrict__ out) {
  const int lane = threadIdx.x & 63, wf = blockIdx.x, s = wf / 624;
  const int64_t slice = nbytes / (624 * splitk);
  const uint8_t *p = W + ((int64_t)(wf % 624) * splitk + s) * slice + lane * 16;
  unsigned acc = 0;
  for (int64_t off = 0; off < slice; off += 4096) {
    v4i r[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) r[u] = *(const v4i *)(p + off + u * 1024);
#pragma unroll
    for (int u = 0; u < 4; ++u) acc += r[u].x + r[u].y + r[u].z + r[u].w;
  }
  if (acc == 0x12345678u) out[wf] = acc;
}

int main() {
  const int N = 9984, wstride = 3328, nhb = wstride / 64, nbytes = N * wstride;
  std::vector<uint8_t *> A(4), B(4), C(4);
  for (int i = 0; i < 4; ++i) {
    CK(hipMalloc(&A[i], nbytes)); CK(hipMalloc(&B[i], nbytes)); CK(hipMalloc(&C[i], nbytes));
  }
  std::vector<uint8_t> h(nbytes), t(nbytes);
  for (int i = 0; i < nbytes; ++i) h[i] = (uint8_t)(i * 7 + 3);
  for (int g = 0; g < N / 16; ++g)            // the tile permutation: [wf][half-block][cl][64]
    for (int j = 0; j < nhb; ++j)
      for (int c = 0; c < 16; ++c)
        std::memcpy(&t[(((int64_t)g * nhb + j) * 16 + c) * 64], &h[(int64_t)(g * 16 + c) * wstride + j * 64], 64);
  unsigned *out; CK(hipMalloc(&out, 1 << 20));
  for (int i = 0; i < 4; ++i) {
    CK(hipMemcpy(A[i], h.data(), nbytes, hipMemcpyHostToDevice));
    CK(hipMemcpy(B[i], t.data(), nbytes, hipMemcpyHostToDevice));
    CK(hipMemcpy(C[i], h.data(), nbytes, hipMemcpyHostToDevice));
  }
  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  auto time = [&](auto launch) -> float {
    std::vector<float> ts;
    for (int r = 0; r < 24; ++r) {
      CK(hipEventRecord(e0)); launch(r & 3); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
      float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
  };
  for (int splitk = 1; splitk <= 4; splitk <<= 1) {
    const int blocks = 624 * splitk;
    float ta = time([&](int i) { hipLaunchKernelGGL(rowmajor, dim3(blocks), dim3(64), 0, 0, A[i], wstride, nhb, splitk, out); });
    float tb = time([&](int i) { hipLaunchKernelGGL(tiled, dim3(blocks), dim3(64), 0, 0, B[i], nhb, splitk, out); });
    float tc = time([&](int i) { hipLaunchKernelGGL(stream, dim3(blocks), dim3(64), 0, 0, C[i], nbytes, splitk, out); });
    printf("  %d wavefronts (%.1f a SIMD): row-major at the GEMM's sequence %4.0f GB/s | a wavefront's stream contiguous %4.0f GB/s | plain stream %4.0f GB/s\n",
           blocks, blocks / 480.0, nbytes / ta / 1e6, nbytes / tb / 1e6, nbytes / tc / 1e6);
  }
  return 0;
}
