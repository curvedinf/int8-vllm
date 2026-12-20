// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// rms_norm.hip — Muse Glimmer's RMSNorm in one kernel, bit for bit with the eager chain
//   normed = (x.float() * rsqrt(x.float().pow(2).mean(-1) + eps)) * (w.float() + offset)
// rounded to BF16; with a scale, times that scalar in FP32 and rounded once more (the
// attention's q scale, a separate BF16 multiply in eager).
// The row sum reproduces the reduction ATen runs on ROCm for mean(-1) of a contiguous [rows, N]
// FP32 tensor when its configuration keeps a row in one warp (Reduce.cuh: the vectorized input
// path, no split across warps or blocks; the Python side derives the same configuration and
// falls back to torch elsewhere):
//   lanes = min(last_pow2(N / 4), 64) threads to a row, 32 for N = 128 and 64 from N = 256;
//   thread l sums the float4s l, l + lanes, l + 2 lanes, ... into four accumulators (one a
//   column of the vector), then ((a0 + a1) + a2) + a3; the lanes combine in a shuffle-down
//   tree with the offsets doubling from 1 (ROCm's order); the mean is one multiply by
//   fl(rows / (rows * N)); the reciprocal square root is the ::rsqrt torch calls.
// N is a multiple of 4: with a remainder ATen's rows alternate between 16-byte alignments
// and take another path for their heads.
// FMA contraction is off: every square rounds, as pow(2) does.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>

#ifndef DINLINE
#define DINLINE __device__ __forceinline__
#endif

struct RmsNormParams {
  const __hip_bfloat16 *x;  // [tokens][heads][N]: row (t, h) at t * xstride + h * hstride, columns contiguous
  const __hip_bfloat16 *w;  // [N], or nullptr for the weightless norm
  __hip_bfloat16 *out;      // [rows][N], contiguous
  float *rstd;              // [rows] or nullptr: the scale of each row, for a test or a fusion
  int64_t xstride, hstride;
  int heads;     // rows a token has (1 for a [rows, N] tensor)
  int64_t rows;  // tokens * heads
  int n;
  int lanes;   // threads to a row: 32 or 64
  float factor;  // the mean's divisor as ATen computes it: float(rows) / (rows * N)
  float weight_offset, eps, scale;  // scale: 0 leaves the scale multiply out
};

void rms_norm_launch(const RmsNormParams &p, int64_t rows, hipStream_t stream);

#ifndef W4A8_DECLARATIONS_ONLY

#pragma clang fp contract(off)

// a BF16's 16 bits widened to FP32 (exact), and the reverse
DINLINE float widen(uint32_t bits16) { return __builtin_bit_cast(float, bits16 << 16); }
// two FP32 values rounded to BF16 (nearest even), packed as they are stored: x, then y
DINLINE uint32_t pack2(float a, float b) {
  const unsigned short ua = __builtin_bit_cast(unsigned short, __float2bfloat16(a));
  const unsigned short ub = __builtin_bit_cast(unsigned short, __float2bfloat16(b));
  return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

// VPL: the vectors a lane sums, a compile-time count where n gives each lane the same whole
// number (the served shapes: 1 for a 128-wide row, 26 for 6656), 0 for any other count. The
// vectors a lane sums are independent loads: they are all in flight before the accumulation,
// which runs in ATen's order (the lane's vectors in sequence).
template <int VPL>
__global__ void __launch_bounds__(256) rms_norm_kernel(const RmsNormParams p) {
  constexpr int CHUNK = VPL > 0 ? VPL : 32;
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int rpw = 64 / p.lanes;  // rows a wavefront norms
  const int64_t row = ((int64_t)blockIdx.x * 4 + wave) * rpw + lane / p.lanes;
  if (row >= p.rows) return;  // a 32-lane half exits alone; a 64-lane wavefront together
  const int l = lane % p.lanes;
  const __hip_bfloat16 *x = p.x + (row / p.heads) * p.xstride + (row % p.heads) * p.hstride;
  const int n = p.n, nv = n >> 2;

  float a[4] = {0.f, 0.f, 0.f, 0.f};
  for (int v0 = l; v0 < nv; v0 += CHUNK * p.lanes) {
    uint2 r[CHUNK];
#pragma unroll
    for (int i = 0; i < CHUNK; ++i) {
      const int v = v0 + i * p.lanes;
      r[i] = (VPL > 0 || v < nv) ? *(const uint2 *)(x + 4 * v) : uint2{0u, 0u};
    }
#pragma unroll
    for (int i = 0; i < CHUNK; ++i) {
      if (VPL == 0 && v0 + i * p.lanes >= nv) break;
      const float f0 = widen(r[i].x), f1 = widen(r[i].x >> 16);
      const float f2 = widen(r[i].y), f3 = widen(r[i].y >> 16);
      a[0] += f0 * f0;
      a[1] += f1 * f1;
      a[2] += f2 * f2;
      a[3] += f3 * f3;
    }
  }
  float s = ((a[0] + a[1]) + a[2]) + a[3];
  for (int offset = 1; offset < p.lanes; offset <<= 1) s += __shfl_down(s, offset, p.lanes);
  s = __shfl(s, 0, p.lanes);
  const float mean = s * p.factor;
  const float rstd = ::rsqrt(mean + p.eps);
  if (p.rstd != nullptr && l == 0) p.rstd[row] = rstd;

  __hip_bfloat16 *out = p.out + row * n;
  const float off = p.weight_offset, scale = p.scale;
  for (int v0 = l; v0 < nv; v0 += CHUNK * p.lanes) {
    uint2 r[CHUNK], wr[CHUNK];
#pragma unroll
    for (int i = 0; i < CHUNK; ++i) {
      const int v = v0 + i * p.lanes;
      const bool ok = VPL > 0 || v < nv;
      r[i] = ok ? *(const uint2 *)(x + 4 * v) : uint2{0u, 0u};
      wr[i] = (ok && p.w != nullptr) ? *(const uint2 *)(p.w + 4 * v) : uint2{0u, 0u};
    }
#pragma unroll
    for (int i = 0; i < CHUNK; ++i) {
      const int v = v0 + i * p.lanes;
      if (VPL == 0 && v >= nv) break;
      float o[4];
      o[0] = widen(r[i].x) * rstd;
      o[1] = widen(r[i].x >> 16) * rstd;
      o[2] = widen(r[i].y) * rstd;
      o[3] = widen(r[i].y >> 16) * rstd;
      if (p.w != nullptr) {
        o[0] *= widen(wr[i].x) + off;
        o[1] *= widen(wr[i].x >> 16) + off;
        o[2] *= widen(wr[i].y) + off;
        o[3] *= widen(wr[i].y >> 16) + off;
      }
      if (scale != 0.f) {  // the norm rounded, then the scalar multiply: two roundings, as eager
        for (int j = 0; j < 4; j++) o[j] = __bfloat162float(__float2bfloat16(o[j])) * scale;
      }
      *(uint2 *)(out + 4 * v) = uint2{pack2(o[0], o[1]), pack2(o[2], o[3])};
    }
  }
}

template <int VPL>
void rms_norm_launch_vpl(const RmsNormParams &p, int64_t rows, hipStream_t stream) {
  const int rows_per_block = 4 * (64 / p.lanes);  // four wavefronts
  const unsigned blocks = static_cast<unsigned>((rows + rows_per_block - 1) / rows_per_block);
  hipLaunchKernelGGL((rms_norm_kernel<VPL>), dim3(blocks), dim3(256), 0, stream, p);
}

void rms_norm_launch(const RmsNormParams &p, int64_t rows, hipStream_t stream) {
  const int vpl = (p.n >> 2) / p.lanes;  // vectors a lane sums
  if (vpl * p.lanes == (p.n >> 2)) {
    switch (vpl) {
      case 1: return rms_norm_launch_vpl<1>(p, rows, stream);
      case 2: return rms_norm_launch_vpl<2>(p, rows, stream);
      case 4: return rms_norm_launch_vpl<4>(p, rows, stream);
      case 8: return rms_norm_launch_vpl<8>(p, rows, stream);
      case 16: return rms_norm_launch_vpl<16>(p, rows, stream);
      case 26: return rms_norm_launch_vpl<26>(p, rows, stream);  // the 6656-wide hidden norm
      case 32: return rms_norm_launch_vpl<32>(p, rows, stream);
      default: break;
    }
  }
  rms_norm_launch_vpl<0>(p, rows, stream);
}
#endif  // W4A8_DECLARATIONS_ONLY
