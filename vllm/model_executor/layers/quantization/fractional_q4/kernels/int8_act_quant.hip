// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// int8_act_quant.hip — per-token symmetric INT8 quantization of BF16 activations for the
// Muse Glimmer 1.5 QAD W4A8 linears on gfx908 (MI100). Kernels and launchers only; the test
// harness is benchmarks/kernels/mi100_w4a8_qad/int8_act_quant.hip.
//
// It reproduces Meta's Triton op `executorch.backends.cuda.triton.kernels.int8_act_quant`
// bit for bit:
//   scale16  = fp16(max(amax * fp32(1/127), 2^-24))        amax = max |x| over the row (NaN wins)
//   scale    = fp32(scale16)
//   codes    = clamp(rint(x / scale), -127, 127)          a true IEEE division; NaN -> 0
//   group_sum[g] = sum of the codes over each 256-column group (int32)
// Meta rounds the exact quotient with a reciprocal multiply plus a residual correction and shows
// it equals torch.round(x.float() / scale); these kernels use the correctly rounded division.
//
// With tensor parallelism the scale belongs to the whole row: a rank whose input is a row shard
// runs pass 1 on its slice, takes the maximum of the amax over the ranks, and runs pass 2 on the
// slice [K0, K0+L) with it; group sums then cover the codes inside the slice, so the edge groups
// of a slice that starts or ends inside a group are half sums.
//
// Outputs (row-major unless noted):
//   codes    int8 [M][L]      codes in natural order (w4a8_tile.hip reads them)
//   codes_t  int8 [M][L]      the same codes in the MFMA A-operand order of w4a8_stream.hip:
//                             byte hb*128 + kg*32 + s*4 + b holds code hb*128 + s*16 + kg*4 + b
//   scale    fp16 [M]
//   gsum     int32 [G][mt_rows]   per touched group (first touched group first), per row with
//                             rows padded to the row tile (zero), the layout w4a8_stream.hip reads
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <cstdint>

typedef int v4i __attribute__((ext_vector_type(4)));

#define INV127 0x1.020408p-7f   /* the fp32 value nearest 1/127 (0x3c010204) */
#define MAXG 128                           // largest supported group count (K <= 32768)

struct W4A8QuantParams {
  const __hip_bfloat16 *x;   // [M][...] row m at x + m * sx, the slice starts at column k0
  int64_t sx;
  int M, L, k0;              // rows, slice length (multiple of 128), slice start (multiple of 128)
  const float *amax_in;      // sliced mode: the row's global amax [M] (nullptr: compute here)
  int8_t *codes, *codes_t;
  __half *scale;
  float *amax_out;           // pass 1: the slice's amax [M] (zeroed by the caller)
  int32_t *gsum;             // [G][16 * MT]
  int mt_rows;               // 16 * MT
};

// Launcher declarations (the bindings include this header with W4A8_DECLARATIONS_ONLY).
// Pass 1 (wpr wavefronts per row): the slice's amax per row -- the buffer must be zeroed by the
// caller, non-negative floats combine with an atomic maximum on their bit pattern -- and the
// zeroing of the group sums. Pass 2: codes in both orders and the group sums with the scale from
// p.amax_in. The fused pass (local amax, no atomics) is for large M; gsum need not be zeroed.
void w4a8_quant_amax_launch(const W4A8QuantParams &p, int wpr, hipStream_t stream);
void w4a8_quant_launch(const W4A8QuantParams &p, int wpr, hipStream_t stream);
void w4a8_quant_fused_launch(const W4A8QuantParams &p, hipStream_t stream);

#ifndef W4A8_DECLARATIONS_ONLY

__device__ __forceinline__ uint32_t bits_from_f32(float f) { return __builtin_bit_cast(uint32_t, f); }
__device__ __forceinline__ float nan_max(float a, float b) {   // max with NaN winning
  return (a != a) ? a : (b != b ? b : (a > b ? a : b));
}
// Pass 1: the slice's amax per row (the row's local part under tensor parallelism) and the
// zeroing of the group sums. WPR wavefronts per row; each reduces its own pieces and combines
// with an atomic maximum on the bit pattern (exact for non-negative floats, NaN included).
__global__ void __launch_bounds__(64) w4a8_quant_amax_kernel(const W4A8QuantParams p, int wpr) {
  const int m = blockIdx.x / wpr, w = blockIdx.x % wpr, l = threadIdx.x;
  const __hip_bfloat16 *row = p.x + (int64_t)m * p.sx;   // x: the slice's first column
  const int np = p.L / 8;                       // 16-byte pieces (8 bf16) in the slice
  float amax = 0.f;
  for (int i = w * 64 + l; i < np; i += 64 * wpr) {
    const v4i v = *(const v4i *)(row + 8 * (int64_t)i);
#pragma unroll
    for (int b = 0; b < 8; ++b) amax = nan_max(amax, fabsf(__bfloat162float(((const __hip_bfloat16 *)&v)[b])));
  }
  __shared__ float red[64];
  red[l] = amax;
  __syncthreads();
  if (l == 0) {
    float a = 0.f;
    for (int j = 0; j < 64; ++j) a = nan_max(a, red[j]);
    atomicMax((unsigned int *)&p.amax_out[m], bits_from_f32(a));
  }
  // the group sums (all touched groups, all padded rows) start from zero
  const int G = (p.L / 256) + (((p.k0 & 255) != 0) ? 1 : 0);
  if (blockIdx.x == 0)
    for (int idx = l; idx < G * p.mt_rows; idx += 64) p.gsum[idx] = 0;
}

// Pass 2: codes in both orders and the group sums (integer atomics, exact in any order) with
// the scale derived from the row's amax: the local one, or under tensor parallelism the maximum
// over the ranks' slices.
__global__ void __launch_bounds__(64) w4a8_quant_kernel(const W4A8QuantParams p, int wpr) {
  const int m = blockIdx.x / wpr, w = blockIdx.x % wpr, l = threadIdx.x;
  const __hip_bfloat16 *row = p.x + (int64_t)m * p.sx;   // x: the slice's first column
  const int np = p.L / 8;
  const int g0 = p.k0 / 256;                                 // the row's first touched group
  const float am = p.amax_in[m];
  const float s = nan_max(__fmul_rn(am, INV127), 0x1p-24f);
  const __half s16 = __float2half_rn(s);
  if (l == 0 && w == 0 && p.scale) p.scale[m] = s16;
  const float sc = __half2float(s16);

  for (int i = w * 64 + l; i < np; i += 64 * wpr) {
    const int k = 8 * i;                                    // first column of the piece in the slice
    const v4i v = *(const v4i *)(row + 8 * (int64_t)i);
    int8_t q[8];
    int sum = 0;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const float xv = __bfloat162float(((const __hip_bfloat16 *)&v)[b]);
      float qf = xv / sc;                                   // IEEE round-to-nearest division
      qf = rintf(qf);                                       // round half to even
      qf = (qf != qf) ? 0.f : qf;                           // NaN -> 0
      qf = fminf(fmaxf(qf, -127.f), 127.f);
      q[b] = (int8_t)qf;
      sum += q[b];
    }
    *(int2 *)(p.codes + (int64_t)m * p.L + k) = *(const int2 *)q;   // 8 bytes
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int kk = k + b, hb = kk >> 7, r = kk & 127, s = r >> 4, kg = (r & 15) >> 2, bb = kk & 3;
      p.codes_t[(size_t)m * p.L + hb * 128 + kg * 32 + s * 4 + bb] = q[b];
    }
    // a piece's 8 columns lie in one group (k0 + k is a multiple of 8 and 256 % 8 == 0)
    atomicAdd(&p.gsum[(size_t)((p.k0 + k) / 256 - g0) * p.mt_rows + m], sum);
  }
}

// Fused single pass for large M (one wavefront per row; no atomics): the same arithmetic
// with the row's local amax, LDS partial sums and one store per group.
__global__ void __launch_bounds__(64) w4a8_quant_fused_kernel(const W4A8QuantParams p) {
  const int m = blockIdx.x, l = threadIdx.x;
  const __hip_bfloat16 *row = p.x + (int64_t)m * p.sx;   // x: the slice's first column
  const int np = p.L / 8;
  const int g0 = p.k0 / 256;
  const int G = (p.L / 256) + (((p.k0 & 255) != 0) ? 1 : 0);
  float am = 0.f;
  for (int i = l; i < np; i += 64) {
    const v4i v = *(const v4i *)(row + 8 * (int64_t)i);
#pragma unroll
    for (int b = 0; b < 8; ++b) am = nan_max(am, fabsf(__bfloat162float(((const __hip_bfloat16 *)&v)[b])));
  }
  __shared__ float red[64];
  red[l] = am;
  __syncthreads();
  am = 0.f;
  for (int j = 0; j < 64; ++j) am = nan_max(am, red[j]);
  const float s = nan_max(__fmul_rn(am, INV127), 0x1p-24f);
  const __half s16 = __float2half_rn(s);
  if (l == 0 && p.scale) p.scale[m] = s16;
  const float sc = __half2float(s16);

  __shared__ int partials[64][MAXG];
  for (int g = 0; g < G; ++g) partials[l][g] = 0;   // lane l's partial per touched group
  for (int i = l; i < np; i += 64) {
    const int k = 8 * i;
    const v4i v = *(const v4i *)(row + 8 * (int64_t)i);
    int8_t q[8];
    int sum = 0;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const float xv = __bfloat162float(((const __hip_bfloat16 *)&v)[b]);
      float qf = xv / sc;
      qf = rintf(qf);
      qf = (qf != qf) ? 0.f : qf;
      qf = fminf(fmaxf(qf, -127.f), 127.f);
      q[b] = (int8_t)qf;
      sum += q[b];
    }
    *(int2 *)(p.codes + (int64_t)m * p.L + k) = *(const int2 *)q;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int kk = k + b, hb = kk >> 7, r = kk & 127, s = r >> 4, kg = (r & 15) >> 2, bb = kk & 3;
      p.codes_t[(size_t)m * p.L + hb * 128 + kg * 32 + s * 4 + bb] = q[b];
    }
    partials[l][(p.k0 + k) / 256 - g0] = sum;
  }
  __syncthreads();
  for (int g = l; g < G; g += 64) {            // this row's group sums
    int s32 = 0;
    for (int j = 0; j < 64; ++j) s32 += partials[j][g];
    p.gsum[(size_t)g * p.mt_rows + m] = s32;
  }
  const int pad = p.mt_rows - p.M;             // padded rows: zero, written once
  if (blockIdx.x == 0)
    for (int idx = l; idx < G * pad; idx += 64) p.gsum[(size_t)(idx / pad) * p.mt_rows + p.M + idx % pad] = 0;
}
// Pass 1 for `wpr` wavefronts per row: the slice's amax per row (the buffer must be zeroed by
// the caller: non-negative floats combine with an atomic maximum on their bit pattern) and the
// zeroing of the group sums. `mt_rows` is the padded row count of gsum.
void w4a8_quant_amax_launch(const W4A8QuantParams &p, int wpr, hipStream_t stream) {
  hipLaunchKernelGGL(w4a8_quant_amax_kernel, dim3(p.M * wpr), dim3(64), 0, stream, p, wpr);
}

// Pass 2: codes in both orders and the group sums, with the scale from p.amax_in.
void w4a8_quant_launch(const W4A8QuantParams &p, int wpr, hipStream_t stream) {
  hipLaunchKernelGGL(w4a8_quant_kernel, dim3(p.M * wpr), dim3(64), 0, stream, p, wpr);
}

// The fused single pass (local amax, no atomics) for large M; gsum need not be zeroed.
void w4a8_quant_fused_launch(const W4A8QuantParams &p, hipStream_t stream) {
  hipLaunchKernelGGL(w4a8_quant_fused_kernel, dim3(p.M), dim3(64), 0, stream, p);
}
#endif  // W4A8_DECLARATIONS_ONLY
