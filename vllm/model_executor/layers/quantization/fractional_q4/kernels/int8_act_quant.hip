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
//   gsum     int32 [G][mt_rows]   per touched group (first touched group first; a partial group
//                             at either end of the slice is one), per row with rows padded to
//                             the row tile (zero), the layout w4a8_stream.hip reads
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
  float *amax_out;           // pass 1: the slice's amax, [M] or column amax_col of [M][amax_stride]
  int amax_stride, amax_col;  // pass 1 publishes into row m's column amax_col of an exchange buffer
  int amax_cols;              // pass 2: the row's amax is the maximum over amax_cols entries of a row
  int32_t *gsum;             // [G][16 * MT]
  int mt_rows;               // 16 * MT
};

// Launcher declarations (the bindings include this header with W4A8_DECLARATIONS_ONLY).
// Pass 1 (wpr wavefronts per row): the slice's amax per row -- with several wavefronts a row
// the buffer must be zeroed by the caller, non-negative floats combining with an atomic maximum
// on their bit pattern -- and the zeroing of the group sums. Pass 2: codes in both orders and the group sums with the scale from
// p.amax_in. The fused pass (local amax, no atomics) is for large M; gsum need not be zeroed.
void w4a8_quant_amax_launch(const W4A8QuantParams &p, int wpr, hipStream_t stream);
void w4a8_quant_launch(const W4A8QuantParams &p, int wpr, hipStream_t stream);
void w4a8_quant_fused_launch(const W4A8QuantParams &p, hipStream_t stream);

#ifndef W4A8_DECLARATIONS_ONLY
__device__ __forceinline__ uint32_t bits_from_f32(float f) { return __builtin_bit_cast(uint32_t, f); }
__device__ __forceinline__ uint32_t umax(uint32_t a, uint32_t b) { return a > b ? a : b; }   // v_max_u32

// The amax of non-negative values is kept on their bit patterns: as unsigned integers they
// order like the values, and a NaN (0x7F800001 and up) sorts above every finite value and
// +inf, so the unsigned maximum is a maximum in which NaN wins -- pass 1 already combines
// wavefronts' amaxes that way. Among several NaNs of one wavefront the largest payload is
// kept (the first kernels kept the first). No branches: as float ternaries the compiler
// emitted two per element (s_and_saveexec + s_cbranch_execz), 128 per lane.
__device__ __forceinline__ uint32_t nan_max(float a, uint32_t am) {
  return umax(am, bits_from_f32(fabsf(a)));
}
// The scale: the row's amax times FP32(1/127), at least 2^-24 (a NaN amax stays NaN), rounded
// to FP16.
__device__ __forceinline__ __half scale16(float am) {
  return __float2half_rn(__builtin_bit_cast(float, umax(bits_from_f32(__fmul_rn(am, INV127)), bits_from_f32(0x1p-24f))));
}

// A row reaches a wavefront's registers in one burst: 16-byte pieces, 16 per lane, so up to
// 8192 columns per round of loads (a longer slice takes several rounds). The first kernels
// walked the row in strided loops of one piece per lane and waited on each load: about 1.5 us
// per round trip on this machine, twice per row (63 us for 128 x 6656). The per-element
// arithmetic is unchanged, in the same order. Group sums go through shared or global atomics
// (exact in any order): a [64][128] partial-sum array in LDS made the kernel 1.8x slower.
#define MAXP 16

__device__ __forceinline__ uint32_t amax8(const v4i v, uint32_t am) {
  const __hip_bfloat16 *h = (const __hip_bfloat16 *)&v;
#pragma unroll
  for (int b = 0; b < 8; ++b) am = nan_max(__bfloat162float(h[b]), am);
  return am;
}

// Eight codes of one 16-byte piece as the 8 bytes the first kernels stored; their integer sum.
__device__ __forceinline__ int2 quant8(const v4i v, const float sc, int *sum) {
  const __hip_bfloat16 *h = (const __hip_bfloat16 *)&v;
  int8_t q[8];
  int s = 0;
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const float xv = __bfloat162float(h[b]);
    float qf = xv / sc;                                   // IEEE round-to-nearest division
    qf = rintf(qf);                                       // round half to even
    qf = (qf != qf) ? 0.f : qf;                           // NaN -> 0
    qf = fminf(fmaxf(qf, -127.f), 127.f);
    q[b] = (int8_t)qf;
    s += q[b];
  }
  *sum = s;
  return *(const int2 *)q;
}

// One round of loads for lane l of a wavefront that serves piece i0 and every STRIDE-th
// piece after it; pieces past the slice's end read as zeros (their codes are never stored).
__device__ __forceinline__ void load_round(const __hip_bfloat16 *row, int np, int i0, int stride, v4i *d) {
#pragma unroll
  for (int t = 0; t < MAXP; ++t) {
    const int i = i0 + stride * t;
    const v4i v = *(const v4i *)(row + 8 * (int64_t)(i < np ? i : 0));   // every load is issued: no branch around it
    const int z = i < np ? ~0 : 0;
    d[t] = (v4i){v.x & z, v.y & z, v.z & z, v.w & z};                    // past the slice: zeros
  }
}

// Store the codes of piece i: natural order as one 8-byte word; in the MFMA A-operand order
// of w4a8_stream.hip as two words (byte hb*128 + kg*32 + s*4 + b holds code hb*128 + s*16 +
// kg*4 + b: the piece's first four codes share one kg, the last four the next).
__device__ __forceinline__ void store_codes(int8_t *codes, int8_t *codes_t, int64_t row_base, int i, const int2 w8) {
  *(int2 *)(codes + row_base + 8 * (int64_t)i) = w8;
  const int j = i & 15, kg = 2 * (j & 1), sg = j >> 1;   // in words: kg * 32 bytes, s * 4 bytes
  int *t = (int *)(codes_t + row_base + (i >> 4) * 128);
  const int *ww = (const int *)&w8;
  t[kg * 8 + sg] = ww[0];
  t[(kg + 1) * 8 + sg] = ww[1];
}

// The amax bits of a wavefront, through 64 shared words (every lane ends with the same value).
__device__ __forceinline__ uint32_t wave_amax(uint32_t am, uint32_t *red, int l) {
  red[l] = am;
  __syncthreads();
  uint32_t a = 0u;
  for (int j = 0; j < 64; ++j) a = umax(a, red[j]);
  return a;
}

// Pass 1: the slice's amax per row (the row's local part under tensor parallelism) and the
// zeroing of the group sums. WPR wavefronts per row; each reduces its own pieces and combines
// with an atomic maximum on the bit pattern (exact for non-negative floats, NaN included).
__global__ void __launch_bounds__(64) w4a8_quant_amax_kernel(const W4A8QuantParams p, int wpr) {
  const int m = blockIdx.x / wpr, w = blockIdx.x % wpr, l = threadIdx.x;
  const __hip_bfloat16 *row = p.x + (int64_t)m * p.sx;   // x: the slice's first column
  const int np = p.L / 8;                        // 16-byte pieces (8 bf16) in the slice
  const int stride = 64 * wpr;
  uint32_t am = 0u;
  v4i d[MAXP];
  for (int i0 = w * 64 + l; i0 < np; i0 += stride * MAXP) {
    load_round(row, np, i0, stride, d);
#pragma unroll
    for (int t = 0; t < MAXP; ++t) am = amax8(d[t], am);
  }
  __shared__ uint32_t red[64];
  am = wave_amax(am, red, l);
  // One wavefront a row: its amax is the row's and is stored (the buffer need not be
  // zeroed; with an exchange buffer it is this rank's column of row m, the other columns
  // are left as they are). Several: they combine on the bit pattern with an atomic maximum.
  float *slot = p.amax_out + (int64_t)m * p.amax_stride + p.amax_col;
  if (l == 0) {
    if (wpr == 1)
      *slot = __builtin_bit_cast(float, am);
    else
      atomicMax((unsigned int *)slot, am);
  }
  // With several wavefronts a row the group sums (all touched groups, all padded rows) start
  // from zero here: pass 2 adds into them. A partial group at either end of the slice is one:
  // a slice that starts on a group boundary and ends inside one has a half group last. (The
  // first kernels counted L / 256 and dropped it: the fused path left that row unwritten,
  // pass 1 unzeroed.)
  const int G = (p.L / 128 + ((p.k0 / 128) & 1) + 1) / 2;  // every group of the row the slice touches
  // One wavefront a row, pass 2 stores every group of every row itself: nothing to zero (one
  // block zeroing [G][mt_rows] was a third of this kernel's time at 2048 rows).
  if (wpr > 1 && blockIdx.x == 0)
    for (int idx = l; idx < G * p.mt_rows; idx += 64) p.gsum[idx] = 0;
}

// Pass 2: codes in both orders and the group sums (integer atomics, exact in any order) with
// the scale derived from the row's amax: the local one, or under tensor parallelism the maximum
// over the ranks' slices -- given as one entry a row, or as the all-reduced row of an exchange
// buffer (amax_cols > 1: one rank's slice amax in each column; their maximum is the row's).
__global__ void __launch_bounds__(64) w4a8_quant_kernel(const W4A8QuantParams p, int wpr) {
  const int m = blockIdx.x / wpr, w = blockIdx.x % wpr, l = threadIdx.x;
  const __hip_bfloat16 *row = p.x + (int64_t)m * p.sx;   // x: the slice's first column
  const int np = p.L / 8;
  const int stride = 64 * wpr;
  const int g0 = p.k0 / 256;                                 // the row's first touched group
  // the row's amax: amax_in[m], or with an exchange buffer the maximum over the
  // all-reduced columns of its row (the same maximum in every column; NaN wins)
  uint32_t am = 0u;
  for (int c = 0; c < p.amax_cols; ++c) am = umax(am, bits_from_f32(p.amax_in[(int64_t)m * p.amax_stride + c]));
  const __half s16 = scale16(__builtin_bit_cast(float, am));
  if (l == 0 && w == 0 && p.scale) p.scale[m] = s16;
  const float sc = __half2float(s16);
  v4i d[MAXP];
  if (wpr == 1) {
    // One wavefront a row (every M >= 64 batch): the row's group sums accumulate in shared
    // memory, the fused pass's way, and are stored once. The global atomics that the first
    // kernels used had every lane of the row adding into one address: 166 GB/s against 725.
    const int G = (p.L / 128 + ((p.k0 / 128) & 1) + 1) / 2;  // every group of the row the slice touches
    __shared__ int gs[MAXG];
    for (int g = l; g < G; g += 64) gs[g] = 0;
    __syncthreads();
    for (int i0 = l; i0 < np; i0 += stride * MAXP) {
      load_round(row, np, i0, stride, d);
#pragma unroll
      for (int t = 0; t < MAXP; ++t) {
        const int i = i0 + stride * t;
        if (i < np) {
          int sum;
          store_codes(p.codes, p.codes_t, (size_t)m * p.L, i, quant8(d[t], sc, &sum));
          // a piece's 8 columns lie in one group (k0 and the piece start are multiples of 8)
          atomicAdd(&gs[(p.k0 + 8 * i) / 256 - g0], sum);
        }
      }
    }
    __syncthreads();
    for (int g = l; g < G; g += 64) p.gsum[(size_t)g * p.mt_rows + m] = gs[g];
    const int pad = p.mt_rows - p.M;             // padded rows: zero, written once
    if (blockIdx.x == 0)
      for (int idx = l; idx < G * pad; idx += 64) p.gsum[(size_t)(idx / pad) * p.mt_rows + p.M + idx % pad] = 0;
    return;
  }
  for (int i0 = w * 64 + l; i0 < np; i0 += stride * MAXP) {
    load_round(row, np, i0, stride, d);
#pragma unroll
    for (int t = 0; t < MAXP; ++t) {
      const int i = i0 + stride * t;
      if (i < np) {
        int sum;
        store_codes(p.codes, p.codes_t, (size_t)m * p.L, i, quant8(d[t], sc, &sum));
        // a piece's 8 columns lie in one group (k0 and the piece start are multiples of 8)
        atomicAdd(&p.gsum[(size_t)((p.k0 + 8 * i) / 256 - g0) * p.mt_rows + m], sum);
      }
    }
  }
}

// Fused single pass for large M (one wavefront per row): the same arithmetic with the row's
// local amax. The row (at most 8192 columns: one round) stays in registers between its amax
// and its codes; its group sums accumulate in shared memory. A longer slice takes the
// two-kernel path.
__global__ void __launch_bounds__(64) w4a8_quant_fused_kernel(const W4A8QuantParams p) {
  const int m = blockIdx.x, l = threadIdx.x;
  const __hip_bfloat16 *row = p.x + (int64_t)m * p.sx;   // x: the slice's first column
  const int np = p.L / 8;
  const int g0 = p.k0 / 256;
  const int G = (p.L / 128 + ((p.k0 / 128) & 1) + 1) / 2;  // every group of the row the slice touches
  __shared__ uint32_t red[64];
  __shared__ int gs[MAXG];
  for (int g = l; g < G; g += 64) gs[g] = 0;
  v4i d[MAXP];
  load_round(row, np, l, 64, d);
  uint32_t am = 0u;
#pragma unroll
  for (int t = 0; t < MAXP; ++t) am = amax8(d[t], am);
  am = wave_amax(am, red, l);
  const __half s16 = scale16(__builtin_bit_cast(float, am));
  if (l == 0 && p.scale) p.scale[m] = s16;
  const float sc = __half2float(s16);
#pragma unroll
  for (int t = 0; t < MAXP; ++t) {
    const int i = l + 64 * t;
    if (i < np) {
      int sum;
      store_codes(p.codes, p.codes_t, (size_t)m * p.L, i, quant8(d[t], sc, &sum));
      atomicAdd(&gs[(p.k0 + 8 * i) / 256 - g0], sum);   // a piece's 8 columns lie in one group
    }
  }
  __syncthreads();
  for (int g = l; g < G; g += 64) p.gsum[(size_t)g * p.mt_rows + m] = gs[g];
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
