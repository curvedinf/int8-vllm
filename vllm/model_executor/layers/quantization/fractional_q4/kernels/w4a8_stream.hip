// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// w4a8_stream.hip — Muse Glimmer 1.5 QAD W4A8 GEMM for M <= 64 on gfx908 (MI100): the
// weight-streaming kernel for decode (target linears and lm_head). Kernel and launcher only;
// the test harness is benchmarks/kernels/mi100_w4a8_qad/w4a8_stream.hip and the measurements
// are in docs/gfx908_w4a8_gemm_report.md.
//
// Numerics: Meta's q4_zpf16_a8 inference contract, group size 256.
//   y[m,n] = a_scale[m] * sum_g scale[n,g] * ( dot_g(q[n,:], a[m,:]) + offset[n,g] * asum_g[m] )
// dot_g is an exact int32 dot on the MFMA unit, asum_g is supplied as int32, the group term is
// FP32 and the output is BF16.
//
// Split-K follows Meta's small-M kernel (q4_zpf16_a8_small_m_gemm.py and
// quantized_gemm_utils.splitk_reduce): SPLIT_K consecutive ranges of whole 256-groups, each
// accumulated sequentially in FP32 and multiplied by a_scale, stored as FP32 partials
// [SPLIT_K][M][N] and summed in split order before the BF16 cast.
//
// Inputs:
//   X  int8 codes in MFMA A-operand order (int8_act_quant.hip writes them): for row m,
//      half-block hb (128 codes), k-group kg (0..3), k-step s (0..7) and byte b (0..3), the
//      byte at hb * 128 + kg * 32 + s * 4 + b is code hb * 128 + s * 16 + kg * 4 + b. Row m
//      starts at X + m * stride (stride a multiple of 128 bytes).
//   W  packed uint4 [N][...] in the checkpoint layout: within each 256-element block, byte j
//      (0..127) holds code j in the low nibble and code 128 + j in the high nibble. The kernel
//      reads a shard of L codes (L a multiple of 128) that starts on a 128-code boundary: W
//      points at the first byte of the shard's rows (row stride wstride) and hi0 says whether
//      the shard's first 128 codes are the high nibbles of its first block. A rank's shard is
//      a byte slice of the packed row; when it starts or ends inside a block, that block's
//      bytes are shared with the neighbouring rank (same bytes, other nibble half).
//   SO uint32 [G][N]: scale fp16 low | offset fp16 high for the full-row 256-groups the shard
//      touches, first touched group first. G = ceil((L/128 + hi0) / 2): a shard that starts
//      inside a group has a lone half group first; one that ends inside has a lone half last.
//   ASUM int32 [G][16 * MT]: for each touched group, the int32 sum of the codes inside the
//      shard per row, group-major with rows padded to the row tile (rows at or above M are 0).
//   AS  fp16 [M].
//   Y  bf16 [M][N] when PART == nullptr, else PART fp32 [used splits][M][N].
//
// MFMA layout (gfx908, wave64; measured in mfma_layout_probe.hip):
//   v_mfma_i32_16x16x16i8: A: lane = r%16 + 16*(k/4), byte k%4;  B: lane = c%16 + 16*(k/4);
//                         C: lane = c%16 + 16*(r/4), slot j = r%4.
//
// Structure. A block (4 wavefronts) owns 64 columns and one split's group range; a wavefront
// owns 16 columns and all MT x 16 rows. One 128-code half-block is consumed per iteration:
//   - Weights: each lane loads its column's block with two full 64-byte lines, so a 256-code
//     block is fetched once (both nibble halves) by its first half-block, and stores its eight
//     dwords into a per-wavefront LDS buffer with the k-group slot rotated by (column & 3); the
//     lane consuming a dword is never the lane that loaded it. Every lane then reads its eight
//     B-operand dwords as two 16-byte vectors per half-block (low nibbles on the even half of
//     the block, high nibbles on the odd one).
//   - Codes: the block stages MT x 2 KB per half-block, one 16-byte piece per thread and one
//     16-byte vector store into a swizzled layout (piece (2*kg + h) ^ (row & 7) holds k-steps
//     4h .. 4h+3 at k-group kg), and each lane reads its two 16-byte vectors per row tile.
//   - Eight k-steps of 16 follow, MT MFMAs (16x16x16, 4096 MACs each) per step, all from
//     registers; MT = 1 uses two accumulators to break the dependent chain.
// Loads run three half-blocks ahead of use from a three-stage register ring, with s_waitcnt
// counts that wait only for what the previous step issued; one barrier per iteration.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <algorithm>
#include <cstdint>

typedef int v4i __attribute__((ext_vector_type(4)));

#define COLS_PER_BLOCK 64
#define KSTEP(TT, AC) acc[TT][AC] = __builtin_amdgcn_mfma_i32_16x16x16i8(a, b, acc[TT][AC], 0, 0, 0);
#define HB 128   // codes per half-block

struct W4A8StreamParams {
  const int8_t *X;
  const __half *AS;
  const uint8_t *W;
  const uint32_t *SO;
  const int32_t *ASUM;
  __hip_bfloat16 *Y;   // used when PART == nullptr
  float *PART;         // [SPLIT_K][M][N]
  int M, N, G, nhb, wstride, stride, hi0, gps;
  int K0h;             // shard start in half-blocks (code column offset / 128)
};

// Launcher declarations (the bindings include this header with W4A8_DECLARATIONS_ONLY).
// mt: row-tile count 1, 2 or 4; used: non-empty splits (Meta's layout, groups_per_split =
// cdiv(G, SPLIT_K): the caller sets gps and PART); the FP32 partials are reduced in split order.
void w4a8_stream_launch(const W4A8StreamParams &p, int mt, int used, hipStream_t stream);
// Sums FP32 split partials [splits][mn] in split order into BF16 [mn] (the tile GEMM's split-K too).
void w4a8_splitk_reduce_launch(const float *part, __hip_bfloat16 *y, int64_t mn, int splits, hipStream_t stream);

#ifndef W4A8_DECLARATIONS_ONLY

template <int MT>
__global__ void __launch_bounds__(256, 2) w4a8_stream_kernel(const W4A8StreamParams p) {
  constexpr int NP = MT * 128;               // 16-byte pieces of codes per half-block for the block
  constexpr int NA = (NP > 256) ? 2 : 1;     // code pieces per thread per half-block
  constexpr int NACC = (MT == 1) ? 2 : 1;    // accumulators per tile (breaks the dependent chain)
  // Weights, per wavefront: [block parity][column][dword]; dword 8*((kg' + (column & 3)) & 3) + s
  // holds k-step s, k-group kg' of the column (the k-group slot is rotated by column & 3 so that
  // neighbouring columns' 16-byte reads land on different banks).
  __shared__ __align__(16) uint32_t ldw[4][2][16][32];
  // Codes, per block: [buf][tile][row][piece][dword]; piece ((2*kg + h) ^ (row & 7)) holds the
  // four dwords of k-steps 4h .. 4h+3 at k-group kg of the row.
  __shared__ __align__(16) uint32_t lda[2][MT][16][8][4];

  const int t = threadIdx.x, wave = t >> 6, lane = t & 63;
  const int cl = lane & 15, kg = lane >> 4;
  const int n = (blockIdx.x * 4 + wave) * 16 + cl;   // this lane's output column
  const bool nok = n < p.N;
  const int split = blockIdx.y;
  const int g_lo = split * p.gps, g_hi = min(g_lo + p.gps, p.G);
  const int jlo = max(2 * g_lo - p.hi0, 0), jhi = min(2 * g_hi - p.hi0, p.nhb);
  const int nh = jhi - jlo;                    // half-blocks of this split
  if (nh <= 0) return;
  const int par0 = (p.hi0 + jlo) & 1;         // parity of the first half-block in the row's sequence

  // per-token scales of this lane's four rows per tile (used once, at the end)
  float as[MT][4];
#pragma unroll
  for (int tt = 0; tt < MT; ++tt)
#pragma unroll
    for (int j2 = 0; j2 < 4; ++j2) {
      const int m = tt * 16 + 4 * kg + j2;
      as[tt][j2] = (nok && m < p.M) ? __half2float(p.AS[m]) : 0.f;
    }

  const uint8_t *wb = p.W + (int64_t)n * p.wstride;   // first byte of this lane's column
  // codes arrive in MFMA A-operand order and are staged by the block: piece c = (tile, row,
  // k-group, half) goes to thread c (and c + 256 with four tiles)
  const int att = t >> 7, arow_b = (t >> 3) & 15, akg = (t >> 1) & 3, ah = t & 1;
  const int att2 = (t + 256) >> 7, arow_b2 = ((t + 256) >> 3) & 15, akg2 = ((t + 256) >> 1) & 3, ah2 = (t + 256) & 1;
  const int r4 = cl & 3;         // this lane's column's k-group slot rotation

  // A 256-code block is fetched by its first half-block (a shard's lone first half fetches its
  // block too): two full 64-byte lines per column, both nibble halves at once. The second
  // half-block of the block reads the same LDS dwords and takes the high nibbles.
  auto newblk = [&](int i) { return (i == 0) || (((par0 + i) & 1) == 0); };
  v4i rw[3][2], ra[3][NA];
  // loads for half-block i (of this split) into ring stage st
  auto issue = [&](int i, int st) {
    const int j = jlo + i;                    // this half-block's index in the row
    if (newblk(i)) {
      const int blk = (p.hi0 + j) >> 1;
      const int64_t off = (int64_t)128 * blk + 16 * kg;
#pragma unroll
      for (int h = 0; h < 2; ++h) rw[st][h] = nok ? *(const v4i *)(wb + off + 64 * h) : (v4i){0, 0, 0, 0};
    }
    const int r1 = att * 16 + arow_b;
    const int8_t *x1 = p.X + (int64_t)r1 * p.stride + ((int64_t)(p.K0h + j)) * HB + akg * 32 + ah * 16;
    ra[st][0] = (r1 < p.M) ? *(const v4i *)x1 : (v4i){0, 0, 0, 0};
    if constexpr (NA == 2) {
      const int r2 = att2 * 16 + arow_b2;
      const int8_t *x2 = p.X + (int64_t)r2 * p.stride + ((int64_t)(p.K0h + j)) * HB + akg2 * 32 + ah2 * 16;
      ra[st][1] = (r2 < p.M) ? *(const v4i *)x2 : (v4i){0, 0, 0, 0};
    }
  };

  float out[MT][4];
  v4i acc[MT][NACC];
#pragma unroll
  for (int tt = 0; tt < MT; ++tt) {
#pragma unroll
    for (int c = 0; c < NACC; ++c) acc[tt][c] = (v4i){0, 0, 0, 0};
#pragma unroll
    for (int j2 = 0; j2 < 4; ++j2) out[tt][j2] = 0.f;
  }
  uint32_t so = 0;            // this lane's column: scale | offset of the group being accumulated
  int asum[MT][4];            // its rows' group sums
  auto issue_so = [&](int g) {
    so = nok ? p.SO[(int64_t)g * p.N + n] : 0u;
#pragma unroll
    for (int tt = 0; tt < MT; ++tt) {
      const v4i v = *(const v4i *)(p.ASUM + (int64_t)g * (16 * MT) + tt * 16 + 4 * kg);
      asum[tt][0] = v.x; asum[tt][1] = v.y; asum[tt][2] = v.z; asum[tt][3] = v.w;
    }
  };

  // Issue order matters for the s_waitcnt counts. A step waits for "everything older than the
  // loads issued by the previous step" (those of half-block i+2, three ahead): its code pieces
  // and, when it starts a block, its two weight lines. A group's scale/offset/sums are therefore
  // issued before the half-block loads of their step and the first group's between the prologue
  // loads; the last two steps, with nothing newer to protect their loads, drain.
  if (nh > 0) issue(0, 0);
  if (nh > 0) issue_so((p.hi0 + jlo) >> 1);
  if (nh > 1) issue(1, 1);
  if (nh > 2) issue(2, 2);

// One iteration: half-block i's data were loaded into ring stage SC (= i % 3); the previous
// step issued the loads of half-block i+2, the newest when this step begins.
#define STEP(SC, I)                                                                            \
  {                                                                                            \
    const int j = jlo + (I), H = p.hi0 + j;   /* index of this half-block in the row's half sequence */\
    const int buf = (H >> 1) & 1, abuf = j & 1;                                                \
    if ((I) + 2 < nh && newblk((I) + 2)) asm volatile("s_waitcnt vmcnt(%0)" ::"n"(NA + 2) : "memory"); \
    else if ((I) + 2 < nh) asm volatile("s_waitcnt vmcnt(%0)" ::"n"(NA) : "memory");          \
    else asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                                      \
    if (newblk((I))) {   /* a new block: this lane's 8 dwords of its column */                \
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");   /* earlier readers are done */     \
      const uint32_t w0[4] = {(uint32_t)rw[SC][0].x, (uint32_t)rw[SC][0].y, (uint32_t)rw[SC][0].z, \
                              (uint32_t)rw[SC][0].w};                                          \
      const uint32_t w1[4] = {(uint32_t)rw[SC][1].x, (uint32_t)rw[SC][1].y, (uint32_t)rw[SC][1].z, \
                              (uint32_t)rw[SC][1].w};                                          \
_Pragma("unroll")                                                                              \
      for (int q = 0; q < 4; ++q) {                                                            \
        /* chunk 0: k-group q at k-step kg (low nibbles); chunk 1: k-group q at k-step kg+4 */\
        ldw[wave][buf][cl][8 * ((q + r4) & 3) + kg] = w0[q];                                     \
        ldw[wave][buf][cl][8 * ((q + r4) & 3) + kg + 4] = w1[q];                                 \
      }                                                                                        \
    }                                                                                          \
    if (NA == 2 || t < NP) {   /* this half-block's code piece goes to the block's buffer */   \
      *(v4i *)&lda[abuf][att][arow_b][(2 * akg + ah) ^ (arow_b & 7)][0] = ra[SC][0];           \
      if constexpr (NA == 2)                                                                   \
        *(v4i *)&lda[abuf][att2][arow_b2][(2 * akg2 + ah2) ^ (arow_b2 & 7)][0] = ra[SC][1];    \
    }                                                                                          \
    __syncthreads();                                                                           \
    /* the group that starts here ends next iteration (or now, if this is the last one); a    \
       shard that starts inside a group has its lone half first */                             \
    if ((H & 1) == 0 && (I) != 0) issue_so(H >> 1);   /* (issued in the prologue at i = 0) */ \
    if ((I) + 3 < nh) issue((I) + 3, SC);   /* three ahead, into the stage just consumed */   \
    const bool hi = (H & 1) != 0;                                                              \
    /* operands of the half-block: 16-byte vectors from LDS, then the k-steps */              \
    const int bp = 8 * ((kg + r4) & 3);                                                         \
    const v4i b0 = *(const v4i *)&ldw[wave][buf][cl][bp], b1 = *(const v4i *)&ldw[wave][buf][cl][bp + 4]; \
    const int ap0 = (2 * kg) ^ (cl & 7), ap1 = (2 * kg + 1) ^ (cl & 7);                         \
    v4i a0[MT], a1[MT];                                                                        \
_Pragma("unroll")                                                                              \
    for (int tt = 0; tt < MT; ++tt) {                                                          \
      a0[tt] = *(const v4i *)&lda[abuf][tt][cl][ap0][0];                                       \
      a1[tt] = *(const v4i *)&lda[abuf][tt][cl][ap1][0];                                       \
    }                                                                                          \
_Pragma("unroll")                                                                              \
    for (int s = 0; s < 8; ++s) {                                                              \
      const uint32_t d = (s < 4) ? ((const uint32_t *)&b0)[s] : ((const uint32_t *)&b1)[s - 4]; \
      const int b = (int)(hi ? ((d >> 4) & 0x0F0F0F0Fu) : (d & 0x0F0F0F0Fu));                   \
_Pragma("unroll")                                                                              \
      for (int tt = 0; tt < MT; ++tt) {                                                        \
        const int a = (int)((s < 4) ? ((const uint32_t *)&a0[tt])[s] : ((const uint32_t *)&a1[tt])[s - 4]); \
        KSTEP(tt, s & (NACC - 1));                                                             \
      }                                                                                        \
    }                                                                                          \
    if ((H & 1) || (I) == nh - 1) {   /* ---- end of touched group g ---- */                   \
      const bool fresh = ((H & 1) == 0) && (I) == nh - 1;   /* a lone last half: issued above */\
      if (fresh) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");   /* issued this iteration */\
      const float sc = __half2float(__builtin_bit_cast(__half, (unsigned short)(so & 0xFFFF)));        \
      const float of = __half2float(__builtin_bit_cast(__half, (unsigned short)(so >> 16)));           \
_Pragma("unroll")                                                                              \
      for (int tt = 0; tt < MT; ++tt)                                                          \
_Pragma("unroll")                                                                              \
        for (int j2 = 0; j2 < 4; ++j2) {                                                       \
          int dot = 0;                                                                         \
_Pragma("unroll")                                                                              \
          for (int c = 0; c < NACC; ++c) dot += acc[tt][c][j2];                                \
          const float tm = __builtin_fmaf(of, (float)asum[tt][j2], (float)dot);                 \
          out[tt][j2] = __builtin_fmaf(tm, sc, out[tt][j2]);                                   \
        }                                                                                      \
_Pragma("unroll")                                                                              \
      for (int tt = 0; tt < MT; ++tt)                                                          \
_Pragma("unroll")                                                                              \
        for (int c = 0; c < NACC; ++c) acc[tt][c] = (v4i){0, 0, 0, 0};                         \
    }                                                                                          \
  }

  int i = 0;
  for (; i + 2 < nh; i += 3) {
    STEP(0, i);
    STEP(1, i + 1);
    STEP(2, i + 2);
  }
  if (i < nh) { STEP(0, i); ++i; }
  if (i < nh) { STEP(1, i); ++i; }
#undef STEP

  if (nok)
#pragma unroll
    for (int tt = 0; tt < MT; ++tt)
#pragma unroll
      for (int j2 = 0; j2 < 4; ++j2) {
        const int m = tt * 16 + 4 * kg + j2;
        if (m < p.M) {
          const float v = out[tt][j2] * as[tt][j2];
          if (p.PART) p.PART[((int64_t)split * p.M + m) * p.N + n] = v;
          else p.Y[(int64_t)m * p.N + n] = __float2bfloat16(v);
        }
      }
}

// Sums the FP32 partials of the splits in split order (Meta's splitk_reduce) into BF16:
// acc = 0 + part[0] + part[1] + ... per output, the same FP32 operations whatever the
// thread's share. Four outputs a thread (float4 loads, an 8-byte BF16 store) and as many
// blocks as the outputs allow: with a few blocks of dependent scalar loads this was 60 us for
// 8.5 MB (the tile GEMM's split-K at M = 128), latency, not bandwidth.
__global__ void __launch_bounds__(256) w4a8_splitk_reduce_kernel(const float *__restrict__ part, __hip_bfloat16 *__restrict__ y,
                                                          int64_t mn, int splits) {
  // the vector path needs every split's partial 16-byte aligned: mn a multiple of 4
  const int64_t n4 = (mn & 3) ? 0 : mn >> 2, stride = (int64_t)gridDim.x * 256;
  for (int64_t v = (int64_t)blockIdx.x * 256 + threadIdx.x; v < n4; v += stride) {
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < splits; ++s) {
      const float4 p = *(const float4 *)(part + s * mn + 4 * v);
      acc.x += p.x;
      acc.y += p.y;
      acc.z += p.z;
      acc.w += p.w;
    }
    const unsigned int b0 = __builtin_bit_cast(unsigned short, __float2bfloat16(acc.x));
    const unsigned int b1 = __builtin_bit_cast(unsigned short, __float2bfloat16(acc.y));
    const unsigned int b2 = __builtin_bit_cast(unsigned short, __float2bfloat16(acc.z));
    const unsigned int b3 = __builtin_bit_cast(unsigned short, __float2bfloat16(acc.w));
    *(uint2 *)(y + 4 * v) = uint2{b0 | (b1 << 16), b2 | (b3 << 16)};
  }
  for (int64_t idx = 4 * n4 + (int64_t)blockIdx.x * 256 + threadIdx.x; idx < mn; idx += stride) {
    float acc = 0.f;
    for (int s = 0; s < splits; ++s) acc += part[s * mn + idx];
    y[idx] = __float2bfloat16(acc);
  }
}
void w4a8_splitk_reduce_launch(const float *part, __hip_bfloat16 *y, int64_t mn, int splits, hipStream_t stream) {
  const int64_t n4 = (mn & 3) ? 0 : mn >> 2;
  const unsigned vec_blocks = static_cast<unsigned>(std::min<int64_t>(2048, (n4 + 255) / 256));
  const unsigned tail_blocks = static_cast<unsigned>(std::min<int64_t>(64, (mn - 4 * n4 + 255) / 256));
  const unsigned blocks = std::max(vec_blocks, std::max(tail_blocks, 1u));
  hipLaunchKernelGGL(w4a8_splitk_reduce_kernel, dim3(blocks), dim3(256), 0, stream, part, y, mn, splits);
}

void w4a8_stream_launch(const W4A8StreamParams &p, int mt, int used, hipStream_t stream) {
  const dim3 grid((p.N + COLS_PER_BLOCK - 1) / COLS_PER_BLOCK, used);
  if (mt == 4) hipLaunchKernelGGL((w4a8_stream_kernel<4>), grid, dim3(256), 0, stream, p);
  else if (mt == 2) hipLaunchKernelGGL((w4a8_stream_kernel<2>), grid, dim3(256), 0, stream, p);
  else hipLaunchKernelGGL((w4a8_stream_kernel<1>), grid, dim3(256), 0, stream, p);
  if (p.PART) w4a8_splitk_reduce_launch(p.PART, p.Y, (int64_t)p.M * p.N, used, stream);
}
#endif  // W4A8_DECLARATIONS_ONLY
