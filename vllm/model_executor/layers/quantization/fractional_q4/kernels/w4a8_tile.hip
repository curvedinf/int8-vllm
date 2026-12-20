// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// w4a8_tile.hip — Muse Glimmer 1.5 QAD W4A8 GEMM on gfx908 (MI100) for M > 64: group-256,
// 128x128 tiles, coalesced pipeline. Kernel and launcher only; the test harness is
// benchmarks/kernels/mi100_w4a8_qad/w4a8_gs256.hip and the measurements are in
// docs/gfx908_w4a8_gemm_report.md.
//
// Numerics (Meta's q4_zpf16_a8 inference contract; the checkpoint uses group size 256):
//   y[m,n] = a_scale[m] * sum_g scale[n,g] * ( dot_g(q[n,:], a[m,:]) + offset[n,g] * asum_g[m] )
//   q: uint4 codes; scale/offset fp16 [N, G], G = K/256; a: int8 codes [M, K] in natural
//   order; a_scale fp16 [M]. dot_g and asum_g are exact int32 (asum is formed in the kernel
//   from the codes); the group term is FP32; the output is BF16.
//
// Inputs are consumed as the checkpoint stores them:
//   X [M, K] int8 row-major (the rank's K slice); W uint8 in the linear kernel layout
//   (pack_q4_zpf16_linear): within each 256-element block, byte j holds code j (low nibble)
//   and code 128 + j (high nibble). SO uint32 [G][N]: scale fp16 low | offset fp16 high for
//   the touched groups. Rows beyond M are not read. A slice may start and end inside a group
//   (TP4 down_proj: 4992 = 19.5 groups); its edge half groups carry their full-row scale.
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
//
// Split-K (w4a8_tile_split_launch): Meta's small-M design applied to a narrow layer at a
// small M, where the column tiles alone leave most of the card idle (q/k/v at M = 128 is 18
// blocks): SPLIT_K consecutive ranges of whole 256-groups, each run as its own slice by the
// same kernel, its FP32 group sum multiplied by a_scale and stored as a partial
// [split][M][N]; w4a8_splitk_reduce_kernel sums them in split order into BF16.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

// __attribute__((ext_vector_type))
#include <algorithm>
#include <cstdint>
#include <type_traits>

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

struct W4A8TileParams {
  // X: int8 codes of this rank's K slice [K0, K0 + K), natural order, row stride K
  // W: first byte of the slice's first 256-code block (linear kernel layout), row stride Wstride;
  //    a slice that starts or ends inside a block carries that block's whole 128 bytes
  // SO: [G][N] scale fp16 low | offset fp16 high for the full-row groups the slice touches,
  //     first touched group first
  const int8_t *X;
  const __half *AS;
  const uint8_t *W;
  const uint32_t *SO;
  __hip_bfloat16 *Y;
  int M, N, K;      // K: slice length, a multiple of 128
  int K0;           // slice start in the row, a multiple of 128
  int Wstride;      // >= K / 2
  int Xstride = 0;  // row stride of X; 0: K (the slice is all of X)
  int SPLITS = 0;   // split-K: the number of splits (blockIdx.z picks one); 0: none
  int gps = 0;      // groups a split
  float *PART = nullptr;  // with SPLITS: the splits' partials, fp32 [SPLITS][M][N]; else unused
};

// Launcher declarations (the bindings include this header with W4A8_DECLARATIONS_ONLY).
void w4a8_tile_launch(const W4A8TileParams &p, hipStream_t stream);
// Split-K: one launch of ``splits`` x the tile grid, block z being the split: consecutive
// ranges of ``gps`` whole 256-groups of the slice, each block writing an FP32 partial
// [split][M][N] (the group sum times the token scale), then w4a8_splitk_reduce_kernel
// (w4a8_stream.hip) sums them in split order into Y. An empty split's block returns at once;
// the caller has zeroed its partial.
void w4a8_tile_split_launch(const W4A8TileParams &p, int gps, int splits, float *part, hipStream_t stream);
void w4a8_splitk_reduce_launch(const float *part, __hip_bfloat16 *y, int64_t mn, int splits, hipStream_t stream);

#ifndef W4A8_DECLARATIONS_ONLY

__global__ void __launch_bounds__(256, 1) w4a8_tile_kernel(W4A8TileParams p) {
  __shared__ __align__(16) uint32_t As[NBUF][2][SK][TILE_M];        // [buf][half l/32][k-step][row]: activation word
  __shared__ __align__(16) uint32_t Bs[NBUF][SK][2][TILE_N / 4][4]; // [buf][k-step][half][lrow][c']: packed weight word
  __shared__ __align__(16) uint32_t Sc[2][TILE_N / 4][4];           // [group parity][lrow][c']: scale|offset
  __shared__ __align__(16) uint32_t Asm[4][2][2][TILE_M / 4];       // [wave][group parity][half][row]: each lane's part of the group sums

  const int t = threadIdx.x, wave = t >> 6, lane = t & 63;
  const int lrow = lane & 31, lh = lane >> 5;
  const int n0 = blockIdx.x * TILE_N, m0 = blockIdx.y * TILE_M;   // column tile fastest
  if (p.SPLITS) {
    // this block's split of the slice: whole 256-groups from the row's group grid. A split
    // that does not begin the slice starts on a group boundary; one that begins a slice that
    // starts inside a group (TP4 down_proj, odd ranks) keeps the slice's own start; the last
    // ends at the slice's end. Weight rows move by whole 128-byte blocks, scales by groups.
    const int s = blockIdx.z;
    const int g_first = p.K0 / GS, end = p.K0 + p.K;
    const int lo = std::max(p.K0, GS * (g_first + s * p.gps));
    const int hi = std::min(end, GS * (g_first + (s + 1) * p.gps));
    if (hi <= lo) return;
    p.X += lo - p.K0;
    p.W += ((lo >> 8) - (p.K0 >> 8)) * 128;
    p.SO += (lo / GS - g_first) * p.N;
    p.K = hi - lo;
    p.K0 = lo;
    p.PART += (int64_t)s * p.M * p.N;
  }
  const int K = p.K, N = p.N, M = p.M, nst = K / 64;   // one stage per 64 codes of the slice
  // Stage st covers the slice's codes [64 st, 64 st + 64): half-block h0 + (st >> 1) of the
  // row (its 64-byte half is st & 1; its nibble side hi0 ^ (st >> 1)) and belongs to the
  // full-row group (K0 + 64 st) / 256. A slice that starts inside a group has a half group first.
  const int h0 = p.K0 >> 7, hi0 = h0 & 1, blk0 = h0 >> 1, g0 = p.K0 / GS;
  auto gstart = [&](int st) { return st == 0 || ((p.K0 + 64 * st) % GS) == 0; };   // stage opens a group
  auto gend = [&](int st) { return st == nst - 1 || ((p.K0 + 64 * (st + 1)) % GS) == 0; };   // stage closes one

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
    const int k0 = 64 * st;                                   // first code of the stage in the slice
    const int gg = (p.K0 + k0) / GS - g0;                     // touched group of the stage
    const int blk = ((h0 + (st >> 1)) >> 1) - blk0;           // the stage's 256-code block
    // activations: wave w, pieces i = 0,1 -> rows m0 + 32w + 16i + lsel
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int m = m0 + wave * 32 + i * 16 + lsel;
      r.a[i] = (m < M) ? *(const v4i *)(p.X + (int64_t)m * (p.Xstride ? p.Xstride : K) + k0 + lpiece * 16)
                       : (v4i){0, 0, 0, 0};
    }
    // weights: wave w, pieces i = 0,1 -> columns n0 + 32w + 16i + lsel
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int nc = n0 + wave * 32 + i * 16 + lsel;
      const uint8_t *wb = p.W + (int64_t)nc * p.Wstride + blk * 128 + (st & 1) * 64 + lpiece * 16;
      r.b[i] = (nc < N) ? *(const v4i *)wb : (v4i){0, 0, 0, 0};
      r.so[i] = (gstart(st) && nc < N) ? *(const uint32_t *)&p.SO[(int64_t)gg * N + nc] : 0u;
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

  int asum = 0;  // sum of the group's int8 codes over this lane's row (both halves)

  // One stage. SLOT is the register set holding stage st + 1 (loaded two stages earlier);
  // OPENS says the stage is the first of its group. PART, SLOT and the group-end test are
  // compile time on purpose: with them runtime, the compiler keeps the ~360-instruction
  // epilogue in every stage as masked-off code that is still issued, and the kernel becomes
  // instruction-issue-bound (730 instructions per stage against 2048 cycles of MFMA chain).
  auto stage_body = [&](auto opens, auto slot, int st) {
    constexpr bool OPENS = decltype(opens)::value;
    constexpr int SLOT = decltype(slot)::value;
    buf = (st + 1) % NBUF;
    g = (st + 1 < nst) ? (p.K0 + 64 * (st + 1)) / GS - g0 : 0;   // the group stage st+1 belongs to
    if (st + 1 < nst) store_stage(r[SLOT]);   // stage st+1 lands in the ring; its buffer held stage st-2
    if (st + 3 < nst) load_stage(st + 3, r[SLOT]);
    if (OPENS) asum = 0;
    const int myrow = wave * 32 + lrow;
    const uint32_t mask = 0x0F0F0F0Fu;
    const int cbuf = st % NBUF;
    const uint32_t sh = ((hi0 ^ (st >> 1)) & 1) << 2;   // 0: low nibbles of the block, 4: high
    // One k-step: four MFMAs. ACC selects the C operand at compile time: a group's first
    // k-step starts from zero, every other one from the accumulator.
    auto kstep = [&](auto acc_on, int s) {
      constexpr bool ACC = decltype(acc_on)::value;
      v4i P = *(const v4i *)&Bs[cbuf][s][lh][lrow][0];
      // this lane's half of the row's 8 codes of the k-step; the other half's part of the
      // group sum is its own lane's, and the two meet in the epilogue
      const uint32_t aown = As[cbuf][lh][s][myrow];
      asum += __builtin_amdgcn_sdot4((int)aown, 0x01010101, 0, false);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t b = ((uint32_t)P[c] >> sh) & mask;
        const v16i zero = (v16i){0};
        acc[c] = ACC ? __builtin_amdgcn_mfma_i32_32x32x8i8((int)aown, (int)b, acc[c], 0, 0, 0)
                     : __builtin_amdgcn_mfma_i32_32x32x8i8((int)aown, (int)b, zero, 0, 0, 0);
      }
    };
    if (OPENS)
      kstep(std::false_type{}, 0);   // the stage opens a group
    else
      kstep(std::true_type{}, 0);
#pragma unroll
    for (int s = 1; s < SK; ++s) kstep(std::true_type{}, s);
    __syncthreads();
  };

  // End of the group that stage st closes: the FP32 group term of this lane's 16 accumulators.
  auto epilogue = [&](int st) {
    const int gg = (p.K0 + 64 * st) / GS - g0;
    Asm[wave][gg & 1][lh][lrow] = (uint32_t)asum;
    __syncthreads();  // every lane's part of the group sums is visible
    v4i asum4[4];
#pragma unroll
    for (int qq = 0; qq < 4; ++qq) {
      const v4i p0 = *(const v4i *)&Asm[wave][gg & 1][0][4 * lh + 8 * qq];
      const v4i p1 = *(const v4i *)&Asm[wave][gg & 1][1][4 * lh + 8 * qq];
      asum4[qq] = (v4i){p0.x + p1.x, p0.y + p1.y, p0.z + p1.z, p0.w + p1.w};
    }
    v4i so = *(const v4i *)&Sc[gg & 1][lrow][0];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float sc = __half2float(__builtin_bit_cast(__half, (unsigned short)(so[c] & 0xFFFF)));
      const float of = __half2float(__builtin_bit_cast(__half, (unsigned short)(so[c] >> 16)));
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float tm = __builtin_fmaf(of, (float)asum4[j >> 2][j & 3], (float)acc[c][j]);
        out[c][j] = __builtin_fmaf(tm, sc, out[c][j]);
      }
    }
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

  // A group is four stages, or two at an edge where the slice starts or ends inside one.
  int st = 0;
  if (nst >= 2 && gend(1)) {   // the slice starts inside a group: a half group comes first
    stage_body(std::true_type{}, std::integral_constant<int, 0>{}, 0);
    stage_body(std::false_type{}, std::integral_constant<int, 1>{}, 1);
    epilogue(1);
    st = 2;
  }
  for (; st + 4 <= nst; st += 4) {   // whole groups: four stages, then the group term
    stage_body(std::true_type{}, std::integral_constant<int, 0>{}, st);
    stage_body(std::false_type{}, std::integral_constant<int, 1>{}, st + 1);
    stage_body(std::false_type{}, std::integral_constant<int, 0>{}, st + 2);
    stage_body(std::false_type{}, std::integral_constant<int, 1>{}, st + 3);
    epilogue(st + 3);
  }
  if (st < nst) {   // the slice ends inside a group: a half group last
    stage_body(std::true_type{}, std::integral_constant<int, 0>{}, st);
    stage_body(std::false_type{}, std::integral_constant<int, 1>{}, st + 1);
    epilogue(st + 1);
  }

#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int m = m0 + wave * 32 + 4 * lh + (j & 3) + 8 * (j >> 2);
    if (m >= M) continue;
    const float as = __half2float(p.AS[m]);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int n = n0 + 32 * c + lrow;
      if (n >= N) continue;
      const float v = out[c][j] * as;
      if (p.PART) p.PART[(int64_t)m * N + n] = v;
      else p.Y[(int64_t)m * N + n] = __float2bfloat16(v);
    }
  }
}

void w4a8_tile_launch(const W4A8TileParams &p, hipStream_t stream) {
  const dim3 grid((p.N + TILE_N - 1) / TILE_N, (p.M + TILE_M - 1) / TILE_M);  // column tile fastest: L2 reuse
  hipLaunchKernelGGL(w4a8_tile_kernel, grid, dim3(256), 0, stream, p);
}

void w4a8_tile_split_launch(const W4A8TileParams &p, int gps, int splits, float *part, hipStream_t stream) {
  W4A8TileParams q = p;
  q.Xstride = p.K;   // the codes are the whole slice; a split reads a column range of it
  q.SPLITS = splits;
  q.gps = gps;
  q.PART = part;
  const dim3 grid((p.N + TILE_N - 1) / TILE_N, (p.M + TILE_M - 1) / TILE_M, splits);
  hipLaunchKernelGGL(w4a8_tile_kernel, grid, dim3(256), 0, stream, q);
  w4a8_splitk_reduce_launch(part, p.Y, (int64_t)p.M * p.N, splits, stream);
}
#endif  // W4A8_DECLARATIONS_ONLY
