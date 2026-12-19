// Raw MFMA and VALU throughput on gfx908 (MI100), direct HIP, no library GEMM.
//
// Every kernel is one wavefront (64 lanes) per workgroup. The loop body is CH
// independent dependent chains of one operation on registers; operands are
// loaded once outside the loop. Rows vary the instruction shape, CH (1 =
// dependent-latency, >=4 = throughput) and the requested wavefronts per CU.
//
// Rates:
//   Telemetry: sampled in-process through rocm_smi at ~120 Hz while each
//   timed run executes: sclk median, mean, min/max (the log also records
//   each clock level's share of the run), package power median and max,
//   junction temperature max. Every timed run follows a 0.7 s idle gap
//   and a 0.15 s warm-up launch of the same kernel. One process per card
//   (ROCR_VISIBLE_DEVICES), all four started together.
//   TOPS      = 2 x MACs / second. MACs per wave-instruction were measured,
//               not assumed: all-operands-equal-to-1 runs summed over every
//               accumulator (probe3): MACs = accumulators x lanes x K.
//   i/cy/CU   = wave-instructions per core-clock cycle per CU, from the
//               mean sampled sclk during the run and the HIP-event time.
//   M/cy/CU   = MACs per cycle per CU (per wave-instruction for MFMA, per
//               64 lanes for VALU dot ops).
//   lat cy    = CH=1 only: core cycles per chain link, from clock64(). At
//               many resident wavefronts a stalled wave waits its turn
//               behind the others, so this is the chain's step time at that
//               occupancy; the "vs wavefronts per CU (ch=1)" section gives
//               the instruction's own latency at one wavefront per CU.
//
// gfx908 facts this encodes (measured in probe3):
//   - v_mfma_*_32x32x4* / 16x16x4* / 32x32x1f32 have 2x-4x the accumulators
//     of the "x8" shapes; each does accumulators x K MACs per wave.
//   - i32_32x32x4i8 multiplies whole bytes (int8, K=4), not nibbles.
//   - v_dot8_u32_u4 / v_dot8_i32_i4 are 8 nibble x nibble products (int4)
//     (the clang builtins are named udot8/sdot8; the ISA spells it u4/i4).
//   - sudot4 (signed x unsigned nibble select) needs gfx90a.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <rocm_smi/rocm_smi.h>
#include <vector>

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v16i __attribute__((ext_vector_type(16)));
typedef int v32i __attribute__((ext_vector_type(32)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v16f __attribute__((ext_vector_type(16)));
typedef float v32f __attribute__((ext_vector_type(32)));
typedef _Float16 v4f16 __attribute__((ext_vector_type(4)));
typedef _Float16 v2f16 __attribute__((ext_vector_type(2)));
typedef short v2s __attribute__((ext_vector_type(2)));
typedef unsigned short v2us __attribute__((ext_vector_type(2)));

// Force operand loads to complete before the timed loop: the compiler would
// otherwise place the s_waitcnt for them inside the loop body.
template <class T> __device__ inline unsigned words_xor(const T &v) {
  unsigned r = 0;
  const unsigned *w = (const unsigned *)&v;
#pragma unroll
  for (int k = 0; k < (int)(sizeof(T) / 4); ++k) r ^= w[k];
  return r;
}
__device__ inline unsigned words_xor(unsigned v) { return v; }

#define CHK(x)                                                                 \
  do {                                                                         \
    hipError_t e_ = (x);                                                       \
    if (e_ != hipSuccess) {                                                    \
      printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__,       \
             __LINE__);                                                        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

// ---------------------------------------------------------------------------
// MFMA shapes. MACS = accumulators-per-wave x K (measured).
// ---------------------------------------------------------------------------
#define MFMA_OP(NAME, K_, ACC, A, B, CALL)                                     \
  struct NAME {                                                                \
    static constexpr int K = K_;                                               \
    static constexpr int ACC_ELEMS = sizeof(ACC) / 4;                          \
    static constexpr int MACS = ACC_ELEMS * 64 * K;                            \
    typedef ACC ACC_T;                                                         \
    typedef A A_T;                                                             \
    typedef B B_T;                                                             \
    static __device__ ACC_T f(A_T a, B_T b, ACC_T c) { return CALL; }          \
  }
MFMA_OP(I8_32x32x8, 8, v16i, int, int,
        __builtin_amdgcn_mfma_i32_32x32x8i8(a, b, c, 0, 0, 0));
MFMA_OP(I8_16x16x16, 16, v4i, int, int,
        __builtin_amdgcn_mfma_i32_16x16x16i8(a, b, c, 0, 0, 0));
MFMA_OP(I8_4x4x4, 4, v4i, int, int,
        __builtin_amdgcn_mfma_i32_4x4x4i8(a, b, c, 0, 0, 0));
MFMA_OP(I8_32x32x4, 4, v32i, int, int,
        __builtin_amdgcn_mfma_i32_32x32x4i8(a, b, c, 0, 0, 0));
MFMA_OP(I8_16x16x4, 4, v16i, int, int,
        __builtin_amdgcn_mfma_i32_16x16x4i8(a, b, c, 0, 0, 0));
MFMA_OP(F16_32x32x8, 8, v16f, v4f16, v4f16,
        __builtin_amdgcn_mfma_f32_32x32x8f16(a, b, c, 0, 0, 0));
MFMA_OP(F16_16x16x16, 16, v4f, v4f16, v4f16,
        __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0));
MFMA_OP(F16_32x32x4, 4, v32f, v4f16, v4f16,
        __builtin_amdgcn_mfma_f32_32x32x4f16(a, b, c, 0, 0, 0));
MFMA_OP(F16_16x16x4, 4, v16f, v4f16, v4f16,
        __builtin_amdgcn_mfma_f32_16x16x4f16(a, b, c, 0, 0, 0));
MFMA_OP(BF16_32x32x2, 2, v32f, v2s, v2s,
        __builtin_amdgcn_mfma_f32_32x32x2bf16(a, b, c, 0, 0, 0));
MFMA_OP(BF16_16x16x2, 2, v16f, v2s, v2s,
        __builtin_amdgcn_mfma_f32_16x16x2bf16(a, b, c, 0, 0, 0));
MFMA_OP(BF16_16x16x8, 8, v4f, v2s, v2s,
        __builtin_amdgcn_mfma_f32_16x16x8bf16(a, b, c, 0, 0, 0));
MFMA_OP(BF16_32x32x4, 4, v16f, v2s, v2s,
        __builtin_amdgcn_mfma_f32_32x32x4bf16(a, b, c, 0, 0, 0));
MFMA_OP(F32_32x32x1, 1, v32f, float, float,
        __builtin_amdgcn_mfma_f32_32x32x1f32(a, b, c, 0, 0, 0));
MFMA_OP(F32_16x16x4, 4, v4f, float, float,
        __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, c, 0, 0, 0));

template <class OP, int CH>
__global__ void mfma_kernel(typename OP::ACC_T *__restrict__ pool,
                            const typename OP::A_T *__restrict__ ain,
                            const typename OP::B_T *__restrict__ bin, int iters,
                            unsigned long long *__restrict__ cyc) {
  const int base = (blockIdx.x & 63) * 64 + threadIdx.x;
  typename OP::A_T a = ain[base];
  typename OP::B_T b = bin[base];
  typename OP::ACC_T acc[CH];
#pragma unroll
  for (int c = 0; c < CH; ++c) acc[c] = pool[base + c * 4096];
  unsigned chk = words_xor(a) ^ words_xor(b);
#pragma unroll
  for (int c = 0; c < CH; ++c) chk ^= words_xor(acc[c]);
  if (chk == 0x9E3779B9u) ((unsigned *)pool)[base + 16384] = chk;
  unsigned long long t0 = clock64();
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int c = 0; c < CH; ++c) acc[c] = OP::f(a, b, acc[c]);
  }
  unsigned long long t1 = clock64();
  cyc[blockIdx.x] = t1 - t0;
#pragma unroll
  for (int c = 0; c < CH; ++c) pool[base + c * 4096] = acc[c];
}

// ---------------------------------------------------------------------------
// VALU operations, written as C where a plain expression selects the
// instruction and as inline asm for single-instruction chains the compiler
// would otherwise fold (unary ops, conversions). OPS = wave-instructions per
// chain link (what the compiler emits; verified in the ISA dump), MACS =
// integer multiply-accumulates per chain link.
// ---------------------------------------------------------------------------
#define VALU_OP(NAME, T_, OPS_, MACS_, CALL)                                   \
  struct NAME {                                                                \
    static constexpr int OPS = OPS_;                                           \
    static constexpr int MACS = MACS_;                                         \
    typedef T_ T_T;                                                            \
    static __device__ T_T f(T_T a, T_T b, T_T c) { return CALL; }              \
  };
#define VALU_ASM1(NAME, T_, INS)                                               \
  struct NAME {                                                                \
    static constexpr int OPS = 1;                                              \
    static constexpr int MACS = 0;                                             \
    typedef T_ T_T;                                                            \
    static __device__ T_T f(T_T a, T_T b, T_T c) {                             \
      T_T r;                                                                   \
      asm(INS " %0, %1" : "=v"(r) : "v"(a));                                   \
      return r;                                                                \
    }                                                                          \
  };
#define BC(t, x) __builtin_bit_cast(t, x)

VALU_OP(add_u32, unsigned, 1, 0, a + b)
struct add3_u32 {
  static constexpr int OPS = 1;
  static constexpr int MACS = 0;
  typedef unsigned T_T;
  static __device__ unsigned f(unsigned a, unsigned b, unsigned c) {
    unsigned r;
    asm("v_add3_u32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
  }
};
VALU_OP(sub_u32, unsigned, 1, 0, a - b)
VALU_OP(and_b32, unsigned, 1, 0, a & b)
VALU_OP(or_b32, unsigned, 1, 0, a | b)
VALU_OP(xor_b32, unsigned, 1, 0, a ^ b)
VALU_OP(lshr_u32, unsigned, 1, 0, a >> (b & 31u))
VALU_OP(ashr_i32, int, 1, 0, a >> (b & 31))
VALU_OP(shl_u32, unsigned, 1, 0, a << (b & 31u))
VALU_OP(lshl_add_u32, unsigned, 1, 0, (a << (b & 31u)) + c)
VALU_OP(mul_lo_u32, unsigned, 1, 0, a * b)
VALU_OP(mul_hi_u32, unsigned, 1, 0,
        (unsigned)(((uint64_t)a * (uint64_t)b) >> 32))
VALU_OP(mad_u24, unsigned, 1, 0, ((a & 0xFFFFFFu) * (b & 0xFFFFFFu)) + c)
VALU_OP(mad_i24, int, 1, 0, ((a << 8) >> 8) * ((b << 8) >> 8) + c)
VALU_OP(min_u32, unsigned, 1, 0, a < b ? a : b)
VALU_OP(min3_u32, unsigned, 1, 0,
        ((a < b ? a : b) < c ? (a < b ? a : b) : c))
VALU_OP(max_u32, unsigned, 1, 0, a > b ? a : b)
VALU_OP(cmp_sel_u32, unsigned, 2, 0, a > b ? c : a)
VALU_OP(ubfe_u32, unsigned, 1, 0, __builtin_amdgcn_ubfe(a, b & 24u, 8u))
VALU_OP(sbfe_i32, int, 1, 0, __builtin_amdgcn_sbfe(a, b & 24u, 8u))
VALU_OP(perm_b32, unsigned, 1, 0, __builtin_amdgcn_perm(a, b, c))
VALU_OP(alignbit_b32, unsigned, 1, 0,
        __builtin_amdgcn_alignbit(a, b, c & 31u))
VALU_OP(lerp_u8, unsigned, 1, 0, __builtin_amdgcn_lerp(a, b, c))
VALU_OP(mbcnt_lo, unsigned, 1, 0, __builtin_amdgcn_mbcnt_lo(a, b))
VALU_OP(mad_u64_u32, unsigned, 1, 0,
        (unsigned)((uint64_t)a * (uint64_t)b + (uint64_t)c))
VALU_OP(add_f32, float, 1, 0, a + b)
VALU_OP(mul_f32, float, 1, 0, a * b)
VALU_OP(fma_f32, float, 1, 0, __builtin_fmaf(a, b, c))
VALU_OP(med3_f32, float, 1, 0, __builtin_amdgcn_fmed3f(a, b, c))
VALU_OP(div_f32, float, 11, 0, a / b)  // rcp + div_scale/fmas/fixup, fma: 11 VALU instr
VALU_OP(floor_add_f32, float, 2, 0, floorf(a) + b)
VALU_OP(bf16_rt_add_f32, float, 7, 0, (float)(__bf16)(a + b))  // bf16 round emulated on gfx908: 6 instr + add
VALU_OP(pk_add_f16, v2f16, 1, 0, a + b)
VALU_OP(pk_mul_f16, v2f16, 1, 0, a * b)
VALU_OP(pk_fma_f16, v2f16, 1, 0, a * b + c)  // contracted to v_pk_fma_f16; verified in ISA
VALU_OP(udot2_i16, unsigned, 1, 2,
        (unsigned)__builtin_amdgcn_udot2(BC(v2us, a), BC(v2us, b), (int)c, false))
#define DOT_ASM(NAME, T_, MACS_, INS)                                           \
  struct NAME {                                                                \
    static constexpr int OPS = 1;                                              \
    static constexpr int MACS = MACS_;                                         \
    typedef T_ T_T;                                                            \
    static __device__ T_T f(T_T a, T_T b, T_T c) {                             \
      T_T r;                                                                   \
      asm(INS " %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));          \
      return r;                                                                \
    }                                                                          \
  };
DOT_ASM(sdot2_i16, int, 2, "v_dot2_i32_i16")
VALU_OP(udot4_u8, unsigned, 1, 4, __builtin_amdgcn_udot4(a, b, c, false))
DOT_ASM(sdot4_i8, int, 4, "v_dot4_i32_i8")
VALU_OP(udot8_i4, unsigned, 1, 8, __builtin_amdgcn_udot8(a, b, c, false))
DOT_ASM(sdot8_i4, int, 8, "v_dot8_i32_i4")
// int4 against int8 lanes is not one instruction on gfx908: mask then dot.
VALU_OP(i4mask_udot4, unsigned, 2, 4,
        __builtin_amdgcn_udot4(a & 0x0F0F0F0Fu, b & 0x0F0F0F0Fu, c, false))
VALU_ASM1(mov_b32, unsigned, "v_mov_b32")
VALU_ASM1(not_b32, unsigned, "v_not_b32")
VALU_ASM1(bfrev_b32, unsigned, "v_bfrev_b32")
struct bcnt_u32 {  // VOP3-only on gfx908: three operands, third unused
  static constexpr int OPS = 1;
  static constexpr int MACS = 0;
  typedef unsigned T_T;
  static __device__ unsigned f(unsigned a, unsigned b, unsigned c) {
    unsigned r;
    asm("v_bcnt_u32_b32 %0, %1, 0" : "=v"(r) : "v"(a));
    return r;
  }
};
VALU_ASM1(ffbl_u32, unsigned, "v_ffbl_b32")
VALU_ASM1(rcp_f32, float, "v_rcp_f32")
VALU_ASM1(rsq_f32, float, "v_rsq_f32")
VALU_ASM1(sqrt_f32, float, "v_sqrt_f32")
VALU_ASM1(exp_f32, float, "v_exp_f32")
VALU_ASM1(log_f32, float, "v_log_f32")
VALU_ASM1(cvt_f32_f16, float, "v_cvt_f32_f16")
struct cvt_pair_i32_f32 {
  static constexpr int OPS = 2;
  static constexpr int MACS = 0;
  typedef int T_T;
  static __device__ int f(int a, int b, int c) {
    float t;
    int r;
    asm("v_cvt_f32_i32 %0, %1" : "=v"(t) : "v"(a));
    asm("v_cvt_i32_f32 %0, %1" : "=v"(r) : "v"(t));
    return r;
  }
};
struct cvt_pk_f16_f32 {
  static constexpr int OPS = 1;
  static constexpr int MACS = 0;
  typedef float T_T;
  static __device__ float f(float a, float b, float c) {
    float r;
    asm("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
  }
};

template <class OP, int CH>
__global__ void valu_kernel(typename OP::T_T *__restrict__ pool,
                            const typename OP::T_T *__restrict__ ain,
                            const typename OP::T_T *__restrict__ bin,
                            int iters, unsigned long long *__restrict__ cyc) {
  const int base = (blockIdx.x & 63) * 64 + threadIdx.x;
  typename OP::T_T acc[CH], x[CH], y[CH];
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    x[c] = ain[base + c * 4096];
    y[c] = bin[base + c * 4096];
    acc[c] = pool[base + c * 4096];
  }
  unsigned chk = 0;
#pragma unroll
  for (int c = 0; c < CH; ++c) chk ^= words_xor(x[c]) ^ words_xor(y[c]) ^ words_xor(acc[c]);
  if (chk == 0x9E3779B9u) ((unsigned *)pool)[base + 16384] = chk;
  unsigned long long t0 = clock64();
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int c = 0; c < CH; ++c) acc[c] = OP::f(acc[c], x[c], y[c]);
  }
  unsigned long long t1 = clock64();
  cyc[blockIdx.x] = t1 - t0;
#pragma unroll
  for (int c = 0; c < CH; ++c) pool[base + c * 4096] = acc[c];
}

// ---------------------------------------------------------------------------
// Mixed: CHM int8 32x32x8 MFMAs then CHV VALU links in the same wavefronts,
// independent registers. VM: 0 udot8 (int4) 1 udot4 (int8) 2 add_u32
//          3 mul_lo_u32  4 fma_f32  5 perm_b32
// ---------------------------------------------------------------------------
template <int CHM, int CHV, int VM>
__global__ void mixed_kernel(v16i *__restrict__ pool,
                             const unsigned *__restrict__ ain,
                             const unsigned *__restrict__ bin, int iters,
                             unsigned long long *__restrict__ cyc) {
  const int base = (blockIdx.x & 63) * 64 + threadIdx.x;
  int a = (int)ain[base], b = (int)bin[base];
  v16i acc[CHM];
  unsigned ua[CHV], ux[CHV], uy[CHV];
  float fa[CHV], fx[CHV], fy[CHV];
#pragma unroll
  for (int c = 0; c < CHM; ++c) acc[c] = pool[base + c * 4096];
#pragma unroll
  for (int c = 0; c < CHV; ++c) {
    ux[c] = ain[base + c * 4096 + 128];
    uy[c] = bin[base + c * 4096 + 128];
    ua[c] = ain[base + c * 4096 + 256];
    fx[c] = __uint_as_float(ux[c]);
    fy[c] = __uint_as_float(uy[c]);
    fa[c] = __uint_as_float(ua[c]);
  }
  unsigned chk = (unsigned)a ^ (unsigned)b;
#pragma unroll
  for (int c = 0; c < CHM; ++c) chk ^= words_xor(acc[c]);
#pragma unroll
  for (int c = 0; c < CHV; ++c) chk ^= ux[c] ^ uy[c] ^ ua[c];
  if (chk == 0x9E3779B9u) ((unsigned *)pool)[base + 16384] = chk;
  unsigned long long t0 = clock64();
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int c = 0; c < CHM; ++c)
      acc[c] = __builtin_amdgcn_mfma_i32_32x32x8i8(a, b, acc[c], 0, 0, 0);
#pragma unroll
    for (int c = 0; c < CHV; ++c) {
      if (VM == 0) ua[c] = __builtin_amdgcn_udot8(ua[c], ux[c], ua[c], false);
      if (VM == 1) ua[c] = __builtin_amdgcn_udot4(ua[c], ux[c], ua[c], false);
      if (VM == 2) ua[c] = ua[c] + ux[c];
      if (VM == 3) ua[c] = ua[c] * ux[c];
      if (VM == 4) fa[c] = __builtin_fmaf(fa[c], fx[c], fy[c]);
      if (VM == 5) ua[c] = __builtin_amdgcn_perm(ua[c], ux[c], uy[c]);
    }
  }
  unsigned long long t1 = clock64();
  cyc[blockIdx.x] = t1 - t0;
#pragma unroll
  for (int c = 0; c < CHM; ++c) pool[base + c * 4096] = acc[c];
  // keep VALU chains live
  v16i s = acc[0];
#pragma unroll
  for (int c = 0; c < CHV; ++c) {
    if (VM == 4)
      s[c % 16] += __builtin_bit_cast(int, fa[c]);
    else
      s[c % 16] += (int)ua[c];
  }
  pool[base + 8 * 4096] = s;
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------
static int g_ncu;
static void *g_pool, *g_a, *g_b;
static unsigned long long *g_cyc;
static FILE *g_log;
static std::atomic<bool> g_stop{false};
static std::mutex g_mut;
struct Sample {
  double t;
  int sclk;
  double pwr;
  int tj, te;
};
static std::vector<Sample> g_samples;
static uint32_t g_dv = 0;

static void rsmi_sampler() {
  const uint32_t dv = g_dv;
  while (!g_stop.load()) {
    uint64_t pw = 0;
    rsmi_frequencies_t f{};
    int64_t tj = 0, te = 0;
    rsmi_dev_power_ave_get(dv, 0, &pw);
    rsmi_dev_gpu_clk_freq_get(dv, RSMI_CLK_TYPE_SYS, &f);
    rsmi_dev_temp_metric_get(dv, RSMI_TEMP_TYPE_JUNCTION, RSMI_TEMP_CURRENT, &tj);
    rsmi_dev_temp_metric_get(dv, RSMI_TEMP_TYPE_EDGE, RSMI_TEMP_CURRENT, &te);
    double now = std::chrono::duration<double>(
                     std::chrono::steady_clock::now().time_since_epoch())
                     .count();
    {
      std::lock_guard<std::mutex> lk(g_mut);
      g_samples.push_back({now, (int)(f.frequency[f.current] / 1000000),
                           pw / 1e6, (int)(tj / 1000), (int)(te / 1000)});
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
  }
}

struct Tele {
  int n = 0, sclk = -1, smin = -1, smax = -1, tj = -1, tj_end = -1, te = -1;
  double savg = -1, pwr = -1, pmax = -1;
  char clk[96] = "";  // top clock levels with their share of samples
};
static double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
static Tele tele(const std::vector<std::pair<double, double>> &wins) {
  std::vector<Sample> s;
  {
    std::lock_guard<std::mutex> lk(g_mut);
    for (auto &x : g_samples)
      for (auto &w : wins)
        if (x.t >= w.first && x.t <= w.second) {
          s.push_back(x);
          break;
        }
  }
  Tele r;
  if (s.empty()) return r;
  r.n = (int)s.size();
  std::vector<double> sc, pw;
  std::map<int, int> hist;
  double sum = 0;
  for (auto &x : s) {
    sc.push_back(x.sclk);
    pw.push_back(x.pwr);
    hist[x.sclk]++;
    sum += x.sclk;
    r.tj = std::max(r.tj, x.tj);
    r.te = std::max(r.te, x.te);
  }
  r.sclk = (int)median_of(sc);
  r.savg = sum / s.size();
  r.smin = (int)*std::min_element(sc.begin(), sc.end());
  r.smax = (int)*std::max_element(sc.begin(), sc.end());
  r.pwr = median_of(pw);
  r.pmax = *std::max_element(pw.begin(), pw.end());
  r.tj_end = s.back().tj;
  std::vector<std::pair<int, int>> h(hist.begin(), hist.end());
  std::sort(h.begin(), h.end(), [](auto &a, auto &b) { return a.second > b.second; });
  int off = 0;
  for (size_t i = 0; i < h.size() && i < 4; ++i) {
    off += snprintf(r.clk + off, sizeof(r.clk) - off, "%s%d:%d%%", i ? " " : "", h[i].first,
                    (100 * h[i].second + s.size() / 2) / s.size());
  }
  return r;
}

struct Result {
  double seconds;
  unsigned long long cycles;
  int iters, resident, vgpr, req;
  double macs, ops;
  Tele tel;
};

template <class K, class... Args>
Result measure(K kernel, int blocks, double macs_per_link, double ops_per_link,
               double run_seconds, int reps, Args... args) {
  hipFuncAttributes fa;
  hipFuncGetAttributes(&fa, (const void *)kernel);
  Result r{};
  r.req = blocks / g_ncu;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&r.resident,
                                                   (const void *)kernel, 64, 0) != hipSuccess)
    r.resident = -1;
  r.vgpr = fa.numRegs;
  hipEvent_t e0, e1;
  CHK(hipEventCreate(&e0));
  CHK(hipEventCreate(&e1));
  auto run = [&](int it, float *ms) {
    CHK(hipEventRecord(e0));
    kernel<<<dim3(blocks), dim3(64), 0, 0>>>(args..., it, g_cyc);
    CHK(hipEventRecord(e1));
    CHK(hipEventSynchronize(e1));
    CHK(hipEventElapsedTime(ms, e0, e1));
    CHK(hipGetLastError());
  };
  float ms1, ms2;
  run(1 << 16, &ms1);
  run(1 << 20, &ms2);
  double per_iter = (ms2 - ms1) / ((1 << 20) - (1 << 16)) / 1e3;
  per_iter = std::min(std::max(per_iter, 2e-11), 1e-3);  // guard: below one cycle, or noise
  r.iters = (int)std::min((double)INT32_MAX / 2, std::max(1024.0, run_seconds / per_iter));
  int warm = std::max(64, (int)(0.15 / per_iter));
  int idle_ms = (reps == 1 && run_seconds > 2.0) ? 4000 : 700;
  std::vector<double> secs;
  std::vector<unsigned long long> cycs;
  std::vector<std::pair<double, double>> wins;
  std::vector<unsigned long long> h(blocks);
  for (int rep = 0; rep < reps; ++rep) {
    std::this_thread::sleep_for(std::chrono::milliseconds(idle_ms));
    run(warm, &ms1);
    double t0 = std::chrono::duration<double>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count();
    run(r.iters, &ms1);
    double t1 = std::chrono::duration<double>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count();
    secs.push_back(ms1 / 1e3);
    wins.push_back({t0, t1});
    CHK(hipMemcpy(h.data(), g_cyc, blocks * sizeof(unsigned long long),
                  hipMemcpyDeviceToHost));
    cycs.push_back(*std::max_element(h.begin(), h.end()));
  }
  std::sort(secs.begin(), secs.end());
  std::sort(cycs.begin(), cycs.end());
  r.seconds = secs[secs.size() / 2];
  r.cycles = cycs[cycs.size() / 2];
  r.macs = (double)blocks * r.iters * macs_per_link;
  r.ops = (double)blocks * r.iters * ops_per_link;
  r.tel = tele(wins);
  hipEventDestroy(e0);
  hipEventDestroy(e1);
  return r;
}

static void header(const char *title) {
  printf("\n== %s ==\n", title);
  fprintf(g_log, "\n== %s ==\n", title);
  const char *cols =
      "%-24s %3s %4s %4s | %5s %5s %5s %5s | %5s %5s %3s %4s | %8s %8s %8s %7s %5s\n";
  printf(cols, "op", "ch", "req", "res", "sclk", "savg", "smin", "smax", "pwr", "pmax",
         "Tj", "Tend", "TOPS", "M/cy/CU", "i/cy/CU", "lat cy", "vgpr");
  fprintf(g_log, cols, "op", "ch", "req", "res", "sclk", "savg", "smin", "smax", "pwr",
          "pmax", "Tj", "Tend", "TOPS", "M/cy/CU", "i/cy/CU", "lat cy", "vgpr");
}
// sclk: median over the run; savg: mean (per-cycle rates use the mean);
// pwr: median / max package power (1 W sensor resolution); Tj: max junction;
// Tend: junction at run end. The log adds the clock-level share behind ';'.
static void row(const char *name, int ch, const Result &r) {
  double f = r.tel.savg > 0 ? r.tel.savg * 1e6 : 0.0;
  double tops = r.macs * 2.0 / r.seconds / 1e12;
  double mcyc = f > 0 ? r.macs / r.seconds / f / g_ncu : 0.0;
  double icy = f > 0 ? r.ops / r.seconds / f / g_ncu : 0.0;
  double lat = ch == 1 ? (double)r.cycles / r.iters : 0.0;
  const char *fmt =
      "%-24s %3d %4d %4d | %5d %5.0f %5d %5d | %5.1f %5.1f %3d %4d | %8.2f %8.1f "
      "%8.4f %7.1f %5d";
  printf(fmt, name, ch, r.req, r.resident, r.tel.sclk, r.tel.savg, r.tel.smin,
         r.tel.smax, r.tel.pwr, r.tel.pmax, r.tel.tj, r.tel.tj_end, tops, mcyc, icy,
         lat, r.vgpr);
  printf("\n");
  fprintf(g_log, fmt, name, ch, r.req, r.resident, r.tel.sclk, r.tel.savg, r.tel.smin,
          r.tel.smax, r.tel.pwr, r.tel.pmax, r.tel.tj, r.tel.tj_end, tops, mcyc, icy,
          lat, r.vgpr);
  fprintf(g_log, "  ;%s\n", r.tel.clk);
  fflush(g_log);
  fflush(stdout);
}

template <class OP>
void bench_mfma(const char *name, int ch, int waves) {
  int blocks = g_ncu * waves;
  typename OP::ACC_T *pool = (typename OP::ACC_T *)g_pool;
  const typename OP::A_T *a = (const typename OP::A_T *)g_a;
  const typename OP::B_T *b = (const typename OP::B_T *)g_b;
  Result r;
  if (ch == 1)
    r = measure(mfma_kernel<OP, 1>, blocks, OP::MACS, 1.0, 0.6, 3, pool, a, b);
  else if (ch == 2)
    r = measure(mfma_kernel<OP, 2>, blocks, 2.0 * OP::MACS, 2.0, 0.6, 3, pool, a, b);
  else if (ch == 4)
    r = measure(mfma_kernel<OP, 4>, blocks, 4.0 * OP::MACS, 4.0, 0.6, 3, pool, a, b);
  else
    r = measure(mfma_kernel<OP, 8>, blocks, 8.0 * OP::MACS, 8.0, 0.6, 3, pool, a, b);
  row(name, ch, r);
}
template <class OP>
void bench_valu(const char *name, int ch, int waves) {
  int blocks = g_ncu * waves;
  typename OP::T_T *pool = (typename OP::T_T *)g_pool;
  const typename OP::T_T *a = (const typename OP::T_T *)g_a;
  const typename OP::T_T *b = (const typename OP::T_T *)g_b;
  double macs = (double)ch * OP::MACS * 64, ops = (double)ch * OP::OPS;  // MACS is per lane
  Result r;
  if (ch == 1)
    r = measure(valu_kernel<OP, 1>, blocks, macs, ops, 0.6, 3, pool, a, b);
  else if (ch == 2)
    r = measure(valu_kernel<OP, 2>, blocks, macs, ops, 0.6, 3, pool, a, b);
  else if (ch == 4)
    r = measure(valu_kernel<OP, 4>, blocks, macs, ops, 0.6, 3, pool, a, b);
  else
    r = measure(valu_kernel<OP, 8>, blocks, macs, ops, 0.6, 3, pool, a, b);
  row(name, ch, r);
}
template <int CHM, int CHV, int VM>
void bench_mixed(const char *name, int waves, double secs = 0.6, int reps = 3) {
  int blocks = g_ncu * waves;
  Result r = measure(mixed_kernel<CHM, CHV, VM>, blocks,
                     CHM * (double)(16 * 64 * 8), CHM + (double)CHV, secs, reps,
                     (v16i *)g_pool, (const unsigned *)g_a, (const unsigned *)g_b);
  row(name, CHM, r);
}

// Sustained: one 5 s run per op, 40 waves/CU requested.
template <class OP>
void sustain_mfma(const char *name, int ch) {
  int blocks = g_ncu * 40;
  typename OP::ACC_T *pool = (typename OP::ACC_T *)g_pool;
  const typename OP::A_T *a = (const typename OP::A_T *)g_a;
  const typename OP::B_T *b = (const typename OP::B_T *)g_b;
  Result r;
  if (ch == 2)
    r = measure(mfma_kernel<OP, 2>, blocks, 2.0 * OP::MACS, 2.0, 5.0, 1, pool, a, b);
  else
    r = measure(mfma_kernel<OP, 4>, blocks, 4.0 * OP::MACS, 4.0, 5.0, 1, pool, a, b);
  row(name, ch, r);
}
template <class OP>
void sustain_valu(const char *name) {
  int blocks = g_ncu * 40;
  typename OP::T_T *pool = (typename OP::T_T *)g_pool;
  const typename OP::T_T *a = (const typename OP::T_T *)g_a;
  const typename OP::T_T *b = (const typename OP::T_T *)g_b;
  Result r = measure(valu_kernel<OP, 4>, blocks, 4.0 * OP::MACS * 64, 4.0 * OP::OPS,
                     5.0, 1, pool, a, b);
  row(name, 4, r);
}

int main(int argc, char **argv) {
  // 0 all, 1 mfma, 2 valu, 3 mixed, 4 sustained, 5 chain-step vs occupancy
  int mode = argc > 1 ? atoi(argv[1]) : 0;
  int gpu_index = 0;
  {
    const char *vis = getenv("ROCR_VISIBLE_DEVICES");
    if (!vis || strchr(vis, ',')) vis = getenv("HIP_VISIBLE_DEVICES");
    if (vis && vis[0] >= '0' && vis[0] <= '9' && !strchr(vis, ',')) gpu_index = vis[0] - '0';
  }
  char path[512];
  snprintf(path, sizeof path, "bench_gpu%d.log", gpu_index);
  g_log = fopen(path, "a");
  CHK(hipSetDevice(0));
  hipDeviceProp_t p;
  CHK(hipGetDeviceProperties(&p, 0));
  g_ncu = p.multiProcessorCount;
  int rv;
  hipRuntimeGetVersion(&rv);
  time_t now = time(nullptr);
  char ts[64];
  strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&now));
  char host[128] = "?";
  gethostname(host, sizeof host);
  char bus[64] = "?";
  hipDeviceGetPCIBusId(bus, sizeof bus, 0);

  // telemetry: match the HIP device to its rocm_smi index by PCI bus
  bool tel = rsmi_init(0) == RSMI_STATUS_SUCCESS;
  uint32_t ndev = 0;
  if (tel) rsmi_num_monitor_devices(&ndev);
  unsigned hip_bus = (unsigned)strtoul(bus + 5, nullptr, 16);
  g_dv = (uint32_t)gpu_index;
  uint64_t bdf = 0, cap = 0, capdef = 0, capmax = 0, capmin = 0, pw = 0;
  uint16_t id = 0;
  char vb[64] = {0}, sn[64] = {0}, ver[64] = {0};
  rsmi_frequencies_t f{}, m{};
  int64_t tj = 0, te = 0, tm = 0;
  if (tel) {
    for (uint32_t i = 0; i < ndev; ++i) {
      uint64_t b = 0;
      if (rsmi_dev_pci_id_get(i, &b) == RSMI_STATUS_SUCCESS &&
          ((b >> 8) & 0xFF) == hip_bus) {
        g_dv = i;
        break;
      }
    }
    rsmi_version_str_get(RSMI_SW_COMP_DRIVER, ver, sizeof ver);
    rsmi_dev_pci_id_get(g_dv, &bdf);
    rsmi_dev_id_get(g_dv, &id);
    rsmi_dev_power_cap_get(g_dv, 0, &cap);
    rsmi_dev_power_cap_default_get(g_dv, &capdef);
    rsmi_dev_power_cap_range_get(g_dv, 0, &capmax, &capmin);
    rsmi_dev_vbios_version_get(g_dv, vb, sizeof vb);
    rsmi_dev_serial_number_get(g_dv, sn, sizeof sn);
    rsmi_dev_gpu_clk_freq_get(g_dv, RSMI_CLK_TYPE_SYS, &f);
    rsmi_dev_gpu_clk_freq_get(g_dv, RSMI_CLK_TYPE_MEM, &m);
    rsmi_dev_power_ave_get(g_dv, 0, &pw);
    rsmi_dev_temp_metric_get(g_dv, RSMI_TEMP_TYPE_JUNCTION, RSMI_TEMP_CURRENT, &tj);
    rsmi_dev_temp_metric_get(g_dv, RSMI_TEMP_TYPE_EDGE, RSMI_TEMP_CURRENT, &te);
    rsmi_dev_temp_metric_get(g_dv, RSMI_TEMP_TYPE_MEMORY, RSMI_TEMP_CURRENT, &tm);
  }
  auto both = [&](const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    va_start(ap, fmt);
    vfprintf(g_log, fmt, ap);
    va_end(ap);
  };
  both("gfx908 raw MFMA/VALU bench  %s  host %s  GPU %d  mode %d\n", ts, host, gpu_index, mode);
  both("%s  PCI %s  device id 0x%x  vbios %s  serial %s\n", p.name, bus, id, tel ? vb : "n/a", tel && sn[0] ? sn : "n/a");
  both("CUs %d  max clock %d MHz  wavefronts/CU max %d  HIP runtime %d  rocm_smi %s  telemetry %s\n",
       p.multiProcessorCount, p.clockRate / 1000, p.maxThreadsPerMultiProcessor / 64, rv,
       tel && ver[0] ? ver : "n/a", tel ? "on" : "off");
  if (tel) {
    both("power cap: current %.1f W  default %.1f W  range [%.1f, %.1f] W\n", cap / 1e6, capdef / 1e6, capmin / 1e6, capmax / 1e6);
    both("sclk levels (%u):", f.num_supported);
    for (uint32_t i = 0; i < f.num_supported && i < 16; ++i) both(" %llu", (unsigned long long)(f.frequency[i] / 1000000));
    both("\n");
    both("mclk current %llu MHz  levels:", (unsigned long long)(m.frequency[m.current] / 1000000));
    for (uint32_t i = 0; i < m.num_supported && i < 8; ++i) both(" %llu", (unsigned long long)(m.frequency[i] / 1000000));
    both("\n");
    both("idle at start: sclk %llu MHz  power %.1f W  temp edge %ld C  junction %ld C  HBM %ld C\n",
         (unsigned long long)(f.frequency[f.current] / 1000000), pw / 1e6, te / 1000, tj / 1000, tm / 1000);
  }
  fflush(g_log);
  const size_t pool = (size_t)1 << 26;  // 64 MiB each
  std::vector<unsigned char> pa(pool), pb(pool);
  uint64_t s = 0x9E3779B97F4A7C15ull;
  for (size_t i = 0; i < pool; ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    pa[i] = (unsigned char)(s >> 11);
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    pb[i] = (unsigned char)(s >> 23);
  }
  CHK(hipMalloc(&g_a, pool));
  CHK(hipMalloc(&g_b, pool));
  CHK(hipMalloc(&g_pool, pool));
  CHK(hipMemcpy(g_a, pa.data(), pool, hipMemcpyHostToDevice));
  CHK(hipMemcpy(g_b, pb.data(), pool, hipMemcpyHostToDevice));
  CHK(hipMemset(g_pool, 0, pool));
  CHK(hipMalloc((void **)&g_cyc, 1 << 20));
  std::thread samp;
  if (tel) {
    samp = std::thread(rsmi_sampler);
    std::this_thread::sleep_for(std::chrono::seconds(2));
  }

  const int CHS[] = {1, 2, 4, 8};
  const int W[] = {1, 2, 4, 8, 40};
  if (mode == 0 || mode == 1) {
    header("MFMA shapes: dependent latency (ch=1) and throughput (ch up to 64 accumulators/lane; 40 waves/CU requested)");
#define BM(OP, N)                                    \
  for (int ch : CHS)                                 \
    if (ch * OP::ACC_ELEMS <= 64) bench_mfma<OP>(N, ch, 40);
    BM(I8_32x32x8, "mfma_i8_32x32x8")
    BM(I8_16x16x16, "mfma_i8_16x16x16")
    BM(I8_4x4x4, "mfma_i8_4x4x4")
    BM(I8_32x32x4, "mfma_i8_32x32x4")
    BM(I8_16x16x4, "mfma_i8_16x16x4")
    BM(F16_32x32x8, "mfma_f16_32x32x8")
    BM(F16_16x16x16, "mfma_f16_16x16x16")
    BM(F16_32x32x4, "mfma_f16_32x32x4")
    BM(F16_16x16x4, "mfma_f16_16x16x4")
    BM(BF16_32x32x2, "mfma_bf16_32x32x2")
    BM(BF16_16x16x2, "mfma_bf16_16x16x2")
    BM(BF16_16x16x8, "mfma_bf16_16x16x8")
    BM(BF16_32x32x4, "mfma_bf16_32x32x4")
    BM(F32_32x32x1, "mfma_f32_32x32x1")
    BM(F32_16x16x4, "mfma_f32_16x16x4")
    header("MFMA vs wavefronts per CU (ch=4)");
    for (int w : W) {
      char n[64];
      snprintf(n, sizeof n, "i8_32x32x8 w%d", w);
      bench_mfma<I8_32x32x8>(n, 4, w);
      snprintf(n, sizeof n, "i8_16x16x16 w%d", w);
      bench_mfma<I8_16x16x16>(n, 4, w);
      snprintf(n, sizeof n, "f16_32x32x8 w%d", w);
      bench_mfma<F16_32x32x8>(n, 4, w);
      snprintf(n, sizeof n, "bf16_32x32x2 w%d", w);
      bench_mfma<BF16_32x32x2>(n, 2, w);
      snprintf(n, sizeof n, "i8_32x32x4 w%d", w);
      bench_mfma<I8_32x32x4>(n, 2, w);
      snprintf(n, sizeof n, "f32_32x32x1 w%d", w);
      bench_mfma<F32_32x32x1>(n, 2, w);
    }
  }
  if (mode == 0 || mode == 2) {
    header("VALU: dependent latency (ch=1) and throughput (ch=4; 40 waves/CU requested)");
#define BV(OP, N) \
  bench_valu<OP>(N, 1, 40); \
  bench_valu<OP>(N, 4, 40);
    BV(add_u32, "v_add_u32")
    BV(add3_u32, "v_add3_u32")
    BV(mov_b32, "v_mov_b32")
    BV(not_b32, "v_not_b32")
    BV(bfrev_b32, "v_bfrev_b32")
    BV(bcnt_u32, "v_bcnt_u32_b32")
    BV(ffbl_u32, "v_ffbl_b32")
    BV(sub_u32, "v_sub_u32")
    BV(and_b32, "v_and_b32")
    BV(or_b32, "v_or_b32")
    BV(xor_b32, "v_xor_b32")
    BV(lshr_u32, "v_lshrrev_u32")
    BV(ashr_i32, "v_ashrrev_i32")
    BV(shl_u32, "v_lshlrev_u32")
    BV(lshl_add_u32, "v_lshl_add_u32")
    BV(mul_lo_u32, "v_mul_lo_u32")
    BV(mul_hi_u32, "v_mul_hi_u32")
    BV(mad_u24, "v_mad_u32_u24")
    BV(mad_i24, "v_mad_i32_i24")
    BV(min_u32, "v_min_u32")
    BV(min3_u32, "v_min3_u32")
    BV(max_u32, "v_max_u32")
    BV(cmp_sel_u32, "v_cmp+v_cndmask")
    BV(ubfe_u32, "v_bfe_u32")
    BV(sbfe_i32, "v_sbfe_i32")
    BV(perm_b32, "v_perm_b32")
    BV(alignbit_b32, "v_alignbit_b32")
    BV(lerp_u8, "v_lerp_u8")
    BV(mbcnt_lo, "v_mbcnt_lo")
    BV(mad_u64_u32, "v_mad_u64_u32")
    BV(add_f32, "v_add_f32")
    BV(mul_f32, "v_mul_f32")
    BV(fma_f32, "v_fma_f32")
    BV(med3_f32, "v_med3_f32")
    BV(div_f32, "f32 div (11 instr)")
    BV(floor_add_f32, "floor+add_f32")
    BV(bf16_rt_add_f32, "add+bf16 round (7)")
    BV(pk_add_f16, "v_pk_add_f16")
    BV(pk_mul_f16, "v_pk_mul_f16")
    BV(pk_fma_f16, "v_pk_fma_f16")
    BV(rcp_f32, "v_rcp_f32")
    BV(rsq_f32, "v_rsq_f32")
    BV(sqrt_f32, "v_sqrt_f32")
    BV(exp_f32, "v_exp_f32")
    BV(log_f32, "v_log_f32")
    BV(cvt_f32_f16, "v_cvt_f32_f16")
    BV(cvt_pair_i32_f32, "cvt i32>f32>i32")
    BV(cvt_pk_f16_f32, "v_cvt_pkrtz_f16_f32")
    BV(udot2_i16, "v_dot2_u32_u16 i16")
    BV(sdot2_i16, "v_dot2_i32_i16 i16")
    BV(udot4_u8, "v_dot4_u32_u8 i8")
    BV(sdot4_i8, "v_dot4_i32_i8 i8")
    BV(udot8_i4, "v_dot8_u32_u4 i4")
    BV(sdot8_i4, "v_dot8_i32_i4 i4")
    BV(i4mask_udot4, "mask+v_dot4 i4")
    header("VALU vs wavefronts per CU (ch=4)");
    for (int w : W) {
      char n[64];
      snprintf(n, sizeof n, "v_add_u32 w%d", w);
      bench_valu<add_u32>(n, 4, w);
      snprintf(n, sizeof n, "v_mul_lo_u32 w%d", w);
      bench_valu<mul_lo_u32>(n, 4, w);
      snprintf(n, sizeof n, "v_fma_f32 w%d", w);
      bench_valu<fma_f32>(n, 4, w);
      snprintf(n, sizeof n, "v_dot4_u32_u8 w%d", w);
      bench_valu<udot4_u8>(n, 4, w);
      snprintf(n, sizeof n, "v_dot8_u32_u4 w%d", w);
      bench_valu<udot8_i4>(n, 4, w);
    }
  }
  if (mode == 0 || mode == 3) {
    header("Mixed: int8 MFMA 32x32x8 + VALU in the same wavefronts (40 waves/CU). TOPS and M/cy/CU count the MFMA only; i/cy/CU = MFMA + VALU instructions");
    char n[96];
#define BMIX(CHM, CHV, VM, TAG)                                                 \
  snprintf(n, sizeof n, "i8mfma x%d + %s x%d", CHM, TAG, CHV);                 \
  bench_mixed<CHM, CHV, VM>(n, 40);
    BMIX(2, 4, 0, "v_dot8 i4")
    BMIX(2, 8, 0, "v_dot8 i4")
    BMIX(2, 16, 0, "v_dot8 i4")
    BMIX(2, 4, 1, "v_dot4 i8")
    BMIX(2, 8, 1, "v_dot4 i8")
    BMIX(2, 16, 1, "v_dot4 i8")
    BMIX(2, 8, 2, "v_add")
    BMIX(2, 16, 2, "v_add")
    BMIX(2, 8, 3, "v_mul_lo")
    BMIX(2, 16, 3, "v_mul_lo")
    BMIX(2, 8, 4, "v_fma_f32")
    BMIX(2, 16, 4, "v_fma_f32")
    BMIX(2, 8, 5, "v_perm")
    BMIX(2, 16, 5, "v_perm")
    BMIX(4, 4, 0, "v_dot8 i4")
    BMIX(4, 8, 0, "v_dot8 i4")
    BMIX(4, 16, 0, "v_dot8 i4")
    BMIX(4, 4, 1, "v_dot4 i8")
    BMIX(4, 8, 1, "v_dot4 i8")
    BMIX(4, 16, 1, "v_dot4 i8")
    BMIX(4, 8, 2, "v_add")
    BMIX(4, 16, 2, "v_add")
    BMIX(4, 8, 3, "v_mul_lo")
    BMIX(4, 16, 3, "v_mul_lo")
    BMIX(4, 8, 4, "v_fma_f32")
    BMIX(4, 16, 4, "v_fma_f32")
    BMIX(4, 8, 5, "v_perm")
    BMIX(4, 16, 5, "v_perm")
  }
  if (mode == 0 || mode == 5) {
    header("Dependent chain step time vs wavefronts per CU (ch=1). w=1: the wave is alone on its CU, so lat cy is the instruction's own latency. Higher w: the stalled wave waits its turn behind the others");
#define BL(OP, N) \
  for (int w : {1, 2, 4, 8}) { \
    char n[64]; \
    snprintf(n, sizeof n, "%s w%d", N, w); \
    bench_mfma<OP>(n, 1, w); \
  }
    BL(I8_32x32x8, "i8_32x32x8")
    BL(I8_16x16x16, "i8_16x16x16")
    BL(I8_4x4x4, "i8_4x4x4")
    BL(I8_32x32x4, "i8_32x32x4")
    BL(I8_16x16x4, "i8_16x16x4")
    BL(F16_32x32x8, "f16_32x32x8")
    BL(F16_16x16x16, "f16_16x16x16")
    BL(F16_32x32x4, "f16_32x32x4")
    BL(F16_16x16x4, "f16_16x16x4")
    BL(BF16_32x32x2, "bf16_32x32x2")
    BL(BF16_16x16x2, "bf16_16x16x2")
    BL(BF16_16x16x8, "bf16_16x16x8")
    BL(BF16_32x32x4, "bf16_32x32x4")
    BL(F32_32x32x1, "f32_32x32x1")
    BL(F32_16x16x4, "f32_16x16x4")
#define BVL(OP, N) \
  for (int w : {1, 8}) { \
    char n[64]; \
    snprintf(n, sizeof n, "%s w%d", N, w); \
    bench_valu<OP>(n, 1, w); \
  }
    BVL(add_u32, "v_add_u32")
    BVL(add3_u32, "v_add3_u32")
    BVL(mov_b32, "v_mov_b32")
    BVL(not_b32, "v_not_b32")
    BVL(xor_b32, "v_xor_b32")
    BVL(lshr_u32, "v_lshrrev_u32")
    BVL(shl_u32, "v_lshlrev_u32")
    BVL(mul_lo_u32, "v_mul_lo_u32")
    BVL(mul_hi_u32, "v_mul_hi_u32")
    BVL(mad_u24, "v_mad_u32_u24")
    BVL(mad_u64_u32, "v_mad_u64_u32")
    BVL(cmp_sel_u32, "v_cmp+v_cndmask")
    BVL(perm_b32, "v_perm_b32")
    BVL(ubfe_u32, "v_bfe_u32")
    BVL(add_f32, "v_add_f32")
    BVL(mul_f32, "v_mul_f32")
    BVL(fma_f32, "v_fma_f32")
    BVL(div_f32, "f32 div (11 instr)")
    BVL(bf16_rt_add_f32, "add+bf16 round (7)")
    BVL(pk_fma_f16, "v_pk_fma_f16")
    BVL(rcp_f32, "v_rcp_f32")
    BVL(sqrt_f32, "v_sqrt_f32")
    BVL(exp_f32, "v_exp_f32")
    BVL(log_f32, "v_log_f32")
    BVL(cvt_pair_i32_f32, "cvt i32>f32>i32")
    BVL(udot2_i16, "v_dot2_u32_u16 i16")
    BVL(udot4_u8, "v_dot4_u32_u8 i8")
    BVL(udot8_i4, "v_dot8_u32_u4 i4")
    BVL(i4mask_udot4, "mask+v_dot4 i4")
  }
  if (mode == 0 || mode == 4) {
    header("Sustained: one 5 s run per op (40 waves/CU requested; 4 s idle before each)");
    sustain_mfma<I8_32x32x8>("sust i8_32x32x8", 4);
    sustain_mfma<I8_16x16x16>("sust i8_16x16x16", 4);
    sustain_mfma<F16_32x32x8>("sust f16_32x32x8", 4);
    sustain_mfma<BF16_32x32x2>("sust bf16_32x32x2", 2);
    sustain_mfma<F32_32x32x1>("sust f32_32x32x1", 2);
    sustain_valu<fma_f32>("sust v_fma_f32 x4");
    sustain_valu<udot8_i4>("sust v_dot8 i4 x4");
    bench_mixed<4, 16, 0>("sust i8mfma x4 + v_dot8 x16", 40, 5.0, 1);
    bench_mixed<4, 16, 4>("sust i8mfma x4 + v_fma x16", 40, 5.0, 1);
  }
  g_stop = true;
  if (samp.joinable()) samp.join();
  if (tel) rsmi_shut_down();
  fclose(g_log);
  printf("\nlog: %s\n", path);
  return 0;
}
