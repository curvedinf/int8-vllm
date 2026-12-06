// gfx908 (MI100) dual-pipe sweep: MFMA shapes x dtypes x VALU ops x issue ratios.
// Each (mfma shape, valu op, n_mfma, n_valu) combination is its own kernel; every
// iteration issues n_mfma independent MFMA accumulations and n_valu independent
// VALU chains, and every accumulator is stored so nothing is eliminated.
// Build: hipcc --offload-arch=gfx908 -O3 -o pipe_sweep pipe_sweep.cpp
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using v2i = int32_t __attribute__((ext_vector_type(2)));
using v4i = int32_t __attribute__((ext_vector_type(4)));
using v4f = float __attribute__((ext_vector_type(4)));
using v16f = float __attribute__((ext_vector_type(16)));
using v16i = int32_t __attribute__((ext_vector_type(16)));
using h4 = _Float16 __attribute__((ext_vector_type(4)));
template <typename T, typename U>
__device__ __forceinline__ T BITCAST(U v) { return __builtin_bit_cast(T, v); }

#define CHK(x)                                                                  \
    do {                                                                        \
        hipError_t _err = (x);                                                  \
        if (_err != hipSuccess) {                                               \
            printf("HIP error %s at %d\n", hipGetErrorString(_err), __LINE__);  \
            return 1;                                                           \
        }                                                                       \
    } while (0)

// ---- VALU instructions (asm keeps them from being folded away) --------------
__device__ __forceinline__ float v_fma_f32(float a, float b, float c) {
    float d; asm volatile("v_fma_f32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c)); return d;
}
__device__ __forceinline__ int32_t v_pk_fma_f16(int32_t a, int32_t b, int32_t c) {
    int32_t d; asm volatile("v_pk_fma_f16 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c)); return d;
}
__device__ __forceinline__ float v_dot2_f32_f16(int32_t a, int32_t b, float c) {
    float d; asm volatile("v_dot2_f32_f16 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c)); return d;
}
__device__ __forceinline__ int32_t v_dot4_i32_i8(int32_t a, int32_t b, int32_t c) {
    int32_t d; asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c)); return d;
}
__device__ __forceinline__ int32_t v_dot8_u32_u4(int32_t a, int32_t b, int32_t c) {
    int32_t d; asm volatile("v_dot8_u32_u4 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c)); return d;
}

// ---- MFMA shapes -------------------------------------------------------------
// M0 f16 32x32x8 (8192 MACs) | M1 f16 16x16x16 (4096) | M2 i8 32x32x8 (8192)
// M3 i8 16x16x16 (4096)        | M4 f16 4x4x4 (64)     | M5 i8 4x4x4 (64)
template <int M> struct Acc;
template <> struct Acc<0> { using T = v16f; static constexpr int MACS = 8192; };
template <> struct Acc<1> { using T = v4f;  static constexpr int MACS = 4096; };
template <> struct Acc<2> { using T = v16i; static constexpr int MACS = 8192; };
template <> struct Acc<3> { using T = v4i;  static constexpr int MACS = 4096; };
template <> struct Acc<4> { using T = v4f;  static constexpr int MACS = 64; };
template <> struct Acc<5> { using T = v4i;  static constexpr int MACS = 64; };

template <int M>
__device__ __forceinline__ typename Acc<M>::T mfma(typename Acc<M>::T c, v2i a, v2i b);

#define MFMA_F16(M, BUILTIN)                                                            \
    template <> __device__ __forceinline__ typename Acc<M>::T mfma<M>(                  \
        typename Acc<M>::T c, v2i a, v2i b) {                                           \
        return BUILTIN(BITCAST<h4>(a), BITCAST<h4>(b), c, 0, 0, 0);                     \
    }
#define MFMA_I8(M, BUILTIN)                                                             \
    template <> __device__ __forceinline__ typename Acc<M>::T mfma<M>(                  \
        typename Acc<M>::T c, v2i a, v2i b) {                                           \
        return BUILTIN(a.x, b.x, c, 0, 0, 0);                                           \
    }
MFMA_F16(0, __builtin_amdgcn_mfma_f32_32x32x8f16)
MFMA_F16(1, __builtin_amdgcn_mfma_f32_16x16x16f16)
MFMA_F16(4, __builtin_amdgcn_mfma_f32_4x4x4f16)
MFMA_I8(2, __builtin_amdgcn_mfma_i32_32x32x8i8)
MFMA_I8(3, __builtin_amdgcn_mfma_i32_16x16x16i8)
MFMA_I8(5, __builtin_amdgcn_mfma_i32_4x4x4i8)

// VALU op tags: V0 none | V1 f32 fma (64 MACs/instr/wave) | V2 pk f16 fma (128)
//               V3 dot2 f32 f16 (128) | V4 dot4 i32 i8 (256) | V5 dot8 u32 u4 (512)
template <int V> struct Valu;
template <> struct Valu<0> { using T = float;   static constexpr int MACS = 0; };
template <> struct Valu<1> { using T = float;   static constexpr int MACS = 64; };
template <> struct Valu<2> { using T = int32_t; static constexpr int MACS = 128; };
template <> struct Valu<3> { using T = float;   static constexpr int MACS = 128; };
template <> struct Valu<4> { using T = int32_t; static constexpr int MACS = 256; };
template <> struct Valu<5> { using T = int32_t; static constexpr int MACS = 512; };

template <int V>
__device__ __forceinline__ typename Valu<V>::T valu(typename Valu<V>::T c, int32_t s, int32_t t) {
    if constexpr (V == 1) return v_fma_f32(c, 1.0001f, 0.9999f);
    else if constexpr (V == 2) return v_pk_fma_f16(c, s, t);
    else if constexpr (V == 3) return v_dot2_f32_f16(s, t, c);
    else if constexpr (V == 4) return v_dot4_i32_i8(c, s, t);
    else if constexpr (V == 5) return v_dot8_u32_u4(c, s, t);
    else return c;
}

template <int M, int V, int NM, int NV>
__global__ void combo(float* out, int iters, uint32_t seed) {
    uint32_t x = seed * (threadIdx.x * 2654435761u + 1) | 1;
    v2i a{(int32_t)(x | 0x00010001), (int32_t)((x >> 3) | 0x01000100)},
        b{(int32_t)((x >> 5) | 0x01010001), (int32_t)((x >> 7) | 0x10000001)};
    int32_t s = (int32_t)(x >> 9) | 0x01010101, t = (int32_t)(x >> 11) | 0x11111111;
    typename Acc<M>::T C[NM > 0 ? NM : 1];
    typename Valu<V>::T F[NV > 0 ? NV : 1];
#pragma unroll
    for (int j = 0; j < NM; ++j) C[j] = {};
#pragma unroll
    for (int j = 0; j < NV; ++j) F[j] = static_cast<typename Valu<V>::T>(x >> (j + 1)) + 1;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < NM; ++j) C[j] = mfma<M>(C[j], (j & 1) ? b : a, (j & 1) ? a : b);
#pragma unroll
        for (int j = 0; j < NV; ++j) F[j] = valu<V>(F[j], s, t + j);
    }
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < NM; ++j) acc += BITCAST<int32_t>(float(C[j][0])) * 1e-30f;
#pragma unroll
    for (int j = 0; j < NV; ++j) acc += BITCAST<int32_t>(float(F[j])) * 1e-30f;
    out[blockIdx.x * 256u + threadIdx.x] = acc;
}

static double read_sensor(const char* name) {
    for (int c = 0; c < 8; ++c) {
        for (int h = 0; h < 4; ++h) {
            char path[192];
            snprintf(path, sizeof path, "/sys/class/drm/card%d/device/hwmon/hwmon%d/%s", c, h, name);
            FILE* f = fopen(path, "r");
            if (!f) continue;
            double v = 0;
            int ok = fscanf(f, "%lf", &v);
            fclose(f);
            if (ok == 1 && v > 0) return v;
        }
    }
    return 0;
}

struct Result { std::string name; double ms, mhz, watt, macs_m, macs_v; };

template <int M, int V, int NM, int NV>
int launch(float* out, int iters) {
    combo<M, V, NM, NV><<<480, 256>>>(out, iters, 11u + M * 7 + V * 3 + NM);
    CHK(hipGetLastError());
    return 0;
}

template <int M, int V, int NM, int NV>
int measure(float* out, std::vector<Result>& rows) {
    const double waves = 480.0 * 256 / 64;
    const double per_iter = NM * Acc<M>::MACS + NV * Valu<V>::MACS;
    int iters = per_iter > 0 ? (int)(3.0e11 / (waves * per_iter)) : 1000;
    iters = std::max(2000, std::min(iters, 200000));
    launch<M, V, NM, NV>(out, 2000);
    CHK(hipDeviceSynchronize());
    hipEvent_t s, e;
    CHK(hipEventCreate(&s));
    CHK(hipEventCreate(&e));
    CHK(hipEventRecord(s));
    launch<M, V, NM, NV>(out, iters);
    CHK(hipEventRecord(e));
    double mhz = 0, watt = 0;
    int n = 0;
    while (hipEventQuery(e) == hipErrorNotReady) {
        double f = read_sensor("freq1_input");
        if (f > 0) { mhz += f / 1e6; watt += read_sensor("power1_average") / 1e6; ++n; }
    }
    CHK(hipGetLastError());
    float ms = 0;
    CHK(hipEventElapsedTime(&ms, s, e));
    if (n) { mhz /= n; watt /= n; }
    char buf[96];
    snprintf(buf, sizeof buf, "M%d V%d  %d:%d", M, V, NM, NV);
    rows.push_back({buf, ms, mhz, watt, waves * NM * Acc<M>::MACS * iters, waves * NV * Valu<V>::MACS * iters});
    CHK(hipEventDestroy(s));
    CHK(hipEventDestroy(e));
    return 0;
}

static const char* MNAME[6] = {"f16 32x32x8", "f16 16x16x16", "i8 32x32x8", "i8 16x16x16", "f16 4x4x4", "i8 4x4x4"};
static const char* VNAME[6] = {"-", "f32 fma", "pk f16 fma", "dot2 f32 f16", "dot4 i32 i8", "dot8 u32 u4"};

int main() {
    float* out;
    CHK(hipMalloc(&out, 480u * 4096u));
    std::vector<Result> rows;
    // singles
    measure<0, 0, 2, 0>(out, rows); measure<1, 0, 4, 0>(out, rows); measure<2, 0, 2, 0>(out, rows);
    measure<3, 0, 4, 0>(out, rows); measure<4, 0, 8, 0>(out, rows); measure<5, 0, 8, 0>(out, rows);
    measure<0, 1, 0, 8>(out, rows); measure<0, 2, 0, 8>(out, rows); measure<0, 3, 0, 8>(out, rows);
    measure<0, 4, 0, 8>(out, rows); measure<0, 5, 0, 8>(out, rows);
    // dual: each applicable (mfma shape, valu op) pair at three issue ratios
    for (int M = 0; M < 6; ++M)
        for (int V = 1; V < 6; ++V) {
                switch (M * 6 + V) {
                    case 1: measure<0, 1, 1, 8>(out, rows); measure<0, 1, 2, 4>(out, rows); measure<0, 1, 4, 2>(out, rows); break;
                    case 2: measure<0, 2, 1, 8>(out, rows); measure<0, 2, 2, 4>(out, rows); measure<0, 2, 4, 2>(out, rows); break;
                    case 3: measure<0, 3, 1, 8>(out, rows); measure<0, 3, 2, 4>(out, rows); measure<0, 3, 4, 2>(out, rows); break;
                    case 4: measure<0, 4, 1, 8>(out, rows); measure<0, 4, 2, 4>(out, rows); measure<0, 4, 4, 2>(out, rows); break;
                    case 5: measure<0, 5, 1, 8>(out, rows); measure<0, 5, 2, 4>(out, rows); measure<0, 5, 4, 2>(out, rows); break;
                    case 7: measure<1, 1, 2, 8>(out, rows); measure<1, 1, 4, 4>(out, rows); measure<1, 1, 8, 2>(out, rows); break;
                    case 8: measure<1, 2, 2, 8>(out, rows); measure<1, 2, 4, 4>(out, rows); measure<1, 2, 8, 2>(out, rows); break;
                    case 9: measure<1, 3, 2, 8>(out, rows); measure<1, 3, 4, 4>(out, rows); measure<1, 3, 8, 2>(out, rows); break;
                    case 10: measure<1, 4, 2, 8>(out, rows); measure<1, 4, 4, 4>(out, rows); measure<1, 4, 8, 2>(out, rows); break;
                    case 11: measure<1, 5, 2, 8>(out, rows); measure<1, 5, 4, 4>(out, rows); measure<1, 5, 8, 2>(out, rows); break;
                    case 13: measure<2, 1, 1, 8>(out, rows); measure<2, 1, 2, 4>(out, rows); measure<2, 1, 4, 2>(out, rows); break;
                    case 14: measure<2, 2, 1, 8>(out, rows); measure<2, 2, 2, 4>(out, rows); measure<2, 2, 4, 2>(out, rows); break;
                    case 15: measure<2, 3, 1, 8>(out, rows); measure<2, 3, 2, 4>(out, rows); measure<2, 3, 4, 2>(out, rows); break;
                    case 16: measure<2, 4, 1, 8>(out, rows); measure<2, 4, 2, 4>(out, rows); measure<2, 4, 4, 2>(out, rows); break;
                    case 17: measure<2, 5, 1, 8>(out, rows); measure<2, 5, 2, 4>(out, rows); measure<2, 5, 4, 2>(out, rows); break;
                    case 19: measure<3, 1, 2, 8>(out, rows); measure<3, 1, 4, 4>(out, rows); measure<3, 1, 8, 2>(out, rows); break;
                    case 20: measure<3, 2, 2, 8>(out, rows); measure<3, 2, 4, 4>(out, rows); measure<3, 2, 8, 2>(out, rows); break;
                    case 21: measure<3, 3, 2, 8>(out, rows); measure<3, 3, 4, 4>(out, rows); measure<3, 3, 8, 2>(out, rows); break;
                    case 22: measure<3, 4, 2, 8>(out, rows); measure<3, 4, 4, 4>(out, rows); measure<3, 4, 8, 2>(out, rows); break;
                    case 23: measure<3, 5, 2, 8>(out, rows); measure<3, 5, 4, 4>(out, rows); measure<3, 5, 8, 2>(out, rows); break;
                    case 25: measure<4, 1, 4, 8>(out, rows); measure<4, 1, 8, 4>(out, rows); break;
                    case 26: measure<4, 2, 4, 8>(out, rows); measure<4, 2, 8, 4>(out, rows); break;
                    case 27: measure<4, 3, 4, 8>(out, rows); measure<4, 3, 8, 4>(out, rows); break;
                    case 28: measure<4, 4, 4, 8>(out, rows); measure<4, 4, 8, 4>(out, rows); break;
                    case 29: measure<4, 5, 4, 8>(out, rows); measure<4, 5, 8, 4>(out, rows); break;
                    case 31: measure<5, 1, 4, 8>(out, rows); measure<5, 1, 8, 4>(out, rows); break;
                    case 32: measure<5, 2, 4, 8>(out, rows); measure<5, 2, 8, 4>(out, rows); break;
                    case 33: measure<5, 3, 4, 8>(out, rows); measure<5, 3, 8, 4>(out, rows); break;
                    case 34: measure<5, 4, 4, 8>(out, rows); measure<5, 4, 8, 4>(out, rows); break;
                    case 35: measure<5, 5, 4, 8>(out, rows); measure<5, 5, 8, 4>(out, rows); break;
                    default: break;
                }
        }
    // MFMA + MFMA (f16 on the matrix core alongside i8: both use the same unit)
    measure<0, 0, 1, 0>(out, rows);
    CHK(hipDeviceSynchronize());
    printf("%-34s %8s %6s %5s  %9s %9s %9s\n", "combo (M: mfma shape, V: valu, n:n)", "ms", "MHz", "W", "MAC/cyc/CU", "VALU", "TMAC/s");
    for (auto& r : rows) {
        int M, V, NM, NV;
        sscanf(r.name.c_str(), "M%d V%d %d:%d", &M, &V, &NM, &NV);
        double sec = r.ms * 1e-3;
        double cycles = sec * r.mhz * 1e6;
        double cu = cycles > 0 ? 1.0 / (cycles * 120.0) : 0;
        char label[96];
        snprintf(label, sizeof label, "%s + %s %d:%d", MNAME[M], VNAME[V], NM, NV);
        printf("%-44s %8.2f %6.0f %5.0f  %9.1f %9.1f %9.1f\n", label, r.ms, r.mhz, r.watt,
               r.macs_m * cu, r.macs_v * cu, (r.macs_m + r.macs_v) / sec / 1e12);
    }
    CHK(hipFree(out));
    return 0;
}
