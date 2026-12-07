// SPDX-License-Identifier: Apache-2.0
// QSA union sparse attention for gfx908 (MI100). See qsa_union_plan.cu for the
// planner that feeds this kernel: one block per group of sixteen consecutive
// query rows, which are sixty-four Q rows here (sixteen tokens x four heads,
// head_dim 256, fp16). Each wavefront owns four tokens (16 rows) held in
// registers in MFMA A-operand layout. The group's selected four-token blocks
// are processed four at a time (sixteen keys): while one tile's MFMA work runs,
// the block dequantizes the next tile's int8 G128 K/V once into LDS as fp16;
// then every wavefront computes masked scores, an online softmax and P.V with
// full 16x16x16 MFMA tiles. Numerics match the Triton kernel per element
// (fp16 products, fp32 accumulation, RN dequant); only the softmax tile
// order and the summation groups differ.
#include <hip/hip_runtime.h>

#include <cstdint>

using h2 = _Float16 __attribute__((ext_vector_type(2)));
using h4 = _Float16 __attribute__((ext_vector_type(4)));
using v4f = float __attribute__((ext_vector_type(4)));
struct __align__(16) h8 {
    h4 a, b;
};

namespace {

constexpr int kThreads = 256;
constexpr int kWaves = 4;
constexpr int kDim = 256;
constexpr int kKeys = 16;    // keys per tile
constexpr int kRows = 16;    // query rows per group
constexpr int kBlockTk = 4;  // tokens per planner block
constexpr int kTileHalves = kKeys * kDim;
// LDS row strides in halves. K rows are padded so the sixteen keys of a read
// spread over all 32 banks (512-byte rows would all alias to the same eight);
// the transposed V rows use a 40-byte stride for the same reason.
constexpr int kKStride = 264;
constexpr int kVStride = 20;

__device__ __forceinline__ float from_bits(uint32_t v) {
    return __builtin_bit_cast(float, v);
}
__device__ __forceinline__ uint32_t to_bits(float v) {
    return __builtin_bit_cast(uint32_t, v);
}

// Exchange a value with another lane of the wavefront (LDS permute).
__device__ __forceinline__ float lane_xchg(int src_lane, float v) {
    return from_bits(__builtin_amdgcn_ds_bpermute(src_lane * 4, to_bits(v)));
}

template <int B>
__device__ __forceinline__ float u8_to_f32(uint32_t x) {
    float f;
    if constexpr (B == 0) {
        asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(f) : "v"(x));
    } else if constexpr (B == 1) {
        asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(f) : "v"(x));
    } else if constexpr (B == 2) {
        asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(f) : "v"(x));
    } else {
        asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(f) : "v"(x));
    }
    return f;
}

// Four int8 values of one dword (biased by 0x80) -> four fp16 (round to nearest).
__device__ __forceinline__ h4 dequant4(uint32_t raw, float scale, float bias) {
    const uint32_t x = raw ^ 0x80808080u;
    h4 r;
    r[0] = static_cast<_Float16>(fmaf(u8_to_f32<0>(x), scale, bias));
    r[1] = static_cast<_Float16>(fmaf(u8_to_f32<1>(x), scale, bias));
    r[2] = static_cast<_Float16>(fmaf(u8_to_f32<2>(x), scale, bias));
    r[3] = static_cast<_Float16>(fmaf(u8_to_f32<3>(x), scale, bias));
    return r;
}


// Reduce four per-lane values over the sixteen lanes that share lane >> 4.
__device__ __forceinline__ void butterfly16(float* v, bool is_sum) {
    const int lane = __builtin_amdgcn_workitem_id_x() & 63;
    #pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float oth = lane_xchg(lane ^ o, v[i]);
            v[i] = is_sum ? v[i] + oth : fmaxf(v[i], oth);
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256, 1) qsa_union_attn(
    const _Float16* __restrict__ q,
    int64_t q_row_stride,
    int64_t q_head_stride,
    const int8_t* __restrict__ cache,
    int64_t cache_page_stride,
    int64_t cache_token_stride,
    int page_tokens,
    int half,
    const int32_t* __restrict__ pages,
    const int32_t* __restrict__ masks,
    const int32_t* __restrict__ counts,
    int cap,
    _Float16* __restrict__ out,
    int64_t o_row_stride,
    int64_t o_head_stride,
    int num_rows,
    float scale_log2,
    int bench_mode) {
    // One shared allocation with explicit offsets: the compiler may overlap the
    // lifetimes of separate function-local __shared__ arrays, which corrupted the
    // second K/V buffers.
    constexpr int kKBytesHalves = kKeys * kKStride;
    constexpr int kVHalves = kDim * kVStride;
    __shared__ __align__(16) _Float16 smem[2 * kKBytesHalves + 2 * kVHalves + kWaves * kKeys * kKeys];
    _Float16* const kt0 = smem;
    _Float16* const kt1 = smem + kKBytesHalves;
    _Float16* const vt0 = smem + 2 * kKBytesHalves;
    _Float16* const vt1 = smem + 2 * kKBytesHalves + kVHalves;
    _Float16* const pstage = smem + 2 * kKBytesHalves + 2 * kVHalves;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int group = blockIdx.x;
    const int count = counts[group] & 0x7FFFFFFF;
    const int row0 = group * kRows;
    const int lrow = lane & 15;  // A-operand row: token (lrow >> 2), head (lrow & 3)
    const int token = row0 + wave * 4 + (lrow >> 2);
    const int head = lrow & 3;

    if (count == 0) {
        if (token < num_rows) {
            _Float16* orow = out + static_cast<int64_t>(token) * o_row_stride + head * o_head_stride;
            for (int d = lane >> 4; d < kDim; d += 4) orow[d] = static_cast<_Float16>(0.0f);
        }
        return;
    }

    // Q in MFMA A-operand layout: lane l holds row (l & 15), dims k*16 + (l >> 4)*4 .. +3.
    h4 qa[kDim / 16];
    if (token < num_rows) {
        const _Float16* qp =
            q + static_cast<int64_t>(token) * q_row_stride + head * q_head_stride + (lane >> 4) * 4;
        #pragma unroll
        for (int k = 0; k < kDim / 16; ++k) qa[k] = *reinterpret_cast<const h4*>(qp + k * 16);
    } else {
        #pragma unroll
        for (int k = 0; k < kDim / 16; ++k) qa[k] = h4{0, 0, 0, 0};
    }

    // Staging split: threads 0-127 dequantize K, 128-255 V; each thread takes
    // 32 consecutive dims of one of the sixteen keys (two 16-byte loads). K is
    // stored [key][dim] (528-byte rows); V is stored transposed [dim][key]
    // (40-byte rows) because the P.V MFMA contracts over keys.
    const bool is_v = tid >= 128;
    const int skey = is_v ? (tid & 15) : ((tid & 127) >> 3);
    const int sdims = (is_v ? ((tid >> 4) & 7) : (tid & 7)) << 5;
    const int soff = sdims >> 7;  // scale index: 128-channel group

    auto slot_base = [&](uint32_t slot) {
        const int page = slot / page_tokens;
        const int tok = slot - page * page_tokens + (skey & 3);
        return cache + static_cast<int64_t>(page) * cache_page_stride +
               static_cast<int64_t>(tok) * cache_token_stride + (is_v ? half : 0);
    };
    auto fetch = [&](int t, int4* raw, float& scale) {
        const int idx = t * (kKeys / kBlockTk) + (skey >> 2);
        const uint32_t slot = static_cast<uint32_t>(
            pages[static_cast<int64_t>(group) * cap + min(idx, count - 1)]);
        const int8_t* base = slot_base(slot);
        raw[0] = *reinterpret_cast<const int4*>(base + sdims);
        raw[1] = *reinterpret_cast<const int4*>(base + sdims + 16);
        scale = reinterpret_cast<const h2*>(base + kDim)[0][soff];
    };
    auto fetch_slot = [&](uint32_t slot, int4* raw, float& scale) {
        const int8_t* base = slot_base(slot);
        raw[0] = *reinterpret_cast<const int4*>(base + sdims);
        raw[1] = *reinterpret_cast<const int4*>(base + sdims + 16);
        scale = reinterpret_cast<const h2*>(base + kDim)[0][soff];
    };
    auto stage = [&](int buf, const int4* raw, float scale) {
        const float bias = -128.0f * scale;
        if (bench_mode & 4) return;
        const uint32_t* w = reinterpret_cast<const uint32_t*>(raw);
        if (!is_v) {
            _Float16* dst = (buf ? kt1 : kt0) + skey * kKStride + sdims;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {  // 16 dims per 32-byte store
                h8 v;
                v.a = dequant4(w[c * 2], scale, bias);
                v.b = dequant4(w[c * 2 + 1], scale, bias);
                *reinterpret_cast<h8*>(dst + c * 8) = v;
            }
        } else {
            _Float16* base = (buf ? vt1 : vt0) + sdims * kVStride + skey;
            #pragma unroll
            for (int cc = 0; cc < 8; ++cc) {
                const int c = (cc + (sdims >> 5)) & 7;
                const h4 v = dequant4(w[c], scale, bias);
                _Float16* dst = base + c * 4 * kVStride;
                dst[0] = v[0];
                dst[kVStride] = v[1];
                dst[2 * kVStride] = v[2];
                dst[3 * kVStride] = v[3];
            }
        }
    };

    v4f acc[kDim / 16];
    #pragma unroll
    for (int d = 0; d < kDim / 16; ++d) acc[d] = v4f{0.f, 0.f, 0.f, 0.f};
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l[4] = {0.f, 0.f, 0.f, 0.f};

    const int entry_lane = (lane & 15) >> 2;  // planner entry this lane's key belongs to
    const int qi = wave * 4 + (lane >> 4);    // query index of this lane's four rows
    const uint32_t bit = 1u << (((qi & 7) << 2) | (lane & 3));

    auto mask_word = [&](int t) {
        const int idx = t * (kKeys / kBlockTk) + entry_lane;
        if (idx >= count) return 0u;
        return static_cast<uint32_t>(
            masks[(static_cast<int64_t>(group) * 2 + (qi >> 3)) * cap + idx]);
    };
    // S = Q K^T for one tile as eight independent two-step MFMA chains: the
    // MFMA latency (~300 cycles here) dominates a dependent chain.
    struct Scores {
        float v[4];
    };
    // S = Q K^T for one tile as eight independent two-step MFMA chains: the
    // MFMA latency (~300 cycles here) dominates a dependent chain.
    auto tile_scores_pre = [&](const _Float16* kt) {
        v4f s8[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) s8[c] = v4f{0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int c = 0; c < 8 && !(bench_mode & 1); ++c) {
            const h4 kb = *reinterpret_cast<const h4*>(
                kt + (lane & 15) * kKStride + c * 16 + (lane >> 4) * 4);
            s8[c] = __builtin_amdgcn_mfma_f32_16x16x16f16(qa[c], kb, s8[c], 0, 0, 0);
        }
        #pragma unroll
        for (int c = 0; c < 8 && !(bench_mode & 1); ++c) {
            const h4 kb = *reinterpret_cast<const h4*>(
                kt + (lane & 15) * kKStride + (c + 8) * 16 + (lane >> 4) * 4);
            s8[c] = __builtin_amdgcn_mfma_f32_16x16x16f16(qa[c + 8], kb, s8[c], 0, 0, 0);
        }
        v4f s = s8[0];
        #pragma unroll
        for (int c = 1; c < 8; ++c) s += s8[c];
        return s;
    };
    auto apply_mask = [&](v4f s, uint32_t mword, bool ok) {
        const bool valid = ok && (mword & bit) != 0;
        Scores r;
        for (int i = 0; i < 4; ++i) r.v[i] = valid ? s[i] * scale_log2 : -INFINITY;
        return r;
    };
    // Online-softmax update for one or two score sets (32 keys per update when
    // two tiles are given), returning the probabilities to stage.
    auto softmax_update = [&](Scores a, Scores b, bool has_b, float (&pA)[4], float (&pB)[4]) {
        float rmax[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) rmax[i] = has_b ? fmaxf(a.v[i], b.v[i]) : a.v[i];
        if (!(bench_mode & 8)) butterfly16(rmax, false);
        float alpha[4], psum[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float mn = fmaxf(m[i], rmax[i]);
            alpha[i] = m[i] == -INFINITY ? 0.f : exp2f(m[i] - mn);
            m[i] = mn;
            pA[i] = a.v[i] == -INFINITY ? 0.f : exp2f(a.v[i] - mn);
            pB[i] = has_b && b.v[i] != -INFINITY ? exp2f(b.v[i] - mn) : 0.f;
            psum[i] = pA[i] + pB[i];
        }
        if (!(bench_mode & 8)) butterfly16(psum, true);
        #pragma unroll
        for (int i = 0; i < 4; ++i) l[i] = fmaf(l[i], alpha[i], psum[i]);
        if (!(bench_mode & 16)) {
            #pragma unroll
            for (int d = 0; d < kDim / 16; ++d) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[d][i] *= alpha[i];
            }
        }
    };
    // Stage P through LDS as the A operand, then P.V over one tile's V^T.
    auto pv = [&](const _Float16* vt, const float (&p)[4]) {
        h4 pa;
        if (!(bench_mode & 32)) {
            _Float16* ps = pstage + wave * kKeys * kKeys + (lane >> 4) * 4 * kKeys + (lane & 15);
            #pragma unroll
            for (int i = 0; i < 4; ++i) ps[i * kKeys] = static_cast<_Float16>(p[i]);
            asm volatile("s_waitcnt lgkmcnt(0)");
            pa = *reinterpret_cast<const h4*>(
                pstage + wave * kKeys * kKeys + (lane & 15) * kKeys + (lane >> 4) * 4);
        } else {
            pa[0] = p[0]; pa[1] = p[1]; pa[2] = p[2]; pa[3] = p[3];
        }
        // B = V^T[dim l & 15][keys (l >> 4)*4 .. +3], rows 40 bytes apart;
        // operands are read three dim-tiles ahead of use.
        h4 vb[3];
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            vb[d] = *reinterpret_cast<const h4*>(vt + (d * 16 + (lane & 15)) * kVStride + (lane >> 4) * 4);
        }
        #pragma unroll
        for (int d = 0; d < kDim / 16 && !(bench_mode & 2); ++d) {
            acc[d] = __builtin_amdgcn_mfma_f32_16x16x16f16(pa, vb[d % 3], acc[d], 0, 0, 0);
            if (d + 3 < kDim / 16) {
                vb[d % 3] = *reinterpret_cast<const h4*>(
                    vt + ((d + 3) * 16 + (lane & 15)) * kVStride + (lane >> 4) * 4);
            }
        }
    };

    const int tiles = (count + (kKeys / kBlockTk) - 1) / (kKeys / kBlockTk);
    // Two tiles per iteration: one softmax update over 32 keys and one barrier
    // pair per 32 keys. Even tiles live in the first K/V buffers, odd tiles in
    // the second (constant bases; a runtime-selected LDS base miscompiled).
    int4 rawA[2], rawB[2];
    float scA = 0.f, scB = 0.f;
    fetch(0, rawA, scA);
    stage(0, rawA, scA);
    if (tiles > 1) {
        fetch(1, rawB, scB);
        stage(1, rawB, scB);
    }
    __syncthreads();
    // Per pair: issue this pair's mask words and the next pair's cache entries
    // before any MFMA work, consume them across the compute phases, and issue
    // the next pair's K/V loads only once its entries have arrived.
    for (int t = 0; t + 1 < tiles; t += 2) {
        const int iA = min(t * (kKeys / kBlockTk) + entry_lane, count - 1);
        const int iB = min((t + 1) * (kKeys / kBlockTk) + entry_lane, count - 1);
        // The staging threads are indexed by skey (K: 0..15 over tid 0..127,
        // V: 0..15 over tid 128..255), not by the wavefront lane.
        const int iA2 = min((t + 2) * (kKeys / kBlockTk) + (skey >> 2), count - 1);
        const int iB2 = min((t + 3) * (kKeys / kBlockTk) + (skey >> 2), count - 1);
        const int64_t mbase = static_cast<int64_t>(group) * 2 * cap + (qi >> 3) * cap;
        const int64_t pbase = static_cast<int64_t>(group) * cap;
        // The mask words and the next pair's entries are independent loads;
        // issued here so their latency overlaps the S work below (the
        // compiler defers their waits to first use).
        const uint32_t mwA = masks[mbase + iA];
        const uint32_t mwB = masks[mbase + iB];
        const uint32_t entA = pages[pbase + iA2];
        const uint32_t entB = pages[pbase + iB2];
        const bool okA = t * (kKeys / kBlockTk) + entry_lane < count;
        const bool okB = (t + 1) * (kKeys / kBlockTk) + entry_lane < count;

        v4f sa = tile_scores_pre(kt0);
        Scores sa_m = apply_mask(sa, mwA, okA);
        v4f sb = tile_scores_pre(kt1);
        Scores sb_m = apply_mask(sb, mwB, okB);
        float pA[4], pB[4];
        softmax_update(sa_m, sb_m, true, pA, pB);
        pv(vt0, pA);
        pv(vt1, pB);
        // Next pair's K/V: the entries are already in registers, so these are
        // single-level dependent loads.
        int4 nA[2], nB[2];
        float nscA = 0.f, nscB = 0.f;
        if (t + 2 < tiles) fetch_slot(entA, nA, nscA);
        if (t + 3 < tiles) fetch_slot(entB, nB, nscB);
        __syncthreads();
        if (t + 2 < tiles) stage(0, nA, nscA);
        if (t + 3 < tiles) stage(1, nB, nscB);
        __syncthreads();
    }
    if (tiles & 1) {
        // A trailing even tile was staged into the first buffers.
        const uint32_t mw = mask_word(tiles - 1);
        const Scores sa = apply_mask(tile_scores_pre(kt0), mw, true);
        float pA[4], pB[4];
        softmax_update(sa, sa, false, pA, pB);
        pv(vt0, pA);
    }

    // C element i of lane l is local row 4*(l >> 4) + i (token 4*wave + l >> 4,
    // head i) at dim 16*d + (l & 15).
    const int otoken = row0 + wave * 4 + (lane >> 4);
    if (otoken >= num_rows) return;
    _Float16* ob = out + static_cast<int64_t>(otoken) * o_row_stride;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        _Float16* orow = ob + i * o_head_stride + (lane & 15);
        const float denom = fmaxf(l[i], 1e-20f);
        const float keep = l[i] > 0.f ? 1.0f : 0.0f;
        #pragma unroll
        for (int d = 0; d < kDim / 16; ++d) {
            orow[d * 16] = static_cast<_Float16>(acc[d][i] / denom * keep);
        }
    }
}
