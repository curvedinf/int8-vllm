// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Torch bindings for the Muse Glimmer 1.5 QAD W4A8 kernels (gfx908). The kernels live in the
// sibling .hip headers; this translation unit includes only their parameter structs and
// launcher declarations and does the tensor checks and allocation. Every launch goes to the
// current stream, so the calls are capturable in a graph.
#define W4A8_DECLARATIONS_ONLY

#include <torch/extension.h>

#include <algorithm>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include "int8_act_quant.hip"
#include "rms_norm.hip"
#include "silu_mul.hip"
#include "w4a8_stream.hip"
#include "w4a8_tile.hip"

namespace {

hipStream_t current_stream() {
  return at::cuda::getCurrentCUDAStream();
}

template <typename T>
T *ptr(const torch::Tensor &t) {
  return reinterpret_cast<T *>(t.data_ptr());
}

void check_dev(const torch::Tensor &t, const torch::Device &dev, c10::ScalarType dt, const char *what) {
  TORCH_CHECK(t.is_cuda() && t.device() == dev, what, " must be on the layer's CUDA device");
  TORCH_CHECK(t.dtype() == dt, what, ": wrong dtype");
}

// The quantizer's parameter block for x [M, sx] (BF16, unit inner stride), slice [k0, k0+L).
W4A8QuantParams qparams(const torch::Tensor &x, int64_t k0, int64_t L, const torch::Tensor &amax,
                        const torch::Tensor &codes, const torch::Tensor &codes_t,
                        const torch::Tensor &scale, const torch::Tensor &gsum, int64_t mt_rows,
                        int64_t amax_cols = 1, int64_t amax_col = 0) {
  const int64_t M = x.size(0);
  W4A8QuantParams p{};
  p.amax_stride = p.amax_cols = static_cast<int>(amax_cols);
  p.amax_col = static_cast<int>(amax_col);
  p.x = ptr<__hip_bfloat16>(x);
  p.sx = x.stride(0);
  p.M = static_cast<int>(M);
  p.L = static_cast<int>(L);
  p.k0 = static_cast<int>(k0);
  p.amax_in = amax.defined() ? ptr<float>(amax) : nullptr;
  p.codes = codes.defined() ? ptr<int8_t>(codes) : nullptr;
  p.codes_t = codes_t.defined() ? ptr<int8_t>(codes_t) : nullptr;
  p.scale = scale.defined() ? ptr<__half>(scale) : nullptr;
  p.amax_out = amax.defined() ? ptr<float>(amax) : nullptr;
  p.gsum = gsum.defined() ? ptr<int32_t>(gsum) : nullptr;
  p.mt_rows = static_cast<int>(mt_rows);
  return p;
}

}  // namespace

// Pass 1: each row's local amax over its slice [k0, k0+L), into `amax`: [M] FP32 (zeroed by
// the caller when several wavefronts serve a row), or column `amax_col` of a contiguous
// [M, amax_cols] exchange buffer, the row-amax all-reduce's payload (stored: its other
// columns are not touched); and the zeroing of `gsum` [G][mt_rows].
void w4a8_act_quant_amax(torch::Tensor x, int64_t k0, int64_t L, torch::Tensor amax, torch::Tensor gsum,
                         int64_t mt_rows, int64_t wpr, int64_t amax_cols, int64_t amax_col) {
  const c10::cuda::CUDAGuard guard(x.device());
  const auto dev = x.device();
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1, "x must be [M, sx] with unit inner stride");
  TORCH_CHECK(k0 % 128 == 0 && L % 128 == 0 && L % 8 == 0, "quantized slice must start and end on 128-column boundaries");
  TORCH_CHECK(L <= x.size(1), "slice exceeds x");   // x starts at the slice's first column
  check_dev(x, dev, torch::kBFloat16, "x");
  check_dev(amax, dev, torch::kFloat32, "amax");
  check_dev(gsum, dev, torch::kInt32, "gsum");
  TORCH_CHECK(amax.is_contiguous() && amax_cols >= 1 && amax_col >= 0 && amax_col < amax_cols &&
                  amax.numel() == x.size(0) * amax_cols,
              "amax must be a contiguous [M, amax_cols] buffer and amax_col one of its columns");
  const int64_t G = (k0 + L + 255) / 256 - k0 / 256;   // full-row 256-groups the slice touches
  TORCH_CHECK(G <= MAXG, "too many 256-column groups in the slice");
  TORCH_CHECK(gsum.numel() == G * mt_rows, "gsum must be [G][mt_rows]");
  w4a8_quant_amax_launch(qparams(x, k0, L, amax, {}, {}, {}, gsum, mt_rows, amax_cols, amax_col),
                         static_cast<int>(wpr), current_stream());
}

// Pass 2: codes in natural order and in MFMA order, the FP16 scale and the group sums, with
// the scale from `amax`: [M] FP32, or the all-reduced [M, amax_cols] exchange buffer (one
// rank's slice amax a column), whose row maximum is the row's amax.
void w4a8_act_quant(torch::Tensor x, int64_t k0, int64_t L, torch::Tensor amax, torch::Tensor codes,
                    torch::Tensor codes_t, torch::Tensor scale, torch::Tensor gsum, int64_t mt_rows, int64_t wpr,
                    int64_t amax_cols) {
  const c10::cuda::CUDAGuard guard(x.device());
  const auto dev = x.device();
  const int64_t M = x.size(0);
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.size(0) == M, "x must be [M, sx] with unit inner stride");
  TORCH_CHECK(k0 % 128 == 0 && L % 128 == 0, "quantized slice must start and end on 128-column boundaries");
  check_dev(x, dev, torch::kBFloat16, "x");
  check_dev(amax, dev, torch::kFloat32, "amax");
  check_dev(codes, dev, torch::kInt8, "codes");
  check_dev(codes_t, dev, torch::kInt8, "codes_t");
  check_dev(scale, dev, torch::kFloat16, "scale");
  check_dev(gsum, dev, torch::kInt32, "gsum");
  TORCH_CHECK(amax.is_contiguous() && amax_cols >= 1 && amax.numel() == M * amax_cols && scale.numel() == M,
              "amax must be a contiguous [M, amax_cols] buffer and scale have one entry per row");
  TORCH_CHECK(codes.is_contiguous() && codes.sizes() == torch::IntArrayRef({M, L}) && codes_t.is_contiguous() &&
                  codes_t.sizes() == torch::IntArrayRef({M, L}),
              "codes and codes_t must be contiguous [M, L]");
  const int64_t G = (k0 + L + 255) / 256 - k0 / 256;
  TORCH_CHECK(gsum.is_contiguous() && gsum.numel() == G * mt_rows, "gsum must be contiguous [G][mt_rows]");
  TORCH_CHECK(mt_rows >= M, "the padded row count must cover M");
  w4a8_quant_launch(qparams(x, k0, L, amax, codes, codes_t, scale, gsum, mt_rows, amax_cols),
                    static_cast<int>(wpr), current_stream());
}

// The fused single pass for large M (the row's local amax): the same outputs, no amax tensor.
void w4a8_act_quant_fused(torch::Tensor x, int64_t k0, int64_t L, torch::Tensor codes, torch::Tensor codes_t,
                          torch::Tensor scale, torch::Tensor gsum, int64_t mt_rows) {
  const c10::cuda::CUDAGuard guard(x.device());
  const auto dev = x.device();
  const int64_t M = x.size(0);
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1, "x must be [M, sx] with unit inner stride");
  TORCH_CHECK(k0 % 128 == 0 && L % 128 == 0, "quantized slice must start and end on 128-column boundaries");
  check_dev(x, dev, torch::kBFloat16, "x");
  check_dev(codes, dev, torch::kInt8, "codes");
  check_dev(codes_t, dev, torch::kInt8, "codes_t");
  check_dev(scale, dev, torch::kFloat16, "scale");
  check_dev(gsum, dev, torch::kInt32, "gsum");
  TORCH_CHECK(codes.is_contiguous() && codes.sizes() == torch::IntArrayRef({M, L}) && codes_t.is_contiguous() &&
                  codes_t.sizes() == torch::IntArrayRef({M, L}),
              "codes and codes_t must be contiguous [M, L]");
  const int64_t G = (k0 + L + 255) / 256 - k0 / 256;
  TORCH_CHECK(G <= MAXG && gsum.is_contiguous() && gsum.numel() == G * mt_rows, "gsum must be contiguous [G][mt_rows]");
  TORCH_CHECK(mt_rows >= M, "the padded row count must cover M");
  w4a8_quant_fused_launch(qparams(x, k0, L, {}, codes, codes_t, scale, gsum, mt_rows), current_stream());
}

// The weight-streaming GEMM for M <= 64 over the row shard [k0, k0+L): codes_t [M, L] in MFMA
// order, scale [M] FP16, gsum [G][16 * mt] INT32, weight_packed [N, >= L / 2] UINT8 in the
// linear kernel layout (pack_q4_zpf16_linear), starting at the first byte of the shard's first
// 256-code block (shared blocks included), so [G][N] INT32 (scale | offset << 16) for the touched
// groups and split (SPLIT_K candidates 1, 2, 4, 8, 16; Meta's layout, reduced in split order).
torch::Tensor w4a8_gemm_stream(torch::Tensor codes_t, torch::Tensor scale, torch::Tensor gsum,
                               torch::Tensor weight_packed, torch::Tensor so, int64_t k0, int64_t split, int64_t mt) {
  const c10::cuda::CUDAGuard guard(codes_t.device());
  const auto dev = codes_t.device();
  const int64_t M = codes_t.size(0), L = codes_t.size(1), N = weight_packed.size(0);
  check_dev(codes_t, dev, torch::kInt8, "codes_t");
  check_dev(scale, dev, torch::kFloat16, "scale");
  check_dev(gsum, dev, torch::kInt32, "gsum");
  check_dev(weight_packed, dev, torch::kUInt8, "weight_packed");
  check_dev(so, dev, torch::kInt32, "so");
  TORCH_CHECK(codes_t.is_contiguous() && codes_t.dim() == 2 && scale.numel() == M, "codes_t [M, L], scale [M]");
  // A shard that starts or ends inside a 256-code block carries that block's whole 128 bytes
  // (shared with the neighbouring rank), so its rows can be up to 128 bytes longer than L / 2.
  TORCH_CHECK(weight_packed.is_contiguous() && weight_packed.dim() == 2 && weight_packed.size(1) >= L / 2 &&
                  weight_packed.size(1) % 64 == 0,
              "weight_packed must be contiguous [N, >= L / 2] with whole 128-code blocks");
  TORCH_CHECK(mt == 1 || mt == 2 || mt == 4, "row tile count must be 1, 2 or 4");
  TORCH_CHECK(M <= 16 * mt, "M exceeds the row tile");
  TORCH_CHECK(k0 % 128 == 0 && L % 128 == 0, "the shard must start and end on 128-column boundaries");
  const int64_t hi0 = (k0 / 128) & 1;             // the shard starts in the high nibbles of a block
  const int64_t groups = (L / 128 + hi0 + 1) / 2;  // full-row 256-groups the shard touches
  TORCH_CHECK(so.is_contiguous() && so.size(0) == groups && so.size(1) == N, "so must be contiguous [G][N]");
  TORCH_CHECK(gsum.is_contiguous() && gsum.size(0) == groups && gsum.size(1) == 16 * mt, "gsum must be [G][16 * mt]");
  const int64_t s = std::min<int64_t>(split, groups);
  const int64_t gps = (groups + s - 1) / s;
  const int64_t used = (groups + gps - 1) / gps;
  torch::Tensor y = torch::empty({M, N}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
  torch::Tensor part;
  W4A8StreamParams p{};
  p.X = ptr<int8_t>(codes_t);
  p.AS = ptr<__half>(scale);
  p.W = ptr<uint8_t>(weight_packed);
  p.SO = reinterpret_cast<const uint32_t *>(so.data_ptr());
  p.ASUM = ptr<int32_t>(gsum);
  p.Y = reinterpret_cast<__hip_bfloat16 *>(y.data_ptr());
  if (used > 1) {
    part = torch::empty({used, M, N}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    p.PART = ptr<float>(part);
  } else {
    p.PART = nullptr;
  }
  p.M = static_cast<int>(M);
  p.N = static_cast<int>(N);
  p.G = static_cast<int>(groups);
  p.nhb = static_cast<int>(L / 128);
  p.wstride = static_cast<int>(weight_packed.size(1));   // rows are contiguous after the cut
  p.stride = static_cast<int>(L);
  p.hi0 = static_cast<int>(hi0);
  p.gps = static_cast<int>(gps);
  p.K0h = 0;   // codes_t holds the slice itself
  w4a8_stream_launch(p, static_cast<int>(mt), static_cast<int>(used), current_stream());
  return y;
}

// The tile GEMM for M > 64 over the K slice [k0, k0 + L): codes [M, L] INT8 in natural
// order, weight_packed [N, >= L / 2] UINT8 in the linear kernel layout starting at the first
// byte of the slice's first 256-code block, so [G][N] INT32 for the touched groups. split > 1
// (a narrow layer): SPLIT_K consecutive ranges of whole 256-groups, FP32 partials times the
// token scale summed in split order (Meta's small-M design, as the streaming GEMM does).
torch::Tensor w4a8_gemm_tile(torch::Tensor codes, torch::Tensor scale, torch::Tensor weight_packed, torch::Tensor so,
                             int64_t k0, int64_t split) {
  const c10::cuda::CUDAGuard guard(codes.device());
  const auto dev = codes.device();
  const int64_t M = codes.size(0), L = codes.size(1), N = weight_packed.size(0);
  check_dev(codes, dev, torch::kInt8, "codes");
  check_dev(scale, dev, torch::kFloat16, "scale");
  check_dev(weight_packed, dev, torch::kUInt8, "weight_packed");
  check_dev(so, dev, torch::kInt32, "so");
  TORCH_CHECK(codes.is_contiguous() && codes.dim() == 2 && scale.numel() == M, "codes [M, L], scale [M]");
  TORCH_CHECK(k0 % 128 == 0 && L % 128 == 0, "the slice must start and end on 128-column boundaries");
  TORCH_CHECK(weight_packed.is_contiguous() && weight_packed.dim() == 2 && weight_packed.size(1) >= L / 2 &&
                  weight_packed.size(1) % 64 == 0,
              "weight_packed must be contiguous [N, >= L / 2] with whole 128-code blocks");
  const int64_t groups = (L / 128 + ((k0 / 128) & 1) + 1) / 2;
  TORCH_CHECK(so.is_contiguous() && so.size(0) == groups && so.size(1) == N, "so must be contiguous [G][N]");
  torch::Tensor y = torch::empty({M, N}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
  W4A8TileParams p{};
  p.X = ptr<int8_t>(codes);
  p.AS = ptr<__half>(scale);
  p.W = ptr<uint8_t>(weight_packed);
  p.SO = reinterpret_cast<const uint32_t *>(so.data_ptr());
  p.Y = reinterpret_cast<__hip_bfloat16 *>(y.data_ptr());
  p.M = static_cast<int>(M);
  p.N = static_cast<int>(N);
  p.K = static_cast<int>(L);
  p.K0 = static_cast<int>(k0);
  p.Wstride = static_cast<int>(weight_packed.size(1));
  const int64_t s = std::min<int64_t>(std::max<int64_t>(split, 1), groups);
  if (s > 1) {
    const int64_t gps = (groups + s - 1) / s;         // groups a split
    const int64_t used = (groups + gps - 1) / gps;    // non-empty splits
    const bool empty = used < s;                      // Meta's layout keeps empty splits: zero terms
    torch::Tensor part = empty ? torch::zeros({s, M, N}, torch::TensorOptions().dtype(torch::kFloat32).device(dev))
                               : torch::empty({used, M, N}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    w4a8_tile_split_launch(p, static_cast<int>(gps), static_cast<int>(s), ptr<float>(part), current_stream());
  } else {
    w4a8_tile_launch(p, current_stream());
  }
  return y;
}

// silu(gate) * up of a BF16 [M, 2F] gate_up tensor in Meta's eager order -> BF16 [M, F].
torch::Tensor silu_mul(torch::Tensor gate_up) {
  const c10::cuda::CUDAGuard guard(gate_up.device());
  TORCH_CHECK(gate_up.is_cuda() && gate_up.dtype() == torch::kBFloat16 && gate_up.dim() == 2 && gate_up.is_contiguous(),
              "gate_up must be a contiguous BF16 [M, 2F] tensor");
  const int64_t m = gate_up.size(0), f = gate_up.size(1) / 2;
  TORCH_CHECK(gate_up.size(1) % 2 == 0, "gate_up must have an even number of columns");
  torch::Tensor y = torch::empty({m, f}, torch::TensorOptions().dtype(torch::kBFloat16).device(gate_up.device()));
  if (m == 0 || f == 0) return y;
  SiluMulParams p{reinterpret_cast<const __hip_bfloat16 *>(gate_up.data_ptr()), reinterpret_cast<__hip_bfloat16 *>(y.data_ptr()), f};
  silu_mul_launch(p, m, current_stream());
  return y;
}

// Muse Glimmer's RMSNorm in one kernel (rms_norm.hip): x is BF16 [rows, N] or [tokens, heads, N]
// with contiguous columns (the attention's q and k are such views of the qkv output); weight
// BF16 [N] or none; the output is BF16 [rows, N]. ``lanes`` is the thread count ATen's
// reduction gives a row (the caller derives it and falls back to torch where that is not one
// warp). Eager order: x.float() * rsqrt(mean(x^2) + eps), times (w.float() + weight_offset),
// rounded to BF16; a nonzero ``scale`` multiplies that in FP32 and rounds once more.
// ``rstd`` (optional, FP32 [rows]) receives each row's scale.
torch::Tensor rms_norm(torch::Tensor x, torch::Tensor weight, double weight_offset, double eps, int64_t lanes,
                       double scale, torch::Tensor rstd) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && (x.dim() == 2 || x.dim() == 3) && x.stride(-1) == 1,
              "x must be a BF16 [rows, N] or [tokens, heads, N] tensor with contiguous columns");
  const int64_t n = x.size(-1);
  const int64_t xstride = x.stride(0), hstride = x.dim() == 3 ? x.stride(1) : 0;
  const int64_t heads = x.dim() == 3 ? x.size(1) : 1;
  const int64_t rows = x.numel() / n;
  // rstd: optional FP32 [rows] to receive each row's scale (otherwise empty)
  const bool want_rstd = rstd.defined() && rstd.numel() > 0;
  TORCH_CHECK(!want_rstd || (rstd.is_cuda() && rstd.device() == x.device() && rstd.dtype() == torch::kFloat32 &&
                             rstd.is_contiguous() && rstd.numel() == rows),
              "rstd must be a contiguous FP32 [rows] tensor on x's device");
  const bool has_w = weight.defined() && weight.numel() > 0;
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 7) == 0 && (xstride & 3) == 0 && (hstride & 3) == 0,
              "x's rows must start 8-byte aligned (strides a multiple of 4 elements)");
  TORCH_CHECK(!has_w || (weight.is_cuda() && weight.device() == x.device() && weight.dtype() == torch::kBFloat16 &&
                         weight.is_contiguous() && weight.numel() == n &&
                         (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 7) == 0),
              "weight must be a contiguous BF16 [N] tensor on x's device");
  TORCH_CHECK(lanes == 32 || lanes == 64, "lanes must be 32 or 64");
  TORCH_CHECK(n % 4 == 0, "N must be a multiple of 4 (rows of whole float4s, as the kernel sums them)");
  torch::Tensor out = torch::empty({rows, n}, torch::TensorOptions().dtype(torch::kBFloat16).device(x.device()));
  if (rows == 0) return out;
  RmsNormParams p{reinterpret_cast<const __hip_bfloat16 *>(x.data_ptr()),
                  has_w ? reinterpret_cast<const __hip_bfloat16 *>(weight.data_ptr()) : nullptr,
                  reinterpret_cast<__hip_bfloat16 *>(out.data_ptr()),
                  want_rstd ? ptr<float>(rstd) : nullptr, xstride, hstride, static_cast<int>(heads), rows,
                  static_cast<int>(n),
                  static_cast<int>(lanes), static_cast<float>(rows) / static_cast<float>(rows * n),
                  static_cast<float>(weight_offset), static_cast<float>(eps), static_cast<float>(scale)};
  rms_norm_launch(p, rows, current_stream());
  return out;
}

// A decoder layer's boundary in one kernel (rms_norm.hip): y = norm_a(h), s = r + y, z = norm_b(s),
// h and r BF16 [rows, N] contiguous, each norm the one kernel's arithmetic with its weight (BF16
// [N] or none), offset and eps. Returns (z, s), both BF16 [rows, N].
std::tuple<torch::Tensor, torch::Tensor> rms_norm_add_norm(torch::Tensor h, torch::Tensor r, torch::Tensor w1,
                                                            double off1, double eps1, torch::Tensor w2, double off2,
                                                            double eps2, int64_t lanes) {
  const c10::cuda::CUDAGuard guard(h.device());
  TORCH_CHECK(h.is_cuda() && h.dtype() == torch::kBFloat16 && h.dim() == 2 && h.is_contiguous(),
              "h must be a contiguous BF16 [rows, N] tensor");
  TORCH_CHECK(r.is_cuda() && r.device() == h.device() && r.dtype() == torch::kBFloat16 && r.sizes() == h.sizes() &&
                  r.is_contiguous(),
              "r must be a contiguous BF16 [rows, N] tensor on h's device, h's shape");
  const int64_t rows = h.size(0), n = h.size(1);
  const bool has_w1 = w1.defined() && w1.numel() > 0, has_w2 = w2.defined() && w2.numel() > 0;
  for (const auto *w : {&w1, &w2}) {
    const bool has_w = w->defined() && w->numel() > 0;
    TORCH_CHECK(!has_w || (w->is_cuda() && w->device() == h.device() && w->dtype() == torch::kBFloat16 &&
                           w->is_contiguous() && w->numel() == n &&
                           (reinterpret_cast<uintptr_t>(w->data_ptr()) & 7) == 0),
                "a weight must be a contiguous BF16 [N] tensor on h's device");
  }
  TORCH_CHECK(lanes == 32 || lanes == 64, "lanes must be 32 or 64");
  TORCH_CHECK(n % 4 == 0 && (n >> 2) % lanes == 0 && (n >> 2) / lanes <= 32,
              "N must give each lane the same whole number of float4s, 32 at most");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(h.data_ptr()) & 7) == 0 && (reinterpret_cast<uintptr_t>(r.data_ptr()) & 7) == 0,
              "h and r must start 8-byte aligned");
  torch::Tensor z = torch::empty_like(h), s = torch::empty_like(h);
  if (rows == 0) return {z, s};
  RmsNormAddNormParams p{reinterpret_cast<const __hip_bfloat16 *>(h.data_ptr()),
                         reinterpret_cast<const __hip_bfloat16 *>(r.data_ptr()),
                         has_w1 ? reinterpret_cast<const __hip_bfloat16 *>(w1.data_ptr()) : nullptr,
                         has_w2 ? reinterpret_cast<const __hip_bfloat16 *>(w2.data_ptr()) : nullptr,
                         reinterpret_cast<__hip_bfloat16 *>(z.data_ptr()),
                         reinterpret_cast<__hip_bfloat16 *>(s.data_ptr()),
                         rows,
                         static_cast<int>(n),
                         static_cast<int>(lanes),
                         static_cast<float>(rows) / static_cast<float>(rows * n),
                         static_cast<float>(off1),
                         static_cast<float>(off2),
                         static_cast<float>(eps1),
                         static_cast<float>(eps2)};
  rms_norm_add_norm_launch(p, rows, current_stream());
  return {z, s};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("act_quant_amax", &w4a8_act_quant_amax,
        "pass 1 of the per-token INT8 quantizer (local amax, zero gsum; optionally into a column of an exchange buffer)");
  m.def("act_quant", &w4a8_act_quant,
        "pass 2 of the per-token INT8 quantizer (codes, scale, group sums; the amax as a vector or an all-reduced buffer)");
  m.def("act_quant_fused", &w4a8_act_quant_fused, "the fused per-token INT8 quantizer (large M)");
  m.def("gemm_stream", &w4a8_gemm_stream, "QAD W4A8 weight-streaming GEMM for M <= 64");
  m.def("gemm_tile", &w4a8_gemm_tile, "QAD W4A8 tile GEMM for M > 64 over a K slice (split: whole 256-group splits)");
  m.def("silu_mul", &silu_mul, "silu(gate) * up in the eager BF16 order");
  m.def("rms_norm", &rms_norm, "Muse Glimmer RMSNorm in one kernel, eager torch's arithmetic");
  m.def("rms_norm_add_norm", &rms_norm_add_norm,
        "a decoder layer's norm, residual add and norm in one kernel, eager torch's arithmetic");
}
