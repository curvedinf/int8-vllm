// PROTOTYPE bindings: the four-half-block streaming GEMM next to the original, for a bit-for-bit test.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#define W4A8_STREAM4_DECLARATIONS_ONLY
#include "w4a8_stream4.hip"

namespace {
hipStream_t current_stream() { return at::cuda::getCurrentCUDAStream(); }
template <typename T> T *ptr(const torch::Tensor &t) { return reinterpret_cast<T *>(t.data_ptr()); }
void check_dev(const torch::Tensor &t, const torch::Device &dev, c10::ScalarType dt, const char *what) {
  TORCH_CHECK(t.is_cuda() && t.device() == dev, what, " must be on the layer's CUDA device");
  TORCH_CHECK(t.dtype() == dt, what, ": wrong dtype");
}
}  // namespace

torch::Tensor w4a8_gemm_stream_orig(torch::Tensor codes_t, torch::Tensor scale, torch::Tensor gsum, torch::Tensor weight_packed,
                                    torch::Tensor so, int64_t k0, int64_t split, int64_t mt) {
  const c10::cuda::CUDAGuard guard(codes_t.device());
  const auto dev = codes_t.device();
  const int64_t M = codes_t.size(0), L = codes_t.size(1), N = weight_packed.size(0);
  const int64_t hi0 = (k0 / 128) & 1, groups = (L / 128 + hi0 + 1) / 2;
  const int64_t s = std::min<int64_t>(split, groups), gps = (groups + s - 1) / s, used = (groups + gps - 1) / gps;
  torch::Tensor y = torch::empty({M, N}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
  torch::Tensor part;
  W4A8StreamParams p{};
  p.X = ptr<int8_t>(codes_t); p.AS = ptr<__half>(scale); p.W = ptr<uint8_t>(weight_packed);
  p.SO = reinterpret_cast<const uint32_t *>(so.data_ptr()); p.ASUM = ptr<int32_t>(gsum);
  p.Y = reinterpret_cast<__hip_bfloat16 *>(y.data_ptr());
  if (used > 1) {
    part = torch::zeros({used, M, N}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    p.PART = ptr<float>(part);
  }
  p.M = (int)M; p.N = (int)N; p.G = (int)groups; p.nhb = (int)(L / 128);
  p.wstride = (int)weight_packed.size(1); p.stride = (int)L; p.hi0 = (int)hi0; p.gps = (int)gps;
  p.K0h = 0;
  w4a8_stream_launch(p, (int)mt, (int)used, current_stream());
  return y;
}

torch::Tensor w4a8_gemm_stream4(torch::Tensor codes_t, torch::Tensor scale, torch::Tensor gsum, torch::Tensor weight_packed,
                                    torch::Tensor so, int64_t k0, int64_t split, int64_t mt) {
  const c10::cuda::CUDAGuard guard(codes_t.device());
  const auto dev = codes_t.device();
  const int64_t M = codes_t.size(0), L = codes_t.size(1), N = weight_packed.size(0);
  const int64_t hi0 = (k0 / 128) & 1, groups = (L / 128 + hi0 + 1) / 2;
  TORCH_CHECK(mt == 1 || mt == 2 || mt == 4, "row tile count must be 1, 2 or 4");
  TORCH_CHECK(M <= 16 * mt, "M exceeds the row tile");
  const int64_t s = std::min<int64_t>(split, groups), gps = (groups + s - 1) / s, used = (groups + gps - 1) / gps;
  torch::Tensor y = torch::empty({M, N}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
  torch::Tensor part;
  W4A8StreamParams p{};
  p.X = ptr<int8_t>(codes_t); p.AS = ptr<__half>(scale); p.W = ptr<uint8_t>(weight_packed);
  p.SO = reinterpret_cast<const uint32_t *>(so.data_ptr()); p.ASUM = ptr<int32_t>(gsum);
  p.Y = reinterpret_cast<__hip_bfloat16 *>(y.data_ptr());
  if (used > 1) {
    part = torch::zeros({used, M, N}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    p.PART = ptr<float>(part);
  }
  p.M = (int)M; p.N = (int)N; p.G = (int)groups; p.nhb = (int)(L / 128);
  p.wstride = (int)weight_packed.size(1); p.stride = (int)L; p.hi0 = (int)hi0; p.gps = (int)gps;
  p.K0h = 0;
  w4a8_stream4_launch(p, (int)mt, (int)used, current_stream());
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_stream4", &w4a8_gemm_stream4, "the four-half-block streaming GEMM (prototype)");
  m.def("gemm_stream_orig", &w4a8_gemm_stream_orig, "the committed streaming GEMM");
}
