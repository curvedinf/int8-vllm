import torch, os
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
using h4 = _Float16 __attribute__((ext_vector_type(4)));
using v4f = float __attribute__((ext_vector_type(4)));
// mode 0: B from registers (loaded once). mode 1: B from LDS, all 16 reads hoisted. mode 2: B from LDS just-in-time.
// chains: independent accumulators (k % chains).
template <int MODE, int CH>
__global__ void __launch_bounds__(256, 1) k(float* out, const h4* src, int iters) {
    __shared__ __align__(16) h4 tile[16 * 256];
    const int lane = threadIdx.x & 63;
    for (int i = threadIdx.x; i < 16 * 256; i += 256) tile[i] = src[i];
    h4 breg[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) breg[j] = src[lane + j * 64];
    __syncthreads();
    v4f c[CH];
    #pragma unroll
    for (int j = 0; j < CH; ++j) c[j] = v4f{0.f, 0.f, 0.f, 0.f};
    for (int it = 0; it < iters; ++it) {
        if (MODE == 0) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) c[j % CH] = __builtin_amdgcn_mfma_f32_16x16x16f16(breg[0], breg[j], c[j % CH], 0, 0, 0);
        } else if (MODE == 1) {
            h4 kb[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) kb[j] = tile[(lane & 15) * 256 + j * 16 + (lane >> 4) * 4];
            #pragma unroll
            for (int j = 0; j < 16; ++j) c[j % CH] = __builtin_amdgcn_mfma_f32_16x16x16f16(breg[0], kb[j], c[j % CH], 0, 0, 0);
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const h4 kb = tile[(lane & 15) * 256 + j * 16 + (lane >> 4) * 4];
                c[j % CH] = __builtin_amdgcn_mfma_f32_16x16x16f16(breg[0], kb, c[j % CH], 0, 0, 0);
            }
        }
    }
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < CH; ++j) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
    if (s == 12345.f) out[threadIdx.x] = s;
}
template <int MODE, int CH>
void launch(float* out, const h4* src, int blocks, int iters, hipStream_t st) { k<MODE, CH><<<blocks, 256, 0, st>>>(out, src, iters); }
void run(torch::Tensor out, torch::Tensor src, int64_t blocks, int64_t iters, int64_t mode, int64_t chains) {
    auto st = at::cuda::getCurrentCUDAStream().stream();
    float* o = out.data_ptr<float>(); const h4* s = reinterpret_cast<const h4*>(src.data_ptr<at::Half>());
    int b = (int)blocks, it = (int)iters;
    if (mode == 0 && chains == 1) launch<0, 1>(o, s, b, it, st); else if (mode == 0 && chains == 4) launch<0, 4>(o, s, b, it, st); else if (mode == 0 && chains == 8) launch<0, 8>(o, s, b, it, st);
    else if (mode == 1 && chains == 1) launch<1, 1>(o, s, b, it, st); else if (mode == 1 && chains == 4) launch<1, 4>(o, s, b, it, st); else if (mode == 1 && chains == 8) launch<1, 8>(o, s, b, it, st);
    else if (mode == 2 && chains == 1) launch<2, 1>(o, s, b, it, st); else if (mode == 2 && chains == 4) launch<2, 4>(o, s, b, it, st); else if (mode == 2 && chains == 8) launch<2, 8>(o, s, b, it, st);
}
'''
os.makedirs("/tmp/mfma_bench3", exist_ok=True)
mod = load_inline(name="mfma_chain3", cpp_sources="void run(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);", cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3"], build_directory="/tmp/mfma_bench3")
src_t = torch.randn(16 * 256 * 4, device="cuda").half(); out = torch.zeros(256, device="cuda")
for mode, name in ((0, "B in regs"), (1, "B LDS hoisted"), (2, "B LDS jit")):
    for ch in (1, 4, 8):
        for _ in range(2): mod.run(out, src_t, 483, 2000, mode, ch)
        torch.cuda.synchronize(); s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); mod.run(out, src_t, 483, 2000, mode, ch); e.record(); torch.cuda.synchronize(); ms = s.elapsed_time(e)
        per_cu_ns = ms * 1e6 / (2000 * 16 * 4) / (483 / 120)
        print(f"{name:14s} chains={ch}: {ms:7.2f} ms -> {per_cu_ns:5.2f} ns per wavefront-MFMA per CU = {4096 / (per_cu_ns * 1e-9) / 1e9:5.0f} GMAC/s/CU")
