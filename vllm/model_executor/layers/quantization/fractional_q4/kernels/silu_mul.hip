// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// silu_mul.hip — the gate/up activation of the Muse Glimmer 1.5 MLP in Meta's eager order:
// the default epilogue of q4_zpf16_a8_gated_linear (_silu_mul with swiglu_fp32 False), which
// "matches its unfused linear followed by F.silu(gate) * up bit for bit": gate and up are BF16,
// silu(gate) is computed in FP32 as gate / (1 + exp(-gate)) and rounded to BF16, and the FP32
// product with up is rounded once more. vLLM's SiluAndMul skips the first rounding.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>

struct SiluMulParams {
  const __hip_bfloat16 *gate_up;   // [M][2F]: gate in the first F columns, up in the second
  __hip_bfloat16 *out;             // [M][F]
  int64_t f;
};

void silu_mul_launch(const SiluMulParams &p, int64_t m, hipStream_t stream);

#ifndef W4A8_DECLARATIONS_ONLY

// one element a thread (a row of any width)
__global__ void __launch_bounds__(256) silu_mul_kernel(const SiluMulParams p) {
  const int64_t m = blockIdx.y;
  const __hip_bfloat16 *row = p.gate_up + m * 2 * p.f;
  for (int64_t c = (int64_t)blockIdx.x * 256 + threadIdx.x; c < p.f; c += (int64_t)gridDim.x * 256) {
    const float g = __bfloat162float(row[c]);
    const float s = __bfloat162float(__float2bfloat16(g / (1.0f + expf(-g))));
    const float u = __bfloat162float(row[p.f + c]);
    p.out[m * p.f + c] = __float2bfloat16(s * u);
  }
}

typedef int v4si __attribute__((ext_vector_type(4)));

// Eight elements a thread in 16-byte pieces where the row allows (F a multiple of 8 and the gate,
// up and output rows 16-byte aligned): the same arithmetic an element, 2.3x the bytes a second
// (the scalar kernel's two-byte loads and stores).
__global__ void __launch_bounds__(256) silu_mul_kernel8(const SiluMulParams p) {
  const int64_t m = blockIdx.y;
  const __hip_bfloat16 *row = p.gate_up + m * 2 * p.f;
  for (int64_t c8 = (int64_t)blockIdx.x * 256 + threadIdx.x; c8 < p.f / 8; c8 += (int64_t)gridDim.x * 256) {
    const int64_t c = c8 * 8;
    const v4si g8 = *(const v4si *)(row + c), u8 = *(const v4si *)(row + p.f + c);
    const __hip_bfloat16 *g = (const __hip_bfloat16 *)&g8, *u = (const __hip_bfloat16 *)&u8;
    __hip_bfloat16 o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float gf = __bfloat162float(g[j]);
      const float s = __bfloat162float(__float2bfloat16(gf / (1.0f + expf(-gf))));
      o[j] = __float2bfloat16(s * __bfloat162float(u[j]));
    }
    *(v4si *)(p.out + m * p.f + c) = *(const v4si *)o;
  }
}

void silu_mul_launch(const SiluMulParams &p, int64_t m, hipStream_t stream) {
  // F a multiple of 8 makes the row stride (2F) and the up half's offset (F) 16-byte multiples
  const bool aligned = (p.f & 7) == 0 && (reinterpret_cast<uintptr_t>(p.gate_up) & 15) == 0 &&
                       (reinterpret_cast<uintptr_t>(p.out) & 15) == 0;
  if (aligned) {
    const dim3 grid((unsigned)((p.f / 8 + 255) / 256), (unsigned)m);
    hipLaunchKernelGGL(silu_mul_kernel8, grid, dim3(256), 0, stream, p);
    return;
  }
  const dim3 grid((unsigned)((p.f + 255) / 256), (unsigned)m);
  hipLaunchKernelGGL(silu_mul_kernel, grid, dim3(256), 0, stream, p);
}
#endif  // W4A8_DECLARATIONS_ONLY
