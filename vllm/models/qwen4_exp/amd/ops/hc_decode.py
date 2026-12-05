# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx908 hyperconnection projection with the scaled SiLU in its epilogue."""

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)


@triton.jit
def _hc_down_project(
    x,
    weight,
    output,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for block in range(WIDTH // BLOCK_K):
        a = tl.load(
            x + row[:, None] * WIDTH + k[None, :] + block * BLOCK_K,
            mask=row[:, None] < ROWS,
            other=0,
        )
        b = tl.load(
            weight + col[:, None] * WIDTH + k[None, :] + block * BLOCK_K,
            mask=col[:, None] < COLS,
            other=0,
        )
        acc = tl.dot(a, tl.trans(b), acc)
    # The checkpoint's SiLU consumes the rounded projection, scaled by 1/4.
    scaled = acc.to(tl.float16).to(tl.float32) * 0.25
    result = tl.where(col[None, :] < 256, scaled * tl.sigmoid(scaled), acc)
    tl.store(
        output + row[:, None] * COLS + col[None, :],
        result,
        mask=(row[:, None] < ROWS) & (col[None, :] < COLS),
    )


def _hc_decode_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if (
        x.ndim != 2
        or x.shape[1] != 8192
        or not 8 <= x.shape[0] <= 128
        or weight.shape != (272, 8192)
        or x.device != weight.device
        or not x.is_cuda
        or x.dtype != torch.float16
        or weight.dtype != x.dtype
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        raise ValueError(
            "Qwen4 decode projection requires contiguous FP16 [8..128, 8192] "
            "input and [272, 8192] weights on one GPU"
        )
    logger.info_once("Using gfx908 Qwen4 single-pass hyperconnection projection.")
    rows, width = x.shape
    cols = weight.shape[0]
    output = x.new_empty((rows, cols))
    _hc_down_project[(triton.cdiv(rows, 16), triton.cdiv(cols, 32))](
        x, weight, output, rows, cols, width, 16, 32, 64, num_warps=2, num_stages=1
    )
    return output


def _hc_decode_projection_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="qwen4_exp_hc_decode_projection",
    op_func=_hc_decode_projection,
    fake_impl=_hc_decode_projection_fake,
)


def hc_decode_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project verifier rows to 256 scaled SiLU values and four injection logits."""
    return torch.ops.vllm.qwen4_exp_hc_decode_projection(x, weight)
