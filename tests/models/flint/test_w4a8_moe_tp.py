# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flint's W4A8 MoE must sum shared and routed contributions from all TP ranks."""

import pytest
import torch
import torch.nn.functional as F

from tests.utils import multi_gpu_marks
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.quantization.hy4_neuqi import HY4NeUQIConfig
from vllm.models.flint.configs import FlintConfig
from vllm.models.flint.model import FlintSparseMoeBlock
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

pytestmark = multi_gpu_marks(num_gpus=4)


def _fill_projection(layer, prefix, value):
    # Every nibble encodes one. A zero point of two gives a negative weight.
    getattr(layer, prefix + "weight").fill_(0x11)
    getattr(layer, prefix + "weight_scale").fill_(abs(value))
    getattr(layer, prefix + "weight_zero").fill_(2 if value < 0 else 0)


@torch.inference_mode()
def _check_rank(rank, port):
    tp = 4
    torch.cuda.set_device(rank)
    torch.set_default_dtype(torch.float16)
    config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=tp))
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=tp,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
        )
        try:
            initialize_model_parallel(tensor_model_parallel_size=tp)
            with torch.device(f"cuda:{rank}"):
                model = FlintConfig(num_experts=8)
                prefix = "model.layers.2.mlp"
                quant = HY4NeUQIConfig(
                    {
                        f"{prefix}.{name}": 4
                        for name in (
                            "shared_expert.gate_up_proj",
                            "shared_expert.down_proj",
                            "experts",
                        )
                    }
                )
                block = FlintSparseMoeBlock(model, quant, prefix=prefix)
                block.gate.weight.zero_()
                shared = block.shared_expert
                routed = block.experts.routed_experts
                _fill_projection(shared.gate_up_proj, "", 1 / model.hidden_size)
                _fill_projection(routed, "w13_", 1 / model.hidden_size)
                shared_width = model.shared_expert_intermediate_size // tp
                routed_width = model.moe_intermediate_size // tp
                # The first two shared partials cancel. Adding routed values
                # to them locally would round away small contributions in fp16.
                shared_gains = (1024, -1024, 2, 4)
                routed_gains = (0.125, 0.25, 0.5, 1)
                _fill_projection(
                    shared.down_proj, "", shared_gains[rank] / shared_width
                )
                _fill_projection(routed, "w2_", routed_gains[rank] / routed_width)
                for layer in (shared.gate_up_proj, shared.down_proj, routed):
                    layer.quant_method.process_weights_after_loading(layer)

                for rows in (1, 5):
                    x = torch.arange(1, rows + 1).half()[:, None]
                    x = x.expand(rows, model.hidden_size).contiguous()
                    with set_forward_context(None, config, num_tokens=rows):
                        out = block(x)
                    # Each gate and up projection returns x. All routed experts
                    # are identical, and their normalized routing weights sum to 1.
                    expected = (
                        F.silu(x.float()) * x * (sum(shared_gains) + sum(routed_gains))
                    )
                    torch.testing.assert_close(
                        out.float(), expected, atol=0, rtol=0.002
                    )
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="MI100 W4A8 kernels")
def test_w4a8_moe_tp4(monkeypatch):
    from vllm.platforms.rocm import on_gfx908

    if not on_gfx908():
        pytest.skip("MI100 W4A8 kernels")
    monkeypatch.setenv("VLLM_GFX908_SHARED_OVERLAP", "1")
    torch.multiprocessing.spawn(_check_rank, args=(get_open_port(),), nprocs=4)
