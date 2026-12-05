# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import numpy as np
from safetensors.numpy import load_file, save_file

from scripts.qwen4_tp3_layout import (
    EXPERT_GROUP,
    GATE_UP,
    GDN_KEY,
    GDN_QKV,
    GDN_VALUE,
    KV,
    QUERY,
    copy_grid,
    prepare,
)


def _expand(data, order, axis=0, fill=0):
    shape = list(data.shape)
    shape[axis] = shape[axis] // (max(order) + 1) * len(order)
    new = np.empty(shape, dtype=data.dtype)
    copy_grid(data, new, axis, order, fill)
    return new


def test_three_query_shards_keep_gqa_and_output_gate():
    # The target interleaves one gate per query head. Only the matching real
    # queries can contribute to the row-parallel output projection.
    rng = np.random.default_rng(1)
    qg = rng.normal(size=(16, 2, 4))
    k, v = rng.normal(size=(2, 2, 4))
    output = rng.normal(size=(3, 16, 4))

    def attended(q_gate, keys, values):
        query, gate = q_gate[:, 0], q_gate[:, 1]
        return np.sum(query * keys, axis=-1, keepdims=True) * values * gate

    ref = attended(qg, k.repeat(8, axis=0), v.repeat(8, axis=0))
    expect = np.einsum("yhd,hd->y", output, ref)
    new_qg, new_k, new_v, new_out = (
        _expand(qg, QUERY),
        _expand(k, KV),
        _expand(v, KV),
        _expand(output, QUERY, 1),
    )
    results = []
    for rank in range(3):
        rows = slice(rank * 8, (rank + 1) * 8)
        pieces = attended(new_qg[rows], new_k[rank], new_v[rank])
        results.append(np.einsum("yhd,hd->y", new_out[:, rows], pieces))
        assert np.any(pieces)
    np.testing.assert_allclose(sum(results), expect)


def test_tp3_packed_qkv_and_expert_ranges():
    qkv = np.arange(64)
    q, k, v = np.split(_expand(qkv, GDN_QKV, fill=-1), (18, 36))
    reference_q, reference_k, reference_v = np.split(qkv, (16, 32))
    for rank in range(3):
        ks = slice(6 * rank, 6 * rank + 6)
        vs = slice(12 * rank, 12 * rank + 12)
        assert all((k[ks] - q[ks])[q[ks] >= 0] == 16)
        for key_head, value_pair in zip(q[ks], v[vs].reshape(-1, 2)):
            np.testing.assert_equal(
                value_pair,
                [-1, -1] if key_head == -1 else [32 + 2 * key_head, 33 + 2 * key_head],
            )
    for actual, expected in ((q, reference_q), (k, reference_k), (v, reference_v)):
        np.testing.assert_array_equal(actual[actual != -1], expected)
    np.testing.assert_array_equal(q, _expand(reference_q, GDN_KEY, fill=-1))
    np.testing.assert_array_equal(v, _expand(reference_v, GDN_VALUE, fill=-1))
    # Each half and the down projection must contain the same logical G128 groups.
    gate, up = np.split(_expand(np.arange(8), GATE_UP, fill=-1), 2)
    np.testing.assert_array_equal(gate, EXPERT_GROUP)
    np.testing.assert_array_equal(up[gate >= 0], gate[gate >= 0] + 4)
    for rank in range(3):
        assert np.any(gate[rank * 2 : rank * 2 + 2] >= 0)


def test_draft_safetensors_padding_and_idempotent_export(tmp_path):
    source = tmp_path / "trained"
    source.mkdir()
    (source / "config.json").write_text(
        json.dumps(
            dict(
                architectures=["DFlash2DraftModel"],
                hidden_size=2048,
                num_attention_heads=16,
                num_key_value_heads=2,
                head_dim=128,
                vocab_size=248320,
            )
        )
    )
    (source / "ptqr.json").write_text("{}")
    prefix = "layers.0.self_attn."
    arrays = {
        prefix + "q_proj.qweight": np.arange(64, dtype=np.int32).reshape(2, 32),
        prefix + "q_proj.qzeros": np.arange(16, dtype=np.int32).reshape(1, 16),
        prefix + "o_proj.scales": np.arange(32, dtype=np.float16).reshape(16, 2),
        prefix + "v_proj.scales": np.arange(4, dtype=np.float16).reshape(1, 4),
        "fc.weight": np.arange(4, dtype=np.float16),
    }
    save_file(arrays, source / "model.safetensors", metadata={"format": "pt"})
    cache = tmp_path / "derived"
    dest = prepare(source, cache)
    assert dest.parent == cache and prepare(source, cache) == prepare(dest) == dest
    cfg = json.loads((dest / "config.json").read_text())
    assert (
        cfg["num_attention_heads"],
        cfg["num_key_value_heads"],
        cfg["vocab_size"],
    ) == (24, 3, 248320)
    result = load_file(dest / "model.safetensors")
    np.testing.assert_array_equal(result["fc.weight"], arrays["fc.weight"])
    for i, old in enumerate(QUERY):
        qw = result[prefix + "q_proj.qweight"][:, 2 * i : 2 * i + 2]
        qz = result[prefix + "q_proj.qzeros"][:, i]
        sc = result[prefix + "o_proj.scales"][i]
        if old >= 0:
            np.testing.assert_array_equal(
                qw, arrays[prefix + "q_proj.qweight"][:, 2 * old : 2 * old + 2]
            )
            np.testing.assert_array_equal(qz, arrays[prefix + "q_proj.qzeros"][:, old])
            np.testing.assert_array_equal(sc, arrays[prefix + "o_proj.scales"][old])
        else:
            assert (qw.view(np.uint8) == 128).all() and (qz.view(np.uint8) == 127).all()
            assert (sc == 1).all()
    np.testing.assert_array_equal(
        result[prefix + "v_proj.scales"], [[0, 1, 2, 3, 2, 3]]
    )
