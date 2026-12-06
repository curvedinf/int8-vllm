# Paiton Qwen4-35B release evaluation (2026-12-05)

Evaluated `Eliovp-BV/paiton-vllm-plugin` tag `qwen4-35b-a3b-rocm10-vllm029-20261205-r1` (commit `626aaf7`, Apache-2.0) against our Qwen4 profile in `docs/mi100_decode_opt/qwen4_decode_fusion.md`. The release is one R9700 (gfx1201) at 300 W: 284.9 tok/s C1, 668.6 at C8, prefill ~8.8k tok/s. Ours: 4x MI100 at 105 W, 57.6 C1, 286.6 at C16, cold-2k prefill 4.6-5.0k.

**Non-transferable:** the Qwen4 HIP kernels and `engine-profile.json` exist only inside the image ("compiler source and generated implementation source are not distributed"); plugin arches are gfx942/950/1200/1201, not gfx908. The public tree holds launchers plus the Qwen3.8 vendored adapters, whose docstrings document the techniques and measurements.

**User directive (2026-12-05): reject everything that reduces fidelity.** Filtered result:

Kept (fidelity-neutral):
1. Batch-dependent proposal count (Paiton: 5 tokens at <=4 requests, 3 at 5-8). Six-hour study, C16: NS=5 vs NS=7 gave 261 vs 232 tok/s aggregate, step 127.2 vs 155.6 ms, tokens/step 2.17 vs 2.21, and `identical_greedy_output_sequences` 16/16 for both arms (`logs/qwen4-tp4-optimization/compare-p3-control-p3-gdn-ns{5,7}.json`). NS=7 was chosen on W1 p95. A concurrency-dependent NS schedule is untested.
2. Fused GDN prefill chunk-scan (3 of 5 FLA Triton kernels -> one, recurrent state in MFMA accumulators). On gfx908 `_resolve_gdn_prefill_backend` returns `triton` (FlyDSL is `on_mi3xx()` only); GDN is 29% of prefill. Same mathematics, new accumulation order: gate it like the hyperconnection split-K kernel. Needs a gfx908 HIP kernel; `csrc/gdn/fused_gdn_decode_kernel_rocm.cu` is the decode precedent.
3. Host-memory `embed_tokens` via zero-copy pinned table (`paiton_host_embed.py`, asserts `torch.equal` on the view). Bit-identical; frees the embedding shard for KV.
4. Warm every request count before ready (our `mi100-serve.sh` has none; AITER JIT is lazy).
5. VRAM headroom cap after warm-up (we saw 18.3 GiB GTT-evicted on one card in `qwen4_packed_int4_prefill.md`). No numeric effect; capped allocations fail instead of spilling.

Rejected (fidelity):
- 3-bit experts, mixed 3/4-bit: their KL 0.035 -> 0.059 vs the 16-bit model.
- INT2 LM head + rerank: approximates the head; only argmax / gated top-k support is guaranteed.
- Merge `in_proj_qkvz` + `in_proj_ba`: in the deployed checkpoint `in_proj_a/b` are BF16 with no scale tensors (recurrent gates kept at release precision) while `in_proj_qkv/z` are U8 W4A8; merging requires quantizing the gates.
- Lazy GDN state snapshots (2+SPEC -> 3 pages): replaces the candidate snapshot with a replayed state; no exactness evidence in the public source. Capacity lever only.

Ruled out on other grounds: fp8 QSA KV (no FP8 MFMA on gfx908, same bytes as int8_block_g128); AR overlap at prefill (Paiton measured -3.5 to -5.6%); AR+norm+quant fusion (our E3 was TPOT-neutral); composite top-k (we use the AITER sampler); PDK attention is dense GQA only, no public sparse/hyperconnection code.

Not evaluated: the plugin's `paiton_vllm_plugin/inkling2/amd/` module (17 files) for Inkling 2 Mini.
