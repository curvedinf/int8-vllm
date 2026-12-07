# Qwen4-35B-A3B on MI100: union sparse attention for the QSA layers

Engineering report for the loop experiment `QWEN4_35B_QSA_UNION_SPARSE_ATTN_W6_W7_20261207`
(ledger row in `docs/recipes/surface_experiments_ledger.jsonl`). Workload W6:
16 distinct 40k-token prompts, 2k output tokens, all at once at C16; W7: eight
immediate and eight after 2 s. Hot steady state (731/962/495/731 MHz).

| Metric | Triton per-query kernel | Union kernel | Change |
| --- | --- | --- | --- |
| W6 total p50 (repeat-03) | 492.1 s | 392.3 s | -20.3% |
| W6 prefill phase | 353.0 s | 260.7 s | -26.1% |
| W6 TTFT p50 | 201.5 s | 141.8 s | -30% |
| W6 decode step | 170.4 ms | 164.5 ms | -3.5% |
| W7 total p50 (repeat-03) | 484.2 s | 389.2 s | -19.6% |
| W7 prefill phase | 355.8 s | 263.1 s | -26.1% |
| Sparse attention per QSA layer (prefill chunk) | 115 ms | 56-67 ms | -45% to -51% |
| Per 8192-token chunk, all layers | 2938 ms | 2153 ms | -27% |
| Greedy outputs vs control | - | 16/16 identical | - |

Decode steps interleave with the chunked prefills of the other requests, so
their step time improves with prefill even though the union path is prefill
only.

## What changed

The QSA sparse-attention kernel ran one program per query row with a
four-valid-row MFMA tile, dequantizing every selected K/V element per row.
Sixteen neighbouring query rows share most of their top-k (the union of their
selected four-token blocks is 942 blocks on the first chunk of a 40k prompt
and 1909 at 30k context, against 445 per query), so the new path, in
`int8-aiter` module `module_qsa_union` (`csrc/kernels/qsa_union_gfx908.cu`):

1. **Planner** (one block per sixteen rows): union of the group's blocks in a
   4096-slot shared-memory hash table with one bit per (query, token in
   block), each block resolved to its cache slot, compacted to (slots, two
   mask words, count). A group may straddle requests; the count's sign bit
   flags overflow.
2. **Attention** (one block per group, four wavefronts): the 64 Q rows (16
   tokens x 4 heads) sit in registers in MFMA A-operand layout. Each
   sixteen-key tile is dequantized once from int8 G128 into shared memory as
   fp16 (K rows 528 bytes apart, V transposed with 40-byte rows so the
   operand reads and stores spread over all 32 banks), and every wavefront
   computes masked scores, an online softmax over 32 keys and P.V with full
   16x16x16 MFMA tiles.

Routing: `qsa_union_paged_attention` in `vllm/models/qwen4_exp/amd/ops/qsa.py`,
used for prefill chunks (at least `VLLM_QSA_UNION_MIN_ROWS=256` rows and a
query length of 16 or more) when `VLLM_QSA_UNION` is not `0`. Decode and the
rare overflow case use the Triton kernel.

## Numerics

Per-element products are identical to the Triton kernel (round-to-nearest
fp16 dequant, fp16 Q.K, fp32 accumulation); the softmax tile order and the
summation groups differ. On randomized cases and the real selections the
outputs are bit-exact for single tiles and within one fp16 ulp otherwise
(max 0.125 on outputs of magnitude ~63). Moderate numerics change per the
2026-12-07 directive; PTQR will be redone for the optimized numerics.

## Microbenchmarks (idle card, aiter build, 1104-token pages)

| Selection | Planner | Attention | Triton |
| --- | --- | --- | --- |
| first chunk of a 40k prompt (942 blocks per group) | 0.90 ms | 6.39 ms | 26.4 ms |
| 30k context (1909 blocks per group) | 1.31 ms | 13.3 ms | 27.3 ms |

Kernel lessons are recorded in `gfx908_architecture.md`: the MFMA latency
that makes dependent chains run at a tenth of the pipe rate, the shared-memory
row strides that avoid bank conflicts, and the compiler behaviours (overlaid
`__shared__` arrays, miscompiled `break`) that shaped the kernel.

## Remaining headroom

Inside the attention kernel the MFMA phases are near the pipe rate, but each
tile pair still exposes the latency of its dependent loads (entry, then K/V)
and the mask words; an explicitly scheduled variant is written and awaits its
test. The indexer (28-33 ms per layer) is now the larger half of the QSA
attention time; a radix selector for its top-k is drafted.
