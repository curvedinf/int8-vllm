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

The FlyDSL port (same geometry, warmed interleaved timing): attention 5.68 ms
and 12.03 ms against the HIP kernel's 6.70 and 13.95 in the same process; the
FlyDSL planner is 1.5x slower than the HIP planner (1.55 / 1.92 ms), so the
serving path keeps the HIP planner by default (`VLLM_QSA_UNION_PLAN`).

Kernel lessons are recorded in `gfx908_architecture.md`: the MFMA latency
that makes dependent chains run at a tenth of the pipe rate, the shared-memory
row strides that avoid bank conflicts, and the compiler behaviours (overlaid
`__shared__` arrays, miscompiled `break`) that shaped the kernel.

## Memory alignment and residency against the MI100 hierarchy (measured)

The FlyDSL attention kernel (int8-aiter `gfx908_qsa_union_attn.py`, bit-exact
with the HIP kernel, 5.68 ms against 6.70 ms at the first-chunk density) was
profiled with rocprofv3 PMC counters on the first-chunk selection (113,811
tiles, 483 blocks of four wavefronts, 50 launches per pass; HIP numbers in
brackets). MI100: 8 shader engines x 15 CU, each CU four 16-lane SIMDs with
their own MFMA engine, 64 KiB VGPR and 64 KiB AGPR per SIMD, 64 KiB LDS and
16 KiB L1 per CU, 8 MiB L2, 32 GiB HBM2.

| Level | Traffic or occupancy per launch | Share of the 5.46 M cycles per CU | Verdict |
| --- | --- | --- | --- |
| HBM2 | 400k read + 218k write requests (26 + 14 MB at 64 B) | 7 GB/s, under 1% of bandwidth | irrelevant |
| L2 | 16.4 M requests = 1.05 GB at 64 B, 96.1% hit rate | 187 GB/s | ample; the whole 40k-token K/V of a layer is 22 MB, so the 48x re-read of it through L2 is the design's main memory trait |
| L1 (16 KiB) | every K/V byte is consumed once per read | streaming | no reuse to capture |
| LDS (64 KiB) | 40 KiB per block; ~38 KB moved per wave-tile (K and V read once per wavefront, 4x amplification); 56 instructions per wave-tile; bank conflicts 9 and unaligned stalls 0 per launch | 21% at 128 B/cycle (41% at 64) | layout is clean; the 4x read amplification and the 40 KiB footprint are the levers |
| VGPR / AGPR | 184 VGPR (HIP 240), 40 KiB LDS | one wave per SIMD, nine of ten wave slots empty | the occupancy limiter |
| VALU | 447 wave-instructions per wave-tile (16-lane SIMD: four cycles each) | 31% (HIP 25%) | not saturated |
| MFMA | 32 instructions per wave-tile, 512 MACs/cycle/CU | 18% (HIP 14%) | not saturated |

No unit is near its bandwidth or issue limit: the kernel is bound by the
per-wavefront dependency chain (scores -> softmax -> P through LDS -> P.V ->
staging -> barrier), with roughly 45% of each wavefront's cycles idle. Two
consequences for alignment work: the 544-byte cache row (16 B aligned, not
64 B) costs nothing because K and V of a row share L2 sectors and L2 absorbs
the re-reads; and faster staging arithmetic alone cannot help much (the
staging already overlaps nothing, see below). What can help, in order:

1. **Occupancy.** Two blocks per CU need at most 128 VGPRs and 32 KiB LDS per
   block. The pair double-buffering costs 40 KiB; a single-buffered tile
   loop needs 21 KiB (one K and one V tile plus the P stage), and the live
   state shrinks with it (one raw tile, one dequantized tile). That trades
   per-block overlap for thread-level parallelism, which the idle wave slots
   can turn into latency hiding. This is the next kernel iteration.
2. **LDS read amplification.** With two wavefronts per group holding 32 Q
   rows each, the 32x32x8 MFMA reads each K and V tile twice instead of four
   times (4x fewer bytes per key) and halves the MFMA issue count; the
   softmax then covers 16 rows per lane (4x the exponentials and lane
   exchanges per wavefront, 2x per group). Worth trying after occupancy, as
   it also needs one wave per SIMD (Q alone is 64 VGPRs).
3. **Softmax VALU.** gfx908 has no `v_exp2_f32`, so each exponential is a
   1/16-rate `v_exp_f32`; twelve per lane per pair. Updates over 64 keys
   would cut the rescales and exchanges by half but need four K/V tiles in
   LDS (78 KiB), which does not fit with the current footprint.

Measured negative results on this kernel: a software-pipelined loop (next
pair's K/V dequantized under the score MFMAs, stores split after the score
and P.V barriers, early raw loads, LDS-only barriers) stayed bit-exact but
needed 255 VGPRs against 184 and ran at 6.05-6.12 ms; on the committed
structure, issuing the next pair's raw loads before the score work costs
4% (5.96 ms) because of the longer live ranges. The indexer (28-33 ms per
layer) remains the larger half of the QSA attention time; a radix selector
for its top-k is drafted.
