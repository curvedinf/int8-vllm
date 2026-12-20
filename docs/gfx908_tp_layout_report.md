# Parallel layout on four MI100s: what a collective costs, and how to split a model

Engineering report for the int8-vllm fork (`curvedinf/int8-vllm`), 2026-12-20. Four MI100
(gfx908) over XGMI at the 105 W cap, torch 2.11.0+rocm7.1 with the 7.2 runtime override.
Measurements come from Muse Glimmer 1.5 30B INT4 (recipe `glimmer15`, hidden 6656,
intermediate 19968, 52 layers) and from the scripts in `benchmarks/parallel_layout/`; the
served numbers are ledger rows `GLIMMER15_*` in `docs/recipes/surface_experiments_ledger.jsonl`.

The question was whether the model should be split differently so that all-reduce latency
drops: which tensors and operations to shard width-wise (tensor parallel), which to treat
data-parallel (each GPU whole weights, its own rows or requests), and how to split
depth-wise. The answer for this model is measured below; the rules at the end are what a
new model should start from.

## 1. What the step is made of

`VLLM_STEP_TIMELINE=1` cuts the captured forward into pieces at named points and times them
with ordinary events between graph replays (in-graph events cannot be queried on this
stack, and `clock64()` is a per-CU counter). At W1 (agent workload), C32, a shared 44k
prefix, NS=3, 128 rows per step, per rank:

| section | ms per forward | of which |
|---|---|---|
| attention | 92 | the q4 K/V kernel of the 13 global layers: 6.5 ms per layer-call at C32 and 44k (64 K/V splits per sequence, as served); issue-bound, ~6.8 32-token tiles per microsecond per rank under load |
| the five GEMM sections | 126 | ~70 ms of GEMM kernels, the rest quantizers and collectives |
| qk-norm and RoPE | 8 | |
| norms and residual adds | 14 | |
| collectives, measured alone (`coll_shapes.py`) | 8 | 2 row-amax exchanges + 2 all-reduces per layer: 153 us |

Outside the forward graph: the drafter ~35 ms, the sampler ~5-7 ms. The collectives are 3%
of a ~250 ms decode step. At prefill (2048 rows) each all-reduce is 26 MiB and takes 0.91 ms:
97 ms of a 1.44 s chunk, 7%.

## 2. The fabric and the collectives at these shapes

`rocm-smi --showtopo`: every pair of GPUs is one XGMI hop (weight 15, one hive, 3 XGMI
io-links per GPU, PCIe to the host at 32 GB/s). P2P is enabled on every pair. RCCL moves
256 MB from one GPU to the next at **85.5 GB/s**: that is the fabric's rate on this machine,
and the custom all-reduce reaches it (78 MB per rank in 0.91 ms).

In a captured graph, per call, four ranks (`coll_shapes.py`, `custom_agrs_check.py`):

| operation | bytes | custom, XGMI one-shot | RCCL |
|---|---|---|---|
| all-reduce [128, 6656] BF16 (a row-parallel linear's output, decode) | 1.62 MiB | **62 us** | 377 us |
| all-reduce [2048, 6656] BF16 (the same at prefill) | 26 MiB | **912 us** | 2,850 us |
| row-amax exchange of a K-sharded quantized linear, as served (copy + custom all-reduce + max) | 512 B | **15 us** | 235 us (all-gather + max) |
| reduce-scatter [128, 6656] -> [32, 6656] | 1.62 MiB in | **34 us** | 260 us |
| all-gather [32, 6656] -> [128, 6656] | 0.41 MiB in | **66 us** | 247 us |
| all-to-all [32, 4992] BF16 (RCCL only) | 0.95 MiB in | none | 234 us |
| reduce-scatter / all-gather at the 2048-row shapes | 26 / 6.5 MiB in | capped (16 MiB / 2 MiB) | 615 / 541 us |

Three facts follow. The custom all-reduce is at the fabric's rate: no implementation makes
a 26 MiB all-reduce faster, only fewer bytes can. RCCL has a latency of roughly 250 us per
call here, so a design that replaces one collective by several smaller ones loses unless
they run on the custom path. And until this report the custom one-shot all-gather and
reduce-scatter never ran on ROCm: both are built and were eligible (full mesh, within
limits), but gated on `current_platform.is_cuda()`, which the ROCm platform does not
report. The gate now reads `is_cuda_alike()`. Both kernels were checked on four ranks in
BF16, FP16 and FP32: the all-gather reproduces RCCL's result bit for bit, and the
reduce-scatter equals the rank-order FP32 sum rounded once (RCCL's all-reduce does not: it
is up to one BF16 unit away from the exact sum). `tests/distributed/` cannot run them here
(the venv has no `ray`); the checks are `benchmarks/parallel_layout/custom_agrs_check.py`.

## 3. What each way of splitting a linear costs

A linear Y = X W with M rows, N outputs, K inputs, weights W bytes, on TP ranks:

| split | weights per rank | GEMM work per rank | collectives per call | rows each rank needs |
|---|---|---|---|---|
| N-sharded (column-parallel) | W / TP | M x (N/TP) x K | none | all |
| K-sharded (row-parallel) | W / TP | M x N x (K/TP) | all-reduce of the output (M x N x dtype bytes); with per-token quantization also the row-amax exchange | all |
| replicated, rows split (data-parallel) | W | (M/TP) x N x K | none inside; the rows must arrive complete and leave for everyone: a reduce-scatter before, an all-gather after | its own |

Two things decide, and both were measured on one glimmer15 layer
(`sp_layer_proto.py`, per rank, in a graph, 128 rows):

**An N-sharded linear cannot be row-split.** It needs every row on every rank, because
each rank holds only its columns of W. After an all-to-all each rank holds its own rows
with all intermediate columns, but a down projection sharded by output columns can then
produce only its own rows x its own columns. A layer whose GEMMs are N-sharded stays at
"M rows on every rank" for them.

**A K-sharded linear versus the same linear replicated on a rank's own rows** (o_proj,
[128 x 1024] @ [1024 x 6656] per rank today against [32 x 4096] @ [4096 x 6656]):

| | per rank | numerics against one card |
|---|---|---|
| today: amax exchange + tile GEMM 64 us + all-reduce 62 us | 167 us | not the one-card value: 4.5-5.0e-3 of the maximum (the BF16 all-reduce of partial sums) |
| data-parallel: weight-streaming GEMM on 32 rows + reduce-scatter 34 us + all-gather 66 us | 195 us | **bit-identical** to one card, at 128 rows and at 32 |

So for this layer the trade is even in time and better in numerics, and the layer as a
whole is even too: today 611 us, attention block data-parallel 611 us (the MLP's 375 us
are untouched). The GEMM on a quarter of the rows with the whole weight is not cheaper
than the shard on all rows (95 against 64 us): at M = 128 the tile kernel is bound by
each block's latency, not by arithmetic, and the weight-streaming kernel on 32 rows is
bound by reading 13.6 MB.

**Depth-wise** (layer L on GPU L mod 4, output broadcast) serialises what TP does in
parallel: each layer's GEMM runs at full width on one GPU and the other three wait. For a
30B model whose every layer fits four ways it is dominated by TP; it only pays when a
single layer's weights do not fit one GPU, which is not the case for anything served here.

## 4. Strategies tried on glimmer15

| strategy | result |
|---|---|
| TP4, custom all-reduce over XGMI (the recipe) | decode ~250 ms a step: collectives 3%; prefill 7% |
| RCCL instead of the custom path | 4-6x slower per collective: refused |
| attention block data-parallel over requests (replicated qkv+gate and o_proj, 2.2 GB per rank), MLP as today, reduce-scatter + all-gather around the block | same step time in the layer prototype (611 = 611 us); o_proj bit-identical to one card. Not adopted for speed. |
| every linear row-split, operands by all-to-all | structurally impossible for the N-sharded gate_up and qkv (section 3); the transpositions would also be RCCL at ~235 us each |
| custom one-shot all-gather and reduce-scatter on ROCm | enabled (the platform gate); 4-7x faster than RCCL at the decode shapes; exact. Adopted: it changes nothing in this recipe's default path and removes the RCCL fallback wherever a model all-gathers or reduce-scatters |
| whole-model replicas (DP4 x TP1) | not measured for this model: each GPU would hold all 16 GiB of weights and stream them every step (68 ms at the 250 GB/s the streaming kernel reaches today), against 8 ms of collectives at TP4. The lever exists (`LAYOUT=dp4`, `tp2dp2`) for models where it is right |

The conclusion for glimmer15: keep TP4. Its step is bound by the attention kernel (92 ms),
the GEMM kernels (~70 ms) and the drafter (35 ms), none of which a different split of the
weights changes. The largest lever found on the way is not a split: the q4 attention
kernel's tile loop (1,439 instructions per wavefront per 32-token tile, 40 of them MFMA)
holds it at about 6.8 tiles per microsecond per rank under load. Its 64 K/V splits are
already on in serving (the backend's 3D mode), pipelining the loop is 15, 21 and 24% slower
(`num_stages` 2, 3, 4), and
a shared-prefix pass would not reduce the tile visits, since each program already applies
one K/V tile to 32 rows.

## 5. How to architect a new model's split

1. **Measure the step before choosing.** Boot with `VLLM_STEP_TIMELINE=1`
   (`VLLM_DISABLE_CUDAGRAPH_MEM_PROFILE=1`, `GPU_MEMORY_UTILIZATION=0.80`: the pieces
   inflate the boot-time graph-memory estimate) and mark the layer's sections
   (`vllm.utils.step_timeline.mark`). The table says whether collectives are worth any
   restructuring: under about 5% of the step they are not.
2. **Price the collectives at the model's shapes** with `benchmarks/parallel_layout/coll_shapes.py`
   (hidden size, rows per step, rows per prefill chunk). On this machine: a 1.6 MiB
   all-reduce 62 us, a 26 MiB one 0.91 ms, an exchange 15 us, all on the custom path.
   Confirm the custom path is in use: `rocm-smi --showtopo` shows XGMI on every pair,
   the launch log names the custom all-reduce, and RCCL's 250 us latency is absent.
3. **Count per layer**: one all-reduce per K-sharded linear, plus one exchange per
   K-sharded *quantized* linear; none for N-sharded ones. Multiply by the prices.
4. **Keep the big weights N-sharded wherever the next op can take a column shard**
   (gate_up before SiLU-times-up, qkv before attention): free. A K-shard is right for the
   linear that ends a block (o_proj, down_proj): its all-reduce is the price of the block.
5. **Treat a block data-parallel only when all three hold**: its weights fit replicated
   (W x TP per rank, beside the KV cache the model needs); its linears are the block's
   K-sharded ones, so the block's collectives disappear; and (exchange + all-reduce +
   sharded GEMM) exceeds (reduce-scatter + all-gather + whole-weight GEMM on M/TP rows)
   at the model's M. For glimmer15's attention block the last is false (167 against 195 us).
   It turns true for a block with several K-sharded linears sharing one all-gather, or at
   an M where the whole-weight GEMM on M/TP rows is not weight-streaming-bound.
6. **When one-card-identical outputs matter under TP**, a data-parallel block is the
   mechanism: every linear there is a full-K GEMM on its own rows, bit-identical to one
   card, where a K-shard with a BF16 all-reduce is 5e-3 of the maximum away.
7. **For prefill**, the all-reduce bytes are the cost (26 MiB per row-parallel linear per
   chunk here): fewer K-sharded linears per layer is the only lever that works at the
   fabric's rate. Reduce-scatter + all-gather halves the bytes but needs the custom
   kernels beyond their caps (16 MiB, 2 MiB), which means larger shared buffers, or RCCL's
   latency.
8. **Whole-model replicas** (`LAYOUT=dp4`) when the weights fit a GPU and the batch is
   small enough that every replica streams them once per step anyway; warm every replica's
   prefix cache before measuring (`bench_hy4_workloads.py --warmups N`).

## 6. Introducing it into a recipe

- `LAYOUT=tp4|tp2dp2|dp4|tp1` in `scripts/serve_recipe_glimmer15.sh` sets the two sizes;
  another recipe gets the same by sourcing `scripts/tp-layout.sh`:

  ```bash
  source "$root/scripts/tp-layout.sh"; read -r tp dp < <(tp_layout_sizes "${LAYOUT:-tp4}")
  ```

- `vllm/utils/step_timeline.py` is model-agnostic: marks go where a layer changes section.
- `benchmarks/parallel_layout/`: `coll_shapes.py` (prices), `custom_agrs_check.py` (the
  one-shot kernels' correctness and time), `sp_layer_proto.py` (one layer today against a
  data-parallel block: numerics and time, to be adapted to the new model's shapes).
- Ledger row for every measured change, with the three numbers for anything that moves a
  sum: per-call agreement, end-to-end logprob shift against a boot of the previous server,
  and the size of a rounding the reference design already carries.
