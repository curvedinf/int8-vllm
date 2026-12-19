# gfx908 W4A8 QAD GEMM: ROCm library state and the Muse Glimmer 1.5 kernel

Engineering report, 2026-12-19. Hardware: 4x AMD Instinct MI100 (gfx908) at the machine's
105 W cap. Raw-instruction measurements are in [gfx908_mfma_valu_benchmark.md](gfx908_mfma_valu_benchmark.md);
this report covers what the installed GEMM libraries deliver, the local-fork tuning, and the
first kernel for Muse Glimmer 1.5's packed int4 weights.

## Contract

The target's linears use Meta's `q4_zpf16_a8` inference numerics. The deployed checkpoint
(`~/models/Muse-Glimmer-1.5-30B-INT4`, `quantization_config.group_size = 256`; the gs=32
formats apply to the vision encoder):

```
y[m,n] = a_scale[m] * sum_g scale[n,g] * ( dot_g(q[n,:], a[m,:]) + offset[n,g] * asum_g[m] )
```

- `q`: uint4 codes, groups of 256 along K; `scale`, `offset` fp16 `[N, K/256]`.
- `a`: int8 codes per token with one fp16 `a_scale` per token.
- `dot_g` and `asum_g` are exact int32; each group term is FP32; output BF16.
- Acceptance is Meta's own bound (`test_q4_zpf16_a8_linear.check_linear`): error at most
  `|exact| * 2^-8 + residual * 2^-21 + colmax|exact| * 2^-16`, exact being the double-precision
  formula.

Stored tensors are used as shipped: `weight_packed` uint8 `[N, K/2]` in Meta's packed layout
(within each 256-block, byte `j` holds code `j` in the low nibble and code `128 + j` in the
high nibble), so k-steps 0-15 of a block read the low nibbles of bytes `8s + 4(l/32) .. +3`
and k-steps 16-31 the high nibbles of the same bytes. No repack and no dequantization.

## Facts that decide the kernel design (measured)

| Fact | Measurement |
|---|---|
| A wavefront runs one `v_mfma_i32_32x32x8i8` at a time: 64 cycles each | `accvgpr_micro`: 257 cycles per 4 independent MFMAs at 1-4 waves/CU |
| Per CU quad: one MFMA slot per 64 cycles = 8192 MACs, and 16 VALU wave-instructions | raw bench: 512 MACs/cycle/CU and ~0.9 VALU instructions/cycle/CU at full occupancy; 0.09 per cycle per wavefront with 4 chains |
| A wavefront's own VALU work runs while its MFMA is in flight | `accvgpr_micro2` mode 3: 256 adds before 4 MFMAs still take 257 cycles |
| Accumulator zero-writes and read-outs after MFMAs do not overlap | `accvgpr_micro`: 4 MFMAs + 64 reads = 566 cycles; reads of untouched accumulators = 44 cycles per 64 |
| VALU work per MFMA for this numerics | group 32: 16 (one read, one convert, two FMAs for each of 16 outputs per 4 MFMAs) plus ~10 for operands, i.e. over the quad's 16-instruction budget; group 256: 2 plus ~10 |
| Global loads must read whole contiguous lines | loading 16 bytes in each of 64 rows per instruction saturated L2/HBM with partial lines: 39.3 ms vs 16.2 ms without loads, same kernel |

Consequences: one wavefront per quad issuing MFMA continuously (four per block), a 32x128 tile
per wavefront (four MFMA per k-step, 64 accumulators per lane), and at group size 256 about 9
VALU instructions per MFMA, inside the budget.

## What the installed libraries deliver

Measured in the serving venv (torch 2.13.0+rocm7.14.0 with its bundled rocBLAS and hipBLASLt,
plus the fork's aiter `gemm_a8w8_CK`), steady state, at the Muse Glimmer 1.5 TP4 shard shapes
(`gemm_bench.py`; full tables in the benchmark report). Best rows per kind on GPU 1:

| Shape | aiter CK int8, untuned | hipBLASLt int8 | rocBLAS bf16 | rocBLAS fp16 |
|---|---|---|---|---|
| gate_up, M=8192 (N=9984, K=6656) | 61.0 TOPS | 42.4 | 25.3 | 46.0 |
| down, M=8192 (N=6656, K=4992) | 62.3 | 41.6 | 28.3 | 49.4 |
| lm_head, M=2048 (N=50512, K=6656) | 63.3 | 41.9 | 31.1 | 50.4 |
| o_proj, M=512 (N=6656, K=1024) | 50.3 | 37.9 | 6.4 | 35.3 |
| qkv, M=8192 (N=1280, K=6656) | 55.4 | 44.3 | 27.7 | 49.6 |
| any, M=32 | 9.8-16.8 (160-280 GB/s) | 15-16 | 4-8 | 6-10 |

Against 94-101 raw int8 TOPS per card and 1.23 TB/s. rocBLAS fp16 and bf16 run their MFMA units
at 92-94% of the dtype's per-cycle peak but at 380-540 MHz under the cap; the int8 libraries sit
at 55-65% at large M; nothing streams weights near HBM speed at small M; skinny shapes starve.

### Local-fork fix: CK tuned for the Glimmer shapes

`int8-aiter` ships a CK tuner (`csrc/ck_gemm_a8w8/gemm_a8w8_tune.py`). None of the 50 Glimmer
shapes had a tuned row, so the production `gemm_a8w8_CK` fell to its `splitK=0` heuristic.
Tuned results (tuner's own timing, appended to `aiter/configs/a8w8_tuned_gemm.csv`):

| Shape | M=16 | M=128 | M=512 | M=2048 | M=8192 |
|---|---|---|---|---|---|
| qkv (1280 x 6656) | 5.1 TOPS / 164 GB/s | 29.1 | 49.7 | 66.8 | 67.1 |
| o_proj (6656 x 1024) | 6.3 / 203 | 30.4 | 50.9 | 55.4 | 52.2 |
| gate_up (9984 x 6656) | 12.1 / 380 | 44.1 | 65.3 | 70.8 | 68.8 |
| down (6656 x 4992) | 13.9 / 437 | 42.2 | 59.2 | 66.0 | 65.2 |
| lm_head (50512 x 6656) | 10.1 / 318 | 43.1 | 62.8 | 66.5 | 65.4 |

Every best row is `splitK=0`: the CK kernel set has no split-K kernel that wins on these shapes,
so tuning lifts large-M int8 to 65-71 TOPS and mid-M by up to 2.5x but leaves the small-M
bandwidth problem (160-440 GB/s) in place.

Verified with the JIT modules rebuilt from the updated table in a scratch `AITER_JIT_DIR`
(ninja and the ROCm build environment on PATH; 17 minutes for `module_gemm_a8w8`), same
benchmark as the untuned rows above, GPU 3 against the untuned GPU 1/GPU 2 measurements:

| Shape | M=32 | M=128 | M=512 | M=2048 | M=8192 |
|---|---|---|---|---|---|
| qkv | 13.0 TOPS (1.33x) | 31.8 (2.76x) | 50.7 (1.40x) | 63.4 (1.51x) | 65.3 (1.29x) |
| o_proj | 20.8 (1.32x) | 37.1 (1.16x) | 51.5 (1.22x) | 55.0 (1.21x) | 54.5 (1.23x) |
| gate_up | 21.2 (1.73x) | 45.2 (1.19x) | 66.0 (1.37x) | 73.7 (1.40x) | 51.3 (1.01x) |
| down | 19.4 (1.69x) | 39.9 (1.18x) | 62.1 (1.33x) | 70.7 (1.36x) | 65.3 (1.28x) |
| lm_head | 19.8 (1.72x) | 46.8 (1.27x) | 68.9 (1.47x) | 72.5 (1.38x) | 71.0 (1.70x) |

Median 1.33x over the 25 pairs, minimum 1.01x. The near-flat row is a caveat about the tuner:
it times each candidate in short bursts, so at gate_up M=8192 it picks a kernel that then runs at
491 MHz under sustained load at the cap. Candidates for the hot shapes should be re-timed under
sustained load before the choice is trusted. M=32 stays at 160-280 GB/s everywhere.

No installed library implements packed int4 weights with per-group scales, so the Glimmer GEMM
has to be written for gfx908 whatever the state of rocBLAS.

## W4A8 QAD kernel prototype

`benchmarks/kernels/mi100_w4a8_qad/w4a8_gs256.hip`: standalone HIP, CUDA-free, with its own
double-precision reference and Meta's bound. Correct on every case tried (partial tiles, partial
stages, K=6656 with 26 groups, M up to 1024 x 9984, extreme scales and offsets): zero outputs
outside the bound in all ten cases.

Design: 256 threads = four wavefronts; block tile 128 rows x 128 columns; each wavefront owns 32
rows and 128 columns (four MFMA per k-step, 64 accumulators per lane). A stage is a quarter group
(64 k). Activations and weights go global -> registers -> three-deep LDS ring, two register sets
alternating so each stage's loads are in flight for two stages. Each load instruction reads 1 KB
contiguous (16 rows or columns x 64 stage bytes). Grid is column-tile fastest.

Throughput on GPU 3 at the 105 W cap (2*M*N*K per call):

| M, N, K | ms | TOPS | MFMA utilisation |
|---|---|---|---|
| 8192, 9984, 6656 | 27.6 | 39.5 | 42% |
| 2048, 9984, 6656 | 7.1 | 38.3 | 39% |
| 512, 9984, 6656 | 1.9 | 36.3 | 36% |
| 128, 9984, 6656 | 0.56 | 30.4 | 27% |
| 2048, 6656, 5120 | 3.5 | 39.6 | 41% |
| 2048, 50512, 6656 | 35.8 | 38.4 | 42% |
| 256, 6656, 1024 | 0.11 | 32.3 | 30% |
| 32, 9984, 6656 | 0.50 | 8.6 | 7% |

Progression at 8192 x 9984 x 6656: 37.7 ms with group size 32 (wrong group size for this model);
39.0 at group 256 before the access pattern was fixed; 27.6 after coalesced loads and the
ping-pong register pipeline. Removing all global loads from the 39.0 ms version gave 16.2 ms, and
MFMAs alone 13.8 ms, which is the target this structure can reach.

Where the remaining time goes (rocprofv3 on the 27.9 ms version): per wavefront and group the
MFMA unit is busy 42% of the time, the VALU 44%, idle 14%. The VALU executes 2,024 instructions
per wavefront per group against a budget of about 760: the stage loop is 979 instructions for
32 MFMAs, of which 256 are accumulator-register moves and about 200 are selects and register
copies from two runtime conditions (zero-or-accumulator as the MFMA's C operand, low-or-high
nibble). Resolving those at compile time (version 7) was correct but slower (33.4 ms): the
compiler then used all 256 VGPRs. The kernel is still below tuned CK W8A8 (65-71 TOPS).

Next, in order: (1) cut accumulator and select traffic without raising register pressure (peel the
first k-step of a group out of the loop; per-lane activation half chosen by address, not by
select); (2) profile again and compare with the 13.8 ms MFMA-only bound; (3) a weight-streaming
kernel for M <= 64, where every library and this kernel are far from the 1.23 TB/s that decode
needs; (4) the unaligned TP4 shard of `down_proj` (K=4992 is 19.5 groups).

## What this means for the targets

Muse Glimmer 1.5 is 25.1B parameters; its dense part costs 51.2 GFLOP per token.

- Prefill: the four cards' raw int8 rate is 393 TOPS, which is 7.8k tok/s with every MFMA cycle
  busy and nothing else costing time. A real GEMM at 65-70% of that is 3.3k-4.1k tok/s for the
  GEMMs alone. 10k tok/s is above the hardware's raw rate at this power cap.
- Decode at 1000 tok/s fits, and needs two things no library provides: >=55% MFMA utilisation at
  M=128-512 for the verification step, and weight streaming near HBM speed at M<=32 for the
  drafter. The kernel above is the start of the first; the second is not written yet.
