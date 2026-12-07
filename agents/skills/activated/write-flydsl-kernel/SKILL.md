---
name: write-flydsl-kernel
description: Write or port a FlyDSL kernel (flyc.kernel, flydsl.expr, MLIR/scf) for gfx908 — port a HIP or Triton kernel to FlyDSL, debug a FlyDSL compile error, nondeterministic LDS kernel, register-pressure slowdown, or time FlyDSL variants fairly. Triton kernels go to triton-kernel-writing instead.
metadata:
  category: activated
---

# Write a FlyDSL kernel

Outcome: a kernel whose semantics match the reference instruction for instruction (bit-exact where the reference uses the same fma/exp2/round-to-nearest operations), proven in this order: it compiles, it is deterministic, its shared-memory staging is right, its outputs match across every control-flow path, then it is timed. Worked reference: `../int8-aiter/aiter/ops/flydsl/kernels/gfx908_qsa_union_attn.py` (MFMA, LDS staging, online softmax, loop-carried accumulators) and `gfx908_qsa_union_plan.py` (LDS atomics via inline asm).

## 1. Skeleton

Keep the body in a plain module-level function; the tracer AST-rewrites everything inside `@flyc.kernel` *and its nested closures*: `for x in range(n)` becomes a dynamic `scf.for` (then `words[c]` fails with "dynamic 'ArithValue' has no Python integer representation"), every `if` becomes an `scf.if`, and `a if cond else b` becomes a dispatch call — even for Python booleans you meant to resolve at trace time.

```python
def _attn(mode, q, cache, ..., scale_log2):   # plain Python: for/if/range are yours
    f16x4 = T.vec(4, T.f16)                   # IR types need the trace's MLIR context
    perm = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
    ...

@cache
def _kernel(mode=0):                          # Python-level constants key the variants
    @flyc.kernel(known_block_size=[256, 1, 1])
    def attn(q: fx.Pointer, n: fx.Int32, scale: fx.Float32):
        _attn(mode, q, n, scale)
    @flyc.jit
    def launch(q: fx.Pointer, n: fx.Int32, scale: fx.Float32, stream: fx.Stream):
        attn(q, n, scale).launch(grid=(...), block=(256, 1, 1), stream=stream)
    return launch
```

Module-level IR types at import fail with "An MLIR function requires a Context".

## 2. Port the structure, then the arithmetic

Nearly every wrong answer this session came from porting the math and not the control structure:

- **Branches are data routing.** HIP `if (!is_v) { stage K } else { stage V }` written as two unconditional loops makes every thread write both buffers; colliding stores give a kernel that is correct on one run in three. Port the branch (`scf.IfOp(_raw(is_v), has_else=True)`), not just its body.
- **Keep the reference's helper signatures and units.** A `fetch(t)` that computes `idx = t * ENTRIES_PER_TILE + group` was called with `ENTRIES_PER_TILE` instead of the tile index `1`: one wrong tile per group, 3% of rows wrong, bit-exact everywhere else. When a helper's parameter meaning changes (tile index → entry index), grep every call site: the prologue kept the old convention while the loop used the new one, and a one-entry group cannot catch it because clamping makes every entry the same block. Exercise the entry → key mapping with at least four distinct entries.
- **Clamped is not zeroed.** The reference returned mask word 0 for entries beyond `count`; clamping to the last valid entry re-counted that entry's keys for partial trailing tiles.
- **Trip counts:** `for (t = 0; t + 1 < tiles; t += 2)` is `tiles // 2` iterations, not `(tiles + 1) // 2`; the ceil version runs the trailing tile twice.
- **Operand dtypes must match the declared result types:** zero-filling an `f16x4` `scf.if` result with a `Float32` vector fails verification ("should match successor input type").

## 3. Idioms that work on gfx908

| Need | Use |
| --- | --- |
| Vector load/store | `fx.Vector(llvm.load(T.vec(4, T.f16), (ptr + off).llvm_ptr, alignment=8))`, `llvm.store(vec, ptr, alignment=16)`, `ptr.store(scalar)` |
| Shared memory | `@fx.struct class _S: w: fx.Array[fx.Float16, TOTAL, 16]`; `lds = fx.SharedAllocator().allocate(_S).peek()`; `lds.w.ptr + off` is a Pointer (supports `+`, `.store`, `.load`, `.llvm_ptr`); `fx.ptrtoint(lds.w.ptr)` for raw addresses. One flat array with explicit offsets — separate struct fields do not expose distinct `.ptr` addresses |
| MFMA | `fx.Vector(rocdl.mfma_f32_16x16x16f16_(T.vec(4, T.f32), a, b, c, 0, 0, perm))` with `a`, `b` f16x4 Vectors |
| Wave lane exchange | `_wave_read(value, lane ^ distance)` from `gfx908_mla_values` (ds_bpermute) |
| Comparisons as operands | `Boolean` results are not `ir.Value`: `arith.select((a < b).ir_value(), ...)`, `scf.IfOp(cond.ir_value(), ...)` — keep a `_raw(v)` helper |
| Shifts / casts | `arith.shli(fx.Int32(1).ir_value(), shift.ir_value())` wrapped in `fx.Int32` (`fx.Int32(1) << v` is not a shift); `x.bitcast(fx.Uint32)`, `byte.to(fx.Float32)` (uitofp), `vec.truncf(T.vec(4, T.f16))`, `vec.extf(T.f32x4)` |
| Math | `fx.math.fma`, `fx.math.exp2`, `arith.maximumf` |
| Loop-carried state | `scf.ForOp(lo.ir_value(), hi.ir_value(), 1, [v.ir_value() for v in state])`; read `loop.inner_iter_args[i]`, end with `scf.YieldOp([...])`, collect `loop.results[i]` |
| Conditional results | `scf.IfOp(cond, results_=[T.i32, T.f32], has_else=True)` with a `scf.YieldOp` in both blocks |
| Wave-level LDS wait | `fx.rocdl.s_waitcnt` rejects gfx908: `llvm.inline_asm(res=None, operands_=[], asm_string="s_waitcnt lgkmcnt(0)", constraints="", has_side_effects=True)` |
| Block barrier | `fx.gpu.barrier()` (uniform across the block, like HIP `__syncthreads`) |
| Dynamic register pick | select tree over a Python list (`_pick8(values, index)` in the reference), never `values[index]`; better, remove the need (see layout note below) |
| Launch | pointers via `flyc.from_c_void_p(fx.Float16, t.data_ptr(), assumed_align=8)`; `_run_compiled(_kernel(consts), *ptrs, fx.Stream(torch.cuda.current_stream(dev)))` from `tensor_shim`; compilation is cached on disk per IR |
| int8 MFMA (gfx908) | `rocdl.mfma_i32_16x16x16i8_(T.vec(4, T.i32), a_i32, b_i32, c_vec4i32, 0, 0, perm)` with **plain `i32` operands** (an `fx.Int32` loaded as a dword; `.ir_value()` for every operand, vectors are not accepted for a/b). Layout = the f16 16x16x16 convention: A lane l = row `l & 15`, k `4*(l>>4)+byte`; B lane l = column `l & 15`, same k bytes; C lane l = rows `4*(l>>4)+i` of column `l & 15`. Exact integer dots (products < 2**31). Probe: `agents/tmp/flydsl_mfma_i8_check.py` (exact vs an integer product). |
| gfx908 instructions | no `v_exp2_f32`: `fx.math.exp2` lowers to `v_exp_f32` on the special-function units (1/16 rate), so count exponentials as ~16 VALU cycles each; `v_cvt_f32_ubyte0..3` via inline asm (`"v_cvt_f32_ubyte{b} $0, $1", "=v,v"`) replaces shift/mask + `v_cvt_f32_u32` (two ops per value fewer, bit-identical); f32 fma + f16 trunc fuses to `v_fma_mixlo_f16` |

**Pointer arithmetic is in element units of the pointer's type.** An `Int8` pointer's `+ n` moves n *bytes*, so `ptr.store(dword)` at `ptr + lane*4 + i` overlaps neighbouring lanes and yields shifted byte garbage that mimics a wrong MFMA layout; declare 32-bit outputs as `fx.Int32` pointers (`flyc.from_c_void_p(fx.Int32, ...)`) or scale offsets by the element size. Confirm the data path with a load-store round trip before blaming an instruction.

Mixing Python ints with dynamic values (`cc + (sdims >> 5)`) raises `__index__` errors: wrap intermediate results in `fx.Int32` and keep every operand dynamic.

**Shared-memory bank separation by layout, not by a dynamic permutation.** A uniform row stride can never separate groups indexed in 32-row blocks (`stride * 32` is always a multiple of 32 dwords), so a reference kernel may permute the store order at run time (a select tree per word). Pad each group instead: 96 bytes per 32-row chunk shifts the four chunk groups of a wavefront by 8 banks each, which makes a fixed word order conflict-free for both the 16-bit stores and the 8-byte reads. The read side becomes `row * stride + (row >> 5) * pad`.

**Register budget decides whether pipelining pays.** Holding the next tile's raw and dequantized words across the score/softmax/P·V work raised this kernel from 190 to 255 VGPRs (the ceiling; 98 vs 72 AGPRs) and every phase removal then dropped it to a third of its time — a dependency-chain regime, not a throughput one. Read `.vgpr_count`, `.agpr_count` and `.private_segment_fixed_size` (spills) from the kernel metadata at the end of `22_final_isa.s` before and after a structural change, and prefer one overlap at a time (a single early-load placement cost 4% here). The compiler emits `s_waitcnt vmcnt(0)` before `fx.gpu.barrier()`, draining in-flight MFMAs; an inline-asm `s_waitcnt lgkmcnt(0); s_barrier` is sufficient when only LDS reads order the hazard, but it did not change this kernel's time.

**Barriers inside `scf.ForOp` bodies: use the inline-asm form, with a memory clobber.** As a `fx.gpu.barrier` inside a single-tile loop, the compiler folded the prologue barrier into the loop header and made the loop barriers reachable only through `s_cbranch_execz` edges; the kernel deadlocked at 100% GPU use with no error. Emit `s_waitcnt lgkmcnt(0); s_barrier` as opaque inline asm there (and kill a hung test by PID — `TaskStop` leaves the python child running). The asm must carry `constraints="~{memory}"`: `asm sideeffect` without a memory clobber is not a fence, so the compiler sank the LDS stores past the barrier and the readers saw garbage that changed from run to run. Give the same clobber to `s_waitcnt` before reading data another part of the wave stored.

**Operands exact, output garbage: check who else writes the address.** When several lane groups hold fragments for the same output column and only one group's `select(ok, key, -1)` is valid, the others still store `-1` to the same address and the last writer wins. Guard the store with the owning lane group (`scf.IfOp(mine)`), not just the value. An all-ones int64 key decodes as NaN through `int32 -> float`; print the raw words before concluding "uninitialized".

**Keep the units of shared-memory offsets straight.** A struct array in halves needs `TOTAL = INFO_OFF + 2 * words` for an int32 tail; sizing it in words put the per-token visibility words past the allocation and every lane group but one wrote `-1`. `llvm.load` of an 8 x f16 vector returned garbage elements on this stack; load 4 x f16 pieces (validated) instead. Divide by the reference's `sqrt(dim)`, not its inverse: the Triton kernel receives `score_divisor = sqrt(d)` and divides by it.

**Dump into a buffer nothing else writes.** Borrowing the output tensor for debug dumps fails twice: the epilogue overwrites the dump rows, and every block writes the same rows, so the last block's values look like yours. Pass a dedicated `dbg_out` tensor and guard the dump with `blockIdx == N & lane == M`; make debug modes compile-time (`_kernel(dbg)` cached on a Python int) and skip the epilogue in those modes.

**Utilization needs the real clock.** Under a power cap the shader clock during sustained MFMA load was ~570 MHz while `SQ_CYCLES / 8` suggested ~970 MHz; the first reading made every unit look idle (VALU 31%, MFMA 18%) and pointed at occupancy, the second showed the VALU at 53% and binding — and the occupancy experiment built on the first reading gained nothing. Measure the pipe rate with a known-cycle kernel (`mfma_latency_bench.py`) in the same thermal state before converting counters to percentages.

**The a8w8 CK tuner on this fork:** the torch-profiler path (`run_perftest` default) reports no kernel durations for the gfx908 CK kernels, so every candidate read `us=0.0` and the pick was arbitrary; `mp_tuner.py` now times with device events (`AITER_TUNE_CUDA_EVENT=0` restores it). One shape-specialized kernel per candidate: ~20 min per shape, `MAX_JOBS<=16` per process, three parallel processes OOM the 61 GB host. `AITER_CK_INSTANCE_LIST` = the gfx908 keep list skips kernelIds that do not build.

## 4. Verify in this order

1. **Compile, then determinism**: run the same input eight times and compare output bits. A nondeterministic kernel with a barrier in it has colliding writes or a missing branch — fix that before reading any values.
2. **Dump the staged shared memory** (debug mode writing `lds.w[...]` straight to the output buffer after the barrier) and compare element by element against a torch dequantization with unit scales. This separates "staging is wrong" from "the math is wrong"; leftover padding words may differ between runs and are not a signal.
3. **Port the reference's ablation switches** (HIP `bench_mode`-style bits: skip the score product, skip P·V, skip staging, skip the butterfly, skip the P round trip) as compile-time `mode` values and bisect: the mode that turns nondeterministic localizes the race. For timing, remember the compiler dead-code-eliminates whatever the output no longer depends on (skipping P·V also removes the scores and softmax, so that mode reads as 2% of the kernel); "cost of X" is only meaningful when the output still consumes the other phases, and a kernel where removing *any* phase gives a similar large saving is latency-chained, not throughput-bound.
4. **Exactness across every path**: one tile; odd tile count; partial trailing tile (`count % 4 != 0`); a `count == 0` group; a partial last group; several requests; at least four distinct entries per group; the production page size; unit and random scales; then the real captured inputs. Wrong rows map to a tile or wave — print which. A bit difference of 32768 in the `int16` view with `|diff| == 0` is only the sign of zero.
5. **Read the ISA** when the structure is in doubt: `FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=<dir>` writes every stage plus `22_final_isa.s` (`AMDGCN_ENABLE_DUMP` does not see FlyDSL loads). `ds_read2_b64` offsets are in units of the access size (8 bytes), not dwords.
6. **Time under a sustained clock, interleaved**: the card idles at 300 MHz and boosts under load, so variants timed back-to-back in one process see different clocks (a late variant read 4.2 ms where a cold process reads 6.1 ms for identical code). Warm up for at least two seconds, then alternate the variants round-robin for several rounds and compare medians within one process; never compare timings across processes or against numbers logged earlier.
7. **Record what changed**: identical semantics do not imply identical speed (the attention port was 1.12x faster, the planner port 1.5x slower), so choose per kernel, and note in the skill any new idiom, instruction fact or measurement trap the kernel taught you.
8. **Validate with the serving dtypes and a pinned reference.** Triton infers a pointer's element type from the tensor; a FlyDSL wrapper declares it. Serving built `logical_positions` as int64 while the harness built int32, the Int32 binding read alternating low/zero-high words, and every odd query row got an empty visible range — in serving only (greedy 12/16; the harness said 100%). Read the dtypes at the model's call site (the metadata buffers), make the wrapper check every tensor's `dtype` and narrow int64 metadata explicitly (values below 2**31) or raise, and run the exactness test with int32 *and* int64 metadata. Once the kernel is the model's default route, the model-level function is no longer a reference: `qsa_mqa_paged` compared the FlyDSL scorer with itself and reported 100% where the true Triton reference differs by one fp32 ulp on its one-row path for request-spanning blocks. Pin the env switch to the old path in the test's environment before import, print the route, cover blocks where the reference takes a different code path than the port, and quantify any residual difference against an fp64 reference (both scorers within 1.4e-6) before writing "exact".

A minimal standalone kernel (stage, barrier, read back) is cheap to write and was exact in every variant — reach for it before suspecting the framework.

**Porting a grouped GEMM (worked: `gfx908_moe_gemm.py`, bit-exact against its Triton kernel in every mode; `gfx908_act_quant.py` 3.4x; `gfx908_moe_combine.py` parity).**
- Lock the numerics contract first by reading the reference kernel: here the int32 MFMA dot per 128-wide group is exact and the fp32 correction has a reproducible expression order (`((dot - zx*zw) * sx) * sw`, groups in order), so bit-exactness was achievable; the SwiGLU rounded the *product* to fp16 as well as the silu (read the helper's last line). Validate with a torch emulation of the per-group math on a tiny case before anything else, then elementwise helper comparisons (Triton `@triton.jit` device functions can be called from a tiny Triton kernel and diffed against the FlyDSL helper over a value sweep), then the full kernel.
- The tracer rewrites `for i in range(1, 8)` *statement* loops inside the kernel into dynamic loops (then `list[i]` fails with "list indices must be integers, not ArithValue"), and it does the same for `range(name)` even when `name` is a plain Python int captured from a closure or a dict lookup. Only comprehensions over literal `range(n)` and fully literal statement loops stay static. For runtime-bounded loops use `scf.ForOp` with loop-carried values, and select among a fixed set of accumulators with `arith.select(cond, a + p, a)` instead of indexing a Python list by the dynamic index.
- Accumulators mutated inside an `scf.ForOp` body must travel as `iter_args` and come back from `loop.results`; reading the Python list afterwards gives "operand #0 does not dominate this use".
- Dynamic conditions never appear as Python `if` or ternaries (including `x if flag else y` on a constant flag inside the traced body): use statement `if constant:` for trace-time choices and `scf.IfOp(_raw(cond))` with `with ir.InsertionPoint(blk.then_block): ...; scf.YieldOp([])` for runtime ones.
- Pointer arithmetic: every offset added to a pointer is an `Int64` (`fx.Int64(a) * k64` with `k64 = fx.Int64(k)`), `ptr + offset` yields a Pointer, and wrapping a Pointer in `fx.Float16(ptr + off)` raises "expected ArithValue, got Pointer" (the `.load()` is missing). A 32-bit output must be passed as an `fx.Int32`/`fx.Float32` pointer; the wrapper's pointer type decides whether `ptr.store(Int8)` writes bytes or something else.
- Masks come from the plan's sentinel, not from the derived row index: `moe_align_block_size` pads with `sorted_position = M`, so test `rm < M` on the sorted position; testing `rm // topk < M` lets a padded row read one row past the activation tensor (an illegal address only at some sizes).
- Inline asm: `v_perm_b32` takes no literal selector through `llvm.inline_asm` ("literal operands are not supported"; an `s`-constrained operand gives "invalid instruction"); `v_rndne_f32`/`v_abs_f32`/`v_exp_f32` via asm made the backend abort. Use `fx.math.roundeven`, `fx.math.absf`, `fx.math.exp2`, and integer ops for nibble interleave (`lo = w & 0x0F0F0F0F`, `hi = (w >> 4) & 0x0F0F0F0F`, then shift/or the four bytes: 12 ops per eight codes).
- Occupancy decides speed here: with 64 fp32 accumulators per lane plus epilogue temporaries the kernel needs 146-179 VGPRs and runs one wavefront per SIMD, so every LDS, MFMA and SFU latency is exposed (an epilogue of ~2.5k instructions cost 1.4 ms per 8192-token layer). Ablate with compile-time bits (skip staging / skip MFMA / skip epilogue) before optimizing; a kernel whose cost collapses when any one phase is removed is latency-bound, not throughput-bound. Read `.vgpr_count` / `.agpr_count` from `22_final_isa.s`.
- Microbenchmark clocks: on an idle card at 300 MHz sclk the load-store issue rate caps streaming kernels near 380 GB/s, so a memory-bound rewrite can only tie its Triton counterpart there; judge memory-bound kernels by the sustained state or in serving.
- Pipelining a staged loop: issue the next tile's global loads into registers *after* `compute()` of the current tile and write them to the same LDS area after a barrier (`prefetch(kg)` -> `barrier` -> `store_group` -> `barrier`); this hid the staging entirely (the skip-staging ablation stopped mattering) at +25 VGPRs. A loop from 1 to `groups` computes only `groups-1` tiles: the tile staged by the last iteration needs a trailing `compute()` after the loop, or codes/scales/sums come out wrong. A `with ir.InsertionPoint(block)` body must end with its *own* terminator at the body's indentation; an under-indented `scf.YieldOp([])` terminates the enclosing block instead and the next insertion raises "block already has a terminator".
- Split the work by wavefront to cut registers: gate|up as eight wavefronts (four row groups x {gate, up} halves) halves the accumulators per lane (64 -> 32, 146 -> 102 VGPRs, two wavefronts per SIMD) and lets the SwiGLU epilogue run on the gate wavefronts after the up halves are exchanged through the (finished) weight-staging area of LDS.
- Check what a microbenchmark can show before optimizing further: with 64-row tiles each route block re-reads its expert's full weight (rows_per_expert/64 times), ~292 MB per layer per rank here; an idle card at 300 MHz sclk caps load issue near 380-400 GB/s, so that traffic is ~0.7 ms and the largest term for every kernel variant (Triton included), while at serving HBM clocks it is ~0.4 ms. The idle microbench could only ever reach parity; serving-relevant gains in that regime need an arm, not a microbench.
