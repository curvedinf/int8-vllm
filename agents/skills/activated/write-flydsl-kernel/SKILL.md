---
name: write-flydsl-kernel
description: Write or port a FlyDSL kernel (flyc.kernel, flydsl.expr, MLIR/scf) for gfx908 — port a HIP or Triton kernel to FlyDSL, debug a FlyDSL compile error, nondeterministic LDS kernel, or scf loop-carried state. Triton kernels go to triton-kernel-writing instead.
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
- **Keep the reference's helper signatures and units.** A `fetch(t)` that computes `idx = t * ENTRIES_PER_TILE + group` was called with `ENTRIES_PER_TILE` instead of the tile index `1`: one wrong tile per group, 3% of rows wrong, bit-exact everywhere else.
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
| Dynamic register pick | select tree over a Python list (`_pick8(values, index)` in the reference), never `values[index]` |
| Launch | pointers via `flyc.from_c_void_p(fx.Float16, t.data_ptr(), assumed_align=8)`; `_run_compiled(_kernel(consts), *ptrs, fx.Stream(torch.cuda.current_stream(dev)))` from `tensor_shim`; compilation is cached on disk per IR |

Mixing Python ints with dynamic values (`cc + (sdims >> 5)`) raises `__index__` errors: wrap intermediate results in `fx.Int32` and keep every operand dynamic.

## 4. Verify in this order

1. **Compile, then determinism**: run the same input eight times and compare output bits. A nondeterministic kernel with a barrier in it has colliding writes or a missing branch — fix that before reading any values.
2. **Dump the staged shared memory** (debug mode writing `lds.w[...]` straight to the output buffer after the barrier) and compare element by element against a torch dequantization with unit scales. This separates "staging is wrong" from "the math is wrong"; leftover padding words may differ between runs and are not a signal.
3. **Port the reference's ablation switches** (HIP `bench_mode`-style bits: skip the score product, skip P·V, skip staging, skip the butterfly, skip the P round trip) as compile-time `mode` values and bisect: the mode that turns nondeterministic localizes the race.
4. **Exactness across every path**: one tile; odd tile count; partial trailing tile (`count % 4 != 0`); a `count == 0` group; a partial last group; several requests; the production page size; unit and random scales; then the real captured inputs. Wrong rows map to a tile or wave — print which.
5. **Read the ISA** when the structure is in doubt: `FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=<dir>` writes every stage plus `22_final_isa.s` (`AMDGCN_ENABLE_DUMP` does not see FlyDSL loads). `ds_read2_b64` offsets are in units of the access size (8 bytes), not dwords.
6. **Time** both implementations on the production shape on an idle card; identical semantics do not imply identical speed (the attention port was 1.12x faster, the planner port 1.5x slower), so choose per kernel.

A minimal standalone kernel (stage, barrier, read back) is cheap to write and was exact in every variant — reach for it before suspecting the framework.
