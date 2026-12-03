# ksdraft target adapters (2026-12-03)

Decision (user): make ksdraft modular across target architectures instead of
rewriting per target; set it up for Inkling-2-Mini and Flint 1.1; train the
Flint drafter against the **BF16** Flint 1.1 checkpoint (the distribution
PTQR targets), with the serving int8_block_g128 KV grid as the reuse seam.

## Where things live

- Fork: `vllm/v1/worker/gpu/spec_decode/ksdraft/targets.py` — `TargetAdapter`
  (name, architecture, hidden/vocab, `kv_dim = n_kv_heads * kv_head_size`,
  `kv_group`, `kv_taps` as (layer, loop pass), `max_model_len`), the two
  instances `INKLING_2_MINI` and `FLINT_1_1`, `load_adapter` (name or JSON),
  and the architecture accessors (`tap_attention`, `tap_cache`,
  `normalize_cache`, `cache_groups`). `miner.py` (worker mixin) and
  `scripts/mine_ksdraft_deep.py` take the adapter (`--adapter`, `--dtype`,
  `--max-model-len`/`--pack-len` default to the adapter's context); the
  serving `speculator.py` reads `taps`/`n_kv_heads` from the export's
  `config.json` (older exports fall back to the Inkling taps).
- ksdraft repo: `KSDraftConfig` gained `kv_head_size`, `kv_group`, `taps`
  (exported in `summary()`, reloaded by `load_export`); `configs/inkling.yaml`
  carries its taps; `configs/flint11.yaml` is the Flint 1.1 reuse-shape
  config (4 layers, d=2048, kv_dim 512, 4 KV heads, charts 22016 → ~396M
  trunk, taps below, BF16 teacher). Borrowed tables for Flint 1.1 built from
  the BF16 checkpoint with `init_embedding.py --copy`:
  `runs/embedding_init_flint11.pt`, `runs/head_init_flint11.pt`.

## Flint 1.1 decisions

- Taps: global-attention layers **{5, 17, 29, 41}**, pass 0 (no loop). The 35
  SWA layers hold only 513 keys, so a tap there could not cover the 1024
  kv_window. One tap stream per draft layer (the model asserts taps == blocks).
- Teacher: `--dtype bfloat16 --model ~/models/flint-v1.1-bf16` through the
  deep miner; KV seam stays `int8_block_g128` (what the drafter reads at
  serve). PTQR later targets the same BF16 distribution.
- Borrowed tables are verbatim copies of the BF16 embedding and lm_head
  (saved fp16, exact for these values).

## What the adapters had to absorb (measured on the smoke runs)

- Cache axis order differs: Inkling's own cache is
  `(blocks, heads, bs, content)`; the AITER unified cache (Flint) is
  `(blocks, bs, heads, content)` with **block_size 64** and one KV head per
  rank at TP4. `normalize_cache` keys on the per-rank head count.
- Half-content layout is shared: `head_size` int8 codes, one fp16 g128 scale,
  padding to 16 bytes (144 B half for a 128-wide head).
- Flint never calls the generic `Attention.forward` (it drives the backend
  impl directly and reads `slot_mapping`/metadata as dicts keyed by layer
  name), so the Flint hook wraps the `FlintAttention` block's forward; the
  generic layer names the width `head_size`, not `head_dim`.
- **Vocab-shard bug (pre-existing):** the LM-head hook sees each rank's vocab
  shard and `join_pack` merged candidate ids without the shard offset, so
  every stored `topk_ids` was rank-local (the Inkling million store reads
  0..50255 for a 201,024 vocab). The join now adds `rank * vocab/TP`; the
  Inkling million packs were re-joined from their raw shards into
  `runs/inkling_signals_million_global` (no re-mining). Anything trained from
  the old stores would have seen 3/4 mislabeled teacher ids.

## Smoke evidence (2026-12-03)

- Flint 1.1, BF16 teacher, 4096-row pack: store `(4096, 4, 512)` codes,
  `(4096, 4, 4)` scales, top-32 ids 0..150015 after the offset; codes span
  the int8 range, scales 0.0006..0.127, uniform over taps and heads.
- Export/import round trip for `configs/flint11.yaml`: `config.json` carries
  `kv_dim 512, n_kv_heads 4, kv_head_size 128, kv_group 128, taps
  [[5,0],[17,0],[29,0],[41,0]]`; `load_export` restores them.
- ksdraft tests (config, export, shared vocab, gate export, reuse, cli,
  draft, reuse int8): 46 passed, 3 skipped on CPU.
- Inkling regression mining and the decode-contract check: below.

## Inkling regression (2026-12-03)

- Re-mined the first 4096 tokens of `runs/inkling_corpus/million` with the
  production model (`Inkling-2-Mini-PTQR-W4A8-G128`) and the r2 model: store
  `(4096, 4, 8, 128)`, ids 0..201023. New top-1 ids match the re-joined
  production store on **98.9%** of rows (old rank-local ids: 44.7%), so the
  shard fix is exact.
- **K/V drift vs the Nov 22 store (same tokens):** codes ~5.7% equal (chance
  for int8), scales 2-3x larger on some heads (tap0 head1 0.084 vs 0.032),
  raw K direction agrees (`[13,79,-15,3,11,72]` vs `[15,83,-16,3,11,73]`).
  Top-1 logits agree, so model and tokens are identical; the difference is
  numerics drift since Nov 22 (the store predates the Nov 24 numerics freeze
  and the r2 retrain), not the miner path (Inkling's hook is unchanged).
  Which capture is "right" is not independently proven.
- Consequence: `runs/inkling_signals_million_global` has correct ids but its
  K/V come from pre-freeze code and the pre-retrain model. **Re-mine Inkling
  before any further Inkling training.** Flint mining is unaffected.
- **Decode contract (miner == serving reader):** on a live TP4 boot of the
  production model, `gather_cache_kv` and the speculator's
  `_inline_scale_views` decode the same slots byte-identically on 4/4 ranks
  (`codes_k`, `codes_v`, `scales_k`, `scales_v` all equal; ~4,000 nonzero
  codes and all 32 scales per rank; scales 0.013..0.159, none negative; raw
  tail = fp16 scale then 14 zero bytes). Slots came from the forward
  context's `slot_mapping` (a dict keyed by layer name on this runner).

Operational notes from the check:

- One boot wedged during weight load: TP3 spun in `hipMemcpyWithStream` ->
  `hsa_signal_wait` (synchronous H2D copy whose completion never arrived; GPU
  idle, no dmesg errors). `SIGTERM` cannot reach it (C-level busy wait); the
  worker needs `kill -9`. The rerun booted in 100 s, so it was transient.
- Blocks the scheduler has not handed out hold stale warmup/garbage bytes
  (block 1 read as nonzero codes with a negative "scale"). Compare decodes on
  slots taken from the real `slot_mapping`, never on guessed slot ranges;
  vLLM's block 0 is the null block.

## Remaining for a Flint 1.1 drafter

1. Full-depth mining against the BF16 teacher (262,144-token packs, ~20
   packs) with `--adapter flint-1-1 --dtype bfloat16`.
2. On-policy corpus regenerated by the BF16 target under the served chat
   template (the Flint 1.0 token corpus serves warm-up).
3. Training (int8-everything, Muon + AdamW8bit), export, then
   `SPEC_METHOD=ksdraft KSDRAFT_DIR=<export>` on the Flint recipe and the
   C12 acceptance gate.
4. Inkling: re-mine the million-token store with the current stack before any
   further Inkling training (the re-joined store's K/V are stale, above).
5. Untested: the speculator's Flint path in serving (no Flint export exists
   yet); `ks3_charts 22016` follows Inkling's density rule, not tuned.
