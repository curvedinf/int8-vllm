# Qwen4-35B-A3B boot time on MI100: AIS verification and the weight-load floor

Measured 2026-12-06 on the four-card MI100 host (TP4, production Qwen4 recipe,
A/B harness in `logs/qwen4-paiton-pass/`). Numbers are from the server logs of the
arms named below; the loader profiler (`VLLM_HY4_LOAD_PROFILE=1`, default off) was
added for this work and splits the weight load into IO, allocation and consumer
time per rank.

## AMD Infinity Storage is working

`scripts/fs_gpu_probe.py` passes under the serving environment (it needs
`LD_LIBRARY_PATH=/opt/rocm/lib`, where `libhipfile.so.0` 0.3.0 lives): one
`libamdhip64.so.7` mapped in-process, aligned and unaligned direct reads, a write
round trip, and a 0.31 GiB/s streaming read. The Qwen4 target loads through AIS
(`ais_loader.py`: "Loading hy4_neuqi with contiguous GPU windows and GPU-local TP
sharding") and the DFlash2 drafter hits its per-rank repack cache
(`~/.cache/vllm/ais_repack/Qwen4-35B-A3B-DFlash2-PTQR-W8A8-GS128-r2/rank{0..3}.bin`).

## Where a boot goes (control3, 364 s from launch to ready)

| Phase | Seconds | Evidence |
| --- | ---: | --- |
| Launcher pre-check and API server start | ~50 | `mi100-serve.sh` runs a torch/amdsmi device check before launching |
| Engine init to workers loading | ~34 | |
| **Weight load (target)** | **~160** | `Packed checkpoint rank read 39.07 GiB in 159 s (shared reads: False)` |
| **Vision encoder profiling** | **~56** | `encoder_runner.profile_encoder_cache`: one maximum-resolution image forward |
| KV allocation, graph capture | ~10 | |

`--skip-mm-profiling` removes the vision pass for text-only boots (`hostkv0`:
296 s). The production recipe keeps image input, so it keeps the pass.

## The weight load is storage-bound, not loader-bound

Profiler split on the production path (`profboot`): 372 windows, **IO 149–152 s,
allocation 0.0 s, consumer 8–14 s** per rank. Each rank reads the whole 39.07 GiB
checkpoint and shards on the GPU, so a boot moves 156 GiB.

Three read designs were measured:

| Design | Bytes per rank | Load | Aggregate distinct rate |
| --- | ---: | ---: | ---: |
| Production: four lockstep identical streams | 39.07 GiB | 159 s | ~250 MB/s |
| `hy4_share_weight_reads` (per-rank lanes + all-gather, `shareads`) | 9.80 GiB | 140 s | ~280 MB/s |
| Single rank streams, XGMI broadcast (`bcast`) | 39.07 GiB on rank 0 | 227 s | ~172 MB/s |

All three land at the same distinct-data rate, so the storage is the limit.
Single-process AIS reads (`ais-window-bench.py`) reach 1.0–1.3 GB/s with 2 MiB
windows **on data the NVMe already holds**, and ~200 MB/s (10 ms per IO) on a
first pass; four concurrent streams reach 3.5 GB/s when cached. The host keeps
`/` on `bcache0`: a ~917 GiB NVMe cache (`nvme0n1p3`, writeback,
`sequential_cutoff` 4M) over a 3.6 TB RAID1 of two rotational disks. A region
read twenty minutes earlier was back to 286 MB/s while an adjacent region stayed
at 1 GB/s, so the NVMe tier does not retain the weights between boots and every
boot re-reads most of the 39 GiB from the disks. hipFile 0.3.0 issues one IO per
process, which makes a lone reader latency-bound; the production lockstep pattern
is the best of the three for this regime because the other ranks ride the cache
fill the first one triggers.

The shared-reads paths were therefore **not adopted**: `shareads` saves 20 s of
boot for a 4x read reduction that the storage cannot turn into time, and the
broadcast variant is slower. The loader keeps its original all-gather branch.

## What would cut the load

The floor is 39 GiB of distinct bytes. From the NVMe (~1 GB/s) that is ~40 s;
from the disks it is ~160 s. Keeping the model directory and the repack cache
resident in the NVMe tier is a host change, not a loader change:

- Give the weights an NVMe-backed filesystem of their own, or
- change bcache so the weight reads are cached and not evicted (`sequential_cutoff`
  and the cache pressure from other write traffic on this host), which needs root.

Expected boot after that change: ~40 s load, so roughly 3 minutes with the
launcher check and engine init, or ~2.5 minutes for text-only harness boots.

## Cold bcache: an hour-long load, and the prewarm that bounds it

On 2026-12-07 the bcache set came up 97% free and dirty (the NVMe copy of the
weights was gone), and the next boot's weight load fell to the spinning
disks: four workers in uninterruptible IO wait at ~5 MB/s per rank, VRAM
frozen at 9.7 GB per card for ten minutes, a load heading for an hour instead
of 160 s (the windowed reads of four ranks thrash the disks: ~17 MB/s with
570 ms request latencies in `iostat -x`). Reading the model directory
sequentially into the page cache while the loader ran (`find <model> -name
'*.safetensors' | xargs -P 4 -I{} dd if={} of=/dev/null bs=32M`) pulled 40 GB
in under a minute and the load completed immediately from RAM; that boot was
ready 15 minutes after launch instead of 6. The serve script now starts the
same sequential read in the background before launching vLLM
(`QWEN4_MODEL_PREWARM=0` disables it), so a cold cache costs the disk's
sequential rate instead of its random-read rate. It does not bring the NVMe
copy back; the host change above still does.

## Reproduction

- `logs/qwen4-paiton-pass/ais-window-bench.py <device> <shard>`: per-IO latency by
  window size on a scratch file and a real shard.
- `logs/qwen4-paiton-pass/ais-4stream-bench.py <shard> <identical|lanes> <rank> <world>`:
  four-process patterns.
- `VLLM_HY4_LOAD_PROFILE=1` on any boot logs the IO/alloc/consumer split per rank.
