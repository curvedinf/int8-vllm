# Run a native MI100 recipe with systemd

Use these units to start Qwen3.8, Qwen4, Flint, Bolt, HY4-Flash, Inkling 2 Mini or Muse Glimmer 1.5 at boot on a four-card host. The services use the same GPUs and localhost port `8020`. Select one service for the host.

| Model | Unit template |
| --- | --- |
| Qwen4-35B-A3B | [vllm-qwen4.service](../../scripts/vllm-qwen4.service) |
| Qwen3.8-27B | [vllm-qwen38.service](../../scripts/vllm-qwen38.service) |
| HY4-Flash | [vllm-hy4.service](../../scripts/vllm-hy4.service) |
| Inkling 2 Mini | [vllm-inkling2mini.service](../../scripts/vllm-inkling2mini.service) |
| Flint | [vllm-flint.service](../../scripts/vllm-flint.service) |
| Nemotron Bolt | [vllm-bolt.service](../../scripts/vllm-bolt.service) |
| Muse Glimmer 1.5 30B INT4 | [vllm-glimmer15.service](../../scripts/vllm-glimmer15.service) |

## Install a service

1. [Build the native environment](mi100-install.md#native) and download the target and draft for your model. The units call the model-specific scripts directly and expect local checkpoints.
2. Create `/etc/llama/llama-api.env` with mode `0600`, owned by root. Set `VLLM_API_KEY` to your key. If the checkpoints are outside the serving account’s default model directories, set `MODEL_DIR` and `DRAFT_MODEL_DIR` to their absolute paths in the same file. The Inkling 2 Mini unit reads the key from `/etc/llama/llama-api.key` instead (mode `0600`, root; `LoadCredential` hands it to the launcher as `API_KEY_FILE`) and takes its launcher overrides from a drop-in, not from the environment file.
3. From the checkout root, install the selected unit. This example selects Flint. Use the filename from the table for another model.

```bash
unit=vllm-flint.service
sudo install -m 0644 "scripts/$unit" "/etc/systemd/system/$unit"
sudoedit "/etc/systemd/system/$unit"
```

In the installed unit, set `User`, `Group`, `WorkingDirectory` and the absolute paths in the `Exec` directives to match your serving account and checkout. The account needs access to the GPUs, venv, sibling AITER checkout and checkpoints. The templates grant the `video` and `render` supplementary groups and set the locked-memory limit for CPU caches.

Each template sets `MI100_CPU_MAP` for the reference host’s four L3 domains. Edit that line to match the CPU lists on your host, in GPU order. Remove it to use normal CPU scheduling. The recipe script applies the map when it starts each worker. [Choosing CPU lists](mi100-install.md#pin-workers-to-cpu-cores)

Set any launcher overrides you need in the service environment file. For example, the portable Qwen launcher sets `C=8`, `KVMEM=auto` and `DISKTIER=0` on four cards. Set those values there to use the same concurrency and cache settings under systemd. The Qwen4 unit runs the validated TP4/C16 recipe with the DFlash2 drafter at seven speculative tokens; expert parallelism stays opt-in through `MI100_EP` in the same file ([Qwen4 recipe](qwen4-35b.md)). Under systemd the manual start's warm-up request is not sent, so the first prompt longer than a prefill chunk compiles its sparse-prefill kernels (about 6 s); run `scripts/serve_recipe_qwen4.sh warmup` once after health to move that off the first request. The HY4-Flash unit runs the launcher's TP4/C8 recipe with the packed n-gram table under the checkpoint's `engram` directory; before the server starts, the launcher primes that table's page cache, so the first boot after a flush takes longer ([HY4-Flash recipe](hy4-flash.md), which also lists the FlyDSL package the venv needs).

## Start and manage the service

Stop any manually launched recipe using the same cards. To switch from another enabled unit, run `sudo systemctl disable --now` with that unit’s name first. Then enable the unit selected above.

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now "$unit"
systemctl status "$unit"
```

Follow startup with `journalctl -u "$unit" -f`. When `http://127.0.0.1:8020/health` is ready, connect your client with the model ID and key from your service configuration. The server also accepts `default` as a model ID alias for the active model, so clients can keep `default` when switching units. [API access](mi100-install.md#api-access)

Use `sudo systemctl restart "$unit"` after changing the environment file. To stop serving and remove the unit from boot, run `sudo systemctl disable --now "$unit"`.

## Host-specific settings stay in drop-ins

The templates carry only what every deployment of the recipe needs. Settings that belong to one host go in a drop-in for the installed unit (`/etc/systemd/system/$unit.d/*.conf`), and the installed copies can lag the templates: compare before re-installing. On the reference host the Inkling 2 Mini unit has two such drop-ins: boot ordering after the host's thermal controller and `nginx.service` (`After=` only, so a manual restart of the model does not re-run the boot-time power script), and the uneven expert ownership for its throttled third card, rank 2 (`EXPERT_RANK_COUNTS=36 36 20 36`, [ledger](surface_experiments_ledger.jsonl) `INKLING2MINI_C12_UNEVEN_EXPERTS_REMEASURED_20261124`; see [Slow GPUs: uneven expert ownership](mi100-install.md#slow-gpus-uneven-expert-ownership)). The mixed-prefill interval that unit sets (`VLLM_GFX908_MIXED_PREFILL_INTERVAL=4`) is a measured service decision rather than a host setting, so it is in the template (`INKLING2MINI_MIXED_PREFILL_RECOVERY_20261126`).
