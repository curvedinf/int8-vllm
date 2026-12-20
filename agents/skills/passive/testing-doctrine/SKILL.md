---
name: testing-doctrine
description: Testing cadence, quick checks, handoff gates, nightly QA, release certification. Apply interval-specific coverage and evidence reuse when enabled; design-validation creates checks.
metadata:
  category: passive
---

# Testing doctrine

Match validation to the decision at hand. Use the project's runners and acceptance contracts; explicit test prohibitions and budgets take precedence. A skipped gate remains unverified, even when committing or publishing work is authorized.

## Intervals

| Interval | Required approach |
| --- | --- |
| During implementation | Run the smallest meaningful checks for the changed behavior, including a failing reproduction for repairs and the unchanged passing rerun. Use filtered tests and cheap syntax/build checks; expand when failures or uncertain impact warrant it. |
| Task completion or feature handoff | Run the project’s routine gate for the change type: current-source build, unit/contract suites, and language/configuration checks as applicable. Documentation-only work needs document checks, not unrelated runtime suites. Add acceptance scenarios triggered by the changed behavior. A quick filtered pass alone is not a routine-gate pass. |
| Scheduled staging integration | Validate the combined candidate on required platforms. Run routine coverage once, then use a bounded window to rotate complete expensive scenarios: changed behavior or reported defects first, maximum-age breaches next, then oldest-due coverage. Preserve time for rotation and cleanup; record displaced work for the next run. |
| Periodic capacity review | Compare upcoming coverage with available execution time. Set target and maximum evidence ages per scenario/platform using risk and measured cost. If the schedule cannot meet them, surface the conflict; do not silently extend validity. Consider a weekly capacity review. |
| Release-candidate stabilization | Test the production build and packaged artifact, real startup and critical user paths, supported platforms, and every required release obligation. Fix defects and rerun affected checks. Routine success alone cannot certify the candidate. |
| Promotion to main or release | Verify that acceptance evidence covers the exact candidate being promoted. Reconcile intervening changes and revalidate affected obligations. Missing required coverage blocks certification unless the responsible owner explicitly accepts a recorded limitation. |

Task completion on a developer branch, or directly on `main`, uses the handoff interval. A commit or push does not itself require the entire release suite; release promotion does.

## Selection and evidence

- Keep a compact project catalog mapping expensive scenarios to change/symptom triggers, required platforms, target/maximum age, and release obligations. Expensive coverage runs when triggered or due; inexpensive checks remain routine. New tests must belong to a discoverable group.
- Reuse accessible passing evidence only when relevant source inputs, build flags, dependencies, environment, platform, scenario, and checker remain compatible and within maximum age. Record compatibility across intervening changes. A matching commit alone is insufficient. Avoid duplicate execution through nested runners.
- Budget complete scenarios, including setup and cleanup. Use isolated parallel workers for independent checks; serialize shared-resource and timing-sensitive work. Never shorten a scenario or weaken assertions to fit the window.
- Match proof to the claim: use actual entrypoints, rendered behavior, real services or peers, and shipped artifacts where those properties matter. Component tests and simulations establish only what they exercise. Zero matches, skipped bodies, missing capabilities, and an exit code without completion assertions are not passes.
- A numerical change (a kernel, a collective, a layout) gets a numerical comparison in the serving configuration it will run in: logprobs on fixed prompts against an independent oracle or the prior path. Coherent sampled text is not a numerical check, and exactness shown on one rank or in a standalone harness does not cover the in-graph, multi-rank path. A four-card row-amax exchange read as coherent while it moved first-token logprobs by up to 1.5 nats and changed 3 of 8 top-1 tokens; the logprob A/B against the one-card server found it (2026-12-19).
- At a recipe's first boot, read the server's own "non-default args" line against the intended configuration and check one effect per flag that carries numerics. A launcher flag passed in the wrong syntax is accepted silently: a skip list quoted as a JSON array reached the engine as one literal string, and every layer took the quantized K/V the list was meant to exclude (2026-12-19).
- A speed change that reorders a kernel's floating-point sums is judged on three numbers, reported together: per-call agreement with the old kernel (bit-identical, one unit, or a tolerance), the end-to-end logprob shift against a boot of the previous server, and the size of a rounding the reference design already carries (Muse Glimmer: the tiled attention kernel moved logprobs by a mean of 0.0027 against 0.023 for Meta's split-K; a 64-token tile moved attention outputs by 3e-3 and stayed opt-in).
- Preserve first failures and counterevidence. Investigate with focused checks; a passing retry without an explanation does not erase the failure. Track unresolved defects and overdue coverage across intervals.

Read and update [scratch records](../scratch-space/SKILL.md) in `agents/scratch/`: candidate identity, selected/reused/passed/failed/blocked/deferred checks, retained evidence, limitations, and next due work. These conventions do not install a scheduler.
