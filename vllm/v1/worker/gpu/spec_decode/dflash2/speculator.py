# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_tp_group
from vllm.profiler.lifecycle import lifecycle
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

# Env-gated candidate ring (VLLM_CAND_RING): per-round (candidate_ids,
# scores, draft_tokens) clones from _sample_path, flushed every 500 rounds.
_cand_ring: list = []
_hs_stats: list = []


def _cand_ring_flush(pid: int) -> None:
    import os
    import pickle

    out_dir = os.environ.get("VLLM_CAND_RING")
    if not out_dir or not _cand_ring:
        return
    with open(os.path.join(out_dir, f"cand_ring_{pid}.dump"), "ab") as f:
        for ids, scores, drafts in _cand_ring:
            pickle.dump(
                {
                    "cand": ids.cpu().tolist(),
                    "scores": scores.float().cpu().tolist(),
                    "drafts": drafts.cpu().tolist(),
                },
                f,
            )
    _cand_ring.clear()
    if _hs_stats:
        with open(os.path.join(out_dir, f"hs_stats_{pid}.dump"), "ab") as f:
            for nan_cnt, absmax in _hs_stats:
                pickle.dump(
                    {"nan": nan_cnt.tolist(), "absmax": absmax.tolist()}, f
                )
        _hs_stats.clear()


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float64 if USE_FP64 else tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        sample_pos = tl.load(sample_pos_ptr + flat) - 1
        _, index = gumbel_noised_argmax(
            scores,
            candidates,
            mask & valid,
            spec_step_seed(seed, step),
            sample_pos,
            temperature if SAMPLE_PROBABILISTIC else 0.0,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
        )

        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        # NaN scores make the argmax index match nowhere / run past the
        # candidate row; clamp to candidate 0 (a wrong draft is simply
        # rejected by the verify). Ported from the rtx3090 kvarn-v2 fix.
        index = tl.where(index >= top_k, 0, index)
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        previous = index


@triton.jit
def _cache_draft_logits_kernel(
    draft_logits_ptr,
    cached_candidate_ptr,
    candidate_ptr,
    scores_ptr,
    req_state_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    flat = tl.program_id(0)
    req_state = tl.load(req_state_ptr + flat)
    step = flat % num_steps
    offsets = tl.arange(0, BLOCK_K)
    mask = (req_state >= 0) & (offsets < top_k)
    candidate_base = flat * top_k
    cache_base = (req_state * num_steps + step) * top_k
    old_token_ids = tl.load(cached_candidate_ptr + cache_base + offsets, mask=mask)
    logits_base = (
        draft_logits_ptr
        + req_state * draft_logits_stride_0
        + step * draft_logits_stride_1
    )
    tl.store(logits_base + old_token_ids, -float("inf"), mask=mask)
    token_ids = tl.load(candidate_ptr + candidate_base + offsets, mask=mask)
    scores = tl.load(scores_ptr + candidate_base + offsets, mask=mask)
    tl.store(logits_base + token_ids, scores, mask=mask)
    tl.store(cached_candidate_ptr + cache_base + offsets, token_ids, mask=mask)


class CandidateSampler:
    """The shared DFlash2/LiLiCorr candidate walk and realized proposal cache."""

    def __init__(
        self, max_num_reqs: int, num_steps: int, top_k: int, device: torch.device
    ):
        self.num_steps = num_steps
        self.top_k = top_k
        self.scores = torch.empty(
            max_num_reqs, num_steps, top_k, dtype=torch.float32, device=device
        )
        self.cached_candidate_ids = torch.zeros(
            self.scores.shape, dtype=torch.int64, device=device
        )

    def sample(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        num_reqs: int,
        sample_pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_logits: torch.Tensor | None,
        use_fp64: bool,
    ) -> None:
        candidate_ids = candidate_ids.contiguous()
        sample_pos = sample_pos.contiguous()
        idx_mapping = idx_mapping.contiguous()
        block_k = triton.next_power_of_2(self.top_k)
        _selector_walk_kernel[(num_reqs,)](
            scores.contiguous(),
            candidate_ids.contiguous(),
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            self.scores,
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            SAMPLE_PROBABILISTIC=draft_logits is not None,
            USE_FP64=use_fp64,
            num_warps=1,
        )

        if draft_logits is not None:
            self._cache_draft_logits(
                candidate_ids, num_reqs * self.num_steps, idx_mapping, draft_logits
            )

    def _cache_draft_logits(
        self,
        candidate_ids: torch.Tensor,
        num_sample: int,
        idx_mapping: torch.Tensor,
        draft_logits: torch.Tensor,
    ) -> None:
        block_k = triton.next_power_of_2(self.top_k)
        _cache_draft_logits_kernel[(num_sample,)](
            draft_logits,
            self.cached_candidate_ids,
            candidate_ids,
            self.scores,
            idx_mapping,
            draft_logits.stride(0),
            draft_logits.stride(1),
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            num_warps=1,
        )


class DFlash2Speculator(DFlashSpeculator):
    _speculator_name = "DFlash2"
    _candidate_top_k_key = "selector_top_k"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        # GOALOPT iter 10: adaptive lookup-assisted drafting. Greedy
        # requests only - the rejection kernel verifies greedy proposals
        # by exact target-argmax chain match, which is proposal-source
        # agnostic, so lookup proposals are distribution-exact with zero
        # rejection-path changes. Non-greedy rows keep the neural walk
        # (their acceptance needs the draft distribution).
        self._lookup_enabled = (
            os.environ.get("VLLM_DF2_LOOKUP", "0") == "1"
        )
        self._lookup_ib = None
        self._lookup_min_n = int(os.environ.get("VLLM_DF2_LOOKUP_MIN_N", "12"))
        self._lookup_max_n = int(os.environ.get("VLLM_DF2_LOOKUP_MAX_N", "32"))
        self._lookup_hits = 0
        self._lookup_rounds = 0
        draft_config = self.draft_model_config.hf_config.dflash_config
        self.selector_top_k = int(draft_config[self._candidate_top_k_key])
        # Upstream code paths reference the same value as ``top_k``.
        self.top_k = self.selector_top_k
        self._anchor_indices = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
            * self.num_query_per_req
        )
        self.candidate_sampler = CandidateSampler(
            self.max_num_reqs, self.num_speculative_steps, self.selector_top_k, device
        )
        self._selector_scores = self.candidate_sampler.scores
        self._cached_candidate_ids = self.candidate_sampler.cached_candidate_ids

    @lifecycle("draft.propose")
    def propose(self, *args, **kwargs):
        # Stash the input batch (full token histories) for the lookup
        # override; the base class signature keeps positional args.
        if len(args) >= 1:
            self._lookup_ib = args[0]
        try:
            return super().propose(*args, **kwargs)
        finally:
            self._lookup_ib = None

    def _lookup_override(self, num_reqs: int) -> None:
        if not self._lookup_enabled:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        ib = self._lookup_ib
        if ib is None or getattr(ib, "token_ids_cpu", None) is None:
            return
        # Mode 2 also drafts non-greedy rows from lookup matches; the
        # rejection sampler consumes the flags (one-hot q semantics).
        allow_sampled = os.environ.get("VLLM_DF2_LOOKUP") == "2"
        flags = torch.zeros(
            max(num_reqs, 1), dtype=torch.int8, device=self.draft_tokens.device
        )
        from vllm.v1.spec_decode.ngram_proposer import (
            _find_longest_matched_ngram_and_propose_tokens,
        )

        k = self.num_speculative_steps
        temp_cpu = getattr(ib, "temperature_cpu", None)
        token_cpu = ib.token_ids_cpu
        nts = ib.num_tokens_no_spec
        self._lookup_rounds += 1
        for row in range(num_reqs):
            req_state = int(self.sample_idx_mapping[row])
            if temp_cpu is not None and temp_cpu[req_state] != 0.0 and not (
                allow_sampled
            ):
                continue  # mode 1 is greedy-only
            n = int(nts[req_state])
            if n < self._lookup_max_n + k:
                continue
            ctx = token_cpu[req_state, :n]
            try:
                out = _find_longest_matched_ngram_and_propose_tokens(
                    origin_tokens=ctx,
                    min_ngram=self._lookup_min_n,
                    max_ngram=self._lookup_max_n,
                    max_model_len=self.max_model_len,
                    k=k,
                )
            except Exception:
                continue
            if not out:
                continue
            proposal = list(out[:k])
            if len(proposal) < k:
                # Pad with the final proposed token; any padding that is
                # not what the target wants is rejected by the argmax
                # chain (same as any neural mismatch) - never OOB ids.
                proposal = proposal + [proposal[-1]] * (k - len(proposal))
            row_t = torch.tensor(
                proposal,
                dtype=self.draft_tokens.dtype,
                device=self.draft_tokens.device,
            )
            self.draft_tokens[row] = row_t
            self._lookup_hits += 1
            flags[row] = 1
        if allow_sampled:
            # Avoid a .any() device sync; an all-zero mask is harmless.
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
                set_lookup_flags,
            )

            set_lookup_flags(flags)

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # fp32 so the walk and the rejection that checks it read the same
        # distribution; -inf because the cache kernel writes only the K
        # candidates.
        return torch.float32, -float("inf")

    def _sample_path(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        num_reqs: int,
    ) -> None:
        if os.environ.get("VLLM_CAND_RING") and not torch.cuda.is_current_stream_capturing():
            _cand_ring.append(
                (candidate_ids.detach().clone(), scores.detach().clone(),
                 self.draft_tokens.detach().clone()))
            if len(_cand_ring) >= 500:
                _cand_ring_flush(os.getpid())
        self.candidate_sampler.sample(
            candidate_ids, scores, num_reqs, self.sample_pos,
            self.sample_idx_mapping, self.temperature, self.seeds,
            self.draft_tokens, self.draft_logits, self.use_fp64_gumbel,
        )

    def _cache_draft_logits(self, candidate_ids: torch.Tensor, num_sample: int) -> None:
        import os as _os
        if _os.environ.get("VLLM_DF_CACHE_BYPASS"):
            # Diagnostic A/B (garble hunt pass 53): rewrite the cache
            # densely each round — fill -inf then index_put THIS round's
            # candidates/scores for every (req_state, step). If the garble
            # vanishes, the incremental mask/rewrite kernel is convicted.
            draft_logits = self.draft_logits
            assert draft_logits is not None
            with torch.no_grad():
                dev = draft_logits.device
                steps = self.num_speculative_steps
                r_states = self.sample_idx_mapping[:num_sample].long()
                step_idx = (
                    torch.arange(num_sample, device=dev) % steps
                )
                flat_ids = candidate_ids.reshape(num_sample, -1).long()
                flat_scores = (
                    self._selector_scores[:num_sample // steps]
                    .reshape(num_sample, -1)
                )
                draft_logits.fill_(float("-inf"))
                for k in range(flat_ids.shape[1]):
                    draft_logits[r_states, step_idx, flat_ids[:, k]] = (
                        flat_scores[:, k]
                    )
                del r_states, step_idx, flat_ids, flat_scores
            return
        draft_logits = self.draft_logits
        assert draft_logits is not None
        block_k = triton.next_power_of_2(self.selector_top_k)
        _cache_draft_logits_kernel[(num_sample,)](
            draft_logits,
            self._cached_candidate_ids,
            candidate_ids,
            self._selector_scores,
            self.sample_idx_mapping,
            draft_logits.stride(0),
            draft_logits.stride(1),
            num_steps=self.num_speculative_steps,
            top_k=self.selector_top_k,
            BLOCK_K=block_k,
            num_warps=1,
        )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        from vllm.utils import step_timeline as _TL  # noqa: PLC0415

        if _TL.enabled():
            _TL.mark("d.model")
        last_hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        if _TL.enabled():
            _TL.mark("d.candidates")
        num_sample = num_reqs * self.num_speculative_steps
        hidden_states = last_hidden_states[self.sample_indices[:num_sample]].view(
            num_reqs, self.num_speculative_steps, -1
        )
        if os.environ.get("VLLM_CAND_RING") and not torch.cuda.is_current_stream_capturing():
            # cheap GPU-side stats: per-(req, step) NaN count + absmax of
            # the draft hidden states (flushed with the candidate ring).
            _hs_stats.append(
                (
                    hidden_states.isnan().sum(dim=-1).cpu(),
                    hidden_states.abs().amax(dim=-1).cpu(),
                )
            )
        from vllm import quant_audit_recorder as _qa

        if _qa._enabled() and not torch.cuda.is_current_stream_capturing():
            _qa.record_draft(
                last_hidden_states[:32], self.draft_tokens[:8], 0
            )
        if os.environ.get("VLLM_SPEC_DEBUG_DUMP") and not torch.cuda.is_current_stream_capturing():
            hs = hidden_states[0, 0]
            print(
                f"[SPEC-DBG4] hs[0,0] nan={int(hs.isnan().sum())}/{hs.numel()} "
                f"absmax={hs.abs().max().item():.3f} "
                f"in_ids[:6]={self.input_buffers.input_ids[:6].cpu().tolist()} "
                f"full_hs_nan={int(last_hidden_states.isnan().sum())}/{last_hidden_states.numel()}",
                flush=True,
            )
        candidate_ids, unary_logits = self.model.compute_candidates(
            hidden_states.flatten(0, 1)
        )
        candidate_ids = candidate_ids.view(
            num_reqs, self.num_speculative_steps, self.top_k
        )
        unary_logits = unary_logits.view_as(candidate_ids)
        if os.environ.get("VLLM_DFLASH_AUDIT"):
            from vllm import quant_audit_recorder as _qa

            _qa.record_dflash_stage(
                "candidates",
                hidden=hidden_states,
                ids=candidate_ids,
                unary=unary_logits,
            )
        anchor_token_ids = self.input_buffers.input_ids[self._anchor_indices[:num_reqs]]
        if os.environ.get("VLLM_SPEC_DEBUG_DUMP") and not torch.cuda.is_current_stream_capturing():
            n = min(num_reqs, 4)
            print(
                f"[SPEC-DBG3] reqs={num_reqs} cand[0,0,:6]="
                f"{candidate_ids[0,0,:6].cpu().tolist()} "
                f"cand[0,1,:6]={candidate_ids[0,1,:6].cpu().tolist()} "
                f"unary[0,0,:4]={unary_logits[0,0,:4].float().cpu().tolist()} "
                f"anchor[:4]={anchor_token_ids[:n].view(-1)[:4].cpu().tolist() if anchor_token_ids.numel() else 'none'}",
                flush=True,
            )
        if _TL.enabled():
            _TL.mark("d.score")
        scores = self._score_candidates(candidate_ids, unary_logits, hidden_states)
        if _TL.enabled():
            _TL.mark("d.sample")
        # Degenerate (ultra-peaked) distributions can NaN the selector scores;
        # NaN poisons both the walk (index runs past the candidate row) and
        # the cached draft logits the rejection sampler reads (a NaN lse turns
        # the whole residual -inf, tie-breaking the resample to a constant
        # token). Sanitize to finite; verify stays exact. Ported from the
        # rtx3090 kvarn-v2 fix. Pure GPU op, cudagraph-capture-safe.
        scores = torch.nan_to_num(scores, nan=-1e30, posinf=1e30, neginf=-1e30)
        self._sample_path(candidate_ids, scores, num_reqs)
        if getattr(self, "enable_adaptive_verification", False):
            self._maybe_predict_acceptance(
                self.candidate_sampler.scores[:num_reqs].flatten(0, 1),
                self.sample_idx_mapping[:num_sample],
                self.sample_col[:num_sample],
            )
        # GOALOPT iter 10: adaptive lookup override (greedy rows, exact
        # target-argmax chain verification) ahead of the TP broadcast so
        # every rank verifies the same proposals.
        self._lookup_override(num_reqs)
        if os.environ.get("VLLM_TP_SAMPLE_SYNC") == "1":
            # The target verify must see the same draft path on every TP rank.
            # A rank-local selector decision otherwise changes the verify
            # inputs and can leave the ranks with different accepted counts.
            get_tp_group().broadcast(self.draft_tokens[:num_reqs], src=0)
        if os.environ.get("VLLM_DFLASH_AUDIT"):
            from vllm import quant_audit_recorder as _qa

            _qa.record_dflash_stage(
                "selector",
                scores=scores,
                selected=self.draft_tokens[:num_reqs],
                anchor=anchor_token_ids,
            )
        if self.draft_logits is not None and os.environ.get("VLLM_DF_CACHE_BYPASS"):
            self._cache_draft_logits(candidate_ids, num_sample)


    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        num_reqs = candidate_ids.shape[0]
        anchor_token_ids = self.input_buffers.input_ids[
            : num_reqs * self.num_query_per_req : self.num_query_per_req
        ]
        return self.model.model.candidate_selector(
            candidate_ids, unary_logits, hidden_states, anchor_token_ids
        )
