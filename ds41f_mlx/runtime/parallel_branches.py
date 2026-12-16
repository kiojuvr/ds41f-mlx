"""Prefix-shared intra-request parallel branching & Skeleton-of-Thought runner.

Repurposes DeepSeek-V4.1-Flash's ultra-sparse MoE batched throughput (2.57x at B=4,
3.67x at B=8, 4.67x at B=16) to accelerate a SINGLE user's task by executing B
prefix-shared branches simultaneously in one weight-streaming pass via Overlay #20
(`forward_ragged_branches`), combined with Joint Cost-Aware Ragged DSpark speculative
decoding (total verify rows sum(1 + k_b) <= 16).

Key invariants:
- Shared prefix is prefilled ONCE and forked via `clone_pair` (immutable prefix arrays).
- Joint DP draft allocator uses strictly static measured hardware cost constants (never
  wall-clock feedback), preserving 100% bit-exact greedy equivalence vs sequential runs.
- Each finished branch leaves its 40-layer target cache + 3-layer DSpark rings aligned.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np

from ds41f_mlx.serving.paired_checkpoint import clone_pair

# Measured post-Overlay-#16 M3 Ultra Flash-1214 direct verify backbone latency (ms)
# for diverse rows R = 1..16 (exp2_r1_to_r16['diverse'], interpolated at odd R > 8).
RAGGED_BACKBONE_MS_16: tuple[float, ...] = (
    27.8,
    34.3,
    39.5,
    43.3,
    48.5,
    52.2,
    56.9,
    60.6,
    66.6,
    72.6,
    76.9,
    81.2,
    84.7,
    88.3,
    91.8,
    95.3,
)

MAX_RAGGED_ROWS: int = 16
MAX_SPEC_BRANCHES: int = 8
DEFAULT_FIXED_OVERHEAD_MS: float = 3.5
DEFAULT_DSPARK_BRANCH_MS: float = 0.5
CONTEXT_COST_BUMP_PER_8K_MS: float = 0.08


def adjust_verify_cost_curve(
    base_curve: Sequence[float],
    cache_start: int,
    *,
    bump_per_8k: float = CONTEXT_COST_BUMP_PER_8K_MS,
) -> tuple[float, ...]:
    """Deterministic static context-length per-row indexer cost adjustment (>16K).

    Mirrors ``batch_generator._adjust_verify_cost_curve`` so P1 Linear DP, P2A Markov
    Tree, and P3 Ragged Multi-Branch DP share one exact static cost model (never wall-clock).
    """
    steps = max(0, (int(cache_start) - 16384) // 8192)
    if steps <= 0 or bump_per_8k <= 0.0:
        return tuple(float(v) for v in base_curve)
    bump = float(bump_per_8k) * steps
    return tuple(float(v) + bump * idx for idx, v in enumerate(base_curve))


def allocate_ragged_draft_budget(
    branch_survs: Sequence[Sequence[float]],
    *,
    max_total_rows: int = MAX_RAGGED_ROWS,
    backbone_cost_curve: Sequence[float] = RAGGED_BACKBONE_MS_16,
    fixed_overhead_ms: float = DEFAULT_FIXED_OVERHEAD_MS,
    dspark_branch_ms: float = DEFAULT_DSPARK_BRANCH_MS,
) -> list[int]:
    """Globally optimal ragged draft widths [k_0, ..., k_{B-1}] maximizing E[tok]/T(R).

    Each active branch b chooses k_b in [0 .. len(branch_survs[b])], consuming (1 + k_b)
    target verify rows and yielding expected tokens 1 + sum(branch_survs[b][:k_b]),
    subject to sum(1 + k_b) <= max_total_rows. Strictly deterministic (no timing feedback).
    """
    b_cnt = len(branch_survs)
    if b_cnt == 0:
        return []
    if max_total_rows < b_cnt:
        raise ValueError(f"max_total_rows={max_total_rows} < active branches={b_cnt}")

    # Precompute expected tokens per branch for each draft width k_b
    gains: list[list[float]] = []
    for surv in branch_survs:
        g = [1.0]
        acc = 1.0
        for s in surv:
            acc += float(s)
            g.append(acc)
        gains.append(g)

    neg_inf = -1e30
    dp = [[neg_inf] * (max_total_rows + 1) for _ in range(b_cnt + 1)]
    choice = [[0] * (max_total_rows + 1) for _ in range(b_cnt + 1)]
    dp[0][0] = 0.0

    for b in range(b_cnt):
        g_b = gains[b]
        max_k = len(g_b) - 1
        rem_branches = b_cnt - 1 - b
        row_hi = max_total_rows - rem_branches
        for prev_r in range(b, row_hi):
            base_val = dp[b][prev_r]
            if base_val <= neg_inf * 0.5:
                continue
            lim_k = min(max_k, row_hi - prev_r - 1)
            for k in range(lim_k + 1):
                nr = prev_r + 1 + k
                cand = base_val + g_b[k]
                if cand > dp[b + 1][nr]:
                    dp[b + 1][nr] = cand
                    choice[b + 1][nr] = k

    def cost_of(r_n: int) -> float:
        idx = r_n - 1
        if idx < len(backbone_cost_curve):
            bb = float(backbone_cost_curve[idx])
        else:
            step = max(1e-3, float(backbone_cost_curve[-1]) - float(backbone_cost_curve[-2]))
            bb = float(backbone_cost_curve[-1]) + step * (idx - (len(backbone_cost_curve) - 1))
        return bb + fixed_overhead_ms + dspark_branch_ms * b_cnt

    best_r = b_cnt
    best_score = -1.0
    for r in range(b_cnt, max_total_rows + 1):
        val = dp[b_cnt][r]
        if val <= neg_inf * 0.5:
            continue
        sc = val / max(1e-6, cost_of(r))
        if sc > best_score:
            best_score = sc
            best_r = r

    alloc = [0] * b_cnt
    cur_r = best_r
    for b in range(b_cnt - 1, -1, -1):
        k = choice[b + 1][cur_r]
        alloc[b] = k
        cur_r -= 1 + k
    return alloc


def _draft_width_for_active(active_count: int, max_depth: int, max_total_rows: int) -> int:
    if active_count <= 0 or active_count > MAX_SPEC_BRANCHES:
        return 0
    spare = max_total_rows - active_count
    if spare <= 0:
        return 0
    # Size per-branch draft width so B * d <= 16 fits in ONE batched DSpark pass!
    if active_count <= 3:
        return min(max_depth, spare)
    if active_count == 4:
        return min(max_depth, 4, spare)
    if active_count == 5:
        return min(max_depth, 3, spare)
    return min(max_depth, 2, spare)


@dataclass
class BranchResult:
    branch_index: int
    prompt_tokens: tuple[int, ...]
    generated_tokens: list[int]
    finish_reason: str
    cycles: int = 0
    drafted: int = 0
    accepted: int = 0
    target_cache: list[Any] | None = None
    dspark_rings: list[Any] | None = None


@dataclass
class ParallelBatchResult:
    branches: list[BranchResult]
    shared_prefix_tokens: int
    shared_prefill_s: float
    suffix_prefill_s: float
    decode_s: float
    total_generated_tokens: int
    total_cycles: int
    backbone_ms: float
    dspark_ms: float
    rollback_ms: float
    ragged_row_histogram: dict[int, int] = field(default_factory=dict)

    @property
    def aggregate_decode_tok_s(self) -> float:
        return self.total_generated_tokens / self.decode_s if self.decode_s > 0 else 0.0


class PrefixSharedBranchRunner:
    """Execute B prefix-shared branches in parallel with bit-exact ragged DSpark verification."""

    def __init__(
        self,
        language_model: Any,
        *,
        prefill_step_size: int = 2048,
        max_total_rows: int = MAX_RAGGED_ROWS,
        max_spec_branches: int = MAX_SPEC_BRANCHES,
        backbone_cost_curve: Sequence[float] = RAGGED_BACKBONE_MS_16,
    ) -> None:
        self.lm = language_model
        self.prefill_step_size = int(prefill_step_size)
        self.max_total_rows = max(1, min(MAX_RAGGED_ROWS, int(max_total_rows)))
        self.max_spec_branches = max(0, min(self.max_total_rows, int(max_spec_branches)))
        self.backbone_cost_curve = tuple(float(v) for v in backbone_cost_curve)

    def _prefill_tokens(self, tokens: Sequence[int], cache: list[Any], rings: list[Any] | None, mx: Any) -> None:
        n = len(tokens)
        step = self.prefill_step_size
        for pos in range(0, n, step):
            chunk = mx.array([list(map(int, tokens[pos : pos + step]))], dtype=mx.uint32)
            if rings is not None:
                _, hidden = self.lm(chunk, cache=cache, return_dspark_hidden=True)
                self.lm.dspark_append_context(hidden, rings)
            else:
                self.lm(chunk, cache=cache)
            mx.eval([x for c in cache for x in c.cache if x is not None])
            if rings is not None:
                mx.eval([r.keys for r in rings if r.keys is not None])

    def _draft_branch_greedy(
        self,
        hidden_rows: Any,
        anchor_id: int,
        rings: list[Any],
        depth: int,
        mx: Any,
    ) -> tuple[Any, Any]:
        """Run DSpark proposal + Markov argmax + ConfidenceHead for one greedy branch."""
        drafts_l, probs_l = self._draft_branches_greedy(
            [hidden_rows], [anchor_id], [rings], depth, mx
        )
        return drafts_l[0], probs_l[0]

    def _draft_branches_greedy(
        self,
        hiddens_list: Sequence[Any],
        anchor_ids: Sequence[int],
        rings_list: Sequence[list[Any]],
        depth: int,
        mx: Any,
    ) -> tuple[list[Any], list[Any]]:
        """Run batched DSpark context append + proposal + Markov argmax + ConfidenceHead
        across all active greedy branches in ONE weight-streaming pass."""
        b_cnt = len(anchor_ids)
        if b_cnt == 0:
            return [], []
        anchors = [mx.array([[int(a)]], dtype=mx.uint32) for a in anchor_ids]
        if b_cnt >= 2 and hasattr(self.lm, "dspark_forward_branches"):
            logits_list, hidden_list = self.lm.dspark_forward_branches(
                list(hiddens_list), anchors, list(rings_list), draft_length=depth
            )
        else:
            logits_list, hidden_list = [], []
            for hb, anc, rb in zip(hiddens_list, anchors, rings_list):
                lg, hd = self.lm.dspark_forward(hb, anc, rb, draft_length=depth)
                logits_list.append(lg)
                hidden_list.append(hd)

        markov_argmax = self.lm.dspark_markov_argmax
        drafts_out: list[Any] = []
        embs_per_branch: list[Any] = []
        for b in range(b_cnt):
            lg_b = logits_list[b]
            draft_toks = []
            embs = []
            prev = anchors[b].reshape(1)
            for idx in range(depth):
                tok, emb = markov_argmax(prev, lg_b[0, idx])
                tok = tok.reshape(1).astype(mx.uint32)
                draft_toks.append(tok)
                embs.append(emb)
                prev = tok
            drafts_out.append(mx.concatenate(draft_toks))
            embs_per_branch.append(mx.stack(embs, axis=1))  # (1, depth, rank)

        h_cat = mx.concatenate(hidden_list, axis=0)  # (B, depth, dim)
        e_cat = mx.concatenate(embs_per_branch, axis=0)  # (B, depth, rank)
        conf_logits = self.lm.dspark_confidence(h_cat, e_cat)
        if conf_logits is not None:
            probs_all = mx.sigmoid(conf_logits.astype(mx.float32))
            probs_out = [probs_all[b] for b in range(b_cnt)]
        else:
            probs_out = [mx.full((depth,), 0.75, dtype=mx.float32) for _ in range(b_cnt)]
        return drafts_out, probs_out

    def _sample_row(self, logits_1d: Any, temperature: float, top_p: float, mx: Any) -> Any:
        if temperature <= 0.0:
            return mx.argmax(logits_1d, axis=-1).astype(mx.int32)
        scaled = logits_1d.astype(mx.float32) * (1.0 / float(temperature))
        if 0.0 < top_p < 1.0:
            lse = mx.logsumexp(scaled, axis=-1, keepdims=True)
            probs = mx.exp(scaled - lse)
            order = mx.argsort(-probs, axis=-1)
            sorted_p = mx.take_along_axis(probs, order, axis=-1)
            cum_p = mx.cumsum(sorted_p, axis=-1) - sorted_p
            keep = cum_p < float(top_p)
            filtered_logits = mx.where(keep, mx.take_along_axis(scaled, order, axis=-1), -float("inf"))
            idx = mx.random.categorical(filtered_logits)
            return order[idx].astype(mx.int32)
        return mx.random.categorical(scaled).astype(mx.int32)

    def run(
        self,
        shared_prefix: Sequence[int],
        branch_suffixes: Sequence[Sequence[int]],
        *,
        max_tokens: int | Sequence[int] = 256,
        stop_token_ids: Sequence[int] = (),
        temperature: float = 0.0,
        top_p: float = 0.95,
        speculation: bool = True,
        retain_caches: bool = False,
        base_pair: tuple[list[Any], list[Any]] | None = None,
        on_token: Callable[[int, int], None] | None = None,
    ) -> ParallelBatchResult:
        """Run B prefix-shared branches in parallel.

        Args:
            shared_prefix: Common prefix token IDs shared across all B branches.
            branch_suffixes: Per-branch suffix token IDs (length B; may be empty for Best-of-N).
            max_tokens: Per-branch token budget (int or length-B sequence).
            stop_token_ids: Token IDs that terminate a branch when emitted.
            temperature: 0.0 for bit-exact greedy; >0 for independent per-branch sampling.
            speculation: Enable Joint Cost-Aware Ragged DSpark speculative decode (greedy).
            retain_caches: Keep final per-branch target_cache and dspark_rings on BranchResult.
            base_pair: Optional pre-warmed (target_cache, dspark_rings) aligned to shared_prefix
                body (length len(shared_prefix) if all suffixes non-empty else len(shared_prefix)-1).
            on_token: Optional live callback(branch_index, token_id) invoked on each emitted token.
        """
        import mlx.core as mx

        prev_wired = None
        if mx.default_device() == mx.gpu and hasattr(mx, "set_wired_limit"):
            rec_limit = mx.device_info().get("max_recommended_working_set_size")
            if rec_limit is not None:
                got = mx.set_wired_limit(rec_limit)
                if got != rec_limit:
                    prev_wired = got
        try:
            return self._run_impl(
                shared_prefix,
                branch_suffixes,
                max_tokens=max_tokens,
                stop_token_ids=stop_token_ids,
                temperature=temperature,
                top_p=top_p,
                speculation=speculation,
                retain_caches=retain_caches,
                base_pair=base_pair,
                on_token=on_token,
                mx=mx,
            )
        finally:
            if prev_wired is not None:
                mx.synchronize()
                mx.set_wired_limit(prev_wired)

    def _run_impl(
        self,
        shared_prefix: Sequence[int],
        branch_suffixes: Sequence[Sequence[int]],
        *,
        max_tokens: int | Sequence[int],
        stop_token_ids: Sequence[int],
        temperature: float,
        top_p: float,
        speculation: bool,
        retain_caches: bool,
        base_pair: tuple[list[Any], list[Any]] | None,
        on_token: Callable[[int, int], None] | None,
        mx: Any,
    ) -> ParallelBatchResult:
        b_cnt = len(branch_suffixes)
        if b_cnt == 0:
            raise ValueError("branch_suffixes must contain at least 1 branch")
        if isinstance(max_tokens, int):
            max_toks = [int(max_tokens)] * b_cnt
        else:
            max_toks = [int(x) for x in max_tokens]
            if len(max_toks) != b_cnt:
                raise ValueError("max_tokens sequence length must match branch count")
        if any(m < 1 for m in max_toks):
            raise ValueError("Each branch max_tokens must be >= 1")

        prefix_list = [int(t) for t in shared_prefix]
        suffix_lists = [[int(t) for t in s] for s in branch_suffixes]
        all_nonempty = all(len(s) >= 1 for s in suffix_lists)
        body_len = len(prefix_list) if all_nonempty else len(prefix_list) - 1
        if body_len < 1:
            raise ValueError("Shared prefix must have at least 1 body token (2 tokens if suffixes empty)")
        prefix_body = prefix_list[:body_len]
        eff_suffixes = [prefix_list[body_len:] + s for s in suffix_lists]
        full_prompts = [tuple(prefix_body + s) for s in eff_suffixes]

        is_greedy = float(temperature) <= 0.0
        has_dspark = (
            getattr(self.lm, "_config", None) is not None
            and bool(getattr(self.lm._config, "preserve_mtp", False))
            and hasattr(self.lm, "dspark_forward")
            and hasattr(self.lm, "dspark_markov_argmax")
        )
        use_spec = bool(speculation and is_greedy and has_dspark and self.max_spec_branches > 0)
        max_dspark_depth = (
            int(getattr(self.lm._config, "dspark_block_size", 5) or 5) if use_spec else 0
        )
        need_rings = bool(use_spec or (retain_caches and has_dspark))
        stop_set = frozenset(int(t) for t in stop_token_ids)

        # 1. Shared prefix prefill (ONCE for all B branches!)
        t_pre0 = perf_counter()
        if base_pair is not None:
            base_cache, base_rings = base_pair
            if base_cache[0].size() != body_len:
                raise ValueError(
                    f"base_pair frontier {base_cache[0].size()} != shared prefix body {body_len}"
                )
            if need_rings and (base_rings is None or base_rings[0].offset != body_len):
                raise ValueError("base_pair DSpark rings missing or unaligned")
        else:
            base_cache = self.lm.make_cache()
            base_rings = self.lm.make_dspark_cache() if need_rings else None
            self._prefill_tokens(prefix_body, base_cache, base_rings, mx)
        shared_prefill_s = perf_counter() - t_pre0

        # 2. Fork B branches from shared prefix checkpoint & prefill short suffixes
        t_suf0 = perf_counter()
        caches: list[list[Any]] = []
        rings_list: list[list[Any] | None] = []
        for b in range(b_cnt):
            if need_rings:
                cb, rb = clone_pair(base_cache, base_rings, mx)
            else:
                cb, _ = clone_pair(base_cache, (), mx)
                rb = None
            suf_body = eff_suffixes[b][:-1]
            if suf_body:
                self._prefill_tokens(suf_body, cb, rb, mx)
            caches.append(cb)
            rings_list.append(rb)

        # Batched terminal-prompt-token step across all B branches (chunks of <= max_total_rows)
        holistic_opt = bool(getattr(self.lm, "_omlx_supports_holistic_opt", False))
        use_argmax_only = bool(is_greedy and holistic_opt)
        last_toks = [mx.array([[s[-1]]], dtype=mx.uint32) for s in eff_suffixes]
        last_toks_host = [np.asarray([[s[-1]]], dtype=np.int64) for s in eff_suffixes]
        first_ids: list[int] = [0] * b_cnt
        first_hiddens: list[Any] = [None] * b_cnt
        for c0 in range(0, b_cnt, self.max_total_rows):
            c1 = min(b_cnt, c0 + self.max_total_rows)
            if holistic_opt:
                out = self.lm.forward_ragged_branches(
                    last_toks[c0:c1],
                    caches[c0:c1],
                    verify=False,
                    return_dspark_hidden=need_rings,
                    _branch_ids_host=last_toks_host[c0:c1],
                    return_argmax_only=use_argmax_only,
                )
            else:
                out = self.lm.forward_ragged_branches(
                    last_toks[c0:c1],
                    caches[c0:c1],
                    verify=False,
                    return_dspark_hidden=need_rings,
                )
            if need_rings:
                lg_chunk, hd_chunk = out
            else:
                lg_chunk, hd_chunk = out, [None] * (c1 - c0)
            if use_argmax_only:
                tok_vals = mx.concatenate([t[0, -1:] for t in lg_chunk]).tolist()
            else:
                sampled = [
                    self._sample_row(lg_chunk[i][0, -1], temperature, top_p, mx).reshape(1)
                    for i in range(c1 - c0)
                ]
                tok_vals = mx.concatenate(sampled).tolist()
            for i in range(c1 - c0):
                first_ids[c0 + i] = int(tok_vals[i])
                first_hiddens[c0 + i] = hd_chunk[i]
        suffix_prefill_s = perf_counter() - t_suf0

        # Emit first token per branch & prime initial DSpark drafts
        generated: list[list[int]] = [[] for _ in range(b_cnt)]
        finish_reasons: list[str] = [""] * b_cnt
        cycles_per_b = [0] * b_cnt
        drafted_per_b = [0] * b_cnt
        accepted_per_b = [0] * b_cnt
        next_mains: list[int] = list(first_ids)
        active: list[int] = []

        for b in range(b_cnt):
            tok0 = first_ids[b]
            generated[b].append(tok0)
            if on_token is not None:
                on_token(b, tok0)
            if tok0 in stop_set:
                finish_reasons[b] = "stop"
            elif len(generated[b]) >= max_toks[b]:
                finish_reasons[b] = "length"
            else:
                active.append(b)

        t_dec0 = perf_counter()
        backbone_ms = 0.0
        dspark_ms = 0.0
        rollback_ms = 0.0
        total_cycles = 0
        row_hist: dict[int, int] = {}

        # Prime initial DSpark context + drafts for active branches (batched!)
        branch_drafts: list[Any] = [None] * b_cnt
        branch_probs: list[Any] = [None] * b_cnt
        if need_rings:
            t_ds0 = perf_counter()
            init_eval = []
            d_init = (
                _draft_width_for_active(len(active), max_dspark_depth, self.max_total_rows)
                if use_spec
                else 0
            )
            active_set = set(active)
            draft_b = [b for b in range(b_cnt) if b in active_set and d_init > 0]
            ctx_only_b = [b for b in range(b_cnt) if not (b in active_set and d_init > 0)]
            if draft_b:
                drs, prs = self._draft_branches_greedy(
                    [first_hiddens[b] for b in draft_b],
                    [next_mains[b] for b in draft_b],
                    [rings_list[b] for b in draft_b],
                    d_init,
                    mx,
                )
                for b, dr, pr in zip(draft_b, drs, prs):
                    branch_drafts[b] = dr
                    branch_probs[b] = pr
                    init_eval.extend([dr, pr])
            if ctx_only_b:
                if len(ctx_only_b) >= 2 and hasattr(self.lm, "dspark_append_context_branches"):
                    self.lm.dspark_append_context_branches(
                        [first_hiddens[b] for b in ctx_only_b],
                        [rings_list[b] for b in ctx_only_b],
                    )
                else:
                    for b in ctx_only_b:
                        self.lm.dspark_append_context(first_hiddens[b], rings_list[b])
                for b in ctx_only_b:
                    init_eval.extend([r.keys for r in rings_list[b] if r.keys is not None])
            if init_eval:
                mx.async_eval(*init_eval)
            dspark_ms += (perf_counter() - t_ds0) * 1000.0

        # 3. Main parallel decode loop (ragged DSpark verify when active <= max_spec_branches,
        #    pure batched decode otherwise)
        while active:
            a_cnt = len(active)
            if use_spec and a_cnt <= self.max_spec_branches and all(branch_drafts[b] is not None for b in active):
                # Read all active branches' survival curves & draft ids in ONE coalesced host sync
                p_lens = [int(branch_probs[b].shape[0]) for b in active]
                d_lens = [int(branch_drafts[b].shape[0]) for b in active]
                probs_cat = (
                    branch_probs[active[0]]
                    if a_cnt == 1
                    else mx.concatenate([branch_probs[b] for b in active])
                )
                drafts_cat = (
                    branch_drafts[active[0]]
                    if a_cnt == 1
                    else mx.concatenate([branch_drafts[b] for b in active])
                )
                mx.eval(probs_cat, drafts_cat)
                flat_probs = probs_cat.tolist()
                flat_drafts = drafts_cat.tolist()
                survs: list[list[float]] = []
                full_drafts_host: list[list[int]] = []
                p_off = 0
                d_off = 0
                for idx_i, b in enumerate(active):
                    pl = p_lens[idx_i]
                    dl = d_lens[idx_i]
                    probs_b = flat_probs[p_off : p_off + pl]
                    drafts_b = [int(x) for x in flat_drafts[d_off : d_off + dl]]
                    p_off += pl
                    d_off += dl
                    room = max(0, max_toks[b] - len(generated[b]) - 1)
                    cap = min(pl, room)
                    surv_b = []
                    acc = 1.0
                    for p_v in probs_b[:cap]:
                        acc *= float(p_v)
                        surv_b.append(acc)
                    survs.append(surv_b)
                    full_drafts_host.append(drafts_b)

                max_ctx = max((caches[b][0].size() for b in active), default=0)
                eff_curve = adjust_verify_cost_curve(self.backbone_cost_curve, max_ctx)
                k_alloc = allocate_ragged_draft_budget(
                    survs,
                    max_total_rows=self.max_total_rows,
                    backbone_cost_curve=eff_curve,
                )
                inputs_act = []
                inputs_act_host = []
                caches_act = []
                draft_slices: list[list[int]] = []
                r_tot = 0
                for idx_i, b in enumerate(active):
                    k_i = k_alloc[idx_i]
                    d_ids = full_drafts_host[idx_i][:k_i]
                    draft_slices.append(d_ids)
                    row_ids = [next_mains[b]] + d_ids
                    inp_i = mx.array([row_ids], dtype=mx.uint32)
                    inputs_act.append(inp_i)
                    inputs_act_host.append(np.asarray([row_ids], dtype=np.int64))
                    caches_act.append(caches[b])
                    r_tot += 1 + k_i
                row_hist[r_tot] = row_hist.get(r_tot, 0) + 1

                # ONE fused 40-layer ragged verify pass across ALL active branches!
                t_bb0 = perf_counter()
                if holistic_opt:
                    logits_list, hidden_list = self.lm.forward_ragged_branches(
                        inputs_act,
                        caches_act,
                        verify=True,
                        return_dspark_hidden=True,
                        _branch_ids_host=inputs_act_host,
                        return_argmax_only=use_argmax_only,
                    )
                else:
                    logits_list, hidden_list = self.lm.forward_ragged_branches(
                        inputs_act, caches_act, verify=True, return_dspark_hidden=True
                    )
                if use_argmax_only:
                    flat_targets = mx.concatenate([t[0] for t in logits_list]).tolist()
                else:
                    target_rows = [
                        mx.argmax(lg[0], axis=-1).astype(mx.int32) for lg in logits_list
                    ]
                    flat_targets = mx.concatenate(target_rows).tolist()
                backbone_ms += (perf_counter() - t_bb0) * 1000.0
                total_cycles += 1

                # Parse per-branch greedy acceptance, emit tokens, rollback caches
                next_active: list[int] = []
                commit_info: list[tuple[int, int, int, int, Any, bool]] = []
                off = 0
                for idx_i, b in enumerate(active):
                    k_i = k_alloc[idx_i]
                    r_i = 1 + k_i
                    t_ids = flat_targets[off : off + r_i]
                    off += r_i
                    d_ids = draft_slices[idx_i]
                    m_i = 0
                    while m_i < k_i and int(t_ids[m_i]) == d_ids[m_i]:
                        m_i += 1
                    emit_last = int(t_ids[m_i])
                    emitted = d_ids[:m_i] + [emit_last]

                    # Respect stop tokens and max_tokens
                    rem_budget = max_toks[b] - len(generated[b])
                    done_reason = ""
                    cut_len = len(emitted)
                    for j, tok in enumerate(emitted):
                        if j + 1 > rem_budget:
                            cut_len = j
                            done_reason = "length"
                            break
                        if tok in stop_set:
                            cut_len = j + 1
                            done_reason = "stop"
                            break
                    if not done_reason and len(generated[b]) + cut_len >= max_toks[b]:
                        done_reason = "length"
                    emitted = emitted[:cut_len]
                    m_eff = max(0, len(emitted) - 1)
                    emit_final = emitted[-1]

                    for tok in emitted:
                        generated[b].append(tok)
                        if on_token is not None:
                            on_token(b, tok)

                    cycles_per_b[b] += 1
                    drafted_per_b[b] += k_i
                    accepted_per_b[b] += m_eff
                    next_mains[b] = emit_final
                    if done_reason:
                        finish_reasons[b] = done_reason
                        commit_info.append((b, m_eff, k_i, emit_final, hidden_list[idx_i], True))
                    else:
                        next_active.append(b)
                        commit_info.append((b, m_eff, k_i, emit_final, hidden_list[idx_i], False))

                # Launch batched async DSpark next-block drafting BEFORE cache rollback
                # (DSpark reads only committed target hidden rows & its own rings, never
                # target caches, so GPU DSpark overlaps CPU rollback!)
                t_ds0 = perf_counter()
                next_d_len = _draft_width_for_active(
                    len(next_active), max_dspark_depth, self.max_total_rows
                )
                draft_items = []
                ctx_only_items = []
                for b, m_eff, _, emit_final, hid_b, is_done in commit_info:
                    h_comm = hid_b[:, : m_eff + 1]
                    if is_done or next_d_len <= 0:
                        if retain_caches or not is_done:
                            ctx_only_items.append((b, h_comm))
                        branch_drafts[b] = None
                        branch_probs[b] = None
                    else:
                        draft_items.append((b, h_comm, emit_final))
                ds_eval = []
                if draft_items:
                    drs, prs = self._draft_branches_greedy(
                        [h_c for _, h_c, _ in draft_items],
                        [ef for _, _, ef in draft_items],
                        [rings_list[b] for b, _, _ in draft_items],
                        next_d_len,
                        mx,
                    )
                    for (b, _, _), dr, pr in zip(draft_items, drs, prs):
                        branch_drafts[b] = dr
                        branch_probs[b] = pr
                        ds_eval.extend([dr, pr])
                if ctx_only_items:
                    if len(ctx_only_items) >= 2 and hasattr(self.lm, "dspark_append_context_branches"):
                        self.lm.dspark_append_context_branches(
                            [h_c for _, h_c in ctx_only_items],
                            [rings_list[b] for b, _ in ctx_only_items],
                        )
                    else:
                        for b, h_c in ctx_only_items:
                            self.lm.dspark_append_context(h_c, rings_list[b])
                    for b, _ in ctx_only_items:
                        ds_eval.extend([r.keys for r in rings_list[b] if r.keys is not None])
                if ds_eval:
                    mx.async_eval(*ds_eval)
                dspark_ms += (perf_counter() - t_ds0) * 1000.0

                # O(1) independent rollback per branch (overlaps GPU DSpark execution!)
                t_rb0 = perf_counter()
                for b, m_eff, k_i, _, _, _ in commit_info:
                    ok = self.lm.mtp_partial_rollback(caches[b], m_eff, k_i)
                    if not ok:
                        raise RuntimeError(f"mtp_partial_rollback failed on branch {b} (m={m_eff}, k={k_i})")
                rollback_ms += (perf_counter() - t_rb0) * 1000.0
                active = next_active
            else:
                # Pure batched decode (k=0 per branch, up to max_total_rows=16 per pass)
                next_active = []
                for c0 in range(0, a_cnt, self.max_total_rows):
                    chunk_b = active[c0 : min(a_cnt, c0 + self.max_total_rows)]
                    r_tot = len(chunk_b)
                    row_hist[r_tot] = row_hist.get(r_tot, 0) + 1
                    inputs_c = [mx.array([[next_mains[b]]], dtype=mx.uint32) for b in chunk_b]
                    inputs_c_host = [np.asarray([[next_mains[b]]], dtype=np.int64) for b in chunk_b]
                    caches_c = [caches[b] for b in chunk_b]
                    t_bb0 = perf_counter()
                    if holistic_opt:
                        out = self.lm.forward_ragged_branches(
                            inputs_c,
                            caches_c,
                            verify=False,
                            return_dspark_hidden=need_rings,
                            _branch_ids_host=inputs_c_host,
                            return_argmax_only=use_argmax_only,
                        )
                    else:
                        out = self.lm.forward_ragged_branches(
                            inputs_c, caches_c, verify=False, return_dspark_hidden=need_rings
                        )
                    if need_rings:
                        lg_c, hd_c = out
                    else:
                        lg_c, hd_c = out, [None] * r_tot
                    if use_argmax_only:
                        tok_vals = mx.concatenate([t[0, -1:] for t in lg_c]).tolist()
                    else:
                        sampled = [
                            self._sample_row(lg_c[i][0, -1], temperature, top_p, mx).reshape(1)
                            for i in range(r_tot)
                        ]
                        tok_vals = mx.concatenate(sampled).tolist()
                    backbone_ms += (perf_counter() - t_bb0) * 1000.0
                    total_cycles += 1
                    chunk_survivors: list[tuple[int, int, Any]] = []
                    for i, b in enumerate(chunk_b):
                        tok = int(tok_vals[i])
                        generated[b].append(tok)
                        cycles_per_b[b] += 1
                        if on_token is not None:
                            on_token(b, tok)
                        next_mains[b] = tok
                        if tok in stop_set:
                            finish_reasons[b] = "stop"
                            if need_rings and retain_caches:
                                self.lm.dspark_append_context(hd_c[i], rings_list[b])
                        elif len(generated[b]) >= max_toks[b]:
                            finish_reasons[b] = "length"
                            if need_rings and retain_caches:
                                self.lm.dspark_append_context(hd_c[i], rings_list[b])
                        else:
                            next_active.append(b)
                            chunk_survivors.append((b, tok, hd_c[i]))
                    if need_rings and chunk_survivors:
                        t_ds0 = perf_counter()
                        # If batch shrank into speculative regime, prime DSpark drafts!
                        next_d_len = (
                            _draft_width_for_active(
                                len(next_active), max_dspark_depth, self.max_total_rows
                            )
                            if use_spec and c0 + self.max_total_rows >= a_cnt
                            else 0
                        )
                        ds_eval = []
                        if next_d_len > 0:
                            drs, prs = self._draft_branches_greedy(
                                [hb for _, _, hb in chunk_survivors],
                                [tok for _, tok, _ in chunk_survivors],
                                [rings_list[b] for b, _, _ in chunk_survivors],
                                next_d_len,
                                mx,
                            )
                            for (b, _, _), dr, pr in zip(chunk_survivors, drs, prs):
                                branch_drafts[b] = dr
                                branch_probs[b] = pr
                                ds_eval.extend([dr, pr])
                        else:
                            if len(chunk_survivors) >= 2 and hasattr(self.lm, "dspark_append_context_branches"):
                                self.lm.dspark_append_context_branches(
                                    [hb for _, _, hb in chunk_survivors],
                                    [rings_list[b] for b, _, _ in chunk_survivors],
                                )
                            else:
                                for b, _, hb in chunk_survivors:
                                    self.lm.dspark_append_context(hb, rings_list[b])
                        if ds_eval:
                            mx.async_eval(*ds_eval)
                        dspark_ms += (perf_counter() - t_ds0) * 1000.0
                active = next_active

        decode_s = perf_counter() - t_dec0
        if retain_caches:
            eval_all = [x for cb in caches for item in cb for x in item.cache if x is not None]
            if need_rings:
                eval_all.extend([r.keys for rb in rings_list if rb for r in rb if r.keys is not None])
            if eval_all:
                mx.eval(*eval_all)

        results = [
            BranchResult(
                branch_index=b,
                prompt_tokens=full_prompts[b],
                generated_tokens=generated[b],
                finish_reason=finish_reasons[b] or "length",
                cycles=cycles_per_b[b],
                drafted=drafted_per_b[b],
                accepted=accepted_per_b[b],
                target_cache=caches[b] if retain_caches else None,
                dspark_rings=rings_list[b] if (retain_caches and need_rings) else None,
            )
            for b in range(b_cnt)
        ]
        return ParallelBatchResult(
            branches=results,
            shared_prefix_tokens=body_len,
            shared_prefill_s=shared_prefill_s,
            suffix_prefill_s=suffix_prefill_s,
            decode_s=decode_s,
            total_generated_tokens=sum(len(g) for g in generated),
            total_cycles=total_cycles,
            backbone_ms=backbone_ms,
            dspark_ms=dspark_ms,
            rollback_ms=rollback_ms,
            ragged_row_histogram=row_hist,
        )


_OUTLINE_LINE_RE = re.compile(r"^\s*(?:[-*]\s*)?(\d+)[.)）:：]\s*(.+?)\s*$")


def parse_skeleton_points(outline_text: str, *, max_branches: int = 6) -> list[str]:
    """Extract clean numbered outline points from a Phase-1 Skeleton-of-Thought response."""
    points: list[str] = []
    for raw_line in outline_text.splitlines():
        m = _OUTLINE_LINE_RE.match(raw_line)
        if m:
            item = m.group(2).strip()
            if item:
                points.append(item)
                if len(points) >= max_branches:
                    break
    return points


@dataclass
class SkeletonOfThoughtResult:
    outline_text: str
    outline_points: list[str]
    section_texts: list[str]
    assembled_text: str
    phase1_s: float
    phase1_tokens: int
    phase2_result: ParallelBatchResult
    total_s: float

    @property
    def total_tokens(self) -> int:
        return self.phase1_tokens + self.phase2_result.total_generated_tokens

    @property
    def effective_tok_s(self) -> float:
        return self.total_tokens / self.total_s if self.total_s > 0 else 0.0


class SkeletonOfThoughtRunner:
    """Two-phase Skeleton-of-Thought single-request accelerator over PrefixSharedBranchRunner."""

    def __init__(
        self,
        branch_runner: PrefixSharedBranchRunner,
        *,
        encode_chat: Callable[[str], list[int]],
        encode_text: Callable[[str], list[int]],
        decode_tokens: Callable[[Sequence[int]], str],
        stop_token_ids: Sequence[int] = (),
    ) -> None:
        self.runner = branch_runner
        self.encode_chat = encode_chat
        self.encode_text = encode_text
        self.decode_tokens = decode_tokens
        self.stop_token_ids = tuple(int(t) for t in stop_token_ids)

    def run(
        self,
        user_prompt: str,
        *,
        num_sections: int = 4,
        outline_max_tokens: int = 192,
        section_max_tokens: int = 192,
        speculation: bool = True,
        temperature: float = 0.0,
        on_section_token: Callable[[int, int], None] | None = None,
    ) -> SkeletonOfThoughtResult:
        t0 = perf_counter()
        n_sec = max(2, min(8, int(num_sections)))

        # Phase 1: Terse numbered skeleton outline (B=1 with full DSpark)
        skeleton_instruction = (
            f"{user_prompt}\n\n"
            f"Output ONLY a terse numbered list of exactly {n_sec} short, independent section titles "
            f"in the same language as the request (max 8 words each, one per line, format: `1. <Title>`). "
            f"No descriptions, no preamble, no extra text."
        )
        p1_tokens = self.encode_chat(skeleton_instruction)
        t_p1 = perf_counter()
        p1_res = self.runner.run(
            p1_tokens,
            [[]],
            max_tokens=outline_max_tokens,
            stop_token_ids=self.stop_token_ids,
            temperature=temperature,
            speculation=speculation,
        )
        phase1_s = perf_counter() - t_p1
        outline_toks = p1_res.branches[0].generated_tokens
        clean_outline = [t for t in outline_toks if t not in self.stop_token_ids]
        outline_text = self.decode_tokens(clean_outline).strip()
        points = parse_skeleton_points(outline_text, max_branches=n_sec)
        if len(points) < 2:
            # Fallback: split cleanly if outline didn't follow numbering
            points = [f"Part {i + 1}" for i in range(n_sec)]

        # Phase 2: ONE shared prefix (prompt + outline) -> B parallel section expansions!
        shared_text = (
            f"{user_prompt}\n\n"
            f"Use this outline and write ONLY the assigned section thoroughly and concisely "
            f"without repeating other sections:\n{outline_text}\n\n"
            f"Write the requested section now."
        )
        shared_prefix_tokens = self.encode_chat(shared_text)
        branch_suffixes = [
            self.encode_text(f"## {i + 1}. {pt}\n\n") for i, pt in enumerate(points)
        ]

        p2_res = self.runner.run(
            shared_prefix_tokens,
            branch_suffixes,
            max_tokens=section_max_tokens,
            stop_token_ids=self.stop_token_ids,
            temperature=temperature,
            speculation=speculation,
            on_token=on_section_token,
        )

        section_texts = []
        assembled_parts = []
        for i, (pt, br) in enumerate(zip(points, p2_res.branches)):
            # Strip trailing stop tokens from decoded text
            clean_toks = [t for t in br.generated_tokens if t not in self.stop_token_ids]
            sec_body = self.decode_tokens(clean_toks).strip()
            section_texts.append(sec_body)
            assembled_parts.append(f"## {i + 1}. {pt}\n\n{sec_body}")

        total_s = perf_counter() - t0
        return SkeletonOfThoughtResult(
            outline_text=outline_text,
            outline_points=points,
            section_texts=section_texts,
            assembled_text="\n\n".join(assembled_parts),
            phase1_s=phase1_s,
            phase1_tokens=len(outline_toks),
            phase2_result=p2_res,
            total_s=total_s,
        )
