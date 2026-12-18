# SPDX-License-Identifier: Apache-2.0
"""Direct token-cost breakeven calculator across cached primary, cloud worker, and on-prem tiers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Mapping, Optional, Union

from meshworks.pointer_handoff import (
    DEFAULT_MAX_POINTER_SUMMARY_TOKENS,
    DEFAULT_POINTER_HANDOFF_TOKENS,
    LONG_CONTEXT_CLIFF_TOKENS,
    require_non_negative_int,
)


DEFAULT_LONG_CONTEXT_MULTIPLIER = 2.0
DEFAULT_PRIMARY_CACHE_HIT_RATE = 0.87
DEFAULT_WORKER_CACHE_HIT_RATE = 0.0
DEFAULT_DISPATCH_OUTPUT_TOKENS = 120


@dataclass(frozen=True)
class DirectCostTier:
    """Direct token pricing schedule (USD per 1M tokens) for an execution tier."""

    tier_id: str
    provider: str
    billing_mode: str
    uncached_input_per_1m_usd: float
    cached_input_per_1m_usd: float
    output_per_1m_usd: float
    long_context_threshold_tokens: int = LONG_CONTEXT_CLIFF_TOKENS
    long_context_input_multiplier: float = 1.0
    long_context_cached_multiplier: float = 1.0
    long_context_output_multiplier: float = 1.0
    is_on_prem_zero_cost: bool = False


DIRECT_COST_TIERS: Dict[str, DirectCostTier] = {
    "hydrogen": DirectCostTier(
        tier_id="hydrogen",
        provider="gemini",
        billing_mode="direct_token",
        uncached_input_per_1m_usd=1.25,
        cached_input_per_1m_usd=0.125,
        output_per_1m_usd=10.00,
        long_context_threshold_tokens=LONG_CONTEXT_CLIFF_TOKENS,
        long_context_input_multiplier=2.0,
        long_context_cached_multiplier=2.0,
        long_context_output_multiplier=1.5,
    ),
    "carbon_high": DirectCostTier(
        tier_id="carbon_high",
        provider="gemini",
        billing_mode="direct_token",
        uncached_input_per_1m_usd=3.00,
        cached_input_per_1m_usd=0.30,
        output_per_1m_usd=15.00,
        long_context_threshold_tokens=LONG_CONTEXT_CLIFF_TOKENS,
        long_context_input_multiplier=2.0,
        long_context_cached_multiplier=2.0,
        long_context_output_multiplier=1.5,
    ),
    "flash": DirectCostTier(
        tier_id="flash",
        provider="gemini",
        billing_mode="direct_token",
        uncached_input_per_1m_usd=0.30,
        cached_input_per_1m_usd=0.03,
        output_per_1m_usd=2.50,
        long_context_threshold_tokens=LONG_CONTEXT_CLIFF_TOKENS,
    ),
    "flash_lite": DirectCostTier(
        tier_id="flash_lite",
        provider="gemini",
        billing_mode="direct_token",
        uncached_input_per_1m_usd=0.10,
        cached_input_per_1m_usd=0.01,
        output_per_1m_usd=0.40,
        long_context_threshold_tokens=LONG_CONTEXT_CLIFF_TOKENS,
    ),
    "on_prem_openai": DirectCostTier(
        tier_id="on_prem_openai",
        provider="openai_compatible",
        billing_mode="on_prem_free",
        uncached_input_per_1m_usd=0.0,
        cached_input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        is_on_prem_zero_cost=True,
    ),
    "local_npu": DirectCostTier(
        tier_id="local_npu",
        provider="openai_compatible",
        billing_mode="on_prem_free",
        uncached_input_per_1m_usd=0.0,
        cached_input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        is_on_prem_zero_cost=True,
    ),
    "system1_zero_llm": DirectCostTier(
        tier_id="system1_zero_llm",
        provider="deterministic_cutoff",
        billing_mode="zero_llm",
        uncached_input_per_1m_usd=0.0,
        cached_input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        is_on_prem_zero_cost=True,
    ),
}


def _require_finite_float(
    value: Any,
    name: str,
    *,
    minimum: float = 0.0,
    maximum: Optional[float] = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval) or fval < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}, got {value!r}")
    if maximum is not None and fval > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value!r}")
    return fval


def get_direct_cost_tier(tier: Union[str, DirectCostTier, Mapping[str, Any]]) -> DirectCostTier:
    """Resolve a tier identifier, ``DirectCostTier``, or pricing mapping."""
    if isinstance(tier, DirectCostTier):
        return tier
    if isinstance(tier, str):
        key = tier.strip()
        if key not in DIRECT_COST_TIERS:
            raise ValueError(f"Unknown direct cost tier '{tier}'. Known tiers: {sorted(DIRECT_COST_TIERS)}")
        return DIRECT_COST_TIERS[key]
    if isinstance(tier, Mapping):
        tid = str(tier.get("tier_id") or "custom").strip() or "custom"
        billing_mode = str(tier.get("billing_mode") or "direct_token").strip()
        is_free = bool(tier.get("is_on_prem_zero_cost", billing_mode in {"on_prem_free", "zero_llm"}))
        return DirectCostTier(
            tier_id=tid,
            provider=str(tier.get("provider") or "custom"),
            billing_mode=billing_mode,
            uncached_input_per_1m_usd=_require_finite_float(
                tier.get("uncached_input_per_1m_usd", 0.0), "uncached_input_per_1m_usd"
            ),
            cached_input_per_1m_usd=_require_finite_float(
                tier.get("cached_input_per_1m_usd", 0.0), "cached_input_per_1m_usd"
            ),
            output_per_1m_usd=_require_finite_float(
                tier.get("output_per_1m_usd", 0.0), "output_per_1m_usd"
            ),
            long_context_threshold_tokens=require_non_negative_int(
                tier.get("long_context_threshold_tokens", LONG_CONTEXT_CLIFF_TOKENS),
                "long_context_threshold_tokens",
            ),
            long_context_input_multiplier=_require_finite_float(
                tier.get("long_context_input_multiplier", 1.0), "long_context_input_multiplier", minimum=1.0
            ),
            long_context_cached_multiplier=_require_finite_float(
                tier.get("long_context_cached_multiplier", 1.0), "long_context_cached_multiplier", minimum=1.0
            ),
            long_context_output_multiplier=_require_finite_float(
                tier.get("long_context_output_multiplier", 1.0), "long_context_output_multiplier", minimum=1.0
            ),
            is_on_prem_zero_cost=is_free,
        )
    raise TypeError(f"tier must be str, DirectCostTier, or Mapping, got {type(tier).__name__}")


def _has_long_context_cliff(tier: DirectCostTier) -> bool:
    return tier.long_context_threshold_tokens > 0 and (
        tier.long_context_input_multiplier > 1.0
        or tier.long_context_cached_multiplier > 1.0
        or tier.long_context_output_multiplier > 1.0
    )


def calculate_direct_token_cost(
    tier: Union[str, DirectCostTier, Mapping[str, Any]],
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_hit_rate: float = 0.0,
    context_tokens_for_cliff: Optional[int] = None,
) -> Dict[str, Any]:
    """Calculate direct USD token cost including prompt-cache economics and the 200K cliff.

    When ``context_tokens_for_cliff`` (defaulting to ``input_tokens``) strictly exceeds
    ``tier.long_context_threshold_tokens`` (200,000 for primary cloud tiers), the
    long-context cliff multipliers apply to the entire request.
    """
    resolved = get_direct_cost_tier(tier)
    in_tok = require_non_negative_int(input_tokens, "input_tokens")
    out_tok = require_non_negative_int(output_tokens, "output_tokens")
    hit = _require_finite_float(cache_hit_rate, "cache_hit_rate", minimum=0.0, maximum=1.0)
    cliff_ctx = (
        in_tok
        if context_tokens_for_cliff is None
        else require_non_negative_int(context_tokens_for_cliff, "context_tokens_for_cliff")
    )

    uncached_tok = float(in_tok) * (1.0 - hit)
    cached_tok = float(in_tok) * hit

    if resolved.is_on_prem_zero_cost or resolved.billing_mode in {"on_prem_free", "zero_llm"}:
        return {
            "tier_id": resolved.tier_id,
            "billing_mode": resolved.billing_mode,
            "input_tokens": in_tok,
            "uncached_input_tokens": round(uncached_tok, 4),
            "cached_input_tokens": round(cached_tok, 4),
            "output_tokens": out_tok,
            "cache_hit_rate": hit,
            "context_tokens_evaluated": cliff_ctx,
            "cliff_threshold_tokens": resolved.long_context_threshold_tokens,
            "cliff_triggered": False,
            "effective_uncached_input_per_1m_usd": 0.0,
            "effective_cached_input_per_1m_usd": 0.0,
            "effective_blended_input_per_1m_usd": 0.0,
            "effective_output_per_1m_usd": 0.0,
            "uncached_input_cost_usd": 0.0,
            "cached_input_cost_usd": 0.0,
            "input_cost_usd": 0.0,
            "output_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "cliff_penalty_usd": 0.0,
        }

    cliff_triggered = _has_long_context_cliff(resolved) and cliff_ctx > resolved.long_context_threshold_tokens
    uncached_rate = resolved.uncached_input_per_1m_usd * (resolved.long_context_input_multiplier if cliff_triggered else 1.0)
    cached_rate = resolved.cached_input_per_1m_usd * (resolved.long_context_cached_multiplier if cliff_triggered else 1.0)
    output_rate = resolved.output_per_1m_usd * (resolved.long_context_output_multiplier if cliff_triggered else 1.0)
    blended_rate = (1.0 - hit) * uncached_rate + hit * cached_rate

    uncached_cost = (uncached_tok / 1_000_000.0) * uncached_rate
    cached_cost = (cached_tok / 1_000_000.0) * cached_rate
    input_cost = uncached_cost + cached_cost
    output_cost = (float(out_tok) / 1_000_000.0) * output_rate
    total_cost = input_cost + output_cost

    base_total = (
        (uncached_tok / 1_000_000.0) * resolved.uncached_input_per_1m_usd
        + (cached_tok / 1_000_000.0) * resolved.cached_input_per_1m_usd
        + (float(out_tok) / 1_000_000.0) * resolved.output_per_1m_usd
    )
    cliff_penalty = max(0.0, total_cost - base_total)

    return {
        "tier_id": resolved.tier_id,
        "billing_mode": resolved.billing_mode,
        "input_tokens": in_tok,
        "uncached_input_tokens": round(uncached_tok, 4),
        "cached_input_tokens": round(cached_tok, 4),
        "output_tokens": out_tok,
        "cache_hit_rate": hit,
        "context_tokens_evaluated": cliff_ctx,
        "cliff_threshold_tokens": resolved.long_context_threshold_tokens,
        "cliff_triggered": cliff_triggered,
        "effective_uncached_input_per_1m_usd": round(uncached_rate, 6),
        "effective_cached_input_per_1m_usd": round(cached_rate, 6),
        "effective_blended_input_per_1m_usd": round(blended_rate, 6),
        "effective_output_per_1m_usd": round(output_rate, 6),
        "uncached_input_cost_usd": round(uncached_cost, 8),
        "cached_input_cost_usd": round(cached_cost, 8),
        "input_cost_usd": round(input_cost, 8),
        "output_cost_usd": round(output_cost, 8),
        "total_cost_usd": round(total_cost, 8),
        "cliff_penalty_usd": round(cliff_penalty, 8),
    }


def _primary_session_added_cost(
    primary_tier: DirectCostTier,
    *,
    base_context_tokens: int,
    added_context_tokens: int,
    primary_cache_hit_rate: float,
    remaining_turns: int,
    extra_output_tokens: int,
) -> Dict[str, Any]:
    """Compute incremental USD cost of adding tokens to a cached primary-session window."""
    new_ctx = base_context_tokens + added_context_tokens
    base_input_cost = calculate_direct_token_cost(
        primary_tier,
        input_tokens=base_context_tokens,
        output_tokens=0,
        cache_hit_rate=primary_cache_hit_rate,
        context_tokens_for_cliff=base_context_tokens,
    )["input_cost_usd"]
    with_base_turn0 = calculate_direct_token_cost(
        primary_tier,
        input_tokens=base_context_tokens,
        output_tokens=0,
        cache_hit_rate=primary_cache_hit_rate,
        context_tokens_for_cliff=new_ctx,
    )["input_cost_usd"]
    with_added_turn0 = calculate_direct_token_cost(
        primary_tier,
        input_tokens=added_context_tokens,
        output_tokens=extra_output_tokens,
        cache_hit_rate=0.0,
        context_tokens_for_cliff=new_ctx,
    )
    with_subseq = calculate_direct_token_cost(
        primary_tier,
        input_tokens=new_ctx,
        output_tokens=0,
        cache_hit_rate=primary_cache_hit_rate,
        context_tokens_for_cliff=new_ctx,
    )["input_cost_usd"]

    delta_turn0 = (with_base_turn0 - base_input_cost) + with_added_turn0["total_cost_usd"]
    delta_carry = float(remaining_turns) * (with_subseq - base_input_cost)
    has_cliff = _has_long_context_cliff(primary_tier)
    return {
        "new_context_tokens": new_ctx,
        "cliff_triggered": has_cliff and new_ctx > primary_tier.long_context_threshold_tokens,
        "base_crossed_cliff": (
            has_cliff and base_context_tokens <= primary_tier.long_context_threshold_tokens < new_ctx
        ),
        "turn0_delta_usd": round(delta_turn0, 8),
        "carry_delta_usd": round(delta_carry, 8),
        "total_delta_usd": round(delta_turn0 + delta_carry, 8),
    }


def evaluate_offload_breakeven(
    *,
    raw_payload_tokens: int,
    primary_context_tokens: int = 80_000,
    remaining_primary_turns: int = 4,
    primary_tier: Union[str, DirectCostTier, Mapping[str, Any]] = "hydrogen",
    primary_cache_hit_rate: float = DEFAULT_PRIMARY_CACHE_HIT_RATE,
    inline_output_tokens: int = 400,
    worker_tier: Union[str, DirectCostTier, Mapping[str, Any]] = "on_prem_openai",
    worker_turns: int = 1,
    worker_system_tokens: int = 300,
    worker_input_tokens_per_turn: Optional[int] = None,
    worker_output_tokens_per_turn: int = 300,
    worker_cache_hit_rate: float = DEFAULT_WORKER_CACHE_HIT_RATE,
    dispatch_output_tokens: int = DEFAULT_DISPATCH_OUTPUT_TOKENS,
    handoff_return_tokens: int = DEFAULT_POINTER_HANDOFF_TOKENS,
    max_pointer_summary_tokens: int = DEFAULT_MAX_POINTER_SUMMARY_TOKENS,
    min_savings_usd: float = 0.0,
) -> Dict[str, Any]:
    """Quantitatively evaluate whether offloading a task beats inline primary execution."""
    payload_tok = require_non_negative_int(raw_payload_tokens, "raw_payload_tokens")
    primary_ctx = require_non_negative_int(primary_context_tokens, "primary_context_tokens")
    rem_turns = require_non_negative_int(remaining_primary_turns, "remaining_primary_turns")
    primary_hit = _require_finite_float(primary_cache_hit_rate, "primary_cache_hit_rate", minimum=0.0, maximum=1.0)
    inline_out = require_non_negative_int(inline_output_tokens, "inline_output_tokens")
    w_turns = require_non_negative_int(worker_turns, "worker_turns")
    w_sys = require_non_negative_int(worker_system_tokens, "worker_system_tokens")
    w_out = require_non_negative_int(worker_output_tokens_per_turn, "worker_output_tokens_per_turn")
    w_hit = _require_finite_float(worker_cache_hit_rate, "worker_cache_hit_rate", minimum=0.0, maximum=1.0)
    disp_out = require_non_negative_int(dispatch_output_tokens, "dispatch_output_tokens")
    ret_tok = require_non_negative_int(handoff_return_tokens, "handoff_return_tokens")
    max_ptr = require_non_negative_int(max_pointer_summary_tokens, "max_pointer_summary_tokens")
    min_save = _require_finite_float(min_savings_usd, "min_savings_usd", minimum=0.0)

    resolved_primary = get_direct_cost_tier(primary_tier)
    resolved_worker = get_direct_cost_tier(worker_tier)

    inline_stats = _primary_session_added_cost(
        resolved_primary,
        base_context_tokens=primary_ctx,
        added_context_tokens=payload_tok,
        primary_cache_hit_rate=primary_hit,
        remaining_turns=rem_turns,
        extra_output_tokens=inline_out,
    )
    handoff_stats = _primary_session_added_cost(
        resolved_primary,
        base_context_tokens=primary_ctx,
        added_context_tokens=ret_tok,
        primary_cache_hit_rate=primary_hit,
        remaining_turns=rem_turns,
        extra_output_tokens=disp_out,
    )

    per_turn_w_in = (
        payload_tok + w_sys
        if worker_input_tokens_per_turn is None
        else require_non_negative_int(worker_input_tokens_per_turn, "worker_input_tokens_per_turn")
    )
    single_worker_turn = calculate_direct_token_cost(
        resolved_worker,
        input_tokens=per_turn_w_in,
        output_tokens=w_out,
        cache_hit_rate=w_hit,
        context_tokens_for_cliff=per_turn_w_in,
    )
    worker_cost = float(w_turns) * single_worker_turn["total_cost_usd"]
    offload_total = worker_cost + handoff_stats["total_delta_usd"]
    net_savings = inline_stats["total_delta_usd"] - offload_total
    savings_ratio = (
        round(net_savings / inline_stats["total_delta_usd"], 6)
        if inline_stats["total_delta_usd"] > 0.0
        else 0.0
    )

    handoff_budget_ok = ret_tok <= max_ptr
    handoff_triggers_cliff = handoff_stats["base_crossed_cliff"]

    primary_blended_in = (1.0 - primary_hit) * resolved_primary.uncached_input_per_1m_usd + (
        primary_hit * resolved_primary.cached_input_per_1m_usd
    )
    primary_marginal_per_tok = (
        resolved_primary.uncached_input_per_1m_usd + float(rem_turns) * primary_blended_in
    ) / 1_000_000.0
    worker_blended_in = (1.0 - w_hit) * resolved_worker.uncached_input_per_1m_usd + (
        w_hit * resolved_worker.cached_input_per_1m_usd
    )
    worker_marginal_per_tok = (
        0.0
        if (resolved_worker.is_on_prem_zero_cost or worker_input_tokens_per_turn is not None)
        else (float(w_turns) * worker_blended_in) / 1_000_000.0
    )

    fixed_worker_cost = (
        0.0
        if resolved_worker.is_on_prem_zero_cost
        else float(w_turns)
        * calculate_direct_token_cost(
            resolved_worker,
            input_tokens=(per_turn_w_in if worker_input_tokens_per_turn is not None else w_sys),
            output_tokens=w_out,
            cache_hit_rate=w_hit,
            context_tokens_for_cliff=per_turn_w_in,
        )["total_cost_usd"]
    )
    inline_out_cost_precliff = (float(inline_out) / 1_000_000.0) * resolved_primary.output_per_1m_usd
    fixed_offload_delta = fixed_worker_cost + handoff_stats["total_delta_usd"] - inline_out_cost_precliff
    net_marginal_per_tok = primary_marginal_per_tok - worker_marginal_per_tok

    if resolved_primary.is_on_prem_zero_cost or net_marginal_per_tok <= 0.0:
        breakeven_payload_tokens: Optional[int] = None
    else:
        breakeven_payload_tokens = max(0, int(math.ceil(max(0.0, fixed_offload_delta) / net_marginal_per_tok)))

    cliff_thresh = resolved_primary.long_context_threshold_tokens
    primary_has_cliff = _has_long_context_cliff(resolved_primary)
    cliff_breakeven_tokens: Optional[int] = (
        max(1, (cliff_thresh + 1) - primary_ctx)
        if (primary_has_cliff and primary_ctx <= cliff_thresh and not resolved_primary.is_on_prem_zero_cost)
        else None
    )

    if resolved_worker.is_on_prem_zero_cost or single_worker_turn["total_cost_usd"] <= 0.0:
        max_worker_turns_breakeven: Optional[int] = None
    else:
        headroom = inline_stats["total_delta_usd"] - handoff_stats["total_delta_usd"]
        max_worker_turns_breakeven = (
            max(0, int(math.floor(headroom / single_worker_turn["total_cost_usd"])))
            if headroom > 0.0
            else 0
        )

    if not handoff_budget_ok:
        decision = "reject_handoff_spike"
        should_offload = False
        reason = (
            f"handoff_return_tokens ({ret_tok}) exceeds max_pointer_summary_tokens ({max_ptr}); "
            "return-by-pointer required to avoid primary token spike"
        )
    elif handoff_triggers_cliff:
        decision = "reject_handoff_spike"
        should_offload = False
        reason = "compact handoff crosses 200K context cliff in primary session"
    elif net_savings > min_save:
        decision = "offload_to_worker"
        should_offload = True
        reason = (
            f"offloading to '{resolved_worker.tier_id}' saves ${net_savings:.6f} "
            f"({savings_ratio * 100:.1f}%) vs inline '{resolved_primary.tier_id}'"
        )
    else:
        decision = "keep_inline_in_primary"
        should_offload = False
        reason = (
            f"inline '{resolved_primary.tier_id}' (~{primary_hit * 100:.0f}% cached) is cheaper or "
            f"within ${min_save:.6f} threshold (net_savings=${net_savings:.6f})"
        )

    return {
        "decision": decision,
        "should_offload": should_offload,
        "reason": reason,
        "primary_tier": resolved_primary.tier_id,
        "worker_tier": resolved_worker.tier_id,
        "worker_is_zero_cost_on_prem": resolved_worker.is_on_prem_zero_cost,
        "raw_payload_tokens": payload_tok,
        "primary_context_tokens": primary_ctx,
        "remaining_primary_turns": rem_turns,
        "primary_cache_hit_rate": primary_hit,
        "worker_turns": w_turns,
        "worker_cache_hit_rate": w_hit,
        "handoff_return_tokens": ret_tok,
        "max_pointer_summary_tokens": max_ptr,
        "handoff_budget_ok": handoff_budget_ok,
        "inline_cost_usd": inline_stats["total_delta_usd"],
        "inline_cliff_triggered": inline_stats["cliff_triggered"],
        "inline_base_crossed_cliff": inline_stats["base_crossed_cliff"],
        "worker_cost_usd": round(worker_cost, 8),
        "primary_handoff_cost_usd": handoff_stats["total_delta_usd"],
        "offload_total_cost_usd": round(offload_total, 8),
        "net_savings_usd": round(net_savings, 8),
        "savings_ratio": savings_ratio,
        "breakeven_payload_tokens": breakeven_payload_tokens,
        "cliff_breakeven_tokens": cliff_breakeven_tokens,
        "max_worker_turns_breakeven": max_worker_turns_breakeven,
    }


__all__ = [
    "DEFAULT_DISPATCH_OUTPUT_TOKENS",
    "DEFAULT_LONG_CONTEXT_MULTIPLIER",
    "DEFAULT_PRIMARY_CACHE_HIT_RATE",
    "DEFAULT_WORKER_CACHE_HIT_RATE",
    "DIRECT_COST_TIERS",
    "DirectCostTier",
    "calculate_direct_token_cost",
    "evaluate_offload_breakeven",
    "get_direct_cost_tier",
]
