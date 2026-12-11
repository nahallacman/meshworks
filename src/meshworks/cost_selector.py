# SPDX-License-Identifier: Apache-2.0
"""Per-request cost selector, Wilson reliability bounds, enclave boundary checks, and NPU bundles."""

from __future__ import annotations

from copy import deepcopy
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from meshworks.models import (
    is_zone_reachable,
    load_cast_models_registry,
    normalize_per_request_fields,
    resolve_cast_model_profile,
    resolve_profile_dict,
)
from meshworks.providers import build_provider_request_payload, is_external_cloud_provider
from meshworks.security import (
    MLS_EXTERNAL_CLOUD_CLAMP_RANK,
    is_strict_loopback_url,
    validate_classification_rank,
    validate_endpoint_url,
)


def boundary_reachable(
    model_profile: Union[str, Mapping[str, Any]],
    env_zone: str = "workstation",
    *,
    registry: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True when ``model_profile`` is network-reachable from ``env_zone``."""
    profile = resolve_profile_dict(model_profile, registry=registry)
    return is_zone_reachable(profile.get("network_zone_requirements", "any"), env_zone=env_zone)


def compute_effective_request_cost(
    model_profile: Union[str, Mapping[str, Any]],
    request_count: float,
    *,
    registry: Optional[Mapping[str, Any]] = None,
) -> float:
    """Compute effective billed request units ``cost_per_request_units * request_count``."""
    req_val = float(request_count)
    # Reject NaN, infinity, and negative request counts before billing multiplication.
    if math.isnan(req_val) or math.isinf(req_val) or req_val < 0.0:
        raise ValueError(f"request_count must be a finite number >= 0.0, got {request_count!r}")

    profile = resolve_profile_dict(model_profile, registry=registry)
    billing_mode = str(profile.get("billing_mode") or "per_request")
    if billing_mode in {"zero_llm", "on_prem_free"}:
        return 0.0
    weight = float(profile.get("cost_per_request_units", 0.0))
    return round(weight * req_val, 6)


def wilson_score_lower_bound(successes: float | int, samples: int, z: float = 1.96) -> float:
    """Compute the Wilson score lower confidence bound for binomial pass rates."""
    if samples <= 0:
        return 0.0
    n = float(samples)
    p = max(0.0, min(1.0, float(successes) / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    radicand = max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return round(max(0.0, (center - z * math.sqrt(radicand)) / denom), 6)


def _normalize_archetype_candidates(
    archetype_stats: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    tiers_map: Mapping[str, Any],
) -> List[Tuple[str, Dict[str, Any]]]:
    if isinstance(archetype_stats, Mapping):
        for nested_key in ("tier_evaluations", "candidates"):
            if nested_key in archetype_stats and isinstance(archetype_stats[nested_key], (Mapping, Sequence)):
                return _normalize_archetype_candidates(archetype_stats[nested_key], tiers_map)
        return [
            (str(tid).strip(), dict(val))
            for tid, val in archetype_stats.items()
            if isinstance(val, Mapping)
        ]

    if isinstance(archetype_stats, Sequence) and not isinstance(archetype_stats, (str, bytes)):
        seq_items: List[Tuple[str, Dict[str, Any]]] = []
        for entry in archetype_stats:
            if not isinstance(entry, Mapping):
                continue
            tid = str(entry.get("tier_id") or entry.get("tier") or "").strip()
            if tid:
                seq_items.append((tid, dict(entry)))
        return seq_items

    raise TypeError("archetype_stats must be a Mapping of tier->stats or Sequence of candidate dicts")


def select_min_request_cost_model(
    archetype_stats: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    env_zone: str = "workstation",
    min_pass_rate: float = 1.0,
    *,
    min_samples: int = 0,
    min_wilson_lb: float = 0.0,
    registry: Optional[Mapping[str, Any]] = None,
    classification_rank: int = 0,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Select ``argmin(cost_per_request_units * mean_requests)`` subject to 100% pass, zone, and MLS clamp."""
    pass_floor = float(min_pass_rate)
    if pass_floor < 0.0 or pass_floor > 1.0:
        raise ValueError(f"min_pass_rate must be within [0.0, 1.0], got {min_pass_rate}")
    rank_val = validate_classification_rank(classification_rank)
    cloud_clamped = rank_val >= MLS_EXTERNAL_CLOUD_CLAMP_RANK

    reg = registry if registry is not None else load_cast_models_registry(environ=environ)
    tiers_map = reg.get("tiers") or {}
    raw_candidates = _normalize_archetype_candidates(archetype_stats, tiers_map)

    qualified: List[Dict[str, Any]] = []
    disqualified: List[Dict[str, Any]] = []
    billing_priority = {"zero_llm": 0, "on_prem_free": 1, "per_request": 2}

    for tid, stat in raw_candidates:
        inline_profile = stat.get("model_profile") if isinstance(stat.get("model_profile"), Mapping) else None
        if inline_profile is not None:
            base_prof = deepcopy(dict(tiers_map.get(tid, {})))
            base_prof.update(dict(inline_profile))
            profile = normalize_per_request_fields(base_prof)
        elif tid in tiers_map:
            profile = normalize_per_request_fields(deepcopy(dict(tiers_map[tid])))
        else:
            disqualified.append({"tier_id": tid, "disqualified_reason": "unknown_model_tier"})
            continue

        samples = int(stat.get("samples", stat.get("sample_count", 0)) or 0)
        if "pass_rate" in stat or "verified_pass_rate" in stat:
            raw_pr = stat.get("pass_rate", stat.get("verified_pass_rate", 0.0))
            pass_rate = float(raw_pr if raw_pr is not None else 0.0)
            successes = float(stat.get("successes", round(pass_rate * samples))) if samples > 0 else pass_rate
        elif samples > 0 and "successes" in stat:
            successes = float(stat["successes"])
            pass_rate = successes / float(samples)
        else:
            pass_rate = 0.0
            successes = 0.0

        wilson_lb = (
            float(stat["wilson_lower_bound"])
            if "wilson_lower_bound" in stat and stat["wilson_lower_bound"] is not None
            else (wilson_score_lower_bound(successes, samples) if samples > 0 else pass_rate)
        )

        default_reqs = float(profile.get("expected_turns_multiplier", 1.0))
        mean_reqs = float(
            stat.get("mean_requests", stat.get("requests", default_reqs))
            if stat.get("mean_requests", stat.get("requests")) is not None
            else default_reqs
        )
        eff_cost = compute_effective_request_cost(profile, mean_reqs, registry=reg)
        reachable = boundary_reachable(profile, env_zone=env_zone, registry=reg)
        external_cloud = is_external_cloud_provider(
            str(profile.get("provider") or "ollama"),
            profile.get("base_url"),
            environ=environ,
        )

        reasons: List[str] = []
        if cloud_clamped and external_cloud:
            reasons.append("mls_external_cloud_clamped")
        if not reachable:
            reasons.append("network_boundary_unreachable")
        if pass_rate < pass_floor:
            reasons.append("below_reliability_floor")
        if min_samples > 0 and samples < min_samples:
            reasons.append("insufficient_sample_count")
        if min_wilson_lb > 0.0 and wilson_lb < min_wilson_lb:
            reasons.append("below_wilson_confidence_bound")

        entry = {
            "tier_id": tid,
            "rank": int(profile.get("rank", 0)),
            "billing_mode": str(profile["billing_mode"]),
            "network_zone_requirements": profile["network_zone_requirements"],
            "reachable": reachable,
            "provider_is_external_cloud": external_cloud,
            "cost_per_request_units": float(profile["cost_per_request_units"]),
            "mean_requests": mean_reqs,
            "effective_request_cost": eff_cost,
            "pass_rate": round(pass_rate, 6),
            "samples": samples,
            "wilson_lower_bound": wilson_lb,
        }
        if reasons:
            entry["disqualified_reason"] = reasons[0]
            entry["disqualified_reasons"] = reasons
            disqualified.append(entry)
        else:
            qualified.append(entry)

    qualified.sort(
        key=lambda c: (
            c["effective_request_cost"],
            billing_priority.get(c["billing_mode"], 9),
            c["mean_requests"],
            -c["pass_rate"],
            -c["rank"],
            c["tier_id"],
        )
    )

    if not qualified:
        return {
            "status": "no_qualified_tier",
            "selected_tier": None,
            "billing_mode": None,
            "cost_per_request_units": None,
            "mean_requests": None,
            "effective_request_cost": None,
            "verified_pass_rate": None,
            "wilson_lower_bound": None,
            "sample_count": 0,
            "env_zone": env_zone,
            "min_pass_rate": pass_floor,
            "classification_rank": rank_val,
            "external_cloud_clamped": cloud_clamped,
            "qualified_candidates": [],
            "disqualified_candidates": disqualified,
            "anti_chatter_break_even": None,
        }

    winner = qualified[0]
    break_even: Optional[Dict[str, Any]] = None
    ch_entry = next((c for c in qualified if c["tier_id"] == "carbon_high"), None)
    fl_entry = next(
        (c for c in (qualified + disqualified) if c["tier_id"] in {"flash_lite", "cloud_flash_lite"}),
        None,
    )
    # Compute anti-chatter break-even whenever carbon_high and a metered flash_lite tier are both evaluated.
    if ch_entry is not None and fl_entry is not None and fl_entry["cost_per_request_units"] > 0:
        break_even_turns = round(
            ch_entry["effective_request_cost"] / fl_entry["cost_per_request_units"],
            4,
        )
        break_even = {
            "high_tier": "carbon_high",
            "high_tier_effective_cost": ch_entry["effective_request_cost"],
            "low_tier": fl_entry["tier_id"],
            "low_tier_effective_cost": fl_entry["effective_request_cost"],
            "low_tier_mean_requests": fl_entry["mean_requests"],
            "break_even_low_tier_requests": break_even_turns,
            "single_shot_high_beats_chatter": (
                ch_entry["effective_request_cost"] < fl_entry["effective_request_cost"]
            ),
        }

    return {
        "status": "selected",
        "selected_tier": winner["tier_id"],
        "billing_mode": winner["billing_mode"],
        "network_zone_requirements": winner["network_zone_requirements"],
        "cost_per_request_units": winner["cost_per_request_units"],
        "mean_requests": winner["mean_requests"],
        "effective_request_cost": winner["effective_request_cost"],
        "verified_pass_rate": winner["pass_rate"],
        "wilson_lower_bound": winner["wilson_lower_bound"],
        "sample_count": winner["samples"],
        "env_zone": env_zone,
        "min_pass_rate": pass_floor,
        "classification_rank": rank_val,
        "external_cloud_clamped": cloud_clamped,
        "qualified_candidates": qualified,
        "disqualified_candidates": disqualified,
        "anti_chatter_break_even": break_even,
    }


def build_npu_micro_task_bundle(
    task_query: str,
    *,
    target: str = "local-workstation",
    npu_endpoint: Optional[str] = None,
    max_prompt_tokens: int = 320,
    classification_rank: int = 0,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Build a loopback-clamped NPU micro-task dispatch bundle with zero-token fallback."""
    env_map = environ if environ is not None else dict(os.environ)
    raw_endpoint = str(
        npu_endpoint or env_map.get("MESHWORKS_NPU_ENDPOINT") or "http://127.0.0.1:8081/v1"
    ).strip()
    validated_endpoint = validate_endpoint_url(raw_endpoint)
    if not is_strict_loopback_url(validated_endpoint):
        raise PermissionError(
            f"NPU micro-task endpoint must be strictly loopback (127.0.0.1/localhost/::1), got '{validated_endpoint}'"
        )

    profile = resolve_cast_model_profile(
        model_tier="local_npu",
        provider="openai_compatible",
        endpoint_url=validated_endpoint,
        max_prompt_tokens=max_prompt_tokens,
        classification_rank=classification_rank,
        allowed_providers=["openai_compatible", "deterministic_cutoff"],
        environ=env_map,
    )
    compact_prompt = " ".join(str(task_query or "").split())[: max(80, int(max_prompt_tokens)) * 3]
    system_prompt = (
        "Bounded local NPU micro-task executor. Emit concise grounded actions only; "
        "refuse unverified guesses."
    )
    endpoint, payload = build_provider_request_payload(
        profile,
        system_prompt=system_prompt,
        user_prompt=f"target={target}\ntask={compact_prompt}",
        bound_commands=[],
        verification_checks=["zero_unverified_guesses", "loopback_npu_enforced"],
        stop_conditions=["stop_if_ambiguous_or_missing_anchor"],
        target=target,
        playbook="local-npu-micro-task",
    )
    rank_val = validate_classification_rank(classification_rank)
    return {
        "schema_version": "2.0-meshworks-npu-micro-task",
        "tier_id": profile["tier_id"],
        "billing_mode": profile["billing_mode"],
        "effective_request_cost": compute_effective_request_cost(profile, 1.0),
        "loopback_verified": True,
        "classification_rank": rank_val,
        "external_cloud_clamped": rank_val >= MLS_EXTERNAL_CLOUD_CLAMP_RANK,
        "endpoint": endpoint,
        "payload": payload,
        "fallback_tier": "zero_token_cutoff",
    }
