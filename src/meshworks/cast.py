# SPDX-License-Identifier: Apache-2.0
"""Zero-Brain standalone cast harness, live provider execution, parallel spin-offs, and CLI."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional

from meshworks.bundle_loader import (
    list_predumped_harnesses,
    resolve_predumped_bundle_dir,
    select_predumped_anchor,
)
from meshworks.cast_cli import main
from meshworks.decision_tree import (
    load_predumped_decision_tree,
    route_predumped_decision_tree,
)
from meshworks.golf import score_golf
from meshworks.models import resolve_cast_model_profile
from meshworks.prompt_packer import (
    build_anchor_harness,
    build_tailored_cast_harness,
)
from meshworks.providers import (
    DeterministicCutoffAdapter,
    build_provider_request_payload,
    get_provider_adapter,
    is_external_cloud_provider,
)
from meshworks.security import (
    MLS_EXTERNAL_CLOUD_CLAMP_RANK,
    dominates_classification,
    extract_classification_doc,
    redact_sensitive_text,
    resolve_envelope_cloud_clamping,
    validate_cast_target,
    validate_classification_rank,
    validate_endpoint_url,
)
from meshworks.skillspector_gate import (
    DEFAULT_MAX_RISK_SCORE,
    verify_bundle_skillspector_receipt,
)


CAST_ENVELOPE_SCHEMA = "meshworks-cast-envelope/v2"
SPINOFF_BATCH_SCHEMA = "meshworks-spinoff-batch/v2"


def _parse_compartments_arg(raw: Any, arg_name: str) -> frozenset[str]:
    # Reject bare strings/bytes and non-container compartment inputs so strings are never char-iterated.
    if raw is not None and (
        isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple, set, frozenset))
    ):
        raise ValueError(f"{arg_name} must be a list, tuple, or set of strings")
    out: set[str] = set()
    for item in raw or []:
        if not isinstance(item, str):
            raise ValueError(f"{arg_name} entries must be strings, got {type(item).__name__}")
        cleaned = item.strip()
        if cleaned:
            out.add(cleaned)
    return frozenset(out)


def cast_task(
    target: str,
    skill_id: Optional[str] = None,
    query: Optional[str] = None,
    bundle_dir: Optional[Path] = None,
    target_context: Optional[Dict[str, Any]] = None,
    model_name: Optional[str] = None,
    max_prompt_tokens: Optional[int] = None,
    allow_builtin_fallback: bool = True,
    model_tier: Optional[str] = None,
    provider: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    models_config_path: Optional[Path] = None,
    service_cutoff: bool = False,
    quota_exhausted: bool = False,
    unavailable_providers: Optional[List[str]] = None,
    unavailable_tiers: Optional[List[str]] = None,
    max_cost_per_1k_usd: Optional[float] = None,
    environ: Optional[Mapping[str, str]] = None,
    classification_rank: int = 0,
    compartments: Optional[List[str]] = None,
    clearance_rank: Optional[int] = None,
    clearance_compartments: Optional[List[str]] = None,
    allowed_providers: Optional[List[str]] = None,
    signals: Optional[Dict[str, Any]] = None,
    agent_id: Optional[str] = None,
    context_pack_id: Optional[str] = None,
    observed: Optional[str] = None,
    parameters: Optional[Dict[str, str]] = None,
    env_zone: Optional[str] = None,
    require_skillspector_receipt: bool = False,
    skillspector_max_risk_score: int = DEFAULT_MAX_RISK_SCORE,
    skillspector_fail_on_caution: bool = False,
    skillspector_require_digest_match: bool = False,
) -> Dict[str, Any]:
    """Cast a target-only task into a zero-Brain configurable multi-tier execution envelope."""
    safe_target = validate_cast_target(target)
    selector_query = (query or safe_target).strip()
    task_rank = validate_classification_rank(classification_rank)
    task_compartments = _parse_compartments_arg(compartments, "compartments")
    viewer_rank = validate_classification_rank(clearance_rank) if clearance_rank is not None else 0
    viewer_compartments = _parse_compartments_arg(clearance_compartments, "clearance_compartments")
    clearance_checked = clearance_rank is not None or clearance_compartments is not None
    if clearance_checked:
        task_comps_low = {c.lower() for c in task_compartments}
        viewer_comps_low = {c.lower() for c in viewer_compartments}
        # Higher rank dominates lower rank only when all task compartments are held (case-insensitive, no lateral bleed).
        if viewer_rank < task_rank or not task_comps_low.issubset(viewer_comps_low):
            raise PermissionError(
                "Cast MLS airlock denied: caller clearance does not dominate target classification"
            )

    resolved_bundle_dir = resolve_predumped_bundle_dir(bundle_dir, environ=environ)
    tree_doc = load_predumped_decision_tree(resolved_bundle_dir)
    explicit_skill = (skill_id or "").strip()
    # Use deterministic decision-tree routing whenever decision-tree.json exists unless caller pinned a legacy skill id.
    use_decision_tree = bool(
        tree_doc
        and (
            context_pack_id
            or not explicit_skill
            or explicit_skill in (tree_doc.get("context_packs") or {})
        )
    )

    routed_tree: Optional[Dict[str, Any]] = None
    anchor: Optional[Dict[str, Any]] = None
    eff_requested_tier = model_tier
    eff_task_rank = task_rank
    if use_decision_tree and tree_doc is not None:
        eff_pack_id = context_pack_id or (
            explicit_skill if explicit_skill in (tree_doc.get("context_packs") or {}) else None
        )
        routed_tree = route_predumped_decision_tree(
            tree_doc,
            task_query=selector_query,
            target=safe_target,
            signals=signals,
            clearance_rank=clearance_rank,
            clearance_compartments=clearance_compartments,
            context_pack_id=eff_pack_id,
        )
        pack_ok, pack_norm = dominates_classification(
            extract_classification_doc(routed_tree["context_pack"]),
            clearance_rank,
            clearance_compartments,
        )
        if not pack_ok:
            raise PermissionError(
                "Cast MLS airlock denied: caller clearance does not dominate routed context pack"
            )
        eff_task_rank = max(task_rank, int(pack_norm["rank"]))
        pack_comps = frozenset(pack_norm["compartments"])
        task_compartments = task_compartments | pack_comps
        if eff_requested_tier is None:
            rec_tier = str((routed_tree.get("agent") or {}).get("default_model_tier") or "").strip()
            if rec_tier:
                eff_requested_tier = rec_tier
    else:
        anchor = select_predumped_anchor(
            selector_query,
            bundle_dir=resolved_bundle_dir,
            skill_id=skill_id,
            allow_builtin_fallback=allow_builtin_fallback,
        )
        # Always enforce fail-closed Bell-LaPadula dominance on pre-dumped anchors (nested, flat, or malformed labels).
        anchor_ok, anchor_norm = dominates_classification(
            extract_classification_doc(anchor),
            clearance_rank,
            clearance_compartments,
        )
        if not anchor_ok:
            raise PermissionError(
                "Cast MLS airlock denied: caller clearance does not dominate pre-dumped skill anchor"
            )
        eff_task_rank = max(eff_task_rank, int(anchor_norm["rank"]))
        task_compartments = task_compartments | frozenset(anchor_norm["compartments"])

    # Enforce advisory/strict SkillSpector receipt gate after structural Bell-LaPadula MLS checks.
    selected_skill_id = (
        str((routed_tree.get("context_pack") or {}).get("id") or "")
        if routed_tree is not None
        else str((anchor or {}).get("skill_id") or "")
    )
    selected_source_tier = (
        str((routed_tree.get("context_pack") or {}).get("source_tier") or "")
        if routed_tree is not None
        else str((anchor or {}).get("source_tier") or "")
    )
    try:
        skillspector_result = verify_bundle_skillspector_receipt(
            resolved_bundle_dir,
            skill_id=selected_skill_id or None,
            source_tier=selected_source_tier or None,
            classification_rank=eff_task_rank,
            max_risk_score=skillspector_max_risk_score,
            fail_on_caution=skillspector_fail_on_caution,
            require_digest_match=skillspector_require_digest_match,
            require_receipt=require_skillspector_receipt,
        )
    except ValueError as exc:
        raise PermissionError(f"SkillSpector bundle gate blocked: {exc}") from exc
    if not skillspector_result["allowed"]:
        raise PermissionError(
            "SkillSpector bundle gate blocked: " + "; ".join(skillspector_result["blocking_reasons"])
        )

    profile = resolve_cast_model_profile(
        model_tier=eff_requested_tier,
        provider=provider,
        model_name=model_name,
        endpoint_url=endpoint_url,
        max_prompt_tokens=max_prompt_tokens,
        bundle_dir=resolved_bundle_dir,
        models_config_path=models_config_path,
        service_cutoff=service_cutoff,
        quota_exhausted=quota_exhausted,
        unavailable_providers=unavailable_providers,
        unavailable_tiers=unavailable_tiers,
        max_cost_per_1k_usd=max_cost_per_1k_usd,
        environ=environ,
        classification_rank=eff_task_rank,
        allowed_providers=allowed_providers,
        env_zone=env_zone,
    )
    effective_budget = int(
        max_prompt_tokens if max_prompt_tokens is not None else profile["max_prompt_tokens"]
    )
    if routed_tree is not None and tree_doc is not None:
        harness = build_tailored_cast_harness(
            routed_tree,
            target=safe_target,
            task_query=selector_query,
            max_prompt_tokens=effective_budget,
            runner_tier=profile["tier_id"],
            agent_id=agent_id,
            tree_doc=tree_doc,
            signals=signals,
            explicit_params=parameters,
            observed=str(observed or ""),
        )
        grounded_summary = (
            f"Cast {harness['context_pack_id']} ({harness['agent_id']}) -> target {safe_target} "
            f"via predumped KG decision tree."
        )
    else:
        assert anchor is not None
        harness = build_anchor_harness(
            anchor,
            safe_target,
            target_context=target_context,
            max_prompt_tokens=effective_budget,
            runner_tier=profile["tier_id"],
        )
        grounded_summary = (
            f"Cast {harness['skill_id']} ({harness['playbook']}) -> target {safe_target} "
            f"via predumped standalone anchor."
        )
    golf = score_golf(grounded_summary)

    provider_endpoint, provider_payload = build_provider_request_payload(
        profile=profile,
        system_prompt=harness["system_prompt"],
        user_prompt=harness["user_prompt"],
        bound_commands=harness["bound_commands"],
        verification_checks=harness["verification_checks"],
        stop_conditions=harness["stop_conditions"],
        target=safe_target,
        playbook=harness["playbook"],
    )
    ollama_payload = (
        dict(provider_payload)
        if profile["provider"] == "ollama"
        else {
            "model": profile["model_name"],
            "system": harness["system_prompt"],
            "prompt": harness["user_prompt"],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": int(profile["num_predict"])},
        }
    )

    digest_source = json.dumps(
        {
            "target": safe_target,
            "skill_id": harness["skill_id"],
            "playbook": harness["playbook"],
            "bound_commands": harness["bound_commands"],
            "model_tier": profile["tier_id"],
            "provider": profile["provider"],
            "model_name": profile["model_name"],
        },
        sort_keys=True,
    ).encode("utf-8")
    cast_sha256 = hashlib.sha256(digest_source).hexdigest()

    return {
        "schema_version": CAST_ENVELOPE_SCHEMA,
        "skills_mode": "predumped_standalone",
        "brain_checks_performed": 0,
        "model_tier": profile["tier_id"],
        "requested_model_tier": profile["requested_tier"],
        "provider": profile["provider"],
        "provider_endpoint": provider_endpoint,
        "credential_env": profile.get("credential_env"),
        "model_name": profile["model_name"],
        "cost_per_1k_usd": profile["cost_per_1k_usd"],
        "llm_inference_required": profile["llm_inference_required"],
        "model_resolution": profile["model_resolution"],
        "target": safe_target,
        "skill_id": harness["skill_id"],
        "source_tier": harness["source_tier"],
        "skill_version": harness["skill_version"],
        "playbook": harness["playbook"],
        "context_pack_id": harness.get("context_pack_id"),
        "agent_id": harness.get("agent_id"),
        "decision_trace": harness.get("decision_trace", []),
        "pruned_candidates": harness.get("pruned_candidates", []),
        "parameters": harness.get("parameters", {}),
        "system_prompt": harness["system_prompt"],
        "user_prompt": harness["user_prompt"],
        "estimated_prompt_tokens": harness["estimated_prompt_tokens"],
        "token_budget": harness["token_budget"],
        "within_token_budget": harness["within_token_budget"],
        "bound_commands": harness["bound_commands"],
        "ranked_options": harness.get("ranked_options", []),
        "packed_options": harness.get("packed_options", []),
        "packed_facts": harness.get("packed_facts", []),
        "output_contract": harness.get("output_contract", []),
        "verification_checks": harness["verification_checks"],
        "stop_conditions": harness["stop_conditions"],
        "kg_slice": harness["kg_slice"],
        "jev_anchors": harness["jev_anchors"],
        "provider_request_payload": provider_payload,
        "ollama_generate_payload": ollama_payload,
        "security_posture": {
            "classification_rank": eff_task_rank,
            "compartments": sorted(task_compartments),
            "external_cloud_clamped": eff_task_rank >= MLS_EXTERNAL_CLOUD_CLAMP_RANK,
            "clearance_checked": clearance_checked,
            "provider_is_external_cloud": is_external_cloud_provider(
                profile["provider"], profile.get("base_url"), environ=environ
            ),
            "allowed_providers": sorted(allowed_providers) if allowed_providers is not None else None,
            "skillspector_verification": skillspector_result,
        },
        "golf_score": golf,
        "summary": grounded_summary,
        "cast_sha256": cast_sha256,
    }


def execute_cast(
    envelope: Mapping[str, Any],
    *,
    timeout_s: float = 30.0,
    ca_bundle: Optional[Path] = None,
    api_key: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Execute a pre-bound cast envelope against its local/configured provider endpoint."""
    env_map = environ if environ is not None else dict(os.environ)
    out = deepcopy(dict(envelope))
    provider = str(out.get("provider") or "deterministic_cutoff").strip().lower()
    endpoint = validate_endpoint_url(str(out.get("provider_endpoint") or "local://deterministic-anchor-runner"))
    rank, cloud_clamped, allowed_provs = resolve_envelope_cloud_clamping(out)
    if allowed_provs is not None and provider not in allowed_provs:
        raise PermissionError(
            f"Cast provider '{provider}' is not permitted by envelope allowed_providers"
        )
    if cloud_clamped and is_external_cloud_provider(provider, endpoint, environ=env_map):
        raise PermissionError(
            f"MLS execution airlock blocked: rank {rank} cast cannot execute against external cloud endpoint '{endpoint}'"
        )

    if provider == "deterministic_cutoff" or not out.get("llm_inference_required", True):
        return DeterministicCutoffAdapter().execute(
            out, timeout_s=timeout_s, ca_bundle=ca_bundle, api_key=api_key, environ=env_map
        )

    return get_provider_adapter(provider).execute(
        out, timeout_s=timeout_s, ca_bundle=ca_bundle, api_key=api_key, environ=env_map
    )


def spin_off_tasks(
    tasks: List[Dict[str, Any]],
    *,
    max_workers: int = 4,
    execute: bool = True,
    timeout_s: float = 30.0,
    ca_bundle: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
    **common_cast_kwargs: Any,
) -> Dict[str, Any]:
    """Cast and optionally execute a batch of tasks concurrently across loaded scopes."""
    started = time.perf_counter()
    env_map = environ if environ is not None else dict(os.environ)
    workers = max(1, min(16, int(max_workers)))

    def _run_one(item: tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, spec = item
        cast_args = {**common_cast_kwargs, **spec}
        if "environ" not in cast_args:
            cast_args["environ"] = env_map
        try:
            env_doc = cast_task(**cast_args)
            if execute:
                env_doc = execute_cast(env_doc, timeout_s=timeout_s, ca_bundle=ca_bundle, environ=env_map)
            env_doc["index"] = idx
            env_doc["status"] = (
                str((env_doc.get("execution") or {}).get("status") or "completed") if execute else "cast_only"
            )
            return env_doc
        except Exception as exc:
            return {
                "index": idx,
                "target": str(spec.get("target") or ""),
                "skill_id": spec.get("skill_id"),
                "source_tier": None,
                "status": "failed",
                "error": redact_sensitive_text(str(exc)),
            }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run_one, list(enumerate(tasks))))

    succeeded = [r for r in results if r.get("status") != "failed"]
    failed = [r for r in results if r.get("status") == "failed"]
    return {
        "schema_version": SPINOFF_BATCH_SCHEMA,
        "skills_mode": "predumped_standalone",
        "brain_checks_performed": 0,
        "task_count": len(results),
        "succeeded_count": len(succeeded),
        "failed_count": len(failed),
        "scopes_exercised": sorted({str(r.get("source_tier")) for r in succeeded if r.get("source_tier")}),
        "tiers_exercised": sorted({str(r.get("model_tier")) for r in succeeded if r.get("model_tier")}),
        "total_wall_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "results": results,
    }


__all__ = [
    "CAST_ENVELOPE_SCHEMA",
    "SPINOFF_BATCH_SCHEMA",
    "cast_task",
    "execute_cast",
    "list_predumped_harnesses",
    "main",
    "resolve_predumped_bundle_dir",
    "select_predumped_anchor",
    "spin_off_tasks",
    "validate_cast_target",
]


if __name__ == "__main__":
    raise SystemExit(main())
