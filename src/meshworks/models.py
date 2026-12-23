# SPDX-License-Identifier: Apache-2.0
"""Configurable multi-provider cast model registry loader and downward failover engine."""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from meshworks.model_catalog import (
    BUILTIN_CAST_MODELS,
    CAST_MODELS_SCHEMA,
    ENV_ZONE_REACHABLE_REQUIREMENTS,
    SUPPORTED_BILLING_MODES,
    SUPPORTED_NETWORK_ZONES,
    clear_cloud_fields_on_local_override,
    is_zone_reachable,
    normalize_per_request_fields,
    resolve_external_brain_data_dir,
    resolve_external_omnibus_data_dir,
    resolve_predumped_bundle_path,
)
from meshworks.providers import (
    SUPPORTED_CAST_PROVIDERS,
    get_provider_adapter,
    is_external_cloud_provider,
    validate_provider,
)
from meshworks.security import (
    MLS_EXTERNAL_CLOUD_CLAMP_RANK,
    fingerprint_credential_zero_knowledge,
    read_bounded_json_file,
    resolve_within_bundle,
    validate_classification_rank,
    validate_endpoint_url,
)


def _env_bool(env_map: Mapping[str, str], name: str) -> bool:
    return str(env_map.get(name) or "").strip().lower() in {"1", "true", "yes", "on"}


def _merge_config_file(cfg: Dict[str, Any], path: Path, required: bool = False) -> None:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Cast models config file not found: {path}")
        return
    overlay = read_bounded_json_file(path)
    if not isinstance(overlay, dict):
        raise ValueError(f"Invalid JSON object in cast models config: {path}")

    raw_tiers = overlay.get("tiers")
    if raw_tiers is not None:
        if not isinstance(raw_tiers, dict):
            raise ValueError(f"Expected 'tiers' object in {path}")
        for raw_tid, spec in raw_tiers.items():
            if not isinstance(spec, dict):
                raise ValueError(f"Tier '{raw_tid}' must be a JSON object in {path}")
            tid = str(raw_tid).strip()
            merged = deepcopy(cfg["tiers"].get(tid, {}))
            merged.update(spec)
            prov = validate_provider(str(merged.get("provider") or "ollama"))
            model_name = str(merged.get("model_name") or "").strip()
            if not model_name:
                raise ValueError(f"Missing model_name for tier '{tid}' in {path}")
            base_url = validate_endpoint_url(
                str(merged.get("base_url") or get_provider_adapter(prov).default_endpoint)
            )
            merged["rank"] = int(merged.get("rank", 15))
            merged["provider"] = prov
            merged["model_name"] = model_name
            merged["base_url"] = base_url
            merged["cost_per_1k_usd"] = float(merged.get("cost_per_1k_usd", 0.0))
            merged["max_prompt_tokens"] = max(80, int(merged.get("max_prompt_tokens", 400)))
            merged["num_predict"] = max(0, int(merged.get("num_predict", 128)))
            merged["requires_credential"] = bool(merged.get("requires_credential", False))
            cred_env = merged.get("credential_env")
            merged["credential_env"] = str(cred_env).strip() if cred_env else None
            merged["llm_inference_required"] = bool(
                merged.get("llm_inference_required", prov != "deterministic_cutoff")
            )
            normalize_per_request_fields(merged)
            cfg["tiers"][tid] = merged

    if overlay.get("default_tier"):
        default_tier = str(overlay["default_tier"]).strip()
        if default_tier not in cfg["tiers"]:
            raise ValueError(f"Unknown default_tier '{default_tier}' in {path}")
        cfg["default_tier"] = default_tier

    if "fallback_chain" in overlay:
        raw_chain = overlay.get("fallback_chain")
        if not isinstance(raw_chain, list):
            raise ValueError(f"Expected list 'fallback_chain' in {path}")
        cfg["fallback_chain"] = [str(item).strip() for item in raw_chain if str(item).strip() in cfg["tiers"]]


def _apply_tier_env_override(cfg: Dict[str, Any], tid: str, env_map: Mapping[str, str], prefix: str) -> None:
    spec = cfg["tiers"].get(tid)
    if spec is None:
        return
    model_val = str(env_map.get(f"{prefix}_MODEL") or "").strip()
    prov_val = str(env_map.get(f"{prefix}_PROVIDER") or "").strip()
    endp_val = str(env_map.get(f"{prefix}_ENDPOINT") or "").strip()

    if prov_val:
        prev_prov = spec.get("provider")
        prov = validate_provider(prov_val)
        spec["provider"] = prov
        spec["llm_inference_required"] = prov != "deterministic_cutoff"
        if not endp_val:
            spec["base_url"] = get_provider_adapter(prov).default_endpoint
        clear_cloud_fields_on_local_override(spec, prov, prev_prov)
    if model_val:
        spec["model_name"] = model_val
    if endp_val:
        spec["base_url"] = validate_endpoint_url(endp_val)


def load_cast_models_registry(
    bundle_dir: Optional[Path] = None,
    models_config_path: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Load merged cast model registry from built-ins, bundle JSON, override file, and env."""
    env_map = environ if environ is not None else dict(os.environ)
    cfg = deepcopy(BUILTIN_CAST_MODELS)

    effective_bundle = Path(bundle_dir) if bundle_dir is not None else resolve_predumped_bundle_path(environ=env_map)
    bundle_models_path = effective_bundle / "cast-models.json"
    if bundle_models_path.is_symlink() or bundle_models_path.exists():
        bundle_models_path = resolve_within_bundle(effective_bundle, bundle_models_path)
    _merge_config_file(cfg, bundle_models_path, required=False)

    env_cfg = str(env_map.get("MESHWORKS_CAST_MODELS_CONFIG") or "").strip()
    if env_cfg:
        _merge_config_file(cfg, Path(env_cfg), required=True)
    if models_config_path is not None:
        _merge_config_file(cfg, Path(models_config_path), required=True)

    _apply_tier_env_override(cfg, "hydrogen", env_map, "MESHWORKS_HYDROGEN")
    for tid in list(cfg["tiers"].keys()):
        upper_tid = tid.upper().replace("-", "_")
        _apply_tier_env_override(cfg, tid, env_map, f"MESHWORKS_TIER_{upper_tid}")
        normalize_per_request_fields(cfg["tiers"][tid])

    default_override = str(env_map.get("MESHWORKS_CAST_DEFAULT_TIER") or "").strip()
    if default_override:
        if default_override not in cfg["tiers"]:
            raise ValueError(f"Unknown MESHWORKS_CAST_DEFAULT_TIER '{default_override}'")
        cfg["default_tier"] = default_override

    chain_override = str(env_map.get("MESHWORKS_CAST_FALLBACK_CHAIN") or "").strip()
    if chain_override:
        parsed_chain = [item.strip() for item in chain_override.split(",") if item.strip()]
        cfg["fallback_chain"] = [item for item in parsed_chain if item in cfg["tiers"]]

    if "zero_token_cutoff" not in cfg["tiers"]:
        cfg["tiers"]["zero_token_cutoff"] = deepcopy(BUILTIN_CAST_MODELS["tiers"]["zero_token_cutoff"])

    dedup_chain: List[str] = []
    for item in cfg.get("fallback_chain", []):
        # Preserve valid unique non-terminal fallback tiers before appending deterministic cutoff.
        if item in cfg["tiers"] and item not in dedup_chain and item != "zero_token_cutoff":
            dedup_chain.append(item)
    dedup_chain.append("zero_token_cutoff")
    cfg["fallback_chain"] = dedup_chain
    cfg["schema_version"] = CAST_MODELS_SCHEMA
    return cfg


def resolve_profile_dict(
    model_profile: Union[str, Mapping[str, Any]],
    registry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve a tier ID or profile Mapping into a normalized tier specification dict."""
    if isinstance(model_profile, str):
        reg = registry if registry is not None else load_cast_models_registry()
        tiers = reg.get("tiers") or {}
        if model_profile not in tiers:
            raise ValueError(f"Unknown model tier '{model_profile}'. Available: {', '.join(sorted(tiers))}")
        return normalize_per_request_fields(deepcopy(dict(tiers[model_profile])))
    if isinstance(model_profile, Mapping):
        return normalize_per_request_fields(deepcopy(dict(model_profile)))
    raise TypeError(f"model_profile must be a tier ID str or Mapping, got {type(model_profile).__name__}")


def _credential_status(spec: Mapping[str, Any], env_map: Mapping[str, str]) -> Tuple[bool, str]:
    cred_env = spec.get("credential_env")
    if not cred_env:
        return (not bool(spec.get("requires_credential", False))), "none"
    fingerprint = fingerprint_credential_zero_knowledge(env_map.get(str(cred_env), ""))
    ready = fingerprint != "none" if spec.get("requires_credential") else True
    return ready, fingerprint


def list_cast_model_profiles(
    bundle_dir: Optional[Path] = None,
    models_config_path: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """List configured cast model tiers, per-request billing weights, and zero-knowledge credential readiness."""
    env_map = environ if environ is not None else dict(os.environ)
    registry = load_cast_models_registry(
        bundle_dir=bundle_dir,
        models_config_path=models_config_path,
        environ=env_map,
    )
    tiers_out: List[Dict[str, Any]] = []
    ordered_ids = sorted(registry["tiers"].keys(), key=lambda tid: (-int(registry["tiers"][tid]["rank"]), tid))
    for tid in ordered_ids:
        spec = registry["tiers"][tid]
        ready, fingerprint = _credential_status(spec, env_map)
        tiers_out.append(
            {
                "tier_id": tid,
                "rank": spec["rank"],
                "provider": spec["provider"],
                "model_name": spec["model_name"],
                "base_url": spec["base_url"],
                "cost_per_1k_usd": spec["cost_per_1k_usd"],
                "billing_mode": spec["billing_mode"],
                "cost_per_request_units": spec["cost_per_request_units"],
                "network_zone_requirements": spec["network_zone_requirements"],
                "expected_turns_multiplier": spec["expected_turns_multiplier"],
                "max_prompt_tokens": spec["max_prompt_tokens"],
                "num_predict": spec["num_predict"],
                "requires_credential": spec["requires_credential"],
                "credential_env": spec.get("credential_env"),
                "credential_ready": ready,
                "credential_provenance": fingerprint,
                "llm_inference_required": spec["llm_inference_required"],
            }
        )
    return {
        "schema_version": CAST_MODELS_SCHEMA,
        "skills_mode": "predumped_standalone",
        "brain_checks_performed": 0,
        "default_tier": registry["default_tier"],
        "supported_providers": list(SUPPORTED_CAST_PROVIDERS),
        "supported_billing_modes": list(SUPPORTED_BILLING_MODES),
        "supported_network_zones": list(SUPPORTED_NETWORK_ZONES),
        "fallback_chain": list(registry["fallback_chain"]),
        "tiers": tiers_out,
    }


def resolve_cast_model_profile(
    model_tier: Optional[str] = None,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    max_prompt_tokens: Optional[int] = None,
    bundle_dir: Optional[Path] = None,
    models_config_path: Optional[Path] = None,
    service_cutoff: bool = False,
    quota_exhausted: bool = False,
    unavailable_providers: Optional[List[str]] = None,
    unavailable_tiers: Optional[List[str]] = None,
    max_cost_per_1k_usd: Optional[float] = None,
    environ: Optional[Mapping[str, str]] = None,
    classification_rank: int = 0,
    allowed_providers: Optional[List[str]] = None,
    env_zone: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve the active cast model profile with MLS clamping, enclave reachability, and cutoff failover."""
    env_map = environ if environ is not None else dict(os.environ)
    rank_val = validate_classification_rank(classification_rank)
    allowed_set = (
        frozenset(validate_provider(item) for item in allowed_providers if str(item or "").strip())
        if allowed_providers is not None
        else None
    )
    cloud_clamped = rank_val >= MLS_EXTERNAL_CLOUD_CLAMP_RANK
    eff_env_zone = str(env_zone if env_zone is not None else env_map.get("MESHWORKS_ENV_ZONE") or "").strip().lower()
    registry = load_cast_models_registry(
        bundle_dir=bundle_dir,
        models_config_path=models_config_path,
        environ=env_map,
    )

    explicit_provider = validate_provider(provider) if provider else None
    explicit_endpoint = validate_endpoint_url(endpoint_url) if endpoint_url else None
    explicit_model = str(model_name).strip() if model_name else None

    requested_tier = str(model_tier or "").strip() or registry["default_tier"]
    tiers_map = registry["tiers"]
    if requested_tier not in tiers_map:
        raise ValueError(f"Unknown model_tier '{requested_tier}'. Available: {', '.join(sorted(tiers_map))}")

    initial_spec = deepcopy(tiers_map[requested_tier])
    if explicit_provider:
        prev_prov = initial_spec.get("provider")
        initial_spec["provider"] = explicit_provider
        initial_spec["llm_inference_required"] = explicit_provider != "deterministic_cutoff"
        if not explicit_endpoint:
            initial_spec["base_url"] = get_provider_adapter(explicit_provider).default_endpoint
        clear_cloud_fields_on_local_override(initial_spec, explicit_provider, prev_prov)
    if explicit_model:
        initial_spec["model_name"] = explicit_model
    if explicit_endpoint:
        initial_spec["base_url"] = explicit_endpoint
    if max_prompt_tokens is not None:
        initial_spec["max_prompt_tokens"] = max(80, int(max_prompt_tokens))
    normalize_per_request_fields(initial_spec)

    if explicit_provider or explicit_endpoint:
        eff_provider = initial_spec["provider"]
        eff_url = initial_spec.get("base_url")
        if cloud_clamped and is_external_cloud_provider(eff_provider, eff_url, environ=env_map):
            raise PermissionError(
                f"External cloud cast provider '{eff_provider}' ({eff_url}) blocked at classification rank {rank_val}"
            )
        if allowed_set is not None and eff_provider not in allowed_set:
            raise PermissionError(
                f"Explicit cast provider '{eff_provider}' is not in allowed_providers {sorted(allowed_set)}"
            )

    cutoff_active = bool(
        service_cutoff
        or quota_exhausted
        or _env_bool(env_map, "MESHWORKS_SERVICE_CUTOFF")
        or _env_bool(env_map, "MESHWORKS_QUOTA_EXHAUSTED")
    )
    bad_providers = {str(p).strip() for p in (unavailable_providers or []) if str(p).strip()}
    bad_tiers = {str(t).strip() for t in (unavailable_tiers or []) if str(t).strip()}

    candidate_order: List[Tuple[str, Dict[str, Any]]] = [(requested_tier, initial_spec)]
    req_rank = int(initial_spec["rank"])
    for cand_tid in registry["fallback_chain"]:
        if cand_tid == requested_tier:
            continue
        cand_spec = deepcopy(tiers_map[cand_tid])
        if int(cand_spec["rank"]) <= req_rank or cand_tid == "zero_token_cutoff":
            if max_prompt_tokens is not None and cand_tid != "zero_token_cutoff":
                cand_spec["max_prompt_tokens"] = max(80, int(max_prompt_tokens))
            candidate_order.append((cand_tid, cand_spec))

    attempted: List[Dict[str, Any]] = []
    selected_tid: Optional[str] = None
    selected_spec: Optional[Dict[str, Any]] = None
    selected_fp = "none"
    first_skip_reason: Optional[str] = None

    for cand_tid, cand_spec in candidate_order:
        cand_prov = cand_spec["provider"]
        cand_url = cand_spec.get("base_url")
        cand_cost = float(cand_spec["cost_per_1k_usd"])
        cand_req_cost = float(cand_spec.get("cost_per_request_units", 0.0))
        cred_ready, cred_fp = _credential_status(cand_spec, env_map)
        skip_reason: Optional[str] = None

        # Evaluate MLS cloud egress clamp, allowlist, zone reachability, availability, cutoff, cost cap, and creds.
        if cloud_clamped and is_external_cloud_provider(cand_prov, cand_url, environ=env_map):
            skip_reason = "mls_external_cloud_clamped"
        elif allowed_set is not None and cand_prov not in allowed_set:
            skip_reason = "provider_not_in_allowlist"
        elif eff_env_zone and not is_zone_reachable(cand_spec.get("network_zone_requirements", "any"), eff_env_zone):
            skip_reason = "network_boundary_unreachable"
        elif cand_tid in bad_tiers:
            skip_reason = "tier_marked_unavailable"
        elif cand_prov in bad_providers:
            skip_reason = "provider_marked_unavailable"
        elif cutoff_active and (cand_spec.get("requires_credential") or cand_cost > 0.0 or cand_req_cost > 0.0):
            skip_reason = "service_cutoff_or_quota_exhausted"
        elif max_cost_per_1k_usd is not None and cand_cost > float(max_cost_per_1k_usd):
            skip_reason = "exceeds_max_cost_cap"
        elif cand_spec.get("requires_credential") and not cred_ready:
            skip_reason = "missing_provider_credential"

        attempted.append(
            {
                "tier_id": cand_tid,
                "provider": cand_prov,
                "model_name": cand_spec["model_name"],
                "status": "selected" if skip_reason is None else "skipped",
                "reason": skip_reason,
            }
        )
        if skip_reason is None:
            selected_tid, selected_spec, selected_fp = cand_tid, cand_spec, cred_fp
            break
        if first_skip_reason is None:
            first_skip_reason = skip_reason

    if selected_tid is None or selected_spec is None:
        if cloud_clamped or allowed_set is not None:
            raise PermissionError(
                f"No compliant cast provider available for rank {rank_val} and allowlist "
                f"{sorted(allowed_set) if allowed_set is not None else 'any'}"
            )
        selected_tid = "zero_token_cutoff"
        selected_spec = deepcopy(tiers_map["zero_token_cutoff"])

    failover_occurred = selected_tid != requested_tier
    return {
        "tier_id": selected_tid,
        "requested_tier": requested_tier,
        "rank": selected_spec["rank"],
        "provider": selected_spec["provider"],
        "model_name": selected_spec["model_name"],
        "base_url": selected_spec["base_url"],
        "cost_per_1k_usd": float(selected_spec["cost_per_1k_usd"]),
        "billing_mode": selected_spec["billing_mode"],
        "cost_per_request_units": float(selected_spec["cost_per_request_units"]),
        "network_zone_requirements": selected_spec["network_zone_requirements"],
        "expected_turns_multiplier": float(selected_spec["expected_turns_multiplier"]),
        "max_prompt_tokens": int(selected_spec["max_prompt_tokens"]),
        "num_predict": int(selected_spec["num_predict"]),
        "requires_credential": bool(selected_spec["requires_credential"]),
        "credential_env": selected_spec.get("credential_env"),
        "credential_provenance": selected_fp,
        "llm_inference_required": bool(selected_spec["llm_inference_required"]),
        "model_resolution": {
            "requested_tier": requested_tier,
            "selected_tier": selected_tid,
            "failover_occurred": failover_occurred,
            "downgrade_reason": first_skip_reason if failover_occurred else None,
            "service_cutoff_active": cutoff_active,
            "attempted_tiers": attempted,
            "credential_provenance": selected_fp,
        },
    }


__all__ = [
    "BUILTIN_CAST_MODELS",
    "CAST_MODELS_SCHEMA",
    "ENV_ZONE_REACHABLE_REQUIREMENTS",
    "SUPPORTED_BILLING_MODES",
    "SUPPORTED_NETWORK_ZONES",
    "is_zone_reachable",
    "list_cast_model_profiles",
    "load_cast_models_registry",
    "normalize_per_request_fields",
    "resolve_cast_model_profile",
    "resolve_external_brain_data_dir",
    "resolve_external_omnibus_data_dir",
    "resolve_predumped_bundle_path",
    "resolve_profile_dict",
]
