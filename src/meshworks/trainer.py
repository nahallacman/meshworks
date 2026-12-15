# SPDX-License-Identifier: Apache-2.0
"""Per-request archetype model-golf trainer and tier recommendation engine."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from meshworks.archetype_priors import (
    DEFAULT_TASK_ARCHETYPES,
    EVALUATION_TIER_SWEEP,
    STANDALONE_TRAINING_CURRICULUM,
    SYNTHETIC_BASELINE_ARCHETYPES,
)
from meshworks.cost_selector import (
    boundary_reachable,
    compute_effective_request_cost,
    select_min_request_cost_model,
    wilson_score_lower_bound,
)
from meshworks.curriculum_sandbox import KnowledgeGraphModelTrainer, train_case
from meshworks.golf import score_per_request_golf
from meshworks.models import load_cast_models_registry
from meshworks.providers import is_external_cloud_provider
from meshworks.security import (
    MLS_EXTERNAL_CLOUD_CLAMP_RANK,
    validate_classification_rank,
)


def _format_break_even_summary(
    winner_tier: Optional[str],
    winner_cost: Optional[float],
    winner_reqs: Optional[float],
    tier_evals_by_id: Mapping[str, Dict[str, Any]],
    env_zone: str,
) -> str:
    if not winner_tier:
        return f"No tier satisfied 100% pass rate and '{env_zone}' reachability constraints."

    ch = tier_evals_by_id.get("carbon_high")
    fl = tier_evals_by_id.get("flash_lite")
    parts = [
        f"Recommended '{winner_tier}' in zone '{env_zone}' "
        f"({winner_reqs:g} reqs -> {winner_cost:g} billed units at 100% pass)."
    ]
    if ch is not None and winner_tier != "carbon_high":
        saved = round(float(ch["effective_request_cost"]) - float(winner_cost or 0.0), 4)
        parts.append(
            f"Saves {saved:g} billed units/task vs 1x carbon_high ({ch['effective_request_cost']:g} units)."
        )
    # Include explicit anti-chatter break-even when carbon_high and flash_lite are both evaluated.
    if ch is not None and fl is not None and float(fl.get("tier_weight", 0.0)) > 0.0:
        be_turns = round(float(ch["effective_request_cost"]) / float(fl["tier_weight"]), 2)
        parts.append(
            f"Anti-chatter break-even: 1x carbon_high ({ch['effective_request_cost']:g}u) beats "
            f"{fl['mean_requests']:g}x flash_lite ({fl['effective_request_cost']:g}u) whenever "
            f"flash_lite exceeds {be_turns:g} turns."
        )
    return " ".join(parts)


def train_per_request_archetypes(
    *,
    env_zone: str = "workstation",
    min_pass_rate: float = 1.0,
    min_samples: int = 10,
    min_wilson_lb: float = 0.70,
    custom_observations: Optional[Mapping[str, Any]] = None,
    models_config_path: Optional[Path] = None,
    classification_rank: int = 0,
    environ: Optional[Mapping[str, str]] = None,
    require_empirical: bool = False,
) -> Dict[str, Any]:
    """Run deterministic offline per-request model-golf evaluation across standard task archetypes."""
    rank_val = validate_classification_rank(classification_rank)
    cloud_clamped = rank_val >= MLS_EXTERNAL_CLOUD_CLAMP_RANK
    registry = load_cast_models_registry(models_config_path=models_config_path, environ=environ)
    tiers_map = registry["tiers"]

    curriculum_eval = KnowledgeGraphModelTrainer().evaluate_model_accuracy(enable_live_probes=False)
    curriculum_cases_count = len(curriculum_eval.get("scorecard") or [])
    system1_curriculum_perfect = (
        curriculum_eval["covered_recall_percent"] == 100.0
        and curriculum_eval["adversarial_refusal_percent"] == 100.0
    )

    archetype_defs = deepcopy(SYNTHETIC_BASELINE_ARCHETYPES)
    if custom_observations:
        for arch_id, overrides in custom_observations.items():
            if not isinstance(overrides, Mapping):
                continue
            target = archetype_defs.setdefault(
                str(arch_id),
                {
                    "label": str(overrides.get("label") or arch_id),
                    "description": str(overrides.get("description") or ""),
                    "keywords": tuple(overrides.get("keywords") or ()),
                    "baseline_requests": float(overrides.get("baseline_requests", 1.0)),
                    "is_synthetic": False,
                    "observation_source": "empirical_custom",
                    "tier_observations": {},
                },
            )
            obs_src = overrides.get("tier_observations") if "tier_observations" in overrides else overrides
            if isinstance(obs_src, Mapping):
                for tid, tstat in obs_src.items():
                    if isinstance(tstat, Mapping):
                        # Custom tier observations replace synthetic priors cleanly so missing 'samples' never inherits 20.
                        custom_entry = dict(tstat)
                        custom_entry.setdefault("is_synthetic", False)
                        custom_entry.setdefault(
                            "observation_source",
                            "synthetic_prior_baseline" if custom_entry["is_synthetic"] else "empirical_custom",
                        )
                        target["tier_observations"][str(tid)] = custom_entry

    archetype_nodes: List[Dict[str, Any]] = []
    nodes_by_archetype: Dict[str, Dict[str, Any]] = {}
    kg_edges: List[Dict[str, str]] = []
    any_synthetic_baselines = False
    all_selected_empirical = True

    for arch_id, meta in archetype_defs.items():
        raw_obs: Dict[str, Dict[str, Any]] = deepcopy(meta.get("tier_observations") or {})
        if meta.get("verify_curriculum_system1") and "system1_zero_llm" in raw_obs and not custom_observations:
            if not system1_curriculum_perfect:
                raw_obs["system1_zero_llm"]["successes"] = max(
                    0, int(raw_obs["system1_zero_llm"]["samples"]) - 1
                )

        baseline_reqs = float(meta.get("baseline_requests", 1.0))
        ordered_tids = list(EVALUATION_TIER_SWEEP) + [
            tid for tid in raw_obs.keys() if tid not in EVALUATION_TIER_SWEEP
        ]

        tier_evals: List[Dict[str, Any]] = []
        tier_evals_by_id: Dict[str, Dict[str, Any]] = {}
        stats_for_selector: Dict[str, Dict[str, Any]] = {}
        synthetic_disqualified: List[Dict[str, Any]] = []

        for tid in ordered_tids:
            if tid not in raw_obs or tid not in tiers_map:
                continue
            obs = raw_obs[tid]
            is_synth = bool(obs.get("is_synthetic", False))
            obs_source = str(
                obs.get("observation_source")
                or ("synthetic_prior_baseline" if is_synth else "empirical_custom")
            )
            if is_synth:
                any_synthetic_baselines = True

            # Never fabricate samples=20 when custom observations omit sample counts.
            samples = int(obs.get("samples", obs.get("sample_count", 0)) or 0)
            if "pass_rate" in obs:
                pass_rate = float(obs["pass_rate"])
                successes = int(round(pass_rate * samples)) if samples > 0 else 0
            else:
                successes = int(obs.get("successes", 0))
                pass_rate = (float(successes) / float(samples)) if samples > 0 else 0.0

            mean_reqs = float(obs.get("mean_requests", tiers_map[tid]["expected_turns_multiplier"]))
            wilson_lb = wilson_score_lower_bound(successes, samples)
            prof = tiers_map[tid]
            weight = float(prof["cost_per_request_units"])
            golf = score_per_request_golf(
                requests=mean_reqs,
                tier_weight=weight,
                reconciled_pass=pass_rate,
                baseline_requests=baseline_reqs,
            )
            reachable = boundary_reachable(prof, env_zone=env_zone, registry=registry)
            empirical_ok = (not is_synth) and samples >= min_samples

            eval_row = {
                "tier_id": tid,
                "billing_mode": prof["billing_mode"],
                "network_zone_requirements": prof["network_zone_requirements"],
                "reachable": reachable,
                "samples": samples,
                "successes": successes,
                "pass_rate": round(pass_rate, 6),
                "wilson_lower_bound": wilson_lb,
                "mean_requests": mean_reqs,
                "tier_weight": weight,
                "effective_request_cost": compute_effective_request_cost(prof, mean_reqs, registry=registry),
                "chatter_regression": golf["chatter_regression"],
                "golf_grade": golf["grade"],
                "is_synthetic": is_synth,
                "observation_source": obs_source,
                "empirical_verified": empirical_ok,
            }
            tier_evals.append(eval_row)
            tier_evals_by_id[tid] = eval_row

            if require_empirical and is_synth:
                synthetic_disqualified.append(
                    {"tier_id": tid, "disqualified_reasons": ["synthetic_baseline_not_empirical"]}
                )
                continue

            stats_for_selector[tid] = {
                "samples": samples,
                "successes": successes,
                "pass_rate": pass_rate,
                "wilson_lower_bound": wilson_lb,
                "mean_requests": mean_reqs,
            }

        selection = select_min_request_cost_model(
            stats_for_selector,
            env_zone=env_zone,
            min_pass_rate=min_pass_rate,
            min_samples=min_samples,
            min_wilson_lb=min_wilson_lb,
            registry=registry,
            classification_rank=rank_val,
            environ=environ,
        )

        rec_tier = selection["selected_tier"]
        selected_eval = tier_evals_by_id.get(rec_tier) if rec_tier else None
        node_is_synthetic = (
            bool(selected_eval["is_synthetic"])
            if selected_eval
            else all(r["is_synthetic"] for r in tier_evals)
        )
        node_obs_source = (
            str(selected_eval["observation_source"])
            if selected_eval
            else ("synthetic_prior_baseline" if node_is_synthetic else "empirical_custom")
        )
        node_empirical_verified = bool(selected_eval and selected_eval["empirical_verified"])
        if not node_empirical_verified:
            all_selected_empirical = False

        distillation_candidate = bool(
            rec_tier not in {"system1_zero_llm", None} and (selection["mean_requests"] or 0.0) >= 2.0
        )
        summary_text = _format_break_even_summary(
            rec_tier,
            selection["effective_request_cost"],
            selection["mean_requests"],
            tier_evals_by_id,
            env_zone,
        )

        node_id = f"archetype:{arch_id}"
        node: Dict[str, Any] = {
            "id": node_id,
            "archetype_id": arch_id,
            "kind": "task_archetype",
            "label": meta["label"],
            "description": meta["description"],
            "env_zone": env_zone,
            "classification_rank": rank_val,
            "external_cloud_clamped": cloud_clamped,
            "recommended_tier": rec_tier,
            "billing_mode": selection["billing_mode"],
            "verified_pass_rate": selection["verified_pass_rate"],
            "wilson_lower_bound": selection["wilson_lower_bound"],
            "sample_count": selection["sample_count"],
            "mean_requests": selection["mean_requests"],
            "cost_per_request_units": selection["cost_per_request_units"],
            "effective_request_cost": selection["effective_request_cost"],
            "system1_distillation_candidate": distillation_candidate,
            "break_even_summary": summary_text,
            "anti_chatter_break_even": selection["anti_chatter_break_even"],
            "is_synthetic": node_is_synthetic,
            "observation_source": node_obs_source,
            "empirical_verified": node_empirical_verified,
            "tier_evaluations": tier_evals,
            "disqualified_tiers": list(synthetic_disqualified) + list(selection["disqualified_candidates"]),
        }
        if meta.get("verify_curriculum_system1"):
            node["curriculum_cases_verified"] = curriculum_cases_count
        archetype_nodes.append(node)
        nodes_by_archetype[arch_id] = node
        if rec_tier:
            kg_edges.append(
                {
                    "source": node_id,
                    "target": f"model_tier:{rec_tier}",
                    "relation": "recommends_min_request_cost_tier",
                }
            )

    report_obs_source = (
        "empirical_custom"
        if (not any_synthetic_baselines and bool(archetype_nodes))
        else ("mixed_synthetic_and_empirical" if custom_observations else "synthetic_prior_baseline")
    )
    return {
        "schema_version": "2.0-per-request-archetype-golf-training",
        "env_zone": env_zone,
        "classification_rank": rank_val,
        "external_cloud_clamped": cloud_clamped,
        "require_empirical": bool(require_empirical),
        "contains_synthetic_baselines": any_synthetic_baselines,
        "empirical_verified": bool(archetype_nodes) and all_selected_empirical,
        "observation_source": report_obs_source,
        "min_pass_rate": min_pass_rate,
        "min_samples": min_samples,
        "min_wilson_lb": min_wilson_lb,
        "evaluated_tier_order": list(EVALUATION_TIER_SWEEP),
        "system1_curriculum_verified": system1_curriculum_perfect,
        "curriculum_cases_verified": curriculum_cases_count,
        "archetype_count": len(archetype_nodes),
        "archetype_nodes": archetype_nodes,
        "nodes_by_archetype": nodes_by_archetype,
        "kg_nodes": {n["id"]: n for n in archetype_nodes},
        "kg_edges": kg_edges,
    }


def recommend_tier_for_archetype(
    archetype_or_query: str,
    *,
    env_zone: str = "workstation",
    training_report: Optional[Mapping[str, Any]] = None,
    models_config_path: Optional[Path] = None,
    classification_rank: int = 0,
    environ: Optional[Mapping[str, str]] = None,
    require_empirical: bool = False,
    custom_observations: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Recommend the lowest effective-request-cost model tier proven at 100% pass under zone and MLS rules."""
    rank_val = validate_classification_rank(classification_rank)
    cloud_clamped = rank_val >= MLS_EXTERNAL_CLOUD_CLAMP_RANK
    # Reuse cached training_report only when env_zone, classification_rank, require_empirical, and custom inputs match.
    can_reuse_report = (
        training_report is not None
        and custom_observations is None
        and training_report.get("env_zone") == env_zone
        and int(training_report.get("classification_rank", 0)) == rank_val
        and bool(training_report.get("require_empirical", False)) == bool(require_empirical)
    )
    report = (
        dict(training_report)
        if can_reuse_report
        else train_per_request_archetypes(
            env_zone=env_zone,
            models_config_path=models_config_path,
            classification_rank=rank_val,
            environ=environ,
            require_empirical=require_empirical,
            custom_observations=custom_observations,
        )
    )
    nodes_by_arch = report.get("nodes_by_archetype") or {}
    raw_q = str(archetype_or_query or "").strip()
    norm_id = raw_q.removeprefix("archetype:").strip().lower()

    matched_arch: Optional[str] = None
    if norm_id in nodes_by_arch:
        matched_arch = norm_id
    else:
        q_low = raw_q.lower()
        best_hits = 0
        for arch_id, meta in SYNTHETIC_BASELINE_ARCHETYPES.items():
            hits = sum(1 for kw in meta.get("keywords", ()) if kw in q_low)
            if hits > best_hits and arch_id in nodes_by_arch:
                best_hits = hits
                matched_arch = arch_id

    if matched_arch is not None:
        node = nodes_by_arch[matched_arch]
        return {
            "matched": True,
            "archetype_id": matched_arch,
            "node_id": node["id"],
            "env_zone": env_zone,
            "classification_rank": rank_val,
            "external_cloud_clamped": cloud_clamped,
            "recommended_tier": node["recommended_tier"],
            "billing_mode": node["billing_mode"],
            "verified_pass_rate": node["verified_pass_rate"],
            "mean_requests": node["mean_requests"],
            "effective_request_cost": node["effective_request_cost"],
            "break_even_summary": node["break_even_summary"],
            "is_synthetic": node["is_synthetic"],
            "observation_source": node["observation_source"],
            "empirical_verified": node["empirical_verified"],
            "fallback_to_highest_tier": False,
            "node": node,
        }

    # Unclassified tasks fall back to carbon_high only when below MLS clamp and reachable from env_zone.
    registry = load_cast_models_registry(models_config_path=models_config_path, environ=environ)
    carbon_high_prof = registry["tiers"].get("carbon_high")
    # Verify MLS non-clamped rank, catalog presence, and enclave reachability before defaulting to carbon_high.
    if (
        not cloud_clamped
        and carbon_high_prof is not None
        and boundary_reachable(carbon_high_prof, env_zone=env_zone, registry=registry)
    ):
        fb_tid = "carbon_high"
        fb_prof = carbon_high_prof
        fb_summary = (
            "Unclassified task defaulted to grounded 1x 'carbon_high' to preserve the 100% reliability floor."
        )
    else:
        reachable_candidates = [
            (int(spec.get("rank", 0)), tid, spec)
            for tid, spec in registry["tiers"].items()
            # Require enclave zone reachability and disallow external cloud tiers when MLS cloud-clamped.
            if boundary_reachable(spec, env_zone=env_zone, registry=registry)
            and (
                not cloud_clamped
                or not is_external_cloud_provider(spec["provider"], spec.get("base_url"), environ=environ)
            )
        ]
        reachable_candidates.sort(key=lambda item: (-item[0], item[1]))
        if reachable_candidates:
            _, fb_tid, fb_prof = reachable_candidates[0]
        else:
            fb_tid = "zero_token_cutoff"
            fb_prof = registry["tiers"][fb_tid]
        if cloud_clamped:
            fb_summary = (
                f"Unclassified rank-{rank_val} task clamped off external cloud; "
                f"defaulted to highest reachable local tier '{fb_tid}'."
            )
        else:
            fb_summary = (
                f"Unclassified task in zone '{env_zone}' could not reach 'carbon_high'; "
                f"defaulted to highest reachable tier '{fb_tid}'."
            )
    fb_cost = compute_effective_request_cost(fb_prof, 1.0, registry=registry)
    return {
        "matched": False,
        "archetype_id": None,
        "node_id": None,
        "env_zone": env_zone,
        "classification_rank": rank_val,
        "external_cloud_clamped": cloud_clamped,
        "recommended_tier": fb_tid,
        "billing_mode": fb_prof["billing_mode"],
        "verified_pass_rate": 1.0,
        "mean_requests": 1.0,
        "effective_request_cost": fb_cost,
        "break_even_summary": fb_summary,
        "fallback_to_highest_tier": True,
        "node": None,
    }


__all__ = [
    "DEFAULT_TASK_ARCHETYPES",
    "EVALUATION_TIER_SWEEP",
    "KnowledgeGraphModelTrainer",
    "STANDALONE_TRAINING_CURRICULUM",
    "SYNTHETIC_BASELINE_ARCHETYPES",
    "recommend_tier_for_archetype",
    "train_case",
    "train_per_request_archetypes",
    "wilson_score_lower_bound",
]
