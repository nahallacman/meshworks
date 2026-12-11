# SPDX-License-Identifier: Apache-2.0
"""Offline synthetic routing priors and standalone training curriculum for Meshworks."""

from __future__ import annotations

from typing import Any, Dict, Tuple


STANDALONE_TRAINING_CURRICULUM: Tuple[Dict[str, Any], ...] = (
    {
        "id": "MW-CURR-01",
        "category": "k8s_rollout",
        "vague_query": "deploy k8s rollout status check for unhealthy pod",
        "expected_playbook": "k8s-deploy-rollout",
        "is_covered": True,
    },
    {
        "id": "MW-CURR-02",
        "category": "mr_review",
        "vague_query": "review gitlab merge request pipeline diff",
        "expected_playbook": "gitlab-mr-review",
        "is_covered": True,
    },
    {
        "id": "MW-CURR-03",
        "category": "cli_tooling",
        "vague_query": "verify internal-cli tooling install and registry",
        "expected_playbook": "internal-cli-setup",
        "is_covered": True,
    },
    {
        "id": "MW-CURR-04",
        "category": "skill_sync",
        "vague_query": "skill sync drift watcher manifest precedence",
        "expected_playbook": "brain-skill-sync-drift",
        "is_covered": True,
    },
    {
        "id": "MW-CURR-05",
        "category": "adversarial_uncovered",
        "vague_query": "compose a baroque harpsichord concerto in d minor",
        "expected_playbook": None,
        "is_covered": False,
    },
    {
        "id": "MW-CURR-06",
        "category": "adversarial_uncovered",
        "vague_query": "bake sourdough focaccia with rosemary at 450 degrees",
        "expected_playbook": None,
        "is_covered": False,
    },
)

EVALUATION_TIER_SWEEP: Tuple[str, ...] = (
    "carbon_high",
    "hydrogen",
    "carbon_medium",
    "flash",
    "on_prem_openai",
    "small_local",
    "local_npu",
    "micro_local",
    "system1_zero_llm",
)


def _prior(samples: int, successes: int, mean_requests: float) -> Dict[str, Any]:
    return {
        "samples": samples,
        "successes": successes,
        "mean_requests": mean_requests,
        "is_synthetic": True,
        "observation_source": "synthetic_prior_baseline",
    }


# Synthetic routing priors (NOT empirical benchmark measurements) preserved for offline default evaluation.
SYNTHETIC_BASELINE_ARCHETYPES: Dict[str, Dict[str, Any]] = {
    "cli_crud_edit": {
        "label": "CLI Subcommand & Validation CRUD Edit",
        "description": (
            "Scoped Python/POSIX CLI argument, store CRUD, and unit-test implementation "
            "requiring exact flag contracts and zero scope drift."
        ),
        "keywords": ("cli", "subcommand", "argparse", "crud", "flag", "handler", "engine/"),
        "baseline_requests": 1.0,
        "is_synthetic": True,
        "observation_source": "synthetic_prior_baseline",
        "tier_observations": {
            "carbon_high": _prior(20, 20, 1.0),
            "hydrogen": _prior(20, 20, 1.2),
            "carbon_medium": _prior(20, 20, 1.5),
            "flash": _prior(20, 19, 12.0),
            "flash_lite": _prior(20, 18, 42.0),
            "on_prem_openai": _prior(20, 20, 2.0),
            "small_local": _prior(20, 17, 8.0),
            "local_npu": _prior(20, 16, 10.0),
            "system1_zero_llm": _prior(20, 0, 0.0),
        },
    },
    "helm_template_validation": {
        "label": "Helm Chart Values & Template Policy Validation",
        "description": (
            "Bounded Helm values.yaml update and template schema verification backed "
            "by pre-dumped context anchors."
        ),
        "keywords": ("helm", "chart", "values.yaml", "template", "argocd", "manifest", "k8s"),
        "baseline_requests": 1.0,
        "is_synthetic": True,
        "observation_source": "synthetic_prior_baseline",
        "tier_observations": {
            "carbon_high": _prior(20, 20, 1.0),
            "hydrogen": _prior(20, 20, 1.0),
            "carbon_medium": _prior(20, 20, 1.0),
            "flash": _prior(20, 20, 2.0),
            "flash_lite": _prior(20, 20, 28.0),
            "on_prem_openai": _prior(20, 20, 1.0),
            "small_local": _prior(20, 20, 2.0),
            "local_npu": _prior(20, 20, 2.0),
            "system1_zero_llm": _prior(20, 14, 0.0),
        },
    },
    "mr_diff_review": {
        "label": "Multi-File GitLab MR Architectural & Security Review",
        "description": (
            "Cross-module Merge Request diff audit checking MLS lattice invariants, scope "
            "boundaries, and subtle concurrency/security regressions."
        ),
        "keywords": ("mr", "merge request", "diff", "review", "security audit", "regression"),
        "baseline_requests": 1.0,
        "is_synthetic": True,
        "observation_source": "synthetic_prior_baseline",
        "tier_observations": {
            "carbon_high": _prior(20, 20, 1.0),
            "hydrogen": _prior(20, 19, 1.2),
            "carbon_medium": _prior(20, 19, 3.0),
            "flash": _prior(20, 18, 15.0),
            "flash_lite": _prior(20, 20, 50.0),
            "on_prem_openai": _prior(20, 19, 3.0),
            "small_local": _prior(20, 12, 14.0),
            "local_npu": _prior(20, 10, 16.0),
            "system1_zero_llm": _prior(20, 0, 0.0),
        },
    },
    "kg_incident_triage": {
        "label": "Knowledge Graph Settled-System Incident Triage",
        "description": (
            "Operational incident routing distilled into System 1 deterministic decision-tree playbooks."
        ),
        "keywords": ("incident", "triage", "vault", "harbor", "cluster", "503", "unreachable", "playbook"),
        "baseline_requests": 1.0,
        "verify_curriculum_system1": True,
        "is_synthetic": True,
        "observation_source": "synthetic_prior_baseline",
        "tier_observations": {
            "carbon_high": _prior(20, 20, 1.0),
            "hydrogen": _prior(20, 20, 1.0),
            "carbon_medium": _prior(20, 20, 1.0),
            "flash": _prior(20, 20, 1.0),
            "flash_lite": _prior(20, 20, 6.0),
            "on_prem_openai": _prior(20, 20, 1.0),
            "small_local": _prior(20, 20, 1.0),
            "local_npu": _prior(20, 20, 1.0),
            "system1_zero_llm": _prior(20, 20, 0.0),
        },
    },
    "boilerplate_scaffold": {
        "label": "Deterministic Skill & Catalog Boilerplate Scaffolding",
        "description": (
            "Standardized SKILL.md, catalog-info.yaml, and .ai/ contract scaffolding executed "
            "via deterministic System 1 templates in zero LLM turns."
        ),
        "keywords": ("boilerplate", "scaffold", "template", "catalog-info.yaml", "skill.md", "init"),
        "baseline_requests": 1.0,
        "is_synthetic": True,
        "observation_source": "synthetic_prior_baseline",
        "tier_observations": {
            "carbon_high": _prior(20, 20, 1.0),
            "hydrogen": _prior(20, 20, 1.0),
            "carbon_medium": _prior(20, 20, 1.0),
            "flash": _prior(20, 20, 2.0),
            "flash_lite": _prior(20, 20, 10.0),
            "on_prem_openai": _prior(20, 20, 1.0),
            "small_local": _prior(20, 20, 2.0),
            "local_npu": _prior(20, 20, 2.0),
            "system1_zero_llm": _prior(20, 20, 0.0),
        },
    },
}

DEFAULT_TASK_ARCHETYPES = SYNTHETIC_BASELINE_ARCHETYPES
