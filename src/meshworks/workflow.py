# SPDX-License-Identifier: Apache-2.0
"""Meshworks Live Subagent Workflow.

Executes end-to-end task execution with model tiering, skill ingestion,
knowledge graph slicing, and automated golf-score verification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from meshworks.cast import cast_task
from meshworks.golf import score_golf
from meshworks.graph import KnowledgeGraph
from meshworks.graph_slicer import get_node_slice
from meshworks.triage import resolve_incident_triage


def extract_clean_yaml_block(text: str) -> str:
    """Extract the clean YAML component block from raw LLM output."""
    if not text:
        return ""
    match = re.search(r"```(?:ya?ml)?\s*\n(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def run_workflow(
    task: str,
    candidate_output: Optional[str] = None,
    brain_manifest_path: Optional[Path] = None,
    skills_mode: str = "central_brain",
    target: Optional[str] = None,
    predumped_bundle_dir: Optional[Path] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run a meshworks agent workflow for a given task."""
    mode_norm = str(skills_mode or "central_brain").strip().lower()
    if mode_norm in {"predumped", "predumped_standalone"}:
        resolved_target = (target or "cluster-default").strip()
        clearance_rank = kwargs.get("clearance_rank")
        clearance_compartments = kwargs.get("clearance_compartments")
        raw_cls_rank = kwargs.get("classification_rank", 0)
        task_cls_rank = 0 if raw_cls_rank is None else raw_cls_rank
        triage = resolve_incident_triage(
            task,
            skills_mode="predumped",
            predumped_bundle_dir=predumped_bundle_dir,
            clearance_rank=0 if clearance_rank is None else clearance_rank,
            clearance_compartments=() if clearance_compartments is None else clearance_compartments,
        )
        # If caller supplied clearance overrides, re-evaluate decision tree under those bounds instead of pinning pre-triage pack.
        clearance_overridden = clearance_rank is not None or clearance_compartments is not None
        cast = cast_task(
            target=resolved_target,
            skill_id=None if triage.get("context_pack_id") else triage.get("matched_skill_id"),
            query=task,
            bundle_dir=predumped_bundle_dir,
            model_name=kwargs.get("model_name"),
            model_tier=kwargs.get("model_tier"),
            provider=kwargs.get("provider"),
            models_config_path=kwargs.get("models_config_path"),
            service_cutoff=bool(kwargs.get("service_cutoff", False)),
            quota_exhausted=bool(kwargs.get("quota_exhausted", False)),
            unavailable_providers=kwargs.get("unavailable_providers"),
            unavailable_tiers=kwargs.get("unavailable_tiers"),
            allow_builtin_fallback=True,
            signals=kwargs.get("signals"),
            agent_id=kwargs.get("agent_id"),
            context_pack_id=kwargs.get("context_pack_id") or (None if clearance_overridden else triage.get("context_pack_id")),
            observed=kwargs.get("observed"),
            parameters=kwargs.get("parameters"),
            classification_rank=task_cls_rank,
            compartments=kwargs.get("compartments"),
            clearance_rank=clearance_rank,
            clearance_compartments=clearance_compartments,
            allowed_providers=kwargs.get("allowed_providers"),
            env_zone=kwargs.get("env_zone"),
        )
        summary_text = candidate_output or cast["summary"]
        golf = score_golf(summary_text)
        return {
            "task": task,
            "target": resolved_target,
            "status": "completed",
            "skills_mode": "predumped_standalone",
            "brain_checks_performed": 0,
            "model_tier": cast["model_tier"],
            "provider": cast["provider"],
            "model_name": cast["model_name"],
            "context_pack_id": cast.get("context_pack_id"),
            "agent_id": cast.get("agent_id"),
            "decision_trace": cast.get("decision_trace", []),
            "triage": triage,
            "cast": cast,
            "knowledge_graph_skills_loaded": 0,
            "graph_slice": cast["kg_slice"],
            "golf_score": golf,
            "result": {
                "summary": summary_text,
                "commands": cast["bound_commands"],
            },
        }

    clearance_rank = kwargs.get("clearance_rank")
    clearance_compartments = kwargs.get("clearance_compartments")
    triage = resolve_incident_triage(
        task,
        brain_manifest_path=brain_manifest_path,
        clearance_rank=0 if clearance_rank is None else clearance_rank,
        clearance_compartments=() if clearance_compartments is None else clearance_compartments,
    )

    kg = KnowledgeGraph()
    loaded_skills = kg.load_from_brain_manifest(brain_manifest_path)
    if brain_manifest_path is None:
        kg.load_watch_state()
    target_node = (
        f"skill:{triage['matched_skill_id']}"
        if triage.get("matched_skill_id") and f"skill:{triage['matched_skill_id']}" in kg.nodes
        else "system:brain"
    )
    graph_slice = get_node_slice(
        target_node,
        kg.to_dict(),
        clearance_rank=clearance_rank,
        clearance_compartments=clearance_compartments,
    )

    model_tier = "deterministic_local" if triage["status"] == "resolved" else "frontier_escalation"
    summary_text = candidate_output or (
        f"Matched playbook {triage['playbook']} (tier={triage.get('brain_skill_tier') or 'builtin'})."
    )
    golf = score_golf(summary_text)

    return {
        "task": task,
        "status": "completed",
        "model_tier": model_tier,
        "triage": triage,
        "knowledge_graph_skills_loaded": loaded_skills,
        "graph_slice": graph_slice,
        "golf_score": golf,
        "result": {
            "summary": summary_text,
            "commands": triage.get("commands", []),
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Meshworks agent workflow runner")
    parser.add_argument("--task", required=True, help="Task description to run")
    parser.add_argument("--output-text", default=None, help="Optional response text to golf-score")
    parser.add_argument(
        "--skills-mode",
        default="central_brain",
        choices=["central_brain", "predumped"],
        help="Skill context source: central_brain (default) or predumped offline bundle",
    )
    parser.add_argument("--target", default=None, help="Target identifier for predumped cast workflows")
    parser.add_argument("--predumped-dir", type=Path, default=None, help="Override path to predumped_bundle directory")
    args = parser.parse_args(argv)
    print(
        json.dumps(
            run_workflow(
                args.task,
                candidate_output=args.output_text,
                skills_mode=args.skills_mode,
                target=args.target,
                predumped_bundle_dir=args.predumped_dir,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
