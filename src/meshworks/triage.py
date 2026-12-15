# SPDX-License-Identifier: Apache-2.0
"""Meshworks Triage & Grounded Policy Router.

Translates natural language queries into verified playbooks and commands,
enriched dynamically from Brain's synced skills manifest or offline predumped bundles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shlex
from typing import Any, Dict, Iterable, List, Optional, Sequence

from meshworks.cast import resolve_predumped_bundle_dir, select_predumped_anchor
from meshworks.decision_tree import (
    load_predumped_decision_tree,
    route_predumped_decision_tree,
)
from meshworks.models import resolve_external_brain_data_dir
from meshworks.preflight import check_endpoint_reachability, parse_preflight_hosts
from meshworks.prompt_packer import build_tailored_cast_harness
from meshworks.security import (
    dominates_classification,
    extract_classification_doc,
    is_valid_host,
)


_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "that",
        "this",
        "skill",
        "skills",
        "when",
        "used",
        "using",
        "company",
        "group",
        "personal",
    }
)

_BUILTIN_PLAYBOOKS: List[Dict[str, Any]] = [
    {
        "playbook": "k8s-deploy-rollout",
        "skill_id": "deploy-k8s",
        "keywords": ["k8s", "kubernetes", "deploy", "deployment", "rollout", "pod", "kubectl"],
        "commands": [
            "kubectl get pods -A",
            "kubectl rollout status deployment/<app>",
        ],
        "summary": "Check pod health and Kubernetes deployment rollout status.",
    },
    {
        "playbook": "gitlab-mr-review",
        "skill_id": "review-mr",
        "keywords": ["mr", "merge", "request", "review", "pipeline", "diff", "gitlab"],
        "commands": [
            "git status --short --branch",
            "git diff",
        ],
        "summary": "Inspect merge request diff, test results, and approval readiness.",
    },
    {
        "playbook": "internal-cli-setup",
        "skill_id": "internal-cli",
        "keywords": ["cli", "internal-cli", "registry", "tooling", "install"],
        "commands": [
            "internal-cli --help",
        ],
        "summary": "Verify internal CLI installation and credentials.",
    },
    {
        "playbook": "brain-skill-sync-drift",
        "skill_id": "skill-sync",
        "keywords": ["skill", "skills", "sync", "drift", "manifest", "watcher", "precedence"],
        "commands": [
            "python -m brain_engine.cli skills sync",
            "python -m brain_engine.cli skills watch status",
        ],
        "summary": "Re-sync three-tier skills manifest and check upstream watcher status.",
    },
]


def _load_brain_manifest_skills(manifest_path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    path = manifest_path if manifest_path is not None else (resolve_external_brain_data_dir() / "skills-manifest.json")
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {
        str(item["id"]): item
        for item in (doc.get("skills") or [])
        if isinstance(item, dict) and item.get("id")
    }


def _score_playbook(query_low: str, tokens: set[str], keywords: List[str]) -> int:
    """Score bounded token and phrase matches without arbitrary substring false positives."""
    score = 0
    for kw in keywords:
        kw_norm = str(kw).strip().lower()
        if not kw_norm:
            continue
        if " " in kw_norm or "-" in kw_norm:
            # Match multi-word or hyphenated terms on whole-token boundaries only.
            if kw_norm in tokens or re.search(rf"(?<![a-z0-9]){re.escape(kw_norm)}(?![a-z0-9])", query_low):
                score += 2
        elif kw_norm in tokens:
            score += 2
    return score


def _build_dynamic_skill_playbooks(brain_skills: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Synthesize deterministic triage playbooks for synced Brain skills beyond the built-ins."""
    builtin_skill_ids = {pb["skill_id"] for pb in _BUILTIN_PLAYBOOKS}
    dynamic: List[Dict[str, Any]] = []
    for skill_id in sorted(brain_skills):
        if skill_id in builtin_skill_ids:
            continue
        item = brain_skills[skill_id]
        raw_parts = [
            skill_id.lower(),
            *re.split(r"[-_.\s]+", skill_id.lower()),
            *re.findall(r"[a-z0-9]{3,}", str(item.get("name") or "").lower()),
            *re.findall(r"[a-z0-9]{3,}", str(item.get("category") or "").lower()),
        ]
        keywords: List[str] = []
        seen_kw: set[str] = set()
        for part in raw_parts:
            # Exclude stopwords and short fragments while preserving unique skill identifiers.
            if not part or part in seen_kw or (part != skill_id.lower() and (len(part) < 3 or part in _STOPWORDS)):
                continue
            seen_kw.add(part)
            keywords.append(part)
        if not keywords:
            continue
        dynamic.append(
            {
                "playbook": f"skill-{skill_id}",
                "skill_id": skill_id,
                "keywords": keywords,
                "commands": ["python -m brain_engine.cli skills status"],
                "summary": str(item.get("description") or f"Synced Brain skill {skill_id}"),
            }
        )
    return dynamic


def _format_nc_probe_hint(host: Any, port: Any) -> Optional[str]:
    """Validate preflight host/port and render a safely shell-quoted ``nc -zv`` hint."""
    raw_host = str(host or "").strip().strip("[]").rstrip(".")
    if not is_valid_host(raw_host):
        return None
    try:
        port_num = int(port)
    except (TypeError, ValueError):
        return None
    if not (1 <= port_num <= 65535):
        return None
    target_arg = f"[{raw_host}]" if ":" in raw_host else raw_host
    return f"nc -zv {shlex.quote(target_arg)} {port_num}"


def resolve_incident_triage(
    query: str,
    min_score: int = 2,
    enable_live_probes: bool = True,
    execute: bool = False,
    brain_manifest_path: Optional[Path] = None,
    skills_mode: str = "central_brain",
    predumped_bundle_dir: Optional[Path] = None,
    preflight_hosts: Optional[Sequence[str] | str] = None,
    preflight_timeout_s: float = 0.5,
    clearance_rank: int = 0,
    clearance_compartments: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Resolve a natural language query against verified playbooks and Brain skills."""
    del execute
    preflight_report: Optional[Dict[str, Any]] = None
    if enable_live_probes:
        configured_targets = parse_preflight_hosts(hosts=preflight_hosts)
        if configured_targets:
            preflight_report = check_endpoint_reachability(
                hosts=[f"[{h}]:{p}" if ":" in h else f"{h}:{p}" for h, p in configured_targets],
                timeout_s=preflight_timeout_s,
            )
            if preflight_report["offline_detected"]:
                unreachable = [r for r in preflight_report["results"] if not r["reachable"]]
                failed_labels = ", ".join(
                    f"[{r['host']}]:{r['port']} ({r['reason']})" if ":" in r["host"] else f"{r['host']}:{r['port']} ({r['reason']})"
                    for r in unreachable
                )
                nc_hints = [
                    hint
                    for hint in (_format_nc_probe_hint(r.get("host"), r.get("port")) for r in unreachable[:3])
                    if hint is not None
                ]
                return {
                    "query": query,
                    "status": "deflected_network_preflight",
                    "deflected": True,
                    "ai_invoked": False,
                    "llm_tokens": 0,
                    "playbook": "client-network-dns-preflight",
                    "matched_skill_id": None,
                    "score": 100,
                    "commands": nc_hints,
                    "summary": (
                        f"Client network/DNS preflight failed for {failed_labels}; "
                        "verify local connectivity, split-DNS, or VPN tunnel before escalating."
                    ),
                    "network_preflight": preflight_report,
                    "brain_skill_enriched": False,
                    "live_probes_enabled": True,
                    "executed": False,
                }

    mode_norm = str(skills_mode or "central_brain").strip().lower()
    if mode_norm in {"predumped", "predumped_standalone"}:
        root = resolve_predumped_bundle_dir(predumped_bundle_dir)
        tree_doc = load_predumped_decision_tree(root)
        if tree_doc is not None:
            eff_rank = 0 if clearance_rank is None else clearance_rank
            eff_comps: Iterable[str] = () if clearance_compartments is None else clearance_compartments
            routed = route_predumped_decision_tree(
                tree_doc,
                task_query=query,
                clearance_rank=eff_rank,
                clearance_compartments=eff_comps,
            )
            default_target = routed["context_pack"].get("parameter_defaults", {}).get("target", "cluster-default")
            harness = build_tailored_cast_harness(routed, target=default_target, task_query=query, tree_doc=tree_doc)
            return {
                "query": query,
                "status": "resolved",
                "skills_mode": "predumped_standalone",
                "brain_checks_performed": 0,
                "playbook": harness["playbook"],
                "matched_skill_id": harness["skill_id"],
                "context_pack_id": harness["context_pack_id"],
                "agent_id": harness["agent_id"],
                "decision_trace": harness["decision_trace"],
                "score": 10,
                "commands": list(harness["bound_commands"]),
                "summary": str(routed["context_pack"].get("summary") or ""),
                "brain_skill_enriched": False,
                "brain_skill_tier": harness["source_tier"],
                "brain_skill_version": harness["skill_version"],
                "live_probes_enabled": False,
                "executed": False,
            }

        anchor = select_predumped_anchor(
            query,
            bundle_dir=predumped_bundle_dir,
            allow_builtin_fallback=True,
        )
        # Fail closed when caller clearance does not dominate the selected pre-dumped anchor.
        anchor_ok, _ = dominates_classification(
            extract_classification_doc(anchor),
            clearance_rank,
            clearance_compartments,
        )
        if not anchor_ok:
            raise PermissionError(
                "Triage MLS airlock denied: caller clearance does not dominate pre-dumped skill anchor"
            )
        return {
            "query": query,
            "status": "resolved",
            "skills_mode": "predumped_standalone",
            "brain_checks_performed": 0,
            "playbook": str(anchor.get("default_playbook") or f"skill-{anchor.get('skill_id', 'deploy-k8s')}"),
            "matched_skill_id": str(anchor.get("skill_id") or "deploy-k8s"),
            "score": 10,
            "commands": list(anchor.get("command_templates") or []),
            "summary": str(anchor.get("description") or ""),
            "brain_skill_enriched": False,
            "brain_skill_tier": str(anchor.get("source_tier") or "predumped"),
            "brain_skill_version": str(anchor.get("version") or "1.0.0"),
            "live_probes_enabled": False,
            "executed": False,
        }

    q_low = (query or "").lower()
    tokens = set(re.findall(r"[a-z0-9_-]+", q_low))
    raw_brain_skills = _load_brain_manifest_skills(brain_manifest_path)
    # Filter synced Brain skills via Bell-LaPadula dominance before dynamic playbook synthesis or metadata enrichment.
    brain_skills = {
        sid: item
        for sid, item in raw_brain_skills.items()
        if dominates_classification(
            extract_classification_doc(item),
            clearance_rank,
            clearance_compartments,
        )[0]
    }
    candidates = [*_BUILTIN_PLAYBOOKS, *_build_dynamic_skill_playbooks(brain_skills)]

    best_pb: Optional[Dict[str, Any]] = None
    best_score = 0
    for pb in candidates:
        score = _score_playbook(q_low, tokens, pb["keywords"])
        if score > best_score:
            best_score = score
            best_pb = pb

    if best_pb is None or best_score < min_score:
        return {
            "query": query,
            "status": "escalate_no_match",
            "playbook": "escalate-human",
            "matched_skill_id": None,
            "score": best_score,
            "commands": [],
            "summary": "No deterministic playbook met min_score; escalate or expand graph.",
            "brain_skill_enriched": False,
        }

    skill_id = best_pb["skill_id"]
    skill_meta = brain_skills.get(skill_id)
    out: Dict[str, Any] = {
        "query": query,
        "status": "resolved",
        "playbook": best_pb["playbook"],
        "matched_skill_id": skill_id,
        "score": best_score,
        "commands": list(best_pb["commands"]),
        "summary": best_pb["summary"],
        "brain_skill_enriched": skill_meta is not None,
        "brain_skill_tier": skill_meta.get("source") if skill_meta else None,
        "brain_skill_version": skill_meta.get("version") if skill_meta else None,
        "live_probes_enabled": bool(enable_live_probes),
        "executed": False,
    }
    if preflight_report is not None:
        out["network_preflight"] = preflight_report
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Meshworks deterministic incident triage router")
    parser.add_argument("--query", required=True, help="Natural language operational query")
    parser.add_argument("--min-score", type=int, default=2, help="Minimum match score (default: 2)")
    parser.add_argument(
        "--skills-mode",
        default="central_brain",
        choices=["central_brain", "predumped"],
        help="Skill context source: central_brain (default) or predumped offline bundle",
    )
    parser.add_argument("--predumped-dir", type=Path, default=None, help="Override path to predumped_bundle directory")
    parser.add_argument("--rank", type=int, default=0, help="Caller MLS clearance rank (default: 0 public)")
    parser.add_argument("--compartments", default="", help="Comma-separated caller MLS compartments")
    args = parser.parse_args(argv)
    cli_comps = tuple(c.strip() for c in str(args.compartments or "").split(",") if c.strip())
    print(
        json.dumps(
            resolve_incident_triage(
                args.query,
                min_score=args.min_score,
                skills_mode=args.skills_mode,
                predumped_bundle_dir=args.predumped_dir,
                clearance_rank=args.rank,
                clearance_compartments=cli_comps,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
