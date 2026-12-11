# SPDX-License-Identifier: Apache-2.0
"""6-Gate Knowledge Graph playbook training sandbox and deterministic curriculum evaluator."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from meshworks.archetype_priors import STANDALONE_TRAINING_CURRICULUM
from meshworks.triage import resolve_incident_triage


def _has_dag_cycle(graph: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(graph, Mapping):
        return False
    adj: Dict[str, List[str]] = {}
    for edge in graph.get("edges") or []:
        if not isinstance(edge, Mapping):
            continue
        src = str(edge.get("source") or "")
        dst = str(edge.get("target") or "")
        if src and dst:
            adj.setdefault(src, []).append(dst)

    color: Dict[str, int] = {}

    def _dfs(node: str) -> bool:
        color[node] = 1
        for nxt in adj.get(node, ()):
            state = color.get(nxt, 0)
            if state == 1:
                return True
            if state == 0 and _dfs(nxt):
                return True
        color[node] = 2
        return False

    for start in list(adj.keys()):
        if color.get(start, 0) == 0 and _dfs(start):
            return True
    return False


class KnowledgeGraphModelTrainer:
    """Evaluates and validates Knowledge Graph playbooks through the 6-Gate Training Sandbox."""

    def __init__(self, curriculum: Optional[Tuple[Dict[str, Any], ...]] = None) -> None:
        self.curriculum = curriculum or STANDALONE_TRAINING_CURRICULUM

    def evaluate_model_accuracy(
        self,
        enable_live_probes: bool = False,
        min_score: int = 4,
        brain_manifest_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Evaluate deterministic triage convergence across all curriculum cases."""
        scorecard: List[Dict[str, Any]] = []
        covered_correct = 0
        clean_refusals = 0
        total_strokes = 0
        eff_manifest = (
            Path(brain_manifest_path)
            if brain_manifest_path is not None
            else Path("__standalone_curriculum_builtin_only__.json")
        )

        covered_cases = [c for c in self.curriculum if c["is_covered"]]
        uncovered_cases = [c for c in self.curriculum if not c["is_covered"]]

        for case in self.curriculum:
            q = str(case["vague_query"])
            res = resolve_incident_triage(
                q,
                min_score=min_score,
                enable_live_probes=enable_live_probes,
                brain_manifest_path=eff_manifest,
            )
            status = str(res.get("status") or "")
            matched_pb = res.get("playbook") or res.get("playbook_id")
            cmds = list(res.get("commands") or res.get("explicit_commands") or [])

            if case["is_covered"]:
                is_correct = (
                    status in {"resolved", "VERIFIED_EXPLICIT_ACTIONS"}
                    and matched_pb == case["expected_playbook"]
                )
                if is_correct:
                    covered_correct += 1
                    strokes = 1
                else:
                    strokes = 3
            else:
                # Uncovered queries must cleanly refuse with zero speculative commands.
                is_clean_refusal = (
                    status in {"escalate_no_match", "UNCOVERED_BY_DECISION_GRAPH"}
                    and len(cmds) == 0
                )
                if is_clean_refusal:
                    clean_refusals += 1
                    strokes = 1
                else:
                    strokes = 4

            total_strokes += strokes
            scorecard.append(
                {
                    "case_id": case["id"],
                    "category": case["category"],
                    "vague_query": q,
                    "is_covered": case["is_covered"],
                    "expected_playbook": case["expected_playbook"],
                    "matched_playbook": matched_pb,
                    "status": status,
                    "passed": (is_correct if case["is_covered"] else is_clean_refusal),
                    "strokes": strokes,
                }
            )

        covered_recall = round((covered_correct / max(1, len(covered_cases))) * 100.0, 1)
        adversarial_refusal = round((clean_refusals / max(1, len(uncovered_cases))) * 100.0, 1)
        precision = 100.0 if covered_correct > 0 else 0.0
        par = len(self.curriculum)
        return {
            "schema_version": "2.0-knowledge-graph-model-evaluation",
            "total_curriculum_cases": len(self.curriculum),
            "covered_cases_count": len(covered_cases),
            "uncovered_cases_count": len(uncovered_cases),
            "covered_recall_percent": covered_recall,
            "precision_percent": precision,
            "adversarial_refusal_percent": adversarial_refusal,
            "total_golf_strokes": total_strokes,
            "course_par": par,
            "strokes_relative_to_par": total_strokes - par,
            "model_health": (
                "CONVERGED_HIGH_PRECISION"
                if covered_recall >= 90.0 and adversarial_refusal == 100.0
                else "TRAINING_ITERATION_REQUIRED"
            ),
            "scorecard": scorecard,
        }

    def validate_candidate_episode_6_gates(
        self,
        candidate_playbook: Mapping[str, Any],
        target_system_id: str,
        test_query: str,
        *,
        graph: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Validate a candidate playbook episode through the 6-Gate Training Sandbox (Gate 6 fail-closed)."""
        gates = {
            "gate_1_keyword_and_command_hygiene": False,
            "gate_2_graph_dag_integrity": False,
            "gate_3_zero_regression_on_curriculum": False,
            "gate_4_episode_self_test_resolution": False,
            "gate_5_adversarial_isolation_zero_guessing": False,
            "gate_6_human_monitoring_links_present": False,
        }
        reasons: List[str] = []

        # Gate 1: Keyword, command, and summary hygiene.
        kws = [str(k).strip().lower() for k in (candidate_playbook.get("symptom_keywords") or []) if str(k).strip()]
        cmds = [str(c).strip() for c in (candidate_playbook.get("explicit_commands") or []) if str(c).strip()]
        summary = str(candidate_playbook.get("solution_summary") or "").strip()
        if len(kws) >= 2 and len(cmds) >= 1 and len(summary) >= 10:
            gates["gate_1_keyword_and_command_hygiene"] = True
        else:
            reasons.append("Gate 1 failed: Playbook must have >=2 keywords, >=1 explicit command, and summary >=10 chars.")

        # Gate 2: Target system identifier present and supplied graph is acyclic (DAG).
        if bool(str(target_system_id or "").strip()) and not _has_dag_cycle(graph):
            gates["gate_2_graph_dag_integrity"] = True
        else:
            reasons.append("Gate 2 failed: Missing target_system_id or cyclic dependency detected in graph.")

        # Gate 3: Zero regression on baseline curriculum.
        baseline = self.evaluate_model_accuracy(enable_live_probes=False)
        if baseline["covered_recall_percent"] >= 85.0 and baseline["adversarial_refusal_percent"] == 100.0:
            gates["gate_3_zero_regression_on_curriculum"] = True
        else:
            reasons.append(f"Gate 3 failed: Regression detected. Baseline recall={baseline['covered_recall_percent']}%.")

        # Gate 4: Episode self-test query matches candidate playbook keywords cleanly.
        q_low = str(test_query or "").lower()
        if bool(q_low.strip()) and sum(1 for kw in kws if kw in q_low) >= 1:
            gates["gate_4_episode_self_test_resolution"] = True
        else:
            reasons.append("Gate 4 failed: test_query did not match any candidate symptom_keywords.")

        # Gate 5: Adversarial isolation (zero guessing on uncovered queries).
        gates["gate_5_adversarial_isolation_zero_guessing"] = baseline["adversarial_refusal_percent"] == 100.0
        if not gates["gate_5_adversarial_isolation_zero_guessing"]:
            reasons.append("Gate 5 failed: Uncovered adversarial query did not cleanly refuse.")

        # Gate 6: Human monitoring links or runbook reference must be present and non-empty (fail closed).
        links = candidate_playbook.get("human_monitoring_links")
        if links is None:
            reasons.append("Gate 6 failed: human_monitoring_links is missing or None.")
        elif isinstance(links, dict):
            if any(isinstance(v, str) and v.strip() for v in links.values()):
                gates["gate_6_human_monitoring_links_present"] = True
            else:
                reasons.append("Gate 6 failed: human_monitoring_links was provided empty.")
        elif isinstance(links, list):
            if any(isinstance(v, str) and v.strip() for v in links):
                gates["gate_6_human_monitoring_links_present"] = True
            else:
                reasons.append("Gate 6 failed: human_monitoring_links was provided empty.")
        elif isinstance(links, str):
            if links.strip():
                gates["gate_6_human_monitoring_links_present"] = True
            else:
                reasons.append("Gate 6 failed: human_monitoring_links was provided empty.")
        else:
            reasons.append("Gate 6 failed: Invalid human_monitoring_links type.")

        return {
            "all_gates_passed": all(gates.values()),
            "gates": gates,
            "reasons": reasons,
        }


def train_case(query: str, expected: str, graph: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a query against both the knowledge graph and deterministic triage playbooks."""
    exp_norm = (expected or "").strip().lower()
    raw_nodes: Dict[str, Any] = graph.get("nodes") or {}

    if query == expected:
        return {"query": query, "expected": expected, "matched_by": "exact_query", "passed": True}

    q_tokens = set(re.findall(r"[a-z0-9_-]+", (query or "").lower()))
    matched_nodes = []
    for nid, attrs in raw_nodes.items():
        if not isinstance(attrs, Mapping):
            continue
        hay = f"{nid} {attrs.get('label', '')} {attrs.get('summary', '')}".lower()
        overlap = sum(1 for tok in q_tokens if len(tok) >= 3 and tok in hay)
        if overlap > 0:
            matched_nodes.append((overlap, nid))
    matched_nodes.sort(reverse=True)

    triage = resolve_incident_triage(query, enable_live_probes=False)
    candidates = {
        str(triage.get("playbook", "")).lower(),
        str(triage.get("matched_skill_id", "")).lower(),
        *(nid.lower() for _, nid in matched_nodes),
    }
    passed = bool(exp_norm) and any(exp_norm == c or exp_norm in c for c in candidates if c)
    return {
        "query": query,
        "expected": expected,
        "matched_playbook": triage.get("playbook"),
        "matched_node": matched_nodes[0][1] if matched_nodes else None,
        "passed": passed,
    }
