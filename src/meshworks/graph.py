# SPDX-License-Identifier: Apache-2.0
"""Standalone KnowledgeGraph exporter and adapter (zero sibling ``sys.path`` hacks)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from meshworks.graph_slicer import build_graph_brief, get_node_slice, get_project_slice
from meshworks.models import resolve_external_omnibus_data_dir


def _load_external_kg_backend() -> tuple[Optional[str], Any, Any]:
    """Resolve optional standalone KG backend preferring ``omnibus_engine``, then ``brain_engine``."""
    try:
        from omnibus_engine.kg.graph import (  # type: ignore[import-not-found]
            KnowledgeGraph as _OmnibusKnowledgeGraph,
            build_ecosystem_knowledge_graph as _omnibus_build_ecosystem_knowledge_graph,
        )

        # Guard against circular re-export when omnibus_engine.kg.graph delegates back to meshworks.graph.
        if (
            getattr(_OmnibusKnowledgeGraph, "__module__", "") not in {__name__, "meshworks.graph"}
            and getattr(_omnibus_build_ecosystem_knowledge_graph, "__module__", "") not in {__name__, "meshworks.graph"}
        ):
            return "omnibus_engine", _OmnibusKnowledgeGraph, _omnibus_build_ecosystem_knowledge_graph
    except ImportError:
        pass

    try:
        from brain_engine.knowledge_graph import (  # type: ignore[import-not-found]
            KnowledgeGraph as _BrainKnowledgeGraph,
            build_ecosystem_knowledge_graph as _brain_build_ecosystem_knowledge_graph,
        )

        # Guard against circular re-export when brain_engine delegates back to meshworks.graph.
        if (
            getattr(_BrainKnowledgeGraph, "__module__", "") not in {__name__, "meshworks.graph"}
            and getattr(_brain_build_ecosystem_knowledge_graph, "__module__", "") not in {__name__, "meshworks.graph"}
        ):
            return "brain_engine", _BrainKnowledgeGraph, _brain_build_ecosystem_knowledge_graph
    except ImportError:
        pass

    return None, None, None


_KG_BACKEND_NAME, _EXTERNAL_KG_CLASS, _external_build_ecosystem_knowledge_graph = _load_external_kg_backend()
_OMNIBUS_ENGINE_AVAILABLE = _KG_BACKEND_NAME == "omnibus_engine"
_BRAIN_ENGINE_AVAILABLE = _KG_BACKEND_NAME == "brain_engine"
_KG_BACKEND = _KG_BACKEND_NAME or "stdlib"

if _EXTERNAL_KG_CLASS is not None:
    KnowledgeGraph = _EXTERNAL_KG_CLASS
else:

    class KnowledgeGraph:  # type: ignore[no-redef]
        """Standalone pure-stdlib knowledge graph when neither ``omnibus_engine`` nor ``brain_engine`` provides one."""

        def __init__(self) -> None:
            self.nodes: Dict[str, Dict[str, Any]] = {}
            self.edges: List[Dict[str, str]] = []

        def add_node(self, node_id: str, **attrs: Any) -> None:
            self.nodes[node_id] = dict(attrs)

        def add_edge(self, source: str, target: str, relation: str) -> None:
            edge = {"source": source, "target": target, "relation": relation}
            if edge not in self.edges:
                self.edges.append(edge)

        def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
            return self.nodes.get(node_id)

        def neighbors(self, node_id: str) -> List[Dict[str, Any]]:
            results: List[Dict[str, Any]] = []
            for edge in self.edges:
                if edge["source"] == node_id:
                    results.append(
                        {
                            "direction": "outbound",
                            "relation": edge["relation"],
                            "node_id": edge["target"],
                            "attrs": self.nodes.get(edge["target"], {}),
                        }
                    )
                elif edge["target"] == node_id:
                    results.append(
                        {
                            "direction": "inbound",
                            "relation": edge["relation"],
                            "node_id": edge["source"],
                            "attrs": self.nodes.get(edge["source"], {}),
                        }
                    )
            return results

        def drilldown(self, node_id: str) -> Dict[str, Any]:
            node = self.nodes.get(node_id)
            adj = self.neighbors(node_id)
            return {
                "node_id": node_id,
                "found": node is not None,
                "node": node,
                "children": [n for n in adj if n["direction"] == "outbound"],
                "parents": [n for n in adj if n["direction"] == "inbound"],
            }

        def _ensure_tier_hierarchy(self) -> Dict[str, tuple[str, str]]:
            tiers = {
                "company": ("tier:company", "Company Tier (Priority 1)"),
                "group": ("tier:group", "Group Tier (Priority 2)"),
                "personal": ("tier:personal", "Personal Tier (Priority 3)"),
            }
            if "system:brain" not in self.nodes:
                self.add_node(
                    "system:brain",
                    label="Central Brain Skill Registry",
                    kind="system",
                    domain="company_org",
                    summary="Authoritative skill registry and manifest sync engine.",
                )
            for tier_key, (tier_id, label) in tiers.items():
                if tier_id not in self.nodes:
                    self.add_node(
                        tier_id,
                        label=label,
                        kind="tier",
                        domain="company_org",
                        tier=tier_key,
                        summary=f"Skill tier: {tier_key}",
                    )
                self.add_edge("system:brain", tier_id, "contains_tier")
            return tiers

        @staticmethod
        def _resolve_fallback_data_file(filename: str) -> Path:
            return resolve_external_omnibus_data_dir() / filename

        def load_from_omnibus_manifest(self, manifest_path: Optional[Path] = None) -> int:
            """Load skills from Omnibus's (or legacy Brain's) ``skills-manifest.json``."""
            candidate = manifest_path or self._resolve_fallback_data_file("skills-manifest.json")
            tiers = self._ensure_tier_hierarchy()
            loaded = 0
            if candidate.is_file():
                try:
                    doc = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    doc = {}
                for entry in doc.get("skills", []) or []:
                    if not isinstance(entry, dict):
                        continue
                    sid = str(entry.get("id") or entry.get("name") or "")
                    if not sid:
                        continue
                    source_tier = str(entry.get("source") or "company")
                    node_id = f"skill:{sid}"
                    self.add_node(
                        node_id,
                        label=str(entry.get("name") or sid),
                        kind="skill",
                        domain="processes_workflows",
                        source=source_tier,
                        version=str(entry.get("version") or "1.0.0"),
                        category=str(entry.get("category") or ""),
                        summary=str(entry.get("description") or ""),
                    )
                    parent_id = tiers.get(source_tier, tiers["company"])[0]
                    self.add_edge(parent_id, node_id, "owns_skill")
                    loaded += 1
            return loaded

        def load_from_brain_manifest(self, manifest_path: Optional[Path] = None) -> int:
            """Backward-compatible alias for :meth:`load_from_omnibus_manifest`."""
            return self.load_from_omnibus_manifest(manifest_path)

        def load_watch_state(
            self,
            watch_state_path: Optional[Path] = None,
            alerts_path: Optional[Path] = None,
        ) -> Dict[str, int]:
            state_candidate = watch_state_path or self._resolve_fallback_data_file("skill_watch_state.json")
            alerts_candidate = alerts_path or self._resolve_fallback_data_file("skill_watch_alerts.json")
            tiers = self._ensure_tier_hierarchy()
            state_doc: Dict[str, Any] = {}
            if state_candidate.is_file():
                try:
                    loaded_state = json.loads(state_candidate.read_text(encoding="utf-8"))
                    if isinstance(loaded_state, dict):
                        state_doc = loaded_state
                except (OSError, json.JSONDecodeError):
                    state_doc = {}
            alerts_doc: Dict[str, Any] = {}
            if alerts_candidate.is_file():
                try:
                    loaded_alerts = json.loads(alerts_candidate.read_text(encoding="utf-8"))
                    if isinstance(loaded_alerts, dict):
                        alerts_doc = loaded_alerts
                except (OSError, json.JSONDecodeError):
                    alerts_doc = {}

            watch_sources_loaded = 0
            for src_name, src_info in sorted((state_doc.get("sources") or {}).items()):
                if not isinstance(src_info, dict):
                    continue
                watch_id = f"watch:{src_name}"
                mode = str(src_info.get("mode") or "gitlab")
                last_sha = str(src_info.get("last_seen_sha") or "")
                last_checked = str(src_info.get("last_checked_at") or "")
                project_path = str(src_info.get("project_path") or src_name)
                self.add_node(
                    watch_id,
                    label=f"Watch Source: {src_name} [{mode}]",
                    kind="watch_source",
                    domain="company_org",
                    mode=mode,
                    project_path=project_path,
                    last_seen_sha=last_sha,
                    last_checked_at=last_checked,
                    summary=f"Watches {project_path} ({mode}); sha={last_sha[:8] or 'none'}",
                )
                self.add_edge("system:brain", watch_id, "tracks_source")
                if src_name in tiers:
                    tier_id = tiers[src_name][0]
                    self.add_edge(watch_id, tier_id, "watches_tier")
                    self.nodes[tier_id]["last_watch_sha"] = last_sha
                    if last_checked:
                        self.nodes[tier_id]["last_watch_checked_at"] = last_checked
                watch_sources_loaded += 1

            raw_alerts = alerts_doc.get("alerts") or []
            total_alerts = len(raw_alerts) if isinstance(raw_alerts, list) else 0
            watch_alerts_loaded = 0
            if isinstance(raw_alerts, list):
                for idx, alert in enumerate(raw_alerts):
                    if not isinstance(alert, dict):
                        continue
                    acknowledged = bool(alert.get("acknowledged"))
                    # Retain unacknowledged alerts and only the newest 5 acknowledged alerts.
                    if acknowledged and idx < total_alerts - 5:
                        continue
                    src_name = str(alert.get("source") or "company")
                    new_sha = str(alert.get("new_sha") or "")
                    short_sha = new_sha[:8] or "unknown"
                    alert_id = f"alert:{idx}:{src_name}:{short_sha}"
                    changed_skills = [str(s) for s in (alert.get("changed_skills") or []) if str(s)]
                    commit_msg = (
                        str(alert.get("commit_message") or "").splitlines()[0]
                        if alert.get("commit_message")
                        else ""
                    )
                    self.add_node(
                        alert_id,
                        label=f"Watch Alert [{src_name}] {short_sha}",
                        kind="watch_alert",
                        domain="processes_workflows",
                        source=src_name,
                        new_sha=new_sha,
                        old_sha=str(alert.get("old_sha") or ""),
                        commit_message=commit_msg,
                        detected_at=str(alert.get("detected_at") or ""),
                        acknowledged=acknowledged,
                        changed_skills=changed_skills,
                        summary=commit_msg or f"Skill update detected in {src_name} ({short_sha})",
                    )
                    watch_id = f"watch:{src_name}"
                    if watch_id not in self.nodes:
                        self.add_node(
                            watch_id,
                            label=f"Watch Source: {src_name}",
                            kind="watch_source",
                            domain="company_org",
                            summary=f"Watcher source {src_name}",
                        )
                        self.add_edge("system:brain", watch_id, "tracks_source")
                    self.add_edge(watch_id, alert_id, "emitted_alert")
                    for sid in changed_skills:
                        skill_node_id = f"skill:{sid}"
                        if skill_node_id in self.nodes:
                            self.add_edge(alert_id, skill_node_id, "updated_skill")
                            self.nodes[skill_node_id]["last_watch_sha"] = new_sha
                            self.nodes[skill_node_id]["pending_watch_alert"] = not acknowledged
                    watch_alerts_loaded += 1

            return {
                "watch_sources_loaded": watch_sources_loaded,
                "watch_alerts_loaded": watch_alerts_loaded,
            }

        def to_dict(self) -> Dict[str, Any]:
            return {"nodes": self.nodes, "edges": self.edges}


def build_ecosystem_knowledge_graph(
    manifest_path: Optional[Path] = None,
    watch_state_path: Optional[Path] = None,
    alerts_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble and fingerprint the live KnowledgeGraph (preferring ``omnibus_engine``, then ``brain_engine``)."""
    if _OMNIBUS_ENGINE_AVAILABLE or _BRAIN_ENGINE_AVAILABLE:
        return _external_build_ecosystem_knowledge_graph(
            manifest_path=manifest_path,
            watch_state_path=watch_state_path,
            alerts_path=alerts_path,
        )

    kg = KnowledgeGraph()
    skills_loaded = kg.load_from_omnibus_manifest(manifest_path)
    watch_counts = kg.load_watch_state(watch_state_path, alerts_path)
    canonical = json.dumps({"nodes": kg.nodes, "edges": kg.edges}, sort_keys=True).encode("utf-8")
    graph_revision = hashlib.sha256(canonical).hexdigest()[:12]
    return {
        "graph_revision": graph_revision,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "node_count": len(kg.nodes),
        "edge_count": len(kg.edges),
        "skills_loaded": skills_loaded,
        **watch_counts,
        "nodes": kg.nodes,
        "edges": kg.edges,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Meshworks live KnowledgeGraph exporter")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to omnibus/brain skills-manifest.json")
    parser.add_argument("--watch-state", type=Path, default=None, help="Path to omnibus/brain skill_watch_state.json")
    parser.add_argument("--alerts", type=Path, default=None, help="Path to omnibus/brain skill_watch_alerts.json")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output file path")
    parser.add_argument("--json", action="store_true", help="Emit formatted JSON to stdout (default)")
    args = parser.parse_args(argv)

    payload = build_ecosystem_knowledge_graph(
        manifest_path=args.manifest,
        watch_state_path=args.watch_state,
        alerts_path=args.alerts,
    )
    encoded = json.dumps(payload, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8", newline="\n")
    else:
        print(encoded, end="")
    return 0


__all__ = [
    "KnowledgeGraph",
    "build_ecosystem_knowledge_graph",
    "build_graph_brief",
    "get_node_slice",
    "get_project_slice",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
