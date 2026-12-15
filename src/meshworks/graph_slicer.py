# SPDX-License-Identifier: Apache-2.0
"""Granular subgraph slicing and compact brief builders for Meshworks and AI sessions."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set

from meshworks.security import dominates_classification, extract_classification_doc


def _is_dominated(
    item: Any,
    clearance_rank: Optional[int],
    clearance_compartments: Optional[Iterable[str]],
) -> bool:
    """Return True only when caller clearance dominates ``item``'s classification (fail-closed)."""
    doc = dict(item) if isinstance(item, Mapping) else item
    ok, _ = dominates_classification(
        extract_classification_doc(doc),
        clearance_rank,
        clearance_compartments,
    )
    return ok


def _normalize_nodes_map(raw_nodes: Any) -> Dict[str, Dict[str, Any]]:
    """Normalize dict-keyed or list-keyed graph nodes into an ``id -> node`` mapping."""
    if isinstance(raw_nodes, Mapping):
        return {
            str(nid): (dict(attrs) if isinstance(attrs, Mapping) else {"value": attrs})
            for nid, attrs in raw_nodes.items()
        }
    if isinstance(raw_nodes, list):
        out: Dict[str, Dict[str, Any]] = {}
        for item in raw_nodes:
            if isinstance(item, Mapping) and item.get("id"):
                out[str(item["id"])] = dict(item)
        return out
    return {}


def get_node_slice(
    node_id: str,
    graph: Mapping[str, Any],
    *,
    depth: int = 1,
    clearance_rank: Optional[int] = None,
    clearance_compartments: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Extract a bounded N-hop neighborhood subgraph centered on ``node_id`` (fail-closed MLS)."""
    nodes_map = _normalize_nodes_map(graph.get("nodes"))
    visible_nodes = {
        nid: attrs
        for nid, attrs in nodes_map.items()
        if _is_dominated(attrs, clearance_rank, clearance_compartments)
    }
    raw_edges: List[Dict[str, Any]] = [
        dict(e) for e in (graph.get("edges") or []) if isinstance(e, Mapping)
    ]
    hops = max(1, min(int(depth), 4))

    resolved_id = str(node_id or "").strip()
    if resolved_id not in nodes_map:
        for prefix in ("sys-", "pb-", "skill:"):
            candidate = f"{prefix}{resolved_id}"
            if candidate in nodes_map:
                resolved_id = candidate
                break

    if resolved_id not in visible_nodes:
        return {
            "node_id": node_id,
            "found": False,
            "depth": hops,
            "subgraph": {"nodes": {}, "edges": []},
        }

    # Retain only edges whose own classification and both endpoints are dominated by caller clearance.
    visible_edges = [
        edge
        for edge in raw_edges
        if _is_dominated(edge, clearance_rank, clearance_compartments)
        and str(edge.get("source") or "") in visible_nodes
        and str(edge.get("target") or "") in visible_nodes
    ]

    visited: Set[str] = {resolved_id}
    frontier: deque[tuple[str, int]] = deque([(resolved_id, 0)])
    selected_edges: List[Dict[str, Any]] = []
    seen_edge_keys: Set[tuple[str, str, str]] = set()

    while frontier:
        current, dist = frontier.popleft()
        if dist >= hops:
            continue
        for edge in visible_edges:
            src = str(edge.get("source") or "")
            dst = str(edge.get("target") or "")
            rel = str(edge.get("relation") or edge.get("type") or "")
            if src != current and dst != current:
                continue
            edge_key = (src, dst, rel)
            if edge_key not in seen_edge_keys:
                seen_edge_keys.add(edge_key)
                selected_edges.append(edge)
            other = dst if src == current else src
            if other and other not in visited:
                visited.add(other)
                frontier.append((other, dist + 1))

    sub_nodes = {nid: visible_nodes[nid] for nid in sorted(visited) if nid in visible_nodes}
    return {
        "node_id": resolved_id,
        "found": True,
        "depth": hops,
        "subgraph": {
            "nodes": sub_nodes,
            "edges": selected_edges,
        },
    }


def get_project_slice(
    project_query: str,
    catalog: Mapping[str, Any],
    *,
    clearance_rank: Optional[int] = None,
    clearance_compartments: Optional[Iterable[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Return a compact token-thrifty project slice filtered by MLS clearance (default public (0, ()))."""
    q_low = str(project_query or "").strip().lower()
    if not q_low:
        return None

    # Filter out non-dominated projects before matching so restricted projects never leak existence.
    projects = [
        p
        for p in (catalog.get("projects") or [])
        if isinstance(p, Mapping) and _is_dominated(p, clearance_rank, clearance_compartments)
    ]
    proj = next(
        (
            p
            for p in projects
            # Match exact project id, project name, or directory basename first.
            if q_low in {
                str(p.get("id") or "").lower(),
                str(p.get("name") or "").lower(),
                Path(str(p.get("path") or "")).name.lower(),
            }
        ),
        None,
    )
    if proj is None:
        proj = next(
            (
                p
                for p in projects
                if q_low in str(p.get("name") or "").lower()
                or q_low in str(p.get("id") or "").lower()
            ),
            None,
        )
    if proj is None:
        return None

    proj_name = str(proj.get("name") or "")
    proj_id = str(proj.get("id") or proj_name)
    match_keys = {proj_name.lower(), proj_id.lower()}

    tasks = [
        {
            "id": t.get("id"),
            "priority": t.get("priority", "P2"),
            "status": t.get("status"),
            "title": t.get("title", ""),
            "locked_scope": t.get("locked_scope", ""),
            "verification_cmd": t.get("verification_cmd", ""),
        }
        for t in (catalog.get("tasks") or [])
        # Include only tasks matching the project whose classification is dominated by caller clearance.
        if isinstance(t, Mapping)
        and str(t.get("project") or "").lower() in match_keys
        and _is_dominated(t, clearance_rank, clearance_compartments)
    ]
    mrs = [
        {
            "id": m.get("id"),
            "iid": m.get("iid"),
            "title": m.get("title", ""),
            "ci_status": m.get("ci_status"),
            "status": m.get("status"),
            "web_url": m.get("web_url"),
        }
        for m in (catalog.get("mrs") or [])
        # Include only merge requests matching the project whose classification is dominated by caller clearance.
        if isinstance(m, Mapping)
        and str(m.get("repo") or "").lower() in match_keys
        and _is_dominated(m, clearance_rank, clearance_compartments)
    ]
    return {
        "project": proj_name,
        "id": proj_id,
        "path": str(proj.get("path") or ""),
        "branch": str(proj.get("branch") or "unknown"),
        "tech_stack": list(proj.get("tech_stack") or []),
        "remote_url": str(proj.get("remote_url") or ""),
        "active_tasks": tasks,
        "active_mrs": mrs,
    }


def build_graph_brief(graph: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Emit a compact (<350 tokens) standalone Meshworks architectural map and graph stats."""
    nodes_map = _normalize_nodes_map(graph.get("nodes")) if isinstance(graph, Mapping) else {}
    edges_list = [e for e in (graph.get("edges") or []) if isinstance(e, Mapping)] if isinstance(graph, Mapping) else []
    kinds: Dict[str, int] = {}
    for attrs in nodes_map.values():
        kind = str(attrs.get("kind") or attrs.get("type") or "node")
        kinds[kind] = kinds.get(kind, 0) + 1

    return {
        "schema_version": "2.0-meshworks-graph-brief",
        "purpose": "Single-call compact context slice (<350 tokens) for AI sessions without reading full graph JSON.",
        "three_tool_suite": {
            "1_opscryer": "Spatial Operations Cockpit -> Read-only topology, 2D/2.5D maps, and telemetry HUD",
            "2_brain": "Central Brain -> Authoritative Knowledge Graph, MLS lattice, and skill governance",
            "3_meshworks": "Meshworks -> Standalone model-golf router, cast harness, and scoped execution",
        },
        "graph_summary": {
            "node_count": len(nodes_map),
            "edge_count": len(edges_list),
            "node_kinds": kinds,
        },
        "rapid_queries": [
            "python -m meshworks.triage --query '<incident>'",
            "python -m meshworks.cast --list-models",
            "python -m meshworks.golf --text '<candidate>'",
        ],
    }
