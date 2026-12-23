# SPDX-License-Identifier: Apache-2.0
"""Pre-dumped standalone skill bundle manifest listing and symlink-safe context anchor selection."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
import re
from typing import Any, Dict, Mapping, Optional

from meshworks.decision_tree import load_predumped_decision_tree
from meshworks.models import list_cast_model_profiles, resolve_predumped_bundle_path
from meshworks.security import (
    MAX_BUNDLE_JSON_BYTES,
    read_bounded_json_file,
    resolve_within_bundle,
)
from meshworks.skillspector_gate import (
    ADVISORY_BOUNDARY_NOTICE,
    DEFAULT_MAX_RISK_SCORE,
    SKILLSPECTOR_VERIFICATION_SCHEMA,
    verify_bundle_skillspector_receipt,
)


BUILTIN_FALLBACK_ANCHOR: Dict[str, Any] = {
    "schema_version": "brain-context-anchor/v1",
    "skills_mode": "predumped_standalone",
    "runtime_brain_checks_required": 0,
    "skill_id": "deploy-k8s",
    "name": "Deploy to K8s (Builtin Fallback)",
    "source_tier": "builtin",
    "version": "1.0.0",
    "category": "platform",
    "description": "Default standalone Kubernetes rollout verification harness.",
    "keywords": ["deploy", "k8s", "kubernetes", "deployment", "pod", "rollout"],
    "target_placeholder": "{target}",
    "default_playbook": "k8s-deploy-rollout",
    "subgraph_slice": {"nodes": {}, "edges": []},
    "jev_anchors": [],
    "command_templates": [
        "kubectl rollout status {target} --timeout=60s",
        "kubectl get pods -l app={target} -o wide",
    ],
    "verification_checks": [
        "Verify target pods report Ready=True and zero CrashLoopBackOff restarts.",
        "Verify rollout status exits cleanly without timeout.",
    ],
    "stop_conditions": [
        "Never query Central Brain at runtime in predumped standalone mode.",
        "Escalate to human operator if CrashLoopBackOff persists after 1 retry.",
    ],
}


def resolve_predumped_bundle_dir(
    bundle_dir: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Path:
    """Resolve standalone pre-dumped bundle directory without importing Brain modules."""
    return resolve_predumped_bundle_path(bundle_dir=bundle_dir, environ=environ)


def _read_json(path: Path) -> Dict[str, Any]:
    data = read_bounded_json_file(path, max_bytes=MAX_BUNDLE_JSON_BYTES)
    return data if isinstance(data, dict) else {}


def list_predumped_harnesses(bundle_dir: Optional[Path] = None) -> Dict[str, Any]:
    """List pre-dumped standalone skills available in ``bundle-manifest.json``."""
    root = resolve_predumped_bundle_dir(bundle_dir)
    manifest_path = root / "bundle-manifest.json"
    if manifest_path.is_symlink() or manifest_path.exists():
        manifest_path = resolve_within_bundle(root, manifest_path)
    tree_doc = load_predumped_decision_tree(root)
    if not manifest_path.is_file():
        return {
            "available": tree_doc is not None,
            "skills_mode": "predumped_standalone",
            "brain_checks_performed": 0,
            "bundle_dir": str(root),
            "project_id": None,
            "scopes_loaded": [],
            "scope_counts": {},
            "winning_tier_counts": {},
            "overridden_skills": [],
            "skill_count": 0,
            "skills": [],
            "decision_tree_available": tree_doc is not None,
            "context_pack_count": len((tree_doc or {}).get("context_packs") or {}),
            "agent_count": len((tree_doc or {}).get("agents") or {}),
            "context_packs": sorted(((tree_doc or {}).get("context_packs") or {}).keys()),
        }
    manifest = _read_json(manifest_path)
    skills = manifest.get("skills") if isinstance(manifest.get("skills"), list) else []
    model_listing = list_cast_model_profiles(bundle_dir=root)
    try:
        sp_status = verify_bundle_skillspector_receipt(root, manifest=manifest, require_receipt=False)
    except ValueError as exc:
        sp_status = {
            "schema_version": SKILLSPECTOR_VERIFICATION_SCHEMA,
            "scanner": "nvidia-skillspector",
            "status": "blocked_invalid_receipt",
            "allowed": False,
            "local_only_verified": False,
            "mls_egress_clamped": False,
            "guarantees_zero_exfiltration": False,
            "advisory_defense_in_depth_only": True,
            "advisory_notice": ADVISORY_BOUNDARY_NOTICE,
            "max_score_observed": None,
            "max_risk_score": DEFAULT_MAX_RISK_SCORE,
            "skills_verified": [],
            "digest_verified": False,
            "blocking_reasons": [str(exc)],
            "warnings": [],
            "receipt_source": "error",
        }
    return {
        "available": True,
        "schema_version": str(manifest.get("schema_version") or "brain-predumped-bundle/v1"),
        "skills_mode": "predumped_standalone",
        "brain_checks_performed": 0,
        "bundle_dir": str(root),
        "project_id": manifest.get("project_id"),
        "scopes_loaded": list(manifest.get("scopes_loaded") or []),
        "scope_counts": dict(manifest.get("scope_counts") or {}),
        "winning_tier_counts": dict(manifest.get("winning_tier_counts") or {}),
        "overridden_skills": list(manifest.get("overridden_skills") or []),
        "graph_revision": str(manifest.get("graph_revision") or ""),
        "bundle_sha256": str(manifest.get("bundle_sha256") or ""),
        "skill_count": len(skills),
        "decision_tree_available": tree_doc is not None,
        "context_pack_count": len((tree_doc or {}).get("context_packs") or {}),
        "agent_count": len((tree_doc or {}).get("agents") or {}),
        "context_packs": sorted(((tree_doc or {}).get("context_packs") or {}).keys()),
        "default_cast_tier": model_listing["default_tier"],
        "available_cast_tiers": [tier["tier_id"] for tier in model_listing["tiers"]],
        "skillspector_verification": sp_status,
        "skills": [
            {
                "id": item.get("id"),
                "name": item.get("name"),
                "source_tier": item.get("source_tier"),
                "version": item.get("version"),
                "default_playbook": item.get("default_playbook"),
                "keywords": item.get("keywords", []),
                "estimated_anchor_tokens": item.get("estimated_anchor_tokens"),
            }
            for item in skills
            if isinstance(item, dict)
        ],
    }


def select_predumped_anchor(
    query_or_skill: str = "",
    bundle_dir: Optional[Path] = None,
    skill_id: Optional[str] = None,
    allow_builtin_fallback: bool = True,
) -> Dict[str, Any]:
    """Select an offline ``context_anchor.json`` record without contacting Central Brain."""
    root = resolve_predumped_bundle_dir(bundle_dir)
    manifest_path = root / "bundle-manifest.json"
    if manifest_path.is_symlink() or manifest_path.exists():
        manifest_path = resolve_within_bundle(root, manifest_path)
    if not manifest_path.is_file():
        if allow_builtin_fallback:
            return dict(BUILTIN_FALLBACK_ANCHOR)
        raise FileNotFoundError(f"Pre-dumped bundle manifest not found: {manifest_path}")

    manifest = _read_json(manifest_path)
    skills = [s for s in (manifest.get("skills") or []) if isinstance(s, dict)]
    if not skills:
        if allow_builtin_fallback:
            return dict(BUILTIN_FALLBACK_ANCHOR)
        raise ValueError(f"Pre-dumped bundle at {root} contains zero skills.")

    chosen: Optional[Dict[str, Any]] = None
    explicit_id = (skill_id or "").strip()
    if explicit_id:
        for entry in skills:
            if str(entry.get("id") or "") == explicit_id:
                chosen = entry
                break

    if chosen is None:
        query_low = (query_or_skill or explicit_id or "").lower()
        q_tokens = set(re.findall(r"[a-z0-9]+", query_low))
        best_score = -1
        for entry in skills:
            sid = str(entry.get("id") or "").lower()
            kw_set = {str(k).lower() for k in (entry.get("keywords") or [])}
            kw_parts = set(re.findall(r"[a-z0-9]+", " ".join(kw_set) + f" {sid}"))
            overlap = len(q_tokens & kw_parts)
            # Boost exact skill ID substrings or k8s deploy prefix hints.
            if sid and (sid in query_low or (sid == "deploy-k8s" and "deploy" in q_tokens)):
                overlap += 3
            if overlap > best_score:
                best_score = overlap
                chosen = entry
        if best_score <= 0:
            deploy_entry = next((s for s in skills if s.get("id") == "deploy-k8s"), None)
            chosen = deploy_entry or skills[0]

    rel_path = str(chosen.get("context_anchor_path") or "").strip()
    # Reject empty, control/NUL, absolute, drive/ADS colon, backslash, traversal, or non-JSON anchor paths.
    if (
        not rel_path
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in rel_path)
        or rel_path.startswith(("/", "\\"))
        or "\\" in rel_path
        or ":" in rel_path
        or Path(rel_path).is_absolute()
        or ".." in Path(rel_path).parts
        or ".." in PurePosixPath(rel_path).parts
        or PurePosixPath(rel_path).suffix.lower() != ".json"
    ):
        raise ValueError(f"Unsafe context_anchor_path '{rel_path}' outside bundle root '{root}'")
    anchor_path = resolve_within_bundle(root, root / rel_path)
    if anchor_path.suffix.lower() != ".json":
        raise ValueError(f"Untrusted non-JSON context_anchor_path '{rel_path}'")
    if not anchor_path.is_file():
        if allow_builtin_fallback:
            return dict(BUILTIN_FALLBACK_ANCHOR)
        raise FileNotFoundError(f"Pre-dumped context anchor missing: {anchor_path}")

    anchor = _read_json(anchor_path)
    anchor.setdefault("skill_id", str(chosen.get("id") or "deploy-k8s"))
    anchor.setdefault("source_tier", str(chosen.get("source_tier") or "company"))
    anchor.setdefault("version", str(chosen.get("version") or "1.0.0"))
    return anchor
