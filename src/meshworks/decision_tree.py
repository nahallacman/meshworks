# SPDX-License-Identifier: Apache-2.0
"""Deterministic offline KG decision-tree loader, parameter binder, option ranker, and MLS router."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from meshworks.security import (
    MAX_BUNDLE_JSON_BYTES,
    dominates_classification,
    extract_classification_doc,
    is_safe_identifier,
    make_redacted_pruned_entry,
    read_bounded_json_file,
    resolve_within_bundle,
)


_DECISION_TREE_FILENAME = "decision-tree.json"


def _tokenize_text(text: str) -> set[str]:
    """Extract lowercase words, numeric codes, hyphenated tokens, and slash components."""
    raw = str(text or "").lower()
    tokens: set[str] = set()
    for match in re.findall(r"[a-z0-9][a-z0-9._:/-]{0,63}", raw):
        tokens.add(match)
        if "-" in match:
            tokens.add(match.replace("-", ""))
        for part in re.split(r"[-_./:]+", match):
            if part:
                tokens.add(part)
    return tokens


def load_predumped_decision_tree(bundle_dir: Path) -> Optional[Dict[str, Any]]:
    """Load validated ``decision-tree.json`` from ``bundle_dir``, or return None if absent."""
    tree_path = bundle_dir / _DECISION_TREE_FILENAME
    if not tree_path.exists() and not tree_path.is_symlink():
        return None
    safe_path = resolve_within_bundle(bundle_dir, tree_path)
    if not safe_path.is_file():
        return None
    doc = read_bounded_json_file(safe_path, max_bytes=MAX_BUNDLE_JSON_BYTES)
    if not isinstance(doc, dict) or not isinstance(doc.get("decision_nodes"), dict):
        raise ValueError(f"Invalid decision-tree manifest in '{safe_path}'")
    return doc


def _filter_kg_neighbors(
    raw_neighbors: Any,
    clearance_rank: Optional[int],
    clearance_compartments: Optional[Iterable[str]],
) -> List[Dict[str, Any]]:
    """Return deep-copied KG neighbors whose classification is dominated by caller clearance."""
    if not isinstance(raw_neighbors, list):
        return []
    filtered: List[Dict[str, Any]] = []
    for item in raw_neighbors:
        if not isinstance(item, dict):
            continue
        ok, _ = dominates_classification(
            extract_classification_doc(item),
            clearance_rank,
            clearance_compartments,
        )
        if ok:
            filtered.append(deepcopy(item))
    return filtered


def _predicate_matches(
    pred: Dict[str, Any],
    tokens: set[str],
    target_low: str,
    signals: Dict[str, str],
) -> bool:
    """Evaluate a single decision predicate (AND across all non-empty condition keys)."""
    has_condition = False

    ctx_eq = pred.get("context_equals")
    if isinstance(ctx_eq, dict) and ctx_eq:
        has_condition = True
        for key, expected in ctx_eq.items():
            actual = signals.get(str(key).strip().lower(), "")
            if isinstance(expected, list):
                allowed = {str(v).strip().lower() for v in expected if str(v).strip()}
                if actual not in allowed:
                    return False
            elif actual != str(expected or "").strip().lower():
                return False

    prefixes = pred.get("target_prefixes")
    if isinstance(prefixes, list) and prefixes:
        has_condition = True
        clean_prefixes = [str(p).strip().lower() for p in prefixes if str(p).strip()]
        if not clean_prefixes or not any(target_low.startswith(p) for p in clean_prefixes):
            return False

    all_toks = pred.get("match_all_tokens")
    if isinstance(all_toks, list) and all_toks:
        has_condition = True
        for item in all_toks:
            tok = str(item or "").strip().lower()
            # Match either hyphenated or de-hyphenated token forms for resilient predicate evaluation.
            if tok and tok not in tokens and tok.replace("-", "") not in tokens:
                return False

    any_toks = pred.get("match_any_tokens")
    if isinstance(any_toks, list) and any_toks:
        has_condition = True
        matched_any = False
        for item in any_toks:
            tok = str(item or "").strip().lower()
            # Succeed on the first matching hyphenated or de-hyphenated keyword variant.
            if tok and (tok in tokens or tok.replace("-", "") in tokens):
                matched_any = True
                break
        if not matched_any:
            return False

    return has_condition


def extract_task_parameters(
    task_query: str,
    target: str = "",
    explicit_params: Optional[Dict[str, str]] = None,
    defaults: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Extract safe parameter bindings for commands and option templates."""
    base_defaults = defaults if isinstance(defaults, dict) else {}
    safe_fallbacks = {
        "target": "cluster-default",
        "namespace": "default",
        "branch": "main",
        "test_target": "tests",
    }
    params: Dict[str, str] = {}
    for key, fallback_val in safe_fallbacks.items():
        cand_default = str(base_defaults.get(key) or "").strip()
        params[key] = cand_default if is_safe_identifier(cand_default) else fallback_val

    raw_text = str(task_query or "")
    ns_match = re.search(
        r"(?:--namespace|-n|namespace[=:\s]+)\s*([A-Za-z0-9._-]{1,64})",
        raw_text,
        flags=re.IGNORECASE,
    )
    if ns_match and is_safe_identifier(ns_match.group(1)):
        params["namespace"] = ns_match.group(1)

    br_match = re.search(r"(?:branch\s+|origin/)([A-Za-z0-9._/-]{1,80})", raw_text, flags=re.IGNORECASE)
    if br_match and is_safe_identifier(br_match.group(1)):
        params["branch"] = br_match.group(1)

    test_match = re.search(r"\b(tests/[A-Za-z0-9_.-]+|test_[A-Za-z0-9_.-]+)\b", raw_text)
    if test_match and is_safe_identifier(test_match.group(1)):
        params["test_target"] = test_match.group(1)

    explicit_target = str(target or "").strip()
    if explicit_target:
        if not is_safe_identifier(explicit_target):
            raise ValueError(
                f"Invalid cast target '{explicit_target}': expected 1..128 safe characters starting with [A-Za-z0-9] and containing no '..'."
            )
        params["target"] = explicit_target
    else:
        tgt_match = re.search(
            r"\b((?:deploy|deployment|pod|svc|ing|ingress|container|mr|pr)/[A-Za-z0-9._-]+)\b",
            raw_text,
            flags=re.IGNORECASE,
        )
        if tgt_match and is_safe_identifier(tgt_match.group(1)):
            params["target"] = tgt_match.group(1)

    if isinstance(explicit_params, dict):
        for k, v in explicit_params.items():
            cleaned = str(v or "").strip()
            if not cleaned:
                continue
            if not is_safe_identifier(cleaned):
                raise ValueError(f"Invalid explicit parameter '{k}={cleaned}'")
            params[str(k)] = cleaned

    return params


def bind_template(text: str, params: Dict[str, str]) -> str:
    """Substitute ``{key}`` template placeholders with validated parameter values."""
    bound = str(text or "")
    for key, val in params.items():
        bound = bound.replace("{" + key + "}", val)
    return bound


def rank_diagnostic_options(
    options: List[Dict[str, Any]],
    task_query: str,
    signals: Optional[Dict[str, Any]] = None,
    observed: str = "",
) -> List[Dict[str, Any]]:
    """Order diagnostic options deterministically by symptom/query match score."""
    signal_words = " ".join(f"{k} {v}" for k, v in (signals or {}).items() if v is not None)
    haystack = f"{task_query or ''} {observed or ''} {signal_words}".lower()
    hay_tokens = _tokenize_text(haystack)

    scored: List[Tuple[int, int, Dict[str, Any]]] = []
    for idx, opt in enumerate(options or []):
        if not isinstance(opt, dict):
            continue
        oid = str(opt.get("option_id") or "").lower()
        score = 0
        # Award strong affinity when option_id matches verbatim or all significant parts match.
        if oid and (oid in haystack or all(part in hay_tokens for part in oid.split("_") if len(part) > 2)):
            score += 4
        for kw in opt.get("trigger_keywords") or []:
            kw_low = str(kw or "").strip().lower()
            if not kw_low:
                continue
            # Prefer exact token hits, allowing substring hits only for non-trivial keywords.
            if kw_low in hay_tokens or (len(kw_low) > 2 and kw_low in haystack):
                score += 2
        when_tokens = _tokenize_text(str(opt.get("when") or ""))
        score += sum(1 for tok in when_tokens if len(tok) > 3 and tok in hay_tokens)
        scored.append((score, idx, opt))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [deepcopy(item[2]) for item in scored]


def route_predumped_decision_tree(
    tree_doc: Dict[str, Any],
    task_query: str,
    target: str = "",
    signals: Optional[Dict[str, Any]] = None,
    clearance_rank: Optional[int] = None,
    clearance_compartments: Optional[Iterable[str]] = None,
    context_pack_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Route through ``decision-tree.json`` with fail-closed MLS branch pruning and anti-oracle redaction."""
    decision_nodes = tree_doc.get("decision_nodes") or {}
    context_packs = tree_doc.get("context_packs") or {}
    agents = tree_doc.get("agents") or {}

    if context_pack_id:
        if context_pack_id not in context_packs:
            raise KeyError(f"Context pack '{context_pack_id}' not found in predumped decision tree")
        pack = context_packs[context_pack_id]
        ok, _ = dominates_classification(
            extract_classification_doc(pack), clearance_rank, clearance_compartments
        )
        if not ok:
            raise PermissionError(
                "Decision tree MLS denied: caller clearance does not dominate requested context pack"
            )
        agent_id = str(pack.get("recommended_agent") or "agent:k8s-ops-responder")
        return {
            "context_pack_id": context_pack_id,
            "context_pack": deepcopy(pack),
            "agent_id": agent_id,
            "agent": deepcopy(agents.get(agent_id) or {}),
            "kg_neighbors": _filter_kg_neighbors(
                (tree_doc.get("kg_neighbors_by_pack") or {}).get(context_pack_id),
                clearance_rank,
                clearance_compartments,
            ),
            "decision_trace": [{"from": "explicit", "predicate_id": "explicit_pack", "to": context_pack_id}],
            "pruned_candidates": [],
        }

    cur = str(tree_doc.get("root_id") or "dtree:root")
    if cur not in decision_nodes:
        raise KeyError(f"Decision tree root '{cur}' missing in predumped decision tree")
    root_ok, _ = dominates_classification(
        extract_classification_doc(decision_nodes.get(cur)),
        clearance_rank,
        clearance_compartments,
    )
    if not root_ok:
        raise PermissionError(
            "Decision tree MLS denied: caller clearance does not dominate root node"
        )

    norm_signals = {str(k).strip().lower(): str(v).strip().lower() for k, v in (signals or {}).items() if v is not None}
    target_low = str(target or "").strip().lower()
    tokens = _tokenize_text(f"{task_query or ''} {target or ''}")

    trace: List[Dict[str, Any]] = []
    pruned: List[Dict[str, Any]] = []
    visited: set[str] = set()
    max_hops = max(8, len(decision_nodes) + 2)

    for _ in range(max_hops):
        if cur in context_packs:
            break
        if cur in visited:
            raise ValueError(f"Cycle detected in predumped decision tree at '{cur}'")
        visited.add(cur)

        dnode = decision_nodes.get(cur)
        if not isinstance(dnode, dict):
            raise KeyError(f"Decision node '{cur}' missing in predumped decision tree")

        chosen_next: Optional[str] = None
        chosen_pred = "default_next"
        for pred in dnode.get("predicates") or []:
            if not isinstance(pred, dict) or not _predicate_matches(pred, tokens, target_low, norm_signals):
                continue
            cand = str(pred.get("next_node") or "").strip()
            if not cand:
                continue
            target_obj = context_packs.get(cand) if cand in context_packs else decision_nodes.get(cand)
            if target_obj is None:
                pruned.append(make_redacted_pruned_entry(cur, "missing_from_slice"))
                continue
            ok, _ = dominates_classification(
                extract_classification_doc(target_obj), clearance_rank, clearance_compartments
            )
            if not ok:
                pruned.append(make_redacted_pruned_entry(cur, "mls_pruned"))
                continue
            chosen_next = cand
            chosen_pred = str(pred.get("id") or "predicate")
            break

        if chosen_next is None:
            chosen_next = str(dnode.get("default_next") or "").strip()
            default_obj = context_packs.get(chosen_next) if chosen_next in context_packs else decision_nodes.get(chosen_next)
            if default_obj is None:
                raise KeyError(f"Fallback node '{chosen_next}' from '{cur}' missing in decision tree")
            ok, _ = dominates_classification(
                extract_classification_doc(default_obj), clearance_rank, clearance_compartments
            )
            if not ok:
                raise PermissionError(
                    "Decision tree MLS denied: caller clearance does not dominate fallback node"
                )

        trace.append({"from": cur, "predicate_id": chosen_pred, "to": chosen_next})
        cur = chosen_next

    if cur not in context_packs:
        raise ValueError(f"Decision tree did not reach a context_pack leaf (stopped at '{cur}')")

    pack = context_packs[cur]
    agent_id = str(pack.get("recommended_agent") or "agent:k8s-ops-responder")
    return {
        "context_pack_id": cur,
        "context_pack": deepcopy(pack),
        "agent_id": agent_id,
        "agent": deepcopy(agents.get(agent_id) or {}),
        "kg_neighbors": _filter_kg_neighbors(
            (tree_doc.get("kg_neighbors_by_pack") or {}).get(cur),
            clearance_rank,
            clearance_compartments,
        ),
        "decision_trace": trace,
        "pruned_candidates": pruned,
    }
