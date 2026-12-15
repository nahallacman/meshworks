# SPDX-License-Identifier: Apache-2.0
"""Token-budget-aware prompt packing for pre-dumped decision-tree packs and skill anchors."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

from meshworks.decision_tree import (
    bind_template,
    extract_task_parameters,
    rank_diagnostic_options,
)
from meshworks.security import sanitize_prompt_field, validate_cast_target


def _estimate_tokens(text: str) -> int:
    """Estimate UTF-8 byte-based token count (~4 bytes per token, floor 1 for non-empty text)."""
    raw = text.encode("utf-8")
    if not raw:
        return 0
    return max(1, (len(raw) + 3) // 4)


estimate_tokens = _estimate_tokens


def _observed_char_budget(budget: int) -> int:
    """Return the character cap for ``Observed ->`` scaled to ``budget`` above 400 tokens."""
    if budget <= 400:
        return 120
    return min(4000, max(120, int(budget * 2)))


def _bind_anchor_commands(templates: List[str], target: str) -> List[str]:
    bound: List[str] = []
    for raw in templates:
        cmd = str(raw or "").strip()
        if not cmd:
            continue
        bound.append(cmd.replace("{target}", target) if "{target}" in cmd else cmd)
    if not bound:
        bound.append(f"kubectl rollout status {target} --timeout=60s")
    return bound[:5]


def build_anchor_harness(
    anchor: Dict[str, Any],
    target: str,
    target_context: Optional[Dict[str, Any]] = None,
    max_prompt_tokens: int = 400,
    runner_tier: str = "small_local",
) -> Dict[str, Any]:
    """Bind a preloaded context anchor and target into a compact token-budgeted cast harness."""
    safe_target = validate_cast_target(target)
    budget = max(80, int(max_prompt_tokens))
    skill_id = sanitize_prompt_field(anchor.get("skill_id") or "deploy-k8s") or "deploy-k8s"
    source_tier = sanitize_prompt_field(anchor.get("source_tier") or "company") or "company"
    skill_version = sanitize_prompt_field(anchor.get("version") or "1.0.0") or "1.0.0"
    playbook = sanitize_prompt_field(anchor.get("default_playbook") or f"skill-{skill_id}") or f"skill-{skill_id}"

    templates = [sanitize_prompt_field(c) for c in (anchor.get("command_templates") or [])]
    bound_commands = _bind_anchor_commands(templates, safe_target)
    verification_checks = [sanitize_prompt_field(v) for v in (anchor.get("verification_checks") or []) if sanitize_prompt_field(v)][:3]
    stop_conditions = [sanitize_prompt_field(s) for s in (anchor.get("stop_conditions") or []) if sanitize_prompt_field(s)][:3]
    kg_slice = anchor.get("subgraph_slice") or anchor.get("kg_slice") or {"nodes": {}, "edges": []}
    jev_anchors = list(anchor.get("jev_anchors") or [])[:3]

    # Avoid colon/equals assignments next to sensitive words in prompt text.
    runner_label = sanitize_prompt_field(runner_tier or "small_local") or "small_local"
    system_prompt = (
        f"Standalone {runner_label} runner for skill {skill_id} ({source_tier} v{skill_version}). "
        f"Perform zero Brain checks at runtime. Run only preloaded commands for {safe_target} "
        f"and return factual observed output."
    )

    optional_lines: List[str] = []
    if target_context and target_context.get("label"):
        ctx_label = sanitize_prompt_field(target_context["label"], max_len=120)
        ctx_kind = sanitize_prompt_field(target_context.get("kind") or "resource", max_len=64) or "resource"
        ctx_health = sanitize_prompt_field(target_context.get("health") or "unknown", max_len=64) or "unknown"
        if ctx_label:
            optional_lines.append(f"Catalog Node -> {ctx_label} ({ctx_kind}, health={ctx_health})")
    if verification_checks:
        optional_lines.append(f"Verify -> {verification_checks[0]}")
    if jev_anchors:
        jev_id = sanitize_prompt_field(jev_anchors[0].get("id", ""), max_len=64)
        jev_summary = sanitize_prompt_field(jev_anchors[0].get("summary", ""), max_len=90)
        optional_lines.append(f"Prior Note -> {jev_id} {jev_summary}".strip())

    cmd_candidates = list(bound_commands[:3])
    user_prompt = ""
    # Trim optional lines and extra commands cleanly until total prompt fits budget.
    while True:
        core_lines = [
            f"Target -> {safe_target}",
            f"Playbook -> {playbook}",
            f"Commands -> {'; '.join(cmd_candidates)}",
            *optional_lines,
        ]
        user_prompt = "\n".join(core_lines)
        est_tokens = _estimate_tokens(f"{system_prompt}\n{user_prompt}")
        if est_tokens <= budget:
            break
        if optional_lines:
            optional_lines.pop()
            continue
        if len(cmd_candidates) > 1:
            cmd_candidates.pop()
            continue
        break

    est_tokens = _estimate_tokens(f"{system_prompt}\n{user_prompt}")
    return {
        "skill_id": skill_id,
        "source_tier": source_tier,
        "skill_version": skill_version,
        "playbook": playbook,
        "target": safe_target,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "estimated_prompt_tokens": est_tokens,
        "token_budget": budget,
        "within_token_budget": est_tokens <= budget,
        "bound_commands": bound_commands,
        "verification_checks": verification_checks,
        "stop_conditions": stop_conditions,
        "kg_slice": kg_slice,
        "jev_anchors": jev_anchors,
    }


def build_tailored_cast_harness(
    routed: Dict[str, Any],
    target: str,
    task_query: str = "",
    max_prompt_tokens: int = 400,
    runner_tier: str = "small_local",
    agent_id: Optional[str] = None,
    tree_doc: Optional[Dict[str, Any]] = None,
    signals: Optional[Dict[str, Any]] = None,
    explicit_params: Optional[Dict[str, str]] = None,
    observed: str = "",
) -> Dict[str, Any]:
    """Pack routed context pack into progressive Layer 0-3 prompt within ``max_prompt_tokens``."""
    pack_id = routed["context_pack_id"]
    pack = routed["context_pack"]
    eff_agent_id = str(agent_id or routed.get("agent_id") or "agent:k8s-ops-responder").strip()
    agents_map = (tree_doc or {}).get("agents") or {}
    agent = agents_map.get(eff_agent_id) or routed.get("agent") or {}

    budget = max(80, int(max_prompt_tokens))
    params = extract_task_parameters(
        task_query,
        target=target,
        explicit_params=explicit_params,
        defaults=pack.get("parameter_defaults"),
    )
    clean_observed = sanitize_prompt_field(observed)
    bound_commands = [sanitize_prompt_field(bind_template(c, params)) for c in (pack.get("parameterized_commands") or [])]
    ranked_raw = rank_diagnostic_options(
        list(pack.get("diagnostic_options") or []),
        task_query=task_query,
        signals=signals,
        observed=clean_observed,
    )
    bound_options: List[Dict[str, Any]] = []
    for opt in ranked_raw:
        item = deepcopy(opt)
        item["action_command"] = sanitize_prompt_field(bind_template(str(opt.get("action_command") or ""), params))
        item["when"] = sanitize_prompt_field(bind_template(str(opt.get("when") or ""), params))
        item["remediation"] = sanitize_prompt_field(bind_template(str(opt.get("remediation") or ""), params))
        bound_options.append(item)

    verify_gates = [sanitize_prompt_field(bind_template(v, params)) for v in (pack.get("verification_gates") or [])]
    stop_rules = [sanitize_prompt_field(bind_template(s, params)) for s in (pack.get("stop_and_escalate") or [])]
    facts = [sanitize_prompt_field(bind_template(f, params)) for f in (pack.get("decision_facts") or [])]
    contract = list(pack.get("output_contract") or ["status", "selected_option", "commands_run", "verified", "next_action"])
    neighbors = list(routed.get("kg_neighbors") or [])

    directive = sanitize_prompt_field(bind_template(str(pack.get("system_directive") or ""), params))
    persona = sanitize_prompt_field(agent.get("persona_directive") or "")
    contract_csv = ",".join(sanitize_prompt_field(c) for c in contract)
    tier_label = sanitize_prompt_field(runner_tier or "small_local") or "small_local"

    if budget >= 260 and persona:
        system_prompt = f"{eff_agent_id} ({tier_label}): {directive} {persona} Output JSON: {contract_csv}."
    elif budget >= 220:
        system_prompt = f"{eff_agent_id} ({tier_label}): {directive} Output JSON: {contract_csv}."
    else:
        system_prompt = f"{eff_agent_id}: {directive} JSON {contract_csv}."

    opt0: Optional[Dict[str, Any]] = bound_options[0] if bound_options else None
    core_lines: List[str] = [
        f"Target -> {params['target']} ns={params['namespace']}" if budget >= 220 else f"Target -> {params['target']}",
        f"Pack -> {pack_id} [{sanitize_prompt_field(pack.get('task_family', ''))}]" if budget >= 220 else f"Pack -> {pack_id}",
    ]
    if clean_observed:
        obs_cap = _observed_char_budget(budget)
        core_lines.append(f"Observed -> {clean_observed[:obs_cap]}")
    if opt0 is not None:
        opt0_id = str(opt0.get("option_id") or "option_1")
        # Compact Option[1] on tight <=200-token budgets so Option[2] also fits cleanly.
        opt0_line = (
            f"Option[1] -> {opt0_id}: {opt0['when']} => {opt0['action_command']}; fix {opt0['remediation']}"
            if budget >= 220
            else f"Option[1] -> {opt0_id}: {opt0['when'][:56]} => {opt0['action_command']}; fix {opt0['remediation'][:56]}"
        )
        core_lines.append(opt0_line)
    core_lines.append(f"Verify -> {verify_gates[0]}" if verify_gates else "Verify -> confirm command exit 0")

    if _estimate_tokens(f"{system_prompt}\n" + "\n".join(core_lines)) > budget:
        system_prompt = f"{eff_agent_id}: follow matching Option and Verify. JSON {contract_csv}."
    if _estimate_tokens(f"{system_prompt}\n" + "\n".join(core_lines)) > budget:
        core_lines[0] = f"Target -> {params['target']}"
        core_lines[1] = f"Pack -> {pack_id}"
        for idx, line in enumerate(core_lines):
            if opt0 is not None and line.startswith("Option[1] -> "):
                opt0_id = str(opt0.get("option_id") or "option_1")
                core_lines[idx] = f"Option[1] -> {opt0_id}: {opt0['action_command']} | {opt0['remediation'][:48]}"
            elif line.startswith("Verify -> "):
                core_lines[idx] = f"Verify -> {verify_gates[0][:64]}" if verify_gates else line
    # Enforce max_prompt_tokens strictly if a long Observed snippet still exceeds budget.
    if _estimate_tokens(f"{system_prompt}\n" + "\n".join(core_lines)) > budget:
        for idx, line in enumerate(core_lines):
            if not line.startswith("Observed -> "):
                continue
            obs_text = line[len("Observed -> ") :]
            while obs_text and _estimate_tokens(f"{system_prompt}\n" + "\n".join(core_lines)) > budget:
                step = max(16, len(obs_text) // 4)
                obs_text = obs_text[: max(0, len(obs_text) - step)]
                core_lines[idx] = f"Observed -> {obs_text}"
            if not obs_text and _estimate_tokens(f"{system_prompt}\n" + "\n".join(core_lines)) > budget:
                core_lines.pop(idx)
            break

    optional_entries: List[Tuple[str, str, Any]] = []
    if len(bound_options) > 1:
        opt1 = bound_options[1]
        full_opt1 = f"Option[2] -> {opt1['option_id']}: {opt1['when']} => {opt1['action_command']}; fix {opt1['remediation']}"
        compact_opt1 = f"Option[2] -> {opt1['option_id']}: {opt1['when'][:40]} => {opt1['action_command']}"
        # Use compact Option[2] on narrow <=200-token models so both top branches fit cleanly.
        opt1_line = (
            full_opt1
            if (_estimate_tokens(f"{system_prompt}\n" + "\n".join([*core_lines, full_opt1])) <= budget and budget >= 220)
            else compact_opt1
        )
        optional_entries.append(("option", opt1_line, opt1))
    if stop_rules:
        optional_entries.append(("stop", f"Stop -> {stop_rules[0]}", stop_rules[0]))
    if facts:
        optional_entries.append(("fact", f"Fact[1] -> {facts[0]}", facts[0]))
    if len(bound_options) > 2:
        opt2 = bound_options[2]
        optional_entries.append(
            ("option", f"Option[3] -> {opt2['option_id']}: {opt2['when']} => {opt2['action_command']}; fix {opt2['remediation']}", opt2)
        )
    if bound_commands:
        optional_entries.append(("commands", f"Commands -> {'; '.join(bound_commands[:3])}", bound_commands))
    if len(verify_gates) > 1:
        optional_entries.append(("verify", f"Verify[2] -> {verify_gates[1]}", verify_gates[1]))
    if len(stop_rules) > 1:
        optional_entries.append(("stop", f"Stop[2] -> {stop_rules[1]}", stop_rules[1]))
    if len(facts) > 1:
        optional_entries.append(("fact", f"Fact[2] -> {facts[1]}", facts[1]))
    if neighbors:
        n0 = neighbors[0]
        n0_id = sanitize_prompt_field(n0.get("id", ""), max_len=80)
        n0_rel = sanitize_prompt_field(n0.get("relation", "related"), max_len=48) or "related"
        n0_sum = sanitize_prompt_field(n0.get("summary") or "", max_len=90)
        optional_entries.append(("neighbor", f"KG -> {n0_id} ({n0_rel}): {n0_sum}", n0))
    for idx in range(3, len(bound_options)):
        optk = bound_options[idx]
        optional_entries.append(
            ("option", f"Option[{idx + 1}] -> {optk['option_id']}: {optk['when']} => {optk['action_command']}; fix {optk['remediation']}", optk)
        )
    for fidx in range(2, len(facts)):
        optional_entries.append(("fact", f"Fact[{fidx + 1}] -> {facts[fidx]}", facts[fidx]))
    for nidx in range(1, min(len(neighbors), 4)):
        nk = neighbors[nidx]
        nk_id = sanitize_prompt_field(nk.get("id", ""), max_len=80)
        nk_rel = sanitize_prompt_field(nk.get("relation", "related"), max_len=48) or "related"
        nk_sum = sanitize_prompt_field(nk.get("summary") or "", max_len=90)
        optional_entries.append(("neighbor", f"KG[{nidx + 1}] -> {nk_id} ({nk_rel}): {nk_sum}", nk))

    lines = list(core_lines)
    packed_options: List[Dict[str, Any]] = [opt0] if opt0 is not None else []
    packed_facts: List[str] = []
    packed_neighbors: List[Dict[str, Any]] = []

    for kind, cand_line, payload in optional_entries:
        if _estimate_tokens(f"{system_prompt}\n" + "\n".join([*lines, cand_line])) <= budget:
            lines.append(cand_line)
            if kind == "option":
                packed_options.append(payload)
            elif kind == "fact":
                packed_facts.append(payload)
            elif kind == "neighbor":
                packed_neighbors.append(payload)

    user_prompt = "\n".join(lines)
    est_tokens = _estimate_tokens(f"{system_prompt}\n{user_prompt}")
    skill_neighbors = [n["id"].split(":", 1)[1] for n in neighbors if str(n.get("id", "")).startswith("skill:")]
    return {
        "skill_id": skill_neighbors[0] if skill_neighbors else pack_id,
        "source_tier": str(pack.get("tier") or "company"),
        "skill_version": "1.0.0",
        "playbook": str(pack.get("task_family") or pack_id),
        "target": params["target"],
        "parameters": params,
        "context_pack_id": pack_id,
        "agent_id": eff_agent_id,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "estimated_prompt_tokens": est_tokens,
        "token_budget": budget,
        "within_token_budget": est_tokens <= budget,
        "bound_commands": bound_commands,
        "verification_checks": verify_gates,
        "stop_conditions": stop_rules,
        "decision_trace": routed.get("decision_trace") or [],
        "pruned_candidates": routed.get("pruned_candidates") or [],
        "ranked_options": bound_options,
        "packed_options": packed_options,
        "packed_facts": packed_facts,
        "kg_slice": {"nodes": {str(n["id"]): n for n in packed_neighbors if n.get("id")}, "edges": []},
        "jev_anchors": [],
        "output_contract": contract,
    }
