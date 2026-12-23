# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib bidirectional fail-up / fail-closed escalation graph for Meshworks v2.

Evaluates CI/build/monitoring transition events deterministically first, walks up
compliant local tiers before touching external cloud escalation (explicit opt-in
only), fails closed to a human operator with redacted packets on air-gap, MLS,
secret, or exhausted-retry boundaries, and emits Mermaid/flight-recorder traces.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from meshworks.escalation_guards import (
    DEFAULT_FAIL_UP_CHAIN,
    DEFAULT_MAX_CLOUD_RANK,
    DEFAULT_MAX_LOG_CHARS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_RECONCILE_THRESHOLD,
    ESCALATION_GRAPH_SCHEMA,
    FLIGHT_RECORDER_EVENT_SCHEMA,
    TRANSITION_FAILURE_CLASS_CRITERIA,
    TRANSITION_NEXT_ACTION_CRITERIA,
    TRANSITION_URGENCY_CRITERIA,
    _TRANSIENT_INFRA_LOG_RE,
    build_escalation_packet,
    build_transition_questions,
    detect_security_or_policy_gate,
    evaluate_egress_guard,
    format_transition_input,
    normalize_transition_event,
    resolve_fail_up_tier,
)

__all__ = [
    "DEFAULT_FAIL_UP_CHAIN",
    "DEFAULT_MAX_CLOUD_RANK",
    "DEFAULT_MAX_LOG_CHARS",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_MIN_CONFIDENCE",
    "DEFAULT_RECONCILE_THRESHOLD",
    "ESCALATION_GRAPH_SCHEMA",
    "FLIGHT_RECORDER_EVENT_SCHEMA",
    "TRANSITION_FAILURE_CLASS_CRITERIA",
    "TRANSITION_NEXT_ACTION_CRITERIA",
    "TRANSITION_URGENCY_CRITERIA",
    "build_escalation_packet",
    "build_transition_questions",
    "detect_security_or_policy_gate",
    "evaluate_egress_guard",
    "evaluate_transition_graph",
    "export_flight_recorder_event",
    "export_mermaid_state_diagram",
    "format_transition_input",
    "main",
    "normalize_transition_event",
    "resolve_fail_up_tier",
]


def _read_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _trace(steps: List[Dict[str, Any]], node: str, outcome: str, detail: str = "") -> None:
    steps.append({"node": node, "outcome": outcome, "detail": detail})


def evaluate_transition_graph(
    event: Mapping[str, Any],
    *,
    env_zone: str = "airgapped",
    classification_rank: int = 0,
    max_cloud_rank: int = DEFAULT_MAX_CLOUD_RANK,
    allow_cloud_escalation: bool = False,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    reconcile_threshold: float = DEFAULT_RECONCILE_THRESHOLD,
    max_retries: Optional[int] = None,
    dry_run: bool = False,
    classifier_fn: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    classifier_is_cloud: bool = True,
    unavailable_tiers: Optional[Iterable[str]] = None,
    registry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the 7-node air-gap-first escalation graph and return transition decision + trace."""
    trace: List[Dict[str, Any]] = []
    normalized = normalize_transition_event(event, max_retries_override=max_retries)
    _trace(trace, "normalize_event", "ok", f"status={normalized['status']} tier={normalized['current_tier']}")

    input_text = format_transition_input(normalized)
    guard = evaluate_egress_guard(
        input_text,
        env_zone=env_zone,
        classification_rank=classification_rank,
        max_cloud_rank=max_cloud_rank,
        allow_cloud_escalation=allow_cloud_escalation,
    )
    cloud_allowed = bool(guard["cloud_allowed"])
    _trace(trace, "egress_and_secret_gate", "cloud_allowed" if cloud_allowed else "clamped", str(guard["blocked_reason"] or "ok"))

    def _finish(
        *,
        route_source: str,
        next_action: str,
        failure_class: str,
        reasons: List[str],
        fail_closed: bool,
        target_tier: Optional[str],
        secret_blocked: bool = False,
        ladder_trace: Optional[List[Dict[str, Any]]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        _trace(trace, "emit_packet", next_action, f"fail_closed={fail_closed} tier={target_tier or 'human'}")
        out: Dict[str, Any] = {
            "schema_version": ESCALATION_GRAPH_SCHEMA,
            "route_source": route_source,
            "next_action": next_action,
            "failure_class": failure_class,
            "fail_closed": fail_closed,
            "escalated": fail_closed or (next_action == "escalate_frontier_planner"),
            "escalation_reasons": list(reasons),
            "target_tier": target_tier,
            "cloud_egress_allowed": cloud_allowed,
            "blocked_reason": guard["blocked_reason"],
            "env_zone": env_zone,
            "classification_rank": int(classification_rank),
            "state_trace": trace,
        }
        if ladder_trace is not None:
            out["ladder_trace"] = ladder_trace
        if extra:
            out.update(extra)
        if next_action == "escalate_frontier_planner" or fail_closed:
            out["escalation_packet"] = build_escalation_packet(
                normalized,
                failure_class=failure_class,
                escalation_reasons=reasons,
                recommended_tier=target_tier,
                urgency_score=(extra or {}).get("urgency_score"),
                secret_blocked=secret_blocked,
                fail_closed=fail_closed,
            )
        return out

    # Node 2 hard stop: secrets always fail closed locally without calling any classifier.
    if guard["secret_blocked"]:
        return _finish(
            route_source="local_fail_closed",
            next_action="notify_human_blocked",
            failure_class="security_or_policy_gate",
            reasons=[str(guard["blocked_reason"])],
            fail_closed=True,
            target_tier=None,
            secret_blocked=True,
        )

    # Node 3 hard stop: security/policy gates never auto-retry.
    sec_hits = detect_security_or_policy_gate(normalized)
    if sec_hits:
        reasons = [f"security_or_policy_gate:{hit}" for hit in sec_hits]
        ladder = resolve_fail_up_tier(
            normalized["current_tier"],
            env_zone=env_zone,
            classification_rank=classification_rank,
            allow_cloud_escalation=allow_cloud_escalation,
            min_target_tier="carbon_high" if cloud_allowed else None,
            unavailable_tiers=unavailable_tiers,
            registry=registry,
        )
        _trace(trace, "security_policy_gate", "triggered", f"hits={len(sec_hits)}")
        if cloud_allowed and ladder["escalated_to_tier"] and ladder["cloud_egress_used"]:
            return _finish(
                route_source="deterministic_guardrail",
                next_action="escalate_frontier_planner",
                failure_class="security_or_policy_gate",
                reasons=reasons,
                fail_closed=False,
                target_tier=ladder["escalated_to_tier"],
                ladder_trace=ladder["ladder_trace"],
            )
        return _finish(
            route_source="local_fail_closed",
            next_action="notify_human_blocked",
            failure_class="security_or_policy_gate",
            reasons=reasons + [str(guard["blocked_reason"] or "security_gate_human_review")],
            fail_closed=True,
            target_tier=None,
            ladder_trace=ladder["ladder_trace"],
        )
    _trace(trace, "security_policy_gate", "clear", "")

    # Node 4 hard stop: exhausted retry budget on terminal failures never loops locally.
    if normalized["status"] in ("failed", "canceled", "timeout") and normalized["retry_count"] >= normalized["max_retries"]:
        reason = f"retry_budget_exhausted ({normalized['retry_count']} >= {normalized['max_retries']})"
        _trace(trace, "retry_budget_gate", "exhausted", reason)
        ladder = resolve_fail_up_tier(
            normalized["current_tier"],
            env_zone=env_zone,
            classification_rank=classification_rank,
            allow_cloud_escalation=allow_cloud_escalation,
            min_target_tier="hydrogen" if cloud_allowed else None,
            unavailable_tiers=unavailable_tiers,
            registry=registry,
        )
        if cloud_allowed and ladder["escalated_to_tier"] and ladder["cloud_egress_used"]:
            return _finish(
                route_source="deterministic_guardrail",
                next_action="escalate_frontier_planner",
                failure_class="deterministic_code_bug",
                reasons=[reason],
                fail_closed=False,
                target_tier=ladder["escalated_to_tier"],
                ladder_trace=ladder["ladder_trace"],
            )
        return _finish(
            route_source="local_fail_closed",
            next_action="notify_human_blocked",
            failure_class="deterministic_code_bug",
            reasons=[reason, str(guard["blocked_reason"] or "no_cloud_escalation_available")],
            fail_closed=True,
            target_tier=None,
            ladder_trace=ladder["ladder_trace"],
        )
    _trace(trace, "retry_budget_gate", "within_budget", f"{normalized['retry_count']}/{normalized['max_retries']}")

    questions = build_transition_questions()
    if dry_run:
        _trace(trace, "transition_classifier", "dry_run", "zero_calls")
        return {
            "schema_version": ESCALATION_GRAPH_SCHEMA,
            "route_source": "dry_run",
            "cloud_egress_allowed": cloud_allowed,
            "blocked_reason": guard["blocked_reason"],
            "env_zone": env_zone,
            "classification_rank": int(classification_rank),
            "min_confidence": min_confidence,
            "reconcile_threshold": reconcile_threshold,
            "normalized_event": normalized,
            "state_trace": trace,
            "payload": {"input": input_text, "questions": questions},
        }

    # Node 5: invoke classifier only when permitted; otherwise execute local deterministic fail-up.
    can_call_classifier = classifier_fn is not None and (cloud_allowed or not classifier_is_cloud)
    if not can_call_classifier:
        mode_note = "classifier_blocked_by_egress_guard" if classifier_fn is not None else "local_deterministic"
        _trace(trace, "transition_classifier", "local_fallback", mode_note)
        if normalized["status"] == "success":
            action = "advance_queue" if normalized["remaining_queue_count"] > 0 else "notify_human_blocked"
            return _finish(
                route_source="local_deterministic",
                next_action=action,
                failure_class="clean_pass",
                reasons=[],
                fail_closed=False,
                target_tier=normalized["current_tier"],
            )
        if _TRANSIENT_INFRA_LOG_RE.search(normalized["log_tail"]):
            return _finish(
                route_source="local_deterministic",
                next_action="retry_transient",
                failure_class="transient_infra",
                reasons=["transient_infra_signature"],
                fail_closed=False,
                target_tier=normalized["current_tier"],
            )
        ladder = resolve_fail_up_tier(
            normalized["current_tier"],
            env_zone=env_zone,
            classification_rank=classification_rank,
            allow_cloud_escalation=allow_cloud_escalation,
            unavailable_tiers=unavailable_tiers,
            registry=registry,
        )
        next_tier = ladder["escalated_to_tier"]
        if next_tier and not ladder["cloud_egress_used"]:
            return _finish(
                route_source="local_fail_up",
                next_action="run_local_worker",
                failure_class="deterministic_code_bug",
                reasons=[f"fail_up_local:{normalized['current_tier']}->{next_tier}"],
                fail_closed=False,
                target_tier=next_tier,
                ladder_trace=ladder["ladder_trace"],
            )
        if next_tier and ladder["cloud_egress_used"]:
            return _finish(
                route_source="local_deterministic",
                next_action="escalate_frontier_planner",
                failure_class="deterministic_code_bug",
                reasons=[f"local_tiers_exhausted:{normalized['current_tier']}"],
                fail_closed=False,
                target_tier=next_tier,
                ladder_trace=ladder["ladder_trace"],
            )
        return _finish(
            route_source="local_fail_closed",
            next_action="notify_human_blocked",
            failure_class="deterministic_code_bug",
            reasons=[f"local_tiers_exhausted:{normalized['current_tier']}", str(guard["blocked_reason"] or "no_higher_tier")],
            fail_closed=True,
            target_tier=None,
            ladder_trace=ladder["ladder_trace"],
        )

    res = classifier_fn(input_text, questions)
    answers = _read_attr_or_key(res, "answers", {}) or {}
    action_ans = _read_attr_or_key(answers, "next_action", {})
    fc_ans = _read_attr_or_key(answers, "failure_class", {})
    rec_ans = _read_attr_or_key(answers, "needs_reconciliation", {})
    urg_ans = _read_attr_or_key(answers, "urgency", {})

    raw_action = str(_read_attr_or_key(action_ans, "choice", "escalate_frontier_planner"))
    action_conf = float(_read_attr_or_key(action_ans, "confidence", 0.0))
    failure_class = str(_read_attr_or_key(fc_ans, "choice", "deterministic_code_bug"))
    reconcile_prob = float(_read_attr_or_key(rec_ans, "noul", 0.0))
    urgency_score = float(_read_attr_or_key(urg_ans, "score", 0.0))
    _trace(trace, "transition_classifier", raw_action, f"conf={action_conf:.2f} rec={reconcile_prob:.2f}")

    # Node 6: post-decision deterministic safety overrides and air-gap/MLS clamping.
    reasons: List[str] = []
    if failure_class == "security_or_policy_gate" and raw_action not in ("escalate_frontier_planner", "notify_human_blocked"):
        reasons.append("classifier_flagged_security_or_policy_gate")
    if raw_action == "retry_transient" and normalized["retry_count"] >= normalized["max_retries"]:
        reasons.append("retry_budget_exhausted")
    if raw_action != "escalate_frontier_planner" and action_conf < min_confidence:
        reasons.append(f"low_action_confidence ({action_conf:.4f} < {min_confidence:.2f})")
    if raw_action != "escalate_frontier_planner" and reconcile_prob >= reconcile_threshold:
        reasons.append(f"high_reconciliation_probability ({reconcile_prob:.4f} >= {reconcile_threshold:.2f})")

    chosen_action = "escalate_frontier_planner" if reasons else raw_action
    fail_closed = False
    target_tier: Optional[str] = normalized["current_tier"]
    ladder_trace: Optional[List[Dict[str, Any]]] = None
    if chosen_action == "escalate_frontier_planner":
        min_tier = "carbon_high" if failure_class == "security_or_policy_gate" else "hydrogen"
        ladder = resolve_fail_up_tier(
            normalized["current_tier"],
            env_zone=env_zone,
            classification_rank=classification_rank,
            allow_cloud_escalation=allow_cloud_escalation,
            min_target_tier=min_tier if cloud_allowed else None,
            unavailable_tiers=unavailable_tiers,
            registry=registry,
        )
        ladder_trace = ladder["ladder_trace"]
        if cloud_allowed and ladder["escalated_to_tier"]:
            target_tier = ladder["escalated_to_tier"]
        else:
            chosen_action = "notify_human_blocked"
            fail_closed = True
            target_tier = None
            reasons.append(str(guard["blocked_reason"] or "cloud_escalation_clamped"))
    _trace(trace, "post_decision_safety_gate", chosen_action, f"fail_closed={fail_closed}")
    return _finish(
        route_source="classifier_cloud" if classifier_is_cloud else "classifier_local",
        next_action=chosen_action,
        failure_class=failure_class,
        reasons=reasons or (["classifier_selected_escalate_frontier_planner"] if chosen_action == "escalate_frontier_planner" else []),
        fail_closed=fail_closed,
        target_tier=target_tier,
        ladder_trace=ladder_trace,
        extra={
            "raw_next_action": raw_action,
            "next_action_confidence": round(action_conf, 4),
            "needs_reconciliation_probability": round(reconcile_prob, 4),
            "urgency_score": round(urgency_score, 4),
        },
    )


def export_mermaid_state_diagram(result: Mapping[str, Any]) -> str:
    """Render a secret-free Mermaid stateDiagram-v2 representing the executed transition trace."""
    lines = ["stateDiagram-v2", "    [*] --> normalize_event"]
    prev = "normalize_event"
    for step in result.get("state_trace") or []:
        node = re.sub(r"[^A-Za-z0-9_]", "_", str(step.get("node") or "step"))
        outcome = re.sub(r"[^A-Za-z0-9_.:/-]", "_", str(step.get("outcome") or "ok"))[:40]
        if node != prev:
            lines.append(f"    {prev} --> {node}: {outcome}")
            prev = node
    terminal = "FailClosed" if result.get("fail_closed") else str(result.get("next_action") or "done")
    terminal_id = re.sub(r"[^A-Za-z0-9_]", "_", terminal)
    lines.append(f"    {prev} --> {terminal_id}")
    lines.append(f"    {terminal_id} --> [*]")
    return "\n".join(lines)


def export_flight_recorder_event(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Export an OpsCryer-compatible flight-recorder trace capsule payload (offline, secret-safe)."""
    return {
        "schema_version": FLIGHT_RECORDER_EVENT_SCHEMA,
        "event_type": "meshworks.escalation_transition",
        "route_source": result.get("route_source"),
        "next_action": result.get("next_action"),
        "failure_class": result.get("failure_class"),
        "fail_closed": bool(result.get("fail_closed", False)),
        "cloud_egress_allowed": bool(result.get("cloud_egress_allowed", False)),
        "target_tier": result.get("target_tier"),
        "env_zone": result.get("env_zone"),
        "classification_rank": result.get("classification_rank"),
        "state_trace": list(result.get("state_trace") or []),
        "mermaid": export_mermaid_state_diagram(result),
        "escalation_packet": result.get("escalation_packet"),
    }


def _load_event(args: argparse.Namespace) -> Dict[str, Any]:
    if args.event_file:
        raw = Path(args.event_file).read_text(encoding="utf-8")
    elif args.event_json:
        raw = args.event_json
    else:
        raw = sys.stdin.read()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("event payload must decode to a JSON object")
    return parsed


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Meshworks air-gap-first escalation graph evaluator")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--event-file", help="Path to transition event JSON file")
    src.add_argument("--event-json", help="Inline transition event JSON string")
    src.add_argument("--stdin", action="store_true", help="Read transition event JSON from stdin")
    parser.add_argument("--env-zone", default="airgapped", help="Execution network zone (default: airgapped)")
    parser.add_argument("--classification-rank", type=int, default=0, help="Caller MLS classification rank")
    parser.add_argument("--allow-cloud-escalation", action="store_true", help="Explicitly opt in to cloud fail-up")
    parser.add_argument("--min-confidence", type=float, default=DEFAULT_MIN_CONFIDENCE)
    parser.add_argument("--reconcile-threshold", type=float, default=DEFAULT_RECONCILE_THRESHOLD)
    parser.add_argument("--max-retries", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mermaid", action="store_true", help="Output Mermaid stateDiagram-v2")
    parser.add_argument("--flight-recorder", action="store_true", help="Output flight-recorder trace capsule JSON")
    parser.add_argument("--json", action="store_true", help="Pretty-print JSON output")
    args = parser.parse_args(argv)
    try:
        result = evaluate_transition_graph(
            _load_event(args),
            env_zone=args.env_zone,
            classification_rank=args.classification_rank,
            allow_cloud_escalation=bool(args.allow_cloud_escalation),
            min_confidence=args.min_confidence,
            reconcile_threshold=args.reconcile_threshold,
            max_retries=args.max_retries,
            dry_run=bool(args.dry_run),
        )
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1
    if args.mermaid:
        print(export_mermaid_state_diagram(result))
    elif args.flight_recorder:
        print(json.dumps(export_flight_recorder_event(result), indent=2 if args.json else None))
    else:
        print(json.dumps(result, indent=2 if args.json else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
