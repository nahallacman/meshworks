# SPDX-License-Identifier: Apache-2.0
"""Guardrails, normalization, ladder resolution, and packet builders for escalation graphs."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from meshworks.model_catalog import is_zone_reachable
from meshworks.models import load_cast_models_registry
from meshworks.providers import is_external_cloud_provider
from meshworks.security import MLS_EXTERNAL_CLOUD_CLAMP_RANK


ESCALATION_GRAPH_SCHEMA = "meshworks-escalation-graph/v1"
FLIGHT_RECORDER_EVENT_SCHEMA = "meshworks-escalation-trace/v1"

DEFAULT_FAIL_UP_CHAIN: Tuple[str, ...] = (
    "system1_zero_llm",
    "pico_local",
    "micro_local",
    "local_npu",
    "small_local",
    "moderate_local",
    "on_prem_openai",
    "flash",
    "hydrogen",
    "carbon_medium",
    "carbon_high",
)

DEFAULT_MIN_CONFIDENCE = 0.75
DEFAULT_RECONCILE_THRESHOLD = 0.70
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_LOG_CHARS = 3000
DEFAULT_MAX_CLOUD_RANK = MLS_EXTERNAL_CLOUD_CLAMP_RANK - 1

TRANSITION_NEXT_ACTION_CRITERIA: Dict[str, str] = {
    "retry_transient": "Transient runner timeout, network flake, or spawn contention; safe to retry within budget.",
    "run_local_worker": "Scoped lint, format, or unit-test failure suited for a local worker tier.",
    "advance_queue": "Run passed cleanly; mark task complete and dispatch the next queued item.",
    "notify_human_blocked": "Manual review, secret rotation, air-gap clamp, or external blocker; wait for human input.",
    "escalate_frontier_planner": "Complex code issue, merge drift, policy/security gate, or retry exhaustion.",
}

TRANSITION_FAILURE_CLASS_CRITERIA: Dict[str, str] = {
    "clean_pass": "Run succeeded with zero failed jobs.",
    "transient_infra": "Runner pod timeout, spawn contention, registry timeout, or runner system failure.",
    "deterministic_code_bug": "Reproducible unit test failure, syntax/lint/type error, or broken build logic.",
    "merge_conflict_or_drift": "Rebase conflict, diverged base branch, or multi-branch reconciliation required.",
    "security_or_policy_gate": "Secret scan, CVE gate, TLS/x509 verification failure, or policy/approval gate.",
}

TRANSITION_URGENCY_CRITERIA: Tuple[str, ...] = (
    "Low: informational or clean pass",
    "Medium: routine retry or local worker fix",
    "High: blocked branch or repeated failure",
    "Critical: security/TLS/policy failure or multi-branch drift",
)

_SECRET_PREFLIGHT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("gitlab_pat", re.compile(r"glpat-[A-Za-z0-9_\-]{12,}")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{25,}\b")),
    ("google_auth_key", re.compile(r"\bAQ\.[0-9A-Za-z_\-\.]{20,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    (
        "rfc1918_with_credential",
        re.compile(
            r"(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}[^\n]{0,40}"
            r"(?:password|passwd|secret|token)\s*[:=]",
            re.IGNORECASE,
        ),
    ),
)

_SECURITY_GATE_JOB_RE = re.compile(
    r"\b(?:trivy|gitleaks|trufflehog|secret[-_ ]?scan|security[-_ ]?scan|"
    r"sast|dast|policy[-_ ]?gate|tls[-_ ]?(?:audit|verify)|cve[-_ ]?scan)\b",
    re.IGNORECASE,
)

_SECURITY_GATE_LOG_RE = re.compile(
    r"(?:certificate verify failed|\bx509:|sslcertverificationerror|\bgitleaks\b|"
    r"\btrufflehog\b|secret[_ -]?preflight|secrets? detected|leaks? found|"
    r"\btrivy\b[^\n]{0,80}(?:CRITICAL|HIGH|FAILED|VULNERABILITY|exit code 1)|"
    r"\bhttp\s*412\b|precondition failed|policy gate failed)",
    re.IGNORECASE,
)

_TRANSIENT_INFRA_LOG_RE = re.compile(
    r"(?:timed out waiting for pod to start|createcontainer request is in progress|"
    r"system failure|connection reset by peer|temporary failure in name resolution|"
    r"i/o timeout|tls handshake timeout)",
    re.IGNORECASE,
)


def _parse_nonneg_int(value: Any, default: int = 0) -> int:
    # Reject bool (subclass of int) and negative values before accepting counters.
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


def _first_secret_match(text: str) -> Optional[str]:
    for rule_id, pattern in _SECRET_PREFLIGHT_PATTERNS:
        if pattern.search(text):
            return rule_id
    return None


def normalize_transition_event(
    event: Mapping[str, Any],
    *,
    max_retries_override: Optional[int] = None,
    max_log_chars: int = DEFAULT_MAX_LOG_CHARS,
) -> Dict[str, Any]:
    """Normalize a pipeline/task event dict into a bounded, deterministic record."""
    if not isinstance(event, Mapping):
        raise ValueError("transition event must be a JSON object")

    failed_jobs: List[str] = []
    seen_jobs: set[str] = set()
    raw_jobs = event.get("failed_jobs")
    if isinstance(raw_jobs, list):
        for item in raw_jobs:
            name = str(item or "").strip()
            if name and name not in seen_jobs:
                seen_jobs.add(name)
                failed_jobs.append(name)
    single_job = str(event.get("failed_job") or "").strip()
    if single_job and single_job not in seen_jobs:
        failed_jobs.append(single_job)

    log_tail = str(event.get("log_tail") or "")
    if max_log_chars > 0 and len(log_tail) > max_log_chars:
        log_tail = log_tail[-max_log_chars:]

    if max_retries_override is not None:
        eff_max_retries = _parse_nonneg_int(max_retries_override, DEFAULT_MAX_RETRIES)
    else:
        eff_max_retries = _parse_nonneg_int(event.get("max_retries"), DEFAULT_MAX_RETRIES)

    work_ref = event.get("work_item_ref") if event.get("work_item_ref") not in (None, "") else event.get("mr_iid")
    run_id = event.get("run_id") if event.get("run_id") not in (None, "") else event.get("pipeline_id")
    current_tier = str(event.get("current_tier") or "small_local").strip() or "small_local"
    return {
        "source": str(event.get("source") or "ci_watcher").strip() or "ci_watcher",
        "work_item_ref": str(work_ref).strip() if work_ref not in (None, "") else None,
        "run_id": run_id if run_id not in (None, "") else None,
        "branch": str(event.get("branch") or "").strip(),
        "sha": str(event.get("sha") or "").strip(),
        "status": str(event.get("status") or "unknown").strip().lower() or "unknown",
        "failed_jobs": failed_jobs,
        "log_tail": log_tail,
        "retry_count": _parse_nonneg_int(event.get("retry_count"), 0),
        "max_retries": eff_max_retries,
        "remaining_queue_count": _parse_nonneg_int(event.get("remaining_queue_count"), 0),
        "notes": str(event.get("notes") or "").strip(),
        "current_tier": current_tier,
    }


def format_transition_input(normalized_event: Mapping[str, Any]) -> str:
    """Format a normalized transition event into compact plain text for classifiers."""
    jobs = normalized_event.get("failed_jobs") or []
    jobs_str = ", ".join(jobs) if jobs else "(none)"
    run_id = normalized_event.get("run_id")
    lines = [
        f"source: {normalized_event['source']}",
        f"work_item_ref: {normalized_event['work_item_ref'] or '(none)'}",
        f"run_id: {run_id if run_id is not None else '(none)'}",
        f"branch: {normalized_event['branch'] or '(none)'}",
        f"sha: {normalized_event['sha'] or '(none)'}",
        f"status: {normalized_event['status']}",
        f"current_tier: {normalized_event['current_tier']}",
        f"retries: {normalized_event['retry_count']}/{normalized_event['max_retries']}",
        f"remaining_queue_count: {normalized_event['remaining_queue_count']}",
        f"failed_jobs: {jobs_str}",
    ]
    if normalized_event.get("notes"):
        lines.append(f"notes: {normalized_event['notes']}")
    if normalized_event.get("log_tail"):
        lines.append("log_tail:")
        lines.append(str(normalized_event["log_tail"]))
    return "\n".join(lines)


def detect_security_or_policy_gate(normalized_event: Mapping[str, Any]) -> List[str]:
    """Detect security, secret-scan, CVE, TLS/x509, or policy gate failures deterministically."""
    failed_jobs = normalized_event.get("failed_jobs") or []
    if normalized_event.get("status") == "success" and not failed_jobs:
        return []
    hits: List[str] = []
    seen: set[str] = set()
    for job_name in failed_jobs:
        if _SECURITY_GATE_JOB_RE.search(job_name):
            entry = f"job:{job_name}"
            if entry not in seen:
                seen.add(entry)
                hits.append(entry)
    combined = "\n".join(
        p for p in (str(normalized_event.get("log_tail") or ""), str(normalized_event.get("notes") or "")) if p
    )
    for match in _SECURITY_GATE_LOG_RE.finditer(combined):
        snippet = re.sub(r"\s+", " ", match.group(0)).strip()[:48]
        entry = f"log:{snippet}"
        if entry not in seen:
            seen.add(entry)
            hits.append(entry)
    return hits


def evaluate_egress_guard(
    text: str,
    *,
    env_zone: str = "airgapped",
    classification_rank: int = 0,
    max_cloud_rank: int = DEFAULT_MAX_CLOUD_RANK,
    allow_cloud_escalation: bool = False,
) -> Dict[str, Any]:
    """Fail-closed secret, air-gap, zone, and Bell-LaPadula MLS check before cloud egress."""
    rank_val = int(classification_rank)
    ceiling = int(max_cloud_rank)
    secret_rule = _first_secret_match(text)
    if secret_rule is not None:
        return {
            "cloud_allowed": False,
            "secret_blocked": True,
            "blocked_reason": f"secret_preflight_blocked:{secret_rule}",
            "env_zone": env_zone,
            "classification_rank": rank_val,
            "max_cloud_rank": ceiling,
        }
    if not allow_cloud_escalation:
        return {
            "cloud_allowed": False,
            "secret_blocked": False,
            "blocked_reason": "cloud_escalation_disabled",
            "env_zone": env_zone,
            "classification_rank": rank_val,
            "max_cloud_rank": ceiling,
        }
    if not is_zone_reachable("cloud_vertex", env_zone):
        return {
            "cloud_allowed": False,
            "secret_blocked": False,
            "blocked_reason": f"zone_blocks_cloud:{env_zone}",
            "env_zone": env_zone,
            "classification_rank": rank_val,
            "max_cloud_rank": ceiling,
        }
    if rank_val > ceiling or rank_val >= MLS_EXTERNAL_CLOUD_CLAMP_RANK:
        return {
            "cloud_allowed": False,
            "secret_blocked": False,
            "blocked_reason": f"mls_rank_exceeds_cloud_ceiling ({rank_val} > {ceiling})",
            "env_zone": env_zone,
            "classification_rank": rank_val,
            "max_cloud_rank": ceiling,
        }
    return {
        "cloud_allowed": True,
        "secret_blocked": False,
        "blocked_reason": None,
        "env_zone": env_zone,
        "classification_rank": rank_val,
        "max_cloud_rank": ceiling,
    }


def resolve_fail_up_tier(
    current_tier: str = "small_local",
    *,
    env_zone: str = "airgapped",
    classification_rank: int = 0,
    allow_cloud_escalation: bool = False,
    min_target_tier: Optional[str] = None,
    unavailable_tiers: Optional[Iterable[str]] = None,
    registry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Walk strictly upward along the Meshworks priority ladder respecting zone and MLS clamps."""
    reg = dict(registry) if registry is not None else load_cast_models_registry()
    tiers_map = reg.get("tiers") or {}
    chain = list(DEFAULT_FAIL_UP_CHAIN)
    cur_idx = chain.index(current_tier) if current_tier in chain else -1
    min_idx = chain.index(min_target_tier) if min_target_tier in chain else -1
    start_idx = max(cur_idx + 1, min_idx)
    bad = {str(t).strip() for t in (unavailable_tiers or ()) if str(t).strip()}
    rank_val = int(classification_rank)
    cloud_clamped = (not allow_cloud_escalation) or (rank_val >= MLS_EXTERNAL_CLOUD_CLAMP_RANK)

    ladder_trace: List[Dict[str, Any]] = []
    for cand in chain[start_idx:]:
        spec = tiers_map.get(cand)
        if not isinstance(spec, Mapping):
            continue
        is_cloud = is_external_cloud_provider(str(spec.get("provider") or "ollama"), spec.get("base_url"))
        skip_reason: Optional[str] = None
        if cand in bad:
            skip_reason = "tier_unavailable"
        elif not is_zone_reachable(spec.get("network_zone_requirements", "any"), env_zone):
            skip_reason = f"zone_unreachable:{env_zone}"
        # Cloud tiers require explicit opt-in and clearance strictly below MLS_EXTERNAL_CLOUD_CLAMP_RANK.
        elif is_cloud and cloud_clamped:
            skip_reason = "cloud_clamped_or_disabled"

        ladder_trace.append(
            {"tier": cand, "is_cloud": is_cloud, "status": "selected" if skip_reason is None else "skipped", "reason": skip_reason}
        )
        if skip_reason is None:
            return {
                "current_tier": current_tier,
                "escalated_to_tier": cand,
                "cloud_egress_used": is_cloud,
                "fail_closed_to_human": False,
                "ladder_trace": ladder_trace,
            }

    return {
        "current_tier": current_tier,
        "escalated_to_tier": None,
        "cloud_egress_used": False,
        "fail_closed_to_human": True,
        "ladder_trace": ladder_trace,
    }


def build_transition_questions() -> Dict[str, Any]:
    """Build the 4-question calibrated schema for scheduler state transitions."""
    return {
        "next_action": {
            "type": "choice",
            "instructions": "Choose the single safest next scheduler transition for this event.",
            "criteria": dict(TRANSITION_NEXT_ACTION_CRITERIA),
        },
        "failure_class": {
            "type": "choice",
            "instructions": "Classify the primary outcome or failure category of this event.",
            "criteria": dict(TRANSITION_FAILURE_CLASS_CRITERIA),
        },
        "needs_reconciliation": {
            "type": "noul",
            "instructions": "Does this event require cross-branch reconciliation or frontier replanning?",
        },
        "urgency": {
            "type": "score",
            "instructions": "Operational urgency for scheduling or escalating this event.",
            "criteria": list(TRANSITION_URGENCY_CRITERIA),
        },
    }


def build_escalation_packet(
    normalized_event: Mapping[str, Any],
    *,
    failure_class: str,
    escalation_reasons: Sequence[str],
    recommended_tier: Optional[str],
    urgency_score: Optional[float] = None,
    secret_blocked: bool = False,
    fail_closed: bool = False,
) -> Dict[str, Any]:
    """Build a compact, secret-safe escalation packet for local human review or planner wakeup."""
    if normalized_event.get("work_item_ref"):
        subject = f"item {normalized_event['work_item_ref']}"
    elif normalized_event.get("run_id") is not None:
        subject = f"run #{normalized_event['run_id']}"
    elif normalized_event.get("branch"):
        subject = str(normalized_event["branch"])
    else:
        subject = str(normalized_event["source"])

    prefix = "Fail-closed review" if fail_closed else "Escalation"
    title = f"{prefix}: {subject} ({failure_class})"
    tags = ["automation", "fail-closed" if fail_closed else "fail-up", failure_class]
    failed_jobs = list(normalized_event.get("failed_jobs") or [])
    jobs_label = ", ".join(failed_jobs) if failed_jobs else "none"
    reasons = list(escalation_reasons)
    reasons_label = "; ".join(reasons) if reasons else "unspecified"
    summary = (
        f"{subject} status={normalized_event['status']} "
        f"retries={normalized_event['retry_count']}/{normalized_event['max_retries']} "
        f"failed_jobs=[{jobs_label}] reasons=[{reasons_label}]"
    )

    raw_tail = str(normalized_event.get("log_tail") or "")
    raw_notes = str(normalized_event.get("notes") or "")
    # Defense in depth: omit raw logs and notes whenever a secret pattern matched.
    tail_redacted = bool(secret_blocked or (raw_tail and _first_secret_match(raw_tail) is not None))
    notes_redacted = bool(secret_blocked or (raw_notes and _first_secret_match(raw_notes) is not None))

    prompt_lines = [
        f"{prefix} packet for {subject} (branch: {normalized_event.get('branch') or 'unknown'}).",
        f"Status: {normalized_event['status']} | Failure class: {failure_class}",
        f"Retries: {normalized_event['retry_count']}/{normalized_event['max_retries']} | Queue remaining: {normalized_event['remaining_queue_count']}",
        f"Failed jobs: {jobs_label}",
        f"Reasons: {reasons_label}",
    ]
    if urgency_score is not None:
        prompt_lines.append(f"Urgency score: {round(float(urgency_score), 4)}")
    prompt_lines.append("Notes: [omitted: blocked by local secret preflight]" if notes_redacted else (f"Notes: {raw_notes[:300]}" if raw_notes else ""))
    if tail_redacted:
        prompt_lines.append("Log tail: [log_tail omitted: blocked by local secret preflight]")
    elif raw_tail:
        prompt_lines.extend(["Log tail (last 1000 chars):", raw_tail[-1000:]])
    prompt_lines.append("Inspect safely and decide the minimal verified remediation step.")
    prompt_text = "\n".join(line for line in prompt_lines if line)
    model_alias = "local_human_review" if fail_closed else "pro"
    return {
        "schema_version": ESCALATION_GRAPH_SCHEMA,
        "fail_closed": bool(fail_closed),
        "recommended_model_alias": model_alias,
        "recommended_tier": recommended_tier,
        "title": title,
        "tags": tags,
        "summary": summary,
        "escalation_reasons": reasons,
        "event": {
            "source": normalized_event["source"],
            "work_item_ref": normalized_event.get("work_item_ref"),
            "run_id": normalized_event.get("run_id"),
            "branch": normalized_event.get("branch"),
            "sha": normalized_event.get("sha"),
            "status": normalized_event["status"],
            "failed_jobs": failed_jobs,
            "retry_count": normalized_event["retry_count"],
            "max_retries": normalized_event["max_retries"],
            "remaining_queue_count": normalized_event["remaining_queue_count"],
            "current_tier": normalized_event["current_tier"],
            "log_tail_redacted": tail_redacted,
        },
        "prompt_text": prompt_text,
        "create_conversation_payload": {"title": title, "model": model_alias, "tags": tags, "prompt": [{"text": prompt_text}]},
    }
