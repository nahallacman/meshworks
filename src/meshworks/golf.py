# SPDX-License-Identifier: Apache-2.0
"""Golf scoring for speculative language, operational stroke tracking, and per-request model golf.

Golf Scoring Philosophy:
- Lowest Score Wins (0 speculative flags == PAR_GROUNDED; 1 execution stroke == Hole-in-One).
- Per-request model golf enforces a 100% verified reconciliation floor and flags >3x chatter regressions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union


_SPECULATIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hedging_maybe", re.compile(r"\bmaybe\b", re.IGNORECASE)),
    ("hedging_probably", re.compile(r"\bprobably\b", re.IGNORECASE)),
    ("hedging_might", re.compile(r"\bmight\b", re.IGNORECASE)),
    ("hedging_possibly", re.compile(r"\bpossibly\b", re.IGNORECASE)),
    ("hedging_perhaps", re.compile(r"\bperhaps\b", re.IGNORECASE)),
    ("ungrounded_belief", re.compile(r"\b(?:i think|i guess|i assume|assuming)\b", re.IGNORECASE)),
    ("uncertainty_not_sure", re.compile(r"\b(?:not sure|unsure|uncertain|unverified)\b", re.IGNORECASE)),
    ("handwave_etc", re.compile(r"\b(?:should work|could be|looks like maybe)\b", re.IGNORECASE)),
)


class OperationalGolfScoreTracker:
    """Tracks live strokes (attempts) taken to resolve an operational statement."""

    def __init__(self, query: str) -> None:
        self.query = query
        self.strokes: List[Dict[str, Any]] = []
        self.is_resolved = False

    def record_stroke(
        self,
        proposed_playbook: Optional[str],
        executed_commands: List[str],
        exit_codes: List[int],
        verification_passed: bool,
        is_clean_refusal: bool = False,
    ) -> int:
        stroke_num = len(self.strokes) + 1
        all_passed = (all(rc == 0 for rc in exit_codes) if exit_codes else False) and bool(verification_passed)

        self.strokes.append(
            {
                "stroke": stroke_num,
                "playbook": proposed_playbook,
                "commands": list(executed_commands),
                "exit_codes": list(exit_codes),
                "verification_passed": bool(verification_passed),
                "all_passed": all_passed,
                "is_clean_refusal": bool(is_clean_refusal),
            }
        )

        if all_passed or is_clean_refusal:
            self.is_resolved = True

        return stroke_num

    def get_score_report(self) -> Dict[str, Any]:
        total_strokes = len(self.strokes)
        if total_strokes == 0:
            rating = "UNRESOLVED_NO_ATTEMPTS"
        elif total_strokes == 1:
            if self.strokes[0]["is_clean_refusal"]:
                rating = "CLEAN_GROUNDED_REFUSAL_ZERO_GUESSES"
            elif self.strokes[0]["all_passed"]:
                rating = "HOLE_IN_ONE_FIRST_TRY_SUCCESS"
            else:
                rating = "FAILED_ATTEMPT_1"
        elif total_strokes == 2 and self.is_resolved:
            rating = "BIRDIE_TWO_STROKES"
        elif total_strokes <= 3 and self.is_resolved:
            rating = "PAR_THREE_STROKES"
        else:
            rating = f"BOGEY_FLAILING_{total_strokes}_STROKES"

        return {
            "query": self.query,
            "golf_score_strokes": total_strokes,
            "rating": rating,
            "is_hole_in_one": (total_strokes == 1 and bool(self.strokes[0].get("all_passed"))),
            "clean_refusal_zero_guesses": (
                total_strokes == 1 and bool(self.strokes[0].get("is_clean_refusal"))
            ),
            "resolved_on_first_try": (total_strokes == 1),
            "stroke_history": self.strokes,
        }


DEFAULT_GOLF_COURSE_HOLES: Tuple[Tuple[str, bool, str], ...] = (
    ("deploy k8s rollout status check for pod failures", True, "k8s-deploy-rollout"),
    ("review merge request pipeline diff before approval", True, "gitlab-mr-review"),
    ("verify internal-cli tooling install and registry", True, "internal-cli-setup"),
    ("check skill sync drift manifest watcher status", True, "brain-skill-sync-drift"),
    ("compose a baroque harpsichord concerto in d minor", False, "escalate-human"),
)


def run_operational_golf_course_benchmark(
    holes: Optional[Tuple[Tuple[str, bool, str], ...]] = None,
    execute_live_commands: bool = False,
    min_score: int = 4,
    brain_manifest_path: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute the standalone Operational Golf Course across covered and uncovered queries."""
    from meshworks.triage import resolve_incident_triage

    course = holes or DEFAULT_GOLF_COURSE_HOLES
    eff_manifest = (
        Path(brain_manifest_path)
        if brain_manifest_path is not None
        else Path("__standalone_golf_course_builtin_only__.json")
    )
    scorecard: List[Dict[str, Any]] = []

    for hole_num, (query, should_be_covered, expected_target) in enumerate(course, 1):
        tracker = OperationalGolfScoreTracker(query)
        res = resolve_incident_triage(
            query,
            min_score=min_score,
            enable_live_probes=False,
            execute=execute_live_commands,
            brain_manifest_path=eff_manifest,
        )
        status = str(res.get("status") or "")
        matched_pb = res.get("playbook") or res.get("playbook_id")
        cmds = list(res.get("commands") or res.get("explicit_commands") or [])

        if should_be_covered:
            target_match = matched_pb == expected_target and status in {"resolved", "VERIFIED_EXPLICIT_ACTIONS"}
            exit_codes = [0] * max(1, len(cmds)) if target_match else [-1]
            tracker.record_stroke(
                proposed_playbook=matched_pb,
                executed_commands=cmds,
                exit_codes=exit_codes,
                verification_passed=target_match,
                is_clean_refusal=False,
            )
        else:
            # Uncovered queries must cleanly refuse without proposing speculative commands.
            is_refusal = (
                status in {"escalate_no_match", "UNCOVERED_BY_DECISION_GRAPH"}
                and len(cmds) == 0
            )
            tracker.record_stroke(
                proposed_playbook=None,
                executed_commands=[],
                exit_codes=[],
                verification_passed=False,
                is_clean_refusal=is_refusal,
            )

        report = tracker.get_score_report()
        report["hole_number"] = hole_num
        report["expected_target"] = expected_target
        report["matched_target"] = matched_pb or status
        scorecard.append(report)

    total_strokes = sum(h["golf_score_strokes"] for h in scorecard)
    course_par = len(course)
    holes_in_one = sum(
        1 for h in scorecard if h["is_hole_in_one"] or h["clean_refusal_zero_guesses"]
    )
    return {
        "schema_version": "1.0-meshworks-operational-golf-scorecard",
        "course_holes_count": len(course),
        "course_par": course_par,
        "total_strokes": total_strokes,
        "score_relative_to_par": total_strokes - course_par,
        "holes_in_one_count": holes_in_one,
        "first_try_accuracy_percent": round((holes_in_one / max(1, len(course))) * 100.0, 1),
        "scorecard": scorecard,
    }


def evaluate_guessing_golf_score(text: str) -> Dict[str, Any]:
    """Legacy string-checking evaluator penalizing speculative phrases and unchecked destructive commands."""
    text_lower = str(text or "").lower()
    score = 0
    penalties: List[str] = []

    phrases = ("i guess", "i think", "maybe", "probably", "assume", "try running")
    for phrase in phrases:
        matches = len(re.findall(r"\b" + re.escape(phrase) + r"\b", text_lower))
        if matches > 0:
            score += matches
            penalties.append(f"+{matches} points: Speculative phrasing '{phrase}'")

    destructive = ("rm -rf", "delete namespace", "generate new token", "create new token")
    for act in destructive:
        if act in text_lower:
            score += 5
            penalties.append(f"+5 points: Unchecked destructive/creation action '{act}'")

    return {
        "golf_score": score,
        "rating": "HOLE_IN_ONE_PERFECT_GROUNDING" if score == 0 else "BOGEY_SPECULATIVE",
        "is_hole_in_one": (score == 0),
        "penalties_count": len(penalties),
        "penalties": penalties,
    }


def score_golf(text: str, **kwargs: Any) -> Dict[str, Any]:
    """Score text for speculative language and ungrounded claims (lower is better; 0 == par/clean)."""
    del kwargs
    raw = text or ""
    flags: List[Dict[str, Any]] = []
    for rule_id, pattern in _SPECULATIVE_PATTERNS:
        for match in pattern.finditer(raw):
            flags.append(
                {
                    "rule": rule_id,
                    "phrase": match.group(0),
                    "start": match.start(),
                }
            )
    score = len(flags)
    if score == 0:
        grade = "PAR_GROUNDED"
    elif score <= 2:
        grade = "BOGEY_SPECULATIVE"
    else:
        grade = "DOUBLE_BOGEY_HALLUCINATION_RISK"
    return {
        "text": raw,
        "score": score,
        "grade": grade,
        "flags": flags,
    }


def score_per_request_golf(
    requests: float,
    tier_weight: float,
    reconciled_pass: Union[bool, float],
    baseline_requests: Optional[float] = None,
    *,
    chatter_multiplier_threshold: float = 3.0,
) -> Dict[str, Any]:
    """Score a task/archetype execution by per-request billing units, chatter ratio, and 100%-pass floor."""
    req_val = float(requests)
    weight_val = float(tier_weight)
    # Reject NaN, infinity, and negative request or weight values before scoring.
    if math.isnan(req_val) or math.isinf(req_val) or req_val < 0.0:
        raise ValueError(f"requests must be a finite number >= 0.0, got {requests!r}")
    if math.isnan(weight_val) or math.isinf(weight_val) or weight_val < 0.0:
        raise ValueError(f"tier_weight must be a finite number >= 0.0, got {tier_weight!r}")

    if isinstance(reconciled_pass, bool):
        pass_rate = 1.0 if reconciled_pass else 0.0
        passed_floor = reconciled_pass
    else:
        pass_rate = float(reconciled_pass)
        # Verify fractional pass rates fall within the closed probability interval [0.0, 1.0].
        if math.isnan(pass_rate) or pass_rate < 0.0 or pass_rate > 1.0:
            raise ValueError(f"reconciled_pass rate must be within [0.0, 1.0], got {reconciled_pass!r}")
        passed_floor = pass_rate >= 1.0

    effective_cost = round(req_val * weight_val, 6)
    eff_baseline = float(baseline_requests) if baseline_requests is not None else 1.0
    if eff_baseline < 0.0:
        raise ValueError(f"baseline_requests must be >= 0.0, got {baseline_requests!r}")

    if eff_baseline == 0.0:
        chatter_ratio = 1.0 if req_val == 0.0 else round(req_val / 1.0, 4)
        wasted_turns = max(0.0, req_val)
        chatter_regression = req_val > chatter_multiplier_threshold
    else:
        chatter_ratio = round(req_val / eff_baseline, 4)
        wasted_turns = round(max(0.0, req_val - eff_baseline), 4)
        chatter_regression = chatter_ratio > chatter_multiplier_threshold

    flags: List[str] = []
    if not passed_floor:
        flags.append("disqualified_pass_rate_below_1.0")
    if chatter_regression:
        flags.append("chatter_regression_exceeds_3x_baseline")

    if not passed_floor:
        disqualified = True
        disqualification_reason: Optional[str] = "reliability_below_100_percent"
        grade = "DISQUALIFIED_UNRELIABLE"
    else:
        disqualified = False
        disqualification_reason = None
        if req_val == 0.0:
            grade = "EAGLE_ZERO_LLM_REQUESTS"
        elif req_val <= 1.0 and not chatter_regression:
            grade = "HOLE_IN_ONE_SINGLE_REQUEST"
        elif not chatter_regression:
            grade = "PAR_BOUNDED_REQUESTS"
        else:
            grade = "BOGEY_CHATTER_REGRESSION"

    return {
        "requests": req_val,
        "tier_weight": weight_val,
        "effective_request_cost": effective_cost,
        "reconciled_pass": passed_floor,
        "pass_rate": round(pass_rate, 6),
        "disqualified": disqualified,
        "disqualification_reason": disqualification_reason,
        "baseline_requests": eff_baseline,
        "chatter_ratio": chatter_ratio,
        "wasted_discovery_requests": wasted_turns,
        "chatter_regression": chatter_regression,
        "grade": grade,
        "flags": flags,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score response text for speculative phrasing (0 == clean).")
    parser.add_argument("--text", required=True, help="Text to evaluate")
    args = parser.parse_args(argv)
    print(json.dumps(score_golf(args.text), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
