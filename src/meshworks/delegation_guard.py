# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib Hybrid Mechanical Delegation Enforcer for multi-host AI lifecycle hooks."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

from meshworks.delegation_policy import (
    DEFAULT_INLINE_OVERRIDE_PHRASES,
    _DELEGATION_TOOLS,
    _detect_format,
    _effective_threshold,
    _resolve_workspace,
    _safe_bool,
    _safe_int,
    _safe_path,
    classify_tool_weight,
    classify_user_turn,
    is_lightweight_exec_command,
    is_pure_question,
    is_subagent_session,
    load_delegation_policy,
)
from meshworks.model_catalog import resolve_external_omnibus_data_dir

DEFAULT_BANNER_TAG = "MESHWORKS_DELEGATION_ENFORCER"
DEFAULT_STATE_FILENAME = ".meshworks_delegation_state.json"
_DELEGATE_HINT = "Delegate via invoke_subagent or run_workflow, or ask the user to say 'do it inline'."


def _resolve_state_path(
    payload: dict[str, Any],
    data_dir: Path | str | None = None,
    state_filename: str = DEFAULT_STATE_FILENAME,
) -> Path:
    art_path = _safe_path(payload.get("artifactDirectoryPath"))
    if art_path is not None:
        return art_path / "scratch" / state_filename
    base = _safe_path(data_dir)
    if base is None:
        base = resolve_external_omnibus_data_dir()
    conv_key = str(payload.get("conversationId") or payload.get("session_id") or payload.get("cwd") or "default").strip()
    return base / "delegation_state" / f"{hashlib.sha256(conv_key.encode('utf-8')).hexdigest()[:12]}.json"


def _fresh_state(cls: dict[str, Any]) -> dict[str, Any]:
    return {
        "turn_fingerprint": str(cls["turn_fingerprint"]),
        "delegation_required": bool(cls["delegation_required"]),
        "trigger_reason": str(cls["trigger_reason"]),
        "inline_override": bool(cls["inline_override"]),
        "is_pure_question": bool(cls.get("is_pure_question", False)),
        "delegated_subagents": 0, "asked_question": False, "main_thread_heavy_calls": 0,
        "main_thread_edits": 0, "main_thread_commands": 0, "pre_invocation_injected": False,
        "hoarding_nudged": False, "stop_continued": False,
    }


def _normalize_state(loaded: dict[str, Any], cls: dict[str, Any]) -> dict[str, Any]:
    merged = _fresh_state(cls)
    for skey in ("turn_fingerprint", "trigger_reason"):
        if skey in loaded and loaded[skey] is not None:
            merged[skey] = str(loaded[skey])
    for bkey in (
        "delegation_required", "inline_override", "is_pure_question",
        "asked_question", "pre_invocation_injected", "hoarding_nudged", "stop_continued",
    ):
        if bkey in loaded:
            merged[bkey] = _safe_bool(loaded[bkey], bool(merged[bkey]))
    for ikey in ("delegated_subagents", "main_thread_heavy_calls", "main_thread_edits", "main_thread_commands"):
        if ikey in loaded:
            merged[ikey] = max(0, _safe_int(loaded[ikey], 0))
    return merged


def _load_and_sync_state(state_path: Path, last_user_input: str, policy: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    existing: dict[str, Any] | None = None
    try:
        if state_path.is_file():
            loaded = json.loads(state_path.read_text(encoding="utf-8", errors="replace"))
            existing = loaded if isinstance(loaded, dict) else None
    except (OSError, ValueError):
        existing = None
    raw_input = str(last_user_input or "").strip()
    if raw_input:
        cls = classify_user_turn(raw_input, policy)
        if existing is None or str(existing.get("turn_fingerprint") or "") != cls["turn_fingerprint"]:
            return _fresh_state(cls), True
        return _normalize_state(existing, cls), False
    empty_cls = classify_user_turn("", policy)
    return (_normalize_state(existing, empty_cls), False) if existing is not None else (_fresh_state(empty_cls), True)


def _save_state(state_path: Path, state: dict[str, Any]) -> bool:
    tmp_path: Path | None = None
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = state_path.with_name(f"{state_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        for attempt in range(3):
            try:
                os.replace(tmp_path, state_path)
                return True
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.005)
        return True
    except (OSError, ValueError):
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        return False


def _active_policy(payload: dict[str, Any], *, skip_modes: tuple[str, ...] = ("off",)) -> dict[str, Any] | None:
    if is_subagent_session(payload):
        return None
    policy = load_delegation_policy(_resolve_workspace(payload))
    return None if (not policy["enabled"] or policy["mode"] in skip_modes) else policy


def _deny(rule: str, reason: str) -> dict[str, Any]:
    return {"decision": "deny", "rule": rule, "reason": reason}


def _load_turn(
    payload: dict[str, Any],
    data_dir: Path | str | None,
    policy: dict[str, Any],
    state_filename: str = DEFAULT_STATE_FILENAME,
) -> tuple[Path, dict[str, Any], bool]:
    path = _resolve_state_path(payload, data_dir, state_filename=state_filename)
    user_input = str(payload.get("lastUserInput") or payload.get("prompt") or "")
    state, dirty = _load_and_sync_state(path, user_input, policy)
    return path, state, dirty


def evaluate_pre_invocation(
    payload: dict[str, Any],
    data_dir: Path | str | None = None,
    host_format: str = "auto",
    *,
    banner_tag: str = DEFAULT_BANNER_TAG,
    state_filename: str = DEFAULT_STATE_FILENAME,
) -> dict[str, Any]:
    """Evaluate PreInvocation: inject one-time delegation reminder or hoarding warning."""
    policy = _active_policy(payload)
    if policy is None:
        return {}
    state_path, state, dirty = _load_turn(payload, data_dir, policy, state_filename=state_filename)
    inv_num, threshold, message = _safe_int(payload.get("invocationNum"), 0), _effective_threshold(policy), ""

    # Inject coordinator-only reminder once at start of a delegation-required turn.
    if (inv_num == 0 or dirty) and state["delegation_required"] and not state["inline_override"] and not state["pre_invocation_injected"]:
        state["pre_invocation_injected"], dirty = True, True
        message = (
            f"[{banner_tag}] Coordinator-only turn detected ({state['trigger_reason']}, "
            f"mode={policy['mode']}). {_DELEGATE_HINT}"
        )
    # Warn once immediately before the main-thread hoarding soft-block triggers on subsequent model calls.
    elif (
        inv_num > 0 and policy["mode"] in ("hybrid", "strict") and not state["inline_override"]
        and _safe_int(state.get("delegated_subagents"), 0) == 0
        and _safe_int(state.get("main_thread_heavy_calls"), 0) >= max(1, threshold - 1) and not state["hoarding_nudged"]
    ):
        state["hoarding_nudged"], dirty = True, True
        message = (
            f"[MAIN_THREAD_HOARDING_WARNING] {_safe_int(state.get('main_thread_heavy_calls'), 0)}/{threshold} heavy calls "
            f"ran on the main thread with 0 delegated subagents. {_DELEGATE_HINT}"
        )

    if dirty:
        _save_state(state_path, state)
    if not message:
        return {}
    fmt = _detect_format(payload, host_format)
    if fmt == "antigravity":
        return {"injectSteps": [{"systemMessage": {"systemMessage": message}}]}
    if fmt == "claude-code":
        return {"hookSpecificOutput": {"hookEventName": "PreInvocation", "additionalContext": message}}
    return {"injectSteps": [{"systemMessage": {"systemMessage": message}}], "context": message}


def evaluate_delegation_pre_tool_use(
    payload: dict[str, Any],
    tool_name: str,
    args: dict[str, Any],
    data_dir: Path | str | None = None,
    *,
    banner_tag: str = DEFAULT_BANNER_TAG,
    state_filename: str = DEFAULT_STATE_FILENAME,
) -> dict[str, Any]:
    """Enforce side-task hard-blocks and main-thread hoarding soft-blocks in PreToolUse."""
    allow = {"decision": "allow", "rule": "", "reason": ""}
    policy = _active_policy(payload, skip_modes=("off", "advisory"))
    weight = classify_tool_weight(tool_name, args)
    if policy is None or weight in ("exempt", "light_exec"):
        return allow

    state_path, state, dirty = _load_turn(payload, data_dir, policy, state_filename=state_filename)
    if dirty:
        _save_state(state_path, state)
    if state["inline_override"] or _safe_int(state.get("delegated_subagents"), 0) > 0:
        return allow

    threshold, micro_allowance = _effective_threshold(policy), _safe_int(policy.get("coordinator_micro_command_allowance"), 2)
    cmds, heavy = _safe_int(state.get("main_thread_commands"), 0), _safe_int(state.get("main_thread_heavy_calls"), 0)
    if state["delegation_required"]:
        if weight == "write":
            return _deny(
                "DELEGATION_REQUIRED_SIDE_TASK",
                f"[{banner_tag}] Blocked main-thread write ({tool_name}) on delegation-required "
                f"turn ({state['trigger_reason']}) with 0 subagents spawned. {_DELEGATE_HINT}",
            )
        if cmds < micro_allowance:
            return allow
        return _deny(
            "DELEGATION_REQUIRED_SIDE_TASK",
            f"[{banner_tag}] Blocked main-thread command ({tool_name}) after {cmds}/{micro_allowance} "
            f"coordinator micro-commands on delegation-required turn ({state['trigger_reason']}). {_DELEGATE_HINT}",
        )
    if heavy >= threshold:
        return _deny(
            "MAIN_THREAD_HOARDING_SOFT_BLOCK",
            f"[{banner_tag}] Soft-blocked {tool_name}: {heavy} heavy calls (>= {threshold}) "
            f"ran on the main thread with 0 subagents spawned. {_DELEGATE_HINT}",
        )
    return allow


def evaluate_delegation_post_tool_use(
    payload: dict[str, Any],
    tool_name: str,
    args: dict[str, Any],
    data_dir: Path | str | None = None,
    *,
    state_filename: str = DEFAULT_STATE_FILENAME,
) -> dict[str, Any]:
    """Track delegated subagents, ask_question calls, and main-thread heavy tool calls in PostToolUse."""
    policy = _active_policy(payload)
    if policy is None:
        return {}
    name, has_error = str(tool_name or "").strip().lower(), bool(str(payload.get("error") or "").strip())
    is_delegation, is_ask = name in _DELEGATION_TOOLS, name == "ask_question"
    weight = classify_tool_weight(name, args)
    # Skip disk I/O for read-only/unrelated tools that do not affect turn counters.
    if not (is_delegation or is_ask or weight in ("write", "heavy_exec")):
        return {}

    state_path, state, _ = _load_turn(payload, data_dir, policy, state_filename=state_filename)
    if is_delegation and not has_error:
        state["delegated_subagents"] = _safe_int(state.get("delegated_subagents"), 0) + 1
    elif is_ask and not has_error:
        state["asked_question"] = True
    elif weight in ("write", "heavy_exec"):
        state["main_thread_heavy_calls"] = _safe_int(state.get("main_thread_heavy_calls"), 0) + 1
        bucket = "main_thread_edits" if weight == "write" else "main_thread_commands"
        state[bucket] = _safe_int(state.get(bucket), 0) + 1
    _save_state(state_path, state)
    return {}


def evaluate_stop(
    payload: dict[str, Any],
    data_dir: Path | str | None = None,
    host_format: str = "auto",
    *,
    banner_tag: str = DEFAULT_BANNER_TAG,
    state_filename: str = DEFAULT_STATE_FILENAME,
) -> dict[str, Any]:
    """Audit normal turn termination so delegation-required turns cannot silently finish undelegated."""
    policy = _active_policy(payload, skip_modes=("off", "advisory"))
    if policy is None or not policy["stop_audit_enabled"]:
        return {}
    fmt = _detect_format(payload, host_format)
    if payload.get("continuationActive") or payload.get("stop_hook_active"):
        return {}
    term_reason = str(payload.get("terminationReason") or "").strip().upper()
    if (fmt == "antigravity" and term_reason != "NO_TOOL_CALL") or (term_reason and term_reason != "NO_TOOL_CALL"):
        return {}
    state_path, state, _ = _load_turn(payload, data_dir, policy, state_filename=state_filename)
    if _safe_int(state.get("main_thread_heavy_calls"), 0) == 0 and (
        bool(state.get("is_pure_question")) or is_pure_question(str(payload.get("lastUserInput") or payload.get("prompt") or ""))
    ):
        return {}
    # Single-fire continuation only if delegation was required and neither delegated nor clarified via ask_question.
    if not (
        bool(state.get("delegation_required")) and _safe_int(state.get("delegated_subagents"), 0) == 0
        and not bool(state.get("inline_override")) and not bool(state.get("asked_question"))
        and not bool(state.get("stop_continued"))
    ):
        return {}
    state["stop_continued"] = True
    if not _save_state(state_path, state):
        return {}
    reason = (
        f"[{banner_tag}] This turn requested delegated/parallel work ({state['trigger_reason']}) "
        "but stopped with 0 subagents spawned. Spawn a subagent via invoke_subagent or run_workflow, or call "
        "ask_question to confirm inline execution with the user."
    )
    return {"decision": "block" if fmt == "claude-code" else "continue", "reason": reason}


__all__ = [
    "DEFAULT_BANNER_TAG",
    "DEFAULT_INLINE_OVERRIDE_PHRASES",
    "DEFAULT_STATE_FILENAME",
    "classify_tool_weight",
    "classify_user_turn",
    "evaluate_delegation_post_tool_use",
    "evaluate_delegation_pre_tool_use",
    "evaluate_pre_invocation",
    "evaluate_stop",
    "is_lightweight_exec_command",
    "is_pure_question",
    "is_subagent_session",
    "load_delegation_policy",
]
