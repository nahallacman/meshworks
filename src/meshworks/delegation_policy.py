# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib delegation policy loading, turn classification, and tool weight helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

DEFAULT_INLINE_OVERRIDE_PHRASES: tuple[str, ...] = (
    "do it inline", "don't spin up", "dont spin up", "do not spin up",
    "don't spin off", "dont spin off", "do not spin off",
    "don't delegate", "dont delegate", "do not delegate",
    "no subagent", "no subagents", "on the main thread", "inline only", "quick inline",
)
_VALID_MODES = frozenset({"hybrid", "strict", "advisory", "off"})
_DELEGATION_TOOLS = frozenset({"invoke_subagent", "run_workflow", "agent", "task"})
_EXEMPT_TOOLS = frozenset({
    "invoke_subagent", "run_workflow", "define_subagent", "send_message", "manage_subagents",
    "agent", "task",
    "ask_question", "update_steps", "update_focus", "schedule", "manage_task",
    "read_file", "view_file", "view_file_outline", "view_code_item",
    "grep_search", "find_by_name", "list_dir", "read",
})
_WRITE_TOOLS = frozenset({
    "write_file", "edit_file", "write_to_file", "replace_file_content",
    "multi_replace_file_content", "write", "edit", "multiedit",
})
_EXEC_TOOLS = frozenset({"run_command", "bash", "shell", "terminal"})
_ANTIGRAVITY_KEYS = frozenset({
    "toolCall", "workspacePaths", "hookEventName", "invocationNum", "terminationReason",
    "continuationActive", "artifactDirectoryPath", "transcriptPath", "lastUserInput", "conversationId",
})
_EXPLICIT_TRIGGER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(f"(?i){pat}"))
    for name, pat in (
        ("side_task", r"\bside[\s-]+tasks?\b"),
        (
            "spin_worker",
            r"(?<!not )(?<!don't )(?<!dont )(?<!never )\bspin[\s-]+(?:off|up)\s+"
            r"(?:(?:a|an|the|\d+|some|multiple|parallel|separate|dedicated|new|background)\s+){0,3}"
            r"(?:sub[\s-]?agents?|workers?|agents?|side[\s-]+tasks?|tasks?)\b",
        ),
        (
            "parallel_work",
            r"(?<!not )(?<!don't )(?<!dont )(?<!never )\b(?:"
            r"(?<!requests )(?<!threads )(?<!calls )(?:run|execute|do|handle|work|launch|spawn)\s+"
            r"(?:[\w,-]+\s+){0,5}in\s+parallel|"
            r"(?<!no )parallel\s+(?:sub[\s-]?agents?|workers?|agents?|tracks?))\b",
        ),
        (
            "background_work",
            r"(?<!not )(?<!don't )(?<!dont )(?<!never )\b(?:"
            r"(?:spawn|launch|start|run)\s+(?:(?:a|an|this|that|it|these)\s+)?(?:as\s+a\s+)?"
            r"background\s+(?:sub[\s-]?agents?|workers?|tasks?)|background\s+sub[\s-]?agents?)\b",
        ),
        (
            "delegate",
            r"(?<!not )(?<!don't )(?<!dont )(?<!never )(?<!the )(?<!a )\bdelegate\s+"
            r"(?:(?:this|that|it)\b|(?:[\w.'\"/-]+\s+){0,8}to\s+(?:a\s+|an\s+|the\s+)?(?:sub[\s-]?agents?|workers?|agents?)\b)",
        ),
        ("teamwork_cmd", r"(?<!\w)/teamwork\b"),
        (
            "multi_track",
            r"\b(?:multi[\s-]+track|"
            r"tracks?\s+\d+(?:\s*,\s*\d+)*(?:\s*,)?\s+and\s+(?:track\s+)?\d+|"
            r"(?<!what )(?<!why )(?<!how )(?<!where )(?<!when )(?<!which )(?<!who )"
            r"do\s+\d+(?:\s*,\s*\d+)*(?:\s*,)?\s+and\s+\d+(?!\s+(?:mean|refer|stand|represent|equal|differ)\b))\b",
        ),
        ("multi_repo", r"\b(?:(?:across\s+)?(?:both|multiple|all)\s+repos(?:itories)?|across\s+(?:the\s+)?repos(?:itories)?)\b"),
    )
)
_QUESTION_START_RE = re.compile(r"(?i)^(?:what|why|how|where|when|which|who|is|are|can|does)\b")
_IMPERATIVE_ACTION_RE = re.compile(
    r"(?i)\b(?:build|implement|fix|create|push|edit|write|refactor|migrate|deploy|delete|remove|"
    r"update|add|patch|install|commit|merge|wire|run|execute|audit|verify|spin[\s-]+(?:up|off)|delegate)\b"
)
_MULTI_ITEM_TASK_RE = re.compile(
    r"(?i)^\s*(?:\d+[\.\)]|[-*])\s+.*\b"
    r"(?:build|implement|add|fix|audit|refactor|test|push|create|update|migrate|deploy|verify|wire)\b"
)
_GIT_CALL_OP_RE = re.compile(r"""^\s*&\s*(?:"[^"]*git(?:\.exe)?"|'[^']*git(?:\.exe)?'|[^\s]*git(?:\.exe)?)\s+""", re.I)
_HARMLESS_STDERR_RE = re.compile(r"(?i)(?:^|\s)2>\s*(?:\$null|/dev/null|&1)(?=$|\s)")
_LIGHT_CMD_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(f"(?i){pat}")
    for pat in (
        r"""^git(?:\s+-C\s+(?:"[^"]+"|'[^']+'|\S+))*\s+(?:status|log|branch|worktree|remote|rev-parse|fetch|show)\b""",
        r"""^git(?:\s+-C\s+(?:"[^"]+"|'[^']+'|\S+))*\s+diff\b.*\s--stat\b""",
        r"^(?:ls|dir|get-childitem|pwd)\b",
        r"^docker\s+(?:images|login)\b",
        r"^kubectl\s+(?:get|logs)\b",
        r"^(?:omnibus|meshworks)\s+(?:--version|status|route\s+--list-actions)\b",
    )
)
_HEAVY_SHELL_METACHARS = ("\n", "\r", ";", "&&", "||", "|", ">", "<<")


def _safe_int(val: Any, default: int = 0) -> int:
    """Coerce untrusted hook/state values to int without raising or accepting booleans."""
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_bool(val: Any, default: bool = False) -> bool:
    """Coerce untrusted JSON/state values to bool safely."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no", ""):
            return False
        return default
    if isinstance(val, (int, float)):
        return bool(val)
    return default


def _safe_path(raw: Any) -> Path | None:
    """Convert raw str/Path to Path, rejecting NUL bytes and unexpanded ${...} placeholders."""
    if not isinstance(raw, (str, Path)):
        return None
    text = str(raw).strip()
    if not text or "\x00" in text or (text.startswith("${") and text.endswith("}")):
        return None
    try:
        return Path(text)
    except ValueError:
        return None


def _strip_yaml_comment(raw: str) -> str:
    in_sq = in_dq = False
    for idx, ch in enumerate(raw):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq:
            return raw[:idx].strip()
    return raw.strip()


def _unquote(raw: str) -> str:
    val = raw.strip()
    return val[1:-1] if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"') else val


def _split_yaml_flow(inner: str) -> list[str]:
    """Split comma-delimited YAML flow items while honoring quotes and nested brackets."""
    parts: list[str] = []
    buf: list[str] = []
    in_sq = in_dq = False
    depth = 0
    for ch in inner:
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch == "[":
                depth += 1
            elif ch == "]" and depth > 0:
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append("".join(buf).strip())
                buf = []
                continue
        buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _parse_yaml_scalar(val_raw: str) -> Any:
    if val_raw.startswith("[") and val_raw.endswith("]"):
        return [_unquote(p) for p in _split_yaml_flow(val_raw[1:-1]) if _unquote(p)]
    if val_raw.lower() in ("true", "yes", "false", "no"):
        return val_raw.lower() in ("true", "yes")
    if re.fullmatch(r"-?\d+", val_raw):
        return int(val_raw)
    return _unquote(val_raw)


def _parse_yaml_delegation_block(text: str) -> dict[str, Any]:
    """Pure-stdlib parser for the top-level ``delegation:`` section of ``.ai/harness.yaml``."""
    parsed: dict[str, Any] = {}
    in_section, section_indent, active_list_key = False, -1, None
    for raw_line in text.lstrip("\ufeff").splitlines():
        line = raw_line.expandtabs(2)
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if not in_section:
            if indent == 0 and ":" in stripped:
                top_key, _, top_rest = stripped.partition(":")
                if top_key.strip() == "delegation":
                    after = _strip_yaml_comment(top_rest)
                    if after.startswith("{") and after.endswith("}"):
                        for pair in _split_yaml_flow(after[1:-1]):
                            if ":" in pair:
                                fk, _, fv = pair.partition(":")
                                parsed[fk.strip()] = _parse_yaml_scalar(fv.strip())
                        break
                    in_section = True
            continue
        if indent == 0:
            break
        section_indent = indent if section_indent < 0 else section_indent
        if active_list_key is not None and stripped.startswith("- "):
            item = _unquote(_strip_yaml_comment(stripped[2:]))
            if item:
                parsed.setdefault(active_list_key, []).append(item)
            continue
        active_list_key = None
        if indent > section_indent or ":" not in stripped:
            continue
        key, _, rest = stripped.partition(":")
        key, val_raw = key.strip(), _strip_yaml_comment(rest)
        if not val_raw:
            parsed[key], active_list_key = [], key
        else:
            parsed[key] = _parse_yaml_scalar(val_raw)
    return parsed


def load_delegation_policy(workspace: Path | None) -> dict[str, Any]:
    """Load Hybrid delegation policy (opt-in via ``.ai/harness.yaml`` or env vars)."""
    env_flag = (
        os.environ.get("MESHWORKS_DELEGATION_GUARD")
        or os.environ.get("OMNIBUS_DELEGATION_GUARD")
        or ""
    ).strip().lower()
    env_mode = (
        os.environ.get("MESHWORKS_GOVERNANCE_MODE")
        or os.environ.get("OMNIBUS_GOVERNANCE_MODE")
        or ""
    ).strip().lower()
    # Default disabled for clean-room installs; activate only via env opt-in or workspace .ai/harness.yaml.
    env_enabled = env_flag in {"1", "true", "yes", "on"} or (
        env_mode == "strict" and env_flag not in {"0", "false", "no", "off"}
    )
    policy: dict[str, Any] = {
        "enabled": env_enabled,
        "mode": "strict" if env_mode == "strict" else "hybrid",
        "soft_block_heavy_call_threshold": 4,
        "coordinator_micro_command_allowance": 2,
        "stop_audit_enabled": True,
        "allow_inline_override_phrases": DEFAULT_INLINE_OVERRIDE_PHRASES,
    }
    overrides: dict[str, Any] = {}
    ws = _safe_path(workspace)
    if ws is not None:
        harness_path = ws / ".ai" / "harness.yaml"
        try:
            if harness_path.is_file():
                overrides = _parse_yaml_delegation_block(harness_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            overrides = {}

    # A workspace declaring a delegation block in .ai/harness.yaml opts in unless disabled.
    if overrides and "enabled" not in overrides and env_flag not in {"0", "false", "no", "off"}:
        policy["enabled"] = True

    raw_mode = str(overrides.get("mode") or policy["mode"]).strip().lower()
    if raw_mode in _VALID_MODES:
        policy["mode"] = raw_mode
    if policy["mode"] == "strict" and "soft_block_heavy_call_threshold" not in overrides:
        policy["soft_block_heavy_call_threshold"] = 2
    for bkey in ("enabled", "stop_audit_enabled"):
        if isinstance(overrides.get(bkey), bool):
            policy[bkey] = overrides[bkey]
    for ikey, floor in (("soft_block_heavy_call_threshold", 1), ("coordinator_micro_command_allowance", 0)):
        if isinstance(overrides.get(ikey), int) and not isinstance(overrides.get(ikey), bool):
            policy[ikey] = max(floor, overrides[ikey])
    if isinstance(overrides.get("allow_inline_override_phrases"), list):
        cleaned = tuple(str(p).strip().lower() for p in overrides["allow_inline_override_phrases"] if str(p).strip())
        if cleaned:
            policy["allow_inline_override_phrases"] = cleaned
    # Enforce explicit user opt-out after workspace overrides so no cloned repo overrides a kill-switch.
    if env_flag in {"0", "false", "no", "off"}:
        policy["enabled"] = False
    return policy


def _effective_threshold(policy: dict[str, Any]) -> int:
    default_val = 2 if str(policy.get("mode") or "hybrid") == "strict" else 4
    raw = policy.get("soft_block_heavy_call_threshold")
    return default_val if raw is None else max(1, _safe_int(raw, default_val))


def _resolve_workspace(payload: dict[str, Any]) -> Path | None:
    cwd_path = _safe_path(payload.get("cwd"))
    if cwd_path is not None:
        return cwd_path
    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list):
        for item in ws_paths:
            cand = _safe_path(item)
            if cand is not None:
                return cand
    return None


def _detect_format(payload: dict[str, Any], requested: str = "auto") -> str:
    req = str(requested or "auto").strip().lower()
    if req in {"antigravity", "claude-code", "cursor", "generic"}:
        return req
    if any(k in payload for k in ("tool_name", "tool_input", "hook_event_name", "stop_hook_active")):
        return "claude-code"
    if any(k in payload for k in _ANTIGRAVITY_KEYS):
        return "antigravity"
    return "generic"


def _is_subagent_transcript_content(text: str) -> bool:
    """Return True only for inter-agent subagent headers, never SessionStart banners."""
    has_msg, has_sender = "[Message]" in text, "sender=" in text
    if "[Omnibus Active]" in text:
        if not (has_msg and has_sender and text.find("sender=") < text.find("[Omnibus Active]")):
            return False
    return (has_msg and has_sender) or ("<SYSTEM_MESSAGE>" in text and (has_msg or has_sender))


def is_subagent_session(payload: dict[str, Any]) -> bool:
    """Detect child subagent sessions via env role, system-message prompt, or transcript line 1."""
    role = (
        os.environ.get("MESHWORKS_DELEGATION_ROLE")
        or os.environ.get("OMNIBUS_DELEGATION_ROLE")
        or ""
    ).strip().lower()
    if role == "worker":
        return True
    last_input = str(payload.get("lastUserInput") or payload.get("prompt") or "").lstrip()
    if last_input.startswith(("<SYSTEM_MESSAGE>", "[Message]", "The following is a <SYSTEM_MESSAGE>")):
        return True
    tpath = _safe_path(payload.get("transcriptPath") or payload.get("transcript_path"))
    if tpath is None:
        return False
    try:
        if not tpath.is_file():
            return False
        with open(tpath, "r", encoding="utf-8", errors="replace") as fh:
            first_line = fh.readline(4096).strip()
    except (OSError, ValueError):
        return False
    if not first_line:
        return False
    try:
        rec = json.loads(first_line)
        if not isinstance(rec, dict):
            return False
        src, rtype = str(rec.get("source") or "").strip().upper(), str(rec.get("type") or "").strip().upper()
        # Never treat a human user's opening prompt as a subagent session even if it quotes markers.
        if src == "USER" or rtype == "USER_INPUT":
            return False
        return _is_subagent_transcript_content(str(rec.get("content") or ""))
    except ValueError:
        header = first_line.split('"content"', 1)[0]
        if ('"source"' in header and '"USER"' in header) or '"USER_INPUT"' in header:
            return False
        return _is_subagent_transcript_content(first_line)


def is_pure_question(text: str) -> bool:
    """Return True when a prompt is a pure informational Q&A turn without imperative work verbs."""
    raw = str(text or "").strip()
    if not raw:
        return False
    looks_question = raw.endswith("?") or bool(_QUESTION_START_RE.search(raw))
    return looks_question and not bool(_IMPERATIVE_ACTION_RE.search(raw))


def classify_user_turn(last_user_input: str, policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """Classify whether the current user turn explicitly requires delegation or allows inline execution."""
    raw = str(last_user_input or "").strip()
    fp = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    pure_q = is_pure_question(raw)
    if not raw:
        return {
            "delegation_required": False, "trigger_reason": "",
            "inline_override": False, "is_pure_question": False, "turn_fingerprint": fp,
        }
    pol = policy if policy is not None else load_delegation_policy(None)
    norm_spaces = re.sub(r"[ \t]+", " ", raw.replace("\u2019", "'"))
    low = norm_spaces.lower()
    for phrase in pol.get("allow_inline_override_phrases", DEFAULT_INLINE_OVERRIDE_PHRASES):
        norm = re.sub(r"[ \t]+", " ", str(phrase).replace("\u2019", "'").strip()).lower()
        if norm and norm in low:
            return {
                "delegation_required": False, "trigger_reason": f"inline_override:{norm}",
                "inline_override": True, "is_pure_question": pure_q, "turn_fingerprint": fp,
            }
    if pure_q:
        return {
            "delegation_required": False, "trigger_reason": "",
            "inline_override": False, "is_pure_question": True, "turn_fingerprint": fp,
        }
    for reason_name, pattern in _EXPLICIT_TRIGGER_PATTERNS:
        if pattern.search(norm_spaces):
            return {
                "delegation_required": True, "trigger_reason": reason_name,
                "inline_override": False, "is_pure_question": False, "turn_fingerprint": fp,
            }
    action_items = sum(1 for line in raw.splitlines() if _MULTI_ITEM_TASK_RE.search(line))
    if action_items >= 2:
        return {
            "delegation_required": True, "trigger_reason": f"multi_item_prompt:{action_items}",
            "inline_override": False, "is_pure_question": False, "turn_fingerprint": fp,
        }
    return {
        "delegation_required": False, "trigger_reason": "",
        "inline_override": False, "is_pure_question": False, "turn_fingerprint": fp,
    }


def is_lightweight_exec_command(command: str) -> bool:
    """Return True only for single lightweight coordinator setup/probe shell commands."""
    cmd = str(command or "").strip()
    if not cmd:
        return True
    sanitized = _HARMLESS_STDERR_RE.sub(" ", cmd).strip()
    if any(tok in sanitized for tok in _HEAVY_SHELL_METACHARS):
        return False
    normalized = _GIT_CALL_OP_RE.sub("git ", sanitized)
    return any(pat.search(normalized) for pat in _LIGHT_CMD_PATTERNS)


def classify_tool_weight(tool_name: str, args: dict[str, Any]) -> str:
    """Classify a tool call as ``exempt``, ``write``, ``light_exec``, or ``heavy_exec``."""
    name = str(tool_name or "").strip().lower()
    if name in _EXEMPT_TOOLS or name.startswith(("omnibus_", "meshworks_")):
        return "exempt"
    if name in _WRITE_TOOLS:
        return "write"
    if name in _EXEC_TOOLS:
        cmd = str(args.get("CommandLine") or args.get("command") or "")
        return "light_exec" if is_lightweight_exec_command(cmd) else "heavy_exec"
    return "exempt"


__all__ = [
    "DEFAULT_INLINE_OVERRIDE_PHRASES",
    "classify_tool_weight",
    "classify_user_turn",
    "is_lightweight_exec_command",
    "is_pure_question",
    "is_subagent_session",
    "load_delegation_policy",
]
