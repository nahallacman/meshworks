# SPDX-License-Identifier: Apache-2.0
"""Return-by-pointer compact handoff contract and zero-spike context-cliff validator."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlsplit

from meshworks.prompt_packer import estimate_tokens as _prompt_estimate_tokens
from meshworks.security import is_blocked_metadata_host, is_blocked_ssrf_ip, is_valid_host


POINTER_HANDOFF_SCHEMA = "2.0-meshworks-pointer-handoff"

LONG_CONTEXT_CLIFF_TOKENS = 200_000
DEFAULT_MAX_POINTER_SUMMARY_TOKENS = 400
DEFAULT_POINTER_HANDOFF_TOKENS = 256

_SAFE_POINTER_SCHEMES = frozenset({"artifact", "file", "https", "http", "gs", "s3"})
_FORBIDDEN_INLINE_KEYS = frozenset(
    {"inline_payload", "raw_payload", "raw_content", "full_text", "raw_logs"}
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


def require_non_negative_int(value: Any, name: str) -> int:
    """Validate that ``value`` is a non-negative integer (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def estimate_handoff_tokens(text: Optional[str]) -> int:
    """Estimate tokens for trimmed handoff text using ``meshworks.prompt_packer.estimate_tokens``."""
    cleaned = str(text or "").strip()
    return _prompt_estimate_tokens(cleaned) if cleaned else 0


def _validate_pointer_ref(pointer_ref: str) -> Optional[str]:
    """Validate out-of-band pointer URI or repo-relative artifact path (fail-closed)."""
    cleaned = str(pointer_ref or "").strip()
    if not cleaned:
        return "missing_pointer_ref"
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return "control_chars_in_pointer_ref"
    if len(cleaned) > 512:
        return "pointer_ref_too_long"

    if cleaned.lower().startswith("data:"):
        return "inline_data_uri_forbidden"

    if "://" in cleaned:
        parsed = urlsplit(cleaned)
        scheme = parsed.scheme.lower()
        if scheme not in _SAFE_POINTER_SCHEMES:
            return f"unsupported_pointer_scheme:{scheme}"
        if (
            parsed.username is not None
            or parsed.password is not None
            or "@" in parsed.netloc
            or "\\" in parsed.netloc
        ):
            return "embedded_url_credentials_forbidden"
        if ".." in parsed.path.split("/"):
            return "pointer_path_traversal_forbidden"
        if scheme in {"http", "https"}:
            host = (parsed.hostname or "").strip().lower().strip("[]").rstrip(".")
            if not host or not is_valid_host(host) or is_blocked_metadata_host(host) or is_blocked_ssrf_ip(host):
                return "blocked_pointer_host"
        return None

    normalized = cleaned.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    if ".." in parts:
        return "pointer_path_traversal_forbidden"
    return None


def validate_pointer_handoff(
    handoff: Mapping[str, Any],
    *,
    max_summary_tokens: int = DEFAULT_MAX_POINTER_SUMMARY_TOKENS,
    primary_context_tokens: int = 0,
    cliff_threshold_tokens: int = LONG_CONTEXT_CLIFF_TOKENS,
) -> Dict[str, Any]:
    """Validate a return-by-pointer compact handoff envelope to prevent prompt token spikes."""
    if not isinstance(handoff, Mapping):
        raise TypeError(f"handoff must be a Mapping, got {type(handoff).__name__}")
    max_tok = require_non_negative_int(max_summary_tokens, "max_summary_tokens")
    primary_ctx = require_non_negative_int(primary_context_tokens, "primary_context_tokens")
    cliff_tok = require_non_negative_int(cliff_threshold_tokens, "cliff_threshold_tokens")

    violations: List[str] = []

    schema = str(handoff.get("schema_version") or "").strip()
    if schema != POINTER_HANDOFF_SCHEMA:
        violations.append(f"invalid_schema_version:{schema or 'missing'}")

    task_id = str(handoff.get("task_id") or "").strip()
    if not task_id or not _SAFE_TASK_ID_RE.match(task_id):
        violations.append("invalid_or_missing_task_id")

    pointer_ref = str(handoff.get("pointer_uri") or handoff.get("artifact_ref") or "").strip()
    ptr_err = _validate_pointer_ref(pointer_ref)
    if ptr_err:
        violations.append(ptr_err)

    digest = handoff.get("digest_sha256")
    if digest is not None and str(digest).strip() != "":
        if not _SHA256_HEX_RE.match(str(digest).strip()):
            violations.append("invalid_digest_sha256")

    for forbidden_key in sorted(_FORBIDDEN_INLINE_KEYS):
        if forbidden_key in handoff and handoff[forbidden_key] not in (None, "", [], {}):
            violations.append(f"forbidden_inline_blob:{forbidden_key}")

    summary = handoff.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        violations.append("missing_summary")
        estimated_summary_tok = 0
    else:
        estimated_summary_tok = estimate_handoff_tokens(summary)

    declared_raw = handoff.get("summary_tokens")
    if declared_raw is not None:
        try:
            declared_summary_tok = require_non_negative_int(declared_raw, "summary_tokens")
        except ValueError:
            violations.append("invalid_summary_tokens")
            declared_summary_tok = max_tok + 1
    else:
        declared_summary_tok = estimated_summary_tok

    # Fail closed against under-reported declared token counts.
    effective_summary_tok = max(estimated_summary_tok, declared_summary_tok)

    raw_offloaded_tok = handoff.get("offloaded_tokens", 0)
    try:
        offloaded_tok = require_non_negative_int(raw_offloaded_tok, "offloaded_tokens")
    except ValueError:
        violations.append("invalid_offloaded_tokens")
        offloaded_tok = 0

    if effective_summary_tok > max_tok:
        violations.append("handoff_token_budget_exceeded")

    if offloaded_tok > max_tok and effective_summary_tok >= offloaded_tok:
        violations.append("non_compacting_handoff")

    if cliff_tok > 0 and primary_ctx <= cliff_tok and (primary_ctx + effective_summary_tok) > cliff_tok:
        violations.append("cliff_crossing_blocked")

    compaction_ratio = (
        round(1.0 - (float(effective_summary_tok) / float(offloaded_tok)), 6)
        if offloaded_tok > 0
        else 0.0
    )

    return {
        "valid": len(violations) == 0,
        "violations": violations,
        "task_id": task_id,
        "pointer_uri": pointer_ref,
        "estimated_summary_tokens": estimated_summary_tok,
        "declared_summary_tokens": declared_summary_tok,
        "effective_summary_tokens": effective_summary_tok,
        "max_summary_tokens": max_tok,
        "offloaded_tokens": offloaded_tok,
        "compaction_ratio": compaction_ratio,
        "primary_context_after_ingest": primary_ctx + effective_summary_tok,
        "cliff_threshold_tokens": cliff_tok,
    }


def build_pointer_handoff(
    *,
    task_id: str,
    pointer_uri: str,
    summary: str,
    offloaded_tokens: int,
    offloaded_bytes: Optional[int] = None,
    digest_sha256: Optional[str] = None,
    worker_tier: str = "on_prem_openai",
    max_summary_tokens: int = DEFAULT_MAX_POINTER_SUMMARY_TOKENS,
    primary_context_tokens: int = 0,
    cliff_threshold_tokens: int = LONG_CONTEXT_CLIFF_TOKENS,
) -> Dict[str, Any]:
    """Construct and fail-closed-validate a compact return-by-pointer handoff envelope."""
    summary_str = str(summary or "").strip()
    summary_tok = estimate_handoff_tokens(summary_str)
    off_tok = require_non_negative_int(offloaded_tokens, "offloaded_tokens")
    envelope: Dict[str, Any] = {
        "schema_version": POINTER_HANDOFF_SCHEMA,
        "task_id": str(task_id or "").strip(),
        "worker_tier": str(worker_tier or "on_prem_openai").strip(),
        "pointer_uri": str(pointer_uri or "").strip(),
        "summary": summary_str,
        "summary_tokens": summary_tok,
        "offloaded_tokens": off_tok,
    }
    if offloaded_bytes is not None:
        envelope["offloaded_bytes"] = require_non_negative_int(offloaded_bytes, "offloaded_bytes")
    if digest_sha256 is not None:
        envelope["digest_sha256"] = str(digest_sha256).strip()

    check = validate_pointer_handoff(
        envelope,
        max_summary_tokens=max_summary_tokens,
        primary_context_tokens=primary_context_tokens,
        cliff_threshold_tokens=cliff_threshold_tokens,
    )
    if not check["valid"]:
        raise ValueError(f"Pointer handoff rejected: {', '.join(check['violations'])}")
    envelope["compaction_ratio"] = check["compaction_ratio"]
    return envelope


__all__ = [
    "DEFAULT_MAX_POINTER_SUMMARY_TOKENS",
    "DEFAULT_POINTER_HANDOFF_TOKENS",
    "LONG_CONTEXT_CLIFF_TOKENS",
    "POINTER_HANDOFF_SCHEMA",
    "build_pointer_handoff",
    "estimate_handoff_tokens",
    "require_non_negative_int",
    "validate_pointer_handoff",
]
