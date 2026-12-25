# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib task casting orchestrator delegating model routing and execution to Meshworks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from meshworks.cast import cast_task, execute_cast
from meshworks.models import resolve_cast_model_profile
from meshworks.security import MLS_EXTERNAL_CLOUD_CLAMP_RANK, validate_classification_rank


def _resolve_rank(*, classification_rank: int | None = None, security_label: Any = None) -> int:
    """Resolve and validate a non-negative integer MLS rank from explicit rank or duck-typed label."""
    if classification_rank is not None:
        return validate_classification_rank(classification_rank)
    if security_label is not None:
        return validate_classification_rank(getattr(security_label, "rank", 0))
    return 0


def select_safe_cast_tier(
    *,
    requested_tier: str | None = None,
    security_label: Any = None,
    classification_rank: int | None = None,
    config_path: Path | None = None,
    env_zone: str | None = None,
) -> dict[str, Any]:
    """Resolve a v2 cast profile via ``meshworks.models`` with native MLS rank clamping."""
    rank = _resolve_rank(classification_rank=classification_rank, security_label=security_label)
    resolved = resolve_cast_model_profile(
        requested_tier,
        models_config_path=config_path,
        classification_rank=rank,
        env_zone=env_zone,
    )
    selected_tier = str(resolved.get("tier") or resolved.get("tier_id") or "small_local")
    resolution = (
        resolved.get("model_resolution")
        if isinstance(resolved.get("model_resolution"), dict)
        else {}
    )
    # Mark clamped when the resolver reports clamping explicitly or downgraded a sensitive request.
    clamped = bool(
        resolved.get("mls_clamped")
        or resolution.get("downgrade_reason") == "mls_external_cloud_clamped"
        or (requested_tier and selected_tier != requested_tier and rank >= MLS_EXTERNAL_CLOUD_CLAMP_RANK)
    )
    return {
        "tier": selected_tier,
        "profile": resolved,
        "clamped_by_mls": clamped,
        "original_tier": requested_tier or selected_tier,
    }


def dispatch_task_cast(
    *,
    target: str,
    prompt: str,
    tier: str | None = None,
    security_label: Any = None,
    classification_rank: int | None = None,
    config_path: Path | None = None,
    bundle_dir: Path | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Build a Meshworks cast envelope with MLS clamping and optionally execute it."""
    rank = _resolve_rank(classification_rank=classification_rank, security_label=security_label)
    selection = select_safe_cast_tier(
        requested_tier=tier,
        classification_rank=rank,
        config_path=config_path,
    )
    envelope = cast_task(
        target=target,
        query=prompt,
        model_tier=selection["tier"],
        models_config_path=config_path,
        bundle_dir=bundle_dir,
        classification_rank=rank,
    )
    result: dict[str, Any] = {
        "selection": selection,
        "envelope": envelope,
        "executed": False,
    }
    if not dry_run:
        result["execution"] = execute_cast(envelope)
        result["executed"] = True
    return result


__all__ = ["dispatch_task_cast", "select_safe_cast_tier"]
