# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for ``meshworks-cast`` (``python -m meshworks.cast``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from meshworks.bundle_loader import list_predumped_harnesses
from meshworks.models import list_cast_model_profiles


def _parse_spin_task_arg(raw_spec: str) -> Dict[str, Any]:
    parts = [segment.strip() for segment in str(raw_spec or "").split("::")]
    if len(parts) == 2 and parts[0]:
        return {"target": parts[0], "query": parts[1] or parts[0]}
    # Support optional middle skill_id slot as target::skill_id::query.
    if len(parts) == 3 and parts[0]:
        return {"target": parts[0], "skill_id": parts[1] or None, "query": parts[2] or parts[0]}
    raise ValueError(
        f"Invalid --spin-task specification '{raw_spec}'. Expected 'target::query' or 'target::skill_id::query'."
    )


def main(argv: Optional[List[str]] = None) -> int:
    """Run the ``meshworks-cast`` command-line interface."""
    from meshworks.cast import cast_task, execute_cast, spin_off_tasks

    parser = argparse.ArgumentParser(description="Meshworks zero-Brain configurable cast harness")
    parser.add_argument("--target", default=None, help="Target workload or resource identifier to bind into cast")
    parser.add_argument("--skill", default=None, help="Optional explicit skill ID from predumped bundle")
    parser.add_argument("--query", default=None, help="Optional operational query to select skill harness")
    parser.add_argument("--bundle-dir", type=Path, default=None, help="Override path to predumped_bundle directory")
    parser.add_argument("--tier", default=None, help="Configured cast tier ID (e.g. small_local, hydrogen, micro_local, pico_local, zero_token_cutoff)")
    parser.add_argument("--provider", default=None, help="Override provider adapter (ollama, openai_compatible, gemini, deterministic_cutoff)")
    parser.add_argument("--model", default=None, help="Override model name for the selected tier")
    parser.add_argument("--endpoint", default=None, help="Override provider HTTP/local endpoint URL")
    parser.add_argument("--models-config", type=Path, default=None, help="Path to custom cast-models.json registry overlay")
    parser.add_argument("--env-zone", default=None, help="Execution network enclave zone")
    parser.add_argument("--service-cutoff", action="store_true", help="Simulate upstream service cutoff")
    parser.add_argument("--quota-exhausted", action="store_true", help="Simulate token exhaustion")
    parser.add_argument("--unavailable-provider", action="append", default=[], help="Mark a provider unavailable")
    parser.add_argument("--max-cost-usd", type=float, default=None, help="Maximum allowed USD cost per 1K budget")
    parser.add_argument("--signal", action="append", default=[], help="Decision tree signal as key=val")
    parser.add_argument("--agent", default=None, help="Override agent profile id from decision tree")
    parser.add_argument("--pack", default=None, help="Override context pack id from decision tree")
    parser.add_argument("--observed", default=None, help="Optional concise observed telemetry line")
    parser.add_argument("--rank", type=int, default=None, help="Caller MLS clearance rank")
    parser.add_argument("--compartments", default="", help="Comma-separated caller MLS compartments")
    parser.add_argument("--execute", action="store_true", help="Send cast payloads to configured provider endpoint")
    parser.add_argument("--spin-task", action="append", default=[], help="Parallel task spec 'target::query' or 'target::skill_id::query'")
    parser.add_argument("--max-workers", type=int, default=4, help="Max concurrent workers for --spin-task batches")
    parser.add_argument("--ca-bundle", type=Path, default=None, help="Optional custom TLS CA bundle path")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP request timeout seconds when --execute is set")
    parser.add_argument("--list", action="store_true", help="List available predumped skill harnesses")
    parser.add_argument("--list-models", action="store_true", help="List configured cast model tiers and readiness")
    args = parser.parse_args(argv)

    if args.list_models:
        print(json.dumps(list_cast_model_profiles(bundle_dir=args.bundle_dir, models_config_path=args.models_config), indent=2))
        return 0
    if args.list:
        print(json.dumps(list_predumped_harnesses(bundle_dir=args.bundle_dir), indent=2))
        return 0

    parsed_signals = {
        sk.strip(): sv.strip()
        for sig_item in (args.signal or [])
        if "=" in str(sig_item)
        for sk, sv in [str(sig_item).split("=", 1)]
    }
    c_comps = [c.strip() for c in str(args.compartments or "").split(",") if c.strip()] or None
    common_kwargs: Dict[str, Any] = {
        "bundle_dir": args.bundle_dir,
        "model_name": args.model,
        "model_tier": args.tier,
        "provider": args.provider,
        "endpoint_url": args.endpoint,
        "models_config_path": args.models_config,
        "env_zone": args.env_zone,
        "service_cutoff": bool(args.service_cutoff),
        "quota_exhausted": bool(args.quota_exhausted),
        "unavailable_providers": list(args.unavailable_provider or []),
        "max_cost_per_1k_usd": args.max_cost_usd,
        "signals": parsed_signals or None,
        "agent_id": args.agent,
        "context_pack_id": args.pack,
        "observed": args.observed,
        "clearance_rank": args.rank,
        "clearance_compartments": c_comps,
    }

    if args.spin_task:
        batch = spin_off_tasks(
            [_parse_spin_task_arg(raw) for raw in args.spin_task],
            max_workers=int(args.max_workers),
            execute=bool(args.execute),
            timeout_s=float(args.timeout),
            ca_bundle=args.ca_bundle,
            **common_kwargs,
        )
        print(json.dumps(batch, indent=2))
        return 0 if batch["failed_count"] == 0 else 1

    if not args.target:
        print(json.dumps(list_predumped_harnesses(bundle_dir=args.bundle_dir), indent=2))
        return 2

    envelope = cast_task(target=args.target, skill_id=args.skill, query=args.query, **common_kwargs)
    if args.execute:
        envelope = execute_cast(envelope, timeout_s=float(args.timeout), ca_bundle=args.ca_bundle)
    print(json.dumps(envelope, indent=2))
    return 0
