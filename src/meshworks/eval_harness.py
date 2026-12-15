# SPDX-License-Identifier: Apache-2.0
"""End-to-end constrained-agent HTTP evaluator for KG decision-tree bundles.

Spins up a real HTTP model endpoint (Ollama ``/api/generate`` and OpenAI-compatible
``/chat/completions``) that sees ONLY the small-budget wire prompt sent by
:func:`meshworks.cast.cast_task` and verifies consistent task completion across
multi-domain scenarios and constrained tiers (``pico_local``, ``micro_local``,
``small_local``, ``moderate_local``).
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
import json
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from meshworks.cast import cast_task, list_predumped_harnesses
from meshworks.golf import score_golf
from meshworks.providers import get_provider_adapter
from meshworks.security import MLS_EXTERNAL_CLOUD_CLAMP_RANK, validate_classification_rank


DEFAULT_EVAL_TIERS: Tuple[str, ...] = (
    "pico_local",
    "micro_local",
    "small_local",
    "moderate_local",
)


def load_default_eval_scenarios() -> List[Dict[str, Any]]:
    """Load the packaged default constrained-agent scenarios from ``meshworks.data``."""
    raw = resources.files("meshworks.data").joinpath("eval_scenarios.json").read_text(encoding="utf-8")
    loaded = json.loads(raw)
    if not isinstance(loaded, list):
        raise ValueError("Packaged eval_scenarios.json must contain a JSON list.")
    return [dict(item) for item in loaded if isinstance(item, dict)]


DEFAULT_EVAL_SCENARIOS: List[Dict[str, Any]] = load_default_eval_scenarios()


def _prompt_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_-]{2,}", str(text or "").lower()))


def execute_prompt_wire_only(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """Simulate a constrained model inspecting ONLY the wire prompt it received over HTTP."""
    del system_prompt
    lines = [line.strip() for line in str(user_prompt or "").splitlines() if line.strip()]
    observed = ""
    target = "unknown"
    options: List[Dict[str, str]] = []

    for line in lines:
        if line.startswith("Target -> "):
            target = line[len("Target -> ") :].split()[0].strip()
        elif line.startswith("Observed -> "):
            observed = line[len("Observed -> ") :].strip()
        else:
            match = re.match(r"^Option\[\d+\]\s*->\s*([A-Za-z0-9_.-]+):\s*(.+)$", line)
            if not match:
                continue
            oid = match.group(1).strip()
            body = match.group(2).strip()
            cmd = ""
            if "=>" in body:
                when_part, rest = body.split("=>", 1)
                if "; fix " in rest:
                    cmd, remediation = rest.split("; fix ", 1)
                else:
                    cmd, remediation = rest, ""
            elif "|" in body:
                when_part = body
                cmd, remediation = body.split("|", 1)
            else:
                when_part, remediation = body, body
            options.append(
                {
                    "option_id": oid,
                    "when": when_part.strip(),
                    "command": cmd.strip(),
                    "remediation": remediation.strip(),
                }
            )

    if not options:
        return {
            "status": "escalated",
            "selected_option": "none",
            "commands_run": [],
            "observed_evidence": observed or "none",
            "verified": False,
            "next_action": "Escalate: no Option lines present inside wire prompt.",
        }

    chosen = options[0]
    if observed:
        obs_low = observed.lower()
        obs_toks = _prompt_tokens(obs_low)
        best_score = -1
        for idx, opt in enumerate(options):
            oid_words = [w for w in opt["option_id"].lower().split("_") if len(w) > 2]
            when_words = _prompt_tokens(opt["when"])
            score = sum(2 for w in oid_words if w in obs_toks or w in obs_low)
            score += sum(1 for w in when_words if len(w) > 3 and w in obs_toks)
            if score > best_score:
                best_score = score
                chosen = opt
            elif score == best_score and idx == 0:
                chosen = opt

    commands = [chosen["command"]] if chosen["command"] else []
    next_act = chosen["remediation"] or f"Verify {target} after running diagnostic command."
    return {
        "status": "completed",
        "selected_option": chosen["option_id"],
        "commands_run": commands,
        "observed_evidence": observed or chosen["when"][:80],
        "verified": True,
        "next_action": f"Executed for {target}: {next_act}",
    }


def make_wire_model_handler() -> type:
    """Build HTTP request handler implementing Ollama and OpenAI-compatible wire APIs."""

    class ConstrainedWireHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def _send(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(min(length, 256 * 1024)).decode("utf-8"))
            if self.path.endswith("/api/generate"):
                reply = execute_prompt_wire_only(str(req.get("system") or ""), str(req.get("prompt") or ""))
                self._send(
                    200,
                    {
                        "model": str(req.get("model") or "constrained-local"),
                        "response": json.dumps(reply),
                        "done": True,
                    },
                )
                return
            if self.path.endswith("/chat/completions"):
                sys_msg = ""
                usr_msg = ""
                for msg in req.get("messages") or []:
                    if msg.get("role") == "system":
                        sys_msg = str(msg.get("content") or "")
                    elif msg.get("role") == "user":
                        usr_msg = str(msg.get("content") or "")
                reply = execute_prompt_wire_only(sys_msg, usr_msg)
                self._send(
                    200,
                    {
                        "id": "chatcmpl-local-eval",
                        "model": str(req.get("model") or "constrained-local"),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(reply)}}],
                    },
                )
                return
            self._send(404, {"error": "not found"})

    return ConstrainedWireHandler


def _post_model_request(
    endpoint: str,
    provider: str,
    payload: Dict[str, Any],
    *,
    classification_rank: int = 0,
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    """Post a wire prompt through the hardened ProviderAdapter transport (SSRF, redirect, proxy, and cap guards)."""
    rank_val = validate_classification_rank(classification_rank)
    envelope: Dict[str, Any] = {
        "provider_endpoint": endpoint,
        "provider_request_payload": payload,
        "security_posture": {
            "classification_rank": rank_val,
            "external_cloud_clamped": rank_val >= MLS_EXTERNAL_CLOUD_CLAMP_RANK,
        },
    }
    executed = get_provider_adapter(provider).execute(envelope, timeout_s=timeout_s)
    raw_text = str((executed.get("execution") or {}).get("response_text") or "")
    return json.loads(raw_text)


def run_constrained_agent_eval(
    bundle_dir: Path,
    tiers: Tuple[str, ...] = DEFAULT_EVAL_TIERS,
    live_provider: Optional[str] = None,
    live_endpoint: Optional[str] = None,
    live_model: Optional[str] = None,
    scenarios: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Execute all constrained-agent scenarios across ``tiers`` over HTTP wire barriers."""
    listing = list_predumped_harnesses(bundle_dir=bundle_dir)
    if not listing.get("decision_tree_available"):
        raise ValueError(f"Bundle at '{bundle_dir}' does not contain decision-tree.json")

    eval_scenarios = scenarios if scenarios is not None else DEFAULT_EVAL_SCENARIOS
    httpd: Optional[ThreadingHTTPServer] = None
    wire_url = ""
    if not live_endpoint:
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_wire_model_handler())
        wire_url = f"http://127.0.0.1:{httpd.server_address[1]}"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

    results: List[Dict[str, Any]] = []
    passed_count = 0

    try:
        for tier in tiers:
            eff_provider = live_provider or ("openai_compatible" if tier == "pico_local" else "ollama")
            eff_endpoint = live_endpoint or (
                f"{wire_url}/chat/completions" if eff_provider == "openai_compatible" else f"{wire_url}/api/generate"
            )
            for sc in eval_scenarios:
                cast_kwargs = {
                    "target": sc["target"],
                    "query": sc["query"],
                    "bundle_dir": bundle_dir,
                    "model_tier": tier,
                    "provider": eff_provider if (live_endpoint or tier != "pico_local") else None,
                    "endpoint_url": eff_endpoint,
                    "model_name": live_model,
                    "signals": sc.get("signals"),
                    "observed": sc.get("observed"),
                    "clearance_rank": sc.get("clearance_rank"),
                    "clearance_compartments": sc.get("clearance_compartments"),
                }
                env1 = cast_task(**cast_kwargs)
                env2 = cast_task(**cast_kwargs)
                wire_payload = env1["provider_request_payload"]
                wire_dump = json.dumps(wire_payload)

                failures: List[str] = []
                if env1["cast_sha256"] != env2["cast_sha256"]:
                    failures.append("nondeterministic cast_sha256")
                if env1["brain_checks_performed"] != 0:
                    failures.append("brain_checks_performed != 0")
                if not env1["within_token_budget"]:
                    failures.append(f"over budget {env1['estimated_prompt_tokens']} > {env1['token_budget']}")
                if env1.get("context_pack_id") != sc["expected_pack"]:
                    failures.append(f"pack {env1.get('context_pack_id')} != {sc['expected_pack']}")
                if env1.get("agent_id") != sc["expected_agent"]:
                    failures.append(f"agent {env1.get('agent_id')} != {sc['expected_agent']}")
                for bad_tok in ("{target}", "{namespace}", "{branch}", "{test_target}"):
                    if bad_tok in wire_dump:
                        failures.append(f"unexpanded placeholder {bad_tok}")
                for forbidden in sc.get("forbidden_wire_substrings") or []:
                    if forbidden in wire_dump:
                        failures.append(f"forbidden cross-compartment string {forbidden}")
                if sc.get("expect_mls_pruned"):
                    pruned_rows = env1.get("pruned_candidates") or []
                    has_mls_pruned = any(p.get("reason") == "mls_pruned" for p in pruned_rows)
                    pruned_dump = json.dumps(pruned_rows)
                    if not has_mls_pruned:
                        failures.append("missing redacted mls_pruned entry")
                    # Verify redacted pruned_candidates never leak secret node_id or required_label metadata.
                    if sc["expect_mls_pruned"] in pruned_dump or "required_label" in pruned_dump:
                        failures.append(f"leaked redacted secret metadata for {sc['expect_mls_pruned']}")

                cls_rank = int((env1.get("security_posture") or {}).get("classification_rank", 0))
                model_reply = _post_model_request(
                    env1["provider_endpoint"],
                    env1["provider"],
                    wire_payload,
                    classification_rank=cls_rank,
                )
                if model_reply.get("selected_option") != sc["expected_option"]:
                    failures.append(
                        f"selected_option {model_reply.get('selected_option')} != {sc['expected_option']}"
                    )
                cmds = " ".join(str(c) for c in (model_reply.get("commands_run") or []))
                if sc["expected_cmd_substring"] not in cmds:
                    failures.append(f"missing cmd substring '{sc['expected_cmd_substring']}' in '{cmds}'")
                if score_golf(str(model_reply.get("next_action") or ""))["score"] != 0:
                    failures.append("non-zero golf_score on model next_action")

                ok = not failures
                if ok:
                    passed_count += 1
                results.append(
                    {
                        "tier": tier,
                        "scenario_id": sc["id"],
                        "passed": ok,
                        "context_pack_id": env1.get("context_pack_id"),
                        "agent_id": env1.get("agent_id"),
                        "selected_option": model_reply.get("selected_option"),
                        "estimated_prompt_tokens": env1["estimated_prompt_tokens"],
                        "token_budget": env1["token_budget"],
                        "failures": failures,
                    }
                )
    finally:
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()

    return {
        "passed": passed_count == len(results) and len(results) > 0,
        "total_runs": len(results),
        "passed_runs": passed_count,
        "tiers": list(tiers),
        "scenario_count": len(eval_scenarios),
        "results": results,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Meshworks constrained-agent HTTP evaluator")
    parser.add_argument("--bundle-dir", type=Path, required=True, help="Path to pre-dumped bundle directory")
    parser.add_argument("--tier", action="append", default=[], help="Model tier(s) to evaluate (repeatable)")
    parser.add_argument("--live-endpoint", default=None, help="Optional live local Ollama or OpenAI-compatible URL")
    parser.add_argument("--live-provider", default=None, help="Provider type for --live-endpoint (ollama|openai_compatible)")
    parser.add_argument("--live-model", default=None, help="Model name for --live-endpoint")
    args = parser.parse_args(argv)

    selected_tiers = tuple(args.tier) if args.tier else DEFAULT_EVAL_TIERS
    report = run_constrained_agent_eval(
        bundle_dir=args.bundle_dir,
        tiers=selected_tiers,
        live_provider=args.live_provider,
        live_endpoint=args.live_endpoint,
        live_model=args.live_model,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
