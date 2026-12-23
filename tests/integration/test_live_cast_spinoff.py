# SPDX-License-Identifier: Apache-2.0
"""Integration tests for BRAIN_HOME predumped discovery and live parallel loopback HTTP cast spin-offs."""

from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from meshworks.cast import (
    SPINOFF_BATCH_SCHEMA,
    cast_task,
    execute_cast,
    list_predumped_harnesses,
    main as cast_main,
    spin_off_tasks,
)
from meshworks.models import resolve_external_brain_data_dir, resolve_predumped_bundle_path


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text.replace("\r\n", "\n"))


def _build_synthetic_bundle(bundle_dir: Path, base_url: str) -> None:
    skills_specs = [
        ("co-policy", "Company Policy", "company", 0),
        ("grp-network", "Group Network", "group", 0),
        ("pers-shortcut", "Personal Shortcut", "personal", 0),
        ("proj-service", "Project Service", "project", 30),
    ]
    manifest_skills = []
    for sid, name, tier, rank in skills_specs:
        anchor_rel = f"skills/{sid}/references/context_anchor.json"
        anchor_doc = {
            "schema_version": "brain-context-anchor/v1",
            "skills_mode": "predumped_standalone",
            "runtime_brain_checks_required": 0,
            "skill_id": sid,
            "name": name,
            "source_tier": tier,
            "version": "1.0.0",
            "category": "platform",
            "classification_rank": rank,
            "compartments": ["project:demo"] if tier == "project" else [],
            "keywords": [sid, tier],
            "target_placeholder": "{target}",
            "default_playbook": f"skill-{sid}",
            "subgraph_slice": {"nodes": {}, "edges": []},
            "jev_anchors": [],
            "command_templates": [f"echo check {sid} {{target}}"],
            "verification_checks": ["Confirm target reports Ready."],
            "stop_conditions": ["Never query Brain at runtime."],
        }
        _write_lf(bundle_dir / anchor_rel, json.dumps(anchor_doc, indent=2))
        manifest_skills.append(
            {
                "id": sid,
                "name": name,
                "source_tier": tier,
                "version": "1.0.0",
                "category": "platform",
                "description": f"Synthetic {tier} skill",
                "classification_rank": rank,
                "keywords": [sid, tier],
                "default_playbook": f"skill-{sid}",
                "skill_md_path": f"skills/{sid}/SKILL.md",
                "context_anchor_path": anchor_rel,
                "estimated_anchor_tokens": 90,
            }
        )

    cast_models = {
        "schema_version": "meshworks-cast-models/v2",
        "default_tier": "small_local",
        "fallback_chain": ["small_local", "micro_local", "zero_token_cutoff"],
        "tiers": {
            "small_local": {
                "rank": 32,
                "provider": "ollama",
                "model_name": "synthetic-local:4b",
                "base_url": base_url,
                "cost_per_1k_usd": 0.0,
                "max_prompt_tokens": 400,
                "num_predict": 128,
                "requires_credential": False,
                "credential_env": None,
                "llm_inference_required": True,
            },
            "micro_local": {
                "rank": 20,
                "provider": "openai_compatible",
                "model_name": "synthetic-micro:1b",
                "base_url": f"{base_url}/v1",
                "cost_per_1k_usd": 0.0,
                "max_prompt_tokens": 280,
                "num_predict": 96,
                "requires_credential": False,
                "credential_env": None,
                "llm_inference_required": True,
            },
        },
    }
    _write_lf(bundle_dir / "cast-models.json", json.dumps(cast_models, indent=2))

    manifest_doc = {
        "schema_version": "brain-predumped-bundle/v1",
        "skills_mode": "predumped_standalone",
        "runtime_brain_checks_required": 0,
        "project_id": "demo-repo",
        "scopes_loaded": ["company", "group", "personal", "project", "jev_graphify"],
        "scope_counts": {"company": 1, "group": 1, "personal": 1, "project": 1, "jev_graphify": 1},
        "winning_tier_counts": {"company": 1, "group": 1, "personal": 1, "project": 1},
        "overridden_skills": [],
        "graph_revision": "abc123def456",
        "skills": manifest_skills,
    }
    _write_lf(bundle_dir / "bundle-manifest.json", json.dumps(manifest_doc, indent=2))


class LiveCastSpinOffIntegrationTests(unittest.TestCase):
    """Verify BRAIN_HOME predumped discovery and concurrent HTTP/cutoff execution over loopback."""

    def test_brain_home_discovery_and_live_parallel_spinoff(self) -> None:
        requests_seen: list[tuple[str, dict]] = []
        headers_seen: list[dict[str, str]] = []
        lock = threading.Lock()

        class _MockHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw) if raw else {}
                with lock:
                    requests_seen.append((self.path, body))
                    headers_seen.append(dict(self.headers))
                if self.path == "/redirect/api/generate":
                    self.send_response(302)
                    self.send_header("Location", "/api/generate")
                    self.end_headers()
                    return
                if self.path == "/api/generate":
                    resp = {
                        "response": f"Observed OK for {body.get('model')}",
                        "prompt_eval_count": 42,
                        "eval_count": 12,
                    }
                elif self.path == "/v1/chat/completions":
                    resp = {
                        "choices": [{"message": {"content": f"OpenAI OK for {body.get('model')}"}}],
                        "usage": {"prompt_tokens": 35, "completion_tokens": 9},
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: object) -> None:
                del format, args

        server = HTTPServer(("127.0.0.1", 0), _MockHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                home = root / "brain-home"
                custom_data = root / "custom-data"
                bundle_dir = custom_data / "predumped_bundle"
                _build_synthetic_bundle(bundle_dir, base_url)
                _write_lf(home / "config.json", json.dumps({"data_dir": str(custom_data)}))

                with patch.dict(os.environ, {"OMNIBUS_HOME": "", "OMNIBUS_DATA_DIR": "", "BRAIN_HOME": str(home)}, clear=False):
                    self.assertEqual(resolve_external_brain_data_dir(), custom_data)
                with patch.dict(os.environ, {"OMNIBUS_HOME": str(home), "BRAIN_HOME": ""}, clear=False):
                    self.assertEqual(resolve_external_brain_data_dir(), custom_data)
                    self.assertEqual(resolve_predumped_bundle_path(), bundle_dir)
                    # Verify explicit sandboxed environ without home keys stays isolated from host ~/.brain.
                    isolated_data = resolve_external_brain_data_dir(environ={"GEMINI_API_KEY": "placeholder"})
                    self.assertNotEqual(isolated_data, custom_data)
                    self.assertNotEqual(isolated_data, Path.home() / ".brain" / "data")

                    listed = list_predumped_harnesses()
                    self.assertEqual(listed["brain_checks_performed"], 0)
                    self.assertEqual(listed["scopes_loaded"], ["company", "group", "personal", "project", "jev_graphify"])
                    self.assertEqual(listed["skill_count"], 4)

                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = cast_main(
                            [
                                "--execute",
                                "--max-workers", "4",
                                "--rank", "30",
                                "--compartments", "project:demo",
                                "--spin-task", "svc-a::co-policy::check co-policy",
                                "--spin-task", "svc-b::grp-network::check grp-network",
                                "--spin-task", "svc-c::pers-shortcut::check pers-shortcut",
                                "--spin-task", "svc-d::proj-service::check proj-service",
                            ]
                        )
                    self.assertEqual(rc, 0)
                    batch = json.loads(buf.getvalue())
                    self.assertEqual(batch["schema_version"], SPINOFF_BATCH_SCHEMA)
                    self.assertEqual(batch["task_count"], 4)
                    self.assertEqual(batch["succeeded_count"], 4)
                    self.assertEqual(batch["failed_count"], 0)
                    self.assertEqual(batch["brain_checks_performed"], 0)
                    self.assertEqual(batch["scopes_exercised"], ["company", "group", "personal", "project"])
                    for row in batch["results"]:
                        self.assertEqual(row["execution"]["status"], "completed")
                        self.assertEqual(row["execution"]["http_status"], 200)
                        self.assertIn("Observed OK", row["execution"]["response_text"])

                    oai_batch = spin_off_tasks(
                        [{"target": "svc-oai", "skill_id": "grp-network", "query": "network"}],
                        model_tier="micro_local",
                    )
                    self.assertEqual(oai_batch["succeeded_count"], 1)
                    self.assertIn("OpenAI OK", oai_batch["results"][0]["execution"]["response_text"])

                    # Deterministic cutoff executes with zero HTTP calls.
                    before_count = len(requests_seen)
                    cutoff_env = cast_task(target="svc-cut", skill_id="co-policy", model_tier="zero_token_cutoff")
                    cutoff_res = execute_cast(cutoff_env)
                    self.assertEqual(cutoff_res["execution"]["status"], "completed_cutoff")
                    self.assertEqual(len(requests_seen), before_count)

                    # Rank-30 project skill clamps explicit external cloud endpoint.
                    with self.assertRaises(PermissionError):
                        cast_task(
                            target="svc-proj",
                            skill_id="proj-service",
                            provider="openai_compatible",
                            endpoint_url="https://api.example.com/v1",
                        )

                    # Redirects fail closed.
                    redir_env = cast_task(target="svc-redir", skill_id="co-policy", endpoint_url=f"{base_url}/redirect")
                    with self.assertRaises(PermissionError):
                        execute_cast(redir_env)

                    # Custom credential_env propagates cleanly on loopback Ollama cast.
                    custom_cfg = root / "custom-models.json"
                    cfg_doc = json.loads((bundle_dir / "cast-models.json").read_text(encoding="utf-8"))
                    cfg_doc["tiers"]["small_local"]["credential_env"] = "CUSTOM_OLLAMA_AUTH"
                    _write_lf(custom_cfg, json.dumps(cfg_doc, indent=2))
                    cred_env = cast_task(target="svc-cred", skill_id="co-policy", models_config_path=custom_cfg)
                    self.assertEqual(cred_env.get("credential_env"), "CUSTOM_OLLAMA_AUTH")
                    cred_res = execute_cast(cred_env, environ={"CUSTOM_OLLAMA_AUTH": "loopback-proxy-secret"})
                    self.assertEqual(cred_res["execution"]["http_status"], 200)
                    self.assertEqual(headers_seen[-1].get("Authorization"), "Bearer loopback-proxy-secret")

                    # Subprocess zero-brain_engine import isolation check.
                    probe = (
                        f"import sys; sys.path.insert(0, {str(SRC_ROOT)!r}); "
                        "sys.modules['brain_engine'] = None; sys.modules['engine'] = None; "
                        "import meshworks.cast as ch; "
                        "from meshworks.trainer import train_per_request_archetypes; "
                        "data = ch.list_predumped_harnesses(); "
                        "assert data['available'] and data['brain_checks_performed'] == 0 "
                        "and 'project' in data['scopes_loaded']; "
                        "assert train_per_request_archetypes(env_zone='workstation')['system1_curriculum_verified']"
                    )
                    proc = subprocess.run(
                        [sys.executable, "-c", probe],
                        cwd=str(REPO_ROOT),
                        env={**os.environ, "BRAIN_HOME": str(home)},
                        capture_output=True,
                        text=True,
                        timeout=15,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
