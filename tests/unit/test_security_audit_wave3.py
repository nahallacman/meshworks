# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Meshworks Wave 3 High security audit findings (MSH-W3-01..08)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from meshworks.airgap import enforce_airgap_socket_trap
from meshworks.curriculum_sandbox import KnowledgeGraphModelTrainer
from meshworks.eval_harness import _post_model_request
from meshworks.graph import KnowledgeGraph
from meshworks.graph_slicer import get_node_slice, get_project_slice
from meshworks.model_catalog import clear_cloud_fields_on_local_override
from meshworks.models import resolve_cast_model_profile
from meshworks.providers import MAX_CAST_RESPONSE_BYTES
from meshworks.trainer import recommend_tier_for_archetype
from meshworks.triage import resolve_incident_triage
from meshworks.workflow import run_workflow
from scripts import check_git_url_credentials as url_guard


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text.replace("\r\n", "\n"))


def _seed_anchor_only_bundle(bundle_dir: Path, classification: object) -> None:
    manifest = {
        "schema_version": "brain-predumped-bundle/v1",
        "skills_mode": "predumped_standalone",
        "skills": [
            {
                "id": "enclave-vault-seal",
                "name": "Enclave Vault Seal",
                "source_tier": "company",
                "version": "1.0.0",
                "category": "security",
                "description": "Seal restricted vault.",
                "keywords": ["enclave", "vault", "seal"],
                "default_playbook": "enclave-vault-seal",
                "context_anchor_path": "skills/enclave-vault-seal/references/context_anchor.json",
            }
        ],
    }
    anchor = {
        "schema_version": "brain-context-anchor/v1",
        "skill_id": "enclave-vault-seal",
        "source_tier": "company",
        "version": "1.0.0",
        "default_playbook": "enclave-vault-seal",
        "description": "Restricted vault sealing runbook.",
        "command_templates": ["vault operator seal {target}"],
        "classification": classification,
    }
    _write_lf(bundle_dir / "bundle-manifest.json", json.dumps(manifest, indent=2) + "\n")
    _write_lf(
        bundle_dir / "skills" / "enclave-vault-seal" / "references" / "context_anchor.json",
        json.dumps(anchor, indent=2) + "\n",
    )


class SecurityAuditWave3Tests(unittest.TestCase):
    """Verify Wave 3 High security audit remediations across MLS, SSRF, and supply-chain guards."""

    def setUp(self) -> None:
        trap = enforce_airgap_socket_trap()
        trap.__enter__()
        self.addCleanup(trap.__exit__, None, None, None)

    def test_msh_w3_01_triage_mls_predumped_anchor_and_central_brain(self) -> None:
        with TemporaryDirectory(prefix="mw-w3-01-") as tmp:
            root = Path(tmp)
            bundle_dir = root / "bundle"
            _seed_anchor_only_bundle(bundle_dir, {"rank": 20, "compartments": ["alpha"]})

            with self.assertRaises(PermissionError):
                resolve_incident_triage(
                    "enclave vault seal",
                    skills_mode="predumped",
                    predumped_bundle_dir=bundle_dir,
                    clearance_rank=0,
                )
            with self.assertRaises(PermissionError):
                resolve_incident_triage(
                    "enclave vault seal",
                    skills_mode="predumped",
                    predumped_bundle_dir=bundle_dir,
                    clearance_rank=30,
                    clearance_compartments=["beta"],
                )

            ok = resolve_incident_triage(
                "enclave vault seal",
                skills_mode="predumped",
                predumped_bundle_dir=bundle_dir,
                clearance_rank=20,
                clearance_compartments=["alpha"],
            )
            self.assertEqual(ok["matched_skill_id"], "enclave-vault-seal")

            malformed_bundle = root / "bad_bundle"
            _seed_anchor_only_bundle(malformed_bundle, None)
            with self.assertRaises(PermissionError):
                resolve_incident_triage(
                    "enclave vault seal",
                    skills_mode="predumped",
                    predumped_bundle_dir=malformed_bundle,
                    clearance_rank=50,
                    clearance_compartments=["alpha"],
                )

            manifest_path = root / "skills-manifest.json"
            _write_lf(
                manifest_path,
                json.dumps(
                    {
                        "skills": [
                            {
                                "id": "deploy-k8s",
                                "name": "Deploy to K8s",
                                "source": "personal",
                                "version": "2.0.0",
                                "category": "platform",
                                "description": "Restricted k8s enrichment",
                                "classification": {"rank": 20, "compartments": ["alpha"]},
                            },
                            {
                                "id": "enclave-key-rotate",
                                "name": "Enclave Key Rotate",
                                "source": "company",
                                "version": "1.0.0",
                                "category": "security",
                                "description": "Rotate classified keys",
                                "classification": {"rank": 30, "compartments": ["alpha"]},
                            },
                        ]
                    }
                ),
            )
            pub_builtin = resolve_incident_triage(
                "deploy k8s rollout",
                enable_live_probes=False,
                brain_manifest_path=manifest_path,
                clearance_rank=0,
            )
            self.assertFalse(pub_builtin["brain_skill_enriched"])
            self.assertIsNone(pub_builtin["brain_skill_tier"])

            pub_dyn = resolve_incident_triage(
                "enclave key rotate",
                enable_live_probes=False,
                brain_manifest_path=manifest_path,
                clearance_rank=20,
                clearance_compartments=["beta"],
            )
            self.assertEqual(pub_dyn["status"], "escalate_no_match")

            auth_dyn = resolve_incident_triage(
                "enclave key rotate",
                enable_live_probes=False,
                brain_manifest_path=manifest_path,
                clearance_rank=30,
                clearance_compartments=["alpha"],
            )
            self.assertEqual(auth_dyn["matched_skill_id"], "enclave-key-rotate")
            self.assertTrue(auth_dyn["brain_skill_enriched"])

    def test_msh_w3_02_workflow_forwards_mls_allowlist_and_params(self) -> None:
        with TemporaryDirectory(prefix="mw-w3-02-") as tmp:
            root = Path(tmp)
            bundle_dir = root / "bundle"
            _seed_anchor_only_bundle(bundle_dir, {"rank": 0, "compartments": []})

            with self.assertRaises(PermissionError):
                run_workflow(
                    "enclave vault seal",
                    skills_mode="predumped",
                    target="vault-01",
                    predumped_bundle_dir=bundle_dir,
                    classification_rank=20,
                    provider="gemini",
                )
            with self.assertRaises(PermissionError):
                run_workflow(
                    "enclave vault seal",
                    skills_mode="predumped",
                    target="vault-01",
                    predumped_bundle_dir=bundle_dir,
                    allowed_providers=["ollama"],
                    provider="openai_compatible",
                )
            with self.assertRaises(PermissionError):
                run_workflow(
                    "enclave vault seal",
                    skills_mode="predumped",
                    target="vault-01",
                    predumped_bundle_dir=bundle_dir,
                    classification_rank=30,
                    clearance_rank=10,
                )

            tree_bundle = root / "tree_bundle"
            fixture = REPO_ROOT / "tests" / "fixtures" / "decision-tree-sample.json"
            _write_lf(tree_bundle / "decision-tree.json", fixture.read_text(encoding="utf-8"))
            wf_param = run_workflow(
                "verify k8s deployment rollout status",
                skills_mode="predumped",
                target="deploy/web",
                predumped_bundle_dir=tree_bundle,
                clearance_rank=10,
                parameters={"namespace": "payments"},
            )
            self.assertEqual(wf_param["cast"]["parameters"]["namespace"], "payments")
            self.assertTrue(any("-n payments" in cmd for cmd in wf_param["result"]["commands"]))

            manifest_path = root / "skills-manifest.json"
            _write_lf(
                manifest_path,
                json.dumps(
                    {
                        "skills": [
                            {
                                "id": "secret-runbook",
                                "name": "Secret Runbook",
                                "source": "company",
                                "version": "1.0.0",
                                "category": "security",
                                "description": "Restricted secret runbook",
                                "classification": {"rank": 30, "compartments": ["alpha"]},
                            }
                        ]
                    }
                ),
            )
            cb_pub = run_workflow(
                "secret runbook",
                brain_manifest_path=manifest_path,
                clearance_rank=0,
            )
            self.assertEqual(cb_pub["triage"]["status"], "escalate_no_match")
            self.assertNotIn("skill:secret-runbook", cb_pub["graph_slice"]["subgraph"]["nodes"])

            cb_auth = run_workflow(
                "secret runbook",
                brain_manifest_path=manifest_path,
                clearance_rank=30,
                clearance_compartments=["alpha"],
            )
            self.assertEqual(cb_auth["triage"]["matched_skill_id"], "secret-runbook")
            self.assertIn("skill:secret-runbook", cb_auth["graph_slice"]["subgraph"]["nodes"])

    def test_msh_w3_03_graph_and_slicer_fail_closed_mls(self) -> None:
        with TemporaryDirectory(prefix="mw-w3-03-") as tmp:
            manifest_path = Path(tmp) / "skills-manifest.json"
            _write_lf(
                manifest_path,
                json.dumps(
                    {
                        "skills": [
                            {
                                "id": "public-skill",
                                "name": "Public Skill",
                                "source": "company",
                                "description": "Public runbook",
                            },
                            {
                                "id": "crown-skill",
                                "name": "Crown Skill",
                                "source": "company",
                                "description": "Restricted runbook",
                                "classification": {"rank": 30, "compartments": ["crown"]},
                            },
                            {
                                "id": "flat-skill",
                                "name": "Flat Skill",
                                "source": "company",
                                "description": "Flat label skill",
                                "classification_rank": 20,
                                "compartments": ["alpha"],
                            },
                        ]
                    }
                ),
            )
            kg = KnowledgeGraph()
            self.assertEqual(kg.load_from_brain_manifest(manifest_path), 3)
            self.assertEqual(kg.nodes["skill:crown-skill"]["classification"], {"rank": 30, "compartments": ["crown"]})
            self.assertEqual(kg.nodes["skill:flat-skill"]["classification_rank"], 20)
            self.assertEqual(kg.nodes["skill:flat-skill"]["compartments"], ["alpha"])

            denied = get_node_slice("skill:crown-skill", kg.to_dict())
            self.assertFalse(denied["found"])
            self.assertEqual(denied["subgraph"]["nodes"], {})

            tier_pub = get_node_slice("tier:company", kg.to_dict())
            self.assertTrue(tier_pub["found"])
            self.assertIn("skill:public-skill", tier_pub["subgraph"]["nodes"])
            self.assertNotIn("skill:crown-skill", tier_pub["subgraph"]["nodes"])
            self.assertNotIn("skill:flat-skill", tier_pub["subgraph"]["nodes"])

            hop_graph = {
                "nodes": {
                    "sys-entry": {"label": "Entry"},
                    "sys-mid": {"label": "Mid", "classification": {"rank": 25}},
                    "sys-leaf": {"label": "Leaf"},
                    "sys-direct": {"label": "Direct"},
                },
                "edges": [
                    {"source": "sys-entry", "target": "sys-mid", "relation": "hops"},
                    {"source": "sys-mid", "target": "sys-leaf", "relation": "hops"},
                    {
                        "source": "sys-entry",
                        "target": "sys-direct",
                        "relation": "secret_link",
                        "classification": {"rank": 25},
                    },
                ],
            }
            pub_hop = get_node_slice("sys-entry", hop_graph, depth=2)
            self.assertEqual(set(pub_hop["subgraph"]["nodes"]), {"sys-entry"})
            self.assertEqual(pub_hop["subgraph"]["edges"], [])

            auth_hop = get_node_slice("sys-entry", hop_graph, depth=2, clearance_rank=30)
            self.assertEqual(set(auth_hop["subgraph"]["nodes"]), {"sys-entry", "sys-mid", "sys-leaf", "sys-direct"})
            self.assertEqual(len(auth_hop["subgraph"]["edges"]), 3)

            catalog = {
                "projects": [
                    {"id": "pub-proj", "name": "public-app", "path": "/dev/public-app"},
                    {
                        "id": "sec-proj",
                        "name": "secret-app",
                        "path": "/dev/secret-app",
                        "classification": {"rank": 30, "compartments": ["crown"]},
                    },
                ],
                "tasks": [
                    {"id": "T-PUB", "project": "public-app", "title": "Public task"},
                    {
                        "id": "T-SEC",
                        "project": "public-app",
                        "title": "Secret task",
                        "classification": {"rank": 20, "compartments": ["alpha"]},
                    },
                ],
                "mrs": [
                    {"id": "M-PUB", "iid": 1, "repo": "public-app", "title": "Public MR"},
                    {
                        "id": "M-SEC",
                        "iid": 2,
                        "repo": "public-app",
                        "title": "Secret MR",
                        "classification": {"rank": 20},
                    },
                ],
            }
            self.assertIsNone(get_project_slice("secret-app", catalog))
            pub_slice = get_project_slice("public-app", catalog)
            self.assertIsNotNone(pub_slice)
            self.assertEqual([t["id"] for t in pub_slice["active_tasks"]], ["T-PUB"])
            self.assertEqual([m["id"] for m in pub_slice["active_mrs"]], ["M-PUB"])

            auth_proj = get_project_slice(
                "secret-app", catalog, clearance_rank=30, clearance_compartments=["crown"]
            )
            self.assertIsNotNone(auth_proj)
            auth_pub = get_project_slice(
                "public-app", catalog, clearance_rank=20, clearance_compartments=["alpha"]
            )
            self.assertEqual([t["id"] for t in auth_pub["active_tasks"]], ["T-PUB", "T-SEC"])
            self.assertEqual([m["id"] for m in auth_pub["active_mrs"]], ["M-PUB", "M-SEC"])

    def test_msh_w3_04_eval_harness_hardened_http_transport(self) -> None:
        with self.assertRaises(ValueError):
            _post_model_request("http://169.254.169.254/latest/meta-data", "ollama", {})
        with self.assertRaises(ValueError):
            _post_model_request("http://metadata.google.internal/computeMetadata/v1", "ollama", {})
        with self.assertRaises(ValueError):
            _post_model_request("file:///etc/passwd", "ollama", {})
        with self.assertRaises(PermissionError):
            _post_model_request(
                "https://api.openai.com/v1/chat/completions",
                "openai_compatible",
                {},
                classification_rank=20,
            )

        class _HardeningHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_POST(self) -> None:
                content_len = int(self.headers.get("Content-Length") or 0)
                if content_len > 0:
                    self.rfile.read(content_len)
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "http://169.254.169.254/latest/meta-data")
                    self.end_headers()
                    return
                if self.path == "/oversized":
                    body = b"x" * (MAX_CAST_RESPONSE_BYTES + 64)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    try:
                        self.wfile.write(body)
                    except OSError:
                        pass
                    return
                reply = json.dumps({"selected_option": "ok_opt"})
                raw = json.dumps({"response": reply, "done": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _HardeningHandler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            with self.assertRaises(PermissionError):
                _post_model_request(f"http://127.0.0.1:{port}/redirect", "ollama", {"prompt": "hi"})
            with self.assertRaises(ValueError):
                _post_model_request(f"http://127.0.0.1:{port}/oversized", "ollama", {"prompt": "hi"})
            with patch.dict(os.environ, {"HTTP_PROXY": "http://203.0.113.10:3128"}):
                ok = _post_model_request(
                    f"http://127.0.0.1:{port}/api/generate",
                    "ollama",
                    {"prompt": "hi"},
                    classification_rank=20,
                )
            self.assertEqual(ok["selected_option"], "ok_opt")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_msh_w3_05_trainer_unclassified_zone_reachability(self) -> None:
        self.assertEqual(
            recommend_tier_for_archetype("novel unknown task", env_zone="workstation", classification_rank=0)[
                "recommended_tier"
            ],
            "carbon_high",
        )
        self.assertEqual(
            recommend_tier_for_archetype("novel unknown task", env_zone="workstation", classification_rank=30)[
                "recommended_tier"
            ],
            "on_prem_openai",
        )
        airgap_rec = recommend_tier_for_archetype("novel unknown task", env_zone="airgapped", classification_rank=0)
        self.assertEqual(airgap_rec["recommended_tier"], "moderate_local")

        ws_local_rec = recommend_tier_for_archetype(
            "novel unknown task", env_zone="workstation_local", classification_rank=0
        )
        self.assertEqual(ws_local_rec["recommended_tier"], "moderate_local")

        airgap_cluster_rec = recommend_tier_for_archetype(
            "novel unknown task", env_zone="airgapped_cluster", classification_rank=0
        )
        self.assertIn(airgap_cluster_rec["recommended_tier"], {"system1_zero_llm", "zero_token_cutoff"})

    def test_msh_w3_06_model_catalog_resets_credential_env_on_provider_switch(self) -> None:
        spec = {
            "provider": "openai_compatible",
            "credential_env": "GEMINI_API_KEY",
            "requires_credential": True,
        }
        clear_cloud_fields_on_local_override(spec, "openai_compatible", "gemini")
        self.assertEqual(spec["credential_env"], "OPENAI_API_KEY")
        self.assertTrue(spec["requires_credential"])

        prof_openai = resolve_cast_model_profile(
            model_tier="carbon_high",
            provider="openai_compatible",
            endpoint_url="https://api.openai.com/v1",
            environ={"OPENAI_API_KEY": "synthetic_openai_val_12345"},
        )
        self.assertEqual(prof_openai["tier_id"], "carbon_high")
        self.assertEqual(prof_openai["credential_env"], "OPENAI_API_KEY")
        self.assertTrue(prof_openai["requires_credential"])

        prof_gemini = resolve_cast_model_profile(
            model_tier="on_prem_openai",
            provider="gemini",
            environ={"GEMINI_API_KEY": "synthetic_gemini_val_12345"},
        )
        self.assertEqual(prof_gemini["tier_id"], "on_prem_openai")
        self.assertEqual(prof_gemini["credential_env"], "GEMINI_API_KEY")
        self.assertTrue(prof_gemini["requires_credential"])

        prof_ollama = resolve_cast_model_profile(
            model_tier="carbon_high",
            provider="ollama",
            environ={},
        )
        self.assertEqual(prof_ollama["tier_id"], "carbon_high")
        self.assertIsNone(prof_ollama["credential_env"])
        self.assertFalse(prof_ollama["requires_credential"])

    def test_msh_w3_07_curriculum_sandbox_hardened_gates(self) -> None:
        trainer = KnowledgeGraphModelTrainer()
        base_ep = {
            "symptom_keywords": ["nfs", "stale"],
            "explicit_commands": ["kubectl get pv"],
            "solution_summary": "Verify NFS mount health and recycle stuck PVC pod.",
            "human_monitoring_links": ["https://grafana.example.local/d/nfs"],
        }
        self.assertTrue(
            trainer.validate_candidate_episode_6_gates(
                base_ep, target_system_id="sys-storage", test_query="pod stuck with stale nfs handle"
            )["all_gates_passed"]
        )

        # Gate 1: Reject duplicate/stopword/short keywords, destructive commands, shell chaining, and secrets.
        for bad_kws in (["nfs", "nfs"], ["the", "and"], ["a", "b"]):
            ep = dict(base_ep, symptom_keywords=bad_kws)
            res = trainer.validate_candidate_episode_6_gates(
                ep, target_system_id="sys-storage", test_query="stale nfs"
            )
            self.assertFalse(res["gates"]["gate_1_keyword_and_command_hygiene"], msg=bad_kws)

        bad_cmds = [
            "rm -rf /var/lib/kubelet",
            "mkfs.ext4 /dev/sdb",
            "dd if=/dev/zero of=/dev/sdb",
            ":(){ :|:& };:",
            "chmod 777 /etc/shadow",
            "kubectl get pv; id",
            "kubectl get pv && whoami",
            "kubectl get pv | cat",
            "kubectl get pv $(id)",
            "kubectl get pv > /tmp/out",
            "curl -H 'Authorization: Bearer " + "synthetic_bearer_val_123456' https://example.local",
            "git clone https://" + "user:secret_tok@example.invalid/org/repo.git",
        ]
        for bad_cmd in bad_cmds:
            ep = dict(base_ep, explicit_commands=[bad_cmd])
            res = trainer.validate_candidate_episode_6_gates(
                ep, target_system_id="sys-storage", test_query="pod stuck with stale nfs handle"
            )
            self.assertFalse(res["gates"]["gate_1_keyword_and_command_hygiene"], msg=bad_cmd)

        # Gate 3: Reject candidate hijacking covered curriculum case.
        hijack_ep = dict(
            base_ep,
            symptom_keywords=["deploy", "k8s", "rollout", "pod", "unhealthy", "check"],
        )
        hijack_res = trainer.validate_candidate_episode_6_gates(
            hijack_ep, target_system_id="sys-k8s", test_query="deploy k8s rollout"
        )
        self.assertFalse(hijack_res["gates"]["gate_3_zero_regression_on_curriculum"])

        # Gate 4: Reject substring-only or built-in-shadowed test_query.
        sub_res = trainer.validate_candidate_episode_6_gates(
            base_ep, target_system_id="sys-storage", test_query="nfs_extra"
        )
        self.assertFalse(sub_res["gates"]["gate_4_episode_self_test_resolution"])

        # Gate 5: Reject candidate matching uncovered adversarial query.
        adv_ep = dict(base_ep, symptom_keywords=["baroque", "harpsichord"])
        adv_res = trainer.validate_candidate_episode_6_gates(
            adv_ep, target_system_id="sys-music", test_query="baroque harpsichord"
        )
        self.assertFalse(adv_res["gates"]["gate_5_adversarial_isolation_zero_guessing"])

        # Gate 6: Reject javascript:, data:, local://, and embedded credential URLs.
        for bad_link in (
            ["javascript:alert(1)"],
            ["data:text/html,<script>alert(1)</script>"],
            ["local://internal-runbook"],
            ["https://" + "user:secret@grafana.example.local/d/nfs"],
            ["https://grafana.example.local/d/nfs", "javascript:alert(1)"],
        ):
            ep = dict(base_ep, human_monitoring_links=bad_link)
            res = trainer.validate_candidate_episode_6_gates(
                ep, target_system_id="sys-storage", test_query="pod stuck with stale nfs handle"
            )
            self.assertFalse(res["gates"]["gate_6_human_monitoring_links_present"], msg=bad_link)

    def test_msh_w3_08_git_url_credential_guard_hardening(self) -> None:
        secret = "tok_w3_987654"
        bad_cases = [
            "https://" + f"user:p(a)ss{secret}@example.invalid/repo.git",
            "https://" + f"user:p[a]ss{secret}@example.invalid/repo.git",
            "https://" + f"user:p{{a}}ss{secret}@example.invalid/repo.git",
            "ssh://" + f"git%3a{secret}@example.invalid/org/repo.git",
            "git+ssh://" + f"git%3A{secret}@example.invalid/org/repo.git",
            "/" + f"/user:{secret}@example.invalid/org/repo.git",
            f"git:{secret}" + "@example.invalid:org/repo.git",
            f"git%3a{secret}" + "@example.invalid:org/repo.git",
        ]
        for cand in bad_cases:
            is_bad, reason, redacted = url_guard.check_url_for_credentials(cand)
            self.assertTrue(is_bad, msg=f"Expected rejection for {cand!r}")
            self.assertTrue(reason)
            self.assertIn("[REDACTED]", redacted)
            self.assertNotIn(secret, redacted)

            findings = url_guard.scan_text_for_credential_urls(f"remote = {cand}\n")
            self.assertEqual(len(findings), 1, msg=f"Expected 1 finding for {cand!r}")
            self.assertNotIn(secret, findings[0].format())

        # Passwordless SSH and SCP-style without ':' before '@' remain allowed.
        self.assertEqual(
            url_guard.scan_text_for_credential_urls(
                "ssh://git@example.invalid/org/repo.git\n"
                "git+ssh://git@example.invalid/org/repo.git\n"
                "git@example.invalid:org/repo.git\n"
            ),
            [],
        )

        # Bounded scheme length prevents ReDoS on pathological inputs.
        long_scheme = ("a" * 50000) + "://example.invalid/repo.git"
        t0 = time.perf_counter()
        self.assertEqual(url_guard.scan_text_for_credential_urls(long_scheme), [])
        self.assertLess(time.perf_counter() - t0, 0.5)

        # Verify symlink rejection, root containment, skipped dirs (.venv/node_modules), and max_bytes cap.
        with TemporaryDirectory(prefix="mw-w3-08-") as tmp:
            tmp_path = Path(tmp)
            repo_dir = tmp_path / "repo"
            outside_dir = tmp_path / "outside"
            repo_dir.mkdir()
            outside_dir.mkdir()
            (repo_dir / ".venv").mkdir()
            (repo_dir / "node_modules").mkdir()

            bad_line = "remote = " + "https://" + f"oauth2:{secret}@example.invalid/repo.git\n"
            _write_lf(repo_dir / ".venv" / "ignored.txt", bad_line)
            _write_lf(repo_dir / "node_modules" / "ignored.js", bad_line)
            _write_lf(outside_dir / "secret.txt", bad_line)
            _write_lf(repo_dir / "clean.txt", "https://example.invalid/org/repo.git\n")

            try:
                (repo_dir / "link.txt").symlink_to(outside_dir / "secret.txt")
            except OSError:
                pass

            self.assertEqual(url_guard.find_credential_url_leaks(repo_dir), [])
            self.assertEqual(url_guard.scan_files([outside_dir / "secret.txt"], root=repo_dir), [])
            _write_lf(repo_dir / "big.txt", ("a" * 2048) + "\n" + bad_line)
            self.assertEqual(url_guard.scan_files([repo_dir / "big.txt"], root=repo_dir, max_bytes=128), [])


if __name__ == "__main__":
    unittest.main()
