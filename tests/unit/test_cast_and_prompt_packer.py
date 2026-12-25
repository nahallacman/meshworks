# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v2 cast harness, zero-Brain isolation, and budget-scaled prompt packing."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from meshworks import (
    CAST_ENVELOPE_SCHEMA,
    SUPPORTED_CAST_PROVIDERS,
    cast_task,
    list_cast_model_profiles,
    list_predumped_harnesses,
    resolve_cast_model_profile,
    resolve_incident_triage,
    run_workflow,
)
from meshworks.airgap import enforce_airgap_socket_trap
from meshworks.cast import main as cast_main
from meshworks.decision_tree import (
    load_predumped_decision_tree,
    route_predumped_decision_tree,
)
from meshworks.prompt_packer import (
    _observed_char_budget,
    build_tailored_cast_harness,
)


FIXTURE_TREE = REPO_ROOT / "tests" / "fixtures" / "decision-tree-sample.json"


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text.replace("\r\n", "\n"))


def _seed_sample_bundle(bundle_dir: Path) -> None:
    anchor = {
        "schema_version": "brain-context-anchor/v1",
        "skills_mode": "predumped_standalone",
        "runtime_brain_checks_required": 0,
        "skill_id": "deploy-k8s",
        "name": "Deploy to K8s (Personal)",
        "source_tier": "personal",
        "version": "2.0.0",
        "category": "platform",
        "description": "Personal override deployment verification skill.",
        "keywords": ["deploy-k8s", "deploy", "k8s", "deployment", "pod", "rollout"],
        "target_placeholder": "{target}",
        "default_playbook": "k8s-deploy-rollout",
        "subgraph_slice": {
            "nodes": {
                "skill:deploy-k8s": {
                    "label": "Deploy to K8s (Personal)",
                    "kind": "skill",
                    "domain": "deployments_k8s",
                    "tier": "personal",
                    "summary": "Personal k8s rollout skill.",
                }
            },
            "edges": [],
        },
        "jev_anchors": [
            {
                "id": "obs:rollout-check",
                "source_type": "observation",
                "title": "Rollout Probe",
                "summary": "Verify pod readiness before marking rollout complete.",
            }
        ],
        "command_templates": [
            "kubectl rollout status {target} --timeout=60s",
            "kubectl get pods -l app={target} -o wide",
        ],
        "verification_checks": [
            "Verify target pods report Ready=True and zero CrashLoopBackOff restarts.",
        ],
        "stop_conditions": [
            "Never query Central Brain at runtime in predumped standalone mode.",
        ],
    }
    _write_lf(
        bundle_dir / "skills" / "deploy-k8s" / "references" / "context_anchor.json",
        json.dumps(anchor, indent=2) + "\n",
    )
    manifest = {
        "schema_version": "brain-predumped-bundle/v1",
        "skills_mode": "predumped_standalone",
        "runtime_brain_checks_required": 0,
        "graph_revision": "test-rev-001",
        "skill_count": 1,
        "skills": [
            {
                "id": "deploy-k8s",
                "name": "Deploy to K8s (Personal)",
                "source_tier": "personal",
                "version": "2.0.0",
                "category": "platform",
                "description": "Personal override deployment verification skill.",
                "keywords": ["deploy-k8s", "deploy", "k8s", "deployment", "pod", "rollout"],
                "default_playbook": "k8s-deploy-rollout",
                "skill_md_path": "skills/deploy-k8s/SKILL.md",
                "context_anchor_path": "skills/deploy-k8s/references/context_anchor.json",
                "estimated_anchor_tokens": 140,
            }
        ],
    }
    _write_lf(bundle_dir / "bundle-manifest.json", json.dumps(manifest, indent=2) + "\n")


class CastAndPromptPackerUnitTests(unittest.TestCase):
    """Verify v2 cast envelopes, provider swaps, zero-Brain isolation, and prompt budget scaling."""

    def setUp(self) -> None:
        trap = enforce_airgap_socket_trap()
        trap.__enter__()
        self.addCleanup(trap.__exit__, None, None, None)

    def test_target_only_cast_v2_schema_and_cli(self) -> None:
        with tempfile.TemporaryDirectory(prefix="meshworks-predump-") as tmp:
            bundle_dir = Path(tmp) / "bundle"
            _seed_sample_bundle(bundle_dir)

            listed = list_predumped_harnesses(bundle_dir=bundle_dir)
            self.assertTrue(listed["available"])
            self.assertEqual(listed["brain_checks_performed"], 0)
            self.assertEqual(listed["skill_count"], 1)

            envelope = cast_task(target="deploy/example-orchestrator", bundle_dir=bundle_dir)
            self.assertEqual(envelope["schema_version"], CAST_ENVELOPE_SCHEMA)
            self.assertEqual(envelope["schema_version"], "meshworks-cast-envelope/v2")
            self.assertEqual(envelope["skills_mode"], "predumped_standalone")
            self.assertEqual(envelope["brain_checks_performed"], 0)
            self.assertEqual(envelope["model_tier"], "small_local")
            self.assertEqual(envelope["skill_id"], "deploy-k8s")
            self.assertEqual(envelope["source_tier"], "personal")
            self.assertTrue(envelope["within_token_budget"])
            self.assertLessEqual(envelope["estimated_prompt_tokens"], 400)
            self.assertEqual(envelope["golf_score"]["score"], 0)
            self.assertIn(
                "kubectl rollout status deploy/example-orchestrator --timeout=60s",
                envelope["bound_commands"],
            )

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = cast_main(["--target", "svc/opscryer", "--bundle-dir", str(bundle_dir)])
            self.assertEqual(rc, 0)
            cli_payload = json.loads(stdout.getvalue())
            self.assertEqual(cli_payload["brain_checks_performed"], 0)
            self.assertEqual(cli_payload["target"], "svc/opscryer")
            self.assertEqual(cli_payload["schema_version"], "meshworks-cast-envelope/v2")

            no_arg_buf = io.StringIO()
            with contextlib.redirect_stdout(no_arg_buf):
                rc_empty = cast_main([])
            self.assertEqual(rc_empty, 2)
            self.assertIn("--target", no_arg_buf.getvalue())
            self.assertIn("--list-models", no_arg_buf.getvalue())

    def test_rejects_unsafe_target_strings(self) -> None:
        with tempfile.TemporaryDirectory(prefix="meshworks-unsafe-") as tmp:
            bundle_dir = Path(tmp) / "bundle"
            _seed_sample_bundle(bundle_dir)

            for bad_target in ("pod; rm -rf /", "deploy/app | id", "", "bad\nline", "ns $(whoami)"):
                with self.subTest(bad_target=bad_target):
                    with self.assertRaises(ValueError):
                        cast_task(target=bad_target, bundle_dir=bundle_dir)

    def test_strict_zero_brain_isolation_across_triage_and_workflow(self) -> None:
        with tempfile.TemporaryDirectory(prefix="meshworks-isolated-") as tmp:
            bundle_dir = Path(tmp) / "bundle"
            _seed_sample_bundle(bundle_dir)

            def _fail_brain(*_args: object, **_kwargs: object) -> object:
                raise AssertionError("Central Brain touched in predumped standalone mode!")

            with (
                patch("meshworks.triage._load_brain_manifest_skills", side_effect=_fail_brain),
                patch("meshworks.graph.KnowledgeGraph.load_from_brain_manifest", side_effect=_fail_brain),
            ):
                triage_res = resolve_incident_triage(
                    "verify deployment rollout",
                    skills_mode="predumped",
                    predumped_bundle_dir=bundle_dir,
                )
                self.assertEqual(triage_res["skills_mode"], "predumped_standalone")
                self.assertEqual(triage_res["brain_checks_performed"], 0)
                self.assertEqual(triage_res["matched_skill_id"], "deploy-k8s")

                wf_res = run_workflow(
                    "deploy k8s rollout status check",
                    skills_mode="predumped",
                    target="svc/opscryer",
                    predumped_bundle_dir=bundle_dir,
                )
                self.assertEqual(wf_res["skills_mode"], "predumped_standalone")
                self.assertEqual(wf_res["brain_checks_performed"], 0)
                self.assertEqual(wf_res["model_tier"], "small_local")
                self.assertEqual(wf_res["target"], "svc/opscryer")
                self.assertEqual(wf_res["knowledge_graph_skills_loaded"], 0)
                self.assertEqual(wf_res["golf_score"]["score"], 0)
                self.assertIn("cast", wf_res)

    def test_configurable_tier_replacement_with_zero_skill_edits(self) -> None:
        with tempfile.TemporaryDirectory(prefix="meshworks-model-swap-") as tmp:
            bundle_dir = Path(tmp) / "bundle"
            _seed_sample_bundle(bundle_dir)
            anchor_path = bundle_dir / "skills" / "deploy-k8s" / "references" / "context_anchor.json"
            anchor_before = anchor_path.read_text(encoding="utf-8")

            custom_cfg = {
                "schema_version": "meshworks-cast-models/v2",
                "default_tier": "hydrogen",
                "fallback_chain": ["hydrogen", "micro_local", "zero_token_cutoff"],
                "tiers": {
                    "hydrogen": {
                        "rank": 30,
                        "provider": "openai_compatible",
                        "model_name": "llama3.2:3b",
                        "base_url": "http://localhost:11434/v1",
                        "cost_per_1k_usd": 0.0,
                        "billing_mode": "on_prem_free",
                        "cost_per_request_units": 0.0,
                        "network_zone_requirements": "workstation_local",
                        "max_prompt_tokens": 400,
                        "num_predict": 192,
                        "requires_credential": False,
                    }
                },
            }
            _write_lf(bundle_dir / "cast-models.json", json.dumps(custom_cfg, indent=2))

            env_clean = {k: v for k, v in os.environ.items() if not k.startswith("MESHWORKS_")}
            cast_cfg = cast_task(target="deploy/opscryer", bundle_dir=bundle_dir, environ=env_clean)
            self.assertEqual(cast_cfg["brain_checks_performed"], 0)
            self.assertEqual(cast_cfg["model_tier"], "hydrogen")
            self.assertEqual(cast_cfg["provider"], "openai_compatible")
            self.assertEqual(cast_cfg["model_name"], "llama3.2:3b")
            self.assertTrue(cast_cfg["provider_endpoint"].endswith("/chat/completions"))
            self.assertIn("messages", cast_cfg["provider_request_payload"])
            self.assertEqual(cast_cfg["ollama_generate_payload"]["model"], "llama3.2:3b")

            # Override Hydrogen drop-in replacement via environment variables back to Ollama Gemma 4.
            env_swap = dict(env_clean)
            env_swap["MESHWORKS_HYDROGEN_PROVIDER"] = "ollama"
            env_swap["MESHWORKS_HYDROGEN_MODEL"] = "gemma4:2b"
            cast_env = cast_task(target="deploy/opscryer", bundle_dir=bundle_dir, environ=env_swap)
            self.assertEqual(cast_env["provider"], "ollama")
            self.assertEqual(cast_env["model_name"], "gemma4:2b")
            self.assertTrue(cast_env["provider_endpoint"].endswith("/api/generate"))
            self.assertEqual(cast_env["provider_request_payload"]["model"], "gemma4:2b")
            self.assertEqual(anchor_path.read_text(encoding="utf-8"), anchor_before)

    def test_all_providers_payload_shapes_and_zero_knowledge_credentials(self) -> None:
        self.assertEqual(
            SUPPORTED_CAST_PROVIDERS,
            ("ollama", "openai_compatible", "gemini", "deterministic_cutoff"),
        )
        with tempfile.TemporaryDirectory(prefix="meshworks-providers-") as tmp:
            bundle_dir = Path(tmp) / "bundle"
            _seed_sample_bundle(bundle_dir)
            fake_gemini = "test-gemini-cred-placeholder-987654"
            fake_openai = "test-openai-cred-placeholder-987654"
            env_creds = {"GEMINI_API_KEY": fake_gemini, "OPENAI_API_KEY": fake_openai}

            listed = list_cast_model_profiles(bundle_dir=bundle_dir, environ=env_creds)
            listed_text = json.dumps(listed)
            for raw_secret in (fake_gemini, fake_openai):
                self.assertNotIn(raw_secret, listed_text)
            cloud_entry = next(t for t in listed["tiers"] if t["tier_id"] == "cloud_flash_lite")
            self.assertTrue(cloud_entry["credential_ready"])
            self.assertTrue(cloud_entry["credential_provenance"].startswith("sha256:"))
            self.assertEqual(len(cloud_entry["credential_provenance"]), len("sha256:") + 12)

            cases = [
                ("hydrogen", "gemini", ":generateContent", "contents"),
                ("cloud_flash_lite", "gemini", ":generateContent", "contents"),
                ("cloud_openai_mini", "openai_compatible", "/chat/completions", "messages"),
                ("small_local", "ollama", "/api/generate", "options"),
                ("zero_token_cutoff", "deterministic_cutoff", "local://", "commands"),
            ]
            for tier_id, expected_prov, endpoint_marker, payload_key in cases:
                cast = cast_task(
                    target="svc/brain",
                    bundle_dir=bundle_dir,
                    model_tier=tier_id,
                    environ=env_creds,
                )
                self.assertEqual(cast["provider"], expected_prov)
                self.assertIn(endpoint_marker, cast["provider_endpoint"])
                self.assertIn(payload_key, cast["provider_request_payload"])
                envelope_dump = json.dumps(cast)
                for raw_secret in (fake_gemini, fake_openai):
                    self.assertNotIn(raw_secret, envelope_dump)

    def test_multi_tier_service_cutoff_downgrade_to_zero_token_cutoff(self) -> None:
        with tempfile.TemporaryDirectory(prefix="meshworks-cutoff-") as tmp:
            bundle_dir = Path(tmp) / "bundle"
            _seed_sample_bundle(bundle_dir)
            clean_env = {k: v for k, v in os.environ.items() if k not in {"GEMINI_API_KEY", "OPENAI_API_KEY"}}

            local_fallback = resolve_cast_model_profile(
                model_tier="cloud_flash_lite",
                bundle_dir=bundle_dir,
                environ=clean_env,
            )
            self.assertEqual(local_fallback["requested_tier"], "cloud_flash_lite")
            self.assertEqual(local_fallback["tier_id"], "moderate_local")
            self.assertTrue(local_fallback["model_resolution"]["failover_occurred"])

            cutoff_cast = cast_task(
                target="deploy/example-orchestrator",
                bundle_dir=bundle_dir,
                model_tier="cloud_flash_lite",
                service_cutoff=True,
                unavailable_providers=["ollama", "openai_compatible"],
                environ=clean_env,
            )
            self.assertEqual(cutoff_cast["requested_model_tier"], "cloud_flash_lite")
            self.assertEqual(cutoff_cast["model_tier"], "zero_token_cutoff")
            self.assertEqual(cutoff_cast["provider"], "deterministic_cutoff")
            self.assertFalse(cutoff_cast["llm_inference_required"])
            self.assertEqual(cutoff_cast["cost_per_1k_usd"], 0.0)
            self.assertLessEqual(cutoff_cast["estimated_prompt_tokens"], 140)
            self.assertTrue(cutoff_cast["within_token_budget"])
            self.assertEqual(cutoff_cast["golf_score"]["score"], 0)
            self.assertTrue(cutoff_cast["model_resolution"]["failover_occurred"])
            self.assertTrue(cutoff_cast["model_resolution"]["service_cutoff_active"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cast_main(["--list-models", "--bundle-dir", str(bundle_dir)])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["default_tier"], "small_local")

            buf_cut = io.StringIO()
            with contextlib.redirect_stdout(buf_cut):
                rc_cut = cast_main(
                    [
                        "--target",
                        "deploy/opscryer",
                        "--bundle-dir",
                        str(bundle_dir),
                        "--tier",
                        "cloud_flash_lite",
                        "--service-cutoff",
                        "--unavailable-provider",
                        "ollama",
                        "--unavailable-provider",
                        "openai_compatible",
                    ]
                )
            self.assertEqual(rc_cut, 0)
            self.assertEqual(json.loads(buf_cut.getvalue())["model_tier"], "zero_token_cutoff")

    def test_observed_budget_scales_above_400_tokens_and_hydrogen_flows_64k(self) -> None:
        self.assertEqual(_observed_char_budget(260), 120)
        self.assertEqual(_observed_char_budget(400), 120)
        self.assertEqual(_observed_char_budget(1024), 2048)
        self.assertEqual(_observed_char_budget(2000), 4000)
        self.assertEqual(_observed_char_budget(64000), 4000)

        tree_doc = json.loads(FIXTURE_TREE.read_text(encoding="utf-8"))
        routed = route_predumped_decision_tree(
            tree_doc,
            task_query="pod CrashLoopBackOff OOMKilled exit 137 -n billing",
            target="pod/worker-1",
            clearance_rank=10,
        )
        marker_tail = "TAIL_MARKER_END"
        long_observed = ("OOMKilled ExitCode 137 pod/worker-1 memory limit exceeded; " * 10) + marker_tail
        self.assertGreater(len(long_observed), 500)

        harness_400 = build_tailored_cast_harness(
            routed,
            target="pod/worker-1",
            task_query="pod CrashLoopBackOff OOMKilled exit 137 -n billing",
            max_prompt_tokens=400,
            runner_tier="small_local",
            tree_doc=tree_doc,
            observed=long_observed,
        )
        obs_line_400 = next(ln for ln in harness_400["user_prompt"].splitlines() if ln.startswith("Observed -> "))
        self.assertEqual(len(obs_line_400) - len("Observed -> "), 120)
        self.assertNotIn(marker_tail, obs_line_400)
        self.assertTrue(harness_400["within_token_budget"])

        for large_budget in (1024, 2000, 16000, 64000):
            with self.subTest(budget=large_budget):
                harness_large = build_tailored_cast_harness(
                    routed,
                    target="pod/worker-1",
                    task_query="pod CrashLoopBackOff OOMKilled exit 137 -n billing",
                    max_prompt_tokens=large_budget,
                    runner_tier="hydrogen",
                    tree_doc=tree_doc,
                    observed=long_observed,
                )
                obs_line_large = next(
                    ln for ln in harness_large["user_prompt"].splitlines() if ln.startswith("Observed -> ")
                )
                self.assertIn(marker_tail, obs_line_large)
                self.assertEqual(obs_line_large, f"Observed -> {long_observed}")
                self.assertEqual(harness_large["token_budget"], large_budget)
                self.assertTrue(harness_large["within_token_budget"])
                self.assertEqual(len(harness_large["packed_options"]), len(harness_large["ranked_options"]))

        with tempfile.TemporaryDirectory(prefix="mw-dtree-64k-") as tmp:
            bundle_dir = Path(tmp) / "bundle"
            _write_lf(bundle_dir / "decision-tree.json", json.dumps(tree_doc, indent=2) + "\n")
            _write_lf(
                bundle_dir / "bundle-manifest.json",
                json.dumps(
                    {
                        "schema_version": "brain-predumped-bundle/v1",
                        "skills_mode": "predumped_standalone",
                        "runtime_brain_checks_required": 0,
                        "decision_tree_path": "decision-tree.json",
                        "skills": [],
                    },
                    indent=2,
                )
                + "\n",
            )
            long_obs = ("OOMKilled diagnostic trace line; " * 25) + "FINAL_HYDROGEN_MARKER"
            self.assertIsNotNone(load_predumped_decision_tree(bundle_dir))
            envelope = cast_task(
                target="pod/worker-1",
                query="pod CrashLoopBackOff OOMKilled exit 137 -n billing",
                bundle_dir=bundle_dir,
                model_tier="hydrogen",
                observed=long_obs,
                clearance_rank=10,
                environ={"GEMINI_API_KEY": "placeholder-not-real"},
            )
            self.assertEqual(envelope["model_tier"], "hydrogen")
            self.assertEqual(envelope["provider"], "gemini")
            self.assertEqual(envelope["token_budget"], 64000)
            self.assertTrue(envelope["within_token_budget"])
            self.assertIn("FINAL_HYDROGEN_MARKER", envelope["user_prompt"])
            self.assertGreater(envelope["estimated_prompt_tokens"], 200)


if __name__ == "__main__":
    unittest.main()
