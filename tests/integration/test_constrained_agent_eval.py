# SPDX-License-Identifier: Apache-2.0
"""Integration tests for live HTTP wire-isolated constrained-agent decision-tree evaluation."""

from __future__ import annotations

from copy import deepcopy
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

FIXTURE_TREE = REPO_ROOT / "tests" / "fixtures" / "decision-tree-sample.json"

from meshworks import (
    cast_task,
    list_cast_model_profiles,
    list_predumped_harnesses,
    resolve_incident_triage,
    run_workflow,
)
from meshworks.decision_tree import load_predumped_decision_tree, route_predumped_decision_tree
from meshworks.eval_harness import (
    DEFAULT_EVAL_TIERS,
    _post_model_request,
    make_wire_model_handler,
    run_constrained_agent_eval,
)


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text.replace("\r\n", "\n"))


def _seed_decision_tree_bundle(bundle_dir: Path) -> None:
    """Populate a self-contained predumped bundle with decision-tree.json."""
    tree_doc = json.loads(FIXTURE_TREE.read_text(encoding="utf-8"))
    _write_lf(bundle_dir / "decision-tree.json", json.dumps(tree_doc, indent=2) + "\n")
    manifest = {
        "schema_version": "brain-predumped-bundle/v1",
        "skills_mode": "predumped_standalone",
        "runtime_brain_checks_required": 0,
        "graph_revision": str(tree_doc.get("graph_revision") or "fixture-v1"),
        "decision_tree_path": "decision-tree.json",
        "context_pack_count": len(tree_doc["context_packs"]),
        "agent_count": len(tree_doc["agents"]),
        "skill_count": 1,
        "skills": [
            {
                "id": "deploy-k8s",
                "name": "Deploy to K8s",
                "source_tier": "company",
                "version": "1.0.0",
                "category": "platform",
                "description": "Verify Kubernetes rollout.",
                "keywords": ["deploy-k8s", "deploy", "k8s", "rollout"],
                "default_playbook": "k8s-rollout",
                "skill_md_path": "skills/deploy-k8s/SKILL.md",
                "context_anchor_path": "skills/deploy-k8s/references/context_anchor.json",
                "estimated_anchor_tokens": 120,
            }
        ],
    }
    _write_lf(bundle_dir / "bundle-manifest.json", json.dumps(manifest, indent=2) + "\n")


class ConstrainedAgentEvalIntegrationTests(unittest.TestCase):
    """Verify full E2E constrained-agent HTTP wire evaluation across constrained tiers & MLS compartments."""

    def test_68_scenario_tier_matrix_over_http_wire_barrier(self) -> None:
        self.assertEqual(DEFAULT_EVAL_TIERS, ("pico_local", "micro_local", "small_local", "moderate_local"))
        with tempfile.TemporaryDirectory(prefix="mw-dtree-eval-") as tmp:
            bundle_dir = Path(tmp) / "bundle"
            _seed_decision_tree_bundle(bundle_dir)

            listed = list_predumped_harnesses(bundle_dir=bundle_dir)
            self.assertTrue(listed["available"])
            self.assertTrue(listed["decision_tree_available"])
            self.assertEqual(listed["context_pack_count"], 13)
            self.assertGreaterEqual(listed["agent_count"], 5)

            models = list_cast_model_profiles(bundle_dir=bundle_dir)
            mod_tier = next(t for t in models["tiers"] if t["tier_id"] == "moderate_local")
            self.assertEqual(mod_tier["max_prompt_tokens"], 600)

            report = run_constrained_agent_eval(bundle_dir=bundle_dir)
            self.assertTrue(report["passed"], json.dumps(report, indent=2))
            self.assertEqual(report["total_runs"], 68)
            self.assertEqual(report["passed_runs"], 68)

    def test_small_window_model_selects_between_packed_options_by_wire_observation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mw-dtree-branch-") as tmp:
            bundle_dir = Path(tmp) / "bundle"
            _seed_decision_tree_bundle(bundle_dir)

            httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_wire_model_handler())
            url = f"http://127.0.0.1:{httpd.server_address[1]}/api/generate"
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                generic_query = "pod CrashLoopBackOff -n billing"
                cast_oom = cast_task(
                    target="pod/worker-9",
                    query=generic_query,
                    bundle_dir=bundle_dir,
                    model_tier="pico_local",
                    provider="ollama",
                    endpoint_url=url,
                    observed="Last State Terminated Reason OOMKilled ExitCode 137",
                    clearance_rank=10,
                )
                cast_cfg = cast_task(
                    target="pod/worker-9",
                    query=generic_query,
                    bundle_dir=bundle_dir,
                    model_tier="pico_local",
                    provider="ollama",
                    endpoint_url=url,
                    observed="Waiting CreateContainerConfigError configmap app-env missing",
                    clearance_rank=10,
                )
                self.assertLessEqual(cast_oom["estimated_prompt_tokens"], 180)
                self.assertLessEqual(cast_cfg["estimated_prompt_tokens"], 180)
                self.assertGreaterEqual(len(cast_oom["packed_options"]), 2)
                self.assertGreaterEqual(len(cast_cfg["packed_options"]), 2)

                reply_oom = _post_model_request(url, "ollama", cast_oom["provider_request_payload"])
                reply_cfg = _post_model_request(url, "ollama", cast_cfg["provider_request_payload"])
                self.assertEqual(reply_oom["selected_option"], "oom_killed_137")
                self.assertEqual(reply_cfg["selected_option"], "config_mount_missing")
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_triage_workflow_mls_and_subprocess_zero_brain_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mw-dtree-wf-") as tmp:
            bundle_dir = Path(tmp) / "bundle"
            _seed_decision_tree_bundle(bundle_dir)

            with self.assertRaises(PermissionError):
                resolve_incident_triage(
                    "k8s service 503 empty endpointslices",
                    skills_mode="predumped",
                    predumped_bundle_dir=bundle_dir,
                )

            triage = resolve_incident_triage(
                "k8s service 503 empty endpointslices",
                skills_mode="predumped",
                predumped_bundle_dir=bundle_dir,
                clearance_rank=10,
            )
            self.assertEqual(triage["context_pack_id"], "ctxpack:k8s-network-ingress")
            self.assertEqual(triage["agent_id"], "agent:k8s-ops-responder")
            self.assertEqual(triage["brain_checks_performed"], 0)

            wf = run_workflow(
                "alpha enclave incident revoke compromised lease",
                skills_mode="predumped",
                target="alpha-enclave",
                predumped_bundle_dir=bundle_dir,
                clearance_rank=30,
                clearance_compartments=["beta"],
            )
            self.assertEqual(wf["context_pack_id"], "ctxpack:mls-compartment-triage")
            self.assertEqual(wf["triage"]["context_pack_id"], "ctxpack:mls-compartment-triage")
            self.assertEqual(wf["brain_checks_performed"], 0)
            self.assertEqual(wf["golf_score"]["score"], 0)

            probe = (
                f"import sys; sys.path.insert(0, {str(SRC_ROOT)!r}); "
                "sys.modules['brain_engine'] = None; sys.modules['engine'] = None; "
                "from pathlib import Path; "
                "from meshworks import cast_task; "
                f"c = cast_task(target='deploy/web', query='verify rollout', bundle_dir=Path({str(bundle_dir)!r}), clearance_rank=10); "
                "assert c['brain_checks_performed'] == 0 and c['context_pack_id'] == 'ctxpack:k8s-rollout-verify'"
            )
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

            tree_doc = deepcopy(load_predumped_decision_tree(bundle_dir))
            tree_doc["context_packs"]["ctxpack:mls-compartment-triage"]["classification"] = {
                "rank": 50,
                "compartments": ["crown"],
            }
            with self.assertRaises(PermissionError):
                route_predumped_decision_tree(
                    tree_doc,
                    "alpha enclave incident",
                    signals={"compartment": "alpha"},
                    clearance_rank=20,
                    clearance_compartments=["beta"],
                )


if __name__ == "__main__":
    unittest.main()
