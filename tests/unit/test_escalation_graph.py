# SPDX-License-Identifier: Apache-2.0
"""Offline air-gap unit tests for meshworks.escalation_graph."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from meshworks.airgap import enforce_airgap_socket_trap
from meshworks import escalation_graph as eg


def _make_mock_classifier(
    next_action: str,
    action_conf: float,
    failure_class: str,
    reconcile_prob: float = 0.10,
    urgency_score: float = 1.0,
) -> tuple[object, list[dict]]:
    calls: list[dict] = []

    def _classify(input_text: str, questions: dict) -> object:
        calls.append({"input": input_text, "questions": questions})
        return SimpleNamespace(
            answers={
                "next_action": SimpleNamespace(choice=next_action, confidence=action_conf),
                "failure_class": SimpleNamespace(choice=failure_class, confidence=0.92),
                "needs_reconciliation": SimpleNamespace(noul=reconcile_prob),
                "urgency": SimpleNamespace(score=urgency_score, confidence=0.88),
            }
        )

    return _classify, calls


class EscalationGraphTests(unittest.TestCase):
    """Verify air-gap-first fail-up, fail-closed MLS/secret clamps, overrides, and exports."""

    def setUp(self) -> None:
        tmp_home = tempfile.TemporaryDirectory(prefix="mw-test-home-")
        self.addCleanup(tmp_home.cleanup)
        env_patch = mock.patch.dict(
            os.environ,
            {"OMNIBUS_HOME": str(Path(tmp_home.name) / "home"), "BRAIN_HOME": str(Path(tmp_home.name) / "home")},
            clear=False,
        )
        env_patch.start()
        for key in ("OMNIBUS_DATA_DIR", "BRAIN_DATA_DIR", "OMNIBUS_TIERS_DIR", "MESHWORKS_PREDUMP_DIR", "MESHWORKS_ALLOWED_HOST_SUFFIXES"):
            os.environ.pop(key, None)
        self.addCleanup(env_patch.stop)
        trap = enforce_airgap_socket_trap()
        trap.__enter__()
        self.addCleanup(trap.__exit__, None, None, None)

    def test_01_default_airgap_fails_up_locally_then_fails_closed_to_human(self) -> None:
        # Step up locally from small_local -> moderate_local with zero cloud calls.
        r_local = eg.evaluate_transition_graph(
            {
                "work_item_ref": "360",
                "run_id": 101,
                "branch": "feat/demo",
                "status": "failed",
                "failed_jobs": ["unit-tests"],
                "log_tail": "AssertionError: 1 != 2",
                "current_tier": "small_local",
                "retry_count": 0,
                "max_retries": 2,
            }
        )
        self.assertEqual(r_local["route_source"], "local_fail_up")
        self.assertEqual(r_local["next_action"], "run_local_worker")
        self.assertEqual(r_local["target_tier"], "moderate_local")
        self.assertFalse(r_local["cloud_egress_allowed"])
        self.assertFalse(r_local["fail_closed"])

        # Once highest local air-gapped tier is exhausted, fail closed to human review.
        r_closed = eg.evaluate_transition_graph(
            {
                "work_item_ref": "360",
                "run_id": 102,
                "branch": "feat/demo",
                "status": "failed",
                "failed_jobs": ["unit-tests"],
                "log_tail": "AssertionError: 1 != 2",
                "current_tier": "moderate_local",
                "retry_count": 0,
                "max_retries": 2,
            }
        )
        self.assertEqual(r_closed["route_source"], "local_fail_closed")
        self.assertEqual(r_closed["next_action"], "notify_human_blocked")
        self.assertTrue(r_closed["fail_closed"])
        self.assertEqual(r_closed["escalation_packet"]["recommended_model_alias"], "local_human_review")
        self.assertIsNone(r_closed["target_tier"])

    def test_02_mls_clamp_blocks_cloud_classifier_even_with_opt_in(self) -> None:
        clf, calls = _make_mock_classifier("advance_queue", 0.95, "clean_pass")
        res = eg.evaluate_transition_graph(
            {
                "work_item_ref": "360",
                "status": "failed",
                "failed_jobs": ["build"],
                "current_tier": "moderate_local",
            },
            env_zone="workstation",
            classification_rank=20,
            allow_cloud_escalation=True,
            classifier_fn=clf,
        )
        self.assertEqual(calls, [], "Cloud classifier must not be invoked at MLS rank >= 20")
        self.assertFalse(res["cloud_egress_allowed"])
        self.assertIn("mls_rank_exceeds_cloud_ceiling", res["blocked_reason"])
        self.assertEqual(res["next_action"], "run_local_worker")
        self.assertEqual(res["target_tier"], "on_prem_openai")

    def test_03_secret_in_log_tail_fails_closed_and_redacts_all_exports(self) -> None:
        clf, calls = _make_mock_classifier("advance_queue", 0.99, "clean_pass")
        fake_pat = "glp" + "at-LeakUnitTest1234567890"
        res = eg.evaluate_transition_graph(
            {
                "work_item_ref": "360",
                "run_id": 201,
                "branch": "feat/secret-guard",
                "status": "failed",
                "failed_jobs": ["deploy"],
                "log_tail": f"PRIVATE_TOKEN={fake_pat}",
                "notes": f"debug value {fake_pat}",
            },
            env_zone="workstation",
            classification_rank=0,
            allow_cloud_escalation=True,
            classifier_fn=clf,
        )
        self.assertEqual(calls, [])
        self.assertTrue(res["fail_closed"])
        self.assertEqual(res["next_action"], "notify_human_blocked")
        self.assertEqual(res["blocked_reason"], "secret_preflight_blocked:gitlab_pat")
        self.assertTrue(res["escalation_packet"]["event"]["log_tail_redacted"])
        self.assertNotIn(fake_pat, json.dumps(res))
        capsule = eg.export_flight_recorder_event(res)
        self.assertNotIn(fake_pat, json.dumps(capsule))
        self.assertNotIn(fake_pat, eg.export_mermaid_state_diagram(res))

    def test_04_security_gate_routes_carbon_when_cloud_allowed_or_fails_closed_airgapped(self) -> None:
        clf, calls = _make_mock_classifier("retry_transient", 0.99, "transient_infra")
        tls_event = {
            "work_item_ref": "360",
            "run_id": 301,
            "branch": "feat/tls-check",
            "status": "failed",
            "failed_jobs": ["trivy-container-scan"],
            "log_tail": "SSL: CERTIFICATE_VERIFY_FAILED x509: unknown authority",
        }
        # Cloud allowed & unclassified -> deterministic escalation to carbon_high, 0 classifier calls.
        r_cloud = eg.evaluate_transition_graph(
            tls_event,
            env_zone="workstation",
            classification_rank=0,
            allow_cloud_escalation=True,
            classifier_fn=clf,
        )
        self.assertEqual(calls, [])
        self.assertEqual(r_cloud["route_source"], "deterministic_guardrail")
        self.assertEqual(r_cloud["next_action"], "escalate_frontier_planner")
        self.assertEqual(r_cloud["target_tier"], "carbon_high")
        self.assertFalse(r_cloud["fail_closed"])

        # Air-gapped -> fail closed to human review, 0 classifier calls.
        r_air = eg.evaluate_transition_graph(tls_event, env_zone="airgapped", classifier_fn=clf)
        self.assertEqual(calls, [])
        self.assertEqual(r_air["route_source"], "local_fail_closed")
        self.assertEqual(r_air["next_action"], "notify_human_blocked")
        self.assertTrue(r_air["fail_closed"])

    def test_05_retry_exhaustion_blocks_failed_only_not_success(self) -> None:
        clf, calls = _make_mock_classifier("advance_queue", 0.94, "clean_pass")
        r_fail = eg.evaluate_transition_graph(
            {
                "work_item_ref": "360",
                "status": "failed",
                "failed_jobs": ["pytest"],
                "retry_count": 2,
                "max_retries": 2,
            },
            env_zone="workstation",
            allow_cloud_escalation=True,
            classifier_fn=clf,
        )
        self.assertEqual(calls, [])
        self.assertEqual(r_fail["route_source"], "deterministic_guardrail")
        self.assertEqual(r_fail["next_action"], "escalate_frontier_planner")
        self.assertEqual(r_fail["target_tier"], "hydrogen")

        r_ok = eg.evaluate_transition_graph(
            {
                "work_item_ref": "360",
                "status": "success",
                "retry_count": 2,
                "max_retries": 2,
                "remaining_queue_count": 1,
            },
            env_zone="workstation",
            allow_cloud_escalation=True,
            classifier_fn=clf,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(r_ok["next_action"], "advance_queue")

    def test_06_classifier_actions_and_post_decision_overrides(self) -> None:
        for action, fclass, status in (
            ("retry_transient", "transient_infra", "failed"),
            ("run_local_worker", "deterministic_code_bug", "failed"),
            ("advance_queue", "clean_pass", "success"),
            ("notify_human_blocked", "deterministic_code_bug", "failed"),
            ("escalate_frontier_planner", "merge_conflict_or_drift", "failed"),
        ):
            clf, calls = _make_mock_classifier(action, 0.91, fclass, reconcile_prob=0.12)
            res = eg.evaluate_transition_graph(
                {"work_item_ref": "360", "status": status, "retry_count": 0, "max_retries": 2},
                env_zone="workstation",
                allow_cloud_escalation=True,
                classifier_fn=clf,
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(res["next_action"], action)
            if action == "escalate_frontier_planner":
                cc = res["escalation_packet"]["create_conversation_payload"]
                self.assertEqual(cc["model"], "pro")
                self.assertTrue(cc["prompt"][0]["text"])

        # Low confidence overrides run_local_worker -> escalate_frontier_planner.
        clf_low, _ = _make_mock_classifier("run_local_worker", 0.55, "deterministic_code_bug", reconcile_prob=0.10)
        r_low = eg.evaluate_transition_graph(
            {"work_item_ref": "360", "status": "failed"},
            env_zone="workstation",
            allow_cloud_escalation=True,
            classifier_fn=clf_low,
        )
        self.assertEqual(r_low["next_action"], "escalate_frontier_planner")
        self.assertTrue(any("low_action_confidence" in r for r in r_low["escalation_reasons"]))

        # High reconciliation probability overrides advance_queue -> escalate_frontier_planner.
        clf_rec, _ = _make_mock_classifier("advance_queue", 0.92, "clean_pass", reconcile_prob=0.81)
        r_rec = eg.evaluate_transition_graph(
            {"work_item_ref": "360", "status": "success"},
            env_zone="workstation",
            allow_cloud_escalation=True,
            classifier_fn=clf_rec,
        )
        self.assertEqual(r_rec["next_action"], "escalate_frontier_planner")
        self.assertTrue(any("high_reconciliation_probability" in r for r in r_rec["escalation_reasons"]))

        # Security failure_class from local classifier while air-gapped clamps to fail-closed human review.
        clf_sec, _ = _make_mock_classifier("retry_transient", 0.95, "security_or_policy_gate", reconcile_prob=0.05)
        r_sec = eg.evaluate_transition_graph(
            {"work_item_ref": "360", "status": "failed"},
            env_zone="airgapped",
            classifier_fn=clf_sec,
            classifier_is_cloud=False,
        )
        self.assertEqual(r_sec["next_action"], "notify_human_blocked")
        self.assertTrue(r_sec["fail_closed"])

    def test_07_mermaid_flight_recorder_and_cli_smoke(self) -> None:
        sample = {
            "work_item_ref": "360",
            "run_id": 500,
            "branch": "feat/demo",
            "status": "failed",
            "failed_jobs": ["pytest"],
            "log_tail": "timed out waiting for pod to start",
            "retry_count": 0,
            "max_retries": 2,
        }
        buf_dry = io.StringIO()
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(sample))):
            with redirect_stdout(buf_dry):
                rc = eg.main(["--stdin", "--dry-run", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf_dry.getvalue())
        self.assertEqual(parsed["route_source"], "dry_run")
        self.assertFalse(parsed["cloud_egress_allowed"])

        buf_mmd = io.StringIO()
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(sample))):
            with redirect_stdout(buf_mmd):
                rc_m = eg.main(["--stdin", "--mermaid"])
        self.assertEqual(rc_m, 0)
        self.assertIn("stateDiagram-v2", buf_mmd.getvalue())
        self.assertIn("retry_transient", buf_mmd.getvalue())

        buf_fr = io.StringIO()
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(sample))):
            with redirect_stdout(buf_fr):
                rc_f = eg.main(["--stdin", "--flight-recorder", "--json"])
        self.assertEqual(rc_f, 0)
        capsule = json.loads(buf_fr.getvalue())
        self.assertEqual(capsule["schema_version"], eg.FLIGHT_RECORDER_EVENT_SCHEMA)
        self.assertEqual(capsule["event_type"], "meshworks.escalation_transition")
        self.assertIn("stateDiagram-v2", capsule["mermaid"])


if __name__ == "__main__":
    unittest.main()
