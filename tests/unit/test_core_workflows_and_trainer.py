# SPDX-License-Identifier: Apache-2.0
"""Unit tests for golf scoring, KnowledgeGraph, graph slicing, triage, workflow, and 6-gate trainer."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from meshworks import (
    SYNTHETIC_BASELINE_ARCHETYPES,
    KnowledgeGraph,
    KnowledgeGraphModelTrainer,
    OperationalGolfScoreTracker,
    build_ecosystem_knowledge_graph,
    build_graph_brief,
    evaluate_guessing_golf_score,
    extract_clean_yaml_block,
    get_node_slice,
    get_project_slice,
    recommend_tier_for_archetype,
    resolve_incident_triage,
    run_operational_golf_course_benchmark,
    run_workflow,
    score_golf,
    score_per_request_golf,
    select_min_request_cost_model,
    train_case,
    train_per_request_archetypes,
    wilson_score_lower_bound,
)
from meshworks import golf, graph, triage, workflow
from meshworks.airgap import enforce_airgap_socket_trap


class CoreWorkflowsAndTrainerUnitTests(unittest.TestCase):
    """Verify golf, graph, slicer, triage, workflow, CLI entrypoints, and 6-gate archetype trainer."""

    def setUp(self) -> None:
        tmp_home = TemporaryDirectory(prefix="mw-test-home-")
        self.addCleanup(tmp_home.cleanup)
        env_patch = patch.dict(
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

    def test_golf_scoring_tracker_course_and_per_request_golf(self) -> None:
        clean = score_golf("Verified rollout deployment completed with 3 ready replicas.")
        self.assertEqual(clean["score"], 0)
        self.assertEqual(clean["grade"], "PAR_GROUNDED")
        self.assertEqual(score_golf("Maybe this should work after restart.")["grade"], "BOGEY_SPECULATIVE")
        self.assertEqual(
            score_golf("I think maybe it probably might work.")["grade"],
            "DOUBLE_BOGEY_HALLUCINATION_RISK",
        )

        tracker = OperationalGolfScoreTracker("rollout status")
        tracker.record_stroke("k8s-deploy-rollout", ["kubectl get pods -A"], [0], True)
        rep = tracker.get_score_report()
        self.assertEqual(rep["rating"], "HOLE_IN_ONE_FIRST_TRY_SUCCESS")
        self.assertTrue(rep["is_hole_in_one"])

        course = run_operational_golf_course_benchmark()
        self.assertEqual(course["course_holes_count"], 5)
        self.assertEqual(course["first_try_accuracy_percent"], 100.0)
        self.assertEqual(course["score_relative_to_par"], 0)

        legacy = evaluate_guessing_golf_score("I guess maybe try running rm -rf /tmp/x")
        self.assertGreaterEqual(legacy["golf_score"], 8)
        self.assertFalse(legacy["is_hole_in_one"])

        self.assertEqual(score_per_request_golf(0.0, 0.0, True, baseline_requests=1.0)["grade"], "EAGLE_ZERO_LLM_REQUESTS")
        chatter = score_per_request_golf(15.0, 0.25, True, baseline_requests=1.0)
        self.assertTrue(chatter["chatter_regression"])
        self.assertEqual(chatter["grade"], "BOGEY_CHATTER_REGRESSION")
        disq = score_per_request_golf(1.0, 4.0, 0.95, baseline_requests=1.0)
        self.assertTrue(disq["disqualified"])
        self.assertEqual(disq["grade"], "DISQUALIFIED_UNRELIABLE")

    def test_knowledge_graph_slicing_watch_alerts_and_cli_export(self) -> None:
        list_graph = {
            "nodes": [
                {"id": "sys-api", "label": "API", "kind": "service"},
                {"id": "sys-db", "label": "DB", "kind": "database"},
                {"id": "sys-storage", "label": "Storage", "kind": "storage"},
            ],
            "edges": [
                {"source": "sys-api", "target": "sys-db", "relation": "depends_on"},
                {"source": "sys-db", "target": "sys-storage", "relation": "depends_on"},
            ],
        }
        hop1 = get_node_slice("api", list_graph, depth=1)
        self.assertTrue(hop1["found"])
        self.assertEqual(set(hop1["subgraph"]["nodes"]), {"sys-api", "sys-db"})
        hop2 = get_node_slice("sys-api", list_graph, depth=2)
        self.assertEqual(set(hop2["subgraph"]["nodes"]), {"sys-api", "sys-db", "sys-storage"})

        catalog = {
            "projects": [{"id": "mw", "name": "meshworks", "path": "/dev/meshworks", "branch": "main"}],
            "tasks": [{"id": "TASK-1", "project": "meshworks", "title": "Parity", "status": "in_progress"}],
            "mrs": [{"id": "MR-1", "iid": 7, "repo": "meshworks", "title": "feat: parity", "status": "opened"}],
        }
        ps = get_project_slice("meshworks", catalog)
        self.assertIsNotNone(ps)
        self.assertEqual(len(ps["active_tasks"]), 1)
        self.assertEqual(len(ps["active_mrs"]), 1)

        brief = build_graph_brief(list_graph)
        self.assertEqual(brief["graph_summary"]["node_count"], 3)
        self.assertEqual(brief["graph_summary"]["edge_count"], 2)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "skills-manifest.json"
            state_path = root / "skill_watch_state.json"
            alerts_path = root / "skill_watch_alerts.json"
            out_path = root / "exported-kg.json"

            manifest_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "skills": [
                            {
                                "id": "deploy-k8s",
                                "name": "Deploy to K8s",
                                "source": "personal",
                                "version": "2.0.0",
                                "category": "platform",
                                "description": "Personal k8s rollout skill",
                            },
                            {
                                "id": "review-mr",
                                "name": "Review MR",
                                "source": "company",
                                "version": "1.0.0",
                                "category": "process",
                                "description": "Review merge requests",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            kg = KnowledgeGraph()
            self.assertEqual(kg.load_from_brain_manifest(manifest_path), 2)
            dd = kg.drilldown("tier:personal")
            self.assertTrue(dd["found"])
            self.assertEqual(dd["children"][0]["node_id"], "skill:deploy-k8s")
            self.assertEqual(dd["parents"][0]["node_id"], "system:brain")
            self.assertFalse(get_node_slice("skill:nonexistent", kg.to_dict())["found"])

            state_path.write_text(
                json.dumps(
                    {
                        "sources": {
                            "personal": {
                                "mode": "local",
                                "project_path": "local/personal-skills",
                                "last_seen_sha": "1111aaaa2222bbbb",
                                "last_checked_at": "2026-11-14T00:00:00Z",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            alerts_path.write_text(json.dumps({"alerts": []}), encoding="utf-8")
            first = build_ecosystem_knowledge_graph(
                manifest_path=manifest_path, watch_state_path=state_path, alerts_path=alerts_path
            )
            self.assertEqual(first["skills_loaded"], 2)
            self.assertEqual(first["watch_sources_loaded"], 1)
            self.assertIn("watch:personal", first["nodes"])

            alerts_path.write_text(
                json.dumps(
                    {
                        "alerts": [
                            {
                                "source": "personal",
                                "old_sha": "1111aaaa2222bbbb",
                                "new_sha": "3333cccc4444dddd",
                                "commit_message": "local skill update in personal: deploy-k8s",
                                "changed_skills": ["deploy-k8s"],
                                "detected_at": "2026-11-14T00:01:00Z",
                                "acknowledged": False,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rc = graph.main(
                [
                    "--manifest", str(manifest_path),
                    "--watch-state", str(state_path),
                    "--alerts", str(alerts_path),
                    "--output", str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            exported = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertNotEqual(exported["graph_revision"], first["graph_revision"])
            self.assertEqual(exported["watch_alerts_loaded"], 1)
            self.assertTrue(exported["nodes"]["skill:deploy-k8s"]["pending_watch_alert"])

    def test_triage_workflow_dynamic_skills_and_cli_entrypoints(self) -> None:
        self.assertEqual(
            extract_clean_yaml_block("Here:\n```yaml\napiVersion: v1\nkind: ConfigMap\n```\nDone."),
            "apiVersion: v1\nkind: ConfigMap",
        )
        for query in ("vmware click podman container", "comrade click podman container"):
            res = resolve_incident_triage(query, brain_manifest_path=Path("__nonexistent__.json"))
            self.assertEqual(res["status"], "escalate_no_match")
            self.assertEqual(res["score"], 0)

        with TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "skills-manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "skills": [
                            {
                                "id": "deploy-k8s",
                                "name": "Deploy to K8s",
                                "source": "personal",
                                "version": "2.0.0",
                                "category": "platform",
                                "description": "Rollout helper",
                            },
                            {
                                "id": "zfs-pool-scrub",
                                "name": "ZFS Pool Scrub",
                                "category": "storage",
                                "source": "company",
                                "version": "2.0.0",
                                "description": "Run scrub on ZFS storage pools",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            res = resolve_incident_triage("deploy k8s rollout status", brain_manifest_path=manifest_path)
            self.assertEqual(res["playbook"], "k8s-deploy-rollout")
            self.assertTrue(res["brain_skill_enriched"])
            self.assertEqual(res["brain_skill_tier"], "personal")

            scrub = resolve_incident_triage("run zfs pool scrub", brain_manifest_path=manifest_path)
            self.assertEqual(scrub["playbook"], "skill-zfs-pool-scrub")
            self.assertEqual(scrub["matched_skill_id"], "zfs-pool-scrub")
            self.assertNotIn("brain_engine.cli", " ".join(scrub["commands"]))

            sync_pb = resolve_incident_triage("skill sync drift", brain_manifest_path=manifest_path)
            self.assertEqual(sync_pb["playbook"], "brain-skill-sync-drift")
            self.assertIn("omnibus skills sync", sync_pb["commands"])
            self.assertNotIn("brain_engine.cli", " ".join(sync_pb["commands"]))

            kg = KnowledgeGraph()
            kg.load_from_brain_manifest(manifest_path)
            self.assertTrue(train_case("deploy k8s rollout status", "k8s-deploy-rollout", kg.to_dict())["passed"])

            wf = run_workflow(
                "deploy k8s rollout status",
                candidate_output="Checked rollout and CI status.",
                brain_manifest_path=manifest_path,
            )
            self.assertEqual(wf["model_tier"], "deterministic_local")
            self.assertEqual(wf["golf_score"]["grade"], "PAR_GROUNDED")
            self.assertTrue(wf["graph_slice"]["found"])

        for mod, argv in (
            (triage, ["--query", "deploy k8s rollout status"]),
            (workflow, ["--task", "review merge request pipeline"]),
            (golf, ["--text", "Verified pod rollout completed"]),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mod.main(argv)
            self.assertEqual(rc, 0)
            self.assertIsInstance(json.loads(buf.getvalue()), dict)

    def test_trainer_6_gates_fail_closed_mls_clamp_and_require_empirical(self) -> None:
        self.assertIn("cli_crud_edit", SYNTHETIC_BASELINE_ARCHETYPES)
        self.assertGreater(wilson_score_lower_bound(20, 20), 0.80)
        self.assertEqual(wilson_score_lower_bound(0, 0), 0.0)

        trainer = KnowledgeGraphModelTrainer()
        eval_res = trainer.evaluate_model_accuracy()
        self.assertEqual(eval_res["covered_recall_percent"], 100.0)
        self.assertEqual(eval_res["adversarial_refusal_percent"], 100.0)
        self.assertEqual(eval_res["model_health"], "CONVERGED_HIGH_PRECISION")

        base_ep = {
            "symptom_keywords": ["nfs", "stale"],
            "explicit_commands": ["kubectl get pv"],
            "solution_summary": "Verify NFS mount health and recycle stuck PVC pod.",
        }
        for bad_links in ("__OMIT__", None, {}, {"grafana": "   "}, [], ["  "], "", "   ", 123):
            ep = dict(base_ep)
            if bad_links != "__OMIT__":
                ep["human_monitoring_links"] = bad_links
            gate_res = trainer.validate_candidate_episode_6_gates(
                ep, target_system_id="sys-storage", test_query="pod stuck with stale nfs handle"
            )
            self.assertFalse(gate_res["gates"]["gate_6_human_monitoring_links_present"])
            self.assertFalse(gate_res["all_gates_passed"])

        ok_res = trainer.validate_candidate_episode_6_gates(
            dict(base_ep, human_monitoring_links=["https://grafana.example.local/d/nfs"]),
            target_system_id="sys-storage",
            test_query="pod stuck with stale nfs handle",
            graph={"edges": [{"source": "a", "target": "b"}]},
        )
        self.assertTrue(ok_res["all_gates_passed"])

        cyclic = trainer.validate_candidate_episode_6_gates(
            {"symptom_keywords": ["one"], "explicit_commands": [], "solution_summary": "short", "human_monitoring_links": {}},
            target_system_id="sys-storage",
            test_query="unrelated",
            graph={"edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "a"}]},
        )
        self.assertFalse(cyclic["gates"]["gate_2_graph_dag_integrity"])

        # Synthetic priors, MLS clamp, and strict require_empirical enforcement.
        default_report = train_per_request_archetypes(env_zone="workstation")
        self.assertTrue(default_report["system1_curriculum_verified"])
        self.assertTrue(default_report["contains_synthetic_baselines"])
        self.assertFalse(default_report["empirical_verified"])
        self.assertEqual(default_report["nodes_by_archetype"]["kg_incident_triage"]["recommended_tier"], "system1_zero_llm")
        self.assertEqual(default_report["nodes_by_archetype"]["cli_crud_edit"]["recommended_tier"], "on_prem_openai")

        rec_cluster = recommend_tier_for_archetype("cli subcommand argparse edit", env_zone="in_cluster")
        self.assertEqual(rec_cluster["recommended_tier"], "carbon_medium")
        rec_unknown = recommend_tier_for_archetype("completely novel unclassified design task", env_zone="workstation")
        self.assertEqual(rec_unknown["recommended_tier"], "carbon_high")

        # MLS clamp at rank >= 20 blocks external cloud in selector, trainer, and unclassified fallback.
        stats = {
            "carbon_high": {"samples": 20, "successes": 20, "mean_requests": 1.0},
            "carbon_medium": {"samples": 20, "successes": 20, "mean_requests": 1.5},
            "on_prem_openai": {"samples": 20, "successes": 20, "mean_requests": 2.0},
        }
        clamped_sel = select_min_request_cost_model(stats, env_zone="in_cluster", classification_rank=20)
        self.assertIsNone(clamped_sel["selected_tier"])
        disq_by_id = {d["tier_id"]: d["disqualified_reasons"] for d in clamped_sel["disqualified_candidates"]}
        self.assertIn("mls_external_cloud_clamped", disq_by_id["carbon_high"])

        clamped_report = train_per_request_archetypes(env_zone="in_cluster", classification_rank=30)
        self.assertIsNone(clamped_report["nodes_by_archetype"]["cli_crud_edit"]["recommended_tier"])
        self.assertEqual(clamped_report["nodes_by_archetype"]["kg_incident_triage"]["recommended_tier"], "system1_zero_llm")

        self.assertEqual(
            recommend_tier_for_archetype("novel classified task", env_zone="workstation", classification_rank=30)["recommended_tier"],
            "on_prem_openai",
        )
        self.assertIn(
            recommend_tier_for_archetype("novel classified task", env_zone="in_cluster", classification_rank=30)["recommended_tier"],
            {"system1_zero_llm", "zero_token_cutoff"},
        )

        # require_empirical rejects synthetic baselines and honors custom empirical observations without fabricating samples.
        strict_report = train_per_request_archetypes(env_zone="workstation", require_empirical=True)
        self.assertIsNone(strict_report["nodes_by_archetype"]["cli_crud_edit"]["recommended_tier"])
        emp_report = train_per_request_archetypes(
            env_zone="workstation",
            require_empirical=True,
            custom_observations={
                "cli_crud_edit": {
                    "on_prem_openai": {"samples": 12, "successes": 12, "mean_requests": 1.5},
                    "flash": {"successes": 12, "mean_requests": 1.0},
                }
            },
        )
        cli_emp = emp_report["nodes_by_archetype"]["cli_crud_edit"]
        self.assertEqual(cli_emp["recommended_tier"], "on_prem_openai")
        self.assertTrue(cli_emp["empirical_verified"])
        flash_row = next(r for r in cli_emp["tier_evaluations"] if r["tier_id"] == "flash")
        self.assertEqual(flash_row["samples"], 0)
        self.assertFalse(flash_row["empirical_verified"])


if __name__ == "__main__":
    unittest.main()
