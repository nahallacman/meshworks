# SPDX-License-Identifier: Apache-2.0
"""Unit tests for unified SSRF, MLS airlock, Phase 3 bundle containment, and Wave A security hardening."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from meshworks import providers
from meshworks.airgap import enforce_airgap_socket_trap
from meshworks.cast import (
    cast_task,
    execute_cast,
    list_predumped_harnesses,
    select_predumped_anchor,
)
from meshworks.decision_tree import (
    extract_task_parameters,
    route_predumped_decision_tree,
)
from meshworks.models import resolve_cast_model_profile
from meshworks.prompt_packer import build_tailored_cast_harness
from meshworks.providers import is_external_cloud_provider
from meshworks.security import (
    MLS_EXTERNAL_CLOUD_CLAMP_RANK,
    assert_resolved_endpoint_safe,
    dominates_classification,
    is_blocked_ssrf_ip,
    is_local_cast_endpoint,
    is_private_or_loopback_ip,
    validate_cast_target,
    validate_endpoint_url,
)
from meshworks.triage import resolve_incident_triage
from meshworks.workflow import run_workflow


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text.replace("\r\n", "\n"))


def _find_forbidden_keys(obj: object, forbidden: tuple[str, ...] = ("token", "secret"), prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            lowered = str(key).strip().lower()
            path = f"{prefix}.{key}" if prefix else str(key)
            if lowered in forbidden:
                found.append(path)
            found.extend(_find_forbidden_keys(value, forbidden=forbidden, prefix=path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_find_forbidden_keys(item, forbidden=forbidden, prefix=f"{prefix}[{idx}]"))
    return found


def _minimal_tree_with_public_and_secret() -> dict:
    return {
        "schema_version": "brain-context-decision-tree/v1",
        "root_id": "dtree:root",
        "agents": {
            "agent:public-helper": {
                "label": "Public Helper",
                "default_model_tier": "small_local",
                "persona_directive": "Act strictly from verified public facts.",
            }
        },
        "decision_nodes": {
            "dtree:root": {
                "label": "Root",
                "default_next": "ctxpack:public-ops",
                "predicates": [
                    {
                        "id": "pred-secret-crown-jewel",
                        "match_any_tokens": ["secret", "crown"],
                        "next_node": "ctxpack:secret-crown-pack",
                    },
                    {
                        "id": "pred-missing-sliced-node",
                        "match_any_tokens": ["ghost"],
                        "next_node": "ctxpack:secret-sliced-away",
                    },
                ],
            }
        },
        "context_packs": {
            "ctxpack:public-ops": {
                "classification": {"rank": 0, "compartments": []},
                "label": "Public Ops Pack",
                "summary": "Public operational guidance.",
                "task_family": "public_ops",
                "tier": "company",
                "recommended_agent": "agent:public-helper",
                "system_directive": "Check {target} in {namespace}.",
                "parameter_defaults": {
                    "target": "svc/public",
                    "namespace": "public",
                    "branch": "main",
                    "test_target": "tests",
                },
                "parameterized_commands": ["kubectl -n {namespace} get {target}"],
                "diagnostic_options": [
                    {
                        "option_id": "check_status",
                        "when": "service degraded",
                        "action_command": "kubectl -n {namespace} describe {target}",
                        "remediation": "Inspect pod readiness.",
                        "trigger_keywords": ["degraded"],
                    }
                ],
                "verification_gates": ["Command exits 0."],
                "stop_and_escalate": ["Escalate on repeated failure."],
                "decision_facts": ["Public fact."],
                "output_contract": ["status", "selected_option"],
            },
            "ctxpack:secret-crown-pack": {
                "classification": {"rank": 40, "compartments": ["crown-alpha"]},
                "label": "Secret Crown Pack",
                "summary": "Top secret operational playbook.",
                "task_family": "secret_crown",
                "tier": "group",
                "recommended_agent": "agent:public-helper",
                "system_directive": "Top secret ops on {target}.",
                "parameter_defaults": {"target": "enclave/crown", "namespace": "crown"},
                "parameterized_commands": ["echo classified"],
                "diagnostic_options": [],
                "verification_gates": ["Zero leakage."],
                "stop_and_escalate": [],
                "decision_facts": [],
                "output_contract": ["status"],
            },
        },
        "kg_neighbors_by_pack": {
            "ctxpack:public-ops": [
                {
                    "id": "svc:public-api",
                    "relation": "monitors",
                    "summary": "Public API gateway.",
                    "classification": {"rank": 0, "compartments": []},
                },
                {
                    "id": "svc:classified-nested",
                    "relation": "connects_to",
                    "summary": "Restricted nested classified neighbor.",
                    "classification": {"rank": 20, "compartments": ["crown-alpha"]},
                },
                {
                    "id": "svc:classified-flat",
                    "relation": "connects_to",
                    "summary": "Restricted flat classified neighbor.",
                    "classification_rank": 10,
                    "compartments": [],
                },
                {
                    "id": "svc:malformed-cls",
                    "relation": "connects_to",
                    "summary": "Neighbor with malformed string classification.",
                    "classification": "TOP_SECRET",
                },
            ]
        },
    }


class SecurityAndMlsUnitTests(unittest.TestCase):
    """Verify MLS airlock, anti-oracle redaction, SSRF/IMDS blocks, and symlink/traversal containment."""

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

    def test_mls_airlock_cloud_clamping_and_dominance(self) -> None:
        self.assertEqual(MLS_EXTERNAL_CLOUD_CLAMP_RANK, 20)
        self.assertTrue(is_local_cast_endpoint("local://zero-token-cutoff"))
        self.assertTrue(is_local_cast_endpoint("http://127.0.0.1:11434"))
        self.assertTrue(is_local_cast_endpoint("https://pair.internal/v1"))
        self.assertTrue(
            is_local_cast_endpoint(
                "https://pair.corp.example/v1",
                environ={"MESHWORKS_ALLOWED_HOST_SUFFIXES": ".corp.example"},
            )
        )
        self.assertTrue(is_local_cast_endpoint("http://172.20.1.210:8000"))
        self.assertFalse(is_local_cast_endpoint("https://api.openai.com/v1"))
        self.assertFalse(is_local_cast_endpoint("https://generativelanguage.googleapis.com"))

        self.assertTrue(is_external_cloud_provider("gemini"))
        self.assertTrue(is_external_cloud_provider("openai_compatible", "https://api.openai.com/v1"))
        self.assertFalse(is_external_cloud_provider("openai_compatible", "https://pair.internal/v1"))
        self.assertFalse(is_external_cloud_provider("ollama", "http://127.0.0.1:11434"))
        self.assertFalse(is_external_cloud_provider("deterministic_cutoff"))

        env = {"GEMINI_API_KEY": "placeholder-not-real", "OPENAI_API_KEY": "placeholder-not-real"}
        for rank in (20, 30):
            with self.assertRaises(PermissionError):
                resolve_cast_model_profile(provider="gemini", classification_rank=rank, environ=env)
            with self.assertRaises(PermissionError):
                resolve_cast_model_profile(
                    provider="openai_compatible",
                    endpoint_url="https://api.openai.com/v1",
                    classification_rank=rank,
                    environ=env,
                )

        downgraded = resolve_cast_model_profile(model_tier="cloud_flash_lite", classification_rank=20, environ=env)
        self.assertEqual(downgraded["tier_id"], "moderate_local")
        self.assertEqual(downgraded["provider"], "ollama")
        self.assertEqual(downgraded["model_resolution"]["downgrade_reason"], "mls_external_cloud_clamped")

        internal_allowed = resolve_cast_model_profile(model_tier="cloud_flash_lite", classification_rank=10, environ=env)
        self.assertEqual(internal_allowed["tier_id"], "cloud_flash_lite")
        self.assertEqual(internal_allowed["provider"], "gemini")

        npu_profile = resolve_cast_model_profile(
            model_tier="cloud_flash_lite", classification_rank=60, unavailable_providers=["ollama"], environ=env
        )
        self.assertEqual(npu_profile["tier_id"], "local_npu")
        pico_profile = resolve_cast_model_profile(
            model_tier="cloud_flash_lite",
            classification_rank=60,
            unavailable_providers=["ollama"],
            unavailable_tiers=["local_npu"],
            environ=env,
        )
        self.assertEqual(pico_profile["tier_id"], "pico_local")
        cutoff_profile = resolve_cast_model_profile(
            model_tier="cloud_flash_lite",
            classification_rank=60,
            unavailable_providers=["ollama", "openai_compatible"],
            environ=env,
        )
        self.assertEqual(cutoff_profile["tier_id"], "zero_token_cutoff")

        # Allowlist enforcement & local endpoint approval.
        pair_profile = resolve_cast_model_profile(
            provider="openai_compatible",
            endpoint_url="https://pair.internal/v1",
            classification_rank=30,
            allowed_providers=["openai_compatible", "ollama", "deterministic_cutoff"],
            environ={},
        )
        self.assertEqual(pair_profile["base_url"], "https://pair.internal/v1")
        with self.assertRaises(PermissionError):
            resolve_cast_model_profile(provider="gemini", classification_rank=0, allowed_providers=["ollama"])
        with self.assertRaises(PermissionError):
            resolve_cast_model_profile(model_tier="hydrogen", classification_rank=30, allowed_providers=["gemini"])

        # Dominance checks and posture stamping on cast_task().
        with self.assertRaises(PermissionError):
            cast_task(
                target="auth-gateway",
                classification_rank=30,
                compartments=["project:alpha"],
                clearance_rank=20,
                clearance_compartments=["project:alpha"],
                environ=env,
            )
        with self.assertRaises(PermissionError):
            cast_task(
                target="auth-gateway",
                classification_rank=30,
                compartments=["project:beta"],
                clearance_rank=50,
                clearance_compartments=["project:alpha"],
                environ=env,
            )

        envelope = cast_task(
            target="auth-gateway",
            model_tier="cloud_flash_lite",
            classification_rank=30,
            compartments=["project:alpha"],
            clearance_rank=50,
            clearance_compartments=["project:alpha", "group:core"],
            environ=env,
        )
        self.assertEqual(envelope["brain_checks_performed"], 0)
        self.assertEqual(envelope["provider"], "ollama")
        self.assertEqual(envelope["security_posture"]["classification_rank"], 30)
        self.assertEqual(envelope["security_posture"]["compartments"], ["project:alpha"])
        self.assertTrue(envelope["security_posture"]["external_cloud_clamped"])
        self.assertTrue(envelope["security_posture"]["clearance_checked"])
        self.assertFalse(envelope["security_posture"]["provider_is_external_cloud"])
        self.assertEqual(_find_forbidden_keys(envelope), [])

    def test_bundle_traversal_symlink_imds_ssrf_and_response_bounds(self) -> None:
        from scripts import ci_verify

        # SEC-03 path traversal & symlink containment.
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "bundle"
            root.mkdir()
            (Path(tmp) / "secret.json").write_text('{"secret": "do-not-read"}\n', encoding="utf-8")
            manifest = {
                "schema_version": "brain-predumped-bundle/v1",
                "skills": [{"id": "deploy-k8s", "context_anchor_path": "../../secret.json"}],
            }
            (root / "bundle-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                select_predumped_anchor(bundle_dir=root, allow_builtin_fallback=True)

            anchor_dir = root / "skills" / "deploy-k8s" / "references"
            anchor_dir.mkdir(parents=True)
            (anchor_dir / "context_anchor.json").write_text('{"skill_id": "deploy-k8s"}\n', encoding="utf-8")
            manifest["skills"][0]["context_anchor_path"] = "skills/deploy-k8s/references/context_anchor.json"
            (root / "bundle-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            orig_is_symlink = Path.is_symlink
            with patch.object(Path, "is_symlink", new=lambda p: True if p.name == "context_anchor.json" else orig_is_symlink(p)):
                with self.assertRaises(ValueError):
                    select_predumped_anchor(bundle_dir=root, allow_builtin_fallback=True)
            with patch.object(Path, "is_symlink", new=lambda p: True if p.name == "bundle-manifest.json" else orig_is_symlink(p)):
                with self.assertRaises(ValueError):
                    list_predumped_harnesses(bundle_dir=root)

        # SEC-05 & Wave A P1-7 unified SSRF / IMDS / octal / decimal / IPv4-mapped / AWS IPv6 IMDS checks.
        self.assertTrue(is_blocked_ssrf_ip("::ffff:169.254.169.254"))
        self.assertTrue(is_blocked_ssrf_ip("::ffff:0.0.0.0"))
        self.assertTrue(is_blocked_ssrf_ip("fd00:ec2::254"))
        self.assertFalse(is_private_or_loopback_ip("fd00:ec2::254"))
        self.assertFalse(is_private_or_loopback_ip("::ffff:169.254.169.254"))
        self.assertTrue(is_private_or_loopback_ip("fd12:3456:789a::1"))

        for blocked_url in (
            "http://169.254.169.254/latest/meta-data/",
            "http://[fe80::1]:8080/api",
            "http://0.0.0.0:11434/api/generate",
            "http://[::ffff:169.254.169.254]/latest/meta-data/",
            "http://[::ffff:0.0.0.0]:11434/api/generate",
            "http://[fd00:ec2::254]/latest/meta-data/",
            "http://224.0.0.1:8080/api",
            "http://[ff02::1]:8080/api",
            "http://metadata.google.internal./computeMetadata/v1/",
            "http://metadata.goog./v1",
            "http://instance-data./latest/meta-data/",
            "http://2852039166/latest/meta-data/",
            "http://0177.0.0.1:11434/api/generate",
            "http://0xA9FEA9FE/latest/meta-data/",
            "http://100.100.100.200/latest/meta-data/",
            "http://" + "user:pass@127.0.0.1:11434/api/generate",
        ):
            with self.subTest(blocked_url=blocked_url):
                with self.assertRaises(ValueError):
                    validate_endpoint_url(blocked_url)
                if "@" not in blocked_url:
                    self.assertFalse(is_local_cast_endpoint(blocked_url))
                    with self.assertRaises(ValueError):
                        assert_resolved_endpoint_safe(blocked_url)

        # Plaintext HTTP creds off loopback & tampered classified envelope blocked.
        env_custom = cast_task(target="pod/api", provider="ollama", endpoint_url="http://127.0.0.1:11434")
        env_custom["credential_env"] = "CUSTOM_PROXY_TOKEN"
        env_custom["provider_endpoint"] = "http://10.0.0.5:11434/api/generate"
        with self.assertRaises(PermissionError):
            execute_cast(env_custom, environ={"CUSTOM_PROXY_TOKEN": "topsecret"})

        tampered = dict(env_custom)
        tampered["provider"] = "openai_compatible"
        tampered["provider_endpoint"] = "https://api.openai.com/v1/chat/completions"
        tampered["security_posture"] = {"classification_rank": 20, "external_cloud_clamped": False}
        with self.assertRaises(PermissionError):
            execute_cast(tampered)

        # DNS resolution returning IMDS, public IP, RFC 5737, empty, or gaierror fails closed.
        dns_env = cast_task(target="pod/api", provider="ollama", endpoint_url="https://ollama.internal")
        for resolved_ip in ("169.254.169.254", "::ffff:169.254.169.254", "fd00:ec2::254"):
            rec = [(socket.AF_INET6 if ":" in resolved_ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (resolved_ip, 443))]
            with patch("meshworks.security.socket.getaddrinfo", return_value=rec):
                with self.assertRaises(ValueError):
                    execute_cast(dns_env)

        dns_clamped = deepcopy(dns_env)
        dns_clamped["security_posture"] = {"classification_rank": 30, "external_cloud_clamped": True}
        for ext_ip in (".".join(("93", "184", "216", "34")), "198.51.100.5"):
            rec = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ext_ip, 443))]
            with patch("meshworks.security.socket.getaddrinfo", return_value=rec):
                with self.assertRaises(PermissionError):
                    execute_cast(dns_clamped)

        with (
            patch("meshworks.security.socket.getaddrinfo", side_effect=socket.gaierror(-2, "temporary failure")),
            patch("urllib.request.OpenerDirector.open") as mock_open,
        ):
            with self.assertRaises(ValueError):
                execute_cast(dns_env)
            with self.assertRaises(PermissionError):
                execute_cast(dns_clamped)
            mock_open.assert_not_called()

        with patch("meshworks.security.socket.getaddrinfo", return_value=[]):
            with self.assertRaises(ValueError):
                assert_resolved_endpoint_safe("https://ollama.internal/api/generate")

        # Oversized HTTP response fails closed against MAX_CAST_RESPONSE_BYTES.
        class _FakeResp:
            status = 200

            def read(self, n: int = -1) -> bytes:
                del n
                return b"x" * 128

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> bool:
                return False

        loop_env = cast_task(target="pod/api", provider="ollama", endpoint_url="http://127.0.0.1:11434")
        with (
            patch.object(providers, "MAX_CAST_RESPONSE_BYTES", 64),
            patch("urllib.request.OpenerDirector.open", return_value=_FakeResp()),
        ):
            with self.assertRaises(ValueError):
                execute_cast(loop_env)

        # Tool-repo leak scanner catches forbidden KG JSON files.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "knowledge-graph.json").write_text("{}\n", encoding="utf-8", newline="\n")
            (root / "company-knowledge-graph.json").write_text("{}\n", encoding="utf-8", newline="\n")
            findings = ci_verify.find_tool_repo_data_leaks(root)
            self.assertIn("forbidden_graph_file:knowledge-graph.json", findings)
            self.assertIn("forbidden_graph_file:company-knowledge-graph.json", findings)

    def test_wave_a_dominance_anti_oracle_param_sanitization_and_neighbors(self) -> None:
        # Fail-closed dominance & malformed input rejection.
        self.assertTrue(dominates_classification({"rank": 0, "compartments": []}, None, None)[0])
        self.assertTrue(dominates_classification(None, None, None)[0])
        self.assertFalse(dominates_classification({"rank": 10, "compartments": []}, None, None)[0])
        self.assertFalse(dominates_classification({"rank": 0, "compartments": ["alpha"]}, None, None)[0])
        for malformed in (
            "SECRET", 50, ["alpha"], True,
            {"rank": "high", "compartments": []}, {"rank": None, "compartments": []},
            {"rank": True, "compartments": []}, {"rank": -1, "compartments": []},
            {"rank": 0, "compartments": "alpha"}, {"rank": 0, "compartments": b"alpha"},
            {"rank": 0, "compartments": 123}, {"rank": 0, "compartments": [123]},
        ):
            self.assertFalse(dominates_classification(malformed, 100, ["alpha", "a", "l", "p", "h"])[0])
        self.assertFalse(dominates_classification({"rank": 0, "compartments": ["a"]}, 100, "alpha")[0])
        self.assertFalse(dominates_classification({"rank": 0, "compartments": []}, True, [])[0])
        self.assertFalse(dominates_classification({"rank": 0, "compartments": []}, -5, [])[0])

        # Anti-oracle redaction in router & PermissionError messages.
        tree_doc = _minimal_tree_with_public_and_secret()
        routed = route_predumped_decision_tree(tree_doc, task_query="secret crown incident")
        self.assertEqual(routed["context_pack_id"], "ctxpack:public-ops")
        self.assertEqual(routed["pruned_candidates"][0]["node_id"], "[redacted]")
        self.assertEqual(routed["pruned_candidates"][0]["predicate_id"], "[redacted]")
        self.assertNotIn("required_label", routed["pruned_candidates"][0])
        for leaked in ("ctxpack:secret-crown-pack", "pred-secret-crown-jewel", "crown-alpha", "40"):
            self.assertNotIn(leaked, json.dumps(routed["pruned_candidates"]))

        routed_missing = route_predumped_decision_tree(tree_doc, task_query="ghost signal")
        self.assertEqual(routed_missing["pruned_candidates"][0]["reason"], "missing_from_slice")
        self.assertEqual(routed_missing["pruned_candidates"][0]["node_id"], "[redacted]")

        with self.assertRaises(PermissionError) as ctx_exp:
            route_predumped_decision_tree(tree_doc, task_query="anything", context_pack_id="ctxpack:secret-crown-pack")
        for leaked in ("ctxpack:secret-crown-pack", "crown-alpha", "40"):
            self.assertNotIn(leaked, str(ctx_exp.exception))

        locked_tree = deepcopy(tree_doc)
        locked_tree["context_packs"]["ctxpack:public-ops"]["classification"] = {"rank": 50, "compartments": ["vault-only"]}
        with self.assertRaises(PermissionError) as ctx_fb:
            route_predumped_decision_tree(locked_tree, task_query="normal check")
        for leaked in ("ctxpack:public-ops", "vault-only", "50"):
            self.assertNotIn(leaked, str(ctx_fb.exception))

        null_cls = deepcopy(tree_doc)
        null_cls["context_packs"]["ctxpack:public-ops"]["classification"] = None
        with self.assertRaises(PermissionError):
            route_predumped_decision_tree(null_cls, task_query="normal check", clearance_rank=100)

        locked_root = deepcopy(tree_doc)
        locked_root["decision_nodes"]["dtree:root"]["classification"] = {"rank": 20, "compartments": []}
        with self.assertRaises(PermissionError):
            route_predumped_decision_tree(locked_root, task_query="normal check")

        # Triage & workflow explicit clearance propagation.
        with tempfile.TemporaryDirectory(prefix="mw-wave-a-triage-") as tmp:
            bundle_dir = Path(tmp) / "bundle"
            _write_lf(bundle_dir / "decision-tree.json", json.dumps(tree_doc, indent=2) + "\n")
            pub_res = resolve_incident_triage(
                "secret crown incident", skills_mode="predumped", predumped_bundle_dir=bundle_dir, enable_live_probes=False
            )
            self.assertEqual(pub_res["context_pack_id"], "ctxpack:public-ops")
            auth_res = resolve_incident_triage(
                "secret crown incident",
                skills_mode="predumped",
                predumped_bundle_dir=bundle_dir,
                enable_live_probes=False,
                clearance_rank=40,
                clearance_compartments=["crown-alpha"],
            )
            self.assertEqual(auth_res["context_pack_id"], "ctxpack:secret-crown-pack")
            wf_denied = run_workflow(
                "secret crown incident",
                skills_mode="predumped",
                target="svc/public",
                predumped_bundle_dir=bundle_dir,
                clearance_rank=10,
                clearance_compartments=["other"],
            )
            self.assertEqual(wf_denied["context_pack_id"], "ctxpack:public-ops")
            self.assertEqual(wf_denied["triage"]["context_pack_id"], "ctxpack:public-ops")

        # Parameter allowlist & KG neighbor MLS filtering & empty diagnostic_options.
        params = extract_task_parameters(
            "check pod -n --all-namespaces branch ../../etc/passwd tests/../../secret.py",
            defaults={"target": "--flag-target", "namespace": "../escape", "branch": "-evil", "test_target": "tests/../../escape"},
        )
        self.assertEqual(params, {"target": "cluster-default", "namespace": "default", "branch": "main", "test_target": "tests"})
        for bad_val in ("--all-namespaces", "-o", "../../etc/passwd", "a..b", ".hidden"):
            with self.assertRaises(ValueError):
                validate_cast_target(bad_val)
            with self.assertRaises(ValueError):
                extract_task_parameters("check pod", target="pod/ok", explicit_params={"namespace": bad_val})

        routed_pub = route_predumped_decision_tree(tree_doc, task_query="normal check")
        self.assertEqual([n["id"] for n in routed_pub["kg_neighbors"]], ["svc:public-api"])
        routed_auth = route_predumped_decision_tree(
            tree_doc, task_query="normal check", clearance_rank=20, clearance_compartments=["crown-alpha"]
        )
        self.assertEqual(
            [n["id"] for n in routed_auth["kg_neighbors"]],
            ["svc:public-api", "svc:classified-nested", "svc:classified-flat"],
        )
        routed_empty = route_predumped_decision_tree(
            tree_doc, task_query="secret crown incident", clearance_rank=40, clearance_compartments=["crown-alpha"]
        )
        harness = build_tailored_cast_harness(routed_empty, target="enclave/crown", task_query="secret crown", tree_doc=tree_doc)
        self.assertEqual(harness["ranked_options"], [])
        self.assertEqual(harness["packed_options"], [])
        self.assertIn("Target -> enclave/crown", harness["user_prompt"])


if __name__ == "__main__":
    unittest.main()
