# SPDX-License-Identifier: Apache-2.0
"""Offline air-gapped tests for local-only NVIDIA SkillSpector bundle receipt gating."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest

from meshworks.airgap import enforce_airgap_socket_trap
from meshworks.bundle_loader import list_predumped_harnesses
from meshworks.cast import cast_task
from meshworks.skillspector_gate import (
    ADVISORY_BOUNDARY_NOTICE,
    SKILLSPECTOR_VERIFICATION_SCHEMA,
    build_local_skillspector_receipt,
    compute_bundle_skills_sha256,
    load_bundle_skillspector_receipt,
    verify_bundle_skillspector_receipt,
    verify_skillspector_receipt,
)


def _write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def _make_bundle(
    root: Path,
    *,
    skill_id: str = "demo-skill",
    source_tier: str = "company",
    classification: dict[str, object] | None = None,
    bundle_sha256: str = "abc123",
    receipt: dict[str, object] | None = None,
    receipt_mode: str = "file",
) -> Path:
    anchor_rel = f"anchors/{skill_id}.json"
    anchor: dict[str, object] = {
        "schema_version": "brain-context-anchor/v1",
        "skill_id": skill_id,
        "source_tier": source_tier,
        "version": "1.0.0",
        "default_playbook": "safe-check",
        "command_templates": ["echo {target}"],
        "verification_checks": ["check output"],
        "stop_conditions": ["stop on error"],
    }
    if classification is not None:
        anchor["classification"] = classification
    _write_json(root / anchor_rel, anchor)
    manifest: dict[str, object] = {
        "schema_version": "brain-predumped-bundle/v1",
        "project_id": "demo",
        "bundle_sha256": bundle_sha256,
        "skills": [
            {
                "id": skill_id,
                "name": skill_id,
                "source_tier": source_tier,
                "version": "1.0.0",
                "default_playbook": "safe-check",
                "keywords": ["demo", skill_id],
                "context_anchor_path": anchor_rel,
            }
        ],
    }
    if receipt is not None and receipt_mode == "inline":
        manifest["skillspector_receipt"] = receipt
    elif receipt is not None and receipt_mode == "file":
        _write_json(root / "skillspector-report.json", receipt)
    _write_json(root / "bundle-manifest.json", manifest)
    return root


class TestSkillSpectorGate(unittest.TestCase):
    """Verify local-only receipt gating, tamper checks, MLS separation, and backward compatibility."""

    def setUp(self) -> None:
        self._trap = enforce_airgap_socket_trap()
        self._trap.__enter__()

    def tearDown(self) -> None:
        self._trap.__exit__(None, None, None)

    def test_ci_report_compat_and_epistemic_boundary(self) -> None:
        receipt = build_local_skillspector_receipt(
            skills=[{"name": "demo-skill", "score": 10, "recommendation": "SAFE"}],
            mls_egress_clamped=False,
        )
        res = verify_skillspector_receipt(receipt, skill_id="demo-skill", require_receipt=True)
        self.assertEqual(res["schema_version"], SKILLSPECTOR_VERIFICATION_SCHEMA)
        self.assertTrue(res["allowed"])
        self.assertEqual(res["status"], "verified")
        self.assertTrue(res["local_only_verified"])
        self.assertFalse(res["guarantees_zero_exfiltration"])
        self.assertTrue(res["advisory_defense_in_depth_only"])
        self.assertEqual(res["advisory_notice"], ADVISORY_BOUNDARY_NOTICE)
        self.assertEqual(res["max_score_observed"], 10)

    def test_local_only_and_threshold_failures_fail_closed(self) -> None:
        bad_llm = build_local_skillspector_receipt(skills=[{"name": "s", "score": 5}])
        bad_llm["raw_report"]["skills"][0]["metadata"]["llm_requested"] = True
        self.assertFalse(verify_skillspector_receipt(bad_llm)["allowed"])

        bad_local = build_local_skillspector_receipt(skills=[{"name": "s", "score": 5}])
        bad_local["local_only"] = False
        self.assertFalse(verify_skillspector_receipt(bad_local)["allowed"])

        incomplete = build_local_skillspector_receipt(skills=[{"name": "s", "score": 5, "is_complete": False}])
        self.assertFalse(verify_skillspector_receipt(incomplete)["allowed"])

        dni = build_local_skillspector_receipt(skills=[{"name": "s", "score": 90, "recommendation": "DO_NOT_INSTALL"}])
        self.assertFalse(verify_skillspector_receipt(dni)["allowed"])

        caution = build_local_skillspector_receipt(skills=[{"name": "s", "score": 30, "recommendation": "CAUTION"}])
        self.assertTrue(verify_skillspector_receipt(caution, fail_on_caution=False)["allowed"])
        self.assertFalse(verify_skillspector_receipt(caution, fail_on_caution=True)["allowed"])

        over = build_local_skillspector_receipt(skills=[{"name": "s", "score": 55}])
        self.assertFalse(verify_skillspector_receipt(over, max_risk_score=50)["allowed"])

        bool_score = build_local_skillspector_receipt(skills=[{"name": "s", "score": 0}])
        bool_score["raw_report"]["skills"][0]["risk_assessment"]["score"] = True
        self.assertFalse(verify_skillspector_receipt(bool_score)["allowed"])

        forged = build_local_skillspector_receipt(skills=[{"name": "s", "score": 0}])
        forged["guarantees_zero_exfiltration"] = True
        self.assertFalse(verify_skillspector_receipt(forged)["allowed"])

        blockers = build_local_skillspector_receipt(skills=[{"name": "s", "score": 0}])
        blockers["blocking_reasons"] = ["residual_warning"]
        self.assertFalse(verify_skillspector_receipt(blockers)["allowed"])

    def test_mls_clamp_required_and_cannot_bypass_clearance(self) -> None:
        unclamped = build_local_skillspector_receipt(
            skills=[{"name": "secret-skill", "score": 0}],
            mls_egress_clamped=False,
        )
        res = verify_skillspector_receipt(unclamped, classification_rank=30)
        self.assertFalse(res["allowed"])
        self.assertTrue(any("MLS_EGRESS_CLAMP_REQUIRED" in r for r in res["blocking_reasons"]))

        with tempfile.TemporaryDirectory(prefix="mw-sp-mls-") as tmp:
            clamped = build_local_skillspector_receipt(
                skills=[{"name": "secret-skill", "score": 0}],
                mls_egress_clamped=True,
            )
            bundle = _make_bundle(
                Path(tmp),
                skill_id="secret-skill",
                classification={"rank": 30, "compartments": ["restricted"]},
                receipt=clamped,
            )
            with self.assertRaises(PermissionError):
                cast_task(
                    target="svc-alpha",
                    skill_id="secret-skill",
                    bundle_dir=bundle,
                    clearance_rank=0,
                    clearance_compartments=[],
                    require_skillspector_receipt=True,
                )

    def test_external_tier_requires_receipt_and_internal_keeps_advisory_compat(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mw-sp-ext-") as tmp:
            ext_bundle = _make_bundle(Path(tmp) / "ext", skill_id="community-tool", source_tier="external")
            with self.assertRaises(PermissionError):
                cast_task(target="svc-a", skill_id="community-tool", bundle_dir=ext_bundle)

            receipt = build_local_skillspector_receipt(
                skills=[{"name": "community-tool", "score": 12}],
                mls_egress_clamped=False,
            )
            _write_json(ext_bundle / "skillspector-report.json", receipt)
            env = cast_task(target="svc-a", skill_id="community-tool", bundle_dir=ext_bundle)
            sp = env["security_posture"]["skillspector_verification"]
            self.assertEqual(sp["status"], "verified")
            self.assertFalse(sp["guarantees_zero_exfiltration"])

            int_bundle = _make_bundle(Path(tmp) / "int", skill_id="internal-tool", source_tier="company")
            listing = list_predumped_harnesses(bundle_dir=int_bundle)
            self.assertEqual(listing["brain_checks_performed"], 0)
            self.assertEqual(listing["skillspector_verification"]["status"], "advisory_missing_receipt")
            env_int = cast_task(target="svc-b", skill_id="internal-tool", bundle_dir=int_bundle)
            self.assertEqual(env_int["security_posture"]["skillspector_verification"]["status"], "advisory_missing_receipt")
            with self.assertRaises(PermissionError):
                cast_task(
                    target="svc-b",
                    skill_id="internal-tool",
                    bundle_dir=int_bundle,
                    require_skillspector_receipt=True,
                )

    def test_tamper_digest_detection_and_path_traversal_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mw-sp-tamper-") as tmp:
            bundle = _make_bundle(Path(tmp) / "b", skill_id="verify-me", bundle_sha256="deadbeef")
            digest = compute_bundle_skills_sha256(bundle)
            receipt = build_local_skillspector_receipt(
                skills=[{"name": "verify-me", "score": 5}],
                bundle_sha256="deadbeef",
                skills_sha256=digest,
                covers_all_bundle_skills=True,
            )
            _write_json(bundle / "skillspector-receipt.json", receipt)
            ok = verify_bundle_skillspector_receipt(bundle, require_digest_match=True, require_receipt=True)
            self.assertTrue(ok["allowed"])
            self.assertTrue(ok["digest_verified"])

            # Mutate anchor file after receipt generation -> must fail digest check.
            anchor_path = bundle / "anchors" / "verify-me.json"
            anchor_doc = json.loads(anchor_path.read_text(encoding="utf-8"))
            anchor_doc["command_templates"] = ["echo tampered"]
            _write_json(anchor_path, anchor_doc)
            tampered = verify_bundle_skillspector_receipt(bundle, require_digest_match=True, require_receipt=True)
            self.assertFalse(tampered["allowed"])
            self.assertTrue(any("RECEIPT_DIGEST_MISMATCH" in r for r in tampered["blocking_reasons"]))

            # Unsafe manifest path traversal and symlink escape rejected.
            bad_bundle = Path(tmp) / "bad"
            _make_bundle(bad_bundle, skill_id="esc")
            manifest = json.loads((bad_bundle / "bundle-manifest.json").read_text(encoding="utf-8"))
            manifest["skillspector_receipt_path"] = "../escape.json"
            _write_json(bad_bundle / "bundle-manifest.json", manifest)
            with self.assertRaises(ValueError):
                load_bundle_skillspector_receipt(bad_bundle)

            outside = Path(tmp) / "outside.json"
            _write_json(outside, receipt)
            sym_bundle = Path(tmp) / "sym"
            _make_bundle(sym_bundle, skill_id="sym")
            link = sym_bundle / "skillspector-receipt.json"
            try:
                os.symlink(outside, link)
                symlink_ok = True
            except OSError:
                symlink_ok = False
            if symlink_ok:
                with self.assertRaises(ValueError):
                    load_bundle_skillspector_receipt(sym_bundle)

    def test_max_age_hours_staleness_and_future_skew(self) -> None:
        now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        fresh = build_local_skillspector_receipt(
            skills=[{"name": "s", "score": 0}],
            generated_at=(now - timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
        )
        self.assertTrue(verify_skillspector_receipt(fresh, max_age_hours=24, now_utc=now)["allowed"])

        stale = build_local_skillspector_receipt(
            skills=[{"name": "s", "score": 0}],
            generated_at=(now - timedelta(hours=48)).isoformat().replace("+00:00", "Z"),
        )
        res_stale = verify_skillspector_receipt(stale, max_age_hours=24, now_utc=now)
        self.assertFalse(res_stale["allowed"])
        self.assertTrue(any("RECEIPT_EXPIRED" in r for r in res_stale["blocking_reasons"]))

        future = build_local_skillspector_receipt(
            skills=[{"name": "s", "score": 0}],
            generated_at=(now + timedelta(hours=2)).isoformat().replace("+00:00", "Z"),
        )
        self.assertFalse(verify_skillspector_receipt(future, max_age_hours=24, now_utc=now)["allowed"])


if __name__ == "__main__":
    unittest.main()
