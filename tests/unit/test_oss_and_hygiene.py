# SPDX-License-Identifier: Apache-2.0
"""Unit tests for OSS guardrails, RFC-3986 credential guard, .ai/ hygiene, and v2 release gates."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from meshworks.airgap import enforce_airgap_socket_trap
from scripts import check_git_url_credentials as url_guard
from scripts import ci_verify
from scripts import sync_release_version


class OssAndHygieneUnitTests(unittest.TestCase):
    """Verify pre-commit config, RFC-3986 URL guard, .ai/ hygiene, guardrail docs, and v2 metadata."""

    def setUp(self) -> None:
        trap = enforce_airgap_socket_trap()
        trap.__enter__()
        self.addCleanup(trap.__exit__, None, None, None)

    def test_verify_ai_project_hygiene_and_repo_cleanliness(self) -> None:
        report = ci_verify.verify_ai_project_hygiene(REPO_ROOT)
        self.assertTrue(report["passed"], msg=report)
        if (REPO_ROOT / ".ai").is_dir():
            self.assertGreaterEqual(report["checked"], 8)
        self.assertEqual(report["violations"], 0)
        self.assertEqual(url_guard.find_credential_url_leaks(REPO_ROOT), [])
        self.assertEqual(ci_verify.find_crlf_files(REPO_ROOT), [])
        self.assertEqual(ci_verify.find_tool_repo_data_leaks(REPO_ROOT), [])

    def test_pre_commit_and_rfc3986_credential_guard(self) -> None:
        cfg_path = REPO_ROOT / ".pre-commit-config.yaml"
        self.assertTrue(cfg_path.is_file())
        raw = cfg_path.read_bytes()
        self.assertNotIn(b"\r\n", raw)
        text = raw.decode("utf-8")
        self.assertIn("https://github.com/gitleaks/gitleaks", text)
        self.assertIn("id: gitleaks", text)
        self.assertIn("id: rfc3986-git-url-credential-guard", text)
        self.assertIn("scripts/check_git_url_credentials.py", text)

        secret = "tok_live_987654321"
        bad_urls = [
            "https://" + f"user:{secret}@github.com/org/repo.git",
            "http://" + f"{secret}@gitlab.example.invalid/group/repo.git",
            "https://" + f":{secret}@example.invalid/repo.git",
            "git+https://" + f"oauth2:{secret}@example.invalid/repo.git",
            "git://" + f"user:{secret}@example.invalid/repo.git",
            "ssh://" + f"user:{secret}@example.invalid/repo.git",
            "git+ssh://" + f"user:{secret}@example.invalid/repo.git",
            "https://" + f"evil.invalid\\@user:{secret}@good.invalid/repo.git",
        ]
        for bad_url in bad_urls:
            is_bad, reason, redacted = url_guard.check_url_for_credentials(bad_url)
            self.assertTrue(is_bad)
            self.assertTrue(reason)
            self.assertIn("[REDACTED]", redacted)
            self.assertNotIn(secret, redacted)

        with TemporaryDirectory() as tmp:
            sample = Path(tmp) / "remotes.txt"
            sample.write_text(
                "remote = " + "https://" + f"oauth2:{secret}@example.invalid/org/repo.git\n",
                encoding="utf-8",
                newline="\n",
            )
            findings = url_guard.scan_files([sample], root=Path(tmp))
            self.assertEqual(len(findings), 1)
            self.assertIn("[REDACTED]", findings[0].format())
            self.assertNotIn(secret, findings[0].format())
            self.assertEqual(url_guard.main([str(sample), "--root", tmp]), 1)

        for safe_url in (
            "https://github.com/org/repo.git",
            "https://example.invalid/@maintainer/meshworks",
            "https://example.invalid/search?email=dev@example.invalid",
            "https://example.invalid/repo.git#user@tag",
            "ssh://git@github.com/org/repo.git",
            "git+ssh://git@gitlab.example.invalid/org/repo.git",
        ):
            is_bad, reason, _ = url_guard.check_url_for_credentials(safe_url)
            self.assertFalse(is_bad, msg=f"Unexpected rejection ({reason}) for {safe_url!r}")

        self.assertEqual(
            url_guard.scan_text_for_credential_urls("git@github.com:org/repo.git\nMaintainer <oss@example.invalid>\n"),
            [],
        )

    def test_guardrail_docs_and_v2_release_metadata(self) -> None:
        required_docs = [
            REPO_ROOT / "docs" / "SECURITY_GUARDRAILS.md",
            REPO_ROOT / "docs" / "ADR-001-fail-closed-guardrails.md",
        ]
        if (REPO_ROOT / ".ai").is_dir():
            required_docs.append(REPO_ROOT / ".ai" / "design" / "security-guardrails.md")
        required_concepts = (
            "Inverted Trust Pyramid",
            "Bell-LaPadula",
            "No Write-Down",
            "Vault-Ref-Only",
            "Human-Only Security Prompts",
            "Emergency Diversion",
            "After-Action Review",
            "Central Brain",
            "OpsCryer",
        )
        forbidden_markers = ("/home/", "/Users/", "C:\\Users\\", "CODEOWNERS", "home" + ".arpa", "duckdns" + ".org")

        for doc_path in required_docs:
            self.assertTrue(doc_path.is_file(), msg=f"Missing guardrail doc: {doc_path}")
            content = doc_path.read_text(encoding="utf-8")
            for concept in required_concepts:
                self.assertIn(concept.lower(), content.lower(), msg=f"{doc_path} missing {concept!r}")
            for marker in forbidden_markers:
                self.assertNotIn(marker.lower(), content.lower(), msg=f"{doc_path} leaked {marker!r}")

        gitlab_ci = REPO_ROOT / ".gitlab-ci.yml"
        if gitlab_ci.is_file():
            ci_text = gitlab_ci.read_text(encoding="utf-8")
            self.assertIn("- if: $CI_COMMIT_BRANCH", ci_text)
            self.assertIn("- if: $CI_COMMIT_TAG", ci_text)

        self.assertEqual(sync_release_version.main(["--check", "--repo-root", str(REPO_ROOT)]), 0)
        self.assertIn("## [2.0.0]", (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))

        # Verify .release-it.json uses public GitHub links (zero internal hostnames) and runs sync hook.
        rit_path = REPO_ROOT / ".release-it.json"
        self.assertTrue(rit_path.is_file())
        rit_text = rit_path.read_text(encoding="utf-8")
        for marker in ("home" + ".arpa", "duckdns" + ".org"):
            self.assertNotIn(marker, rit_text.lower())
        rit_cfg = json.loads(rit_text)
        self.assertEqual(
            rit_cfg["plugins"]["@release-it/conventional-changelog"]["context"]["repoUrl"],
            "https://github.com/nahallacman/meshworks",
        )
        self.assertEqual(
            rit_cfg["hooks"]["after:bump"],
            "python3 scripts/sync_release_version.py ${version}",
        )

    def test_sync_release_version_prerelease_stable_drift_and_lf(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            init_file = root / "src" / "meshworks" / "__init__.py"
            init_file.parent.mkdir(parents=True, exist_ok=True)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "meshworks"\nversion = "2.1.0-rc.1"\n',
                encoding="utf-8",
                newline="\n",
            )
            init_file.write_text(
                '# SPDX-License-Identifier: Apache-2.0\n__version__ = "2.0.0"\n',
                encoding="utf-8",
                newline="\n",
            )

            # Drift detected before sync.
            self.assertEqual(sync_release_version.main(["--check", "--repo-root", str(root)]), 1)

            # Dry-run leaves disk untouched.
            dry = sync_release_version.sync_release_version("2.1.0-rc.1", repo_root=root, dry_run=True)
            self.assertTrue(dry["ok"])
            self.assertEqual(dry["updated_files"], ["src/meshworks/__init__.py"])
            self.assertIn('__version__ = "2.0.0"', init_file.read_text(encoding="utf-8"))

            # Apply prerelease sync and verify strict LF and parity.
            applied = sync_release_version.sync_release_version("2.1.0-rc.1", repo_root=root)
            self.assertTrue(applied["ok"])
            self.assertNotIn(b"\r\n", init_file.read_bytes())
            self.assertEqual(sync_release_version.main(["--check", "--repo-root", str(root)]), 0)

            # Apply stable sync matching updated pyproject.toml.
            (root / "pyproject.toml").write_text(
                '[project]\nname = "meshworks"\nversion = "2.1.0"\n',
                encoding="utf-8",
                newline="\n",
            )
            self.assertEqual(sync_release_version.main(["--check", "--repo-root", str(root)]), 1)
            self.assertEqual(sync_release_version.main(["2.1.0", "--repo-root", str(root)]), 0)
            self.assertEqual(sync_release_version.main(["--check", "--repo-root", str(root)]), 0)
            self.assertNotIn(b"\r\n", init_file.read_bytes())

    def test_pypi_oidc_workflow_and_build_constraints(self) -> None:
        constraints = REPO_ROOT / "packaging" / "build-constraints.txt"
        self.assertTrue(constraints.is_file())
        self.assertNotIn(b"\r\n", constraints.read_bytes())
        pin_lines = [
            ln.strip()
            for ln in constraints.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        self.assertGreaterEqual(len(pin_lines), 2)
        for pin in pin_lines:
            self.assertRegex(pin, r"^[A-Za-z0-9._-]+==[A-Za-z0-9._-]+$", f"Unpinned constraint: {pin}")

        wf = REPO_ROOT / ".github" / "workflows" / "publish-pypi.yml"
        self.assertTrue(wf.is_file())
        wf_text = wf.read_text(encoding="utf-8")
        self.assertNotIn("\r\n", wf_text)
        self.assertIn("workflow_dispatch:", wf_text)
        self.assertIn("persist-credentials: false", wf_text)
        self.assertIn("PIP_CONSTRAINT", wf_text)
        self.assertIn("id-token: write", wf_text)
        self.assertEqual(wf_text.count("id-token: write"), 1)
        self.assertIn("!contains(github.ref_name, '-')", wf_text)
        self.assertIn("https://pypi.org/p/meshworks", wf_text)
        self.assertIn("attestations: true", wf_text)
        for line in wf_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("- uses:") or stripped.startswith("uses:"):
                ref = stripped.split("uses:", 1)[1].strip().split("#", 1)[0].strip()
                self.assertRegex(ref, r"@[0-9a-f]{40}$", f"Unpinned GitHub Action: {ref}")


if __name__ == "__main__":
    unittest.main()
