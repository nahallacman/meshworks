# SPDX-License-Identifier: Apache-2.0
"""Unit tests for OSS guardrails, RFC-3986 credential guard, .ai/ hygiene, and v2 release gates."""

from __future__ import annotations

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
        forbidden_markers = ("/home/", "/Users/", "C:\\Users\\", "CODEOWNERS", "home.arpa", "duckdns.org")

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

        import meshworks

        self.assertIn(f'version = "{meshworks.__version__}"', (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn(f"## [{meshworks.__version__}]", (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
