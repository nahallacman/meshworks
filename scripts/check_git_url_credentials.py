# SPDX-License-Identifier: Apache-2.0
"""Pure-Python RFC-3986 git-URL credential guard for pre-commit and offline CI.

Inspects text files for ``<scheme>://<userinfo>@<host>`` URLs that embed credentials
or tokens inside the RFC-3986 authority component. Standard passwordless SSH
remotes (``ssh://git@host/...`` or ``git+ssh://git@host/...`` without a
``:password`` separator) are allowed; all HTTP(S)/git/FTP/generic URLs with
``userinfo@`` and all ``ssh://`` URLs with passwords or malformed authorities
fail closed without echoing raw secret material.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Iterable, Sequence
from urllib.parse import urlsplit


REPO_ROOT = Path(__file__).resolve().parent.parent
_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".venv", "venv", "dist", "build"})

# Candidate RFC-3986 scheme://authority... tokens in text files.
_URI_CANDIDATE_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>`()\[\]{}]+")
_SSH_SCHEMES = frozenset({"ssh", "git+ssh"})
_TRAILING_PUNCT = ".,;:!?)]}"


@dataclass(frozen=True)
class CredentialUrlFinding:
    """Redacted finding for an RFC-3986 URL containing authority userinfo/credentials."""

    path: str
    line_number: int
    scheme: str
    redacted_url: str
    reason: str

    def format(self) -> str:
        return f"{self.path}:{self.line_number}: [{self.reason}] {self.redacted_url}"


def _clean_candidate(raw: str) -> str:
    return raw.rstrip(_TRAILING_PUNCT)


def _redact_authority(scheme: str, netloc: str, path: str) -> str:
    if "@" in netloc:
        _, host_part = netloc.rsplit("@", 1)
        safe_host = host_part or "<unknown-host>"
    else:
        safe_host = "<malformed-authority>"
    suffix = path if path else ""
    return f"{scheme}://[REDACTED]@{safe_host}{suffix}"


def check_url_for_credentials(raw_url: str) -> tuple[bool, str, str]:
    """Return ``(is_violation, reason, redacted_url)`` for a single candidate URL."""
    cleaned = _clean_candidate(raw_url)
    scheme_prefix = cleaned.split("://", 1)[0].lower()
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        if "@" in cleaned.split("://", 1)[1].split("/", 1)[0]:
            return True, "malformed_url_with_userinfo", f"{scheme_prefix}://[REDACTED]"
        return False, "", ""

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc
    if not netloc:
        return False, "", ""

    # Catch backslash authority-confusion tricks alongside standard userinfo '@'.
    has_at = "@" in netloc
    has_backslash = "\\" in netloc
    if not has_at and not has_backslash:
        return False, "", ""

    if has_backslash and has_at:
        return (
            True,
            "authority_backslash_confusion",
            _redact_authority(scheme, netloc.replace("\\", "/"), parsed.path),
        )

    if not has_at:
        return False, "", ""

    userinfo, _ = netloc.rsplit("@", 1)
    redacted = _redact_authority(scheme, netloc, parsed.path)

    if scheme in _SSH_SCHEMES:
        # Passwordless key-based SSH (e.g., ssh://git@github.com/org/repo.git) is valid;
        # embedded passwords or empty userinfo must fail closed.
        if not userinfo:
            return True, "empty_ssh_userinfo", redacted
        if ":" in userinfo or parsed.password is not None:
            return True, "embedded_ssh_password", redacted
        return False, "", ""

    # Non-SSH schemes (http, https, git, git+https, git+http, ftp, etc.) must never embed userinfo.
    if ":" in userinfo or parsed.password is not None:
        return True, "embedded_url_credentials", redacted
    return True, "embedded_url_userinfo", redacted


def scan_text_for_credential_urls(
    text: str,
    *,
    display_path: str = "<input>",
) -> list[CredentialUrlFinding]:
    """Scan multi-line text for RFC-3986 URLs containing embedded credentials or userinfo."""
    findings: list[CredentialUrlFinding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for match in _URI_CANDIDATE_RE.finditer(line):
            candidate = match.group(0)
            is_bad, reason, redacted = check_url_for_credentials(candidate)
            if is_bad:
                scheme = candidate.split("://", 1)[0].lower()
                findings.append(
                    CredentialUrlFinding(
                        path=display_path,
                        line_number=line_no,
                        scheme=scheme,
                        redacted_url=redacted,
                        reason=reason,
                    )
                )
    return findings


def _iter_repo_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in _SKIP_DIRS for part in rel_parts):
            continue
        yield path


def _is_likely_text(raw: bytes) -> bool:
    return b"\x00" not in raw


def scan_files(paths: Sequence[Path], *, root: Path = REPO_ROOT) -> list[CredentialUrlFinding]:
    """Scan explicit file paths for RFC-3986 credential URLs (skipping binary/missing files)."""
    findings: list[CredentialUrlFinding] = []
    for path in paths:
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if not _is_likely_text(raw):
            continue
        try:
            display_path = path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            display_path = path.as_posix()
        text = raw.decode("utf-8", errors="replace")
        findings.extend(scan_text_for_credential_urls(text, display_path=display_path))
    return findings


def find_credential_url_leaks(root: Path = REPO_ROOT) -> list[CredentialUrlFinding]:
    """Scan all non-skipped text files under ``root`` for embedded URL credentials."""
    return scan_files(list(_iter_repo_files(root)), root=root)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pure-Python RFC-3986 git-URL credential guard."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Optional file paths to inspect (scans entire repository when omitted).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root used for relative paths and full-tree scans.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.files:
        targets = [Path(item) if Path(item).is_absolute() else (Path.cwd() / item) for item in args.files]
        findings = scan_files(targets, root=root)
    else:
        findings = find_credential_url_leaks(root)

    if findings:
        print(
            f"[FAIL] Detected {len(findings)} RFC-3986 URL(s) with embedded credentials/userinfo:",
            file=sys.stderr,
        )
        for finding in findings:
            print(f"  - {finding.format()}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
