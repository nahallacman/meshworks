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
import os
from pathlib import Path
import re
import sys
from typing import Iterable, Sequence
from urllib.parse import unquote, urlsplit


REPO_ROOT = Path(__file__).resolve().parent.parent
_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".venv", "venv", "dist", "build", "node_modules"})
_MAX_SCAN_FILE_BYTES = 10 * 1024 * 1024

# Bounded scheme length prevents catastrophic backtracking on malformed inputs; allow ()[]{} in userinfo.
_URI_CANDIDATE_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]{0,31}://[^\s\"'<>`]+")
_PROTO_REL_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+.-]:)(?<![/])//[^\s\"'<>`/@]+@[^\s\"'<>`]+")
_SCP_CANDIDATE_RE = re.compile(
    r"(?<![:/\w])([^\s\"'<>`/@]+@[A-Za-z0-9._\[\]-]+:(?![0-9]+(?:[/\s\"'<>`]|$))[^\s\"'<>`]+)"
)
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
    prefix = f"{scheme}://" if scheme else "//"
    return f"{prefix}[REDACTED]@{safe_host}{suffix}"


def check_url_for_credentials(raw_url: str) -> tuple[bool, str, str]:
    """Return ``(is_violation, reason, redacted_url)`` for a single candidate URL or SCP remote."""
    cleaned = _clean_candidate(raw_url)
    is_proto_rel = cleaned.startswith("//") and "://" not in cleaned
    if "://" not in cleaned and not is_proto_rel:
        if "@" in cleaned and ":" in cleaned.rsplit("@", 1)[1]:
            userinfo, host_and_path = cleaned.rsplit("@", 1)
            # Flag SCP-style <user>:<pass>@<host>:<repo-path> (including %3a/%3A) while permitting <user>@<host>:<repo-path>.
            if ":" in userinfo or ":" in unquote(userinfo):
                return True, "embedded_scp_credentials", f"[REDACTED]@{host_and_path}"
        return False, "", ""

    scheme_prefix = "" if is_proto_rel else cleaned.split("://", 1)[0].lower()
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        authority = cleaned[2:].split("/", 1)[0] if is_proto_rel else cleaned.split("://", 1)[1].split("/", 1)[0]
        if "@" in authority:
            redacted_prefix = "//" if is_proto_rel else f"{scheme_prefix}://"
            return True, "malformed_url_with_userinfo", f"{redacted_prefix}[REDACTED]"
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
    decoded_userinfo = unquote(userinfo)
    redacted = _redact_authority(scheme, netloc, parsed.path)

    if scheme in _SSH_SCHEMES:
        # Passwordless key-based SSH (e.g., ssh://git@github.com/org/repo.git) is valid;
        # embedded plaintext or percent-encoded passwords (%3a/%3A) and empty userinfo fail closed.
        if not userinfo:
            return True, "empty_ssh_userinfo", redacted
        if ":" in userinfo or ":" in decoded_userinfo or parsed.password is not None:
            return True, "embedded_ssh_password", redacted
        return False, "", ""

    # Non-SSH schemes (http, https, git, protocol-relative //, etc.) must never embed userinfo.
    if ":" in userinfo or ":" in decoded_userinfo or parsed.password is not None:
        return True, "embedded_url_credentials", redacted
    return True, "embedded_url_userinfo", redacted


def scan_text_for_credential_urls(
    text: str,
    *,
    display_path: str = "<input>",
) -> list[CredentialUrlFinding]:
    """Scan multi-line text for RFC-3986, protocol-relative, and SCP credential URLs."""
    findings: list[CredentialUrlFinding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        covered_spans: list[tuple[int, int]] = []
        for match in _URI_CANDIDATE_RE.finditer(line):
            covered_spans.append(match.span())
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
        for match in _PROTO_REL_CANDIDATE_RE.finditer(line):
            if any(start <= match.start() and match.end() <= end for start, end in covered_spans):
                continue
            covered_spans.append(match.span())
            candidate = match.group(0)
            is_bad, reason, redacted = check_url_for_credentials(candidate)
            if is_bad:
                findings.append(
                    CredentialUrlFinding(
                        path=display_path,
                        line_number=line_no,
                        scheme="protocol-relative",
                        redacted_url=redacted,
                        reason=reason,
                    )
                )
        for match in _SCP_CANDIDATE_RE.finditer(line):
            if any(start <= match.start() and match.end() <= end for start, end in covered_spans):
                continue
            candidate = match.group(1)
            is_bad, reason, redacted = check_url_for_credentials(candidate)
            if is_bad:
                findings.append(
                    CredentialUrlFinding(
                        path=display_path,
                        line_number=line_no,
                        scheme="scp-ssh",
                        redacted_url=redacted,
                        reason=reason,
                    )
                )
    return findings


def _iter_repo_files(root: Path) -> Iterable[Path]:
    root_resolved = root.resolve()
    collected: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_resolved, topdown=True, followlinks=False):
        # Prune skipped and symlinked directories in-place so os.walk never traverses .venv or node_modules.
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _SKIP_DIRS
            and not d.endswith(".egg-info")
            and not (Path(dirpath) / d).is_symlink()
        )
        for fname in sorted(filenames):
            candidate = Path(dirpath) / fname
            if candidate.is_symlink() or not candidate.is_file():
                continue
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if not resolved.is_relative_to(root_resolved):
                continue
            collected.append(candidate)
    return sorted(collected)


def _is_likely_text(raw: bytes) -> bool:
    return b"\x00" not in raw


def scan_files(
    paths: Sequence[Path],
    *,
    root: Path = REPO_ROOT,
    max_bytes: int = _MAX_SCAN_FILE_BYTES,
) -> list[CredentialUrlFinding]:
    """Scan explicit file paths for credential URLs (skipping symlinks, escapes, oversized, and binary files)."""
    findings: list[CredentialUrlFinding] = []
    root_resolved = root.resolve()
    limit = max(1, int(max_bytes))
    for path in paths:
        if path.is_symlink() or not path.is_file():
            continue
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(root_resolved):
            continue
        try:
            if resolved.stat().st_size > limit:
                continue
            with open(resolved, "rb") as handle:
                raw = handle.read(limit + 1)
        except OSError:
            continue
        if len(raw) > limit or not _is_likely_text(raw):
            continue
        try:
            display_path = resolved.relative_to(root_resolved).as_posix()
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
