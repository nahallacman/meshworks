# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib path, NTFS junction, untrusted-text, DLP redaction, and safe git-config guards."""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
from typing import Any
import unicodedata

from meshworks.security import redact_sensitive_text

WINDOWS_RESERVED_DEVICE_NAMES: frozenset[str] = frozenset({
    "CON",
    "CONIN$",
    "CONOUT$",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    "COM\u00b9",
    "COM\u00b2",
    "COM\u00b3",
    *(f"LPT{i}" for i in range(1, 10)),
    "LPT\u00b9",
    "LPT\u00b2",
    "LPT\u00b3",
})

_IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003
_PATH_SPLIT_RE = re.compile(r"[/\\]+")
_WIN_DRIVE_PART_RE = re.compile(r"^[A-Za-z]:$")
_INVISIBLE_SMUGGLE_CHARS: frozenset[str] = frozenset({"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"})
_WHITESPACE_RE = re.compile(r"[\t\r\n]+|\s{2,}")

_MAX_GIT_CONFIG_BYTES = 256 * 1024
_MAX_GIT_POINTER_BYTES = 4096
_GIT_SECTION_RE = re.compile(r"^\[\s*([A-Za-z0-9\-]+)(?:[^\]]*)\](.*)$")
_FORBIDDEN_GIT_SECTIONS: frozenset[str] = frozenset({"filter", "include", "includeif"})
_FORBIDDEN_CORE_GIT_KEYS: frozenset[str] = frozenset({
    "gitproxy", "alternaterefscommand", "fsmonitor", "sshcommand", "hookspath",
})
_FORBIDDEN_DIFF_GIT_KEYS: frozenset[str] = frozenset({"command", "textconv", "external"})

# Terminated and unterminated PEM/PGP private key blocks (consuming base64 lines even without END).
_PEM_TERMINATED_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
)
_PEM_UNTERMINATED_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
    r"(?:[ \t]+[A-Za-z0-9+/=]{12,})*"
    r"(?:[ \t]*\r?\n(?:"
    r"[ \t]*(?:Version|Comment|Proc-Type|DEK-Info|Hash|Charset|MessageID):[ \t]*[^\r\n]+|"
    r"[ \t]*[A-Za-z0-9+/=]{16,}[ \t]*(?=\r?\n|$)|"
    r"[ \t]*(?=[A-Za-z0-9+/=]*[+/=])[A-Za-z0-9+/=]{4,}[ \t]*(?=\r?\n|$)|"
    r"[ \t]*(?=\r?\n|$)"
    r"))*",
    re.MULTILINE,
)

# All-scheme URI credentials including empty usernames and passwords containing '/' or '@'.
_URI_CREDENTIAL_RE = re.compile(
    r"([a-z][a-z0-9+.\-]*:\x2f\x2f)[^\s@/?#\"'<>()]*:[^\s?#\"'<>]+\x40(?=[A-Za-z0-9.\-\[:])",
    re.IGNORECASE,
)

_UNIFIED_DLP_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("pem_private_key", _PEM_TERMINATED_RE, "[REDACTED_PRIVATE_KEY]"),
    ("pem_unterminated_private_key", _PEM_UNTERMINATED_RE, "[REDACTED_PRIVATE_KEY]"),
    ("uri_credentials", _URI_CREDENTIAL_RE, r"\1"),
    ("auth_header_bearer", re.compile(r"(?i)(authorization\s*:\s*bearer\s+)(?!\[REDACTED|<REDACTED>)[^\s\"']+"), r"\1[REDACTED_TOKEN]"),
    ("auth_header_token", re.compile(r"(?i)(authorization\s*:\s*token\s+)(?!\[REDACTED|<REDACTED>)[^\s\"']+"), r"\1[REDACTED_TOKEN]"),
    ("auth_header_basic", re.compile(r"(?i)(authorization\s*:\s*basic\s+)(?!\[REDACTED|<REDACTED>)[^\s\"']+"), r"\1[REDACTED_TOKEN]"),
    ("priv_token_hdr", re.compile(r"(?i)(PRIVATE-TOKEN\s*:\s*)(?!\[REDACTED|<REDACTED>)[^\s\"']+"), r"\1[REDACTED_TOKEN]"),
    ("x_api_key_header", re.compile(r"(?i)(X-API-Key\s*:\s*)(?!\[REDACTED|<REDACTED>)[^\s\"']+"), r"\1[REDACTED_KEY]"),
    (
        "url_query_secret",
        re.compile(r"(?i)([?&](?:private_token|access_token|api_key|token|secret)=)(?!\[REDACTED|<REDACTED>)([^&\s#\"'<>)\]]+)"),
        r"\1[REDACTED_TOKEN]",
    ),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"), "[REDACTED_JWT]"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "[REDACTED_KEY]"),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (
        "aws_secret_access_key",
        re.compile(r"(?i)(\baws_secret_access_key['\"]?\s*[:=]\s*['\"]?)(?!\[REDACTED|<REDACTED>)[A-Za-z0-9/+=]{40}(?![A-Za-z0-9/+=])"),
        r"\1[REDACTED_AWS_KEY]",
    ),
    (
        "gitlab_token",
        re.compile(r"\b(?:gl(?:pat|rt|dt|cbt|ptt|ft|oas|soat)-[A-Za-z0-9_.\-]{8,}|GR1348941[A-Za-z0-9_\-]{8,})\b"),
        "[REDACTED_TOKEN]",
    ),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{16,})\b"), "[REDACTED_TOKEN]"),
    ("sk_api_key", re.compile(r"\bsk(?:_live_|_test_|-(?:proj-|ant-)?)[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_KEY]"),
    ("stripe_restricted_key", re.compile(r"\brk_(?:live|test)_[A-Za-z0-9_\-]{3,}\b"), "[REDACTED_KEY]"),
    ("npm_token", re.compile(r"\bnpm_[A-Za-z0-9]{16,}\b"), "[REDACTED_TOKEN]"),
    ("pypi_token", re.compile(r"\bpypi-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_TOKEN]"),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "[REDACTED_TOKEN]"),
    ("vault_token", re.compile(r"\bhvs\.[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_TOKEN]"),
    ("slack_token", re.compile(r"\bxox(?:[baprs]-[0-9A-Za-z\-]{10,}|e(?:\.xox[a-z])?-[0-9A-Za-z\-]{4,})\b"), "[REDACTED_TOKEN]"),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-+/=]{12,}"), "Bearer [REDACTED_TOKEN]"),
    (
        "kv_secret",
        re.compile(
            r"(?i)((?:^|[\s,;{\"'])(?:db_)?(?:password|passwd|client_secret|api[_-]?key|access[_-]?key|secret[_-]?key|accountkey)['\"]?\s*[:=]\s*['\"]?)"
            r"(?!\[REDACTED|<REDACTED>|vault://|secret-ref://|k8s-secret://|env://)([^\s'\",;}{]{4,})"
        ),
        r"\1[REDACTED_TOKEN]",
    ),
)


def is_reserved_device_name(name: str) -> bool:
    """Return True if ``name`` matches a Windows reserved device name (incl. ADS/superscript/drive-relative)."""
    base = str(name or "").strip()
    if not base:
        return False
    # Strip optional drive-relative prefix (e.g. 'C:NUL' -> 'NUL') before splitting NTFS ADS ':stream'.
    if len(base) >= 3 and base[0].isalpha() and base[1] == ":":
        base = base[2:].strip()
        if not base:
            return False
    stem = base.split(":", 1)[0].split(".", 1)[0].rstrip(" .").upper()
    return stem in WINDOWS_RESERVED_DEVICE_NAMES


def reject_unc_or_device_path(raw: str | Path) -> None:
    """Reject UNC shares, Windows device namespaces, NUL bytes, and reserved device components."""
    text = str(raw if raw is not None else "")
    if "\x00" in text:
        raise ValueError("Path cannot contain NUL bytes.")
    stripped = text.lstrip()
    # Reject UNC paths (\\server\share, //server/share) and device namespaces (\\?\, \\.\).
    if text.startswith(("\\\\", "//", "/\\", "\\/")) or stripped.startswith(("\\\\", "//", "/\\", "\\/")):
        raise ValueError("Refused UNC or Windows device namespace path.")
    for part in _PATH_SPLIT_RE.split(text):
        if not part or _WIN_DRIVE_PART_RE.fullmatch(part):
            continue
        if is_reserved_device_name(part):
            raise ValueError(f"Refused reserved Windows device path component: '{part}'.")


def is_junction_path_compat(path: Path) -> bool:
    """Return True if ``path`` is an OS directory junction (Python 3.11+ safe without OS branching)."""
    fn = getattr(path, "is_junction", None)
    if callable(fn):
        try:
            if fn():
                return True
        except OSError:
            return True
    try:
        st = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return bool(getattr(st, "st_reparse_tag", 0) == _IO_REPARSE_TAG_MOUNT_POINT)


def is_symlink_or_junction(path: Path) -> bool:
    """Return True if ``path`` is a symlink or NTFS directory junction."""
    return bool(path.is_symlink() or is_junction_path_compat(path))


def _is_forbidden_invisible_char(ch: str, *, preserve_newlines: bool = False) -> bool:
    code = ord(ch)
    if preserve_newlines and ch in ("\n", "\t"):
        return False
    # Strip C1 controls, Unicode Tags (U+E0000..U+E007F), zero-width, and Cf/Cc/Co categories.
    return bool(
        0x80 <= code <= 0x9F
        or 0xE0000 <= code <= 0xE007F
        or ch in _INVISIBLE_SMUGGLE_CHARS
        or unicodedata.category(ch) in {"Cf", "Cc", "Co"}
    )


def sanitize_untrusted_text(text: Any, *, max_len: int = 160, preserve_newlines: bool = False) -> str:
    """Strip invisible/bidi/tag/control/private-use chars, collapse whitespace, and cap length."""
    raw = str(text if text is not None else "")
    if preserve_newlines:
        lf_text = raw.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = "".join(ch for ch in lf_text if not _is_forbidden_invisible_char(ch, preserve_newlines=True))
        return cleaned[:max_len] if (max_len > 0 and len(cleaned) > max_len) else cleaned
    collapsed = _WHITESPACE_RE.sub(" ", raw)
    cleaned = "".join(ch for ch in collapsed if not _is_forbidden_invisible_char(ch, preserve_newlines=False))
    normalized = " ".join(cleaned.split()).strip()
    return normalized[:max_len].rstrip() if (max_len > 0 and len(normalized) > max_len) else normalized


def redact_router_output(text: str) -> str:
    """Scrub secret tokens, URI credentials, JWTs, API keys, and private keys before returning output."""
    cleaned = str(text or "")
    for _rule_name, pattern, replacement in _UNIFIED_DLP_RULES:
        cleaned = pattern.sub(replacement, cleaned)
    return redact_sensitive_text(cleaned)


def redact_nested(value: Any) -> Any:
    """Recursively redact secret strings inside dicts, lists, and tuples."""
    if isinstance(value, str):
        return redact_router_output(value)
    if isinstance(value, dict):
        return {k: redact_nested(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_nested(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_nested(item) for item in value)
    return value


def read_bounded_git_file(path: Path, *, max_bytes: int, label: str) -> bytes:
    """Read a regular non-symlink/non-junction git metadata file capped at ``max_bytes``."""
    try:
        reject_unc_or_device_path(path)
    except ValueError as exc:
        raise PermissionError(f"GIT_CONFIG_UNSAFE: invalid {label} path: {exc}") from exc
    if is_symlink_or_junction(path):
        raise PermissionError(f"GIT_CONFIG_UNSAFE: symlink or junction {label} is forbidden.")
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise PermissionError(f"GIT_CONFIG_UNSAFE: unable to stat {label}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"GIT_CONFIG_UNSAFE: non-regular {label} is forbidden.")
    if st.st_size > max_bytes:
        raise PermissionError(f"GIT_CONFIG_UNSAFE: {label} exceeds {max_bytes} byte cap.")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise PermissionError(f"GIT_CONFIG_UNSAFE: refused opening {label}: {exc}") from exc
    with os.fdopen(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise PermissionError(f"GIT_CONFIG_UNSAFE: descriptor for {label} is not a regular file.")
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise PermissionError(f"GIT_CONFIG_UNSAFE: {label} exceeds {max_bytes} byte cap.")
    return raw


def _read_git_pointer(ptr_path: Path, *, label: str, strip_prefix: str = "") -> Path:
    raw = read_bounded_git_file(ptr_path, max_bytes=_MAX_GIT_POINTER_BYTES, label=label)
    text = raw.decode("utf-8", errors="replace").strip()
    if strip_prefix:
        if not text.lower().startswith(strip_prefix):
            raise PermissionError(f"GIT_CONFIG_UNSAFE: malformed {label} file.")
        target_str = text.split(":", 1)[1].strip()
    else:
        target_str = text
    if not target_str:
        raise PermissionError(f"GIT_CONFIG_UNSAFE: empty target in {label} file.")
    try:
        reject_unc_or_device_path(target_str)
    except ValueError as exc:
        raise PermissionError(f"GIT_CONFIG_UNSAFE: unsafe {label} target: {exc}") from exc
    resolved = Path(target_str) if Path(target_str).is_absolute() else (ptr_path.parent / target_str)
    if is_symlink_or_junction(resolved):
        raise PermissionError(f"GIT_CONFIG_UNSAFE: symlink or junction {label} target is forbidden.")
    return resolved


def resolve_git_config_paths(repo: Path) -> list[Path]:
    """Locate repo-local .git/config files (supporting worktree gitdir/commondir safely)."""
    dot_git: Path | None = None
    cur = repo
    while True:
        cand = cur / ".git"
        if is_symlink_or_junction(cand):
            raise PermissionError("GIT_CONFIG_UNSAFE: symlink or junction .git entry is forbidden.")
        if cand.exists():
            dot_git = cand
            break
        if cur.parent == cur:
            return []
        cur = cur.parent

    git_dirs: list[Path] = []
    if dot_git.is_dir():
        git_dirs.append(dot_git)
    else:
        gitdir = _read_git_pointer(dot_git, label=".git pointer", strip_prefix="gitdir:")
        git_dirs.append(gitdir)
        common_ptr = gitdir / "commondir"
        if is_symlink_or_junction(common_ptr):
            raise PermissionError("GIT_CONFIG_UNSAFE: symlink or junction commondir is forbidden.")
        if common_ptr.exists():
            git_dirs.append(_read_git_pointer(common_ptr, label="commondir"))

    configs: list[Path] = []
    seen: set[Path] = set()
    for gdir in git_dirs:
        for fname in ("config", "config.worktree"):
            cfg = gdir / fname
            if is_symlink_or_junction(cfg):
                raise PermissionError(f"GIT_CONFIG_UNSAFE: symlink or junction {fname} is forbidden.")
            if cfg.exists():
                resolved_cfg = cfg.resolve()
                if resolved_cfg not in seen:
                    seen.add(resolved_cfg)
                    configs.append(cfg)
    return configs


def assert_safe_git_config(repo: Path) -> None:
    """Inspect repo-local .git/config and refuse repositories with executable config directives."""
    for cfg_path in resolve_git_config_paths(repo):
        raw = read_bounded_git_file(cfg_path, max_bytes=_MAX_GIT_CONFIG_BYTES, label=cfg_path.name)
        text = raw.decode("utf-8", errors="replace")
        logical_lines: list[str] = []
        buf = ""
        for raw_line in text.lstrip("\ufeff").splitlines():
            # Join backslash-continued git config lines before inspecting sections and keys.
            if raw_line.endswith("\\") and not raw_line.endswith("\\\\"):
                buf += raw_line[:-1]
                continue
            logical_lines.append(buf + raw_line)
            buf = ""
        if buf:
            logical_lines.append(buf)

        section = ""
        for line in logical_lines:
            s = line.strip()
            if not s or s.startswith(("#", ";")):
                continue
            if s.startswith("["):
                m = _GIT_SECTION_RE.match(s)
                if not m:
                    raise PermissionError(f"GIT_CONFIG_UNSAFE: malformed section header in '{cfg_path.name}'.")
                section = m.group(1).strip().lower()
                if section in _FORBIDDEN_GIT_SECTIONS:
                    raise PermissionError(f"GIT_CONFIG_UNSAFE: forbidden section '[{section}]' in '{cfg_path.name}'.")
                s = m.group(2).strip()
                if not s or s.startswith(("#", ";")):
                    continue
            if "=" in s:
                raw_key, raw_val = s.split("=", 1)
                key = raw_key.strip().lower()
                val_part = raw_val.strip()
                if val_part and val_part[0] not in {'"', "'"}:
                    val_part = re.split(r"[#;]", val_part, maxsplit=1)[0].strip()
                val = val_part.strip('"').strip("'").strip().lower()
            else:
                key = re.split(r"[\s#;]", s, maxsplit=1)[0].strip().lower()
                val = "true"

            # Refuse executable directives across core, gpg, diff, merge, and credential sections.
            if section == "core" and key in _FORBIDDEN_CORE_GIT_KEYS and val != "" and not (key == "fsmonitor" and val == "false"):
                raise PermissionError(f"GIT_CONFIG_UNSAFE: forbidden directive 'core.{key}' in '{cfg_path.name}'.")
            if section == "gpg" and (key == "program" or key.endswith(".program")) and val not in {"", "false"}:
                raise PermissionError(f"GIT_CONFIG_UNSAFE: forbidden directive 'gpg.{key}' in '{cfg_path.name}'.")
            if section == "diff" and key in _FORBIDDEN_DIFF_GIT_KEYS and val != "":
                raise PermissionError(f"GIT_CONFIG_UNSAFE: forbidden directive 'diff.{key}' in '{cfg_path.name}'.")
            if section == "merge" and key == "driver" and val != "":
                raise PermissionError(f"GIT_CONFIG_UNSAFE: forbidden directive 'merge.driver' in '{cfg_path.name}'.")
            if section == "credential" and key == "helper" and val != "":
                raise PermissionError(f"GIT_CONFIG_UNSAFE: forbidden directive 'credential.helper' in '{cfg_path.name}'.")


__all__ = [
    "WINDOWS_RESERVED_DEVICE_NAMES",
    "assert_safe_git_config",
    "is_junction_path_compat",
    "is_reserved_device_name",
    "is_symlink_or_junction",
    "read_bounded_git_file",
    "redact_nested",
    "redact_router_output",
    "reject_unc_or_device_path",
    "resolve_git_config_paths",
    "sanitize_untrusted_text",
]
