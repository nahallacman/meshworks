# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib Air-Gap verification toolkit for Meshworks, Brain, and OpsCryer.

Provides:
1. ``enforce_airgap_socket_trap`` — fail-closed socket/DNS egress trap blocking unallowlisted hosts.
2. ``scan_static_ui_bundle_for_external_urls`` — static asset scanner rejecting external URLs,
   CDNs, protocol-relative links, inline ``<script>`` blocks, and inline ``on*=`` handlers.
3. ``scan_lockfile_for_telemetry_or_unhashed`` — dependency lockfile auditor rejecting forbidden
   telemetry/analytics packages and unhashed dependency entries across pip, npm, uv, Poetry, and Cargo.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import re
import socket
import tomllib
from typing import Any, Dict, Iterable, Iterator, List, Tuple
from urllib.parse import urlparse


DEFAULT_AIRGAP_ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})

FORBIDDEN_TELEMETRY_PACKAGES: frozenset[str] = frozenset(
    {
        "posthog",
        "posthog-js",
        "sentry-sdk",
        "sentry",
        "@sentry/browser",
        "@sentry/node",
        "@sentry/react",
        "@sentry/tracing",
        "segment",
        "analytics-python",
        "segment-analytics-python",
        "@segment/analytics-next",
        "mixpanel",
        "mixpanel-browser",
        "amplitude",
        "amplitude-analytics",
        "@amplitude/analytics-browser",
        "datadog",
        "ddtrace",
        "@datadog/browser-rum",
        "newrelic",
        "bugsnag",
        "rollbar",
        "raygun4py",
        "applicationinsights",
        "honeycomb-beeline",
        "opentelemetry-exporter-otlp",
        "plausible",
        "heap",
        "intercom",
        "fullstory",
        "logrocket",
        "hotjar",
        "google-analytics",
        "matomo",
    }
)

_UI_SCAN_EXTENSIONS: frozenset[str] = frozenset(
    {".html", ".htm", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".css", ".svg", ".json", ".webmanifest"}
)
_HTML_LIKE_EXTENSIONS: frozenset[str] = frozenset({".html", ".htm", ".svg"})
_SKIP_DIRS: frozenset[str] = frozenset({".git", "__pycache__", "node_modules", ".pytest_cache"})

# Standard XML/SVG namespace declarations are structural identifiers, not network fetches.
_ALLOWED_XML_NS_PREFIXES: Tuple[str, ...] = (
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/1999/xlink",
    "http://www.w3.org/1999/xhtml",
    "http://www.w3.org/xml/1998/namespace",
    "http://www.w3.org/2000/xmlns/",
)

_KNOWN_CDN_HOSTS: Tuple[str, ...] = (
    "cdn.jsdelivr.net",
    "unpkg.com",
    "cdnjs.cloudflare.com",
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "ajax.googleapis.com",
    "stackpath.bootstrapcdn.com",
    "esm.sh",
    "skypack.dev",
    "ga.jspm.io",
    "cdn.tailwindcss.com",
    "googletagmanager.com",
    "google-analytics.com",
)

_SCHEME_URL_RE = re.compile(r"(?i)\b(?:https?|wss?)://[^\s\"'<>`()]+")
_PROTO_REL_URL_RE = re.compile(
    r"""(?i)(?:(?:src|href|action|poster|data)\s*=\s*["']?|url\(\s*["']?|["'])\s*(//[a-z0-9-]+(?:\.[a-z0-9-]+)+(?::\d+)?(?:/[^\s"'<>`()]*)?)"""
)
_INLINE_SCRIPT_OPEN_RE = re.compile(r"(?i)<script\b([^>]*)>")
_SCRIPT_WITH_BODY_RE = re.compile(r"(?is)<script\b([^>]*)>(.*?)</script>")
_INLINE_HANDLER_RE = re.compile(r"(?i)(?<=\s)(on[a-z]{2,32})\s*=")
_JS_URI_RE = re.compile(r"(?i)(?:href|src|action)\s*=\s*[\"']?\s*javascript:")
_PIP_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")
_PIP_HASH_RE = re.compile(r"--hash=(?:sha256|sha384|sha512):[0-9a-fA-F]{32,}")


class AirGapViolationError(RuntimeError):
    """Raised when code attempts an outbound socket or DNS call outside air-gap allowlists."""


def _normalize_host(raw_host: Any) -> str:
    if isinstance(raw_host, (bytes, bytearray)):
        text = raw_host.decode("ascii", errors="replace")
    else:
        text = str(raw_host or "")
    return text.strip().lower().strip("[]").rstrip(".")


def normalize_package_name(name: str) -> str:
    """Normalize Python/npm package names (PEP 503 canonicalization preserving npm @scope/)."""
    cleaned = str(name or "").strip().lower()
    if cleaned.startswith("@") and "/" in cleaned:
        scope, pkg = cleaned.split("/", 1)
        return f"{scope}/{re.sub(r'[-_.]+', '-', pkg)}"
    return re.sub(r"[-_.]+", "-", cleaned)


@contextmanager
def enforce_airgap_socket_trap(
    allowed_hosts: Iterable[str] = DEFAULT_AIRGAP_ALLOWED_HOSTS,
) -> Iterator[None]:
    """Trap ``socket.getaddrinfo`` and ``socket.create_connection`` to hard-fail external egress."""
    allowed_norm = frozenset(_normalize_host(h) for h in allowed_hosts if _normalize_host(h))
    orig_getaddrinfo = socket.getaddrinfo
    orig_create_connection = socket.create_connection

    def _guarded_getaddrinfo(
        host: Any,
        port: Any,
        family: int = 0,
        type: int = 0,  # noqa: A002
        proto: int = 0,
        flags: int = 0,
    ) -> Any:
        # Allow passive wildcard bind lookups only when AI_PASSIVE is set with None/empty host.
        if (host is None or host == "") and (flags & socket.AI_PASSIVE):
            return orig_getaddrinfo(host, port, family, type, proto, flags)
        norm = _normalize_host(host)
        if not norm or norm not in allowed_norm:
            raise AirGapViolationError(
                f"Air-gap socket trap blocked DNS lookup for host '{host}' (allowed: {sorted(allowed_norm)})"
            )
        return orig_getaddrinfo(host, port, family, type, proto, flags)

    def _guarded_create_connection(address: Tuple[Any, Any], *args: Any, **kwargs: Any) -> socket.socket:
        host = address[0] if isinstance(address, tuple) and address else ""
        norm = _normalize_host(host)
        if not norm or norm not in allowed_norm:
            raise AirGapViolationError(
                f"Air-gap socket trap blocked outbound connection to host '{host}' (allowed: {sorted(allowed_norm)})"
            )
        return orig_create_connection(address, *args, **kwargs)

    socket.getaddrinfo = _guarded_getaddrinfo  # type: ignore[assignment]
    socket.create_connection = _guarded_create_connection  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.getaddrinfo = orig_getaddrinfo  # type: ignore[assignment]
        socket.create_connection = orig_create_connection  # type: ignore[assignment]


def _is_allowed_ui_url(raw_url: str, allowed_norm: frozenset[str]) -> bool:
    low = raw_url.strip().lower()
    if any(low.startswith(prefix) for prefix in _ALLOWED_XML_NS_PREFIXES):
        return True
    candidate = f"https:{raw_url}" if raw_url.startswith("//") else raw_url
    parsed = urlparse(candidate)
    host = _normalize_host(parsed.hostname)
    return bool(host and host in allowed_norm)


def scan_static_ui_bundle_for_external_urls(
    root: Path,
    *,
    allowed_hosts: Iterable[str] = DEFAULT_AIRGAP_ALLOWED_HOSTS,
) -> List[Dict[str, Any]]:
    """Scan a static UI directory for external URLs, CDNs, inline scripts, and inline ``on*=`` handlers."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Static UI bundle path not found: {root_path}")
    allowed_norm = frozenset(_normalize_host(h) for h in allowed_hosts if _normalize_host(h))
    findings: List[Dict[str, Any]] = []

    files = [root_path] if root_path.is_file() else sorted(root_path.rglob("*"))
    for path in files:
        if not path.is_file():
            continue
        rel_path = path.name if root_path.is_file() else path.relative_to(root_path).as_posix()
        rel_parts = Path(rel_path).parts
        if any(part in _SKIP_DIRS for part in rel_parts):
            continue
        suffix = path.suffix.lower()
        if suffix not in _UI_SCAN_EXTENSIONS:
            continue

        text = path.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for match in _SCHEME_URL_RE.finditer(line):
                url = match.group(0).rstrip(".,;:!?\"'")
                if not _is_allowed_ui_url(url, allowed_norm):
                    findings.append(
                        {"path": rel_path, "line": line_no, "kind": "external_url", "match": url[:160]}
                    )
            for match in _PROTO_REL_URL_RE.finditer(line):
                proto_url = match.group(1).rstrip(".,;:!?\"'")
                if not _is_allowed_ui_url(proto_url, allowed_norm):
                    findings.append(
                        {"path": rel_path, "line": line_no, "kind": "protocol_relative_url", "match": proto_url[:160]}
                    )
            line_low = line.lower()
            for cdn_host in _KNOWN_CDN_HOSTS:
                if cdn_host in line_low:
                    findings.append(
                        {"path": rel_path, "line": line_no, "kind": "cdn_reference", "match": cdn_host}
                    )
            if suffix in _HTML_LIKE_EXTENSIONS:
                for match in _INLINE_HANDLER_RE.finditer(line):
                    findings.append(
                        {"path": rel_path, "line": line_no, "kind": "inline_event_handler", "match": match.group(1)}
                    )
                if _JS_URI_RE.search(line):
                    findings.append(
                        {"path": rel_path, "line": line_no, "kind": "javascript_uri", "match": "javascript:"}
                    )

        if suffix in _HTML_LIKE_EXTENSIONS:
            for match in _SCRIPT_WITH_BODY_RE.finditer(text):
                attrs = match.group(1) or ""
                body = (match.group(2) or "").strip()
                has_src = bool(re.search(r"(?i)\bsrc\s*=", attrs))
                # Reject inline <script> tags without src= as well as <script src=...> carrying inline code.
                if not has_src or body:
                    line_no = text.count("\n", 0, match.start()) + 1
                    findings.append(
                        {"path": rel_path, "line": line_no, "kind": "inline_script", "match": "<script>"}
                    )
            for match in _INLINE_SCRIPT_OPEN_RE.finditer(text):
                attrs = match.group(1) or ""
                if not re.search(r"(?i)\bsrc\s*=", attrs):
                    line_no = text.count("\n", 0, match.start()) + 1
                    entry = {"path": rel_path, "line": line_no, "kind": "inline_script", "match": "<script>"}
                    if entry not in findings:
                        findings.append(entry)

    deduped: List[Dict[str, Any]] = []
    seen: set[Tuple[str, int, str, str]] = set()
    for item in sorted(findings, key=lambda f: (f["path"], f["line"], f["kind"], f["match"])):
        key = (item["path"], item["line"], item["kind"], item["match"])
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def _record_lock_pkg(
    findings: List[Dict[str, Any]],
    rel_path: str,
    pkg_name: str,
    has_hash: bool,
    forbidden_norm: frozenset[str],
    require_hashes: bool,
) -> None:
    norm = normalize_package_name(pkg_name)
    if not norm:
        return
    if norm in forbidden_norm:
        findings.append(
            {
                "path": rel_path,
                "package": pkg_name,
                "kind": "forbidden_telemetry_package",
                "detail": f"Telemetry or analytics dependency '{pkg_name}' is forbidden in air-gap builds.",
            }
        )
    if require_hashes and not has_hash:
        findings.append(
            {
                "path": rel_path,
                "package": pkg_name,
                "kind": "unhashed_dependency",
                "detail": f"Dependency '{pkg_name}' lacks a cryptographic integrity hash.",
            }
        )


def _scan_pip_requirements(
    text: str,
    rel_path: str,
    forbidden_norm: frozenset[str],
    require_hashes: bool,
) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    logical_lines: List[str] = []
    buf = ""
    for raw_line in text.splitlines():
        stripped = raw_line.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1].strip() + " "
            continue
        logical_lines.append((buf + stripped).strip())
        buf = ""
    if buf.strip():
        logical_lines.append(buf.strip())

    for entry in logical_lines:
        if entry.startswith("-"):
            continue
        match = _PIP_REQ_NAME_RE.match(entry)
        if not match:
            continue
        pkg_name = match.group(1)
        has_hash = bool(_PIP_HASH_RE.search(entry))
        _record_lock_pkg(findings, rel_path, pkg_name, has_hash, forbidden_norm, require_hashes)
    return findings


def _scan_json_lockfile(
    text: str,
    rel_path: str,
    forbidden_norm: frozenset[str],
    require_hashes: bool,
) -> List[Dict[str, Any]]:
    doc = json.loads(text)
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in lockfile '{rel_path}'")
    findings: List[Dict[str, Any]] = []

    if isinstance(doc.get("packages"), dict):
        for pkg_key, meta in doc["packages"].items():
            if not pkg_key or not isinstance(meta, dict) or meta.get("link"):
                continue
            raw_name = str(meta.get("name") or "").strip()
            if not raw_name:
                raw_name = pkg_key.rsplit("node_modules/", 1)[-1]
            has_hash = bool(str(meta.get("integrity") or "").strip())
            _record_lock_pkg(findings, rel_path, raw_name, has_hash, forbidden_norm, require_hashes)
        return findings

    if isinstance(doc.get("dependencies"), dict):
        def _walk_deps(deps: Dict[str, Any]) -> None:
            for name, meta in deps.items():
                if not isinstance(meta, dict):
                    continue
                has_hash = bool(str(meta.get("integrity") or "").strip())
                _record_lock_pkg(findings, rel_path, name, has_hash, forbidden_norm, require_hashes)
                if isinstance(meta.get("dependencies"), dict):
                    _walk_deps(meta["dependencies"])

        _walk_deps(doc["dependencies"])
        return findings

    for section in ("default", "develop"):
        sec_map = doc.get(section)
        if isinstance(sec_map, dict):
            for name, meta in sec_map.items():
                if not isinstance(meta, dict):
                    continue
                hashes = meta.get("hashes")
                has_hash = isinstance(hashes, list) and any(str(h).strip() for h in hashes)
                _record_lock_pkg(findings, rel_path, name, has_hash, forbidden_norm, require_hashes)
    return findings


def _scan_toml_lockfile(
    text: str,
    rel_path: str,
    forbidden_norm: frozenset[str],
    require_hashes: bool,
) -> List[Dict[str, Any]]:
    doc = tomllib.loads(text)
    findings: List[Dict[str, Any]] = []
    for pkg in doc.get("package") or []:
        if not isinstance(pkg, dict):
            continue
        name = str(pkg.get("name") or "").strip()
        if not name:
            continue
        source = pkg.get("source")
        # Local editable/virtual workspace packages inside uv.lock do not carry registry tarball hashes.
        is_local = isinstance(source, dict) and any(k in source for k in ("editable", "virtual", "path"))
        if is_local:
            has_hash = True
        else:
            sdist = pkg.get("sdist") if isinstance(pkg.get("sdist"), dict) else {}
            wheels = pkg.get("wheels") if isinstance(pkg.get("wheels"), list) else []
            files = pkg.get("files") if isinstance(pkg.get("files"), list) else []
            has_hash = bool(
                str(pkg.get("checksum") or "").strip()
                or str(sdist.get("hash") or "").strip()
                or any(isinstance(w, dict) and str(w.get("hash") or "").strip() for w in wheels)
                or any(isinstance(f, dict) and str(f.get("hash") or "").strip() for f in files)
            )
        _record_lock_pkg(findings, rel_path, name, has_hash, forbidden_norm, require_hashes)
    return findings


def scan_lockfile_for_telemetry_or_unhashed(
    lock_path: Path,
    *,
    require_hashes: bool = True,
    extra_forbidden: Iterable[str] = (),
) -> List[Dict[str, Any]]:
    """Audit a pip, npm, Pipfile, uv, Poetry, or Cargo lockfile for telemetry packages or missing hashes."""
    path = Path(lock_path)
    if not path.is_file():
        raise FileNotFoundError(f"Lockfile not found: {path}")
    forbidden_norm = frozenset(
        normalize_package_name(pkg) for pkg in (*FORBIDDEN_TELEMETRY_PACKAGES, *extra_forbidden)
    )
    text = path.read_text(encoding="utf-8")
    rel_path = path.name
    low_name = path.name.lower()

    if low_name.endswith(".json") or low_name == "pipfile.lock":
        return _scan_json_lockfile(text, rel_path, forbidden_norm, require_hashes)
    if low_name.endswith(".lock") and "[[package]]" in text:
        return _scan_toml_lockfile(text, rel_path, forbidden_norm, require_hashes)
    return _scan_pip_requirements(text, rel_path, forbidden_norm, require_hashes)
