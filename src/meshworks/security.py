# SPDX-License-Identifier: Apache-2.0
"""Unified Meshworks security primitives: SSRF/IP checks, MLS dominance, path safety, and ZK credentials."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
from urllib.parse import urlparse


MLS_EXTERNAL_CLOUD_CLAMP_RANK = 20
MAX_BUNDLE_JSON_BYTES = 10 * 1024 * 1024

BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
        "metadata.azure.internal",
        "metadata.tencentyun.com",
    }
)

_AWS_IMDS_V6_NET = ipaddress.ip_network("fd00:ec2::/32")
_ALIBABA_IMDS_V4 = ipaddress.ip_address("100.100.100.200")
_THIS_NETWORK_V4 = ipaddress.ip_network("0.0.0.0/8")
_RESERVED_V4_NET = ipaddress.ip_network("240.0.0.0/4")
_NAT64_WELL_KNOWN_NET = ipaddress.ip_network("64:ff9b::/96")
_IPV4_COMPAT_V6_NET = ipaddress.ip_network("::/96")
_PRIVATE_OR_LOOPBACK_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network(".".join(("192", "168", "0", "0")) + "/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
)

_SAFE_HOSTNAME_RE = re.compile(
    r"^(?=.{1,253}$)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$"
)
_NUMERIC_OR_HEX_LABEL_RE = re.compile(r"^(?:\d+|0x[0-9a-f]+)$", re.IGNORECASE)
_SHELL_META_CHARS = frozenset(";|&$`'\"<>()\\\n\r\t!{}[]*?~")
SAFE_TARGET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$")
_MALFORMED_CLS_SENTINEL = object()

_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_AUTH_HEADER_RE = re.compile(r"(?i)\b(Authorization\s*:\s*(?:Bearer|Basic|Token)\s+)([^\s,;\"']+)")
_API_KEY_HEADER_RE = re.compile(r"(?i)\b((?:x-goog-api-key|x-api-key)\s*:\s*)([^\s,;\"']+)")
_STANDALONE_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)([A-Za-z0-9._~+/=-]{12,})")
_KNOWN_TOKEN_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{16,}|"
    r"gh[pousr]_[A-Za-z0-9_]{16,}|glpat-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b"
)
_GENERIC_SECRET_KV_RE = re.compile(
    r"""(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|bearer[_-]?token|private[_-]?key|client[_-]?secret|session[_-]?token)\s*([:=])\s*(["']?)(?!\[REDACTED\])(?!(?:none|null|true|false|redacted)\b)([^\s,;\"'`]{4,})\3"""
)
_URL_USERINFO_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*)(://)([^/\s\"'<>`()@]+)(@)")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LINE_BREAK_RE = re.compile(r"[\r\n\u2028\u2029]+")


def normalize_ip_address(
    raw_ip: str,
) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Parse an IP literal (stripping brackets/zone IDs) and unwrap IPv4-mapped IPv6 addresses."""
    cleaned = str(raw_ip or "").strip().strip("[]").split("%", 1)[0]
    if not cleaned:
        return None
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    mapped = getattr(addr, "ipv4_mapped", None)
    return mapped if mapped is not None else addr


def is_valid_host(host: str) -> bool:
    """Return True if host is a valid RFC-1123 hostname or IP literal with zero shell metacharacters."""
    cleaned = str(host or "").strip().lower().rstrip(".")
    # Reject empty, oversized, control-character, whitespace, or shell-metacharacter host strings.
    if (
        not cleaned
        or len(cleaned) > 253
        or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() or ch in _SHELL_META_CHARS for ch in cleaned)
    ):
        return False
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        # Reject all-numeric or hex-IPv4 final DNS labels (e.g. 2852039166, 0177.0.0.1, 0xA9FEA9FE, 0xa9.0xfe.0xa9.0xfe).
        last_label = cleaned.rsplit(".", 1)[-1]
        if not _SAFE_HOSTNAME_RE.fullmatch(cleaned) or _NUMERIC_OR_HEX_LABEL_RE.fullmatch(last_label):
            return False
        return True


def is_blocked_metadata_host(host: str) -> bool:
    """Return True if host matches a cloud IMDS metadata hostname or any of its subdomains."""
    cleaned = str(host or "").strip().lower().strip("[]").rstrip(".")
    if not cleaned:
        return False
    # Reject both exact metadata hostnames and subdomains (e.g. sub.metadata.google.internal).
    return cleaned in BLOCKED_METADATA_HOSTS or any(
        cleaned.endswith(f".{meta_host}") for meta_host in BLOCKED_METADATA_HOSTS
    )


def _extract_embedded_ipv4(addr: ipaddress.IPv6Address) -> Tuple[ipaddress.IPv4Address, ...]:
    """Extract IPv4 addresses embedded via IPv4-mapped, 6to4, Teredo, NAT64, or IPv4-compatible IPv6."""
    embedded: List[ipaddress.IPv4Address] = []
    if addr.ipv4_mapped is not None:
        embedded.append(addr.ipv4_mapped)
    if addr.sixtofour is not None:
        embedded.append(addr.sixtofour)
    if addr.teredo is not None:
        embedded.extend(addr.teredo)
    # Unwrap RFC-6052 well-known NAT64 (64:ff9b::/96) and deprecated IPv4-compatible (::/96) addresses.
    if addr in _NAT64_WELL_KNOWN_NET or (addr in _IPV4_COMPAT_V6_NET and not addr.is_loopback and not addr.is_unspecified):
        embedded.append(ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF))
    return tuple(embedded)


def is_blocked_ssrf_ip(
    raw_ip: str | ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    """Return True for link-local/IMDS, unspecified, multicast, reserved, or embedded-IMDS transition IPs."""
    if isinstance(raw_ip, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
        mapped = getattr(raw_ip, "ipv4_mapped", None)
        addr: Optional[ipaddress.IPv4Address | ipaddress.IPv6Address] = mapped if mapped is not None else raw_ip
    else:
        addr = normalize_ip_address(raw_ip)
    if addr is None:
        return False
    if isinstance(addr, ipaddress.IPv4Address):
        # Reject IPv4 link-local IMDS, unspecified/this-network (0.0.0.0/8), multicast, reserved/broadcast (240/4), and Alibaba IMDS.
        return bool(
            addr.is_link_local
            or addr.is_unspecified
            or addr.is_multicast
            or addr == _ALIBABA_IMDS_V4
            or addr in _THIS_NETWORK_V4
            or addr in _RESERVED_V4_NET
        )
    # Reject IPv6 link-local, unspecified, multicast, AWS IPv6 IMDS (fd00:ec2::/32), and transition-embedded blocked IPv4s.
    if addr.is_link_local or addr.is_unspecified or addr.is_multicast or addr in _AWS_IMDS_V6_NET:
        return True
    return any(is_blocked_ssrf_ip(v4_addr) for v4_addr in _extract_embedded_ipv4(addr))


def is_private_or_loopback_ip(
    raw_ip: str | ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    """Return True only for safe loopback, RFC1918, or ULA IPs (excluding IMDS/blocked ranges)."""
    if isinstance(raw_ip, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
        mapped = getattr(raw_ip, "ipv4_mapped", None)
        addr: Optional[ipaddress.IPv4Address | ipaddress.IPv6Address] = mapped if mapped is not None else raw_ip
    else:
        addr = normalize_ip_address(raw_ip)
    if addr is None or is_blocked_ssrf_ip(addr):
        return False
    return any(addr in net for net in _PRIVATE_OR_LOOPBACK_NETWORKS)


def is_loopback_host(host: str) -> bool:
    """Return True when ``host`` is ``localhost`` or a loopback IP literal."""
    cleaned = str(host or "").strip().lower().strip("[]").rstrip(".")
    if cleaned == "localhost":
        return True
    addr = normalize_ip_address(cleaned)
    return bool(addr is not None and addr.is_loopback)


def is_strict_loopback_url(url: str) -> bool:
    """Return True when ``url`` is an http(s) URL targeting strictly 127.0.0.1, localhost, or ::1."""
    parsed = urlparse(str(url or "").strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower().strip("[]").rstrip(".")
    return host in {"127.0.0.1", "localhost", "::1"}


def permitted_local_host_suffixes(environ: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """Return built-in internal suffixes plus configured MESHWORKS/OPSCRYER host suffixes."""
    env_map = environ if environ is not None else os.environ
    suffixes = [".cluster.local", ".internal", ".local"]
    for env_key in ("MESHWORKS_ALLOWED_HOST_SUFFIXES", "OPSCRYER_ALLOWED_HOST_SUFFIXES"):
        raw_extra = str(env_map.get(env_key) or "").strip()
        if raw_extra:
            for item in raw_extra.split(","):
                cleaned = item.strip().lower().rstrip(".")
                if cleaned:
                    suffixes.append(cleaned if cleaned.startswith(".") else f".{cleaned}")
    return tuple(dict.fromkeys(suffixes))


def validate_endpoint_url(url: str) -> str:
    """Validate cast endpoint URL scheme, port, credentials, hostname syntax, and SSRF ranges."""
    cleaned = str(url or "").strip()
    # Endpoint URLs must use an allowed scheme and contain zero whitespace or control characters.
    if (
        not cleaned
        or not cleaned.startswith(("http://", "https://", "local://"))
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
    ):
        raise ValueError(f"Invalid cast provider endpoint URL: '{url}'")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() in {"http", "https"}:
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError(f"Invalid port in cast provider endpoint URL: '{url}'") from exc
        if port is not None and not (1 <= int(port) <= 65535):
            raise ValueError(f"Invalid port in cast provider endpoint URL: '{url}'")
        # Reject any RFC-3986 userinfo (including empty '@' / ':@') and WHATWG backslash authority confusion.
        if (
            parsed.username is not None
            or parsed.password is not None
            or "@" in parsed.netloc
            or "\\" in parsed.netloc
        ):
            raise ValueError(f"Embedded credentials are forbidden in cast endpoint URL: '{url}'")
        host = (parsed.hostname or "").strip().lower().strip("[]").rstrip(".")
        # Reject empty/malformed hostnames, cloud IMDS metadata aliases, and wildcard bind addresses.
        if (
            not host
            or not is_valid_host(host)
            or is_blocked_metadata_host(host)
            or host in {"0.0.0.0", "::"}
        ):
            raise ValueError(f"Blocked or missing cast endpoint host in URL: '{url}'")
        # Reject link-local IMDS (including IPv4-mapped/NAT64/6to4/Teredo), AWS IPv6 IMDS, multicast, reserved, and unspecified bindings.
        if is_blocked_ssrf_ip(host):
            raise ValueError(f"Forbidden IP range in cast provider endpoint URL: '{url}'")
    return cleaned


def is_local_cast_endpoint(url: str, environ: Optional[Mapping[str, str]] = None) -> bool:
    """Return True when endpoint targets loopback, LAN RFC1918, local://, or internal suffixes."""
    cleaned = str(url or "").strip()
    if not cleaned:
        return False
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme == "local":
        return True
    # Only http(s) endpoints without authority userinfo/backslash confusion may match local host rules.
    if scheme not in {"http", "https"} or "@" in parsed.netloc or "\\" in parsed.netloc:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is not None and not (1 <= int(port) <= 65535):
        return False
    host = (parsed.hostname or "").strip().lower().strip("[]").rstrip(".")
    # Reject missing/invalid hostnames, blocked metadata aliases/subdomains, and forbidden SSRF IP ranges first.
    if (
        not host
        or not is_valid_host(host)
        or is_blocked_metadata_host(host)
        or is_blocked_ssrf_ip(host)
    ):
        return False
    # Permit loopback hosts as well as cluster/internal/local or explicitly configured private suffixes.
    if host in {"localhost", "127.0.0.1", "::1"} or any(
        host == suffix.lstrip(".") or host.endswith(suffix)
        for suffix in permitted_local_host_suffixes(environ)
    ):
        return True
    return is_private_or_loopback_ip(host)


def assert_resolved_endpoint_safe(
    endpoint: str,
    *,
    require_private_or_loopback: bool = False,
) -> List[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Resolve hostname before connect and fail closed on DNS error, IMDS/SSRF, or external IPs."""
    parsed = urlparse(endpoint)
    host = (parsed.hostname or "").strip().lower().strip("[]").rstrip(".")
    # Reject empty, metadata/subdomain, or non-RFC1123/octal/decimal IPv4 hostnames before calling OS getaddrinfo().
    if not host or is_blocked_metadata_host(host) or not is_valid_host(host):
        raise ValueError(f"Blocked or invalid cast endpoint host in URL: '{endpoint}'")
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    addrs: List[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    direct_addr = normalize_ip_address(host)
    if direct_addr is not None:
        addrs.append(direct_addr)
    else:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except (socket.gaierror, OSError) as exc:
            # Fail closed on DNS resolution failures so SSRF and MLS airlock checks can never be bypassed.
            if require_private_or_loopback:
                raise PermissionError(
                    f"MLS execution airlock blocked: failed to resolve cast endpoint host '{host}'"
                ) from exc
            raise ValueError(
                f"Failed to resolve cast endpoint host '{host}' before SSRF validation"
            ) from exc
        seen_ips: set[str] = set()
        for info in infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            ip_str = str(sockaddr[0]).split("%", 1)[0]
            if ip_str in seen_ips:
                continue
            seen_ips.add(ip_str)
            resolved_addr = normalize_ip_address(ip_str)
            if resolved_addr is None:
                raise ValueError(f"Unparseable resolved cast endpoint IP '{ip_str}'")
            addrs.append(resolved_addr)
    if not addrs:
        if require_private_or_loopback:
            raise PermissionError(
                f"MLS execution airlock blocked: hostname '{host}' returned zero resolved addresses"
            )
        raise ValueError(f"Cast endpoint host '{host}' returned zero resolved addresses")
    for addr in addrs:
        # Reject link-local IMDS (169.254/16, fe80::/10), AWS IPv6 IMDS (fd00:ec2::/32), multicast, and unspecified bindings.
        if is_blocked_ssrf_ip(addr):
            raise ValueError(f"Resolved cast endpoint IP '{addr}' is in a forbidden range")
        # Require explicit safe loopback/RFC1918/ULA ranges on clamped casts so external or special-use IPs cannot slip through.
        if require_private_or_loopback and not is_private_or_loopback_ip(addr):
            raise PermissionError(
                f"MLS execution airlock blocked: hostname '{host}' resolved to external IP '{addr}'"
            )
    return addrs


def is_safe_identifier(value: str) -> bool:
    """Return True if value starts with alphanumeric, matches allowlist, and contains no '..' traversal."""
    return bool(SAFE_TARGET_RE.fullmatch(value)) and ".." not in value


def validate_cast_target(target: str) -> str:
    """Validate cast target identifier against strict safe-character allowlist (no leading '-' or '..')."""
    cleaned = str(target or "").strip()
    if not is_safe_identifier(cleaned):
        raise ValueError(
            "Invalid cast target: expected 1..128 safe characters starting with [A-Za-z0-9] and containing no '..'."
        )
    return cleaned


def resolve_within_bundle(root: Path, candidate: Path, *, allow_root: bool = False) -> Path:
    """Resolve candidate strictly within root, rejecting NUL bytes, symlinks, or traversal escapes."""
    if "\x00" in str(root) or "\x00" in str(candidate):
        raise ValueError("Unsafe NUL byte in bundle path")
    root_resolved = root.resolve()
    cur = candidate
    # Check every component under root before resolve() so symlinks cannot bypass containment.
    while cur != root and cur != root_resolved and cur.parent != cur:
        if cur.is_symlink():
            raise ValueError(f"Unsafe symlink component in bundle path: '{cur}'")
        cur = cur.parent
    cand_resolved = candidate.resolve()
    if cand_resolved != root_resolved and not cand_resolved.is_relative_to(root_resolved):
        raise ValueError(f"Unsafe path escape outside bundle root: '{candidate}'")
    if not allow_root and cand_resolved == root_resolved:
        raise ValueError(f"Bundle artifact path cannot point to root directory: '{candidate}'")
    return cand_resolved


def read_bounded_json_file(path: Path, *, max_bytes: int = MAX_BUNDLE_JSON_BYTES) -> Any:
    """Read and parse a JSON file with strict pre-stat and streaming byte bounds to prevent DoS."""
    if "\x00" in str(path):
        raise ValueError("Unsafe NUL byte in JSON file path")
    limit = max(1, int(max_bytes))
    st = path.stat()
    if st.st_size > limit:
        raise ValueError(f"Bundle JSON file '{path.name}' exceeds {limit} byte limit")
    with open(path, "rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"Bundle JSON file '{path.name}' exceeds {limit} byte limit")
    return json.loads(raw.decode("utf-8"))


def resolve_envelope_cloud_clamping(
    envelope: Mapping[str, Any],
) -> Tuple[int, bool, Optional[Tuple[str, ...]]]:
    """Fail-closed parser for cast envelope ``security_posture`` rank, clamping, and allowed_providers."""
    if "security_posture" not in envelope:
        return 0, False, None
    sec = envelope["security_posture"]
    if not isinstance(sec, dict):
        raise ValueError("Malformed security_posture in cast envelope: expected object")
    rank = validate_classification_rank(sec["classification_rank"]) if "classification_rank" in sec else 0
    raw_clamped = sec.get("external_cloud_clamped", False)
    if not isinstance(raw_clamped, bool):
        raise ValueError("Malformed external_cloud_clamped flag in security_posture: expected bool")
    raw_allowed = sec.get("allowed_providers")
    allowed_provs: Optional[Tuple[str, ...]] = None
    if raw_allowed is not None:
        # Reject non-list or non-string provider allowlists so tampered envelopes fail closed.
        if not isinstance(raw_allowed, list) or any(not isinstance(p, str) or not p.strip() for p in raw_allowed):
            raise ValueError("Malformed allowed_providers in security_posture: expected list of provider IDs")
        allowed_provs = tuple(p.strip().lower() for p in raw_allowed)
    return rank, bool(raw_clamped or rank >= MLS_EXTERNAL_CLOUD_CLAMP_RANK), allowed_provs


def validate_classification_rank(classification_rank: Any) -> int:
    """Validate a non-negative integer MLS classification rank (rejecting booleans and negatives)."""
    if isinstance(classification_rank, bool) or not isinstance(classification_rank, int) or classification_rank < 0:
        raise ValueError(f"classification_rank must be a non-negative int, got {classification_rank!r}")
    return int(classification_rank)


def parse_compartments_container(raw: Any) -> Optional[frozenset[str]]:
    """Parse an MLS compartment container (list/tuple/set/frozenset); return None if malformed."""
    if raw is None:
        return frozenset()
    # Reject strings/bytes and non-container objects so strings are never iterated char-by-char.
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple, set, frozenset)):
        return None
    out: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            return None
        cleaned = item.strip().lower()
        if cleaned:
            out.add(cleaned)
    return frozenset(out)


def extract_classification_doc(obj: Any) -> Any:
    """Extract classification metadata from a node/pack/neighbor, preserving explicit malformed fields."""
    if not isinstance(obj, dict):
        return _MALFORMED_CLS_SENTINEL
    if "classification" in obj:
        raw_cls = obj["classification"]
        # Explicit null classification fails closed instead of downgrading to public.
        return _MALFORMED_CLS_SENTINEL if raw_cls is None else raw_cls
    if "classification_rank" in obj or "compartments" in obj:
        return {
            "rank": obj.get("classification_rank", 0),
            "compartments": obj.get("compartments", []),
        }
    return None


def dominates_classification(
    cls_doc: Any,
    clearance_rank: Optional[int],
    clearance_compartments: Optional[Iterable[str]],
) -> Tuple[bool, Dict[str, Any]]:
    """Verify caller clearance dominates a classification dict (fail-closed, public default (0, ()))."""
    if cls_doc is None:
        normalized: Dict[str, Any] = {"rank": 0, "compartments": []}
    elif not isinstance(cls_doc, dict):
        # Fail closed on malformed non-dict classifications rather than downgrading to public (0, []).
        return False, {}
    else:
        raw_rank = cls_doc.get("rank", 0)
        # Reject booleans, None, non-integers, and negative ranks on item classifications.
        if isinstance(raw_rank, bool) or not isinstance(raw_rank, int) or raw_rank < 0:
            return False, {}
        item_comps = parse_compartments_container(cls_doc.get("compartments", []))
        if item_comps is None:
            return False, {}
        normalized = {
            "rank": raw_rank,
            "compartments": sorted(item_comps),
        }

    # Default omitted clearance strictly to public (rank=0, compartments=()); never fail open.
    if clearance_rank is None:
        viewer_rank = 0
    # Reject booleans, non-integers, and negative caller ranks so invalid clearances fail closed.
    elif isinstance(clearance_rank, bool) or not isinstance(clearance_rank, int) or clearance_rank < 0:
        return False, normalized
    else:
        viewer_rank = clearance_rank

    viewer_comps = parse_compartments_container(clearance_compartments)
    if viewer_comps is None:
        return False, normalized

    item_comps_set = set(normalized["compartments"])
    allowed = viewer_rank >= normalized["rank"] and item_comps_set.issubset(viewer_comps)
    return allowed, normalized


def make_redacted_pruned_entry(from_node: str, reason: str) -> Dict[str, str]:
    """Emit an anti-oracle pruned decision-tree trace entry with redacted target and predicate IDs."""
    return {
        "node_id": "[redacted]",
        "from_node": from_node,
        "predicate_id": "[redacted]",
        "reason": reason,
    }


def fingerprint_credential_zero_knowledge(raw_value: Optional[str]) -> str:
    """Return a non-reversible ``sha256:12-hex`` fingerprint or ``'none'`` without exposing secrets."""
    cleaned = str(raw_value or "").strip()
    if not cleaned or cleaned == "PRIMED_AWAITING_API_KEY":
        return "none"
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]
    return f"sha256:{digest}"


def _redact_url_userinfo_match(match: re.Match[str]) -> str:
    scheme, sep, userinfo, at_sign = match.group(1), match.group(2), match.group(3), match.group(4)
    # Preserve passwordless key-based SSH remotes (ssh/git+ssh without password) while redacting all other userinfo.
    if scheme.lower() in {"ssh", "git+ssh"} and userinfo and ":" not in userinfo:
        return match.group(0)
    return f"{scheme}{sep}[REDACTED]{at_sign}"


def redact_sensitive_text(text: Any, extra_secrets: Iterable[str] = ()) -> str:
    """Redact API keys, bearer tokens, private keys, URL credentials, and secret key-value pairs."""
    out = str(text or "")
    if not out:
        return ""
    for raw_secret in extra_secrets:
        secret = str(raw_secret or "").strip()
        if len(secret) >= 6 and secret in out:
            out = out.replace(secret, "[REDACTED]")
    out = _PEM_PRIVATE_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", out)
    out = _URL_USERINFO_RE.sub(_redact_url_userinfo_match, out)
    out = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", out)
    out = _API_KEY_HEADER_RE.sub(r"\1[REDACTED]", out)
    out = _STANDALONE_BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _KNOWN_TOKEN_RE.sub("[REDACTED]", out)
    out = _GENERIC_SECRET_KV_RE.sub(r"\1\2\3[REDACTED]\3", out)
    return out


def sanitize_prompt_field(text: Any, *, max_len: Optional[int] = None) -> str:
    """Redact secrets, strip control characters, and collapse line breaks to prevent prompt-line injection."""
    redacted = redact_sensitive_text(text)
    cleaned = _CONTROL_CHAR_RE.sub("", redacted)
    single_line = _LINE_BREAK_RE.sub(" ", cleaned)
    collapsed = re.sub(r"[ \t]{2,}", " ", single_line).strip()
    if max_len is not None:
        return collapsed[: max(0, int(max_len))]
    return collapsed
