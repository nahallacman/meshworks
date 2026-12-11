# SPDX-License-Identifier: Apache-2.0
"""Unified Meshworks security primitives: SSRF/IP checks, MLS dominance, path safety, and ZK credentials."""

from __future__ import annotations

import hashlib
import ipaddress
import os
from pathlib import Path
import re
import socket
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
from urllib.parse import urlparse


MLS_EXTERNAL_CLOUD_CLAMP_RANK = 20

BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {"metadata.google.internal", "metadata.goog", "metadata", "instance-data"}
)

_AWS_IMDS_V6_NET = ipaddress.ip_network("fd00:ec2::/32")
_ALIBABA_IMDS_V4 = ipaddress.ip_address("100.100.100.200")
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


def is_blocked_ssrf_ip(
    raw_ip: str | ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    """Return True for link-local/IMDS, unspecified, multicast, or AWS IPv6 metadata (fd00:ec2::/32) IPs."""
    if isinstance(raw_ip, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
        mapped = getattr(raw_ip, "ipv4_mapped", None)
        addr: Optional[ipaddress.IPv4Address | ipaddress.IPv6Address] = mapped if mapped is not None else raw_ip
    else:
        addr = normalize_ip_address(raw_ip)
    if addr is None:
        return False
    # Reject link-local IMDS (169.254/16, fe80::/10), AWS IPv6 IMDS (fd00:ec2::/32), Alibaba IMDS (100.100.100.200), unspecified, multicast.
    return bool(
        addr.is_link_local
        or addr.is_unspecified
        or addr.is_multicast
        or addr == _ALIBABA_IMDS_V4
        or (isinstance(addr, ipaddress.IPv6Address) and addr in _AWS_IMDS_V6_NET)
    )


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
            _ = parsed.port
        except ValueError as exc:
            raise ValueError(f"Invalid port in cast provider endpoint URL: '{url}'") from exc
        if parsed.username or parsed.password:
            raise ValueError(f"Embedded credentials are forbidden in cast endpoint URL: '{url}'")
        host = (parsed.hostname or "").strip().lower().strip("[]").rstrip(".")
        # Reject empty/malformed hostnames, cloud IMDS metadata aliases, and wildcard bind addresses.
        if (
            not host
            or not is_valid_host(host)
            or host in BLOCKED_METADATA_HOSTS
            or host in {"0.0.0.0", "::"}
        ):
            raise ValueError(f"Blocked or missing cast endpoint host in URL: '{url}'")
        # Reject link-local IMDS (including IPv4-mapped IPv6), AWS IPv6 IMDS (fd00:ec2::/32), multicast, and unspecified bindings.
        if is_blocked_ssrf_ip(host):
            raise ValueError(f"Forbidden IP range in cast provider endpoint URL: '{url}'")
    return cleaned


def is_local_cast_endpoint(url: str, environ: Optional[Mapping[str, str]] = None) -> bool:
    """Return True when endpoint targets loopback, LAN RFC1918, local://, or internal suffixes."""
    cleaned = str(url or "").strip()
    if not cleaned:
        return False
    parsed = urlparse(cleaned)
    if parsed.scheme == "local":
        return True
    host = (parsed.hostname or "").strip().lower().strip("[]").rstrip(".")
    # Reject missing/invalid hostnames, blocked metadata aliases, and forbidden SSRF IP ranges first.
    if (
        not host
        or not is_valid_host(host)
        or host in BLOCKED_METADATA_HOSTS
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
    # Reject empty, metadata, or non-RFC1123/octal/decimal IPv4 hostnames before calling OS getaddrinfo().
    if not host or host in BLOCKED_METADATA_HOSTS or not is_valid_host(host):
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
    """Resolve candidate strictly within root, rejecting symlinks or traversal escapes component-by-component."""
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
