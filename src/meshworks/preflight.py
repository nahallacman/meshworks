# SPDX-License-Identifier: Apache-2.0
"""Sub-second deterministic DNS & TCP endpoint preflight deflection for Meshworks triage.

Verifies client-side DNS resolution and TCP reachability in ``<500ms`` with ``0`` LLM tokens
using a single-DNS connect path hardened by :mod:`meshworks.security`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import socket
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from meshworks.security import (
    BLOCKED_METADATA_HOSTS,
    is_blocked_metadata_host,
    is_blocked_ssrf_ip,
    is_valid_host,
    normalize_ip_address,
)


PREFLIGHT_HOSTS_ENV = "MESHWORKS_PREFLIGHT_HOSTS"
DEFAULT_PREFLIGHT_PORT = 443
MAX_PREFLIGHT_HOSTS = 16
_MAX_ALLOWED_PREFLIGHT_HOSTS = 32
_ALLOWED_PREFLIGHT_SCHEMES = frozenset({"tcp", "http", "https"})


def _parse_single_target(raw: str) -> Optional[Tuple[str, int]]:
    item = str(raw or "").strip()
    # Reject empty strings, control characters, and whitespace before URL parsing.
    if not item or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in item):
        return None

    candidate = item if "://" in item else f"tcp://{item}"
    try:
        parsed = urlsplit(candidate)
        scheme = (parsed.scheme or "").lower()
        if scheme not in _ALLOWED_PREFLIGHT_SCHEMES:
            return None
        # Reject any RFC-3986 userinfo or WHATWG backslash authority confusion in preflight targets.
        if (
            parsed.username is not None
            or parsed.password is not None
            or "@" in parsed.netloc
            or "\\" in parsed.netloc
        ):
            return None
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        port = parsed.port if parsed.port is not None else (80 if scheme == "http" else DEFAULT_PREFLIGHT_PORT)
    except ValueError:
        return None

    # Enforce strict RFC-1123 hostname / IP literal syntax and valid TCP port range.
    if not is_valid_host(host) or not (1 <= int(port) <= 65535):
        return None
    return host, int(port)


def parse_preflight_hosts(
    hosts: Optional[Sequence[str] | str] = None,
    env: Optional[Mapping[str, str]] = None,
    max_hosts: int = MAX_PREFLIGHT_HOSTS,
) -> List[Tuple[str, int]]:
    """Parse ``hosts`` or ``MESHWORKS_PREFLIGHT_HOSTS`` into bounded deduplicated ``(host, port)`` tuples."""
    raw_items: List[str] = []
    if hosts is not None:
        if isinstance(hosts, str):
            raw_items.extend(hosts.split(","))
        else:
            for entry in hosts:
                raw_items.extend(str(entry).split(","))
    else:
        eff_env = env if env is not None else os.environ
        env_raw = str(eff_env.get(PREFLIGHT_HOSTS_ENV, "") or "").strip()
        if env_raw:
            raw_items.extend(env_raw.split(","))

    limit = max(1, min(int(max_hosts), _MAX_ALLOWED_PREFLIGHT_HOSTS))
    targets: List[Tuple[str, int]] = []
    seen: set[Tuple[str, int]] = set()
    for raw in raw_items:
        parsed = _parse_single_target(raw)
        if parsed is not None and parsed not in seen:
            seen.add(parsed)
            targets.append(parsed)
            if len(targets) >= limit:
                break
    return targets


def _probe_result(
    host: str,
    port: int,
    *,
    reachable: bool,
    stage: str,
    reason: str,
    detail: str,
    started: float,
) -> Dict[str, Any]:
    return {
        "host": host,
        "port": port,
        "reachable": reachable,
        "stage": stage,
        "reason": reason,
        "detail": detail,
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def _probe_single_endpoint(host: str, port: int, timeout_s: float) -> Dict[str, Any]:
    t0 = time.perf_counter()
    clean_host = str(host or "").strip().lower().rstrip(".")
    # Reject invalid hostnames, blocked metadata aliases/subdomains, and explicit BLOCKED_METADATA_HOSTS entries.
    if not is_valid_host(clean_host) or clean_host in BLOCKED_METADATA_HOSTS or is_blocked_metadata_host(clean_host):
        return _probe_result(
            host, port, reachable=False, stage="policy", reason="blocked_host",
            detail="Blocked metadata or special-use host", started=t0,
        )
    if is_blocked_ssrf_ip(clean_host):
        return _probe_result(
            host, port, reachable=False, stage="policy", reason="blocked_ip",
            detail="Blocked link-local, metadata, multicast, or unspecified address", started=t0,
        )

    try:
        addr_info = socket.getaddrinfo(clean_host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return _probe_result(
            host, port, reachable=False, stage="dns", reason="dns_resolution_failed",
            detail="DNS resolution failed", started=t0,
        )
    except OSError:
        return _probe_result(
            host, port, reachable=False, stage="dns", reason="resolver_error",
            detail="Resolver error", started=t0,
        )

    if not addr_info:
        return _probe_result(
            host, port, reachable=False, stage="dns", reason="empty_address_list",
            detail="No socket addresses returned", started=t0,
        )

    for entry in addr_info:
        af = entry[0]
        sockaddr = entry[4]
        resolved_ip = normalize_ip_address(str(sockaddr[0])) if sockaddr else None
        # Fail closed on non-INET families, unparseable sockaddrs, or blocked IMDS/special-use IP ranges.
        if af not in (socket.AF_INET, socket.AF_INET6) or resolved_ip is None or is_blocked_ssrf_ip(resolved_ip):
            return _probe_result(
                host, port, reachable=False, stage="policy", reason="blocked_resolved_ip",
                detail="Resolved address is in a blocked range", started=t0,
            )

    deadline = t0 + timeout_s
    last_reason = "tcp_connect_failed"
    last_detail = "TCP connection failed"
    # Connect directly to the validated sockaddr entries from the single DNS lookup (no double-DNS TOCTOU).
    for af, socktype, proto, _, sockaddr in addr_info:
        remaining = max(0.02, deadline - time.perf_counter())
        try:
            with socket.socket(af, socktype, proto) as sock:
                sock.settimeout(remaining)
                sock.connect(sockaddr)
            return _probe_result(
                host, port, reachable=True, stage="tcp", reason="ok", detail="", started=t0,
            )
        except (TimeoutError, socket.timeout):
            last_reason = "tcp_timeout"
            last_detail = "TCP connection timed out"
        except OSError:
            last_reason = "tcp_connect_failed"
            last_detail = "TCP connection failed"

    return _probe_result(
        host, port, reachable=False, stage="tcp", reason=last_reason, detail=last_detail, started=t0,
    )


def check_endpoint_reachability(
    hosts: Optional[Sequence[str] | str] = None,
    timeout_s: float = 0.5,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Perform bounded sub-second DNS + TCP reachability checks with zero LLM calls."""
    raw_timeout = float(timeout_s)
    bounded_timeout = 0.5 if math.isnan(raw_timeout) else max(0.02, min(raw_timeout, 2.0))
    targets = parse_preflight_hosts(hosts=hosts, env=env)
    if not targets:
        return {
            "checked": 0,
            "reachable_count": 0,
            "unreachable_count": 0,
            "all_reachable": True,
            "offline_detected": False,
            "elapsed_ms": 0.0,
            "timeout_s": bounded_timeout,
            "ai_invoked": False,
            "results": [],
        }

    started = time.perf_counter()
    max_workers = min(8, len(targets))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_probe_single_endpoint, h, p, bounded_timeout) for h, p in targets]
        results = [fut.result() for fut in futures]

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    reachable_count = sum(1 for item in results if item["reachable"])
    unreachable_count = len(results) - reachable_count
    return {
        "checked": len(results),
        "reachable_count": reachable_count,
        "unreachable_count": unreachable_count,
        "all_reachable": unreachable_count == 0,
        "offline_detected": unreachable_count > 0,
        "elapsed_ms": elapsed_ms,
        "timeout_s": bounded_timeout,
        "ai_invoked": False,
        "results": results,
    }
