# SPDX-License-Identifier: Apache-2.0
"""Unit tests for sub-second deterministic DNS/TCP network preflight deflection and SSRF bounds."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import socket
import sys
import threading
import unittest
from unittest import mock

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from meshworks import check_endpoint_reachability, parse_preflight_hosts, resolve_incident_triage
from meshworks.airgap import enforce_airgap_socket_trap
from meshworks.preflight import MAX_PREFLIGHT_HOSTS, _probe_single_endpoint
from meshworks.security import is_valid_host
from meshworks.triage import _format_nc_probe_hint


class _EphemeralLoopbackListener:
    """Minimal loopback TCP listener for hermetic sub-second reachability tests."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self.port = int(self._sock.getsockname()[1])
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
                conn.close()
            except OSError:
                continue

    def __enter__(self) -> "_EphemeralLoopbackListener":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class PreflightUnitTests(unittest.TestCase):
    """Verify <500ms zero-AI network preflight reachability, single-DNS connect, and triage deflection."""

    def setUp(self) -> None:
        trap = enforce_airgap_socket_trap()
        trap.__enter__()
        self.addCleanup(trap.__exit__, None, None, None)

    def test_parse_preflight_hosts_defaults_caps_and_sanitization(self) -> None:
        self.assertEqual(parse_preflight_hosts(env={}), [])
        parsed = parse_preflight_hosts(
            hosts=["127.0.0.1:8080, https://gateway.example.invalid:8443/api", "127.0.0.1:8080", "bad:99999"]
        )
        self.assertEqual(parsed, [("127.0.0.1", 8080), ("gateway.example.invalid", 8443)])

        env_parsed = parse_preflight_hosts(env={"MESHWORKS_PREFLIGHT_HOSTS": "portal.example.invalid, 127.0.0.1:9443"})
        self.assertEqual(env_parsed, [("portal.example.invalid", 443), ("127.0.0.1", 9443)])

        many_hosts = [f"svc-{idx}.example.invalid:443" for idx in range(25)]
        bad_hosts = [
            "file:///etc/passwd",
            "ftp://files.example.invalid/a",
            "https://" + "user:secret@git.example.invalid/repo",
            f"{'a' * 254}.example.invalid:443",
            "evil;id:443",
            "evil&whoami:443",
            "evil|cat:443",
            "evil$(id):443",
            "-leading-dash.example:443",
        ]
        capped = parse_preflight_hosts(hosts=[*bad_hosts, *many_hosts])
        self.assertEqual(len(capped), MAX_PREFLIGHT_HOSTS)
        self.assertEqual(capped[0], ("svc-0.example.invalid", 443))

    def test_reachability_loopback_single_dns_and_imds_policy_blocks(self) -> None:
        empty = check_endpoint_reachability(hosts=[])
        self.assertEqual(empty["checked"], 0)
        self.assertFalse(empty["offline_detected"])
        self.assertFalse(empty["ai_invoked"])

        # Single-DNS guarantee on loopback open port.
        with _EphemeralLoopbackListener() as listener:
            real_getaddrinfo = socket.getaddrinfo
            with (
                mock.patch("meshworks.preflight.socket.getaddrinfo", wraps=real_getaddrinfo) as gai_spy,
                mock.patch(
                    "meshworks.preflight.socket.create_connection",
                    side_effect=AssertionError("create_connection would double-resolve DNS"),
                ),
            ):
                ok_res = check_endpoint_reachability(hosts=[f"127.0.0.1:{listener.port}"], timeout_s=0.3)
                self.assertTrue(ok_res["all_reachable"])
                self.assertFalse(ok_res["offline_detected"])
                self.assertLess(ok_res["elapsed_ms"], 500.0)
                self.assertEqual(gai_spy.call_count, 1)

        closed_port = _unused_loopback_port()
        closed_res = check_endpoint_reachability(hosts=[f"127.0.0.1:{closed_port}"], timeout_s=0.3)
        self.assertTrue(closed_res["offline_detected"])
        self.assertEqual(closed_res["results"][0]["stage"], "tcp")
        self.assertIn(closed_res["results"][0]["detail"], {"TCP connection failed", "TCP connection timed out"})

        # IMDS / link-local / AWS IPv6 IMDS / unspecified / metadata hosts blocked before socket connect.
        with mock.patch("meshworks.preflight.socket.socket") as mock_sock:
            for target in (
                "169.254.169.254:80",
                "[fe80::1]:80",
                "[fd00:ec2::254]:80",
                "[fd00:ec2::1]:80",
                "[::ffff:169.254.169.254]:80",
                "0.0.0.0:80",
                "metadata.google.internal:80",
            ):
                with self.subTest(blocked_target=target):
                    res = check_endpoint_reachability(hosts=[target], timeout_s=0.2)
                    self.assertEqual(res["results"][0]["stage"], "policy")
            mock_sock.assert_not_called()

        # DNS-resolved IMDS blocked before socket connect.
        with (
            mock.patch(
                "meshworks.preflight.socket.getaddrinfo",
                return_value=[(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("169.254.169.254", 80))],
            ),
            mock.patch("meshworks.preflight.socket.socket") as mock_sock,
        ):
            dns_imds = check_endpoint_reachability(hosts=["rebind.example.invalid:80"], timeout_s=0.2)
            self.assertEqual(dns_imds["results"][0]["stage"], "policy")
            self.assertEqual(dns_imds["results"][0]["reason"], "blocked_resolved_ip")
            mock_sock.assert_not_called()

        # Sanitized error details never dump raw OS exception text.
        with mock.patch(
            "meshworks.preflight.socket.getaddrinfo",
            side_effect=socket.gaierror(-2, "Internal host resolver leak details"),
        ):
            dns_fail = check_endpoint_reachability(hosts=["offline.example.invalid:443"], timeout_s=0.2)
            self.assertEqual(dns_fail["results"][0]["stage"], "dns")
            self.assertEqual(dns_fail["results"][0]["detail"], "DNS resolution failed")

        with mock.patch(
            "meshworks.preflight.socket.socket.connect",
            side_effect=OSError("Internal errno leak detail"),
        ):
            tcp_fail = check_endpoint_reachability(hosts=["127.0.0.1:443"], timeout_s=0.2)
            self.assertEqual(tcp_fail["results"][0]["detail"], "TCP connection failed")

    def test_triage_deflection_and_nc_probe_hint_quoting(self) -> None:
        closed_port = _unused_loopback_port()
        deflected = resolve_incident_triage(
            "kubernetes deployment rollout appears hung",
            preflight_hosts=[f"127.0.0.1:{closed_port}"],
            preflight_timeout_s=0.25,
        )
        self.assertEqual(deflected["status"], "deflected_network_preflight")
        self.assertTrue(deflected["deflected"])
        self.assertEqual(deflected["llm_tokens"], 0)

        with (
            mock.patch.dict(os.environ, {"MESHWORKS_PREFLIGHT_HOSTS": "offline-split-dns.invalid:443"}, clear=False),
            mock.patch("meshworks.preflight.socket.getaddrinfo", side_effect=socket.gaierror(-2, "offline")),
        ):
            env_deflected = resolve_incident_triage("cannot reach gitlab merge request pipeline", preflight_timeout_s=0.25)
            self.assertEqual(env_deflected["status"], "deflected_network_preflight")
            self.assertEqual(env_deflected["playbook"], "client-network-dns-preflight")

        with _EphemeralLoopbackListener() as listener:
            normal = resolve_incident_triage(
                "kubernetes deployment rollout status",
                preflight_hosts=[f"127.0.0.1:{listener.port}"],
                preflight_timeout_s=0.25,
            )
            self.assertEqual(normal["status"], "resolved")
            self.assertEqual(normal["playbook"], "k8s-deploy-rollout")
            self.assertTrue(normal["network_preflight"]["all_reachable"])

        for raw in ("evil;id", "a&b", "a|b", "$(whoami)", "`id`", "-flag"):
            self.assertFalse(is_valid_host(raw))
            self.assertIsNone(_format_nc_probe_hint(raw, 443))
            self.assertEqual(_probe_single_endpoint(raw, 443, 0.1)["reason"], "blocked_host")

        v6_hint = _format_nc_probe_hint("::1", 443)
        self.assertEqual(v6_hint, "nc -zv '[::1]' 443")
        self.assertEqual(shlex.split(v6_hint or ""), ["nc", "-zv", "[::1]", "443"])
        self.assertEqual(_format_nc_probe_hint("127.0.0.1", 8443), "nc -zv 127.0.0.1 8443")

        fake_report = {
            "checked": 2, "reachable_count": 0, "unreachable_count": 2,
            "all_reachable": False, "offline_detected": True, "elapsed_ms": 1.0,
            "timeout_s": 0.2, "ai_invoked": False,
            "results": [
                {"host": "evil;rm -rf /", "port": 443, "reachable": False, "stage": "dns", "reason": "dns_failed"},
                {"host": "::1", "port": 8443, "reachable": False, "stage": "tcp", "reason": "tcp_timeout"},
            ],
        }
        with (
            mock.patch("meshworks.triage.parse_preflight_hosts", return_value=[("::1", 8443)]),
            mock.patch("meshworks.triage.check_endpoint_reachability", return_value=fake_report),
        ):
            safe_deflected = resolve_incident_triage("deploy rollout", preflight_hosts=["[::1]:8443"])
            self.assertEqual(safe_deflected["commands"], ["nc -zv '[::1]' 8443"])


if __name__ == "__main__":
    unittest.main()
