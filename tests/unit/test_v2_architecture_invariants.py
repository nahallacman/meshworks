# SPDX-License-Identifier: Apache-2.0
"""Architectural invariant tests for Meshworks v2 clean-break packaging, OOP adapters, and air-gap toolkit."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import socket
import sys
import tempfile
import tomllib
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
PKG_ROOT = SRC_ROOT / "meshworks"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import meshworks
from meshworks.airgap import (
    AirGapViolationError,
    enforce_airgap_socket_trap,
    scan_lockfile_for_telemetry_or_unhashed,
    scan_static_ui_bundle_for_external_urls,
)
from meshworks.platform import (
    PlatformAdapter,
    PosixPlatformAdapter,
    WindowsPlatformAdapter,
    get_platform_adapter,
    platform_adapter_override,
)


_ZOMBIE_IDENTIFIERS = (
    "sub_hydrogen",
    "hydrogen_local",
    "hydrogen_cast",
    "cast_hydrogen_task",
    "execute_hydrogen_cast",
    "spin_off_hydrogen_tasks",
    "build_hydrogen_harness",
)


class V2ArchitectureInvariantsTests(unittest.TestCase):
    """Enforce v2 packaging, LOC cap, zombie removal, PlatformAdapter AST isolation, and airgap toolkit."""

    def setUp(self) -> None:
        trap = enforce_airgap_socket_trap()
        trap.__enter__()
        self.addCleanup(trap.__exit__, None, None, None)

    def test_single_root_src_packaging_and_no_bridge_package(self) -> None:
        self.assertFalse((REPO_ROOT / "bridge").exists(), "Legacy bridge/ directory must be deleted.")
        self.assertFalse((REPO_ROOT / "meshworks").exists(), "Legacy root meshworks/ directory must be deleted.")
        self.assertTrue(PKG_ROOT.is_dir(), "src/meshworks/ package directory must exist.")
        self.assertIsNone(importlib.util.find_spec("bridge"), "Top-level 'bridge' namespace must not exist.")
        self.assertRegex(meshworks.__version__, r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")
        self.assertGreaterEqual(int(meshworks.__version__.split(".", 1)[0]), 2)
        self.assertTrue(Path(meshworks.__file__).resolve().is_relative_to(PKG_ROOT.resolve()))

        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(meshworks.__version__, pyproject["project"]["version"])
        self.assertEqual(pyproject["project"]["dependencies"], [])
        find_cfg = pyproject["tool"]["setuptools"]["packages"]["find"]
        self.assertEqual(find_cfg["where"], ["src"])
        self.assertEqual(find_cfg["include"], ["meshworks*"])
        scripts = pyproject["project"]["scripts"]
        self.assertEqual(
            scripts,
            {
                "meshworks-triage": "meshworks.triage:main",
                "meshworks-workflow": "meshworks.workflow:main",
                "meshworks-graph": "meshworks.graph:main",
                "meshworks-cast": "meshworks.cast:main",
            },
        )

    def test_zero_zombie_identifiers_in_src_meshworks(self) -> None:
        violations: list[str] = []
        for py_path in sorted(PKG_ROOT.rglob("*.py")):
            text = py_path.read_text(encoding="utf-8")
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            for zombie in _ZOMBIE_IDENTIFIERS:
                if zombie in text:
                    violations.append(f"{rel}:{zombie}")
        self.assertEqual(violations, [], f"Found forbidden v1 zombie identifiers: {violations}")

    def test_module_loc_cap_spdx_headers_and_zero_sys_path_hacks(self) -> None:
        oversized: list[str] = []
        missing_spdx: list[str] = []
        sys_path_hacks: list[str] = []
        for py_path in sorted(PKG_ROOT.rglob("*.py")):
            lines = py_path.read_text(encoding="utf-8").splitlines()
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            if len(lines) > 600:
                oversized.append(f"{rel} ({len(lines)} LOC)")
            if not lines or "SPDX-License-Identifier: Apache-2.0" not in lines[0]:
                missing_spdx.append(rel)
            tree = ast.parse("\n".join(lines), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "path":
                    if isinstance(node.value, ast.Name) and node.value.id == "sys":
                        sys_path_hacks.append(f"{rel}:{node.lineno}")
        self.assertEqual(oversized, [], f"Modules exceeded 600 LOC cap: {oversized}")
        self.assertEqual(missing_spdx, [], f"Modules missing Apache-2.0 SPDX header: {missing_spdx}")
        self.assertEqual(sys_path_hacks, [], f"Found forbidden sys.path mutation in src/meshworks: {sys_path_hacks}")

    def test_ast_zero_os_name_or_sys_platform_outside_platform_module(self) -> None:
        violations: list[str] = []
        platform_file = (PKG_ROOT / "platform.py").resolve()
        for py_path in sorted(PKG_ROOT.rglob("*.py")):
            if py_path.resolve() == platform_file:
                continue
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    # Flag both os.name and sys.platform outside platform.py.
                    if (node.value.id == "os" and node.attr == "name") or (
                        node.value.id == "sys" and node.attr == "platform"
                    ):
                        violations.append(f"{rel}:{node.lineno}:{node.value.id}.{node.attr}")
        self.assertEqual(violations, [], f"Found OS branching outside platform.py: {violations}")

        # Verify single os.name check inside platform.py.
        ptree = ast.parse(platform_file.read_text(encoding="utf-8"), filename="platform.py")
        os_name_refs = [
            n
            for n in ast.walk(ptree)
            if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id == "os"
            and n.attr == "name"
        ]
        self.assertEqual(len(os_name_refs), 1)

    def test_platform_adapter_oop_contract_and_overrides(self) -> None:
        posix = get_platform_adapter("posix")
        win = get_platform_adapter("windows")
        self.assertIsInstance(posix, PlatformAdapter)
        self.assertIsInstance(posix, PosixPlatformAdapter)
        self.assertIsInstance(win, WindowsPlatformAdapter)
        self.assertFalse(posix.is_windows)
        self.assertTrue(win.is_windows)
        self.assertEqual(win.sys_platform, "win32")
        self.assertTrue(win.to_long_path(r"C:\dev\meshworks").startswith("\\\\?\\"))
        self.assertTrue(win.to_long_path(r"\\server\share\file.txt").startswith("\\\\?\\UNC\\"))
        self.assertEqual(posix.user_home_dir({"HOME": "/tmp/fakehome"}), Path("/tmp/fakehome"))
        self.assertIsNone(posix.user_home_dir({}))
        self.assertEqual(win.user_home_dir({"USERPROFILE": "C:/Users/tester"}), Path("C:/Users/tester"))

        with platform_adapter_override("posix") as active_posix:
            self.assertEqual(get_platform_adapter().family, "posix")
            self.assertIs(get_platform_adapter(), active_posix)
            with platform_adapter_override("windows") as active_win:
                self.assertEqual(get_platform_adapter().family, "windows")
                self.assertIs(get_platform_adapter(), active_win)
            self.assertEqual(get_platform_adapter().family, "posix")

        with self.assertRaises(ValueError):
            get_platform_adapter("plan9")

    def test_airgap_socket_trap_blocks_external_hosts_and_allows_loopback(self) -> None:
        # Loopback lookup works inside the trap active from setUp().
        infos = socket.getaddrinfo("127.0.0.1", 80, type=socket.SOCK_STREAM)
        self.assertTrue(len(infos) >= 1)

        with self.assertRaises(AirGapViolationError):
            socket.getaddrinfo("api.openai.com", 443)
        with self.assertRaises(AirGapViolationError):
            socket.create_connection(("generativelanguage.googleapis.com", 443), timeout=0.1)

        # Nested custom allowlist enforces strict override and restores cleanly.
        with enforce_airgap_socket_trap(allowed_hosts={"127.0.0.1"}):
            with self.assertRaises(AirGapViolationError):
                socket.getaddrinfo("localhost", 80)

    def test_airgap_static_ui_scanner_catches_external_urls_cdns_and_inline_scripts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mw-airgap-ui-") as tmp:
            clean_dir = Path(tmp) / "clean"
            clean_dir.mkdir()
            (clean_dir / "index.html").write_text(
                '<!doctype html><html><head><link rel="stylesheet" href="/assets/app.css"></head>'
                '<body><svg xmlns="http://www.w3.org/2000/svg"></svg>'
                '<script src="/assets/app.js"></script></body></html>\n',
                encoding="utf-8",
                newline="\n",
            )
            (clean_dir / "app.js").write_text(
                'const api = "http://127.0.0.1:8088/api/health"; // safe local comment\n',
                encoding="utf-8",
                newline="\n",
            )
            self.assertEqual(scan_static_ui_bundle_for_external_urls(clean_dir), [])

            dirty_dir = Path(tmp) / "dirty"
            dirty_dir.mkdir()
            (dirty_dir / "index.html").write_text(
                '<html><head><script src="https://cdn.jsdelivr.net/npm/pkg/index.js"></script>'
                '<link href="//fonts.googleapis.com/css2?family=Inter" rel="stylesheet"></head>'
                '<body onload="initApp()"><button onclick="run()">Go</button>'
                '<a href="javascript:void(0)">x</a>'
                '<script>console.log("inline")</script></body></html>\n',
                encoding="utf-8",
                newline="\n",
            )
            (dirty_dir / "socket.js").write_text(
                'const ws = new WebSocket("wss://telemetry.example.invalid/live");\n',
                encoding="utf-8",
                newline="\n",
            )
            findings = scan_static_ui_bundle_for_external_urls(dirty_dir)
            kinds = {item["kind"] for item in findings}
            self.assertIn("external_url", kinds)
            self.assertIn("protocol_relative_url", kinds)
            self.assertIn("cdn_reference", kinds)
            self.assertIn("inline_script", kinds)
            self.assertIn("inline_event_handler", kinds)
            self.assertIn("javascript_uri", kinds)

    def test_airgap_lockfile_scanner_catches_telemetry_and_unhashed_entries(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mw-airgap-lock-") as tmp:
            root = Path(tmp)
            good_hash = "sha256:" + ("a" * 64)

            clean_req = root / "requirements.txt"
            clean_req.write_text(
                f"pydantic==2.9.0 \\\n    --hash={good_hash}\n",
                encoding="utf-8",
                newline="\n",
            )
            self.assertEqual(scan_lockfile_for_telemetry_or_unhashed(clean_req), [])

            bad_req = root / "requirements-bad.txt"
            bad_req.write_text(
                f"posthog==3.6.0 --hash={good_hash}\n"
                "sentry_sdk==2.10.0\n"
                "mixpanel==4.10.0\n"
                "requests==2.32.3\n",
                encoding="utf-8",
                newline="\n",
            )
            req_findings = scan_lockfile_for_telemetry_or_unhashed(bad_req)
            telemetry_pkgs = {f["package"] for f in req_findings if f["kind"] == "forbidden_telemetry_package"}
            unhashed_pkgs = {f["package"] for f in req_findings if f["kind"] == "unhashed_dependency"}
            self.assertEqual(telemetry_pkgs, {"posthog", "sentry_sdk", "mixpanel"})
            self.assertEqual(unhashed_pkgs, {"sentry_sdk", "mixpanel", "requests"})

            npm_lock = root / "package-lock.json"
            npm_lock.write_text(
                '{"packages": {"": {"name": "app"}, '
                '"node_modules/lit": {"integrity": "sha512-abc123"}, '
                '"node_modules/@sentry/browser": {"integrity": "sha512-def456"}, '
                '"node_modules/unhashed-lib": {}}}\n',
                encoding="utf-8",
                newline="\n",
            )
            npm_findings = scan_lockfile_for_telemetry_or_unhashed(npm_lock)
            self.assertTrue(any(f["kind"] == "forbidden_telemetry_package" and f["package"] == "@sentry/browser" for f in npm_findings))
            self.assertTrue(any(f["kind"] == "unhashed_dependency" and f["package"] == "unhashed-lib" for f in npm_findings))

            uv_lock = root / "uv.lock"
            uv_lock.write_text(
                'version = 1\n\n'
                '[[package]]\nname = "meshworks"\nsource = { editable = "." }\n\n'
                '[[package]]\nname = "segment"\nwheels = []\n',
                encoding="utf-8",
                newline="\n",
            )
            uv_findings = scan_lockfile_for_telemetry_or_unhashed(uv_lock)
            self.assertTrue(any(f["kind"] == "forbidden_telemetry_package" and f["package"] == "segment" for f in uv_findings))
            self.assertTrue(any(f["kind"] == "unhashed_dependency" and f["package"] == "segment" for f in uv_findings))


if __name__ == "__main__":
    unittest.main()
