# SPDX-License-Identifier: Apache-2.0
"""Synchronize and validate Meshworks release version pins after a release-it bump.

Invoked automatically by ``.release-it.json`` (``hooks["after:bump"]``) after
``@release-it/bumper`` updates ``pyproject.toml``:

  python3 scripts/sync_release_version.py 2.1.0-rc.1

Also supports ``--dry-run`` preview and ``--check`` CI parity verification across
``pyproject.toml`` and ``src/meshworks/__init__.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import tomllib
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")

_PYPROJECT_REL = Path("pyproject.toml")
_INIT_REL = Path("src/meshworks/__init__.py")
_INIT_VERSION_RE = re.compile(
    r'(^__version__\s*=\s*")\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?(")',
    re.MULTILINE,
)


def validate_version(version: str) -> str:
    """Validate strict SemVer format (including optional prerelease/build suffix)."""
    cleaned = str(version or "").strip()
    if not SEMVER_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid SemVer version string: {version!r}")
    return cleaned


def read_pyproject_version(repo_root: Path = REPO_ROOT) -> str:
    """Read ``project.version`` from ``pyproject.toml``."""
    path = Path(repo_root) / _PYPROJECT_REL
    if not path.is_file():
        raise FileNotFoundError(f"Missing required release manifest: {path}")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    ver = (data.get("project") or {}).get("version")
    if not isinstance(ver, str) or not ver.strip():
        raise ValueError(f"Missing project.version string in {path}")
    return validate_version(ver)


def _rewrite_init_version(content: str, target: str) -> str:
    updated, count = _INIT_VERSION_RE.subn(rf"\g<1>{target}\g<2>", content)
    if count != 1:
        raise ValueError(f"Expected exactly 1 __version__ assignment in {_INIT_REL.as_posix()}, found {count}")
    return updated


def _write_lf_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(text.replace("\r\n", "\n"))


def sync_release_version(
    target_version: str,
    *,
    repo_root: Path = REPO_ROOT,
    dry_run: bool = False,
    check: bool = False,
) -> dict[str, Any]:
    """Check or synchronize ``src/meshworks/__init__.py`` to match ``target_version``."""
    target = validate_version(target_version)
    root = Path(repo_root).resolve()
    pyproject_path = root / _PYPROJECT_REL
    if not pyproject_path.is_file():
        raise FileNotFoundError(f"Missing required release manifest: {_PYPROJECT_REL.as_posix()}")
    init_path = root / _INIT_REL
    if not init_path.is_file():
        raise FileNotFoundError(f"Missing required package init module: {_INIT_REL.as_posix()}")

    init_raw = init_path.read_bytes()
    init_before = init_raw.decode("utf-8").replace("\r\n", "\n")
    init_after = _rewrite_init_version(init_before, target)

    if check:
        drifted: list[str] = []
        pyproject_ver = read_pyproject_version(root)
        if pyproject_ver != target:
            drifted.append(f"{_PYPROJECT_REL.as_posix()} ({pyproject_ver} != {target})")
        if init_after != init_before:
            drifted.append(_INIT_REL.as_posix())
        return {
            "ok": len(drifted) == 0,
            "mode": "check",
            "version": target,
            "drifted": drifted,
            "updated_files": [],
        }

    updated_files: list[str] = []
    # Rewrite when version changed or when normalizing CRLF line endings to strict LF.
    if init_after != init_before or b"\r\n" in init_raw:
        updated_files.append(_INIT_REL.as_posix())
        if not dry_run:
            _write_lf_text(init_path, init_after)

    return {
        "ok": True,
        "mode": "dry-run" if dry_run else "apply",
        "version": target,
        "drifted": [],
        "updated_files": updated_files,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sync_release_version.py",
        description="Sync or check Meshworks release version pins across pyproject.toml and __init__.py.",
    )
    parser.add_argument(
        "version",
        nargs="?",
        default=None,
        help="Target SemVer string (X.Y.Z or X.Y.Z-rc.N). Optional with --check (defaults to pyproject.toml).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (defaults to this script's repository root).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify version parity across pyproject.toml and src/meshworks/__init__.py.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview files that would change without writing to disk.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    root = Path(args.repo_root).resolve()

    try:
        if args.version is None:
            if not args.check:
                parser.error("the following arguments are required: version (unless --check is passed)")
            target_version = read_pyproject_version(root)
        else:
            target_version = validate_version(args.version)

        result = sync_release_version(
            target_version,
            repo_root=root,
            dry_run=bool(args.dry_run),
            check=bool(args.check),
        )
    except (FileNotFoundError, ValueError, tomllib.TOMLDecodeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2, sort_keys=True), file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
