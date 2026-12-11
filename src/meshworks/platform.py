# SPDX-License-Identifier: Apache-2.0
"""Centralized pure-stdlib OOP PlatformAdapter for POSIX and Windows host differences."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
import ntpath
import os
from pathlib import Path
import sys
import threading
from typing import Iterator, Mapping, Optional


_THREAD_STATE = threading.local()

_POSIX_ALIASES = frozenset({"posix", "linux", "darwin", "unix", "macos"})
_WINDOWS_ALIASES = frozenset({"windows", "win", "win32", "nt"})


class PlatformAdapter(ABC):
    """Abstract interface encapsulating OS-specific filesystem and runtime behavior."""

    @property
    @abstractmethod
    def family(self) -> str:
        """Return canonical platform family identifier ('posix' or 'windows')."""

    @property
    @abstractmethod
    def sys_platform(self) -> str:
        """Return canonical sys.platform-compatible identifier for host telemetry."""

    @property
    def is_windows(self) -> bool:
        """Return True when targeting the Windows platform adapter."""
        return self.family == "windows"

    @abstractmethod
    def user_home_dir(self, environ: Optional[Mapping[str, str]] = None) -> Optional[Path]:
        """Resolve user home directory from ``environ`` (or host home when ``environ is None``)."""

    @abstractmethod
    def to_long_path(self, path: Path | str) -> str:
        """Convert a path to its long-path-safe string representation."""

    @abstractmethod
    def chmod_if_supported(self, path: Path | str, mode: int) -> None:
        """Apply POSIX permission bits when supported by the target platform."""


class PosixPlatformAdapter(PlatformAdapter):
    """PlatformAdapter implementation for Linux/macOS POSIX hosts."""

    @property
    def family(self) -> str:
        """Return 'posix'."""
        return "posix"

    @property
    def sys_platform(self) -> str:
        """Return host sys.platform on POSIX, falling back to 'linux' under Windows overrides."""
        # Preserve native POSIX sys.platform while returning 'linux' if overridden on Windows.
        return "linux" if sys.platform == "win32" else sys.platform

    def user_home_dir(self, environ: Optional[Mapping[str, str]] = None) -> Optional[Path]:
        """Resolve home directory from HOME (or USERPROFILE fallback) in explicit environ, else Path.home()."""
        if environ is None:
            return Path.home()
        raw = str(environ.get("HOME") or environ.get("USERPROFILE") or "").strip()
        return Path(raw) if raw else None

    def to_long_path(self, path: Path | str) -> str:
        """Return the resolved path string unchanged on POSIX."""
        return str(Path(path).resolve())

    def chmod_if_supported(self, path: Path | str, mode: int) -> None:
        """Apply POSIX file mode bits via os.chmod."""
        os.chmod(path, mode)


class WindowsPlatformAdapter(PlatformAdapter):
    """PlatformAdapter implementation for Windows hosts."""

    @property
    def family(self) -> str:
        """Return 'windows'."""
        return "windows"

    @property
    def sys_platform(self) -> str:
        """Return 'win32'."""
        return "win32"

    def user_home_dir(self, environ: Optional[Mapping[str, str]] = None) -> Optional[Path]:
        """Resolve home directory from USERPROFILE (or HOME fallback) in explicit environ, else Path.home()."""
        if environ is None:
            return Path.home()
        raw = str(environ.get("USERPROFILE") or environ.get("HOME") or "").strip()
        return Path(raw) if raw else None

    def to_long_path(self, path: Path | str) -> str:
        """Return a Windows extended-length path prefixed with ``\\\\?\\`` (or ``\\\\?\\UNC\\``)."""
        raw = os.fspath(path)
        if raw.startswith("\\\\?\\"):
            return raw
        # Normalize explicit Windows drive/UNC paths directly so cross-platform unit tests work on Linux too.
        resolved = ntpath.normpath(raw) if ntpath.isabs(raw) else str(Path(raw).resolve())
        if resolved.startswith("\\\\?\\"):
            return resolved
        if resolved.startswith("\\\\"):
            return "\\\\?\\UNC\\" + resolved.lstrip("\\")
        return "\\\\?\\" + resolved

    def chmod_if_supported(self, path: Path | str, mode: int) -> None:
        """No-op on Windows where POSIX mode bits are not supported."""
        del path, mode


def _get_override_stack() -> list[PlatformAdapter]:
    """Return the thread-local stack of active platform adapter overrides."""
    stack = getattr(_THREAD_STATE, "override_stack", None)
    if stack is None:
        stack = []
        _THREAD_STATE.override_stack = stack
    return stack


def _coerce_platform_adapter(adapter_or_family: PlatformAdapter | str) -> PlatformAdapter:
    """Coerce a PlatformAdapter instance or family alias string into a PlatformAdapter."""
    if isinstance(adapter_or_family, PlatformAdapter):
        return adapter_or_family
    if not isinstance(adapter_or_family, str):
        raise TypeError(
            f"Expected PlatformAdapter or str platform family, got {type(adapter_or_family).__name__}"
        )
    normalized = adapter_or_family.strip().lower()
    if normalized in _POSIX_ALIASES:
        return PosixPlatformAdapter()
    if normalized in _WINDOWS_ALIASES:
        return WindowsPlatformAdapter()
    raise ValueError(f"Unsupported platform override: {adapter_or_family!r}")


@contextmanager
def platform_adapter_override(adapter_or_family: PlatformAdapter | str) -> Iterator[PlatformAdapter]:
    """Temporarily override the resolved PlatformAdapter for the current thread."""
    adapter = _coerce_platform_adapter(adapter_or_family)
    stack = _get_override_stack()
    stack.append(adapter)
    try:
        yield adapter
    finally:
        stack.pop()


def get_platform_adapter(platform_override: PlatformAdapter | str | None = None) -> PlatformAdapter:
    """Resolve active PlatformAdapter using explicit override -> thread-local -> env -> single os.name check."""
    if platform_override is not None:
        return _coerce_platform_adapter(platform_override)

    override_stack = _get_override_stack()
    if override_stack:
        return override_stack[-1]

    env_platform = str(os.environ.get("MESHWORKS_PLATFORM") or "").strip()
    if env_platform:
        return _coerce_platform_adapter(env_platform)

    # Single centralized OS-family dispatch across the entire meshworks package.
    if os.name == "nt":
        return WindowsPlatformAdapter()
    return PosixPlatformAdapter()
