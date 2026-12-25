# SPDX-License-Identifier: Apache-2.0
"""Cross-platform local NPU / GPU / CPU inference capability probe."""

from __future__ import annotations

import os
import platform
from typing import Any, Mapping

from meshworks.platform import get_platform_adapter


def probe_local_accelerators(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Report deterministic host architecture, CPU count, and recommended local tier."""
    source = os.environ if env is None else env
    adapter = get_platform_adapter()
    arch = platform.machine().lower() or "unknown"
    cpu_count = os.cpu_count() or 1
    npu_hint = str(
        source.get("MESHWORKS_NPU_BACKEND") or source.get("OMNIBUS_NPU_BACKEND") or ""
    ).strip().lower()

    if npu_hint:
        accelerator = npu_hint
        recommended_tier = "local_npu"
    elif cpu_count >= 8:
        accelerator = "cpu_avx_multi"
        recommended_tier = "small_local"
    else:
        accelerator = "cpu_compact"
        recommended_tier = "micro_local"

    return {
        "platform": adapter.family,
        "arch": arch,
        "cpu_count": cpu_count,
        "accelerator": accelerator,
        "recommended_local_tier": recommended_tier,
    }


__all__ = ["probe_local_accelerators"]
