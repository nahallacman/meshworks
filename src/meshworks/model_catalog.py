# SPDX-License-Identifier: Apache-2.0
"""Built-in v2 cast model tier catalog, enclave zone reachability, and external Omnibus/Brain data discovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from meshworks.platform import get_platform_adapter
from meshworks.providers import get_provider_adapter
from meshworks.security import is_local_cast_endpoint


CAST_MODELS_SCHEMA = "meshworks-cast-models/v2"

SUPPORTED_BILLING_MODES: Tuple[str, ...] = (
    "zero_llm",
    "on_prem_free",
    "per_request",
)

SUPPORTED_NETWORK_ZONES: Tuple[str, ...] = (
    "any",
    "workstation_on_prem",
    "workstation_local",
    "cloud_vertex",
    "in_cluster",
)

_SUPPORTED_BILLING_MODE_SET = frozenset(SUPPORTED_BILLING_MODES)
_SUPPORTED_NETWORK_ZONE_SET = frozenset(SUPPORTED_NETWORK_ZONES)

# Canonical execution environment -> reachable model network_zone_requirements.
# Strictly enforces `k8s_cluster -x-> on_prem_llm` and `ci_runners -x-> on_prem_llm`.
ENV_ZONE_REACHABLE_REQUIREMENTS: Dict[str, frozenset[str]] = {
    "workstation": frozenset({"any", "workstation_on_prem", "workstation_local", "cloud_vertex"}),
    "developer_workstations": frozenset({"any", "workstation_on_prem", "workstation_local", "cloud_vertex"}),
    "remote_vpn": frozenset({"any", "workstation_on_prem", "workstation_local", "cloud_vertex"}),
    "workstation_local": frozenset({"any", "workstation_local"}),
    "airgapped": frozenset({"any", "workstation_local"}),
    "airgapped_cluster": frozenset({"any", "in_cluster"}),
    "in_cluster": frozenset({"any", "cloud_vertex", "in_cluster"}),
    "k8s_cluster": frozenset({"any", "cloud_vertex", "in_cluster"}),
    "ci_runners": frozenset({"any", "cloud_vertex", "in_cluster"}),
    "ci-runners": frozenset({"any", "cloud_vertex", "in_cluster"}),
    "cloud_only": frozenset({"any", "cloud_vertex"}),
}


def _tier(
    rank: int,
    provider: str,
    model_name: str,
    base_url: str,
    *,
    cost_per_1k_usd: float = 0.0,
    billing_mode: str = "on_prem_free",
    cost_per_request_units: float = 0.0,
    network_zone_requirements: str = "workstation_local",
    expected_turns_multiplier: float = 1.0,
    max_prompt_tokens: int = 400,
    num_predict: int = 192,
    requires_credential: bool = False,
    credential_env: Optional[str] = None,
    llm_inference_required: bool = True,
) -> Dict[str, Any]:
    return {
        "rank": rank,
        "provider": provider,
        "model_name": model_name,
        "base_url": base_url,
        "cost_per_1k_usd": cost_per_1k_usd,
        "billing_mode": billing_mode,
        "cost_per_request_units": cost_per_request_units,
        "network_zone_requirements": network_zone_requirements,
        "expected_turns_multiplier": expected_turns_multiplier,
        "max_prompt_tokens": max_prompt_tokens,
        "num_predict": num_predict,
        "requires_credential": requires_credential,
        "credential_env": credential_env,
        "llm_inference_required": llm_inference_required,
    }


_GEMINI_URL = "https://generativelanguage.googleapis.com"
_OLLAMA_URL = "http://127.0.0.1:11434"
_NPU_URL = "http://127.0.0.1:8081/v1"

BUILTIN_CAST_MODELS: Dict[str, Any] = {
    "schema_version": CAST_MODELS_SCHEMA,
    "default_tier": "small_local",
    "fallback_chain": [
        "carbon_high",
        "hydrogen",
        "carbon_medium",
        "flash",
        "cloud_flash_lite",
        "cloud_openai_mini",
        "on_prem_openai",
        "moderate_local",
        "small_local",
        "local_npu",
        "micro_local",
        "pico_local",
        "zero_token_cutoff",
    ],
    "tiers": {
        "carbon_high": _tier(
            90, "gemini", "gemini-4-carbon-high", _GEMINI_URL,
            billing_mode="per_request", cost_per_request_units=4.0, network_zone_requirements="cloud_vertex",
            expected_turns_multiplier=1.0, max_prompt_tokens=128000, num_predict=4096,
            requires_credential=True, credential_env="GEMINI_API_KEY",
        ),
        "hydrogen": _tier(
            85, "gemini", "gemini-4-hydrogen", _GEMINI_URL,
            billing_mode="per_request", cost_per_request_units=3.0, network_zone_requirements="cloud_vertex",
            expected_turns_multiplier=1.2, max_prompt_tokens=64000, num_predict=4096,
            requires_credential=True, credential_env="GEMINI_API_KEY",
        ),
        "carbon_medium": _tier(
            80, "gemini", "gemini-4-carbon-medium", _GEMINI_URL,
            billing_mode="per_request", cost_per_request_units=2.0, network_zone_requirements="cloud_vertex",
            expected_turns_multiplier=1.5, max_prompt_tokens=64000, num_predict=2048,
            requires_credential=True, credential_env="GEMINI_API_KEY",
        ),
        "flash": _tier(
            65, "gemini", "gemini-3.8-flash", _GEMINI_URL,
            billing_mode="per_request", cost_per_request_units=0.5, network_zone_requirements="cloud_vertex",
            expected_turns_multiplier=4.0, max_prompt_tokens=32000, num_predict=1024,
            requires_credential=True, credential_env="GEMINI_API_KEY",
        ),
        "flash_lite": _tier(
            52, "gemini", "gemini-2.5-flash-lite", _GEMINI_URL,
            cost_per_1k_usd=0.075, billing_mode="per_request", cost_per_request_units=0.25,
            network_zone_requirements="cloud_vertex", expected_turns_multiplier=20.0,
            max_prompt_tokens=16000, num_predict=512, requires_credential=True, credential_env="GEMINI_API_KEY",
        ),
        "cloud_flash_lite": _tier(
            50, "gemini", "gemini-2.5-flash-lite", _GEMINI_URL,
            cost_per_1k_usd=0.075, billing_mode="per_request", cost_per_request_units=0.25,
            network_zone_requirements="cloud_vertex", expected_turns_multiplier=20.0,
            max_prompt_tokens=800, num_predict=256, requires_credential=True, credential_env="GEMINI_API_KEY",
        ),
        "cloud_openai_mini": _tier(
            45, "openai_compatible", "gpt-4o-mini", "https://api.openai.com/v1",
            cost_per_1k_usd=0.15, billing_mode="per_request", cost_per_request_units=0.5,
            network_zone_requirements="cloud_vertex", expected_turns_multiplier=15.0,
            max_prompt_tokens=800, num_predict=256, requires_credential=True, credential_env="OPENAI_API_KEY",
        ),
        "on_prem_openai": _tier(
            42, "openai_compatible", "nemotron-3.5-super-vl", "https://on-prem-llm.example.local/v1",
            billing_mode="on_prem_free", cost_per_request_units=0.0,
            network_zone_requirements="workstation_on_prem", expected_turns_multiplier=2.0,
            max_prompt_tokens=32000, num_predict=2048, requires_credential=True, credential_env="ON_PREM_LLM_API_KEY",
        ),
        "moderate_local": _tier(
            35, "ollama", "llama3.2:3b", _OLLAMA_URL,
            expected_turns_multiplier=6.0, max_prompt_tokens=600, num_predict=256,
        ),
        "small_local": _tier(
            32, "ollama", "nemotron-mini:4b", _OLLAMA_URL,
            expected_turns_multiplier=8.0, max_prompt_tokens=400, num_predict=192,
        ),
        "local_npu": _tier(
            25, "openai_compatible", "qwen2.5-coder-npu:1.5b", _NPU_URL,
            expected_turns_multiplier=10.0, max_prompt_tokens=400, num_predict=192,
        ),
        "micro_local": _tier(
            20, "ollama", "llama3.2:1b", _OLLAMA_URL,
            expected_turns_multiplier=25.0, max_prompt_tokens=260, num_predict=128,
        ),
        "pico_local": _tier(
            10, "openai_compatible", "smollm2:360m", _NPU_URL,
            expected_turns_multiplier=40.0, max_prompt_tokens=180, num_predict=96,
        ),
        "system1_zero_llm": _tier(
            0, "deterministic_cutoff", "system1-decision-tree-harness-v2", "local://system1-deterministic-harness",
            billing_mode="zero_llm", network_zone_requirements="any", expected_turns_multiplier=0.0,
            max_prompt_tokens=140, num_predict=0, llm_inference_required=False,
        ),
        "zero_token_cutoff": _tier(
            0, "deterministic_cutoff", "predumped-anchor-template-v2", "local://deterministic-anchor-runner",
            billing_mode="zero_llm", network_zone_requirements="any", expected_turns_multiplier=0.0,
            max_prompt_tokens=140, num_predict=0, llm_inference_required=False,
        ),
    },
}


def _infer_default_billing_mode(provider: str, base_url: str, cost_per_1k_usd: float) -> str:
    if provider == "deterministic_cutoff":
        return "zero_llm"
    if "on-prem-llm.example.local" in base_url.lower():
        return "on_prem_free"
    # Treat external cloud endpoints, Gemini, or non-zero USD rates as per-request metered tiers.
    if provider == "gemini" or cost_per_1k_usd > 0.0 or not is_local_cast_endpoint(base_url):
        return "per_request"
    return "on_prem_free"


def _infer_default_network_zone(provider: str, base_url: str, billing_mode: str) -> str:
    if billing_mode == "zero_llm" or provider == "deterministic_cutoff":
        return "any"
    if "on-prem-llm.example.local" in base_url.lower():
        return "workstation_on_prem"
    if billing_mode == "per_request" or provider == "gemini":
        return "cloud_vertex"
    return "workstation_local"


def clear_cloud_fields_on_local_override(spec: Dict[str, Any], new_prov: str, prev_prov: Any) -> None:
    """Clear inherited cloud credentials and billing metadata when overrides switch to local/cutoff providers."""
    if new_prov != prev_prov and new_prov in {"ollama", "deterministic_cutoff"}:
        spec["requires_credential"] = False
        spec["credential_env"] = None
        spec["billing_mode"] = "zero_llm" if new_prov == "deterministic_cutoff" else "on_prem_free"
        spec["cost_per_request_units"] = 0.0
        spec["network_zone_requirements"] = "any" if new_prov == "deterministic_cutoff" else "workstation_local"


def normalize_per_request_fields(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize per-request billing, zone, and anti-chatter fields onto a tier spec."""
    prov = str(spec.get("provider") or "ollama").strip()
    default_url = get_provider_adapter(prov).default_endpoint
    base_url = str(spec.get("base_url") or default_url).strip()
    cost_1k = float(spec.get("cost_per_1k_usd", 0.0))

    raw_mode = str(spec.get("billing_mode") or "").strip()
    if raw_mode:
        if raw_mode not in _SUPPORTED_BILLING_MODE_SET:
            raise ValueError(
                f"Unsupported billing_mode '{raw_mode}'. Permitted: {', '.join(SUPPORTED_BILLING_MODES)}"
            )
        billing_mode = raw_mode
    else:
        billing_mode = _infer_default_billing_mode(prov, base_url, cost_1k)

    if billing_mode in {"zero_llm", "on_prem_free"}:
        req_units = float(spec.get("cost_per_request_units", 0.0))
        if req_units != 0.0:
            raise ValueError(
                f"cost_per_request_units must be 0.0 for billing_mode='{billing_mode}', got {req_units}"
            )
        req_units = 0.0
    else:
        default_units = 0.25 if "lite" in str(spec.get("model_name") or "").lower() else 1.0
        req_units = float(spec.get("cost_per_request_units", default_units))
        if req_units < 0.0:
            raise ValueError(f"cost_per_request_units must be >= 0.0, got {req_units}")

    raw_zone = spec.get("network_zone_requirements")
    if raw_zone is None or raw_zone == "":
        net_zone: Union[str, List[str]] = _infer_default_network_zone(prov, base_url, billing_mode)
    elif isinstance(raw_zone, str):
        cleaned_z = raw_zone.strip()
        if cleaned_z not in _SUPPORTED_NETWORK_ZONE_SET:
            raise ValueError(
                f"Unsupported network_zone_requirements '{cleaned_z}'. Permitted: {', '.join(SUPPORTED_NETWORK_ZONES)}"
            )
        net_zone = cleaned_z
    elif isinstance(raw_zone, list):
        zones_clean = [str(z).strip() for z in raw_zone if str(z).strip()]
        if not zones_clean or any(z not in _SUPPORTED_NETWORK_ZONE_SET for z in zones_clean):
            raise ValueError(f"Invalid network_zone_requirements list: {raw_zone}")
        net_zone = zones_clean
    else:
        raise ValueError(f"Invalid network_zone_requirements value: {raw_zone!r}")

    default_mult = 0.0 if billing_mode == "zero_llm" else 1.0
    turns_mult = float(spec.get("expected_turns_multiplier", default_mult))
    if turns_mult < 0.0:
        raise ValueError(f"expected_turns_multiplier must be >= 0.0, got {turns_mult}")

    spec["billing_mode"] = billing_mode
    spec["cost_per_request_units"] = req_units
    spec["network_zone_requirements"] = net_zone
    spec["expected_turns_multiplier"] = turns_mult
    return spec


def is_zone_reachable(raw_req: Any, env_zone: str = "workstation") -> bool:
    """Return True when ``network_zone_requirements`` is reachable from ``env_zone`` (fail-closed)."""
    zone_key = str(env_zone or "workstation").strip().lower()
    allowed_reqs = ENV_ZONE_REACHABLE_REQUIREMENTS.get(zone_key, frozenset({"any"}))
    if isinstance(raw_req, str):
        reqs = [raw_req.strip()]
    elif isinstance(raw_req, Sequence):
        reqs = [str(item).strip() for item in raw_req if str(item).strip()]
    else:
        return False
    return bool(reqs) and all(req in allowed_reqs for req in reqs)


def _resolve_data_dir_from_home(home_dir: Path) -> Path:
    """Resolve runtime data directory from a home dir's optional ``config.json`` or ``<home>/data``."""
    cfg_file = home_dir / "config.json"
    if cfg_file.is_file():
        try:
            cfg_doc = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cfg_doc = {}
        if isinstance(cfg_doc, dict) and str(cfg_doc.get("data_dir") or "").strip():
            return Path(str(cfg_doc["data_dir"]).strip())
    return home_dir / "data"


def resolve_external_omnibus_data_dir(environ: Optional[Mapping[str, str]] = None) -> Path:
    """Resolve Omnibus's external runtime data directory without importing Omnibus or Brain modules."""
    env_map = environ if environ is not None else os.environ
    sandbox_fallback = Path(__file__).resolve().parents[2] / ".omnibus_sandbox" / "data"

    raw_omnibus_data = str(env_map.get("OMNIBUS_DATA_DIR") or "").strip()
    if raw_omnibus_data:
        return Path(raw_omnibus_data)

    raw_omnibus_home = str(env_map.get("OMNIBUS_HOME") or "").strip()
    if raw_omnibus_home:
        return _resolve_data_dir_from_home(Path(raw_omnibus_home))

    raw_brain_data = str(env_map.get("BRAIN_DATA_DIR") or "").strip()
    if raw_brain_data:
        return Path(raw_brain_data)

    raw_brain_home = str(env_map.get("BRAIN_HOME") or "").strip()
    if raw_brain_home:
        return _resolve_data_dir_from_home(Path(raw_brain_home))

    user_home = get_platform_adapter().user_home_dir(environ)
    # Keep explicit caller environ sandboxes isolated from host ~/.omnibus and ~/.brain when home keys are omitted.
    if user_home is None:
        return sandbox_fallback

    omnibus_home = user_home / ".omnibus"
    brain_home = user_home / ".brain"
    # Prefer ~/.omnibus when present or neither exists; fall back to legacy ~/.brain only when it exists alone.
    home_dir = omnibus_home if (omnibus_home.exists() or not brain_home.exists()) else brain_home
    return _resolve_data_dir_from_home(home_dir)


def resolve_external_brain_data_dir(environ: Optional[Mapping[str, str]] = None) -> Path:
    """Backward-compatible alias delegating to :func:`resolve_external_omnibus_data_dir`."""
    return resolve_external_omnibus_data_dir(environ)


def resolve_predumped_bundle_path(
    bundle_dir: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Path:
    """Resolve standalone pre-dumped bundle dir via explicit path, ``MESHWORKS_PREDUMP_DIR``, or ``OMNIBUS_*``/``BRAIN_*``."""
    if bundle_dir is not None:
        return Path(bundle_dir)
    env_map = environ if environ is not None else os.environ
    env_dir = str(env_map.get("MESHWORKS_PREDUMP_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    return resolve_external_omnibus_data_dir(environ) / "predumped_bundle"
