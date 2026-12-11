# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v2 model taxonomy, OOP provider adapters, enclave zones, cost selector, and NPU bundles."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from meshworks.airgap import enforce_airgap_socket_trap
from meshworks.cost_selector import (
    boundary_reachable,
    build_npu_micro_task_bundle,
    compute_effective_request_cost,
    select_min_request_cost_model,
)
from meshworks.models import (
    SUPPORTED_BILLING_MODES,
    SUPPORTED_NETWORK_ZONES,
    list_cast_model_profiles,
    load_cast_models_registry,
    resolve_cast_model_profile,
)
from meshworks.providers import (
    DeterministicCutoffAdapter,
    GeminiAdapter,
    OllamaAdapter,
    OpenAICompatibleAdapter,
    get_provider_adapter,
    is_external_cloud_provider,
)


class ModelsAndCostSelectorUnitTests(unittest.TestCase):
    """Verify v2 Hydrogen cloud tier, clean micro_local rename, OOP providers, cost selector, and NPU bundles."""

    def setUp(self) -> None:
        trap = enforce_airgap_socket_trap()
        trap.__enter__()
        self.addCleanup(trap.__exit__, None, None, None)

    def test_hydrogen_is_cloud_near_frontier_and_zombies_are_deleted(self) -> None:
        registry = load_cast_models_registry(environ={})
        tiers = registry["tiers"]

        self.assertNotIn("sub_hydrogen", tiers)
        self.assertNotIn("hydrogen_local", tiers)

        hydrogen = tiers["hydrogen"]
        moderate_local = tiers["moderate_local"]
        small_local = tiers["small_local"]
        local_npu = tiers["local_npu"]
        micro_local = tiers["micro_local"]

        self.assertEqual(hydrogen["rank"], 85)
        self.assertEqual(hydrogen["provider"], "gemini")
        self.assertEqual(hydrogen["model_name"], "gemini-4-hydrogen")
        self.assertEqual(hydrogen["network_zone_requirements"], "cloud_vertex")
        self.assertEqual(hydrogen["billing_mode"], "per_request")
        self.assertEqual(hydrogen["cost_per_request_units"], 3.0)
        self.assertEqual(hydrogen["max_prompt_tokens"], 64000)
        self.assertEqual(hydrogen["num_predict"], 4096)
        self.assertTrue(hydrogen["requires_credential"])
        self.assertEqual(hydrogen["credential_env"], "GEMINI_API_KEY")

        self.assertEqual(small_local["rank"], 32)
        self.assertEqual(small_local["provider"], "ollama")
        self.assertEqual(small_local["model_name"], "nemotron-mini:4b")
        self.assertEqual(small_local["network_zone_requirements"], "workstation_local")
        self.assertEqual(small_local["max_prompt_tokens"], 400)
        self.assertFalse(small_local["requires_credential"])

        self.assertEqual(micro_local["rank"], 20)
        self.assertEqual(micro_local["provider"], "ollama")
        self.assertEqual(micro_local["model_name"], "llama3.2:1b")
        self.assertEqual(micro_local["max_prompt_tokens"], 260)

        self.assertGreater(hydrogen["rank"], moderate_local["rank"])
        self.assertGreater(moderate_local["rank"], small_local["rank"])
        self.assertGreater(small_local["rank"], local_npu["rank"])
        self.assertGreater(local_npu["rank"], micro_local["rank"])

        # Requesting tier="hydrogen" with classification_rank=30 MUST clamp off external cloud.
        clamped = resolve_cast_model_profile(
            model_tier="hydrogen",
            classification_rank=30,
            environ={"GEMINI_API_KEY": "placeholder-not-real"},
        )
        self.assertNotEqual(clamped["tier_id"], "hydrogen")
        self.assertNotEqual(clamped["provider"], "gemini")
        self.assertFalse(is_external_cloud_provider(clamped["provider"], clamped["base_url"], environ={}))
        self.assertTrue(clamped["model_resolution"]["failover_occurred"])
        self.assertEqual(clamped["model_resolution"]["downgrade_reason"], "mls_external_cloud_clamped")
        self.assertIn(clamped["tier_id"], {"on_prem_openai", "moderate_local", "small_local", "local_npu"})

    def test_fallback_chain_descending_rank_and_env_zone_isolation(self) -> None:
        listed = list_cast_model_profiles(environ={})
        self.assertEqual(listed["default_tier"], "small_local")

        registry = load_cast_models_registry(environ={})
        tiers = registry["tiers"]
        chain = registry["fallback_chain"]
        self.assertEqual(
            chain,
            [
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
        )
        ranks = [tiers[tid]["rank"] for tid in chain]
        self.assertEqual(ranks, sorted(ranks, reverse=True))

        offline_small = resolve_cast_model_profile(
            model_tier="hydrogen",
            unavailable_tiers=["moderate_local"],
            environ={},
        )
        self.assertEqual(offline_small["tier_id"], "small_local")

        offline_npu = resolve_cast_model_profile(
            model_tier="hydrogen",
            unavailable_tiers=["moderate_local", "small_local"],
            environ={},
        )
        self.assertEqual(offline_npu["tier_id"], "local_npu")

        # workstation_local zone via explicit kwarg or MESHWORKS_ENV_ZONE blocks cloud & on_prem even with keys.
        zone_env = {
            "GEMINI_API_KEY": "placeholder-not-real",
            "ON_PREM_LLM_API_KEY": "placeholder-not-real",
            "MESHWORKS_ENV_ZONE": "workstation_local",
        }
        zone_local = resolve_cast_model_profile(
            model_tier="hydrogen",
            unavailable_tiers=["moderate_local"],
            environ=zone_env,
        )
        self.assertEqual(zone_local["tier_id"], "small_local")
        self.assertEqual(zone_local["model_resolution"]["downgrade_reason"], "network_boundary_unreachable")

        # Local provider override clears inherited cloud credentials & billing metadata cleanly.
        swapped = resolve_cast_model_profile(
            model_tier="hydrogen",
            provider="ollama",
            model_name="gemma4:2b",
            environ={},
        )
        self.assertEqual(swapped["tier_id"], "hydrogen")
        self.assertEqual(swapped["provider"], "ollama")
        self.assertFalse(swapped["requires_credential"])
        self.assertIsNone(swapped["credential_env"])
        self.assertEqual(swapped["billing_mode"], "on_prem_free")
        self.assertEqual(swapped["cost_per_request_units"], 0.0)
        self.assertEqual(swapped["network_zone_requirements"], "workstation_local")

    def test_oop_provider_adapter_registry(self) -> None:
        self.assertIsInstance(get_provider_adapter("ollama"), OllamaAdapter)
        self.assertIsInstance(get_provider_adapter("openai_compatible"), OpenAICompatibleAdapter)
        self.assertIsInstance(get_provider_adapter("gemini"), GeminiAdapter)
        self.assertIsInstance(get_provider_adapter("deterministic_cutoff"), DeterministicCutoffAdapter)
        with self.assertRaises(ValueError):
            get_provider_adapter("unsupported_backend")

    def test_per_request_cost_and_enclave_boundary_isolation(self) -> None:
        self.assertEqual(SUPPORTED_BILLING_MODES, ("zero_llm", "on_prem_free", "per_request"))
        self.assertIn("workstation_on_prem", SUPPORTED_NETWORK_ZONES)
        self.assertTrue(boundary_reachable("on_prem_openai", env_zone="workstation"))
        self.assertFalse(boundary_reachable("on_prem_openai", env_zone="in_cluster"))
        self.assertFalse(boundary_reachable("on_prem_openai", env_zone="ci_runners"))
        self.assertTrue(boundary_reachable("system1_zero_llm", env_zone="in_cluster"))
        self.assertTrue(boundary_reachable("system1_zero_llm", env_zone="unknown_enclave"))
        self.assertFalse(boundary_reachable("carbon_high", env_zone="unknown_enclave"))

        self.assertEqual(compute_effective_request_cost("system1_zero_llm", 5), 0.0)
        self.assertEqual(compute_effective_request_cost("local_npu", 8), 0.0)
        self.assertEqual(compute_effective_request_cost("carbon_high", 1), 4.0)
        self.assertEqual(compute_effective_request_cost("hydrogen", 1), 3.0)
        self.assertEqual(compute_effective_request_cost("flash_lite", 50), 12.5)

        listed = list_cast_model_profiles(environ={})
        tier_ids = {t["tier_id"] for t in listed["tiers"]}
        self.assertTrue({"carbon_high", "hydrogen", "on_prem_openai", "small_local", "local_npu", "micro_local", "system1_zero_llm"}.issubset(tier_ids))

    def test_select_min_request_cost_model_anti_chatter_and_zone_filtering(self) -> None:
        stats = {
            "carbon_high": {"samples": 20, "successes": 20, "mean_requests": 1.0},
            "flash_lite": {"samples": 20, "successes": 20, "mean_requests": 50.0},
            "on_prem_openai": {"samples": 20, "successes": 20, "mean_requests": 2.0},
            "small_local": {"samples": 20, "successes": 18, "mean_requests": 8.0},
        }
        ws_sel = select_min_request_cost_model(stats, env_zone="workstation", min_pass_rate=1.0)
        self.assertEqual(ws_sel["selected_tier"], "on_prem_openai")
        self.assertEqual(ws_sel["effective_request_cost"], 0.0)

        cluster_sel = select_min_request_cost_model(stats, env_zone="in_cluster", min_pass_rate=1.0)
        self.assertEqual(cluster_sel["selected_tier"], "carbon_high")
        self.assertEqual(cluster_sel["effective_request_cost"], 4.0)
        self.assertTrue(cluster_sel["anti_chatter_break_even"]["single_shot_high_beats_chatter"])

    def test_npu_micro_task_bundle_enforces_loopback_and_mls(self) -> None:
        bundle = build_npu_micro_task_bundle(
            "summarize pod crashloop logs",
            target="deploy/api",
            npu_endpoint="http://127.0.0.1:8081/v1",
            classification_rank=30,
        )
        self.assertTrue(bundle["loopback_verified"])
        self.assertTrue(bundle["external_cloud_clamped"])
        self.assertEqual(bundle["effective_request_cost"], 0.0)
        self.assertEqual(bundle["endpoint"], "http://127.0.0.1:8081/v1/chat/completions")

        with self.assertRaises(PermissionError):
            build_npu_micro_task_bundle(
                "offload externally",
                npu_endpoint="https://api.openai.com/v1",
                classification_rank=0,
            )


if __name__ == "__main__":
    unittest.main()
