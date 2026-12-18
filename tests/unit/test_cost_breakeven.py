# SPDX-License-Identifier: Apache-2.0
"""Unit tests for direct token-cost breakeven modeling, 200K 2x cliff, and pointer handoffs."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import meshworks
from meshworks.airgap import enforce_airgap_socket_trap
from meshworks.cost_breakeven import (
    DEFAULT_PRIMARY_CACHE_HIT_RATE,
    calculate_direct_token_cost,
    evaluate_offload_breakeven,
)
from meshworks.pointer_handoff import (
    DEFAULT_MAX_POINTER_SUMMARY_TOKENS,
    LONG_CONTEXT_CLIFF_TOKENS,
    POINTER_HANDOFF_SCHEMA,
    build_pointer_handoff,
    estimate_handoff_tokens,
    validate_pointer_handoff,
)


class CostBreakevenUnitTests(unittest.TestCase):
    """Verify direct token pricing, 200K cliff spillover, offload breakeven, and pointer handoff guards."""

    def setUp(self) -> None:
        trap = enforce_airgap_socket_trap()
        trap.__enter__()
        self.addCleanup(trap.__exit__, None, None, None)

    def test_uncached_vs_87pct_cached_vs_zero_cost_on_prem(self) -> None:
        uncached = calculate_direct_token_cost(
            "hydrogen",
            input_tokens=1_000_000,
            output_tokens=0,
            cache_hit_rate=0.0,
            context_tokens_for_cliff=100_000,
        )
        cached_87 = calculate_direct_token_cost(
            "hydrogen",
            input_tokens=1_000_000,
            output_tokens=0,
            cache_hit_rate=DEFAULT_PRIMARY_CACHE_HIT_RATE,
            context_tokens_for_cliff=100_000,
        )
        # Blended rate at 87% hit (90% cache discount) = (0.13 * 1.25) + (0.87 * 0.125) = 0.27125
        self.assertAlmostEqual(uncached["total_cost_usd"], 1.25, places=6)
        self.assertAlmostEqual(cached_87["effective_blended_input_per_1m_usd"], 0.27125, places=5)
        self.assertAlmostEqual(cached_87["total_cost_usd"], 0.27125, places=5)
        self.assertLess(cached_87["total_cost_usd"], uncached["total_cost_usd"] * 0.25)

        with_output = calculate_direct_token_cost(
            "hydrogen",
            input_tokens=100_000,
            output_tokens=10_000,
            cache_hit_rate=0.87,
        )
        self.assertAlmostEqual(with_output["output_cost_usd"], 0.10, places=6)

        for free_tier in ("on_prem_openai", "local_npu", "system1_zero_llm"):
            free_cost = calculate_direct_token_cost(
                free_tier,
                input_tokens=500_000,
                output_tokens=20_000,
                cache_hit_rate=0.0,
            )
            self.assertEqual(free_cost["total_cost_usd"], 0.0)
            self.assertFalse(free_cost["cliff_triggered"])

    def test_200k_2x_cliff_boundary_and_flash_flat_pricing(self) -> None:
        at_limit = calculate_direct_token_cost(
            "hydrogen",
            input_tokens=LONG_CONTEXT_CLIFF_TOKENS,
            output_tokens=1_000,
            cache_hit_rate=0.87,
        )
        past_cliff = calculate_direct_token_cost(
            "hydrogen",
            input_tokens=LONG_CONTEXT_CLIFF_TOKENS + 1,
            output_tokens=1_000,
            cache_hit_rate=0.87,
        )
        self.assertFalse(at_limit["cliff_triggered"])
        self.assertEqual(at_limit["cliff_penalty_usd"], 0.0)
        self.assertAlmostEqual(at_limit["effective_uncached_input_per_1m_usd"], 1.25, places=6)
        self.assertAlmostEqual(at_limit["effective_cached_input_per_1m_usd"], 0.125, places=6)

        self.assertTrue(past_cliff["cliff_triggered"])
        self.assertAlmostEqual(past_cliff["effective_uncached_input_per_1m_usd"], 2.50, places=6)
        self.assertAlmostEqual(past_cliff["effective_cached_input_per_1m_usd"], 0.25, places=6)
        self.assertAlmostEqual(past_cliff["effective_output_per_1m_usd"], 15.00, places=6)
        self.assertGreater(past_cliff["cliff_penalty_usd"], 0.0)
        self.assertGreater(past_cliff["input_cost_usd"], at_limit["input_cost_usd"] * 1.99)

        flash_past_200k = calculate_direct_token_cost(
            "flash",
            input_tokens=250_000,
            output_tokens=1_000,
            cache_hit_rate=0.0,
        )
        self.assertFalse(flash_past_200k["cliff_triggered"])
        self.assertEqual(flash_past_200k["cliff_penalty_usd"], 0.0)

    def test_offload_breakeven_keeps_small_chatty_cloud_work_inline(self) -> None:
        decision = evaluate_offload_breakeven(
            raw_payload_tokens=300,
            primary_context_tokens=60_000,
            remaining_primary_turns=4,
            primary_tier="hydrogen",
            primary_cache_hit_rate=0.87,
            inline_output_tokens=100,
            worker_tier="flash",
            worker_turns=4,
            worker_input_tokens_per_turn=2_000,
            worker_output_tokens_per_turn=400,
            worker_cache_hit_rate=0.0,
            dispatch_output_tokens=120,
            handoff_return_tokens=250,
        )
        self.assertEqual(decision["decision"], "keep_inline_in_primary")
        self.assertFalse(decision["should_offload"])
        self.assertLess(decision["net_savings_usd"], 0.0)

    def test_offload_breakeven_on_prem_and_cliff_avoidance(self) -> None:
        on_prem = evaluate_offload_breakeven(
            raw_payload_tokens=40_000,
            primary_context_tokens=90_000,
            remaining_primary_turns=5,
            primary_tier="hydrogen",
            worker_tier="on_prem_openai",
            worker_turns=2,
            dispatch_output_tokens=120,
            handoff_return_tokens=240,
        )
        self.assertEqual(on_prem["decision"], "offload_to_worker")
        self.assertTrue(on_prem["should_offload"])
        self.assertTrue(on_prem["worker_is_zero_cost_on_prem"])
        self.assertEqual(on_prem["worker_cost_usd"], 0.0)
        self.assertGreater(on_prem["net_savings_usd"], 0.09)
        self.assertIsNone(on_prem["max_worker_turns_breakeven"])
        self.assertIsNotNone(on_prem["breakeven_payload_tokens"])

        pure_probe = evaluate_offload_breakeven(
            raw_payload_tokens=0,
            primary_context_tokens=90_000,
            remaining_primary_turns=5,
            primary_tier="hydrogen",
            inline_output_tokens=0,
            worker_tier="on_prem_openai",
            dispatch_output_tokens=120,
            handoff_return_tokens=240,
        )
        be_tok = int(pure_probe["breakeven_payload_tokens"])
        self.assertGreater(be_tok, 0)
        below_pure = evaluate_offload_breakeven(
            raw_payload_tokens=max(0, be_tok - 10),
            primary_context_tokens=90_000,
            remaining_primary_turns=5,
            primary_tier="hydrogen",
            inline_output_tokens=0,
            worker_tier="on_prem_openai",
            dispatch_output_tokens=120,
            handoff_return_tokens=240,
        )
        above_pure = evaluate_offload_breakeven(
            raw_payload_tokens=be_tok + 10,
            primary_context_tokens=90_000,
            remaining_primary_turns=5,
            primary_tier="hydrogen",
            inline_output_tokens=0,
            worker_tier="on_prem_openai",
            dispatch_output_tokens=120,
            handoff_return_tokens=240,
        )
        self.assertFalse(below_pure["should_offload"])
        self.assertTrue(above_pure["should_offload"])

        cliff_case = evaluate_offload_breakeven(
            raw_payload_tokens=20_000,
            primary_context_tokens=190_000,
            remaining_primary_turns=4,
            primary_tier="hydrogen",
            worker_tier="flash",
            worker_turns=1,
            dispatch_output_tokens=100,
            handoff_return_tokens=250,
        )
        self.assertTrue(cliff_case["inline_cliff_triggered"])
        self.assertTrue(cliff_case["inline_base_crossed_cliff"])
        self.assertEqual(cliff_case["cliff_breakeven_tokens"], 10_001)
        self.assertTrue(cliff_case["should_offload"])
        self.assertGreater(cliff_case["net_savings_usd"], 0.25)

    def test_offload_rejects_oversized_handoff_return_spike(self) -> None:
        spike = evaluate_offload_breakeven(
            raw_payload_tokens=50_000,
            primary_context_tokens=80_000,
            worker_tier="on_prem_openai",
            handoff_return_tokens=1_200,
            max_pointer_summary_tokens=DEFAULT_MAX_POINTER_SUMMARY_TOKENS,
        )
        self.assertEqual(spike["decision"], "reject_handoff_spike")
        self.assertFalse(spike["should_offload"])
        self.assertFalse(spike["handoff_budget_ok"])

    def test_pointer_handoff_contract_validation_and_zero_spike_guards(self) -> None:
        env = build_pointer_handoff(
            task_id="TASK-173",
            pointer_uri="artifact://runs/task-173/eval-report.json",
            summary="Offloaded 48K log sweep to on_prem_openai; 0 errors, artifact saved.",
            offloaded_tokens=48_000,
            offloaded_bytes=192_000,
            digest_sha256="a" * 64,
            primary_context_tokens=199_000,
        )
        self.assertEqual(env["schema_version"], POINTER_HANDOFF_SCHEMA)
        self.assertGreater(env["compaction_ratio"], 0.99)
        check = validate_pointer_handoff(env, primary_context_tokens=199_000)
        self.assertTrue(check["valid"])
        self.assertEqual(check["violations"], [])

        # Rejects oversized summary and under-reported summary_tokens
        bad_budget = dict(env)
        bad_budget["summary"] = "x " * 900
        bad_budget["summary_tokens"] = 10
        res_budget = validate_pointer_handoff(bad_budget)
        self.assertFalse(res_budget["valid"])
        self.assertIn("handoff_token_budget_exceeded", res_budget["violations"])

        # Rejects inline blob smuggling
        bad_blob = dict(env)
        bad_blob["inline_payload"] = "raw log lines"
        res_blob = validate_pointer_handoff(bad_blob)
        self.assertFalse(res_blob["valid"])
        self.assertIn("forbidden_inline_blob:inline_payload", res_blob["violations"])

        # Rejects embedded credentials, data: URIs, traversal, and IMDS hosts
        cred_url = "https://" + "user:placeholder" + "@example.invalid/report.json"
        for bad_uri, expected_err in (
            (cred_url, "embedded_url_credentials_forbidden"),
            ("data:text/plain;base64,SGVsbG8=", "inline_data_uri_forbidden"),
            ("../../etc/passwd", "pointer_path_traversal_forbidden"),
            ("http://169.254.169.254/latest/meta-data", "blocked_pointer_host"),
        ):
            bad_ptr = dict(env)
            bad_ptr["pointer_uri"] = bad_uri
            res_ptr = validate_pointer_handoff(bad_ptr)
            self.assertFalse(res_ptr["valid"])
            self.assertIn(expected_err, res_ptr["violations"])

        # Rejects handoff that pushes primary context across 200K cliff
        res_cliff = validate_pointer_handoff(env, primary_context_tokens=199_995)
        self.assertFalse(res_cliff["valid"])
        self.assertIn("cliff_crossing_blocked", res_cliff["violations"])

        # Builder fails closed on invalid handoff
        with self.assertRaises(ValueError):
            build_pointer_handoff(
                task_id="TASK-173",
                pointer_uri="artifact://runs/task-173/out.log",
                summary="token " * 400,
                offloaded_tokens=10_000,
            )

    def test_validation_and_exports_and_adr002_oss_clean(self) -> None:
        self.assertIs(meshworks.calculate_direct_token_cost, calculate_direct_token_cost)
        self.assertIs(meshworks.evaluate_offload_breakeven, evaluate_offload_breakeven)
        self.assertIs(meshworks.validate_pointer_handoff, validate_pointer_handoff)
        self.assertIs(meshworks.build_pointer_handoff, build_pointer_handoff)
        self.assertEqual(estimate_handoff_tokens(""), 0)
        self.assertEqual(estimate_handoff_tokens("   "), 0)

        with self.assertRaises(ValueError):
            calculate_direct_token_cost("unknown_tier", input_tokens=100)
        with self.assertRaises(ValueError):
            calculate_direct_token_cost("hydrogen", input_tokens=-1)
        with self.assertRaises(ValueError):
            calculate_direct_token_cost("hydrogen", input_tokens=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            calculate_direct_token_cost("hydrogen", input_tokens=100, cache_hit_rate=math.nan)

        adr_path = REPO_ROOT / "docs" / "ADR-002-direct-cost-breakeven-offloading.md"
        self.assertTrue(adr_path.is_file())
        adr_text = adr_path.read_text(encoding="utf-8")
        for term in ("200K", "87%", "on_prem_openai", "return-by-pointer", "2.0-meshworks-pointer-handoff"):
            self.assertIn(term.lower(), adr_text.lower())
        for forbidden in ("/home/", "/Users/", "home.arpa", "duckdns.org", "skynet", "phactory", "agy"):
            self.assertNotIn(forbidden, adr_text.lower())


if __name__ == "__main__":
    unittest.main()
