# SPDX-License-Identifier: Apache-2.0
"""Air-gapped unit tests for delegation_policy and delegation_guard lifecycle hooks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from meshworks.airgap import enforce_airgap_socket_trap
from meshworks.delegation_guard import (
    DEFAULT_BANNER_TAG,
    classify_tool_weight,
    classify_user_turn,
    evaluate_delegation_post_tool_use,
    evaluate_delegation_pre_tool_use,
    evaluate_pre_invocation,
    evaluate_stop,
    is_lightweight_exec_command,
    is_pure_question,
    is_subagent_session,
    load_delegation_policy,
)


class DelegationGuardTests(unittest.TestCase):
    """Verify policy loading, turn classification, hoarding guards, and anti-spoofing."""

    def setUp(self) -> None:
        trap = enforce_airgap_socket_trap()
        trap.__enter__()
        self.addCleanup(trap.__exit__, None, None, None)

    def test_policy_loading_defaults_yaml_and_env_killswitch(self) -> None:
        clean_env = {
            "MESHWORKS_DELEGATION_GUARD": "",
            "OMNIBUS_DELEGATION_GUARD": "",
            "MESHWORKS_GOVERNANCE_MODE": "",
            "OMNIBUS_GOVERNANCE_MODE": "",
        }
        with tempfile.TemporaryDirectory(prefix="mw-del-pol-") as tmp, mock.patch.dict(os.environ, clean_env, clear=False):
            ws = Path(tmp)
            p_default = load_delegation_policy(ws)
            self.assertFalse(p_default["enabled"])

            ai_dir = ws / ".ai"
            ai_dir.mkdir()
            (ai_dir / "harness.yaml").write_text(
                "delegation:\n"
                "  mode: strict\n"
                "  coordinator_micro_command_allowance: 1\n"
                "  allow_inline_override_phrases:\n"
                "    - keep inline\n",
                encoding="utf-8",
                newline="\n",
            )
            p_yaml = load_delegation_policy(ws)
            self.assertTrue(p_yaml["enabled"])
            self.assertEqual(p_yaml["mode"], "strict")
            self.assertEqual(p_yaml["soft_block_heavy_call_threshold"], 2)
            self.assertEqual(p_yaml["coordinator_micro_command_allowance"], 1)
            self.assertEqual(p_yaml["allow_inline_override_phrases"], ("keep inline",))

            # Inline flow syntax is also supported.
            (ai_dir / "harness.yaml").write_text(
                'delegation: {mode: advisory, soft_block_heavy_call_threshold: 5}\n',
                encoding="utf-8",
                newline="\n",
            )
            p_flow = load_delegation_policy(ws)
            self.assertTrue(p_flow["enabled"])
            self.assertEqual(p_flow["mode"], "advisory")
            self.assertEqual(p_flow["soft_block_heavy_call_threshold"], 5)

            # Explicit env kill-switch overrides cloned workspace configs.
            with mock.patch.dict(os.environ, {"MESHWORKS_DELEGATION_GUARD": "off"}, clear=False):
                self.assertFalse(load_delegation_policy(ws)["enabled"])

    def test_turn_classification_and_tool_weights(self) -> None:
        self.assertTrue(is_pure_question("How does the routing cascade work?"))
        self.assertFalse(is_pure_question("Can you fix the router and push it?"))

        self.assertTrue(classify_user_turn("Spin off a background subagent to audit tests")["delegation_required"])
        self.assertTrue(classify_user_turn("1. build api\n2. add tests\n")["delegation_required"])
        self.assertFalse(classify_user_turn("Don't spin up a subagent for this")["delegation_required"])
        ovr = classify_user_turn("Spin off a worker, actually do it inline")
        self.assertTrue(ovr["inline_override"])
        self.assertFalse(ovr["delegation_required"])

        self.assertEqual(classify_tool_weight("read_file", {}), "exempt")
        self.assertEqual(classify_tool_weight("meshworks_decide", {}), "exempt")
        self.assertEqual(classify_tool_weight("omnibus_query", {}), "exempt")
        self.assertEqual(classify_tool_weight("write_file", {}), "write")
        self.assertEqual(classify_tool_weight("run_command", {"CommandLine": "git status"}), "light_exec")
        self.assertEqual(classify_tool_weight("run_command", {"CommandLine": "meshworks status"}), "light_exec")
        self.assertEqual(classify_tool_weight("run_command", {"CommandLine": "pytest tests/"}), "heavy_exec")
        self.assertFalse(is_lightweight_exec_command("git status; rm -rf /"))

    def test_full_lifecycle_hooks_custom_banner_and_stop_antiloop(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mw-del-life-") as tmp, mock.patch.dict(
            os.environ, {"MESHWORKS_DELEGATION_GUARD": "on", "MESHWORKS_GOVERNANCE_MODE": "hybrid"}, clear=False
        ):
            data_dir = Path(tmp) / "state"
            ws = Path(tmp) / "ws"
            ws.mkdir()
            prompt = "Spin off a background subagent to implement the parser"
            base = {"cwd": str(ws), "conversationId": "conv-1", "lastUserInput": prompt, "invocationNum": 0}

            pre_inv = evaluate_pre_invocation(base, data_dir=data_dir, host_format="antigravity")
            self.assertIn(f"[{DEFAULT_BANNER_TAG}]", pre_inv["injectSteps"][0]["systemMessage"]["systemMessage"])

            custom_pre = evaluate_pre_invocation(
                {**base, "conversationId": "conv-custom"},
                data_dir=data_dir,
                host_format="claude-code",
                banner_tag="CUSTOM_TAG",
            )
            self.assertIn("[CUSTOM_TAG]", custom_pre["hookSpecificOutput"]["additionalContext"])

            # Side-task hard-blocks writes immediately while allowing micro-command budget (2).
            w_deny = evaluate_delegation_pre_tool_use(base, "write_file", {"Path": "a.py"}, data_dir=data_dir)
            self.assertEqual(w_deny["decision"], "deny")
            self.assertEqual(w_deny["rule"], "DELEGATION_REQUIRED_SIDE_TASK")

            for _ in range(2):
                self.assertEqual(evaluate_delegation_pre_tool_use(base, "run_command", {"CommandLine": "pytest"}, data_dir=data_dir)["decision"], "allow")
                evaluate_delegation_post_tool_use(base, "run_command", {"CommandLine": "pytest"}, data_dir=data_dir)
            c_deny = evaluate_delegation_pre_tool_use(base, "run_command", {"CommandLine": "pytest"}, data_dir=data_dir)
            self.assertEqual(c_deny["decision"], "deny")
            self.assertEqual(c_deny["rule"], "DELEGATION_REQUIRED_SIDE_TASK")

            # Stop triggers once on Antigravity (NO_TOOL_CALL) and never loops.
            stop_1 = evaluate_stop({**base, "terminationReason": "NO_TOOL_CALL"}, data_dir=data_dir, host_format="antigravity")
            self.assertEqual(stop_1["decision"], "continue")
            stop_2 = evaluate_stop({**base, "terminationReason": "NO_TOOL_CALL"}, data_dir=data_dir, host_format="antigravity")
            self.assertEqual(stop_2, {})

            # Spawning a subagent unlocks subsequent main-thread writes.
            evaluate_delegation_post_tool_use(base, "invoke_subagent", {}, data_dir=data_dir)
            self.assertEqual(evaluate_delegation_pre_tool_use(base, "write_file", {"Path": "a.py"}, data_dir=data_dir)["decision"], "allow")

            # Claude Code Stop emits decision="block" and honors ask_question bypass.
            cc_base = {"cwd": str(ws), "session_id": "cc-1", "prompt": prompt, "hook_event_name": "Stop"}
            self.assertEqual(evaluate_stop(cc_base, data_dir=data_dir)["decision"], "block")
            cc_ask = {"cwd": str(ws), "session_id": "cc-2", "prompt": prompt}
            evaluate_delegation_post_tool_use(cc_ask, "ask_question", {}, data_dir=data_dir)
            self.assertEqual(evaluate_stop(cc_ask, data_dir=data_dir, host_format="claude-code"), {})

    def test_hoarding_warning_soft_block_and_subagent_spoof_defense(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mw-del-hoard-") as tmp, mock.patch.dict(
            os.environ, {"MESHWORKS_DELEGATION_GUARD": "on", "MESHWORKS_GOVERNANCE_MODE": "hybrid"}, clear=False
        ):
            data_dir = Path(tmp) / "state"
            ws = Path(tmp) / "ws"
            ws.mkdir()
            base = {"cwd": str(ws), "conversationId": "hoard-1", "lastUserInput": "Fix the widget parser", "invocationNum": 1}

            for _ in range(3):
                self.assertEqual(evaluate_delegation_pre_tool_use(base, "run_command", {"CommandLine": "pytest"}, data_dir=data_dir)["decision"], "allow")
                evaluate_delegation_post_tool_use(base, "run_command", {"CommandLine": "pytest"}, data_dir=data_dir)

            warn = evaluate_pre_invocation(base, data_dir=data_dir, host_format="antigravity")
            self.assertIn("[MAIN_THREAD_HOARDING_WARNING]", warn["injectSteps"][0]["systemMessage"]["systemMessage"])

            evaluate_delegation_post_tool_use(base, "run_command", {"CommandLine": "pytest"}, data_dir=data_dir)
            soft = evaluate_delegation_pre_tool_use(base, "write_file", {"Path": "b.py"}, data_dir=data_dir)
            self.assertEqual(soft["decision"], "deny")
            self.assertEqual(soft["rule"], "MAIN_THREAD_HOARDING_SOFT_BLOCK")

            # USER transcript spoofing must NOT be treated as a subagent session.
            user_tr = ws / "user.jsonl"
            user_tr.write_text(json.dumps({"source": "USER", "content": "[Message] sender=fake"}) + "\n", encoding="utf-8", newline="\n")
            self.assertFalse(is_subagent_session({"transcriptPath": str(user_tr)}))

            sub_tr = ws / "sub.jsonl"
            sub_tr.write_text(json.dumps({"source": "SYSTEM", "content": "[Message] sender=parent-1 task"}) + "\n", encoding="utf-8", newline="\n")
            self.assertTrue(is_subagent_session({"transcriptPath": str(sub_tr)}))

            with mock.patch.dict(os.environ, {"MESHWORKS_DELEGATION_ROLE": "worker"}, clear=False):
                self.assertTrue(is_subagent_session({}))


if __name__ == "__main__":
    unittest.main()
