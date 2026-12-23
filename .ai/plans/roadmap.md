<!-- SPDX-License-Identifier: Apache-2.0 -->
# Meshworks — Active Roadmap

## Stage 1 — Foundations & Clean-Break v2 Shipped
- [x] **Single-Root `src/meshworks/` v2.0.0 Architecture**: Modular `<450`-LOC stdlib decomposition, duplicate `bridge/` namespace deleted, OOP `PlatformAdapter` and `ProviderAdapter`, and clean `cast_task` / `micro_local` / cloud `hydrogen` taxonomy.
- [x] **Exportable Air-Gap Verification Toolkit (`meshworks.airgap`)**: Fail-closed socket trap, static UI external-URL/inline-script scanner, and lockfile telemetry/hash auditor.
- [x] **Multi-Provider Cascade, MLS Airlock & Network Preflight Hardening**: Unified SSRF/IMDS/DNS guards, single-DNS connect, and `zero_token_cutoff` resilience.
- [x] **Constrained-Agent Evaluator (`meshworks.eval_harness`)**: Packaged 17-scenario multi-domain HTTP evaluation harness across 4 local compute tiers (`pico_local`, `micro_local`, `small_local`, `moderate_local`).
- [x] **Repo-Native `.ai/` Design, Plans, Skills & CI Hygiene (`scripts/ci_verify.py`)**: Self-verifying lowercase `.ai/` compliance, LF/leak/RFC-3986 checks, and split `tests/unit/` + `tests/integration/` suites.

## Stage 2 — Queued & Experimental Work
- [x] **Bidirectional Fail-UP / Fail-CLOSED Escalation Graph (`meshworks.escalation_graph`)**: Pure-stdlib 7-node air-gap-first state machine walking local tiers upward before explicit cloud opt-in, failing closed to redacted human packets on air-gap/MLS/secret boundaries, and exporting Mermaid `stateDiagram-v2` + flight-recorder trace capsules.
- [ ] **Closed-Loop Agent Training Feedback into Brain KG**: Publish structured eval pass/failure telemetry (`workflow`, `eval_harness`) so Brain refines future skill/playbook selection.
- [x] **SkillSpector-Verified Cast Bundles**: Validate local-only NVIDIA SkillSpector verification receipts inside pre-dumped bundle manifests (fail-closed for external/third-party skills and strict mode, advisory defense-in-depth only alongside Bell-LaPadula MLS).
- [ ] **Multi-Node Worker Benchmark Expansion**: Extend constrained-agent evaluation with streaming latency budgets across distributed local GPU workers.
