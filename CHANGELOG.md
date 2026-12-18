# Changelog

## 2.1.0 (2026-12-17)

### Features

* **cost:** port TASK-113 direct-cost breakeven and pointer handoff to v2.0.1 a280a74

<!-- SPDX-License-Identifier: Apache-2.0 -->


All notable changes to **Meshworks** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [2.0.1] - 2026-12-15

### Security
- **SSRF, Redirect & Air-Gap Hardening (`airgap.py`, `providers.py`, `preflight.py`, `eval_harness.py`, `security.py`)**: Enforced IPv4-mapped/SIIT/6to4/Teredo IP unwrapping, link-local/IMDS blocking, explicit HTTP `301`–`308` redirect refusal without credential forwarding, bounded response reads, and strict loopback-only socket trapping (`port > 0`).
- **MLS Dominance & Cloud-Clamp Enforcement (`cast.py`, `graph.py`, `graph_slicer.py`, `models.py`, `model_catalog.py`, `triage.py`, `workflow.py`)**: Hardened multi-carrier `(rank, compartments)` resolution (fail-closed on malformed/boolean/negative labels), strict cloud-clamp enforcement for `rank >= 20`, and non-bypassable compartment dominance across cast, triage, slicing, and workflow steps.
- **Bundle, Sandbox & Credential Guard Hardening (`bundle_loader.py`, `curriculum_sandbox.py`, `decision_tree.py`, `prompt_packer.py`, `trainer.py`, `scripts/check_git_url_credentials.py`)**: Added symlink/traversal containment on bundle & sandbox file access, input/size caps, ReDoS-safe pattern checks, and expanded RFC-3986 URL credential scanning.
- **Adversarial Regression Suites**: Added `tests/unit/test_security_audit_wave2.py` and `tests/unit/test_security_audit_wave3.py` covering every security invariant offline under the air-gap socket trap.

## [2.0.0] - 2026-12-10

### Added
- **Single-Root `src/meshworks/` Package (`dependencies = []`)**: Decomposed the execution plane into 24 bounded pure-stdlib Python `>=3.11` modules (`<= 600` LOC each, 100% Apache-2.0 SPDX).
- **Reusable Air-Gap Verification Toolkit (`meshworks.airgap`)**: Exported `enforce_airgap_socket_trap()`, `scan_static_ui_bundle_for_external_urls()`, and dependency lockfile validation for direct use by downstream projects.
- **OOP Provider & Platform Adapters (`meshworks.providers`, `meshworks.platform`)**: Added pluggable provider adapters (`OllamaAdapter`, `OpenAICompatibleAdapter`, `GeminiAdapter`, `DeterministicCutoffAdapter`) and a single `PlatformAdapter` OS boundary.
- **Cost Selector, Preflight & Constrained-Agent Evaluator**: Added multi-tier cost/zone selection (`meshworks.cost_selector`), sub-second DNS/TCP preflight deflection (`meshworks.preflight`), wire-isolated loopback HTTP evaluation (`meshworks.eval_harness`), and 6-gate empirical archetype training (`meshworks.trainer`).

### Security
- Enforced fail-closed Bell-LaPadula MLS external-cloud clamping (`MLS_EXTERNAL_CLOUD_CLAMP_RANK = 20`), symlink-safe bundle containment, SSRF/IMDS/redirect guards, and RFC-3986 URL credential scanning (`scripts/check_git_url_credentials.py`).
