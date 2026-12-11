<!-- SPDX-License-Identifier: Apache-2.0 -->
# Changelog

All notable changes to **Meshworks** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [2.0.0] - 2026-12-10

### Added
- **Single-Root `src/meshworks/` Package (`dependencies = []`)**: Decomposed the execution plane into 24 bounded pure-stdlib Python `>=3.11` modules (`<= 600` LOC each, 100% Apache-2.0 SPDX).
- **Reusable Air-Gap Verification Toolkit (`meshworks.airgap`)**: Exported `enforce_airgap_socket_trap()`, `scan_static_ui_bundle_for_external_urls()`, and dependency lockfile validation for direct use by downstream projects.
- **OOP Provider & Platform Adapters (`meshworks.providers`, `meshworks.platform`)**: Added pluggable provider adapters (`OllamaAdapter`, `OpenAICompatibleAdapter`, `GeminiAdapter`, `DeterministicCutoffAdapter`) and a single `PlatformAdapter` OS boundary.
- **Cost Selector, Preflight & Constrained-Agent Evaluator**: Added multi-tier cost/zone selection (`meshworks.cost_selector`), sub-second DNS/TCP preflight deflection (`meshworks.preflight`), wire-isolated loopback HTTP evaluation (`meshworks.eval_harness`), and 6-gate empirical archetype training (`meshworks.trainer`).

### Security
- Enforced fail-closed Bell-LaPadula MLS external-cloud clamping (`MLS_EXTERNAL_CLOUD_CLAMP_RANK = 20`), symlink-safe bundle containment, SSRF/IMDS/redirect guards, and RFC-3986 URL credential scanning (`scripts/check_git_url_credentials.py`).
