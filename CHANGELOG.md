<!-- SPDX-License-Identifier: Apache-2.0 -->
# Changelog

All notable changes to **Meshworks** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [2.2.0] - 2026-12-25

### Added
- **Tiered Decision Cascade, Local Action Router & Delegation Guard:** Added pure-stdlib `meshworks.decision_cascade`, `meshworks.local_action_router`, `meshworks.local_action_executors`, `meshworks.delegation_guard`, `meshworks.delegation_policy`, `meshworks.task_cast`, `meshworks.nl_lexicon`, `meshworks.npu_probe`, and `meshworks.path_guards` (zero runtime dependencies).

### Changed
- **PyPI-First Onboarding & CLI Polish:** Updated `README.md` to PyPI-first installation, aligned `meshworks.triage` hints to `omnibus` CLI commands, added zero-arg help output on `meshworks-cast`, and isolated `~/.omnibus` in unit tests.

## [2.1.0] - 2026-12-22

### Added
- **Fail-Up Escalation Graph & Guards (`meshworks.escalation_graph`, `meshworks.escalation_guards`):** Pure-stdlib deterministic escalation DAG with air-gap and OpsCryer trace exports.
- **Local-Only SkillSpector Bundle Receipt Gate (`meshworks.skillspector_gate`):** Validates signed/receipted local skill bundles before execution without outbound calls.
- **Automated Release & PyPI Trusted Publishing:** Added `.release-it.json`, `scripts/sync_release_version.py`, `packaging/build-constraints.txt`, and `.github/workflows/publish-pypi.yml` (OIDC Trusted Publishing with PEP 740 attestations and CycloneDX SBOM).

### Changed
- **Omnibus Primary Data Dir & `brain_engine` Removal:** Promoted `resolve_external_omnibus_data_dir` (`OMNIBUS_DATA_DIR`, `OMNIBUS_HOME`, `~/.omnibus`) as primary with backwards-compatible `resolve_external_brain_data_dir` / `BRAIN_*` fallbacks and removed legacy `brain_engine` fallback imports from `meshworks.graph`.

## [2.0.1] - 2026-12-15

### Security
- **Waves 2–3 Hardening:** Hardened SSRF/IMDS/redirect guards, IPv4-mapped/octal/decimal host rejection, Bell-LaPadula MLS slicing/triage clamping, DNS pinning, CRLF header rejection, trainer zone checks, and RFC-3986 URL credential scanning.

## [2.0.0] - 2026-12-10

### Added
- **Single-Root `src/meshworks/` Package (`dependencies = []`)**: Decomposed the execution plane into 24 bounded pure-stdlib Python `>=3.11` modules (`<= 600` LOC each, 100% Apache-2.0 SPDX).
- **Reusable Air-Gap Verification Toolkit (`meshworks.airgap`)**: Exported `enforce_airgap_socket_trap()`, `scan_static_ui_bundle_for_external_urls()`, and dependency lockfile validation for direct use by downstream projects.
- **OOP Provider & Platform Adapters (`meshworks.providers`, `meshworks.platform`)**: Added pluggable provider adapters (`OllamaAdapter`, `OpenAICompatibleAdapter`, `GeminiAdapter`, `DeterministicCutoffAdapter`) and a single `PlatformAdapter` OS boundary.
- **Cost Selector, Preflight & Constrained-Agent Evaluator**: Added multi-tier cost/zone selection (`meshworks.cost_selector`), sub-second DNS/TCP preflight deflection (`meshworks.preflight`), wire-isolated loopback HTTP evaluation (`meshworks.eval_harness`), and 6-gate empirical archetype training (`meshworks.trainer`).

### Security
- Enforced fail-closed Bell-LaPadula MLS external-cloud clamping (`MLS_EXTERNAL_CLOUD_CLAMP_RANK = 20`), symlink-safe bundle containment, SSRF/IMDS/redirect guards, and RFC-3986 URL credential scanning (`scripts/check_git_url_credentials.py`).
