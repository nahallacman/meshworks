<!-- SPDX-License-Identifier: Apache-2.0 -->
# Meshworks

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Dependencies](https://img.shields.io/badge/Runtime_Dependencies-Zero_(stdlib)-0F766E.svg)](pyproject.toml)
[![Air-Gapped](https://img.shields.io/badge/Verification-Air--Gapped_CI-15803D.svg)](scripts/ci_verify.py)

**Meshworks** (`v2.0.0`) is a zero-dependency Python standard-library library and CLI for **air-gapped agent execution, Bell-LaPadula Multi-Level Security (MLS) cloud clamping, bounded playbook triage, and constrained-agent evaluation**.

---

## Architecture

```mermaid
flowchart LR
  BUNDLE["Pre-Dumped Context Bundle<br/>(bundle-manifest + context_anchor)"] --> CAST["Cast Harness<br/>(meshworks.cast)"]
  CAST --> SEC["MLS & Air-Gap Guard<br/>(meshworks.security + meshworks.airgap)"]
  SEC --> COST["Cost & Zone Selector<br/>(meshworks.cost_selector)"]
  COST --> PROV["Provider Adapters<br/>Ollama • OpenAI-Compatible • Gemini • Cutoff"]
  SEC --> TRIAGE["Deterministic Triage & Preflight<br/>(meshworks.triage + meshworks.preflight)"]
  SEC --> EVAL["Wire-Isolated Eval & Trainer<br/>(meshworks.eval_harness + meshworks.trainer)"]
```

## Core Capabilities

- **Zero Runtime Dependencies (`dependencies = []`)**: Pure Python `>=3.11` under a single-root `src/meshworks/` package with every module strictly `<= 600` LOC.
- **Air-Gap Verification Toolkit (`meshworks.airgap`)**: Exportable socket-trapping context manager (`enforce_airgap_socket_trap()`), static UI external-URL scanner (`scan_static_ui_bundle_for_external_urls()`), and lockfile integrity validator consumed directly by downstream repos such as **OpsCryer**.
- **Bell-LaPadula MLS & SSRF Hardening (`meshworks.security`)**: Clamps tasks at or above `MLS_EXTERNAL_CLOUD_CLAMP_RANK = 20` away from external cloud providers, blocks link-local IMDS/private-range SSRF and HTTP 3xx redirects, enforces symlink-safe bundle containment, and redacts credentials with SHA-256 provenance fingerprints.
- **Multi-Provider Model Cascade (`meshworks.models`, `meshworks.providers`, `meshworks.cost_selector`)**: Routes tasks across pluggable cloud, on-prem, local, and deterministic `zero_token_cutoff` tiers with zone reachability checks.
- **Bounded Triage, Graph Slicing & Constrained-Agent Evaluation (`meshworks.triage`, `meshworks.graph`, `meshworks.eval_harness`, `meshworks.trainer`)**: Deterministic preflight deflection, operational golf scoring, and 6-gate empirical archetype training.

---

## Quickstart

```bash
# Install in editable mode (zero third-party runtime dependencies required)
pip install -e .

# Inspect configured cast tiers and discovered bundles
meshworks-cast --list-models
meshworks-cast --list

# Run a deterministic offline cast with zero external network calls
meshworks-cast --target deploy/web --service-cutoff --execute

# Run bounded playbook triage and workflow scoring
meshworks-triage --query "rollout stuck in ImagePullBackOff"
meshworks-workflow --task "deploy k8s rollout status" --output-text "Verified rollout succeeded."
```

## Verification

```bash
python scripts/ci_verify.py
```

`scripts/ci_verify.py` enforces LF line endings, RFC-3986 URL credential hygiene, tool-repo OPSEC checks, `<= 600` LOC module caps, SPDX headers, and air-gapped unit & integration test suites.

## Documentation & Governance

- [SECURITY.md](SECURITY.md) — Vulnerability reporting and security architecture
- [docs/SECURITY_GUARDRAILS.md](docs/SECURITY_GUARDRAILS.md) — Inverted Trust Pyramid, Bell-LaPadula, and Vault-ref guardrails
- [docs/ADR-001-fail-closed-guardrails.md](docs/ADR-001-fail-closed-guardrails.md) — Fail-closed guardrail ADR
- [CONTRIBUTING.md](CONTRIBUTING.md) — Contributor workflow and verification standards
- [CHANGELOG.md](CHANGELOG.md) — Release history

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
