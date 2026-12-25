<!-- SPDX-License-Identifier: Apache-2.0 -->
# Meshworks

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Dependencies](https://img.shields.io/badge/Runtime_Dependencies-Zero_(stdlib)-0F766E.svg)](pyproject.toml)
[![Air-Gapped](https://img.shields.io/badge/Verification-Air--Gapped_CI-15803D.svg)](scripts/ci_verify.py)

**Meshworks** (`v2.2.0`) is a zero-dependency Python standard-library library and CLI for **air-gapped agent execution, multi-level security (MLS) cloud clamping, bounded playbook triage, and constrained-agent evaluation**.

---

## Architecture

```mermaid
flowchart LR
  BUNDLE["Pre-Dumped Context Bundle<br/>(bundle-manifest + context_anchor)"] --> CAST["Cast Harness<br/>(meshworks.cast)"]
  CAST --> SEC["MLS & Air-Gap Guard<br/>(meshworks.security + meshworks.airgap)"]
  SEC --> CASCADE["Decision Cascade & Local Router<br/>(meshworks.decision_cascade + meshworks.local_action_router)"]
  CASCADE --> COST["Cost & Zone Selector<br/>(meshworks.cost_selector)"]
  COST --> PROV["Provider Adapters<br/>Ollama • OpenAI-Compatible • Gemini • Cutoff"]
  SEC --> TRIAGE["Deterministic Triage & Escalation<br/>(meshworks.triage + meshworks.escalation_graph)"]
  SEC --> EVAL["Wire-Isolated Eval & Trainer<br/>(meshworks.eval_harness + meshworks.trainer)"]
```

## Core Capabilities

- **Zero Runtime Dependencies (`dependencies = []`)**: Pure Python `>=3.11` standard library under `src/meshworks/` with every module `<= 600` LOC.
- **Air-Gap Verification Toolkit (`meshworks.airgap`)**: Outbound socket trap (`enforce_airgap_socket_trap()`), static UI external-URL scanner (`scan_static_ui_bundle_for_external_urls()`), and dependency lockfile validator used across companion packages such as **OpsCryer**.
- **MLS Cloud Clamping, SSRF & Skill Bundle Guards (`meshworks.security`, `meshworks.skillspector_gate`)**: Clamps sensitive tasks (`MLS_EXTERNAL_CLOUD_CLAMP_RANK = 20`) away from external cloud providers, blocks link-local IMDS/private-range SSRF and HTTP 3xx redirects, enforces symlink-safe bundle containment, verifies signed local skill bundle receipts, and redacts credentials with SHA-256 fingerprints.
- **Tiered Decision Cascade & Multi-Provider Routing (`meshworks.decision_cascade`, `meshworks.local_action_router`, `meshworks.providers`, `meshworks.cost_selector`)**: Resolves routine tasks deterministically offline or via loopback local models before routing across cloud, on-prem, or deterministic `zero_token_cutoff` fallback tiers.
- **Bounded Triage, Escalation Graph & Evaluation (`meshworks.triage`, `meshworks.escalation_graph`, `meshworks.graph`, `meshworks.eval_harness`, `meshworks.trainer`)**: Deterministic preflight checks, fail-up escalation traces, workflow scoring, and wire-isolated model evaluation.

---

## Quickstart

Install from PyPI (zero third-party runtime dependencies):

```bash
pip install meshworks
```

Meshworks exposes four console scripts (there is no bare `meshworks` command):

- `meshworks-cast` — Configurable offline / multi-provider cast harness (`meshworks-cast --help`)
- `meshworks-triage` — Deterministic incident triage & playbook router
- `meshworks-workflow` — End-to-end workflow execution & groundedness scoring
- `meshworks-graph` — Knowledge graph slicing and manifest inspection

Run the CLI tools offline:

```bash
# Inspect configured model profiles and discovered bundles
meshworks-cast --list-models
meshworks-cast --list

# Run an offline cast with zero external network calls
meshworks-cast --target deploy/web --service-cutoff --execute

# Run bounded triage and workflow scoring
meshworks-triage --query "rollout stuck in ImagePullBackOff"
meshworks-workflow --task "deploy k8s rollout status" --output-text "Verified rollout succeeded."
```

## Development & Verification

For local development from source:

```bash
git clone https://github.com/nahallacman/meshworks.git
cd meshworks
pip install -e .
python scripts/ci_verify.py
```

`scripts/ci_verify.py` enforces LF line endings, RFC-3986 URL credential hygiene, OPSEC checks, `<= 600` LOC module caps, SPDX headers, and air-gapped unit & integration test suites.

## Documentation & Governance

- [SECURITY.md](SECURITY.md) — Vulnerability reporting and security architecture
- [docs/SECURITY_GUARDRAILS.md](docs/SECURITY_GUARDRAILS.md) — Trust hierarchy, Bell-LaPadula clamping, and secret-ref guardrails
- [docs/ADR-001-fail-closed-guardrails.md](docs/ADR-001-fail-closed-guardrails.md) — Fail-closed guardrail ADR
- [CONTRIBUTING.md](CONTRIBUTING.md) — Contributor workflow and verification standards
- [CHANGELOG.md](CHANGELOG.md) — Release history

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
