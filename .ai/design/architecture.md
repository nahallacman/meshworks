<!-- SPDX-License-Identifier: Apache-2.0 -->
# Meshworks — Architecture & Design (v2)

## 1. Mission & 3-Tool Role
Meshworks (`v2.0.0`, single-root `src/meshworks/`) is the **Agent Execution & Training Plane** alongside **Central Brain** (Core Engine & State Plane) and **OpsCryer** (Visual & Gateway Plane):
- **Core Goal**: Put AI agents to work reliably on real engineering tasks, and continuously train/improve agents on future tasks by compounding shared knowledge inside Central Brain.
- **Zero External Runtime Dependencies (`dependencies = []`)**: Pure Python `>=3.11` stdlib package in `pyproject.toml`, ensuring air-gap portability across constrained worker nodes and DevContainers.

## 2. Modular Package Decomposition (`src/meshworks/`)
- **Foundations**: `platform.py` (centralized OOP `PlatformAdapter` with single `os.name` check), `airgap.py` (exportable socket trap, static UI URL/CDN/inline-script scanner, lockfile telemetry/hash auditor), and `security.py` (unified SSRF/IMDS/DNS guards, Bell-LaPadula MLS dominance, anti-oracle redaction, symlink-safe bundle containment, zero-knowledge `sha256:12` credential fingerprinting).
- **Providers & Model Routing**: `providers.py` (OOP `ProviderAdapter` hierarchy with `_NoRedirectHandler`, `ProxyHandler({})` loopback/clamped bypass, and 2 MiB response caps), `models.py` (tier catalog with `hydrogen` at cloud near-frontier rank 85, `small_local` default at rank 32, and `micro_local` at rank 20), and `cost_selector.py` (`boundary_reachable`, `compute_effective_request_cost`, `wilson_score_lower_bound`, `select_min_request_cost_model`, `build_npu_micro_task_bundle`).
- **Execution & Evaluation**: `decision_tree.py`, `prompt_packer.py` (budget-scaled `Observed ->` packing), `cast.py` (`cast_task`, `execute_cast`, `spin_off_tasks`, `meshworks-cast`), `preflight.py`, `triage.py`, `workflow.py`, `golf.py`, `graph.py`, `graph_slicer.py`, `archetype_priors.py`, `trainer.py` (6-Gate Sandbox + `require_empirical`), and `eval_harness.py` backed by `data/eval_scenarios.json`.

## 3. Fail-Closed Security Guardrails & ADRs
- **Inverted Trust Pyramid & Bell-LaPadula Boundaries**: Human governance and deterministic policy gates outrank Brain/OpsCryer orchestration and Meshworks execution, enforcing fail-closed clearance defaults, `MLS_EXTERNAL_CLOUD_CLAMP_RANK` airlocks, locked task scopes, and zero write-down into this OSS repository.
- **Vault-Ref-Only Secrets, Human-Only Security Prompts & Emergency Diversion AAR**: Credentials bind strictly via `credential_env`/Vault references (guarded by `.pre-commit-config.yaml`, `gitleaks`, and `scripts/check_git_url_credentials.py`), security prompts escalate exclusively to humans, and diversions require the 4-section AAR defined in [`.ai/design/security-guardrails.md`](security-guardrails.md) and [`docs/ADR-001-fail-closed-guardrails.md`](../../docs/ADR-001-fail-closed-guardrails.md).
