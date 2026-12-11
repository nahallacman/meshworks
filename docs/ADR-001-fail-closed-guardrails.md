<!-- SPDX-License-Identifier: Apache-2.0 -->
# ADR-001: Fail-Closed OSS Guardrails for Meshworks, Brain, and OpsCryer

- **Status**: Accepted
- **Scope**: `meshworks` execution plane and its interfaces with **Central Brain** (state/KG plane) and **OpsCryer** (visual/gateway plane)

## Context

Meshworks runs as a zero-dependency (`dependencies = []`) Python `>=3.11` execution plane distributed as a 100% OSS-clean repository. Because Meshworks executes autonomous and constrained-budget agent casts against local and cloud model endpoints while consuming pre-dumped context packs compiled by Central Brain and surfaced through OpsCryer, any weak default or secret/topology bleed poses a direct security risk.

## Decisions (Fail-Closed by Default)

1. **Inverted Trust Pyramid**:
   - Human operators sit at the apex of authority; deterministic static/CI gates (`scripts/ci_verify.py`, `.pre-commit-config.yaml`, `brain boundary-lint`) sit above state/gateway orchestration (Brain, OpsCryer), which sits above bounded Meshworks execution (`cast_harness`, `cast_models`, `network_preflight`), with external endpoints and unverified bundles assigned zero implicit trust.
2. **Bell-LaPadula (No Write-Down) Scope Boundaries**:
   - Missing or malformed caller clearances default to public `(0, ())` and fail closed on dominance checks (`_dominates_classification`, `cast_hydrogen_task`).
   - Tasks or context packs at `rank >= MLS_EXTERNAL_CLOUD_CLAMP_RANK` (`20`) are clamped off external cloud providers and restricted to verified private/loopback endpoints or `zero_token_cutoff`.
   - Higher-rank Brain knowledge graphs and private topology never write down into the public `meshworks` repository (`rank: 0` in `.ai/project.json`).
   - Restricted candidates are redacted without leaking node IDs or labels, and task execution envelopes enforce locked path scopes.
3. **Vault-Ref-Only Secret Policy & Pre-Commit URL Guard**:
   - Credentials are referenced solely via `credential_env` / external Vault references resolved at the execution boundary and logged only as short SHA-256 fingerprints (`credential_provenance`).
   - `.pre-commit-config.yaml` enforces `gitleaks` plus a pure-Python RFC-3986 git-URL credential guard (`scripts/check_git_url_credentials.py`) that rejects `userinfo@` in HTTP(S)/git URLs and password-bearing `ssh://` URLs without echoing raw secrets.
4. **Human-Only Security Prompts**:
   - Credential rotation, clearance elevation, scope-lock overrides, hook/verification bypasses, and clamped cloud-egress approvals never auto-resolve via LLM prompts; Meshworks fails closed and escalates to a human operator.
5. **Emergency Diversion 4-Section AAR Protocol**:
   - Security diversions enforce immediate `zero_token_cutoff` containment and require a sanitized 4-section After-Action Review (AAR) (*Incident Summary & Trigger*, *Root Cause & Trust Boundary Analysis*, *Blast Radius & Exposure Assessment*, *Corrective Guardrails & Verification*) before resuming normal runs.

## Consequences

- Zero external Python dependencies are added (`pyproject.toml` remains `dependencies = []`).
- Every commit and CI run deterministically verifies LF line endings, zero repo-leak artifacts, `.ai/` hygiene, RFC-3986 URL credential safety, and full `unittest` compliance.
- See [SECURITY_GUARDRAILS.md](SECURITY_GUARDRAILS.md) for operational details.
