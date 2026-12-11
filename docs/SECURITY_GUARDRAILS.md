<!-- SPDX-License-Identifier: Apache-2.0 -->
# Meshworks Security Guardrails & 3-Plane Integration

This document defines the fail-closed architectural guardrails governing **Meshworks** (Agent Execution & Training Plane) where it integrates with **Central Brain** (Core Engine & State Plane) and **OpsCryer** (Visual & Gateway Plane).

All rules below are designed to be **100% OSS-clean** and enforce zero-trust containment across local workstations, CI runners, and air-gapped worker nodes.

---

## 1. Inverted Trust Pyramid

Trust decreases strictly as data and control flow move outward from human governance toward autonomous execution and external endpoints:

```text
          [ Level 5: Human Operators & Maintainers ]  (Highest Authority)
         /  Explicit approval for security prompts,  \
        /   credential rotation, & Emergency Diversion\
       -------------------------------------------------
      [ Level 4: Deterministic Policy & CI Gates        ]
      | Central Brain boundary-lint, scripts/ci_verify, |
      | .pre-commit-config.yaml (gitleaks + RFC-3986)   |
      ---------------------------------------------------
     [ Level 3: State & Gateway Planes (Brain & OpsCryer) ]
     | Curated KG, MLS classification labels, locked task |
     | scopes, and sanitized operator telemetry           |
     ------------------------------------------------------
    [ Level 2: Meshworks Execution Plane                   ]
    | Pure-stdlib cast_harness, decision_tree_router,      |
    | cast_models, network_preflight, & zero_token_cutoff  |
    --------------------------------------------------------
   [ Level 1: External Models, Network & Untrusted Bundles  ]  (Zero Implicit Trust)
   | Clamped at MLS rank >= 20, no HTTP 3xx redirects,      |
   | SSRF/IMDS blocked, symlink/traversal containment       |
   ----------------------------------------------------------
```

- **Downward Authority, Upward Escalation**: Lower layers may never widen their own scope, weaken a higher layer's policy, or auto-approve security exceptions.
- **Deterministic Cutoff Over Speculation**: When an endpoint fails preflight, violates MLS clamping, or exhausts quota, `meshworks.cast_models` cascades down to `zero_token_cutoff` rather than routing sensitive payloads to untrusted endpoints.

---

## 2. Bell-LaPadula (No Write-Down) Scope Boundaries

Meshworks enforces Bell-LaPadula Mandatory Access Control (`no read-up`, `no write-down`) across runtime casts, knowledge graph slices, decision-tree routing, and repository boundaries:

1. **Dominance Lattice & Fail-Closed Default**:
   - `meshworks.decision_tree_router._dominates_classification` and `meshworks.cast_harness.cast_hydrogen_task` require `viewer_rank >= target_rank` and `target_compartments.issubset(viewer_compartments)`.
   - Unspecified or malformed caller clearances fail closed to public `(0, ())`; malformed compartment containers raise `ValueError`.
   - Pruned decision-tree candidates are redacted (`mls_pruned`) so restricted node identifiers and required labels never leak downward (`meshworks.constrained_agent_eval`, `meshworks.decision_tree_router`).
2. **External Cloud Airlock (`MLS_EXTERNAL_CLOUD_CLAMP_RANK = 20`)**:
   - Tasks or context packs at `rank >= 20` cannot route to external cloud providers (`is_external_cloud_provider` in `meshworks.cast_models`).
   - Clamped casts execute only against accredited private/loopback endpoints (`is_private_or_loopback_ip` verified via `meshworks.network_preflight`) or downgrade deterministically to `zero_token_cutoff`.
3. **Cross-Plane Repository Boundary (Brain -> Meshworks / OpsCryer)**:
   - Central Brain may hold higher-classification knowledge graphs and environment-specific state. That data must **never write down** into the OSS `meshworks` repository (`.ai/project.json` classification `rank: 0`).
   - `scripts/ci_verify.py` (`find_tool_repo_data_leaks`) rejects `curated-graph.json`, `knowledge-graph.json`, `*-graph*.json`, and internal domains anywhere outside synthetic tests.
4. **Locked Task Execution Scopes**:
   - Orchestrators (Central Brain / OpsCryer) assign each execution task a strict path-level scope lock. Edits outside the locked scope are rejected by reconciliation.

---

## 3. Vault-Ref-Only Secret Policy

- **No Raw Secrets at Rest or in Transit Logs**: Configuration files, `.ai/` context packs, pre-dumped bundles, docs, and tests must never contain raw API keys, tokens, passwords, or private keys.
- **Reference-Only Binding**: Model profiles reference secrets exclusively by environment variable name (`credential_env`, e.g., `GEMINI_API_KEY`, `OPENAI_API_KEY`) or external Vault secret references resolved only at the authorized execution boundary.
- **Diagnostic Fingerprinting**: `meshworks.cast_harness` records only short non-reversible SHA-256 fingerprints (`credential_provenance`) and blocks sending credentials over plaintext HTTP to non-loopback hosts.
- **Pre-Commit & CI Enforcement**:
  - `.pre-commit-config.yaml` runs `gitleaks` and the pure-Python RFC-3986 git-URL credential guard (`scripts/check_git_url_credentials.py`).
  - `scripts/check_git_url_credentials.py` parses URI authorities with `urllib.parse.urlsplit` and blocks embedded `<userinfo>@` credentials across HTTP(S), `git://`, `git+https://`, and password-bearing `ssh://` URLs while allowing passwordless `ssh://git@host/...` remotes and paths containing `@`. Any violation is reported with `[REDACTED]` userinfo so raw credentials are never echoed.

---

## 4. Human-Only Security Prompts

Autonomous agents, cast harnesses, and OpsCryer gateways must **never** auto-approve or prompt an LLM to resolve security-critical control decisions. The following actions require explicit human operator intervention:

- Revoking, rotating, or minting Vault / API credentials.
- Granting, elevating, or modifying MLS clearance ranks or compartment memberships.
- Widening a locked task scope boundary or overriding a failed reconciliation check.
- Disabling or bypassing pre-commit hooks, `scripts/ci_verify.py`, SSRF/IMDS blocks, or `brain boundary-lint`.
- Authorizing external cloud egress for workloads classified at or above `MLS_EXTERNAL_CLOUD_CLAMP_RANK`.

When any of these conditions triggers during an automated workflow, Meshworks fails closed (`PermissionError`, `ValueError`, or `zero_token_cutoff`) and surfaces a sanitized escalation prompt to the human operator via OpsCryer/Brain.

---

## 5. Emergency Diversion 4-Section AAR Protocol

When an active cast, agent run, or integration pipeline encounters a security boundary violation (e.g., suspected secret exposure, MLS airlock breach, SSRF/redirect probe, or scope-boundary escape), operators and orchestrators execute an **Emergency Diversion**:

1. **Immediate Fail-Closed Containment**: Halt outbound model calls (`zero_token_cutoff`), isolate the affected branch/worktree, and escalate any credential rotation to the human owner.
2. **Mandatory 4-Section After-Action Review (AAR)**: Before resuming normal execution, record a sanitized (zero-raw-secret) AAR containing all four sections:
   - **Section 1 — Incident Summary & Trigger**: UTC timestamp, target/task ID, diversion trigger, and immediate containment action executed.
   - **Section 2 — Root Cause & Trust Boundary Analysis**: Exact Inverted Trust Pyramid layer or Bell-LaPadula invariant that triggered or failed, and why existing controls allowed the condition.
   - **Section 3 — Blast Radius & Exposure Assessment**: Bounded inventory of affected files, branches, endpoints, and MLS ranks, confirming zero write-down or raw secret emission.
   - **Section 4 — Corrective Guardrails & Verification**: Deterministic guardrail, pre-commit rule, or regression test added, plus verified pass results for `python3 -m unittest discover -s tests -p "test_*.py" -v`, `python scripts/ci_verify.py`, and `brain boundary-lint`.
