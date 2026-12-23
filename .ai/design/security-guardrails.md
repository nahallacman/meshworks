<!-- SPDX-License-Identifier: Apache-2.0 -->
# Meshworks Security Guardrails & Fail-Closed Integration (Brain <-> Meshworks <-> OpsCryer)

## 1. Inverted Trust Pyramid
1. **Human Operators**: Exclusive authority over security prompts, credential rotation, clearance changes, and Emergency Diversion sign-off.
2. **Deterministic Policy & CI Gates**: `.pre-commit-config.yaml` (`gitleaks` + `scripts/check_git_url_credentials.py`), `scripts/ci_verify.py`, and `brain boundary-lint`.
3. **State & Gateway Planes**: Central Brain (authoritative KG, MLS labels, scope locks) and OpsCryer (sanitized operator gateway).
4. **Meshworks Execution Plane**: Pure-stdlib `cast_harness`, `decision_tree_router`, `cast_models`, and `network_preflight` defaulting to `zero_token_cutoff` on failure.
5. **External Endpoints & Unverified Bundles**: Zero implicit trust; no HTTP 3xx redirects, IMDS/SSRF blocked, and symlink/traversal containment enforced.

## 2. Bell-LaPadula (No Write-Down) Scope Boundaries
- **Dominance & Fail-Closed Default**: `viewer_rank >= target_rank` and `target_compartments.issubset(viewer_compartments)` in `cast_hydrogen_task` and `_dominates_classification`; missing clearances default to public `(0, ())`.
- **External Cloud Clamp**: `MLS_EXTERNAL_CLOUD_CLAMP_RANK` (`20`) blocks external cloud routing for restricted tasks, allowing only verified private/loopback endpoints or `zero_token_cutoff`.
- **No Write-Down Across Planes**: Brain knowledge graphs (`curated-graph.json`, `knowledge-graph.json`) and private infrastructure identifiers never write down into `meshworks` (`.ai/project.json` `rank: 0`). Pruned branches omit node IDs and labels (`mls_pruned`).
- **Locked Task Scopes**: Subagent and cast runs operate strictly inside their declared path scope.

## 3. Vault-Ref-Only Secret Policy & Human-Only Security Prompts
- **Vault-Ref-Only**: Bind credentials strictly via `credential_env` or external Vault refs resolved at runtime; diagnostics emit only short SHA-256 `credential_provenance` hashes.
- **RFC-3986 Git-URL Guard**: `scripts/check_git_url_credentials.py` rejects `<scheme>://<userinfo>@<host>` credentials in non-SSH URLs and passwords in `ssh://` URLs with `[REDACTED]` output.
- **Human-Only Security Prompts**: Agents must never auto-approve or ask an LLM to bypass MLS gates, scope locks, credential rotation, or verification hooks.

## 4. Emergency Diversion 4-Section AAR Protocol
On any security diversion (`zero_token_cutoff` containment + worktree/branch isolation), record a sanitized 4-section After-Action Review (AAR):
1. **Incident Summary & Trigger**
2. **Root Cause & Trust Boundary Analysis**
3. **Blast Radius & Exposure Assessment**
4. **Corrective Guardrails & Verification** (verified via `unittest`, `scripts/ci_verify.py`, and `brain boundary-lint`).

See [docs/SECURITY_GUARDRAILS.md](../../docs/SECURITY_GUARDRAILS.md) and [docs/ADR-001-fail-closed-guardrails.md](../../docs/ADR-001-fail-closed-guardrails.md).
