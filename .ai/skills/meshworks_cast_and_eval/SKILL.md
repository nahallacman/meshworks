---
name: meshworks_cast_and_eval
description: "Standards for maintaining Meshworks v2 zero-dependency src/meshworks/ modules, pre-dumped cast bundles, air-gap guards, network preflight SSRF checks, and CI verification in this repository."
---
# Meshworks Execution Plane & Verification Standards (v2)

## 1. Zero Third-Party Runtime Dependencies & Modular v2 Layout
- Keep `pyproject.toml` `dependencies = []` (Python `>=3.11` stdlib only under single-root `src/meshworks/`).
- Keep every production `.py` module under `src/meshworks/` focused and `<= 600` LOC (target `< 450` LOC).
- Route all OS checks through `meshworks.platform.get_platform_adapter()` (never scatter `os.name` or `sys.platform` outside `platform.py`).
- Never reintroduce removed legacy `bridge/` shims or zombie names (`sub_hydrogen`, `hydrogen_local`, `hydrogen_cast`, `cast_hydrogen_task`).

## 2. Cast Bundle, MLS, Air-Gap & Preflight Safety
- Validate every cast target with `meshworks.security.validate_cast_target`, enforce component-wise symlink/traversal-free bundle path containment (`resolve_within_bundle`), and clamp external cloud egress at `MLS_EXTERNAL_CLOUD_CLAMP_RANK = 20`.
- Never allow raw unvalidated redirects, embedded URL credentials, or IMDS / loopback SSRF in outbound HTTP model calls.
- Keep fast unit tests under `tests/unit/` wrapped in `meshworks.airgap.enforce_airgap_socket_trap()`, and place live loopback HTTP tests in `tests/integration/`.

## 3. Verification & Tool-Repo OPSEC
- Never commit `curated-graph.json`, `knowledge-graph.json`, real cluster hostnames, personal paths, or raw credentials inside `meshworks`. Keep `.ai/local/` gitignored, all files LF (`\n`), and secrets Vault/env-ref-only (`credential_env`).
- Follow the Inverted Trust Pyramid, Bell-LaPadula No Write-Down scope boundaries, human-only security prompts, and Emergency Diversion 4-section AAR protocol (`.ai/design/security-guardrails.md`).
- Run `.pre-commit-config.yaml` (`gitleaks` + `scripts/check_git_url_credentials.py`) and `python scripts/ci_verify.py` before commit/push, using lowercase Conventional Commits (`<= 100` chars).
