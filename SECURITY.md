<!-- SPDX-License-Identifier: Apache-2.0 -->
# Security Policy

## Supported Versions

| Version | Security Support | Notes |
| :--- | :--- | :--- |
| `2.1.x` | Supported | Active release series with escalation graph, SkillSpector gate, Omnibus primary data dir, and PyPI OIDC Trusted Publishing |
| `2.0.x` | Upgrade recommended | Upgrade to `2.1.x` for Wave 2–3 hardening and Omnibus runtime alignment |
| `< 2.0` | Unsupported | End of life |

## Reporting a Vulnerability

Please report security issues responsibly through a private GitHub Security Advisory at [https://github.com/nahallacman/meshworks/security/advisories/new](https://github.com/nahallacman/meshworks/security/advisories/new) rather than opening public unredacted issues with live credentials, internal topology, or exploit payloads.

## Security Architecture Highlights

- **Strict Target & Bundle Containment**: Cast targets must match `[A-Za-z0-9._:/@-]{1,128}` and all pre-dumped bundle reads verify resolved containment with symlink components rejected.
- **MLS External-Cloud Clamping**: Tasks or pre-dumped skill anchors at or above `MLS_EXTERNAL_CLOUD_CLAMP_RANK` automatically reject or downgrade external cloud endpoints unless explicitly configured as an accredited internal suffix.
- **SSRF, IMDS, Credential & Redirect Protections**: Blocks embedded URL credentials, link-local IMDS addresses (`169.254.0.0/16`, `fe80::/10`), HTTP 3xx redirects during cast POST execution, and raw API-key emission in diagnostics (`credential_provenance` uses short SHA-256 fingerprints).
