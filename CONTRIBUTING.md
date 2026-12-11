<!-- SPDX-License-Identifier: Apache-2.0 -->
# Contributing to Meshworks

Thank you for contributing to **Meshworks**!

## Engineering Standards

1. **Zero Runtime Dependencies:** Core modules under `src/meshworks/` must remain pure Python `>=3.11` standard library (`dependencies = []`).
2. **Module Boundaries (`<= 600` LOC):** Every module under `src/meshworks/` must stay `<= 600` LOC and include `# SPDX-License-Identifier: Apache-2.0` in the first two lines.
3. **Single OS Adapter Boundary:** Keep platform checks isolated inside `src/meshworks/platform.py`.
4. **Line Endings, Commits & OPSEC:** Preserve `LF` (`\n`) line endings, use lowercase Conventional Commits (`<= 100` chars), and never commit private hostnames, LAN IPs, or raw credentials.

## Verification

```bash
python scripts/ci_verify.py
```
