<!-- SPDX-License-Identifier: Apache-2.0 -->
# Meshworks Agent Operating Rules

1. **Read Project Design & Roadmap First**: Check `.ai/design/architecture.md`, `.ai/plans/roadmap.md`, and `.ai/skills/` before editing cast harnesses, model routing, or preflight checks.
2. **Pure-Stdlib & Generic OPSEC**: Maintain `dependencies = []` in `pyproject.toml`. Never commit live Knowledge Graphs, private internal domains, private LAN IPs, or secrets in this repository.
3. **Verify Before Push**: Run `python scripts/ci_verify.py` and confirm zero CRLF endings, zero leak findings, `.ai/` hygiene pass, and 100% unit test pass.
4. **Commit & Git Policy**: Use lowercase Conventional Commits (`<=100` chars) and push review branches only to `gitlab`.
