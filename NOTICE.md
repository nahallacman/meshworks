# NOTICE — Meshworks AI / Agent Execution Plane

Copyright 2026 Meshworks Authors and Contributors.
Licensed under the Apache License, Version 2.0 (the "License").

See [LICENSE](LICENSE) for the complete terms. This notice is informational and
does not modify the License, including the exceptions stated in Sections 7 and 8.

## 1. Public Open-Source Release & No-Warranty Disclaimer ("AS IS" — Apache 2.0 Sections 7 & 8)
This software is published under the single **Apache License, Version 2.0** and is provided on an **"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND**, either express or implied, including without limitation any warranties or conditions of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A PARTICULAR PURPOSE (Section 7), and with full Limitation of Liability (Section 8).

## 2. Commercial Distribution, SaaS & Enterprise Usage Rights (Apache 2.0 Sections 2, 4 & 9)
Under the Apache License 2.0 (and as original copyright holder), you are free to reproduce, prepare derivative works of, and distribute copies or commercial editions of this software, deploy it internally across enterprise organizations, offer hosted SaaS editions, or sell paid support/warranty agreements under Section 9. Section 6 also reserves all trademark and brand rights in the project name.

## 3. Architectural Scope of This Release
This repository distributes the pure-stdlib **Meshworks AI / Agent Execution Plane** (`meshworks`):
- **Pre-Dumped Hydrogen Cast Harness (`meshworks.cast_harness`):** Executes `cast_hydrogen_task()` against standalone `bundle-manifest.json` and `<=400`-token `context_anchor.json` packs with zero runtime Central Brain queries.
- **Multi-Provider Failover & MLS Airlock (`meshworks.cast_models`):** Routes across local (`ollama`, `openai_compatible`), cloud (`gemini`), and deterministic (`zero_token_cutoff`) tiers with Bell-LaPadula clearance clamping and IMDS/SSRF guards.
- **Bounded Playbook Triage, Golf Scoring & KG Slicing:** `meshworks.triage`, `meshworks.agent_workflow`, `meshworks.golf_score`, and `meshworks.company_knowledge_graph`.
