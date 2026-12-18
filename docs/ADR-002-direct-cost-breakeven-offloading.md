<!-- SPDX-License-Identifier: Apache-2.0 -->
# ADR-002: Direct-Cost Breakeven & Zero-Spike Offloading Architecture

- **Status**: Accepted
- **Scope**: `meshworks.cost_breakeven`, `meshworks.pointer_handoff`, offload routing between a cached primary session and worker tiers (`on_prem_openai`, `local_npu`, `flash`, `flash_lite`, `system1_zero_llm`)

---

## 1. Context

`meshworks.cost_selector` models per-request billing units and anti-chatter turn break-even for bounded casts. However, orchestrating work between a warm frontier primary session (operating with ~87% prompt-cache hit rates) and offloaded worker subgraphs requires **direct token-cost modeling** in USD per 1M tokens.

Without an explicit breakeven gate and a compact handoff contract, offloading fails in two opposite ways:
1. **Negative-ROI Offloading (Chatter Loss)**: Sending a small task (e.g., 200–1,000 tokens) to an uncached cloud worker (`0%` cache hit rate) costs more in worker uncached tokens plus primary dispatch/re-ingestion tokens than keeping the work inside the primary session's warm ~87% cached prompt window.
2. **Return-by-Value Token Spikes & 200K Cliff Crossing**: Returning raw logs, diffs, or full file payloads inline into the primary session bills those tokens uncached on arrival, carries them across subsequent turns, and can push the primary prompt window across the **200,000-token 2x pricing cliff** — doubling the input rate on the *entire* existing primary context across all remaining turns.

---

## 2. Direct Token Pricing Tiers & Cache-Hit Economics

Representative direct token schedules encoded in `meshworks.cost_breakeven.DIRECT_COST_TIERS` (USD per 1M tokens):

| Tier ID | Provider / Role | Uncached Input (`<=200K`) | Cached Read (`<=200K`) | Output (`<=200K`) | `>200K` Cliff Multipliers |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `hydrogen` | Cloud near-frontier (primary session) | `$1.25` | `$0.125` (90% off) | `$10.00` | `2.0x` input/cached (`$2.50`/`$0.25`), `1.5x` output (`$15.00`) |
| `carbon_high` | Cloud frontier (high tier) | `$3.00` | `$0.30` (90% off) | `$15.00` | `2.0x` input/cached (`$6.00`/`$0.60`), `1.5x` output (`$22.50`) |
| `flash` | Cloud worker tier | `$0.30` | `$0.03` (90% off) | `$2.50` | `1.0x` (flat across context) |
| `flash_lite` | Light cloud worker tier | `$0.10` | `$0.01` (90% off) | `$0.40` | `1.0x` (flat across context) |
| `on_prem_openai` | On-prem GPU server (`on_prem_free`) | `$0.00` | `$0.00` | `$0.00` | `N/A` (zero marginal token cost) |
| `local_npu` | Loopback NPU (`on_prem_free`) | `$0.00` | `$0.00` | `$0.00` | `N/A` (zero marginal token cost) |
| `system1_zero_llm` | Deterministic harness (`zero_llm`) | `$0.00` | `$0.00` | `$0.00` | `N/A` (zero LLM tokens) |

### 2.1 Blended Input Rate at ~87% Primary Prompt-Cache Hit Rate

With prompt-cache read pricing at `10%` of uncached input (`P_cache = 0.10 * P_in`) and a warm primary cache hit rate `h = 0.87`:

```text
P_blended(h = 0.87) = (1 - 0.87) * P_in + 0.87 * (0.10 * P_in) = 0.217 * P_in
```

- On `hydrogen` (`<=200K`): blended input drops from **`$1.25 / 1M`** uncached to **`$0.27125 / 1M`** (a **78.3% input reduction**).
- On `carbon_high` (`<=200K`): blended input drops from **`$3.00 / 1M`** to **`$0.651 / 1M`**.
- Conversely, **output tokens remain full-price** (`$10.00`–`$15.00 / 1M`), and newly ingested uncached context pays full `P_in` on Turn 0 before entering the prompt cache for subsequent turns.

### 2.2 The 200K (`200,000`-Token) 2x Pricing Cliff

On `hydrogen` and `carbon_high`, crossing `context_tokens > 200_000` applies the cliff multiplier (`2.0x` input and cached reads, `1.5x` output) to the **entire** request prompt:
- `200,000` tokens stays on the `1x` schedule (`$1.25` uncached / `$0.125` cached on `hydrogen`).
- `200,001` tokens triggers the `2x` cliff (`$2.50` uncached / `$0.25` cached, `$0.5425 / 1M` at 87% cache hit).
- Crucially, if the primary session sits at `185,000` tokens with `4` remaining turns and ingests `25,000` raw tokens inline (`210,000 > 200,000`), **all `185,000` base context tokens** suffer the `2x` surcharge across all `1 + 4 = 5` turns (`base_crossed_cliff = True`).

---

## 3. Quantitative Offload Breakeven Policy

`meshworks.cost_breakeven.evaluate_offload_breakeven` compares the exact incremental USD delta of inline primary execution against offloaded worker execution + compact pointer handoff:

1. **Inline Primary Incremental Delta (`C_inline`)**:
   - Turn 0 uncached ingestion of `raw_payload_tokens` + `inline_output_tokens`, plus `remaining_primary_turns` cached reads of `raw_payload_tokens`, plus any `200K` cliff spillover onto `primary_context_tokens`.
2. **Offload Total Delta (`C_offload = C_worker + C_primary_handoff`)**:
   - `C_worker`: `worker_turns` executions on `worker_tier` (`$0.00` for `on_prem_openai` / `local_npu` / `system1_zero_llm`; full uncached/cached input + output cost for cloud workers like `flash`).
   - `C_primary_handoff`: primary output cost for `dispatch_output_tokens` + primary ingestion/carry cost for `handoff_return_tokens` (bounded by the pointer contract).
3. **Breakeven Rules**:
   - **Rule A (On-Prem Zero-Cost First)**: When `on_prem_openai` or `local_npu` is reachable and meets reliability/MLS gates, `C_worker = $0.00`. Offloading breaks even as soon as `C_inline > C_primary_handoff` (typically `breakeven_payload_tokens` in the hundreds of tokens for multi-turn sessions, or immediately if avoiding the 200K cliff).
   - **Rule B (Cloud Worker Anti-Chatter Gate)**: When offloading to a metered cloud worker (`flash` / `flash_lite`), offloading is approved **only** if `C_inline - C_offload > min_savings_usd` **and** `worker_turns <= max_worker_turns_breakeven`. Small tasks (`<= breakeven_payload_tokens`) or chatty uncached loops stay inline.
   - **Rule C (200K Cliff Avoidance)**: Any payload that causes `primary_context_tokens + raw_payload_tokens > 200_000` must be offloaded (or sliced via `meshworks.graph_slicer`) using a compact pointer handoff so the primary window stays `<= 200_000`.

---

## 4. Return-by-Pointer Compact Handoff Contract (`Zero-Spike Rule`)

To guarantee that moving context between a primary orchestrator and offloaded workers **never spikes primary prompt tokens**, all worker-to-primary returns must conform to `2.0-meshworks-pointer-handoff` (`meshworks.pointer_handoff.validate_pointer_handoff` / `build_pointer_handoff`):

1. **Out-of-Band Artifact Reference (`pointer_uri`)**: Full logs, diffs, traces, and intermediate state remain out-of-band behind a safe `pointer_uri` (`artifact://`, `file://`, `https://`, `gs://`, `s3://`, or repo-relative path). Inline `data:` URIs, path traversal (`..`), blocked SSRF/IMDS hosts, and embedded RFC-3986 `userinfo@` credentials are rejected.
2. **Strict Summary Token Ceiling (`<= 400` tokens)**: Returned `summary` text is capped at `DEFAULT_MAX_POINTER_SUMMARY_TOKENS = 400` (matching Meshworks' `<= 400`-token context-anchor discipline). Effective token count uses `max(estimate_handoff_tokens(summary), summary_tokens)` so under-reporting fails closed.
3. **No Inline Blob Smuggling**: Payloads containing raw/inline dump fields (`inline_payload`, `raw_payload`, `raw_content`, `full_text`, `raw_logs`) are rejected unconditionally.
4. **Compaction Invariant**: Whenever `offloaded_tokens > max_summary_tokens`, `effective_summary_tokens` must be strictly less than `offloaded_tokens`.
5. **200K Cliff Headroom Guard**: If `primary_context_tokens <= 200_000` and `primary_context_tokens + effective_summary_tokens > 200_000`, the handoff is rejected (`cliff_crossing_blocked`) so the return summary itself never trips the 2x cliff.

---

## 5. Consequences & Verification

- **Zero External Dependencies**: `meshworks.cost_breakeven` and `meshworks.pointer_handoff` use Python `>=3.11` stdlib only (`pyproject.toml` remains `dependencies = []`).
- **Security & OPSEC Alignment**: Enforces ADR-001 fail-closed defaults, RFC-3986 credential-free pointer URIs, SSRF/IMDS host blocking, and zero internal/leak markers.
- **Deterministic Verification**: Covered by `tests/unit/test_cost_breakeven.py` and `scripts/ci_verify.py`.
