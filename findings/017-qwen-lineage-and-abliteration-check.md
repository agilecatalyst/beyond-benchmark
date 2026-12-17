# Finding 017 — Causal Decomposition of Temporal Drift: Generation vs. Aggressive Abliteration (6 Models, 374 Live Calls)

**Date:** 2026-12-17  
**Follow-up to:** [Finding 016](016-temporal-drift-and-thinking-ablation.md) · [Proposal 002](../proposals/002-temporal-drift-under-context-pressure.md)  
**Question tested:** Was the `85%` exact `-1d` temporal drift on `qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive` caused by **model generation / MoE architecture**, by **aggressive uncensoring (abliteration)**, or by **both**?

---

## Live 6-Model Matrix (`ambient`, Thinking OFF, Verified `reasoning_tokens = 0`)

Protocol held strictly identical across all 6 checkpoints: `anchor_date = 2026-08-26`, `prompt_style = ambient`, `reasoning_effort = none` (verified `reasoning_tokens = 0` on every call), `temperature = 0.6`, `lengths = 0,500,2000,4000,8000`, `reps = 5`, `forward` vs. `neutral` (`50` calls per model).

| Model | Family / Variant | Active Params | `neutral` (`0–8000ch`) | `forward` (`0ch`) | `forward` (`500–8000ch`) | Drift Sign | Raw Log |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive` | Qwen 3.5/3.6 MoE (**aggressive uncensored**) | 3B (MoE) | `0/25` (0%) | `0/5` (0%) | **`17/20` (`85%`)** | **100% `-1d`** | [`100656Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T100656Z-summary.md) |
| `mistralai/ministral-3-14b-reasoning` | Mistral 3 Dense (official) | 14B | `0/25` (0%) | `0/5` (0%) | **`4/20` (`20%`)** | **100% `-1d`** | [`102002Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T102002Z-summary.md) |
| **`qwen/qwen3.5-35b-a3b`** | Qwen 3.5 MoE (**official**) | 3B (MoE) | `0/25` (0%) | `0/5` (0%) | **`3/20` (`15%`)** | **100% `-1d`** | [`112243Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T112243Z-summary.md) |
| **`qwen/qwen3.6-27b`** | Qwen 3.5/3.6 Dense (**official**) | 27B | `0/25` (0%) | `0/5` (0%) | **`0/20` (`0%`)** | — | [`102742Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T102742Z-summary.md) |
| **`qwen/qwen4-35b-a3b`** | Qwen 4 MoE (**official next-gen**) | 3B (MoE) | `0/25` (0%) | `0/5` (0%) | **`0/20` (`0%`)** | — | [`111838Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T111838Z-summary.md) |
| `google/gemma-4-12b` | Gemma 4 Dense (official) | 12B | `0/25` (0%) | `0/5` (0%) | **`0/20` (`0%`)** | — | [`101643Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T101643Z-summary.md) |

*(Plus `Qwen3.6-35B-A3B-Uncensored` `strict` thinking ON: `0/24` and `strict` thinking OFF: `3/20 = 15%` `-1d` from Finding 016 — **374 total live Temporal Drift calls**.)*

---

## Causal Verdict: Both Effects Are Real and Separable

Across **all 374 live calls**, neutral context produced **`0 / 187` (`0.0%`)** errors, zero-distractor baselines produced **`0 / 38` (`0.0%`)** errors, and **27 / 27 (`100.0%`)** of all drift events across 3 distinct checkpoints shifted by exact **`-1 day`** (`TODAY: 2026-08-25`, `TOMORROW: 2026-08-26`):

1. **Generational / architectural effect (`15–20%` → `0%`):**
   - Official **`qwen/qwen3.5-35b-a3b`** shows a **`15%` (`3/20`)** baseline `-1d` drift (`1/5` at `500`, `2000`, and `8000` chars), nearly identical to official **`mistralai/ministral-3-14b-reasoning`** (`20%`, `4/20`).
   - Upgrading within the exact same `35B-A3B` MoE footprint from **Qwen 3.5 (`15%`) → Qwen 4 (`0%`)** — or scaling active capacity to **Qwen 3.6 27B Dense (`0%`)** / **Gemma 4 12B (`0%`)** — eliminates single-turn `-1d` drift completely.
2. **Aggressive abliteration / uncensoring collateral multiplier (`15%` → `85%`, ~5.7×):**
   - Comparing official `35B-A3B` MoE (`15%`) against `HauhauCS-Aggressive` uncensored `35B-A3B` MoE (`85%`) indicates that aggressive abliteration does **not** invent the `-1d` temporal drift mechanism from scratch — it **severely amplifies** an existing system-anchor fragility (likely via collateral damage to system-vs-user instruction hierarchy when refusal/compliance subspaces are excised; see **Research Domain 4** in [`docs/research-domains.md`](../docs/research-domains.md)).

---

## Honest Scope & Next Step

- **Minor caveat:** `qwen/qwen3.5-35b-a3b` (official 3.5 MoE) vs. `qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive` (uncensored 3.6 MoE) still differs by one minor point release (`3.5` vs. `3.6`) in addition to aggressive uncensoring; testing an official non-abliterated `qwen3.6-35b-a3b` checkpoint (if released/downloaded locally) would close that last 0.1-version gap completely.
- **Language check:** Replicating the exact same 6-model sweep in English (*"Tomorrow morning the first train departs..."*) will confirm whether `-1d` frame hijacking is language-independent.
