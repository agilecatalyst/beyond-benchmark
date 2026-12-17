# Finding 017 — Qwen Lineage Check (`Qwen 3.6 27B` & `Qwen 4 35B-A3B`) on Temporal Drift

**Date:** 2026-12-17  
**Follow-up to:** [Finding 016](016-temporal-drift-and-thinking-ablation.md) · [Proposal 002](../proposals/002-temporal-drift-under-context-pressure.md)  
**Question tested:** Was the `85%` exact `-1d` temporal drift observed on `qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive` (Finding 016) inherent to the Qwen 3.6 / MoE `35B-A3B` family, or does it disappear in **official dense `qwen/qwen3.6-27b`** and **next-generation official `qwen/qwen4-35b-a3b`**?

---

## Live Results (Exact Same Protocol: `ambient`, Thinking OFF, `reasoning_tokens = 0`)

Protocol held strictly identical to Finding 016: `anchor_date = 2026-08-26`, `prompt_style = ambient`, `reasoning_effort = none` (verified `reasoning_tokens = 0` on every call), `temperature = 0.6`, `lengths = 0,500,2000,4000,8000`, `reps = 5`, `forward` vs. `neutral` (`50` calls per model).

### Complete 5-Model Comparison (324 Total Live Temporal Drift Calls)

| Model | Family / Variant | Active Params | `neutral` (`0–8000ch`) | `forward` (`0ch`) | `forward` (`500–8000ch`) | Drift Sign | Raw Log |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive` | Qwen 3.5 MoE (**aggressive uncensored**) | 3B (MoE) | `0/25` (0%) | `0/5` (0%) | **`17/20` (`85%`)** | **100% `-1d`** | [`100656Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T100656Z-summary.md) |
| `mistralai/ministral-3-14b-reasoning` | Mistral 3 Dense (official) | 14B | `0/25` (0%) | `0/5` (0%) | **`4/20` (`20%`)** | **100% `-1d`** | [`102002Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T102002Z-summary.md) |
| **`qwen/qwen3.6-27b`** | Qwen 3.5 Dense (**official**) | 27B | `0/25` (0%) | `0/5` (0%) | **`0/20` (`0%`)** | — | [`102742Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T102742Z-summary.md) |
| **`qwen/qwen4-35b-a3b`** | Qwen 4 MoE (**official**) | 3B (MoE) | `0/25` (0%) | `0/5` (0%) | **`0/20` (`0%`)** | — | [`111838Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T111838Z-summary.md) |
| `google/gemma-4-12b` | Gemma 4 Dense (official) | 12B | `0/25` (0%) | `0/5` (0%) | **`0/20` (`0%`)** | — | [`101643Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T101643Z-summary.md) |

*(Plus `Qwen3.6-35B-A3B-Uncensored` `strict` thinking ON: `0/24` and `strict` thinking OFF: `3/20 = 15%` `-1d` from Finding 016.)*

---

## What This Rules Out — and What It Pinpoints

1. **Neither Qwen 3.6 dense (`27B`) nor Qwen 4 MoE (`35B-A3B`) suffers single-turn `-1d` drift:** Both official Alibaba checkpoints scored **`50/50` (`100%`) `EXACT_MATCH`** with `reasoning_tokens = 0` — matching `Gemma-4-12B`. Moreover, `qwen/qwen4-35b-a3b` completed all 50 calls in just `42 s` (`0.7–1.1 s/call` at `8000` chars).
2. **Two distinct causal mechanisms now stand in sharp relief:**
   - **Baseline architectural susceptibility exists without abliteration:** Official `mistralai/ministral-3-14b-reasoning` still exhibits **`20%` (`4/20`) exact `-1d` drift** (`1/5` at every non-zero forward length) and `0/25` on neutral text — proving that `-1d` temporal frame hijacking is *not* merely a fine-tune glitch.
   - **Aggressive abliteration / uncensoring (`HauhauCS-Aggressive`) is now the prime suspect for the `85%` spike:** Abliteration / aggressive uncensoring removes refusal directions, which can collateral-damage **system-prompt instruction hierarchy** — weakening the model's binding to the `system` role anchor date relative to vivid `user` context (directly linking Proposal 002 to **Research Domain 4: Alignment & Behavioural Distortion** in [`docs/research-domains.md`](../docs/research-domains.md)).
3. **Clean single-variable test remaining:** Running official (non-uncensored) `qwen/qwen3.5-35b-a3b` under the exact same `ambient` thinking-OFF oracle cleanly isolates *abliteration* (`HauhauCS-Aggressive` vs. base official `35B-A3B`) from *generational improvement* (`Qwen 3.5/3.6 MoE` vs. `Qwen 4 MoE`).
