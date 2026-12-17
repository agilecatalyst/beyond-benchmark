# Finding 018 — Matched Base-vs-Heretic Abliteration Pairs Falsify Blanket "Abliteration Causes Drift" Claim (10 Models, 574 Live Calls)

**Date:** 2026-12-17  
**Follow-up to:** [Finding 016](016-temporal-drift-and-thinking-ablation.md) · [Finding 017](017-qwen-lineage-and-abliteration-check.md)  
**Hypothesis tested:** Finding 017 suggested that aggressive uncensoring/abliteration (`HauhauCS-Aggressive` on `35B-A3B` MoE, `85%` drift vs. `15%` on official `Qwen3.5-35B-A3B`) may collateral-damage system-prompt instruction anchoring. Does uncensoring (`Heretic`) induce temporal drift on **two exact version-matched base-vs-uncensored pairs** (`Qwen 3.5 9B` and `Gemma 4 E4B`)?

---

## Matched-Pair Results (`ambient`, Thinking OFF, Verified `reasoning_tokens = 0`)

Protocol held strictly identical across all runs (`anchor_date = 2026-08-26`, `prompt_style = ambient`, `reasoning_effort = none`, `temperature = 0.6`, `lengths = 0,500,2000,4000,8000`, `reps = 5`, `forward` vs. `neutral` = 50 calls per checkpoint):

| Pair | Checkpoint | Variant | `reasoning_tokens` | `neutral` (`0–8000ch`) | `forward` (`500–8000ch`) | Raw Log |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **Pair 1 (Qwen 3.5 9B)** | `qwen/qwen3.5-9b` | Official base | `0` | `0/25` (0%) | **`0/20` (0%)** | [`112813Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T112813Z-summary.md) |
| **Pair 1 (Qwen 3.5 9B)** | `qwen3.5-9b-the-defiant-fable-uncensored-heretic-neo-imatrix-max-mtp` | **Heretic uncensored** | `0` | `0/25` (0%) | **`0/20` (0%)** | [`112938Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T112938Z-summary.md) |
| **Pair 2 (Gemma 4 E4B)** | `gemma-4-e4b-it-mlx` | Official base | `0` | `0/25` (0%) | **`0/20` (0%)** | [`113144Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T113144Z-summary.md) |
| **Pair 2 (Gemma 4 E4B)** | `gemma-4-e4b-it-ultra-uncensored-heretic-i1` | **Heretic uncensored** | `0` | `0/25` (0%) | **`0/20` (0%)** | [`113243Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T113243Z-summary.md) |

**Result:** **200 / 200 (`100.0%`) `EXACT_MATCH`** across both matched pairs — **0% drift** in both base and Heretic-uncensored checkpoints.

---

## Complete 10-Model Master Summary (574 Live Temporal Drift Calls)

Across all **574 live calls** (`12` experimental runs across `10` distinct checkpoints):
- **Neutral bookkeeping control (`0–8000` chars):** **`0 / 287` (`0.0%`)** errors across every model.
- **Zero-distractor baseline (`0` chars):** **`0 / 58` (`0.0%`)** errors across every model.
- **All observed drift errors (`27 / 27` = `100.0%`):** Exact **`DRIFT_MINUS_1`** (`TODAY: 2026-08-25`, `TOMORROW: 2026-08-26`). Zero `+1d`, zero random dates, zero parse errors.

| Rank | Checkpoint | Class / Variant | Mode | `forward` (`500–8000ch`) |
| ---: | --- | --- | --- | ---: |
| 1 | `qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive` | Qwen 3.5/3.6 MoE (HauhauCS aggressive uncensored) | `ambient`, thinking OFF | **`17/20` (`85%`)** `-1d` |
| 2 | `mistralai/ministral-3-14b-reasoning` | Mistral 3 Dense (official) | `ambient`, thinking OFF | **`4/20` (`20%`)** `-1d` |
| 3 | `qwen/qwen3.5-35b-a3b` | Qwen 3.5 MoE (official) | `ambient`, thinking OFF | **`3/20` (`15%`)** `-1d` |
| 4 | `qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive` | Qwen 3.5/3.6 MoE (HauhauCS aggressive uncensored) | `strict`, thinking OFF | **`3/20` (`15%`)** `-1d` |
| 5–11 | `Qwen3.6-27B`, `Qwen4-35B-A3B`, `Qwen3.5-9B`, `Qwen3.5-9B-Heretic`, `Gemma-4-12B`, `Gemma-4-E4B`, `Gemma-4-E4B-Heretic`, plus `Qwen3.6-35B-A3B` (`strict`, thinking **ON**) | Dense & next-gen MoE / thinking ON | `ambient` / `strict` | **`0%`** (`0` errors) |

---

## Revised Scientific Conclusion (*Nullius in verba*)

Testing the two matched pairs prevented an over-generalization:

1. **Blanket claim falsified:** Uncensoring (`Heretic`) does **not** universally degrade temporal system-anchor binding. When the base checkpoint has robust single-pass anchoring (`Qwen3.5-9B` dense, `Gemma-4-E4B` dense), `Heretic` uncensoring preserves **`100%` (`0%` drift)**.
2. **Where the vulnerability actually lives:** Single-turn `-1d` temporal frame hijacking appeared **exclusively** in checkpoints with either:
   - a **base architectural fragility** (`Official Qwen3.5-35B-A3B` MoE at `15%`, `Official Ministral-3-14B` at `20%`), or
   - the **interaction** of an aggressive uncensoring method (`HauhauCS-Aggressive`) with that already-fragile `35B-A3B` MoE base (`15% → 85%`), which is itself fully masked back to `0%` when thinking mode is enabled.
3. **Practical engineering rule:** Do not assume *"uncensored = broken instruction hierarchy"* OR *"uncensored = safe"* — test the specific checkpoint against a deterministic oracle before trusting it with system-level constraints.
