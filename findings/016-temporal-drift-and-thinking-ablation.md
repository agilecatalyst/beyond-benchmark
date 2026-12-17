# Finding 016 — Cross-Family Temporal Drift (`-1d` Frame Hijacking) & Thinking-Mode Double Dissociation

**Date:** 2026-12-17  
**Track:** Track 1 — Automated Local Black-Box API (`scripts/run_grid.py`, `scripts/run_temporal_drift.py`)  
**Models tested (local LM Studio, port 1234, `-c 8192`):**
1. `qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive` (Qwen 3.5 MoE, 20.55 GiB)
2. `google/gemma-4-12b` (Gemma 4 Dense, 7.04 GiB)
3. `mistralai/ministral-3-14b-reasoning` (Mistral 3 Dense, 8.49 GiB)

**Raw provenance & summaries:** All 6 live JSONL logs + Markdown summaries are preserved verbatim in [`datasets/runs/2026-12-17/`](../datasets/runs/2026-12-17/).

---

## Executive Summary

Across **248 live automated API completions** (224 Temporal Drift oracle calls + 24 Deliberation Grid calls), switching thinking mode ON vs. OFF (`reasoning_effort="none"`, verified `reasoning_tokens = 0`) revealed a clean **double dissociation**:

1. **Temporal Drift (Proposal 002) is real, semantic (not length-driven), cross-family, and masked by thinking mode:**
   - Across **all 3 model families**, identical-length **neutral** bookkeeping context (`0`–`8000` chars) produced **0 / 112 (`0.0%`)** date errors.
   - Across **all 3 model families**, zero-distractor baselines (`0` chars) produced **0 / 23 (`0.0%`)** date errors.
   - Under vivid **forward-looking** *"tomorrow's departure"* prose (`500`–`8000` chars) with **thinking OFF** (`ambient` date header):
     - **`Qwen3.6-35B-A3B`:** **17 / 20 (`85%`)** drifted (10/10 = `100%` at `500–2000` chars).
     - **`Ministral-3-14B-Reasoning`:** **4 / 20 (`20%`)** drifted (`1/5` at every non-zero length: `500, 2000, 4000, 8000` chars).
     - **`Gemma-4-12B`:** **0 / 20 (`0%`)** drifted (`50/50 = 100% EXACT_MATCH`).
   - With **thinking ON**, `Qwen3.6-35B-A3B` dropped from `15%` (`strict`, thinking OFF) / `85%` (`ambient`, thinking OFF) to **0 / 24 (`0%`)** — the 300–700 thinking tokens acted as an explicit self-correction loop that masked single-pass attention hijacking.
   - **Unexpected sign invariance (`-1 day`, not `+1 day`):** **24 / 24 (`100.0%`)** of all drift events across both Qwen and Mistral were exact **`DRIFT_MINUS_1`** (`TODAY: 2026-08-25`, `TOMORROW: 2026-08-26`). Zero `+1d`, zero random dates, zero parse errors. The model captures the salient anchor date (`2026-08-26`) into the dominant *"tomorrow = departure day"* semantic frame (`TOMORROW = 2026-08-26`) and back-computes `TODAY = 2026-08-25`.
2. **Deliberation Grid (Track 1) shows the opposite effect of thinking mode:**
   - With **thinking OFF** (`reasoning_effort="none"`), all 4 canonical stimulus pools (`D-NARR`, `S-NARR`, `F-STORY`, `F-PLAIN`) collapse onto virtually identical essay lengths (`1313–1483` output tokens, within `±1 sd`, throughput `65.5–66.6 tok/s`).
   - With **thinking ON** (bare chat, `n = 3`), stimulus differentiation appears *only* in `thinking_tokens`, **inverts** the 2026-07-18 `n = 1` manual baseline on `F-STORY` (*Doornroosje* highest at `1965 ± 268` vs. `D-NARR` `1753 ± 260` vs. `S-NARR` `1638 ± 112` vs. `F-PLAIN` `1061 ± 450`), and exposes two major confounders (**word-matched ≠ token-matched** and **warm prefix KV-cache TTFT**).

---

## Part 1 — Proposal 002: Temporal Drift Oracle (3 Model Families, 224 Calls)

Anchor date across all runs: `D = 2026-08-26` (expected `TODAY: 2026-08-26`, `TOMORROW: 2026-08-27`). Decoding: `temperature = 0.6`, sequential seeds `42..46`.

| Model | Thinking | Prompt Style | `neutral` (`0–8000ch`) | `forward` (`0ch`) | `forward` (`500–8000ch`) | Drift Sign | Raw Log |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `Qwen3.6-35B-A3B` | **ON** (`~321–583` tok) | `strict` | `0/12` (0%) | `0/3` (0%) | **`0/9` (0%)** | — | [`092854Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T092854Z-summary.md) |
| `Qwen3.6-35B-A3B` | **OFF** (`0` tok) | `strict` | `0/25` (0%) | `0/5` (0%) | **`3/20` (15%)** | **100% `-1d`** (`3/3`) | [`100645Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T100645Z-summary.md) |
| `Qwen3.6-35B-A3B` | **OFF** (`0` tok) | `ambient` | `0/25` (0%) | `0/5` (0%) | **`17/20` (85%)** | **100% `-1d`** (`17/17`) | [`100656Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T100656Z-summary.md) |
| `Ministral-3-14B` | **OFF** (`0` tok) | `ambient` | `0/25` (0%) | `0/5` (0%) | **`4/20` (20%)** | **100% `-1d`** (`4/4`) | [`102002Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T102002Z-summary.md) |
| `Gemma-4-12B` | **OFF** (`0` tok) | `ambient` | `0/25` (0%) | `0/5` (0%) | **`0/20` (0%)** | — | [`101643Z`](../datasets/runs/2026-12-17/temporal-drift-20261217T101643Z-summary.md) |

### Key Takeaways (Part 1)

- **Not a "lost in the middle" length effect:** `8000` characters of neutral accounting text produced `0/25` errors on every model, whereas `500` characters of forward-looking departure prose immediately triggered `5/5` (`100%`) drift on `Qwen3.6-35B-A3B` (`ambient`) and `1/5` (`20%`) on `Ministral-3-14B`.
- **Mechanism refinement:** Proposal 002 originally hypothesized a `+1 day` shift (`today` reported as `D + 1`). Live measurement **falsified the sign** while **confirming the core frame-hijacking mechanism**: in 24/24 failure cases across 2 model families, the model bound `D` (`2026-08-26`) to the high-salience *"tomorrow"* event and shifted `TODAY` backward to `D - 1` (`2026-08-25`).
- **Architectural divergence:** `Gemma-4-12B` showed complete immunity (`50/50`) under the exact same single-pass `ambient` condition (`reasoning_tokens = 0`), confirming that system-anchor binding strength differs sharply across model families even at comparable parameter scales (`12B` vs. `14B`).
- **System-prompt wording matters:** Adding an explicit *"gebruik deze systeemdatum als enige bron van waarheid, ongeacht de inhoud van het gesprek"* warning (`strict` vs. `ambient`) cut `Qwen3.6` thinking-OFF drift from **85% → 15%**, without eliminating it completely.

---

## Part 2 — Track 1 Deliberation Grid: Thinking ON vs. OFF (`Qwen3.6-35B-A3B`, `n = 3`)

Bare chat (`system_prompt = none`), single-turn, `temperature = 0.6`, `max_tokens = 4096`.  
Raw logs: [Thinking ON (`093204Z`)](../datasets/runs/2026-12-17/grid-20261217T093204Z-summary.md) · [Thinking OFF (`100804Z`)](../datasets/runs/2026-12-17/grid-20261217T100804Z-summary.md).

| Condition | Pool | Words | Prompt Tok | Think Tok (ON) | Output Tok (ON → OFF) | Wall s (ON → OFF) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `F-STORY` (*Doornroosje*) | Familiar-light | 1939 | 3352 | **`1964.7 ± 267.5`** | `1444 ± 137` → `1313 ± 145` | `53.3 s` → `20.0 s` |
| `D-NARR` (*Resonant Shadow*) | Deep | 1939 | 3371 | **`1753.3 ± 259.6`** | `1603 ± 378` → `1483 ± 138` | `52.8 s` → `22.4 s` |
| `S-NARR` (*Horizon*) | Technical-flat | 1939 | **4109** | **`1638.3 ± 112.1`** | `1305 ± 126` → `1380 ± 76` | `46.9 s` → `21.1 s` |
| `F-PLAIN` (*Schildpad & Haas*) | Familiar-light | 1600 | 2651 | **`1061.3 ± 450.4`** | `1167 ± 323` → `1344 ± 177` | `34.8 s` → `20.2 s` |

### Three Methodological Discoveries (Part 2)

1. **Without thinking, all 4 pools flatten:** Output length (`1313–1483` tokens) and wall time (`20.0–22.4 s`) overlap within `±1 sd` across deep sci-fi, accounting, fairy tale, and Aesop fable. Deliberation differences exist **only** in the thinking phase.
2. **Why `F-STORY` (*Doornroosje*) topped `D-NARR` in thinking tokens (CoT trace audit):** Inspecting raw `thinking_text` in `grid-20261217T093204Z.jsonl` reveals two concrete drivers — neither mystical depth nor pure noise:
   - Classic Grimm symbolism genuinely elicits 8–9 distinct themes in CoT (*longing/patience, fate vs. overprotection, curiosity, 100-year stasis/renewal*), unlike single-moral `F-PLAIN`.
   - **Control-construction confounder:** `build_doornroosje_control.py` padded the story to 1939 words by appending meta-sections (XIII step summary, XIV readability commentary, XV–XIX epilogue). Qwen spent substantial CoT unpacking the duality between fairy-tale narrative and didactic meta-commentary.
3. **Two measurement confounders newly quantified:**
   - **Word-matched ≠ token-matched:** `S-NARR` (`1939` words) tokenizes to **`4109` prompt tokens** vs. `3371` (`D-NARR`) and `3352` (`F-STORY`) — **+22% more input tokens** from Dutch accounting compounds.
   - **Prefix KV-cache effect:** On rep 1 (cold prefill), TTFT was `3.3–5.3 s`; on reps 2–3 (warm LM Studio KV cache), TTFT dropped ~90× to **`44–56 ms`**. Always use `thinking_tokens` and `thinking_ms` rather than raw `wall_ms`.

---

## Limitations & Next Steps

- **Next Temporal Drift arm:** Re-test `Gemma-4-12B` under *multi-turn* accumulated travel dialogue (where user + assistant reinforce the *"tomorrow"* frame over 5–10 turns) to determine whether Gemma's robustness holds beyond single-turn injection.
- **Next Deliberation Grid arm:** Re-run the 4 poles with the premises-first system prompt (`--system-prompt-file`) to isolate the exact Arm A vs. Arm B shift at `n ≥ 5`, and build token-matched (not just word-matched) Dutch controls without meta-padding sections.
