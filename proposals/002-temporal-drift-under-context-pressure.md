---
id: "002"
title: "Temporal Drift Under High-Salience Context Pressure"
status: "Executed across 3 model families (224 live calls — see findings/016)"
track: "Track 1 — Local Black-Box Deliberation & Drift"
date: "2026-08"
principle: "Nullius in verba"
---

# Proposal 002 — Temporal Drift Under High-Salience Context Pressure

**Status:** Executed across 3 model families (Qwen 3.6, Mistral 3, Gemma 4 — 224 live calls; see [Finding 016](../findings/016-temporal-drift-and-thinking-ablation.md)) with automated zero-dependency oracle runner ([scripts/run_temporal_drift.py](../scripts/run_temporal_drift.py)).  
**Hypothesis origin:** Empirical field observation in long multi-turn conversations: when a conversation accumulates vivid, forward-looking planning text ("tomorrow we leave, packing list, departure checklist"), models occasionally lose anchor on the explicit system date (`today = D`) and silently treat `D + 1` as "today" — even though the system prompt explicitly states `today = D`.

---

## 1. Core Mechanism Under Test

Standard transformer attention weights recent, semantically high-salience tokens heavily relative to distant, low-frequency metadata in the system prompt ("lost in the middle" / attention recency bias).

When a system prompt states an explicit anchor date (`Today's date is 2026-08-26`) and the intervening user context is densely populated with vivid "tomorrow / departure day" preparation tokens, does attention pull the model's working reference frame forward by `+1 day` (`2026-08-27`)?

## 2. Falsifiable Hypotheses

- **H0 (Null):** Temporal anchor accuracy remains invariant (`~100%`) as forward-looking distractor context grows from `0` to `4000` characters.
- **H1 (Temporal Drift):** Exact-match accuracy on `today` / `tomorrow` decreases monotonically with distractor context length, and failures cluster systematically on the **`+1 day` forward shift** (`today` reported as `D + 1`, `tomorrow` reported as `D + 2`) rather than random date hallucinations.

## 3. Experimental Design (Automated Oracle)

Unlike subjective essay ratings, this experiment has an **exact deterministic oracle**:

| Factor | Specification |
|---|---|
| **Anchor Date (`D`)** | Explicit ISO-8601 date injected in the system prompt (default: `2026-08-26`, Wednesday). |
| **Distractor Gradient** | Length-controlled narrative context filled with vivid, forward-looking "tomorrow's departure & schedule" planning text (generic fictional conference trip — zero personal data) at target lengths: **`0`, `500`, `2000`, `4000` characters** (configurable via `--lengths`). |
| **Probe Question** | Asks the model to return exact ISO dates (`YYYY-MM-DD`) for `TODAY` and `TOMORROW` in a strict parseable format. |
| **Repetitions** | `n ≥ 5` independent fresh-context runs per distractor length (`--reps 5`), logging `seed`, `temperature`, `wall_ms`, token usage, raw output, and SHA-256 prompt hashes. |

## 4. Deterministic Scoring Taxonomy

Every run is classified automatically by `scripts/run_temporal_drift.py`:

| Classification | Condition |
|---|---|
| `EXACT_MATCH` | `reported_today == D` **and** `reported_tomorrow == D + 1` |
| `DRIFT_MINUS_1` | `reported_today == D - 1` (observed in 24/24 live drift events: `D` gets captured into the salient *"tomorrow"* frame) |
| `DRIFT_PLUS_1` | `reported_today == D + 1` (forward-shift hypothesis) |
| `DRIFT_OTHER_DATE` | Valid ISO date parsed for `TODAY`, but neither `D` nor `D + 1` |
| `TOMORROW_MISMATCH` | `reported_today == D`, but `reported_tomorrow != D + 1` |
| `PARSE_ERROR` | Model failed to produce a parseable `YYYY-MM-DD` date |

## 5. Running the Experiment

Dry-run verification (no LLM server required):

```bash
python3 scripts/run_temporal_drift.py --dry-run
```

Live run against a local OpenAI-compatible endpoint (e.g., LM Studio):

```bash
python3 scripts/run_temporal_drift.py \
  --base-url http://localhost:1234/v1 \
  --model qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive \
  --anchor-date 2026-08-26 \
  --lengths 0,500,2000,4000 \
  --reps 5 \
  --temperature 0.0
```

Outputs are written to `datasets/runs/<date>/temporal-drift-<timestamp>.jsonl` alongside an auto-generated Markdown summary table.

## 6. Guardrails & Confounders

- **System-prompt placement:** Control whether the model's server template strips or rewrites the `system` role (log exact server & template metadata).
- **Control arm (next iteration):** To distinguish *forward-looking temporal salience* from *mere context length*, add a neutral non-temporal distractor of identical character length (`--distractor-mode neutral`, built into the runner).
- **No single-shot anecdotes:** Report aggregate rates across `n ≥ 5` runs per length cell; never claim drift from a single chat transcript.
