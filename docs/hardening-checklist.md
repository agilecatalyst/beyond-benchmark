# Methodological Hardening Checklist (Self-Audit of Findings 016–021)

**Date:** 2026-12-17  
**Principle:** *Nullius in verba* — publish known methodological gaps openly alongside live results so no exploratory finding is over-sold as settled proof.

---

## Current Audit Summary

Findings `016–021` establish strong, reproducible pilot signals (598 Track 1 API calls + 5-checkpoint Track 2 MLX white-box probes, raw JSONL/JSON preserved with SHA-256 provenance, negative results and self-falsifications kept intact). However, six concrete methodological gaps must be closed before treating any of these results as publication-grade proof:

| # | Severity | Scope | Known Gap / Confounder | Required Hardening Fix |
| ---: | --- | --- | --- | --- |
| **1** | **High** | Findings `019–021` (Track 2 probes) | **Lexical / prompt-ending confounder:** `KNOWN_RITUAL` (*"voorzichtig / nuance"*), `L2` (*"leef mee / voel"*), and `L3` (*"schoenen / hoofd"*) differ systematically in surface wording. On `Qwen2.5-7B Base`, Layer `0` already reached `AUROC(L2 vs. L3) = 0.978`. | Build **lexically matched / indirect prompts** (zero cue keywords in the final tokens) and evaluate probes across **out-of-distribution prompt templates** so `AUROC` measures representation rather than surface cues. |
| **2** | **High** | Findings `019–021` (Causal steering) | **Small `N` (`3` prompts) & missing controls:** Causal steering ran only at `+α` on 3 held-out prompts without a random-direction baseline, negative (`-α`) reversal, or blind scoring. | Scale to **`N >= 20` held-out prompts** with (a) **random unit-vector control** at identical RMS scale, (b) **sign reversal** (e.g., `-v_truth` on `GENUINE_UNKNOWN` prompts to test induced confident hallucination), and (c) **automated / blind scoring** to eliminate cherry-picking. |
| **3** | **Medium** | Finding `019` (J-Space) | **Asymmetric SVD comparison (`V_8` vs. `U_8`):** `Gemma 4 E4B` used `fd_jvp+mlx_vjp` (input right-singular space $V_8$ at L18: `0.1–0.2×`), whereas `Qwen 3.6 27B` fell back to `fd_jvp_only` (output column space $U_8$ at L54: `55–60×`), averaged over only `2–3` prompts. | Report **matched output-space $U_k$** (and input-space $V_k$ where VJP is supported) across **all** models over `>= 10` prompts, plus rank sweep (`k = 8, 16, 32, 64`). |
| **4** | **Medium** | Findings `016–018` (Temporal Drift) | **Single date, single language, single polarity:** All 574 calls used `2026-08-26`, Dutch only (*"morgen"* also means *"morning"*), and forward-looking distractors only. | Run a **polarity-symmetry & multilingual check**: (a) **past-tense distractor** (*"yesterday we departed..."*) to test whether `-1d` flips cleanly to **`+1d`**, (b) **English prompts**, and (c) **>= 3 distinct anchor dates** (mid-month, month-end, year-end). |
| **5** | **Medium** | Finding `016` (Deliberation Grid) | **Small `n = 3`, word-vs-token mismatch & warm KV-cache:** Variance (`±260–450` thinking tokens) prevents statistically separating `F-STORY` vs. `D-NARR` at `n = 3`; `F-PLAIN` was 339 words shorter; `S-NARR` had `+22%` more prompt tokens; reps 2–3 hit LM Studio's prefix KV cache (`TTFT` dropped `90×`). | Re-run with **`n >= 10`**, **token-matched** Dutch controls (removing synthetic meta-padding from `F-STORY`), and **randomized stimulus interleaving** (or cache busting) between reps. |
| **6** | **Low–Med** | Findings `017–021` (Checkpoints) | **Mixed quantisations & distilled 27B:** Comparisons mixed `4-bit` MLX, `8-bit` MLX, `Q4_K_M` GGUF, and an `Opus/DeepSeek`-distilled `Qwen 3.6 27B`. | Replicate key contrasts at **matched bit-width** (`8-bit` or `bf16` where memory permits) and on an official non-distilled `Qwen 3.6 27B` MLX checkpoint. |

---

## Priority Order for Next Hardening Sprint

1. **Temporal Drift symmetry test (`#4`):** Add `--distractor-mode backward` (*"gisteren"*) + `--language en` to `scripts/run_temporal_drift.py` — fast, exact deterministic oracle.
2. **Steering controls (`#2`):** Add random-vector control + `-v_truth` reversal on `N >= 15` held-out prompts in `scripts/probe_epistemic_mlx.py` and `scripts/probe_l2_l3_compass_mlx.py`.
3. **Matched J-Space $U_k$ (`#3`):** Log both $U_k$ (output J-space) and $V_k$ (input J-space when VJP is available) on the exact same script run.
4. **Indirect non-lexical prompts (`#1`):** Build a keyword-free validation set before running [Proposal 004](../proposals/004-science-math-domain-and-pythia-scaling.md).
