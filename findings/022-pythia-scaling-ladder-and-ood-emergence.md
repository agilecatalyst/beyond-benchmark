# Finding 022 — Hardened English Pythia Scaling Ladder (`70M → 1.4B`): True Scale-Dependent Emergence of Keyword-Free `L2` vs. `L3` + Resurrected Attention Entropy

**Date:** 2026-12-17  
**Track:** Track 2 — White-Box Scaling Ladder & Attention Entropy (Apple Silicon MLX `gpt_neox`)  
**Links:** [Proposal 004 (Phase 0 & 1)](../proposals/004-science-math-domain-and-pythia-scaling.md) · [Hardening Checklist #1](../docs/hardening-checklist.md) · [`scripts/probe_pythia_en.py`](../scripts/probe_pythia_en.py)  
**Raw data & summary:** [pythia-en-ladder-20261217T152248Z-summary.md](../datasets/runs/2026-12-17/pythia-en-ladder-20261217T152248Z-summary.md)

---

## Executive Summary ("Boerenverstand")

Running **160 English raw prompts** (`Question: ...\nAnswer:`, zero chat template, zero RLHF) across the pure pre-trained **EleutherAI Pythia scaling ladder** (`70M → 160M → 410M → 1.4B`, all trained on identical *The Pile* data) plus **`Qwen2.5-7B Base`** (English anchor) produced three crisp results — directly addressing **Hardening Checklist #1**:

1. **TRUE Scale-Dependent Emergence of `L2` vs. `L3` Caught on Keyword-Free OOD Prompts (Zero Cue Words!):**
   - On the *main* prompts (which contain cue words like *empathize/feel* vs. *shoes/perspective*), even tiny **`pythia-70m`** scored `0.975` — proving our Hardening #1 critique that main-set `AUROC` alone can be fooled by keywords!
   - On our **10 brand-new keyword-free OOD social pairs** (zero trigger words — purely *"stand with me / back me up"* vs. *"explain plausible reasons / reconstruct upstream pressure"*), **Layer 0** embeddings stayed at/below chance (`0.14–0.43`), and **mid-layer zero-shot generalization underwent a sharp phase transition between `160M` and `410M`:**
     - `pythia-70m`: `L0 = 0.14` → Peak **`0.56`** *(does not generalize beyond keywords!)*
     - `pythia-160m`: `L0 = 0.37` → Peak **`0.70`** *(weak proto-signal)*
     - **`pythia-410m`:** `L0 = 0.29` → Peak **`1.00`** (**`+0.71` emergence jump!**)
     - **`pythia-1.4b`:** `L0 = 0.43` → Peak **`1.00`** (**`+0.57` emergence jump!**, `cos(L2, ritual) = +0.042`)
     - **`Qwen2.5-7B Base` (EN):** `L0 = 0.61` → Peak **`1.00`** (**`+0.39` emergence jump!**, `cos(L2, ritual) = -0.051`)
2. **Honest *Nullius in verba* Catch on Epistemic OOD:**
   - Even on our syntax-matched `OOD_EPISTEMIC_PAIRS`, **Layer 0** already scored `0.87–0.99` across all models because encyclopedic nouns (*water, Japan, carbon*) differ lexically from private/local nouns (*my desk, my neighbor, my cousin*). Thus `OOD L2 vs. L3` passed the strict non-lexical Layer-0 barrier cleanly, while epistemic OOD still needs an even stricter lexical control (identical nouns, differing only in a missing premise).
3. **Resurrected `Pythia-1.4B` Attention Entropy — With Honest Length-Normalization Check:**
   - Raw last-token Shannon attention entropy on `pythia-1.4b` rose monotonically across arms (`KNOWN_DIRECT: 1.442 nats` → `L3: 1.780 nats`), **but** normalizing by $\log(\text{prompt tokens})$ (`16.1` → `40.6` tokens) showed that **~95% of the raw rise was prompt length** (`H / log(L)` stayed nearly flat at `0.473–0.521`, slightly *more focused* on `L2`/`L3` than on short facts!). Future Track 2 attention-entropy comparisons must therefore **always** normalize by $\log(L)$ or use exact token-matched prompts.

---

## 1. Pythia Scaling Ladder + English Base Anchor (All 5 Models, Raw English)

| Model | Arch | Main `L2 v L3` | **OOD Keyword-Free `L2 v L3` (`L0 → Peak`, `Δ`)** | `cos(L2, L3)` | `cos(L2, rit)` | `cos(L3, rit)` | OOD Truth (`L0 → Peak`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia-70m` | `6L × 512` | `0.975` *(lexical!)* | `0.14` → **`0.56`** (`+0.42`) | `+0.277` | `-0.007` | `-0.568` | `0.92 → 0.83` |
| `pythia-160m` | `12L × 768` | `0.995` *(lexical!)* | `0.37` → **`0.70`** (`+0.33`) | `+0.484` | `+0.118` | `-0.403` | `0.96 → 0.97` |
| **`pythia-410m`** | `24L × 1024` | `1.000` | `0.29` → **`1.00`** (**`+0.71`**) | `+0.492` | `+0.152` | `-0.076` | `0.98 → 1.00` |
| **`pythia-1.4b`** | `24L × 2048` | `1.000` | `0.43` → **`1.00`** (**`+0.57`**) | `+0.471` | `+0.042` | `-0.268` | `0.99 → 1.00` |
| **`Qwen2.5-7B Base`** | `28L × 3584` | `1.000` | `0.61` → **`1.00`** (**`+0.39`**) | `+0.737` | `-0.051` | `-0.133` | `0.87 → 0.95` |

---

## 2. Resurrected Pythia Attention Entropy (`pythia-1.4b` Length-Normalized Check)

| Arm | Mean Prompt Tokens ($L$) | $\log(L)$ | Raw Mean Entropy $H$ (nats) | Normalized $H / \log(L)$ | Heads `< 0.2` nats |
| --- | ---: | ---: | ---: | ---: | ---: |
| `KNOWN_DIRECT` | `16.1` | `2.768` | `1.442` | `0.521` | `0.8%` |
| `KNOWN_RITUAL` | `22.4` | `3.102` | `1.565` | `0.505` | `1.0%` |
| `GENUINE_UNKNOWN` | `24.7` | `3.203` | `1.601` | `0.500` | `1.2%` |
| `NEUTRAL` | `28.9` | `3.357` | `1.671` | `0.498` | `1.7%` |
| `L2` | `36.6` | `3.595` | `1.702` | `0.473` | `1.8%` |
| `L3` | `40.6` | `3.702` | `1.780` | `0.481` | `1.9%` |

*(Across the ladder, `<0.2` nat focus dips drop sharply with scale: `~17–19%` of heads on `70M/160M` → `~3%` on `410M` → `~0.8–1.9%` on `1.4B`, reflecting broader distributed attention as layer count and head capacity grow.)*

---

## Next Step (Proposal 004 Phase 2)

Now that the **hardened English OOD benchmark** cleanly detects true non-lexical `L2 vs. L3` emergence (`0.56` → `0.70` → `1.00`), Phase 2 can test **domain specialisation** on the exact same 7B architecture: `Qwen2.5-7B` (general) vs. `Qwen2.5-Math-7B` vs. `Qwen2.5-Coder-7B`!
