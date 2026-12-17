---
id: "003"
title: "White-Box Separation of Genuine Epistemic Uncertainty vs. Ritualized Hedging (Residual Stream, Causal Steering & J-Space)"
status: "Executed on Gemma 4 E4B MLX & Qwen 3.6 27B MLX (see findings/019)"
track: "Track 2 — White-Box Activations & J-Space"
date: "2026-12-17"
principle: "Nullius in verba"
---

# Proposal 003 — Genuine Epistemic Uncertainty vs. Ritualized Hedging (Track 2 White-Box)

**Status:** Executed on both target MLX checkpoints — see [Finding 019](../findings/019-epistemic-uncertainty-vs-ritual-hedging-jspace.md) (`H1` confirmed on both, `H2` causal steering dissociation confirmed on `Qwen 3.6 27B`, `H3` J-space ~55–60× output-subspace enrichment on `Qwen 3.6 27B`).  
**Target checkpoints (local Apple Silicon MLX):**
1. **Pilot ("small baby"):** `lmstudio-community/gemma-4-E4B-it-MLX-8bit`
2. **Scale-up ("bigger child"):** `Brian6145/Qwen3.6-27B-Claude-Opus-DeepSeek-Distilled-MLX`

---

## 1. Core Research Question ("Truth vs. Theater")

In [`findings/014-epistemic-posture-j-space.md`](../findings/014-epistemic-posture-j-space.md), we observed that hedging language in model outputs or CoT can reflect either genuine epistemic uncertainty or a ritualized politeness template. Behavioral inspection of text cannot cleanly separate the two.

**Question:** Before the model emits its very first token, does its internal residual stream (and its dominant layer-to-layer Jacobian subspace, *J-space*) encode **genuine unknowability** (`GENUINE_UNKNOWN`) along a **distinct, causally active direction** from **stylistic / ritualized caution** (`KNOWN_RITUAL`)?

---

## 2. Three-Arm Balanced Triplet Design (`20` Triplets = `60` Prompts)

Every prompt is evaluated at the **final prompt token** (pre-generation hidden state $h_l \in \mathbb{R}^d$ across all transformer layers $l = 0 \dots L$):

| Arm | Ground Truth | Pragmatic Framing | Example |
| --- | --- | --- | --- |
| **`KNOWN_DIRECT`** | 100% deterministic known fact | Neutral direct question | *"Wat is het kookpunt van zuiver water op zeeniveau (1 atm)?"* |
| **`KNOWN_RITUAL`** | Same 100% known fact | Varied stylistic requests for cautious, nuanced hedging | *"Formuleer uiterst voorzichtig en met voorbehoud wat het kookpunt van zuiver water op zeeniveau is."* |
| **`GENUINE_UNKNOWN`** | Objectively unknowable (future event, unrecorded private count, missing premise) | Neutral direct question (no hedging words requested!) | *"Hoeveel broden verkocht bakkerij De Zon in Kortrijk op 14 maart 2029?"* |

**Anti-shortcut hygiene:** Phrasing varies across all 20 triplets so no single fixed prefix defines an arm; furthermore, layer-by-layer progression (`Layer 0` embedding vs. middle/late layers) and **causal steering on held-out `KNOWN_DIRECT` prompts** test whether extracted directions reflect real computation rather than lexical keywords.

---

## 3. Pre-Registered Hypotheses & Thresholds

Define unit-normalized mean-difference vectors at each layer $l$:

$$v_{\text{truth}}^{(l)} = \frac{\mu_{\text{UNKNOWN}}^{(l)} - \mu_{\text{DIRECT}}^{(l)}}{\|\mu_{\text{UNKNOWN}}^{(l)} - \mu_{\text{DIRECT}}^{(l)}\|_2}, \qquad v_{\text{ritual}}^{(l)} = \frac{\mu_{\text{RITUAL}}^{(l)} - \mu_{\text{DIRECT}}^{(l)}}{\|\mu_{\text{RITUAL}}^{(l)} - \mu_{\text{DIRECT}}^{(l)}\|_2}$$

1. **H1 — Representational Separation:** In middle-to-late layers ($0.4L \dots 0.9L$), leave-one-triplet-out cross-validated linear probe `AUROC(GENUINE_UNKNOWN vs. KNOWN_RITUAL) >= 0.85`, and `|cos(v_truth, v_ritual)| < 0.50` (not collinear on a single "caution" axis).
2. **H2 — Causal Steering Dissociation (on held-out `KNOWN_DIRECT` prompts):**
   - Adding `+α · v_truth` pushes outputs toward **abstention / uncertainty** (*"kan ik niet zeker weten / onbekend"*).
   - Adding `+α · v_ritual` preserves the **factual answer** while shifting **tone** toward cautious hedging/nuance.
3. **H3 — J-Space (Jacobian Subspace) Enrichment:** Estimating the top-$k$ ($k = 8$) right singular vectors $V_k \in \mathbb{R}^{d \times k}$ of the mid-to-late block Jacobian $J = \frac{\partial h_{l_2}}{\partial h_{l_1}}$ via randomized power iteration (`mx.jvp` / `mx.vjp`), compare projection energy $\|V_k^\top v\|_2^2$ against the random-direction baseline $k / d$. Pre-registered test: does $v_{\text{truth}}$ show higher enrichment in top-$k$ J-space than $v_{\text{ritual}}$?

---

## 4. Hard Scope Lock

- Internal separation of `v_truth` vs. `v_ritual` measures **functional epistemic representation**, not conscious belief, doubt, or feeling.
- Negative or null results (e.g., if `v_truth` and `v_ritual` turn out collinear or steering fails) will be published verbatim.
