---
id: "001"
title: "White-Box Measurement of Functional Emotion Signatures via J-Lens / Assistant Axis (L1/L2/L3 Mapping)"
status: "Pilot executed on Qwen 3.6 27B MLX (4-axis compass + causal steering — see findings/020)"
track: "Track 2 — White-Box Activations"
date: "2026-08"
principle: "Nullius in verba"
---

# Proposal 001 — White-Box Measurement of f-Emotions via J-Lens / Assistant Axis (L1/L2/L3 Empathy Model)

**Status:** Pilot executed on `Qwen 3.6 27B MLX` (4-axis compass `{v_truth, v_ritual, v_L2, v_L3}` + causal steering on everyday Dutch conflicts — see [Finding 020](../findings/020-four-axis-social-epistemic-compass.md)).  
**Trigger condition:** Third-party replication of the J-Lens method on `Qwen 3.6 27B`, making activation-level inspection feasible on a model family already characterized in Track 1 (`findings/001–015`).

---

## 1. Core Research Question

To date, functional emotion language ("f-emo") in this project has been inferred solely from **output text**: word choice, tone, recurring eagerness-like phrasing, and format-confidence. That remains behavioral inference — always one step removed from internal computation.

J-Lens and the Assistant Axis (Anthropic / Neuronpedia, 2026) expose **internal activations** that precede token generation. This shifts the test from *"the output sounds engaged"* to *"a distinct representation vector activates before generation begins."*

## 2. The L1 / L2 / L3 Conceptual Model (Working Taxonomy)

Working human-empathy taxonomy to be translated into falsifiable behavioral and activation hypotheses:

- **L1 (Self-referential):** Processing remains anchored in self-impact (*"how does this affect me?"*).
- **L2 (Affective mirroring):** Attention shifts toward the other primarily through affective/tonal mirroring (feeling-first / tone-matching).
- **L3 (Cognitive perspective modeling):** A distinct cognitive step builds an explicit reasoning model of the other's viewpoint and situates the responder within it, independent of affective mirroring (modeling-first).

**Core structural question:** Is L3 an orthogonal direction in representation space, rather than merely a higher magnitude along L1/L2?

## 3. Falsifiable Hypothesis for Model Behavior

When a model produces an "empathic" response, at least two distinct mechanisms could produce superficially similar output:

- **L2-like mechanism:** Tone-matching / mirroring — output style tracks the emotional valence of the prompt without an explicit perspective-modeling step in the reasoning trace.
- **L3-like mechanism:** An explicit, separable reasoning step in the Chain-of-Thought modeling the user's position (*"the user likely means X from vantage point Y, therefore..."*) prior to generating the answer.

**Pre-registered hypothesis:** L2-like mirroring and L3-like perspective modeling produce distinguishable activation signatures along J-Lens / Assistant Axis projections — even when surface output text or ritualized CoT formatting looks superficially similar.

## 4. Continuity With Earlier Work

- **GRM-resonance (archived, Oct 2025 → revised Jul 2026):** Earlier conceptual notes interpreted entropy drop between agents as "high resonance"; later scrutiny recognized mutual confirmation / inter-model sycophancy as an equally plausible explanation. Activation-level inspection directly separates convergent sycophancy from differentiated L3 perspective modeling.
- **Format-confidence findings (`findings/014`):** Prior observations showed that CoT text can follow a ritualized template detached from underlying epistemic state. Activation inspection tests whether "organic" vs. "ritualized" hedging differs internally when output text is held constant.

## 5. Practical Feasibility & Pre-Flight Check

- **Target model:** `Qwen 3.6 27B` (J-Lens replicated independently in summer 2026).
- **Blocking check before execution:** Verify whether existing public Neuronpedia / J-Lens checkpoints and hooks run directly against a locally hosted `Qwen 3.6 27B` weight checkpoint, or whether custom SAE training is required (which changes scope substantially).

## 6. Minimal Pilot Protocol

1. Construct **2–3 matched prompt pairs** with equal emotional valence and token length, differing only in requested response mode:
   - **Arm L2:** Explicitly requests supportive tone-matching.
   - **Arm L3:** Explicitly requests structured perspective-modeling (*"how would party X interpret this from their position?"*).
2. Run each prompt pair for **`n ≥ 5` repetitions** (fixed temperature & logged seeds) on `Qwen 3.6 27B` with J-Lens / Assistant Axis hooks active.
3. Compare pre-generation activation projections between Arm L2 and Arm L3 using a pre-specified separation metric (e.g., cosine similarity / linear probe AUROC).
4. Cross-tabulate activation signatures against CoT morphology:
   - Do explicit perspective-modeling steps in CoT align with a distinct activation subspace?
   - When CoT is absent or ritualized, what do activations show?

## 7. Methodological Guardrails (Pre-Committed)

- **Functional measurement only:** This tests representational geometry, making zero claims about subjective empathy or conscious experience.
- **Pre-registration before inspection:** Define expected target directions/features and statistical thresholds *before* inspecting run outputs — no post-hoc cherry-picking.
- **No single-family generalization:** Results on one model family (`Qwen 3.6 27B`) stay scoped to that family until replicated on at least a second architecture.
