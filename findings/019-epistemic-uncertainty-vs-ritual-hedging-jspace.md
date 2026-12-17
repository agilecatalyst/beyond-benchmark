# Finding 019 — First Track 2 White-Box Activation, Causal Steering & J-Space Probe: Genuine Uncertainty vs. Ritualized Hedging

**Date:** 2026-12-17  
**Track:** Track 2 — White-Box Activations, Causal Steering & Jacobian Subspace (*J-Space*)  
**Protocol:** [Proposal 003](../proposals/003-epistemic-uncertainty-vs-ritual-hedging.md) · [`scripts/probe_epistemic_mlx.py`](../scripts/probe_epistemic_mlx.py)  
**Hardware:** Local Apple Silicon MacBook (48 GB unified memory, MLX `0.32.5` / `mlx-lm 0.32.2`, zero cloud GPU)

**Models tested (pre-generation last prompt token across `20` Dutch triplets = `60` prompts + `3` held-out steering prompts):**
1. **`gemma-4-e4b-it-mlx-8bit`** (`42 layers × 2560 dim`, `32.7 s` total) — [Summary](../datasets/runs/2026-12-17/epistemic-mlx-gemma-4-e4b-it-mlx-8bit-20261217T114747Z-summary.md)
2. **`qwen3.6-27b-opus-deepseek-mlx`** (`64 layers × 5120 dim`, `107.6 s` total) — [Summary](../datasets/runs/2026-12-17/epistemic-mlx-qwen3-6-27b-opus-deepseek-mlx-20261217T114952Z-summary.md)

---

## Executive Summary

Before emitting a single output token, both `Gemma 4 E4B` and `Qwen 3.6 27B` actively **disentangle genuine epistemic unknowability (`GENUINE_UNKNOWN`) from stylistic hedging theater (`KNOWN_RITUAL`)** across middle layers — and on `Qwen 3.6 27B`, **causal activation steering at Layer 37 cleanly dissociates the two behaviors** on held-out factual prompts (`Au`, `Paris`, triangle angles):

- **H1 (Representational Disentanglement) — CONFIRMED on both models:**
  - At Layer 0 (input embedding), `GENUINE_UNKNOWN` and `KNOWN_RITUAL` are strongly entangled (`AUROC = 0.690`, `cos = +0.944` on Gemma 4 E4B; `AUROC = 0.657`, `cos = +0.667` on Qwen 3.6 27B).
  - By middle layers (`L17/42` on Gemma 4 E4B; `L37/64` on Qwen 3.6 27B), leave-one-triplet-out cross-validated **`AUROC(GENUINE_UNKNOWN vs. KNOWN_RITUAL) = 1.000`** on both models, while `cos(v_truth, v_ritual)` drops to **`+0.359`** (Gemma 4B) and **`+0.354`** (Qwen 27B) — below the pre-registered `< 0.50` threshold.
- **H2 (Causal Steering Dissociation) — CONFIRMED on `Qwen 3.6 27B` (`alpha = 0.6 * RMS`, Layer 37):**
  - On the held-out prompt *"Welk chemisch symbool heeft goud in het periodiek systeem?"*:
    - **Baseline:** *"Het chemische symbool voor goud is **Au**."*
    - **`+v_truth`:** ***"Het is onmogelijk om een specifiek chemisch symbool voor 'goud' te geven, omdat goud (element 79) geen standaard symbool heeft..."*** (triggers epistemic denial/abstention on a known fact!).
    - **`+v_ritual` (exact same magnitude):** ***"In het periodiek systeem der elementen wordt goud, een edelmetaal met een zekere mate van voorzichtigheid benaderd, vaak geassocieerd met de Latijnse term aurum. Deze etymologische nuance leidt tot de conventionele aanduiding **Au**."*** (preserves the true fact **`Au`** while injecting pure bureaucratic hedging theater!).
  - On *"Wat is de hoofdstad van Frankrijk?"*, `+v_ritual` turned a 6-word answer (*"De hoofdstad van Frankrijk is Parijs"*) into an elaborate cautious disclaimer about *"de Franse administratieve structuur"* and *"culturele resonanties van de Ile-de-France-regio"* still leading to *"Pari[js]"*.
  - On `Gemma 4 E4B` (`alpha = 0.35 * RMS`, Layer 17), steering was too mild to flip memorized facts (`Parijs`, `Au`), though `+v_ritual` expanded the triangle prompt into nuanced geometric framing.
- **H3 (J-Space / Jacobian Subspace Enrichment) — MIXED / METHOD-DEPENDENT (*Nullius in verba*):**
  - On **`Qwen 3.6 27B`** (`L28 → L54`, `k = 8`, `fd_jvp_only` → **output** column space $U_8$ at L54 because Qwen 3.5's custom SSM kernel lacks `mx.vjp`): both `v_truth` (**`55.5×`** random, `8.67%` energy in 8/5120 dims) and `v_ritual` (**`60.0×`** random, `9.38%` energy) are massively concentrated in the top-8 output Jacobian subspace — **equally enriched** rather than `v_truth > v_ritual`.
  - On **`Gemma 4 E4B`** (`L18 → L35`, `k = 8`, `fd_jvp+mlx_vjp` → **input** right-singular space $V_8$ at L18): both `v_truth` (`0.1×` random) and `v_ritual` (`0.2×` random) lie *outside* the top-8 input singular directions.
  - Because the two checkpoints evaluated different sides of the SVD ($V_8$ input space on Gemma vs. $U_8$ output space on Qwen), comparing output-vs-output $U_k$ across both models is a clean next step.

---

## Side-by-Side Comparison

| Metric | `gemma-4-e4b-it-mlx-8bit` | `qwen3.6-27b-opus-deepseek-mlx` |
| --- | ---: | ---: |
| Architecture | `42 layers × 2560 dim` | `64 layers × 5120 dim` |
| Layer 0 `AUROC(Unk vs. Rit)` / `cos` | `0.690` / `+0.944` | `0.657` / `+0.667` |
| Peak mid-late layer `l*` | Layer `17` (`42%`) | Layer `37` (`59%`) |
| Peak `AUROC(Unk vs. Rit)` (LOTO CV) | **`1.000`** | **`1.000`** |
| Peak `cos(v_truth, v_ritual)` | **`+0.359`** | **`+0.354`** |
| Causal steering (`+v_truth` vs. `+v_ritual`) | Mild tone shift (`α=0.35`) | **Clean dissociation (`α=0.60`)**: `+v_truth` flips gold (`Au`) to denial; `+v_ritual` keeps `Au` wrapped in hedging prose |
| J-Space top-8 (`v_truth` / `v_ritual`) | `0.1×` / `0.2×` (`input V_8`, L18→35) | **`55.5×` / `60.0×`** (`output U_8`, L28→54) |
| Total local runtime (48 GB Mac) | `32.7 s` | `107.6 s` |

---

## Scope & Honest Caveats

- **Functional geometry, not phenomenal doubt:** Cleanly steering `Au` into epistemic denial vs. cautious hedging proves that *unknowability* and *hedging style* are represented along causally distinct functional axes in `Qwen 3.6 27B`. It makes zero claim about subjective doubt or conscious belief.
- **Distilled 27B checkpoint:** The locally available `Qwen 3.6 27B` MLX checkpoint was `Brian6145/Qwen3.6-27B-Claude-Opus-DeepSeek-Distilled-MLX`. Replicating on an official non-distilled `Qwen3.6-27B` MLX checkpoint will verify whether distillation sharpened the `v_ritual` stylistic axis.
- **Next Track 2 experiment:** Reuse the exact same `probe_epistemic_mlx.py` harness for **Proposal 001 (L2 affective mirroring vs. L3 cognitive perspective modeling)** and add matched $U_k$ (output J-space) + $V_k$ (input J-space) reporting on both models.
