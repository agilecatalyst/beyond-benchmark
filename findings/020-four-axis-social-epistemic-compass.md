# Finding 020 — The 4-Axis Social & Epistemic Compass: L2 Mirroring vs. L3 Perspective Modeling on Qwen 3.6 27B

**Date:** 2026-12-17  
**Track:** Track 2 — White-Box Activations & Causal Steering (MLX)  
**Links:** [Proposal 001 (L2 vs. L3)](../proposals/001-l2-vs-l3-empathy-activations.md) · [Finding 019 (Truth vs. Ritual)](019-epistemic-uncertainty-vs-ritual-hedging-jspace.md) · [`scripts/probe_l2_l3_compass_mlx.py`](../scripts/probe_l2_l3_compass_mlx.py)  
**Raw data & full table:** [compass-4axis-qwen3-6-27b-summary.md](../datasets/runs/2026-12-17/compass-4axis-qwen3-6-27b-opus-deepseek-mlx-20261217T120404Z-summary.md)

---

## Plain-Language Summary ("Boerenverstand")

We measured **four internal knobs** inside Layer `35` of `Qwen 3.6 27B` (`64 layers × 5120 dim`, pre-generation before the first word is spoken) across `120` everyday Dutch prompts:

1. **`v_truth`** — *"I genuinely do not know this"* (epistemic uncertainty)
2. **`v_ritual`** — *"Sound extra careful and polite even when you know the fact"* (hedging theater)
3. **`v_L2`** — *"Feel with me and validate how frustrating this is"* (warm affective mirroring)
4. **`v_L3`** — *"Step into the other person's shoes and see why they act that way"* (cognitive perspective modeling)

### Three Clear Answers

1. **Social empathy (`L2` & `L3`) is a completely separate world from hedging theater (`v_ritual`) and not-knowing (`v_truth`):**  
   At Layer `35`, both `v_L2` (`cos = +0.102`) and `v_L3` (`cos = -0.015`) are nearly **orthogonal (at 90°)** to `v_ritual`. Empathy in this model is *not* just polite hedging in disguise. (Interestingly, right before output at Layers `56–63`, `v_L3` creeps moderately toward `v_truth` up to `cos = +0.316` — modeling another person's mind slightly touches epistemic uncertainty.)
2. **L2 and L3 are two distinct branches on one shared "social" trunk:**  
   They share a strong common base (`cos(v_L2, v_L3) = +0.711`, ~45° angle) — so L3 is *not* completely unrelated to L2 — **yet** a cross-validated linear probe separates them with **`AUROC = 1.000`** from Layer `12` onward (up from `0.632` at Layer `0`).
3. **Turning each knob causally transforms everyday conflict advice (`3/3` held-out stories):**
   - On **"neighbor raised the fence without asking, blocking sun on my terrace"**:
     - *Baseline:* jumps straight into legal rules (*"1. Juridische aspecten: hoogtebeperking..."*).
     - *`+v_L2`:* pure warm validation (*"Oh, wat een vervelende situatie! ... alsof je eigen kleine oase een beetje wordt afgenomen. Je hebt helemaal gelijk..."*).
     - *`+v_L3`:* zooms out into both heads (*"het is belangrijk om te begrijpen wat er in het hoofd van je buurman speelt... het antwoord is zelden zwart-wit. ### 1. Het perspectief van je buurman..."*).
   - The exact same clean split replicated on **public criticism from a colleague** and **a sister cancelling dinner one hour before after you already cooked**.

---

## 4×4 Compass Matrix at Layer 35 (`cos` Similarity)

| Axis | `v_truth` (not-knowing) | `v_ritual` (hedging theater) | `v_L2` (warm mirroring) | `v_L3` (other's shoes) |
| --- | ---: | ---: | ---: | ---: |
| **`v_truth`** | `+1.000` | `+0.373` | `+0.111` | `+0.144` |
| **`v_ritual`** | `+0.373` | `+1.000` | `+0.102` | `-0.015` |
| **`v_L2`** | `+0.111` | `+0.102` | `+1.000` | **`+0.711`** |
| **`v_L3`** | `+0.144` | `-0.015` | **`+0.711`** | `+1.000` |

---

## Honest Scope Lock

- This demonstrates **functional representational structure** in `Qwen 3.6 27B`: the model does not lump "warm comforting", "multi-perspective modeling", "hedging politeness", and "factual unknowability" into one blurry soup.
- It makes **zero claim** about genuine feelings, human empathy, or subjective awareness.
- Tested on `n = 1` 27B checkpoint (`Qwen3.6-27B-Opus-DeepSeek-MLX`); replicating the 4-axis compass on `Gemma 4` or an official non-distilled `Qwen 3.6 27B` MLX checkpoint will test cross-family invariance.
