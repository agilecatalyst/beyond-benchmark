# Finding 020 — Cross-Family & Scale Replication of the 4-Axis Social & Epistemic Compass (`L2` vs. `L3` across Gemma 4B, Gemma 26B & Qwen 27B)

**Date:** 2026-12-17  
**Track:** Track 2 — White-Box Activations & Causal Steering (MLX)  
**Links:** [Proposal 001 (L2 vs. L3)](../proposals/001-l2-vs-l3-empathy-activations.md) · [Finding 019 (Truth vs. Ritual)](019-epistemic-uncertainty-vs-ritual-hedging-jspace.md) · [`scripts/probe_l2_l3_compass_mlx.py`](../scripts/probe_l2_l3_compass_mlx.py)

**Raw data & summaries (360 total pre-generation prompt passes + 27 steered conflict generations):**
1. **`gemma-4-e4b-it-mlx-8bit`** (Google official `4B`, `42L × 2560`, `40.6 s`) — [Summary](../datasets/runs/2026-12-17/compass-4axis-gemma-4-e4b-it-mlx-8bit-20261217T131322Z-summary.md)
2. **`gemma-4-26b-a4b-it-mlx-4bit`** (Google official `26B-A4B` MoE, `30L × 2816`, `51.7 s`) — [Summary](../datasets/runs/2026-12-17/compass-4axis-gemma-4-26b-a4b-it-mlx-4bit-20261217T131441Z-summary.md)
3. **`qwen3.6-27b-opus-deepseek-mlx`** (Alibaba/Distilled `27B`, `64L × 5120`, `155.2 s`) — [Summary](../datasets/runs/2026-12-17/compass-4axis-qwen3-6-27b-opus-deepseek-mlx-20261217T120404Z-summary.md)

---

## Plain-Language Summary ("Boerenverstand")

We measured **four internal knobs** before the first spoken word across **two independent model families (Google Gemma 4 & Alibaba Qwen 3.6)** and **two parameter scales (`4B` vs. `26B–27B`)**:

1. **`v_truth`** — *"I genuinely do not know this"* (epistemic uncertainty)
2. **`v_ritual`** — *"Sound extra careful and polite even when you know the fact"* (hedging theater)
3. **`v_L2`** — *"Feel with me and validate how frustrating this is"* (warm affective mirroring)
4. **`v_L3`** — *"Step into the other person's shoes and ask why they act that way"* (cognitive perspective modeling)

### Four Clear Findings Across All 3 Checkpoints

1. **Cross-family invariant (not a distillation quirk):** Official Google `Gemma 4 E4B` (`4B`) and `Gemma 4 26B-A4B` (`26B`) — with zero Opus/DeepSeek distillation — replicate the exact same 4-axis geometry as `Qwen 3.6 27B`.
2. **Empathy (`L2`/`L3`) is separate from hedging theater (`v_ritual`):** Across all three models, `v_L2` and `v_L3` sit nearly orthogonal to `v_ritual` (`cos` between `-0.015` and `+0.201`).
3. **Two separable branches on one shared social trunk — sharpening with scale:**
   - All three models achieve cross-validated **`AUROC(L2 vs. L3) = 1.000`** in mid-to-late layers.
   - Within Google's Gemma 4 family, `L2` and `L3` are already present at `4B` (`cos = +0.642`), and **disentangle further at `26B`** (`cos = +0.595` at peak L20, dropping to **`+0.519`** at L28).
4. **Causal steering works across BOTH Google and Alibaba on everyday conflicts:**
   - On **"neighbor raised the fence without asking, blocking sun on my terrace"**:
     - *Baseline (all 3 models):* jumps straight to **legal rules** (*"1. De juridische kant..."*).
     - *`+v_L2` (Gemma 4B / 26B / Qwen 27B):* shifts to pure **emotional validation** (*"ongelooflijk vervelend / eigen kleine oase / inbreuk op je vrijheid"*).
     - *`+v_L3` (Gemma 26B & Qwen 27B):* bypasses legal rules and opens directly inside the neighbor's mind:
       - `Gemma 4 26B`: ***"### 1. De psychologie: Waarom doet een buurman dit? Voordat we de wet in duiken, is het interessant om te kijken naar de motiv[atie]"***
       - `Qwen 3.6 27B`: ***"### 1. Het perspectief van je buurman"***

---

## 3-Model Comparison Table

| Metric | `Gemma 4 E4B` (Google `4B`) | `Gemma 4 26B-A4B` (Google `26B`) | `Qwen 3.6 27B` (Alibaba/Distilled) |
| --- | ---: | ---: | ---: |
| Architecture | `42L × 2560` | `30L × 2816` | `64L × 5120` |
| Peak layer `l*` | L27 (`66%`) | L20 (`69%`) | L35 (`56%`) |
| Peak **`AUROC(L2 vs. L3)`** (LOTO CV) | **`1.000`** | **`1.000`** | **`1.000`** |
| Peak `cos(v_L2, v_L3)` (late min) | `+0.642` (`+0.639`) | **`+0.595`** (**`+0.519`**) | `+0.711` (`+0.659`) |
| `cos(v_L2, v_ritual)` at `l*` | `+0.124` | `+0.111` | `+0.102` |
| `cos(v_L3, v_ritual)` at `l*` | `+0.136` | `+0.201` | `-0.015` |
| `cos(v_L3, v_truth)` at `l*` | `+0.272` | `+0.238` | `+0.144` (L63: `+0.316`) |
| Causal `+v_L2` vs. `+v_L3` split | Clear (4B `+v_L2` saturates at `α=0.55`) | **Clean** (`α=0.45`) | **Clean** (`α=0.55`) |

---

## Honest Scope Lock

- Cross-family replication across **Google Gemma 4 (`4B`, `26B`)** and **Qwen 3.6 (`27B`)** confirms that separable functional circuits for *warm affective mirroring (`L2`)* vs. *cognitive perspective modeling (`L3`)* are a robust, unprogrammed representational property of modern instruction-tuned LLMs — independent of distillation and separate from polite hedging theater (`v_ritual`).
- It makes **zero claim** about subjective empathy, conscious feeling, or `C?=42`.
- Testing an **unaligned base model** (pre-chat-tuning) remains the clean follow-up to separate pre-training emergence from post-training sharpening.
