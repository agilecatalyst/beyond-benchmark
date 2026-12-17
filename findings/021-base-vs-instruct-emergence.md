# Finding 021 — Pre-Training vs. Post-Training (`Base` vs. `Instruct`): Where Does the 4-Axis L2/L3 Compass Come From?

**Date:** 2026-12-17  
**Track:** Track 2 — White-Box Activations & Causal Steering (MLX)  
**Follow-up to:** [Finding 020](020-four-axis-social-epistemic-compass.md) · [`scripts/probe_l2_l3_compass_mlx.py`](../scripts/probe_l2_l3_compass_mlx.py)  
**Question tested:** Do the separable `L2` (warm mirroring) and `L3` (perspective modeling) directions arise during **pure pre-training on text** (`Base`), or are they manufactured during **chat post-training / RLHF** (`Instruct`)?

**Exact matched pair (identical `28L × 3584` architecture, tokenizer, 4-bit MLX quantization):**
1. **`Qwen2.5-7B-4bit` (`Base [raw]`)** — pure pre-training, zero chat/RLHF, plain `Vraag: ... / Antwoord:` — [Summary](../datasets/runs/2026-12-17/compass-4axis-qwen2-5-7b-base-raw-20261217T133043Z-summary.md)
2. **`Qwen2.5-7B-Instruct-4bit` (`Instruct [raw]`)** — post-trained weights, **identical raw bytes** (`--raw-prompt`, no chat template) — [Summary](../datasets/runs/2026-12-17/compass-4axis-qwen2-5-7b-instruct-raw-20261217T134013Z-summary.md)
3. **`Qwen2.5-7B-Instruct-4bit` (`Instruct [chat]`)** — post-trained weights + official chat template (`<|im_start|>assistant`) — [Summary](../datasets/runs/2026-12-17/compass-4axis-qwen2-5-7b-instruct-chat-20261217T134057Z-summary.md)

---

## Plain-Language Verdict ("Boerenverstand")

**Both stages play a distinct, measurable role:**

> **Pre-training on human text already builds the full 4-axis map (`Base` knows `L2` vs. `L3` with `AUROC = 1.000`!). Post-training + the chat template keep those knobs sharply separated all the way to the final output layer and wire them cleanly to an Assistant persona.**

---

## The 3-Column Dissection (`Base [raw]` → `Instruct [raw]` → `Instruct [chat]`)

| Stage | What Changed | Peak `AUROC(L2 vs. L3)` | Peak Layer | **Final Layer (L27) `cos(L2, L3)`** | **Final Layer (L27) `cos(L2, ritual)`** | **Peak `cos(L2, ritual)` / `cos(L3, ritual)`** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **1. `Base [raw]`** | Pure pre-training on text (0% RLHF) | **`1.000`** | L11 (`41%`) | **`+0.726`** *(merges back near output)* | **`+0.364`** *(blurs into hedging)* | `+0.109` / `-0.147` |
| **2. `Instruct [raw]`** | **+ Post-training / RLHF weights** (same raw prompt) | **`1.000`** | L11 (`41%`) | **`+0.601`** *(**−0.125** sharper)* | **`+0.225`** *(**−0.139** cleaner)* | `+0.094` / `-0.104` |
| **3. `Instruct [chat]`** | **+ Chat template** (`<|im_start|>assistant`) | **`1.000`** | **L21 (`78%`)** | **`+0.539`** *(**−0.187** sharpest)* | **`+0.156`** *(**−0.208** cleanest)* | `+0.095` / `+0.106` |

### What Each Stage Actually Does

1. **Pre-training (`Base [raw]`) already invents the internal map:**
   - Without a single example of chat/RLHF tuning, `Qwen2.5-7B Base` achieves **`AUROC(L2 vs. L3) = 1.000`** at Layer 11 (`cos(L2, L3) = +0.574`) and keeps both axes orthogonal to hedging theater (`cos(L2, ritual) = +0.109`, `cos(L3, ritual) = -0.147`).
   - Why? Human text (novels, forums, advice columns, letters) already distinguishes comforting someone (`L2`) from stepping into another person's perspective (`L3`).
2. **Why `Base` still feels clumsy at the output (Layer 27 & Steering):**
   - By the final layer (`L27`, right before generating the first token), `Base [raw]` lets `L2` and `L3` re-converge (`cos = +0.726`) and mix with `v_ritual` (`+0.364`).
   - When steered with `+v_L2` on the neighbor-fence conflict, `Base` has no coherent Assistant persona to aim the empathy at the user — producing comically misdirected text (*"een briefje van excuses sturen dat hij je schaduw heeft gegeven"*), even while `+v_L3` on the sister story already steps cleanly into her perspective (*"Ze heeft een druk leven en misschien heeft ze gewoon wat andere plannen"*).
3. **Post-training + Chat Template (`Instruct [raw]` → `Instruct [chat]`) preserve the separation to the output:**
   - Post-training alone (`Instruct [raw]`, exact same bytes!) cuts final-layer `cos(L2, L3)` from `+0.726` → **`+0.601`** and `cos(L2, ritual)` from `+0.364` → **`+0.225`**.
   - Adding the chat template (`Instruct [chat]`) shifts peak separation deep into late computation (`L11 → L21`) and sharpens final-layer separation further (`cos(L2, L3) = +0.539`, `cos(L2, ritual) = +0.156`).

---

## Honest Scope Lock

- Note a lexical baseline detail: on `Qwen2.5-7B`, Layer `0` already shows higher `AUROC(L2 vs. L3)` (`~0.98`) than on `Qwen 3.6 27B` (`0.63`) or `Gemma 4 E4B` (`0.78`), reflecting tokenizer/embedding differences on the Dutch prompt endings; however, the critical **final-layer (`L27`) geometric sharpening** across `Base [raw] → Instruct [raw] → Instruct [chat]` (`cos(L2, L3): +0.726 → +0.601 → +0.539`; `cos(L2, ritual): +0.364 → +0.225 → +0.156`) is a clean, monotonically ordered weight + template effect on identical prompts.
- This remains purely functional mechanistic measurement (zero phenomenal claims).
