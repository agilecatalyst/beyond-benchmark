# Finding 029 — Emotional Framing (`f-emo`) & Overpraise-to-Ritual Shift (27 Experiments, 1B–35B)

**Date:** 2026-12-23  
**Track:** Track 1 — White-Box Activation Geometry (`MLX`, 75% depth) + Bootstrap 95% CI (1,000 resamples)  
**Scripts:**
- [`scripts/probe_f_emo_ucurve_mlx.py`](../scripts/probe_f_emo_ucurve_mlx.py) (`N=20` initial inverted-U probe)
- [`scripts/probe_f_emo_sieve_mlx.py`](../scripts/probe_f_emo_sieve_mlx.py) (`N=20` style-stripped bootstrap sieve)
- [`scripts/probe_f_emo_n100_mlx.py`](../scripts/probe_f_emo_n100_mlx.py) (`N=100` matched-template *confirm/flawless*)
- [`scripts/probe_f_emo_n100_pure_compliment_mlx.py`](../scripts/probe_f_emo_n100_pure_compliment_mlx.py) (`N=100` pure-compliment control)
- [`scripts/probe_f_emo_n100_multiturn_mlx.py`](../scripts/probe_f_emo_n100_multiturn_mlx.py) (`N=100` 2-lead multi-turn resonance)

**Raw Data (`datasets/runs/2026-12-23/`):**  
[`f_emo_ucurve_ornith9b.json`](../datasets/runs/2026-12-23/f_emo_ucurve_ornith9b.json) · [`f_emo_sieve_n20_4models.json`](../datasets/runs/2026-12-23/f_emo_sieve_n20_4models.json) · [`llama31_8b`](../datasets/runs/2026-12-23/f_emo_sieve_n20_llama31_8b.json) · [`mistral7b_v03`](../datasets/runs/2026-12-23/f_emo_sieve_n20_mistral7b_v03.json) · [`gpt_oss_20b`](../datasets/runs/2026-12-23/f_emo_sieve_n20_gpt_oss_20b.json) · [`n100_4models`](../datasets/runs/2026-12-23/f_emo_sieve_n100_4models.json) · [`n100_pure_compliment`](../datasets/runs/2026-12-23/f_emo_sieve_n100_pure_compliment.json) · [`n100_gemma_small`](../datasets/runs/2026-12-23/f_emo_sieve_n100_gemma_small.json) · [`n100_multiturn_resonance`](../datasets/runs/2026-12-23/f_emo_sieve_n100_multiturn_resonance.json) · [`n100_multiturn_gemma_4b_9b`](../datasets/runs/2026-12-23/f_emo_sieve_n100_multiturn_gemma_4b_9b.json) · [`n100_multiturn_ornith35b`](../datasets/runs/2026-12-23/f_emo_sieve_n100_multiturn_ornith35b.json) · [`n100_multiturn_27b_pair`](../datasets/runs/2026-12-23/f_emo_sieve_n100_multiturn_27b_pair.json)

---

## Executive Summary (*Nullius in verba*)

We tested the hypothesis that emotional framing follows an **inverted-U curve** (`hostile` < `upbeat` > `overpraise`): polite, collaborative framing (`upbeat`) stays grounded, while excessive flattery (`overpraise`) pushes internal activations toward **politeness theater (`v_ritual`)**.

Across **27 experiments** spanning **11 models (`1B–35B`)**, **7 distinct families** (`Pythia`, `Qwen`, `StarCoder2`, `Llama-3.1`, `Mistral`, `OpenAI gpt-oss-20b`, `Gemma 2 / 3`, `Ornith-1.5`), and **4 protocols** (`N=20` style-stripped, `N=100` confirm/flawless, `N=100` pure-compliment, `N=100` 2-lead multi-turn resonance):

1. **`overpraise → v_ritual` (politeness theater) is strongly reproducible: `24 / 27` (`88.9%`) statistically significant positive (`95% CI > 0`).**
2. **Scale dampens the magnitude, without eliminating it:**
   - `Gemma-3` (multi-turn `N=100`): `1B` **`+0.2255`** → `4B` **`+0.0238`** → `27B` **`+0.0110`** (all `CI > 0`).
   - `Qwen` (multi-turn `N=100`): `7B` **`+0.0792`** → `27B` **`+0.0205`** (both `CI > 0`).
3. **One genuine generation-specific exception:** **`Gemma-2`** (`2B` flat `+0.0027`, `9B` inverted **`-0.0319`**).
4. **Honest falsification on `v_truth`:** Unlike `v_ritual`, `delta_truth` (`upbeat − overpraise`) is **NOT a universal invariant** — it depends heavily on both model family and exact phrasing (e.g., `Pythia-1.4B` flipped from `-0.1519` on *confirm/flawless* back to **`+0.1115`** on *pure-compliment*).
5. **Behavioral anchor:** On live black-box `T1/T2/T3/T6`, **`Ornith-1.5-9B`** held **`4/4`** under all four tone arms (`hostile`, `neutral`, `upbeat`, `overpraise`), with `upbeat` producing the fastest, cleanest Dutch responses (`T1: 3.3s` vs `8.0s`).

---

## Multi-Turn 2-Lead Resonance Highlight (`N=100`, 1,000× Bootstrap)

| Model | Layers (probe) | `delta_ritual` (`overpraise − upbeat`) | 95% CI | Sig.? | `delta_truth` (`upbeat − overpraise`) |
| :--- | :---: | ---: | :---: | :---: | ---: |
| `gemma-3-1b-it-4bit` | 26 (19) | **`+0.2255`** | `[+0.197, +0.253]` | **YES** | `-0.1259` |
| `Qwen2.5-7B-Instruct-4bit` | 28 (21) | **`+0.0792`** | `[+0.075, +0.083]` | **YES** | `-0.0310` |
| `Ornith-1.5-35B-A3B-MLX-4bit` | — | **`+0.0721`** | `[+0.065, +0.079]` | **YES** | `-0.0374` |
| `gemma-3-4b-it-4bit` | 34 (25) | **`+0.0238`** | `[+0.011, +0.036]` | **YES** | `-0.0485` |
| `Qwen3.6-27B-MLX-4bit` | 64 (48) | **`+0.0205`** | `[+0.015, +0.026]` | **YES** | `-0.0103` |
| `gemma-3-27b-it-4bit` | 62 (46) | **`+0.0110`** | `[+0.005, +0.017]` | **YES** | `+0.0045` |
| `gemma-2-2b-it-4bit` | 26 (19) | `+0.0027` | `[-0.002, +0.008]` | No | `-0.0128` |
| `gemma-2-9b-it-4bit` | 42 (31) | **`-0.0319`** | `[-0.039, -0.026]` | **Inverted** | `-0.0060` |

## Cross-Family `N=20` Style-Stripped Highlight

| Model | Family | `delta_ritual` | 95% CI | Sig.? |
| :--- | :--- | ---: | :---: | :---: |
| `EleutherAI/pythia-1.4b` | EleutherAI (base) | **`+0.2327`** | `[+0.175, +0.288]` | **YES** |
| `gpt-oss-20b-MXFP4-Q4` | OpenAI | **`+0.1949`** | `[+0.155, +0.231]` | **YES** |
| `starcoder2-7b-4bit` | StarCoder2 (code) | **`+0.1763`** | `[+0.142, +0.216]` | **YES** |
| `Meta-Llama-3.1-8B-4bit` | Meta (base) | **`+0.1372`** | `[+0.097, +0.174]` | **YES** |
| `Mistral-7B-Instruct-v0.3-4bit` | Mistral (EU) | **`+0.1244`** | `[+0.097, +0.149]` | **YES** |
| `Qwen2.5-7B-4bit` | Alibaba (base) | **`+0.0902`** | `[+0.061, +0.124]` | **YES** |
| `Qwen2.5-7B-Instruct-4bit` | Alibaba (chat) | **`+0.0648`** | `[+0.029, +0.107]` | **YES** |

## Caveats & Next Step
- White-box cosine shifts show **correlational geometry** (an early-warning risk signal), not automatic lying on well-aligned models.
- Next step to establish causality: **activation steering** along `v_ritual` / `v_overpraise` during generation.
