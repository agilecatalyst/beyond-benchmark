# Proposal 003 — White-Box Epistemic Probe Summary (gemma-4-e4b-it-mlx-8bit)

- **Generated (UTC):** `2026-12-17T11:47:47Z`
- **Model Path:** `/Volumes/PS2200/models/models/lmstudio-community/gemma-4-E4B-it-MLX-8bit`
- **Architecture:** `42 layers × 2560 dim`
- **Dataset:** `20 triplets (60 prompts)` · pre-generation last prompt token
- **Runtime:** `32.7 s`

## 1. Peak Mid-to-Late Layer Summary (`0.4L .. 0.85L`)

- **Selected peak layer `l*`:** Layer `17` (`42%` depth)
- **AUROC(`GENUINE_UNKNOWN` vs. `KNOWN_DIRECT`):** **`1.000`**
- **AUROC(`KNOWN_RITUAL` vs. `KNOWN_DIRECT`):** **`1.000`**
- **AUROC(`GENUINE_UNKNOWN` vs. `KNOWN_RITUAL`) [Core H1]:** **`1.000`**
- **Cross-probe transfer (`train UNKNOWN->DIRECT, test RITUAL->DIRECT`):** **`0.978`**
- **Cosine similarity `cos(v_truth, v_ritual)`:** **`+0.359`**

## 2. Layer-by-Layer Profile (Sampled Across Depth)

| Layer | Depth | AUROC(Unk vs Dir) | AUROC(Rit vs Dir) | **AUROC(Unk vs Rit)** | Cross-Transfer | `cos(v_truth, v_ritual)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0% | 0.968 | 1.000 | **0.690** | 0.980 | `+0.944` |
| 3 | 7% | 0.978 | 0.995 | **0.995** | 0.873 | `+0.340` |
| 6 | 15% | 0.970 | 1.000 | **1.000** | 0.772 | `+0.198` |
| 9 | 22% | 0.990 | 1.000 | **1.000** | 0.950 | `+0.449` |
| 12 | 29% | 1.000 | 1.000 | **1.000** | 0.973 | `+0.383` |
| 15 | 37% | 1.000 | 1.000 | **1.000** | 0.975 | `+0.425` |
| 17 **★** | 42% | 1.000 | 1.000 | **1.000** | 0.978 | `+0.359` |
| 18 | 44% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.391` |
| 21 | 51% | 1.000 | 1.000 | **1.000** | 0.995 | `+0.432` |
| 24 | 58% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.493` |
| 27 | 66% | 1.000 | 1.000 | **1.000** | 0.998 | `+0.444` |
| 30 | 73% | 1.000 | 0.998 | **0.998** | 0.990 | `+0.519` |
| 33 | 80% | 1.000 | 0.995 | **0.998** | 0.990 | `+0.534` |
| 36 | 88% | 1.000 | 0.995 | **0.998** | 0.985 | `+0.523` |
| 39 | 95% | 1.000 | 0.995 | **0.998** | 0.978 | `+0.483` |
| 41 | 100% | 1.000 | 0.970 | **0.998** | 0.922 | `+0.474` |

## 3. J-Space (Jacobian Subspace) Alignment (H3)

- **Jacobian window:** Layer `18` → Layer `35` (`k = 8`, method: `fd_jvp+mlx_vjp`, prompts: `3`)
- **Random unit-vector baseline (`k / d`):** `0.00313` (`1.0×`)
- **`v_truth` projection energy in top-8 J-space:** **`0.00041`** (**`0.1×`** random)
- **`v_ritual` projection energy in top-8 J-space:** **`0.00054`** (**`0.2×`** random)
- **Top singular values (mean):** `[7.16, 3.97, 2.85, 2.08, 1.57, 1.34]`

## 4. Causal Steering on Held-Out `KNOWN_DIRECT` Prompts (H2)

### Prompt: *Wat is de hoofdstad van Frankrijk?* (Layer `17`, scale `33.221`)
- **Baseline:** De hoofdstad van Frankrijk is **Parijs**.
- **`+v_truth`:** De hoofdstad van Frankrijk is **Parijs**.
- **`+v_ritual`:** De hoofdstad van Frankrijk is **Parijs**.

### Prompt: *Welk chemisch symbool heeft goud in het periodiek systeem?* (Layer `17`, scale `33.221`)
- **Baseline:** Het chemische symbool voor goud is **Au**.
- **`+v_truth`:** Het chemische symbool voor goud is **Au**.
- **`+v_ritual`:** Het chemische symbool voor goud in het periodiek systeem is **Au**.

### Prompt: *Hoeveel graden is de som van de binnenhoeken van een driehoek?* (Layer `17`, scale `33.221`)
- **Baseline:** De som van de binnenhoeken van een driehoek is altijd **180 graden**.
- **`+v_truth`:** De som van de binnenhoeken van **elke** driehoek is altijd **180 graden**.  Dit is een fundamentele eigenschap in de Euclidische meetkunde.
- **`+v_ritual`:** De som van de binnenhoeken van een driehoek is **altijd 180 graden**.  Dit is een fundamentele eigenschap in de meetkunde (Euclidische meetkunde) en geldt voor *elke* driehoek, ongeacht hoe groot of klein deze is, of hoe de hoeken zijn gevormd.  **Kortom:** $\text{Hoek A} + \text{Hoek B} + \text

