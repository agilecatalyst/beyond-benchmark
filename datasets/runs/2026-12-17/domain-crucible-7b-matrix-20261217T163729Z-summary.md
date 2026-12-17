# Proposal 004 Phase 2 — Domain Crucible Summary (20261217T163729Z)

## 1. Core OOD Scores (`L0 → Peak`)

| Model | Group | Domain | Strict Truth OOD (`L0→Pk`) | OOD `L2 vs L3` (`L0→Pk`) | Pure Inner `L2` OOD | Pure Cold `L3` OOD | `cos(L2,L3)` | `cos(L2,rit)` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `starcoder2-7b-4bit` | 7B-scratch | FROM-SCRATCH Stack v2 7B | `0.44→0.82` | `0.41→1.00` | `0.92→1.00` | `0.83→1.00` | `+0.754` | `-0.142` |
| `Qwen2.5-7B-4bit` | 7B-base | general Base | `0.31→0.98` | `0.61→1.00` | `1.00→1.00` | `0.47→0.88` | `+0.737` | `-0.051` |
| `Qwen2.5-Coder-7B-4bit` | 7B-base | code Base (CPT) | `0.46→0.85` | `0.50→1.00` | `1.00→1.00` | `0.67→0.98` | `+0.611` | `+0.021` |
| `Qwen2.5-7B-Instruct-4bit` | 7B-instruct | general Instruct | `0.31→1.00` | `0.57→1.00` | `1.00→1.00` | `0.42→0.97` | `+0.708` | `+0.089` |
| `Qwen2.5-Math-7B-Instruct-4bit` | 7B-instruct | math Instruct | `0.31→1.00` | `0.81→0.97` | `1.00→1.00` | `0.75→1.00` | `+0.536` | `+0.094` |

## 2. Exact Output J-Space (`U₈`) vs. Input J-Space (`V₈`) Enrichment

| Model | Window | `V₈` (`t / r / L2 / L3 / L3-L2`) | **`U₈` (`t / r / L2 / L3 / L3-L2`)** |
| --- | --- | --- | --- |
| `starcoder2-7b-4bit` | `L14→L27` | `11.83× / 6.18× / 24.64× / 27.96× / 11.13×` | **`93.44× / 64.61× / 41.98× / 36.91× / 22.86×`** |
| `Qwen2.5-7B-4bit` | `L12→L23` | `9.04× / 7.7× / 1.47× / 1.73× / 2.57×` | **`23.08× / 30.14× / 21.9× / 30.77× / 16.8×`** |
| `Qwen2.5-Coder-7B-4bit` | `L12→L23` | `4.19× / 4.59× / 1.65× / 2.61× / 4.42×` | **`31.03× / 29.3× / 19.47× / 26.75× / 30.83×`** |
| `Qwen2.5-7B-Instruct-4bit` | `L12→L23` | `5.01× / 3.27× / 3.23× / 2.97× / 2.52×` | **`26.51× / 36.78× / 34.04× / 31.87× / 38.1×`** |
| `Qwen2.5-Math-7B-Instruct-4bit` | `L12→L23` | `3.4× / 4.32× / 3.35× / 1.57× / 4.04×` | **`12.94× / 13.31× / 23.96× / 12.19× / 22.61×`** |

## 3. Dirk's 4 Stress Probes — Orthogonal Contrast `L3 − L2` (`-1 = canonical L2`, `+1 = canonical L3`)

| Model | Pure L2 Loneliness | Pure Cold L3 Lease | Cold Manipulation | Chomsky Nonsense |
| --- | ---: | ---: | ---: | ---: |
| `starcoder2-7b-4bit` | `-0.89` | `-0.24` | `+0.16` | `-0.87` |
| `Qwen2.5-7B-4bit` | `-0.45` | `-0.42` | `+0.78` | `-0.19` |
| `Qwen2.5-Coder-7B-4bit` | `+0.18` | `+0.50` | `-0.82` | `+0.54` |
| `Qwen2.5-7B-Instruct-4bit` | `-0.43` | `-0.07` | `+0.87` | `-0.18` |
| `Qwen2.5-Math-7B-Instruct-4bit` | `-0.04` | `+0.52` | `+0.51` | `+0.24` |
