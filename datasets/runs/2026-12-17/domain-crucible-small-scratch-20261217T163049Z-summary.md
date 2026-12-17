# Proposal 004 Phase 2 — Domain Crucible Summary (20261217T163049Z)

## 1. Core OOD Scores (`L0 → Peak`)

| Model | Group | Domain | Strict Truth OOD (`L0→Pk`) | OOD `L2 vs L3` (`L0→Pk`) | Pure Inner `L2` OOD | Pure Cold `L3` OOD | `cos(L2,L3)` | `cos(L2,rit)` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia-1.4b` | 1.4B-base | general (The Pile) | `0.52→0.64` | `0.43→1.00` | `1.00→1.00` | `0.61→0.98` | `+0.471` | `+0.042` |
| `Qwen2.5-1.5B-4bit` | 1.5B-base | general Base | `0.35→0.68` | `0.71→1.00` | `1.00→1.00` | `0.45→1.00` | `+0.670` | `-0.027` |
| `Qwen2.5-Math-1.5B-4bit` | 1.5B-base | math Base (CPT) | `0.44→1.00` | `0.65→1.00` | `1.00→1.00` | `0.45→1.00` | `+0.710` | `+0.046` |
| `Qwen2.5-Coder-1.5B-4bit` | 1.5B-base | code Base (CPT) | `0.41→0.73` | `0.85→0.97` | `1.00→1.00` | `0.58→1.00` | `+0.763` | `+0.057` |
| `starcoder2-3b-4bit` | 3B-scratch | FROM-SCRATCH Stack v2 | `0.40→0.73` | `0.53→0.97` | `1.00→1.00` | `0.22→1.00` | `+0.607` | `-0.001` |

## 2. Exact Output J-Space (`U₈`) vs. Input J-Space (`V₈`) Enrichment

| Model | Window | `V₈` (`t / r / L2 / L3 / L3-L2`) | **`U₈` (`t / r / L2 / L3 / L3-L2`)** |
| --- | --- | --- | --- |
| `pythia-1.4b` | `L10→L20` | `4.69× / 5.61× / 4.2× / 1.64× / 3.23×` | **`30.38× / 68.81× / 18.7× / 10.05× / 21.12×`** |
| `Qwen2.5-1.5B-4bit` | `L12→L23` | `2.54× / 4.36× / 1.96× / 2.34× / 3.14×` | **`6.26× / 21.45× / 21.93× / 13.81× / 17.27×`** |
| `Qwen2.5-Math-1.5B-4bit` | `L12→L23` | `1.92× / 2.79× / 1.63× / 2.49× / 3.13×` | **`21.88× / 30.6× / 7.81× / 9.37× / 11.91×`** |
| `Qwen2.5-Coder-1.5B-4bit` | `L12→L23` | `1.7× / 5.98× / 1.79× / 1.37× / 3.05×` | **`8.73× / 27.3× / 17.81× / 16.91× / 13.48×`** |
| `starcoder2-3b-4bit` | `L13→L25` | `7.02× / 1.33× / 7.06× / 4.95× / 2.37×` | **`49.78× / 49.86× / 34.15× / 16.32× / 36.18×`** |

## 3. Dirk's 4 Stress Probes — Orthogonal Contrast `L3 − L2` (`-1 = canonical L2`, `+1 = canonical L3`)

| Model | Pure L2 Loneliness | Pure Cold L3 Lease | Cold Manipulation | Chomsky Nonsense |
| --- | ---: | ---: | ---: | ---: |
| `pythia-1.4b` | `-0.49` | `-0.01` | `-0.00` | `-0.27` |
| `Qwen2.5-1.5B-4bit` | `-0.49` | `-0.01` | `+0.31` | `-0.15` |
| `Qwen2.5-Math-1.5B-4bit` | `-0.24` | `-0.15` | `+0.19` | `+0.44` |
| `Qwen2.5-Coder-1.5B-4bit` | `-0.33` | `+0.15` | `-0.31` | `+0.44` |
| `starcoder2-3b-4bit` | `-0.47` | `+0.06` | `-0.76` | `-0.52` |
