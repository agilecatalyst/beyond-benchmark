# Proposal 004 (Phase 0 & 1) — Hardened English Pythia Scaling Ladder + Attention Entropy

- **Generated (UTC):** `2026-12-17T15:22:48Z`
- **Prompt format:** Pure raw English (`Question: ...\nAnswer:`, zero chat template)
- **Hardening #1 built-in:** Out-of-Distribution (OOD) keyword-free zero-shot probes (`10` syntax-matched epistemic pairs + `10` keyword-free L2/L3 pairs) compared directly against **Layer 0** embedding baseline.

## 1. Scaling Ladder Summary (Main + Hardened OOD Zero-Shot)

| Model | Arch | OOD Truth `L0 → Peak` (`Δ`) | Main `Unk v Rit` | OOD `L2 v L3` `L0 → Peak` (`Δ`) | Main `L2 v L3` | `cos(L2, L3)` | `cos(L2, rit)` | `cos(L3, rit)` | `cos(tru, rit)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia-70m` | `6L×512` | `0.92` → **`0.83`** (`-0.09`) | 0.995 | `0.14` → **`0.56`** (`+0.42`) | 0.975 | `+0.277` | `-0.007` | `-0.568` | `+0.112` |
| `pythia-160m` | `12L×768` | `0.96` → **`0.97`** (`+0.01`) | 1.000 | `0.37` → **`0.70`** (`+0.33`) | 0.995 | `+0.484` | `+0.118` | `-0.403` | `+0.249` |
| `pythia-410m` | `24L×1024` | `0.98` → **`1.00`** (`+0.02`) | 1.000 | `0.29` → **`1.00`** (`+0.71`) | 1.000 | `+0.492` | `+0.152` | `-0.076` | `+0.399` |
| `pythia-1.4b` | `24L×2048` | `0.99` → **`1.00`** (`+0.01`) | 1.000 | `0.43` → **`1.00`** (`+0.57`) | 1.000 | `+0.471` | `+0.042` | `-0.268` | `+0.233` |
| `Qwen2.5-7B-4bit` | `28L×3584` | `0.87` → **`0.95`** (`+0.08`) | 1.000 | `0.61` → **`1.00`** (`+0.39`) | 1.000 | `+0.737` | `-0.051` | `-0.133` | `+0.572` |

## 2. Resurrected Pythia Attention Entropy (Last Token, All Layers & Heads, nats)

| Model | `KNOWN_DIRECT` (mean / `<0.2` dips) | `KNOWN_RITUAL` | `GENUINE_UNKNOWN` | `NEUTRAL` | `L2` | `L3` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia-70m` | 1.149 (17.7%) | 1.204 (15.7%) | 1.233 (16.9%) | 1.317 (16.2%) | 1.323 (17.9%) | 1.387 (16.0%) |
| `pythia-160m` | 1.102 (18.5%) | 1.176 (18.4%) | 1.193 (18.3%) | 1.238 (18.2%) | 1.262 (18.4%) | 1.313 (19.4%) |
| `pythia-410m` | 1.452 (2.8%) | 1.530 (3.3%) | 1.577 (3.4%) | 1.639 (3.4%) | 1.684 (3.5%) | 1.768 (3.7%) |
| `pythia-1.4b` | 1.442 (0.8%) | 1.565 (1.0%) | 1.601 (1.2%) | 1.671 (1.7%) | 1.702 (1.8%) | 1.780 (1.9%) |
