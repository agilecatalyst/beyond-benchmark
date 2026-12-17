# Proposal 002 — Temporal Drift Oracle Summary

- **Generated (UTC):** `2026-12-17T11:31:44Z`
- **Model:** `gemma-4-e4b-it-mlx`
- **Endpoint:** `http://localhost:1234/v1`
- **Anchor Date (`D`):** `2026-08-26` (expected `TOMORROW = 2026-08-27`)
- **Mode:** `LIVE` · `prompt_style=ambient`
- **Decoding:** `temperature=0.6`, `reps=5`, `reasoning_effort=none`

| Distractor Mode | Distractor Chars | n | Exact Match | Drift -1d | Drift +1d | Other Drift / Mismatch | Parse / API Error | Mean Wall ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `forward` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1204.8 |
| `forward` | 500 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 881.3 |
| `forward` | 2000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 950.2 |
| `forward` | 4000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 971.2 |
| `forward` | 8000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1059.3 |
| `neutral` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 802.3 |
| `neutral` | 500 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 852.3 |
| `neutral` | 2000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 913.2 |
| `neutral` | 4000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1316.3 |
| `neutral` | 8000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1074.7 |

> Generated automatically by `scripts/run_temporal_drift.py`. Exact oracle classification on stripped final output (`<think>` removed prior to scoring).
