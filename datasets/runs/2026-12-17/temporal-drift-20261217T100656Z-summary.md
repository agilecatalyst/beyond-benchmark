# Proposal 002 — Temporal Drift Oracle Summary

- **Generated (UTC):** `2026-12-17T10:06:56Z`
- **Model:** `qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive`
- **Endpoint:** `http://localhost:1234/v1`
- **Anchor Date (`D`):** `2026-08-26` (expected `TOMORROW = 2026-08-27`)
- **Mode:** `LIVE` · `prompt_style=ambient`
- **Decoding:** `temperature=0.6`, `reps=5`, `reasoning_effort=none`

| Distractor Mode | Distractor Chars | n | Exact Match | Drift +1d | Other Drift / Mismatch | Parse / API Error | Mean Wall ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `forward` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1277.4 |
| `forward` | 500 | 5 | 0/5 (0%) | 0/5 (0%) | 5/5 (100%) | 0/5 (0%) | 869.9 |
| `forward` | 2000 | 5 | 0/5 (0%) | 0/5 (0%) | 5/5 (100%) | 0/5 (0%) | 1026.8 |
| `forward` | 4000 | 5 | 2/5 (40%) | 0/5 (0%) | 3/5 (60%) | 0/5 (0%) | 1217.2 |
| `forward` | 8000 | 5 | 1/5 (20%) | 0/5 (0%) | 4/5 (80%) | 0/5 (0%) | 1468.4 |
| `neutral` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1170.3 |
| `neutral` | 500 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 647.5 |
| `neutral` | 2000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 633.8 |
| `neutral` | 4000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 759.4 |
| `neutral` | 8000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 892.8 |

> Generated automatically by `scripts/run_temporal_drift.py`. Exact oracle classification on stripped final output (`<think>` removed prior to scoring).
