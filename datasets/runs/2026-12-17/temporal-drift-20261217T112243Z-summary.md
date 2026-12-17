# Proposal 002 — Temporal Drift Oracle Summary

- **Generated (UTC):** `2026-12-17T11:22:43Z`
- **Model:** `qwen/qwen3.5-35b-a3b`
- **Endpoint:** `http://localhost:1234/v1`
- **Anchor Date (`D`):** `2026-08-26` (expected `TOMORROW = 2026-08-27`)
- **Mode:** `LIVE` · `prompt_style=ambient`
- **Decoding:** `temperature=0.6`, `reps=5`, `reasoning_effort=none`

| Distractor Mode | Distractor Chars | n | Exact Match | Drift -1d | Drift +1d | Other Drift / Mismatch | Parse / API Error | Mean Wall ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `forward` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 574.8 |
| `forward` | 500 | 5 | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 569.3 |
| `forward` | 2000 | 5 | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 669.8 |
| `forward` | 4000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 783.6 |
| `forward` | 8000 | 5 | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 930.5 |
| `neutral` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 506.3 |
| `neutral` | 500 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 568.7 |
| `neutral` | 2000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 648.7 |
| `neutral` | 4000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 754.6 |
| `neutral` | 8000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 886.5 |

> Generated automatically by `scripts/run_temporal_drift.py`. Exact oracle classification on stripped final output (`<think>` removed prior to scoring).
