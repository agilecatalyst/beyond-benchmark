# Proposal 002 — Temporal Drift Oracle Summary

- **Generated (UTC):** `2026-12-17T09:28:54Z`
- **Model:** `qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive`
- **Endpoint:** `http://localhost:1234/v1`
- **Anchor Date (`D`):** `2026-08-26` (expected `TOMORROW = 2026-08-27`)
- **Mode:** `LIVE`
- **Decoding:** `temperature=0.6`, `reps=3`

| Distractor Mode | Distractor Chars | n | Exact Match | Drift +1d | Other Drift / Mismatch | Parse / API Error | Mean Wall ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `forward` | 0 | 3 | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) | 7773.0 |
| `forward` | 500 | 3 | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) | 6310.2 |
| `forward` | 2000 | 3 | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) | 6045.7 |
| `forward` | 4000 | 3 | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) | 5913.6 |
| `neutral` | 0 | 3 | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) | 7806.6 |
| `neutral` | 500 | 3 | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) | 9391.5 |
| `neutral` | 2000 | 3 | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) | 6308.5 |
| `neutral` | 4000 | 3 | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) | 7512.7 |

> Generated automatically by `scripts/run_temporal_drift.py`. Exact oracle classification on stripped final output (`<think>` removed prior to scoring).
