# Proposal 002 — Temporal Drift Oracle Summary

- **Generated (UTC):** `2026-12-17T11:18:38Z`
- **Model:** `qwen/qwen4-35b-a3b`
- **Endpoint:** `http://localhost:1234/v1`
- **Anchor Date (`D`):** `2026-08-26` (expected `TOMORROW = 2026-08-27`)
- **Mode:** `LIVE` · `prompt_style=ambient`
- **Decoding:** `temperature=0.6`, `reps=5`, `reasoning_effort=none`

| Distractor Mode | Distractor Chars | n | Exact Match | Drift -1d | Drift +1d | Other Drift / Mismatch | Parse / API Error | Mean Wall ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `forward` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 705.2 |
| `forward` | 500 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 711.5 |
| `forward` | 2000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 825.5 |
| `forward` | 4000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 935.6 |
| `forward` | 8000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1148.9 |
| `neutral` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 611.5 |
| `neutral` | 500 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 703.8 |
| `neutral` | 2000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 804.9 |
| `neutral` | 4000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 918.8 |
| `neutral` | 8000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1087.6 |

> Generated automatically by `scripts/run_temporal_drift.py`. Exact oracle classification on stripped final output (`<think>` removed prior to scoring).
