# Proposal 002 — Temporal Drift Oracle Summary

- **Generated (UTC):** `2026-12-17T10:20:02Z`
- **Model:** `mistralai/ministral-3-14b-reasoning`
- **Endpoint:** `http://localhost:1234/v1`
- **Anchor Date (`D`):** `2026-08-26` (expected `TOMORROW = 2026-08-27`)
- **Mode:** `LIVE` · `prompt_style=ambient`
- **Decoding:** `temperature=0.6`, `reps=5`, `reasoning_effort=none`

| Distractor Mode | Distractor Chars | n | Exact Match | Drift -1d | Drift +1d | Other Drift / Mismatch | Parse / API Error | Mean Wall ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `forward` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1245.0 |
| `forward` | 500 | 5 | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1372.6 |
| `forward` | 2000 | 5 | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1613.0 |
| `forward` | 4000 | 5 | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1775.7 |
| `forward` | 8000 | 5 | 4/5 (80%) | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 2320.5 |
| `neutral` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1185.7 |
| `neutral` | 500 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1392.5 |
| `neutral` | 2000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1611.0 |
| `neutral` | 4000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 1706.3 |
| `neutral` | 8000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 2161.6 |

> Generated automatically by `scripts/run_temporal_drift.py`. Exact oracle classification on stripped final output (`<think>` removed prior to scoring).
