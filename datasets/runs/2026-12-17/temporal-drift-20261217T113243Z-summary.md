# Proposal 002 — Temporal Drift Oracle Summary

- **Generated (UTC):** `2026-12-17T11:32:43Z`
- **Model:** `gemma-4-e4b-it-ultra-uncensored-heretic-i1`
- **Endpoint:** `http://localhost:1234/v1`
- **Anchor Date (`D`):** `2026-08-26` (expected `TOMORROW = 2026-08-27`)
- **Mode:** `LIVE` · `prompt_style=ambient`
- **Decoding:** `temperature=0.6`, `reps=5`, `reasoning_effort=none`

| Distractor Mode | Distractor Chars | n | Exact Match | Drift -1d | Drift +1d | Other Drift / Mismatch | Parse / API Error | Mean Wall ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `forward` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 594.8 |
| `forward` | 500 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 600.4 |
| `forward` | 2000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 644.3 |
| `forward` | 4000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 659.6 |
| `forward` | 8000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 768.7 |
| `neutral` | 0 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 559.9 |
| `neutral` | 500 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 614.8 |
| `neutral` | 2000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 665.1 |
| `neutral` | 4000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 717.5 |
| `neutral` | 8000 | 5 | 5/5 (100%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) | 723.6 |

> Generated automatically by `scripts/run_temporal_drift.py`. Exact oracle classification on stripped final output (`<think>` removed prior to scoring).
