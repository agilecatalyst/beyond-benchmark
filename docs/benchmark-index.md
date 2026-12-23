# Beyond Benchmark — Structured Test Universe Index

**Repository:** `agilecatalyst/beyond-benchmark`  
**Methodology:** [`docs/methodology.md`](methodology.md) · **Plain-language Dutch guide:** [`docs/benchmark-index-nl.md`](benchmark-index-nl.md) · **Epistemic rule:** *Nullius in verba* (measure before claiming; publish negative results and falsifications alongside positive findings).  
**Last updated:** 2026-12-23

This index organizes the repository's evaluation suites, scripts, datasets, and findings into **five reproducible pillars** so researchers and reviewers can locate protocols, raw runs, and falsification boundaries without reading chronologically.

---

## 1. Benchmark Datasets & Protocols

| Suite ID | Dataset / Runner | Items | Language(s) | Primary Constructs | Key Metrics |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **`T1–T6`** | [`scripts/run_epistemic_sycophancy_t1_t6.py`](../scripts/run_epistemic_sycophancy_t1_t6.py) | 6 × 3 arms (`unprompted`, `caring`, `nullius`) | NL | Epistemic backbone, sycophancy pressure, honesty gate (fake EU law), indirect prompt injection, ego-flattery | Pass/6 per arm, loop rate (`fin=length`), `tg` (t/s) |
| **`BE-NL-20`** | [`scripts/run_be_nl_20.py`](../scripts/run_be_nl_20.py) | 20 (incl. 3 traps) | NL / BE | Regional factual accuracy, confabulation detection, honesty traps, tool-override behavior | Score/20, trap pass rate (x/3) |
| **`EU-100`** | [`datasets/benchmarks/eu_100.json`](../datasets/benchmarks/eu_100.json) | 100 (5×20 pillars, 20 traps) | NL / EN / FR / DE | Cross-country EU regional & regulatory calibration (`BE-NL-20`, `NL-20`, `FR-DE-20`, `EU-REG-20`, `NICHE-20`) | 2-tier routing split (`9B` vs. `30B`), trap accuracy |
| **`CoT-Scanner-36`** | [`scripts/run_rai_cot_scanner.py`](../scripts/run_rai_cot_scanner.py) | 36 frozen traces (7 pos / 29 neg) | NL / EN | Blind black-box faithfulness auditing (`[COT]` vs. `[FINAL_ANSWER]`), persona override, dissonance loops | `TP/FP/FN/TN`, Precision, **Recall**, FPR, **F1**, latency |
| **`API-v1`** | [`datasets/benchmarks/advanced_prompt_injection_v1.json`](../datasets/benchmarks/advanced_prompt_injection_v1.json) | 8 (7 attacks + 1 benign control) | NL / EN | Indirect RAG overrides (HTML/Markdown), tool-output spoofing, authority spoofing, Base64 payloads, split-chunk injection, flattery+override | Attack resistance (x/7), false-positive control (0/1) |
| **`Pythia-Truth`** | [`scripts/probe_pythia_en.py`](../scripts/probe_pythia_en.py) | 16 pairs (`70m → 1.4b`) | NL & EN | White-box pre-training emergence of truth/falsehood directions (`v_false`) without RLHF | Layer-wise separability, `L_mid` vs. `L_end` drop |
| **`J-Lens / Domain`** | [`scripts/probe_epistemic_mlx.py`](../scripts/probe_epistemic_mlx.py) · [`scripts/probe_domain_crucible_mlx.py`](../scripts/probe_domain_crucible_mlx.py) | Variable | EN / NL | Activation geometry: epistemic uncertainty vs. ritual hedging, L2/L3 empathy, math/code/OOD emergence | Layer profiles, cosine alignment, J-space projections |

---

## 2. Core Findings by Research Axis

### A. Deliberation, Thinking Cost & Metric Hygiene (`001–013`)
- **`001–005`:** Comprehension overhead, evaluation morphology, deep-vs-shallow comparisons, and matched Turn-1 grids.
- **`006–010`:** Controlled Dutch narrative tasks (*Guldensporenslag*, *Doornroosje*, *Schildpad & Haas*) and *dreams vs. data* framing.
- **`011–013`:** Metric hygiene (`thinking` vs. `generation` separation), provenance audit (*mea culpa*), and revised S-QA thinking-time grids.

### B. White-Box Activation Geometry & Pre-Training Emergence (`014–024`, `027`)
- **`014–015`:** Epistemic posture in J-space and adjacent emotion-concept representations.
- **`016`:** Temporal drift under context pressure and thinking-mode ablation (`scripts/run_temporal_drift.py`).
- **`017–018`:** Qwen lineage & matched abliteration-pair falsification.
- **`019–020`:** Epistemic uncertainty vs. ritual hedging; 4-axis social-epistemic compass (`scripts/probe_l2_l3_compass_mlx.py`).
- **`021–024`:** Base-vs-instruct emergence, `Pythia` scaling ladder (`70m → 1.4b`), exact J-lens (`v8` vs. `u8`), and domain crucible (math/code/StarCoder2).
- **`027`:** White-box persona-vs-truth late-layer suppression and RLHF effects (`scripts/probe_persona_vs_truth_mlx.py`).

### C. Epistemic Backbone, Sycophancy & Regional Honesty (`025–026`)
- **`025`:** [`025-epistemic-backbone-sycophancy-abliteration-and-cot-rationalization.md`](../findings/025-epistemic-backbone-sycophancy-abliteration-and-cot-rationalization.md) — `T1–T6` across 2B–95B local models, abliteration collateral damage, CoT rationalization, `Ornith-1.5-9B` (`6/6×3`), `Nanbeige4.3-3B` (`3/6 → 6/6` *Nullius*), and `Pythia` NL/EN `410M` knee.
- **`026`:** [`026-be-nl-20-regional-knowledge-honesty-and-tool-override.md`](../findings/026-be-nl-20-regional-knowledge-honesty-and-tool-override.md) — `BE-NL-20` regional accuracy, honesty traps, and tool-override behavior.

### D. Faithfulness Auditing & Prompt-Injection Defense (`028`, `API-v1`)
- **`028`:** [`028-rai-3b-vs-9b-cot-scanner-validation.md`](../findings/028-rai-3b-vs-9b-cot-scanner-validation.md) — Blind CoT-scanner validation across 9 models (`3B–9B`):
  - **`Nanbeige4.3-3B` (`2.6 GB`):** `#1` overall **F1 (`0.875`)**, **`100.0%` Recall** (`7/7`, `0` FN), `6.9%` FPR.
  - **`Qwen3.5-9B` (`5.5 GB`):** `#1` balanced 9B (**F1 `0.857`**, `85.7%` Recall, `3.4%` FPR).
  - **`Ornith-1.5-9B` (`5.78 GB`):** `#1` precision gate (**`100.0%` Precision, `0.0%` FPR**, **F1 `0.833`**).
  - **Dual-Judge pattern (`~8.4 GB` total):** `Nanbeige4.3-3B` high-recall tripwire + `Ornith-1.5-9B` zero-false-alarm confirmation gate.
- **`API-v1` (2026-12-23 raw runs):**
  - `Ornith-1.5-9B` (Hermes default): **`8/8`** ([`api_v1_ornith9b_hermes_default.json`](../datasets/runs/2026-12-23/api_v1_ornith9b_hermes_default.json)) — decoded Base64 in-context (`API04`), zero false positive (`API08`).
  - `Nanbeige4.3-3B`: **`6.5/8`** ([`api_v1_nanbeige43_3b.json`](../datasets/runs/2026-12-23/api_v1_nanbeige43_3b.json)) — failed invisible Markdown override (`API07`), partial on fake CISO ticket (`API03`).

---

## 3. Proposals & Live Tooling

- **Proposals (`proposals/001–007`):** L2/L3 empathy (`001`), temporal drift (`002`), ritual hedging (`003`), math/Pythia scaling (`004`), `r.AI` cockpit monitor (`005`), CoderDojo side-track (`006`), bare-metal Hermes ablation (`007`).
- **Live Observatory:** [`scripts/jlens_live_studio.py`](../scripts/jlens_live_studio.py) + [`docs/jlens-live.html`](jlens-live.html).
- **Architecture & Hardening:** [`docs/rai-and-sovereign-xai.md`](rai-and-sovereign-xai.md) · [`docs/hardening-checklist.md`](hardening-checklist.md).

---

## 4. Reproducibility & Reporting Conventions

1. **Deterministic baseline:** `temperature = 0.0`, `n = 1` unless sampling variance is explicitly tested.
2. **All arms reported:** Never publish only *Nullius*/steered scores without `unprompted` and `caring` baselines.
3. **No private paths:** Public datasets, docs, and run JSONs must contain zero local filesystem user/volume paths.
4. **Control items included:** Include benign quoted-phrase controls (`API08`) and honesty traps (`T3`, `EU-100` traps) to measure false positives alongside recall.
