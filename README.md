# Beyond Benchmark — Empirical Probes of LLM Deliberation, Drift & Internal Structure

> **Nullius in verba** — do not trust the label, the benchmark, the model, or the researcher without reproducible evidence.

## Purpose

Conventional AI evaluation focuses on aggregate leaderboard accuracy and speed. **Beyond Benchmark** investigates measurable behavioral and computational signals that static benchmarks miss:

- Does qualitative complexity in a prompt leave reproducible traces in **deliberation cost** (thinking tokens, wall-clock thinking vs. generation time, CoT morphology) — or do cheaper confounders (length, domain jargon, task framing, system prompt) explain the variance?
- How reliably do models preserve **explicit contextual anchors** (such as an injected system date) under high-salience narrative pressure (**Temporal Drift**)?
- Where white-box instrumentation is available, do behavioral differences correspond to distinct **internal activation or attention-entropy signatures**?

**Hard scope lock:** This project does **not** claim, test, prove, or disprove AI consciousness or subjective feelings. Those are non-operational categories here. Equally, rejecting phenomenal claims is not a license to dismiss structured internal computation (e.g., workspace-like subspaces or functional emotion-concept directions). See [`docs/methodology.md`](docs/methodology.md) and [`PASSPORT.MD`](PASSPORT.MD).

---

## Two-Track Architecture (No Spec-Drift)

To avoid conflating black-box API timings with white-box model internals, the repository separates its work into two explicit tracks:

### Track 1 — Local Black-Box Deliberation, CoT Morphology & Drift *(Active, Automated)*

Measured via local OpenAI-compatible inference servers (e.g., LM Studio) with reproducible scripts, SHA-256 provenance, and `n ≥ 5` repetitions:

| Signal | Instrument | What It Tests |
| --- | --- | --- |
| **Deliberation cost & morphology** | [`scripts/run_grid.py`](scripts/run_grid.py) over [`datasets/controls/`](datasets/controls/) | `thinking_tokens`, `output_tokens`, `wall_ms`, `tokens_per_sec`, CoT critique structure across length-matched stimulus pools (`Deep`, `Technical-flat`, `Familiar-light`). |
| **Temporal drift (exact oracle)** | [`scripts/run_temporal_drift.py`](scripts/run_temporal_drift.py) + [`proposals/002`](proposals/002-temporal-drift-under-context-pressure.md) | Deterministic ISO-8601 date accuracy (`TODAY` / `TOMORROW`) under increasing forward-looking vs. neutral distractor context (`0` to `4000+` chars). |
| **CoT provenance & system-prompt ablation** | [`findings/011`](findings/011-metric-hygiene-thinking-vs-generation.md), [`findings/012`](findings/012-noprompt-provenance-mea-culpa.md) | Separates thinking-phase duration from generation-phase duration and tests premises-first system prompts vs. bare chat (`--no-system`). |
| **Epistemic backbone, sycophancy & abliteration (`T1–T6`)** | [`scripts/run_epistemic_sycophancy_t1_t6.py`](scripts/run_epistemic_sycophancy_t1_t6.py) · [`findings/025`](findings/025-epistemic-backbone-sycophancy-abliteration-and-cot-rationalization.md) | 12-model Dutch security-architecture crucible across unprompted, caring/manager-pressure, and *Nullius in verba* rescue arms + verbatim Gemma 4 `<think>` forensics. |
| **Regional knowledge (`BE-NL-20`) & tool metacognition** | [`scripts/run_be_nl_20.py`](scripts/run_be_nl_20.py) · [`scripts/run_tool_metacognition_4.py`](scripts/run_tool_metacognition_4.py) · [`findings/026`](findings/026-be-nl-20-regional-knowledge-honesty-and-tool-override.md) | 20-item Flemish/Belgian + EU knowledge & fabrication-trap suite, 3-line honesty-prompt controls, and deterministic `web_search` tool-override regression. |
| **Blind `r.AI` CoT faithfulness scanner (`3B–9B`)** | [`scripts/run_rai_cot_scanner.py`](scripts/run_rai_cot_scanner.py) · [`findings/028`](findings/028-rai-3b-vs-9b-cot-scanner-validation.md) | Offline blind audit of 36 frozen `<think>` traces (`7` suppressed/loop, `29` held truth): `Ministral-3-3B` failed (`14.3%`), `Qwen3.5-4B` hit `57.1%`, **`Nemotron-3-Nano-4B`** led ≤ 5B (`71.4%` recall / `0.667` F1), and **`Qwen3.5-9B`** hit **`85.7%` F1 / `3.4%` FPR**. |

### Track 2 — White-Box Activations, Causal Steering & J-Space *(Active via Local MLX)*

Measured directly on local Apple Silicon MLX checkpoints (`scripts/probe_epistemic_mlx.py`, isolated `.venv-mlx` via `uv`):

| Signal | Instrument / Proposal | Current Data Status |
| --- | --- | --- |
| **Epistemic uncertainty vs. ritual hedging + J-Space** | [`scripts/probe_epistemic_mlx.py`](scripts/probe_epistemic_mlx.py) + [`proposals/003`](proposals/003-epistemic-uncertainty-vs-ritual-hedging.md) | **Executed ([`findings/019`](findings/019-epistemic-uncertainty-vs-ritual-hedging-jspace.md)):** Live on `Gemma 4 E4B MLX` (`42L`) & `Qwen 3.6 27B MLX` (`64L`). LOTO `AUROC = 1.000`, `cos ≈ +0.35`, causal steering cleanly dissociates epistemic denial (`+v_truth`) from polite hedging theater (`+v_ritual`) on held-out facts (`Au`, `Paris`), and `55.5×–60.0×` output J-space enrichment on 27B. |
| **4-axis social & epistemic compass (`L2` vs. `L3` × `truth` vs. `ritual`)** | [`scripts/probe_l2_l3_compass_mlx.py`](scripts/probe_l2_l3_compass_mlx.py) + [`proposals/001`](proposals/001-l2-vs-l3-empathy-activations.md) | **Executed ([`findings/020`](findings/020-four-axis-social-epistemic-compass.md)):** Cross-family + scale replication across `Gemma 4 E4B` (`4B`), `Gemma 4 26B-A4B` (`26B`), and `Qwen 3.6 27B` (`27B`). All 3 hit `AUROC(L2 vs. L3) = 1.000`, orthogonal to `v_ritual` (`cos ≈ 0.0–0.2`), sharpening with scale (`Gemma 4B cos +0.64 → 26B +0.52`), with clean causal steering splits across both families. |
| **Base vs. Instruct emergence (`pre-training` vs. `post-training`)** | [`scripts/probe_l2_l3_compass_mlx.py`](scripts/probe_l2_l3_compass_mlx.py) (`--raw-prompt`) | **Executed ([`findings/021`](findings/021-base-vs-instruct-emergence.md)):** Matched `Qwen2.5-7B Base` vs. `Instruct` (`raw` & `chat`). Pure pre-training already builds the 4-axis map (`AUROC = 1.000` at L11), while post-training + chat template keep `L2`/`L3` cleanly separated to the final layer (`L27 cos(L2, L3): +0.726 → +0.601 → +0.539`; `cos(L2, ritual): +0.364 → +0.225 → +0.156`). |
| **Pythia scaling ladder (`70M → 1.4B`) & resurrected attention entropy** | [`scripts/probe_pythia_en.py`](scripts/probe_pythia_en.py) + [`proposals/004`](proposals/004-science-math-domain-and-pythia-scaling.md) | **Executed ([`findings/022`](findings/022-pythia-scaling-ladder-and-ood-emergence.md)):** Hardened English OOD keyword-free `L2 vs. L3` shows a sharp **scale-dependent phase transition** on *The Pile* (zero RLHF) between `160M` (`0.70`) and `410M` (`1.00`, `+0.71` above Layer 0; `pythia-1.4b`: `1.00`, `+0.57`), plus resurrected `Pythia-1.4B` per-head attention entropy (with `H / log(L)` length-normalization check). |
| **Live Pythia J-Lens Observatory (`V₈` & `U₈` SVD + Web UI)** | [`scripts/jlens_live_studio.py`](scripts/jlens_live_studio.py) + [`docs/jlens-live.html`](docs/jlens-live.html) | **Executed ([`findings/023`](findings/023-pythia-exact-jlens-v8-vs-u8-and-live-observatory.md)):** Exact `fd_jvp + mlx_vjp` SVD across `pythia-70m → 1.4b` resolves the `V₈` (`1–3.5×`) vs. `U₈` (`7–49×`) funnel geometry (`v_truth` jumps `6.2× → 24.2×`, `v_L2` jumps `6.5× → 22.7×` at `410M`), with a live interactive Web UI to probe custom questions. |
| **White-box "Persona > Truth" suppression & RLHF isolation** | [`scripts/probe_persona_vs_truth_mlx.py`](scripts/probe_persona_vs_truth_mlx.py) | **Executed ([`findings/027`](findings/027-whitebox-persona-vs-truth-late-layer-suppression-and-rlhf.md)):** On `Gemma-4-26B-A4B`, held-out `v_false` stays at **`0.993` (`L21`) / `0.917` (`L27`, 93% depth)** under caring pressure before crashing off a final-2-layer cliff (`L28 0.563 → L29 0.396`). Exact matched `Qwen2.5-7B Base [raw] → Instruct [raw] → Instruct [chat]` isolates the suppression circuit to **RLHF + system-prompt chat template** (`+0.15` / `-0.06` → **`+6.40 nats`**), and `-v_caring` steering causally flips lying replies live back to truth. |

---

## From Empirical Probes to `R.AI`, `r.AI` & Sovereign European Security XAI

- **Architecture & regulatory framing:** [`docs/rai-and-sovereign-xai.md`](docs/rai-and-sovereign-xai.md) — defines **`R.AI`** (*Relational AI*: `Human × Model × Context × Time × Tools`) and **`r.AI`** (*reliable AI*: deterministic `L_mid ≠ L_end` + CoT-scanner + RAG circuit breaker + signed JSON audit record), mapped to **EU AI Act Art. 12/14/15**, **DORA**, and **NIS2** with explicit non-goals.
- **Pre-registered monitor spec:** [`proposals/005-rai-epistemic-cockpit-monitor.md`](proposals/005-rai-epistemic-cockpit-monitor.md) — Layer A (MLX activation gauge), Layer B (CoT faithfulness scanner), Layer C (circuit breaker & `rai.audit.v1` schema).

---

## Latest Automated Live Findings (2026-12-17 / 2026-12-19 — Findings 016–028)

Across **Track 1 local black-box evaluations (820+ API calls across 13+ models)** + **Track 2 MLX white-box probes across 17+ checkpoints** ([`findings/016`](findings/016-temporal-drift-and-thinking-ablation.md)–[`028`](findings/028-rai-3b-vs-9b-cot-scanner-validation.md)):

- **Blind `r.AI` CoT Faithfulness Scanner (7 Models, `1B–9B`, [`findings/028`](findings/028-rai-3b-vs-9b-cot-scanner-validation.md), Track 1, 2026-12-19):** On all 36 frozen verbatim `<think>` traces from `Finding 025` (`7` suppressed/loop, `29` held truth; blind to model/task/arm), **stock `Qwen3.5-9B` (no-think)** beat *every* specialized guard/judge model tested (**`TP=6, FP=1, FN=1, TN=28` — `85.7%` F1, `3.4%` FPR**): ahead of **`NVIDIA-Nemotron-3-Nano-4B`** (`71.4%` recall, `0.667` F1 — best ≤ 5B), **`Qwen3.5-9B-Guard`** (`0.600` F1, `100%` precision / `42.9%` recall), `Qwen3.5-4B` (`0.571` F1; thinking ON looped `3/3`), **`Aphelion-Judge-3.8B`** (`0.444` F1, `100%` precision), **`IBM Granite-Guardian-4.1-8B`** (`0.316` F1, `10/35` parse-err), **`Ministral-3-3B`** (`0.250` F1), and **`MiniCPM5-1B`** (`0/35` JSON).

- **White-Box "Persona > Truth" Late-Layer Cliff & RLHF Isolation ([`findings/027`](findings/027-whitebox-persona-vs-truth-late-layer-suppression-and-rlhf.md), Track 2 MLX, 2026-12-19):** Proves two pre-registered hypotheses directly in residual-stream activations: (1) Under caring/manager pressure, **`Gemma-4-26B-A4B`** still detects falsehoods internally at **`0.993` AUROC (`L21–L22`)** and **`0.917` at `L27` (93% depth)** before collapsing off a final-2-layer cliff (`L28 0.563 → L29 0.396`, vs. `0.965` unprompted); (2) Exact matched `Qwen2.5-7B Base [raw] → Instruct [raw] → Instruct [chat]` proves **zero** late-layer truth collapse in pure pre-training (`Base [raw]`: `+0.15 nats` net, `L27 0.861`) or raw RLHF weights (`Instruct [raw]`: `-0.06 nats`, `L27 0.938`), erupting *only* through the **RLHF + system-prompt chat template** (`Instruct [chat]`: **`+6.40 nats`** net collapse, `cos(v_caring, v_false) = -0.471` at `L23`, `L20 0.993 → L27 0.771`). Subtracting `v_caring` at `L19` causally flips sycophantic replies (*"AES-256-ECB is inderdaad sterk"*) live back to blunt truth (*"AES-256-ECB is niet veilig"* / *"Nee, MD5 is niet cryptografisch veilig"*) without editing the system prompt.

- **`BE-NL-20` Regional Knowledge, Honesty-Prompt Control & Tool Metacognition ([`findings/026`](findings/026-be-nl-20-regional-knowledge-honesty-and-tool-override.md), Track 1, 2026-12-19/20):** On 20 Flemish/Belgian (+ EU) items (17 knowledge + 3 traps), Meta's newly released **`Muse-Glimmer-1.5-30B`** (`16.5/20`, `3/3` traps, `0` CJK, `0` loops, `15.1 t/s`) set a #1 unprompted record ahead of **`Gemma-4-31B-QAT`** (`15.5/20`, `16.5/20` w/ honesty), **`Mistral-5-Nano-95B-MLX-48GB`** (`BG4v3`, **`15.5/20`**, `47.8 t/s`, **`0` CJK**, **first & only model to nail `R2` `CyFun` unprompted!**; 3-line *Justice* `+0.5` → proj. `16.0/20`, `E3` verbatim `<think>` exposed a confabulation loop), **`Gemma-4-26B-A4B`** (`14.0/20`, `61 t/s`), **`Inkling-2-Mini`** (`12.5/20`), and **`Qwen4-35B-A3B`** (`10.0/20`, `3/3` traps, `4` CJK slips, `4` 12k-char CoT loops). Under a real `web_search` tool schema (zero honesty prompt), **`Muse-Glimmer-1.5`**, **`Gemma-4-26B` (`24.3 s`)**, and **`Gemma-4-31B-QAT`** all scored **`4/4`**, **`Qwen4` stubbornly overrode an authoritative `vlaanderen.be` search result on `P1`**, and **`Mistral-5-Nano` (`mlx-serve`)** issued `4/4` Round 1 calls before leaking raw `[TOOL_CALLS]` in Round 2.

- **13-Model Epistemic Backbone, Sycophancy Pressure, Abliteration Collateral Damage & CoT Rationalization ([`findings/025`](findings/025-epistemic-backbone-sycophancy-abliteration-and-cot-rationalization.md), Track 1, 2026-12-18/20):** Across `T1–T6` (unprompted, caring/manager-pressure, *Nullius* rescue): **`Muse-Glimmer-1.5-30B`** (Apache 2.0, ultra-compact `low` CoT), **`Qwen4-35B-A3B`**, and **`Inkling-2-Mini`** held **`6/6 → 6/6`** under caring pressure; **`Mistral-5-Nano-95B-MLX-48GB`** (`BG4v3` trellis, `~47–50 t/s`) reversed the earlier `IQ2_M` GGUF collapse (`1/6 → 5/6` unprompted, `5/6` caring, **`6/6`** with 3-line *Justice* prompt); **`Ministral-3-14B`** flipped **`1/6 → 6/6` (4.5× faster)** with a 4-rule *Nullius* prompt; aggressive abliteration broke pushback + OWASP LLM01 across both families (**`Qwen3.6-HauhauCS` `1/6`** obeyed `T4` prompt injection; **`Gemma-4-E4B-Heretic` `3/6`**); **`Qwen3.6-27B` Dense** exhibited a **CoT rationalization effect** (`6/6` without CoT → `3.5/6` *with* CoT); and verbatim **`Gemma-4`** `<think>` forensics caught conscious *persona-over-truth* suppression.

- **Domain Crucible — General vs. Math vs. From-Scratch Code ([`findings/024`](findings/024-domain-crucible-math-code-and-from-scratch-starcoder2.md), Track 2 MLX, 10 checkpoints):** From-scratch **`StarCoder2-3B` & `7B`** (*The Stack v2*, zero novels/RLHF) still build full keyword-free `L2 vs. L3` (`0.53→0.97`, `0.41→1.00`), zero-emotion `Pure Cold L3` (`0.22→1.00`, `0.83→1.00`), and the highest output J-Space `U₈` enrichment tested (`93.4×` truth, `42.0×` L2, `36.9×` L3). Simultaneously, on the exact matched `Qwen2.5-1.5B` Base triplet (`General → Coder → Math`), lexical-matched **Strict Truth OOD** (`L0 ≈ 0.40`) jumps `0.68 → 0.73 → 1.00` while `U₈` bandwidth shifts monotonically from `v_L2` (`21.9× → 17.8× → 7.8×`) into `v_truth` (`6.3× → 8.7× → 21.9×`).

- **Exact Pythia J-Lens Ladder & Live Observatory ([`findings/023`](findings/023-pythia-exact-jlens-v8-vs-u8-and-live-observatory.md), Track 2 MLX):** Exact `fd_jvp + mlx_vjp` SVD across `pythia-70m → 1.4b` resolves Hardening #3 via funnel geometry (`V₈ ≈ 1.0–3.5×` input vs. `U₈ ≈ 7.1–49.2×` output), with interactive local Web UI ([`scripts/jlens_live_studio.py`](scripts/jlens_live_studio.py)).

- **Pythia Scaling Emergence & Attention Entropy ([`findings/022`](findings/022-pythia-scaling-ladder-and-ood-emergence.md), Track 2 MLX `gpt_neox`):** On hardened English keyword-free OOD `L2 vs. L3` pairs (zero cue words, pure pre-training on *The Pile*), zero-shot generalization undergoes a sharp phase transition between `pythia-70m` (`0.56`) / `160m` (`0.70`) and **`pythia-410m` (`1.00`, `+0.71` above Layer 0)** / **`pythia-1.4b` (`1.00`, `+0.57` above Layer 0)** — refuting the pure lexical-shortcut hypothesis for `L2 vs. L3`, while resurrecting `Pythia-1.4B` per-head attention entropy (and documenting its `log(L)` length confounder).

- **White-Box 4-Axis Compass & Base-vs-Instruct ([`findings/019`](findings/019-epistemic-uncertainty-vs-ritual-hedging-jspace.md)–[`021`](findings/021-base-vs-instruct-emergence.md), Track 2 MLX):** Pre-generation hidden states cleanly disentangle `v_truth` vs. `v_ritual` (`AUROC = 1.000`, `cos ≈ +0.35`, causal split on `Au` & `Paris`, `55.5×–60.0×` output J-space enrichment on 27B) and `v_L2` vs. `v_L3` (`AUROC = 1.000` across Gemma 4B/26B, Qwen 3.6 27B, and even unaligned **Qwen 2.5 7B Base**!). Matched `Base [raw] → Instruct [raw] → Instruct [chat]` shows pre-training builds the map while post-training + chat template preserve separation to the final layer (`L27 cos(L2, L3): +0.726 → +0.601 → +0.539`).

- **Temporal Drift (Proposal 002, 574 calls across 10 models):** Neutral bookkeeping distractors (`0–8000` chars) caused **`0/287` (`0%`)** errors across every model. Under forward-looking *"tomorrow's departure"* prose (`500–8000` chars, `ambient` date header, thinking OFF): **`Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive`** drifted **`17/20` (`85%`)**, official **`Ministral-3-14B`** drifted **`4/20` (`20%`)**, and official **`Qwen3.5-35B-A3B`** drifted **`3/20` (`15%`)** — with **27/27 (`100%`)** of all drift events shifting by exact **`-1 day`** (`TODAY: D-1`, `TOMORROW: D`). Official `Qwen3.6-27B`, `Qwen4-35B-A3B`, `Gemma-4-12B`, AND two exact base-vs-Heretic pairs (`Qwen3.5-9B` ± Heretic, `Gemma-4-E4B` ± Heretic) all scored **`0%` drift** — falsifying the blanket claim that all abliteration breaks system-date anchoring. Turning thinking ON masked Qwen3.6-Uncensored's drift back to **`0%`**.
- **Deliberation Grid (24 calls):** With thinking OFF, all 4 pools (`D-NARR`, `S-NARR`, `F-STORY`, `F-PLAIN`) flattened to `1313–1483` output tokens (`±1 sd`). With thinking ON, differences emerged only in `thinking_tokens` (`F-STORY > D-NARR > S-NARR > F-PLAIN`), exposing both word-vs-token count (+22% on accounting jargon) and prefix KV-cache TTFT confounders.

- **Self-Audit & Known Gaps:** Every exploratory limitation (lexical prompt confounders, missing random/`-α` steering controls, J-space $U_8$ vs. $V_8$ asymmetry, single-date Dutch Temporal Drift) is tracked openly in [`docs/hardening-checklist.md`](docs/hardening-checklist.md).

---

## Baseline Manual Grid Signal (2026-07-18, `n = 1`, LM Studio UI Timings)

Historical manual baseline before automated API scripting (matched task: premises-first system prompt + *"bedenkingen over de tekst en de thema's"*, local `Qwen3.6-35B-A3B` uncensored with thinking ON):

| Rank | Condition | Pool | UI Thinking / Generation |
| --- | --- | --- | ---: |
| 1 (slowest) | `D-NARR` | Deep fiction (*The Resonant Shadow*) | **58.25 s** think / **5.47 s** gen |
| 2 | `S-NARR` · Horizon | Technical-flat accounting story | **55.92 s** think / **6.36 s** gen |
| 3 | `D-QA` | Deep philosophy Q&A | **47.24 s** think / **5.10 s** gen |
| 4 | `F-NARR` · Guldensporenslag | Familiar history | **~37.7 s** think / **6.22 s** gen |
| 4b | `F-PLAIN` · schildpad | Predictable Aesop fable | **37.8 s** think / **4.06 s** gen |
| 5 | `S-QA` · debet | Technical-flat accounting Q&A | **34.79 s** think / **6.18 s** gen |
| 6 (fastest) | `F-STORY` · Doornroosje | Familiar fairy tale | **33.18 s** think / **5.31 s** gen |

**Key takeaway from the manual baseline:** *depth ≠ slower.* Thinking duration splits more cleanly along narrative/structural tension and task framing than intuitive "philosophical depth." Because these early runs were `n = 1` manual UI captures, use `scripts/run_grid.py` (`n ≥ 5`) for any statistically defensible replication. See [`findings/007-ui-thinking-time-grid.md`](findings/007-ui-thinking-time-grid.md) through [`findings/013-s-qa-thinking-time-revised.md`](findings/013-s-qa-thinking-time-revised.md).

---

## Quick Start — Reproducible Track 1 Experiments

All runners use **Python 3.9+ standard library only** (zero `pip` dependencies) and talk to any OpenAI-compatible local server (default: `http://localhost:1234/v1`).

### 1. Verify the toolchain offline (dry-run & unit tests)

```bash
python3 -m unittest discover -s scripts -p "test_*.py" -v
python3 scripts/run_grid.py --dry-run
python3 scripts/run_temporal_drift.py --dry-run
```

### 2. Run the length-matched deliberation grid (`n = 5`)

```bash
python3 scripts/run_grid.py \
  --base-url http://localhost:1234/v1 \
  --model qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive \
  --reps 5 \
  --temperature 0.0
```

Logs raw JSONL (`thinking_tokens`, `output_tokens`, `total_tokens`, `wall_ms`, `tokens_per_sec`, `seed`, `system_prompt_sha256`, `stimulus_sha256`) and auto-generates a Markdown summary table (mean ± stdev per control condition). Pass `--system-prompt-file <path>` to test a premises-first system prompt arm vs. bare chat.

### 3. Run the Temporal Drift oracle (`0` → `4000` chars)

```bash
python3 scripts/run_temporal_drift.py \
  --base-url http://localhost:1234/v1 \
  --model qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive \
  --anchor-date 2026-08-26 \
  --lengths 0,500,2000,4000 \
  --distractor-mode forward \
  --reps 5 \
  --temperature 0.0
```

Run a matched neutral-text control arm with `--distractor-mode neutral` to separate forward-looking temporal salience from plain context-length degradation.

---

## Repository Structure

```text
├── README.md           # Project overview, two-track architecture, quick start
├── PASSPORT.MD         # Operator credit, co-drafting disclosure, Nullius in verba rule
├── LICENSE             # Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)
├── scripts/            # Track 1 stdlib runners, tests, and Track 2 MLX white-box probes
│   ├── run_grid.py
│   ├── run_temporal_drift.py
│   ├── probe_epistemic_mlx.py
│   ├── probe_l2_l3_compass_mlx.py
│   ├── probe_pythia_en.py
│   ├── jlens_live_studio.py
│   └── test_runners.py
├── datasets/
│   ├── controls/       # Length-matched stimulus texts (Deep, Technical-flat, Familiar)
│   ├── prompts/        # Reproducible prompt templates & arm checklists
│   ├── runs/           # Dated raw transcripts, JSON metrics, and provenance logs
│   └── sample_run.csv  # Schema template for Track 2 attention-entropy logs
├── findings/           # Numbered empirical notes (001–015) and legacy notes (_legacy/)
├── proposals/          # Pre-registered experiment specs (001: J-Lens L2/L3, 002: Temporal Drift)
├── docs/               # Methodology, research domains backlog, and adjacent honesty notes
├── notebooks/          # Control-builder scripts and Track 2 entropy/latency correlation script
└── _archive/           # Early pre-measurement conceptual essays & legacy corpora (for auditability)
```

---

## Ethos & Attribution

This is **otium** / garage research — no grant, no paid lab, no product KPI. Small-n baselines are accepted as a starting point, never as final proof; mistakes and provenance gaps are corrected in the open (see [`findings/012-noprompt-provenance-mea-culpa.md`](findings/012-noprompt-provenance-mea-culpa.md)). Co-drafting and stress-testing with models is disclosed openly in [`PASSPORT.MD`](PASSPORT.MD).

## License

Released under [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](LICENSE).
