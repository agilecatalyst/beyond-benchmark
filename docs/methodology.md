# Methodology Notes

## Project Ethos

We start where we can. This is **otium** and garage exploration: no grant, no university lab, no product KPI — free-style empirical work because measurement and curiosity are available locally. Small-n pilots are accepted as the cost of starting, never presented as settled proof. **Nullius in verba** applies everywhere: honest logs and transparent corrections beat polished claims.

**Attribution / instrument:** Research notes and code are often drafted and stress-tested **with** a model as a process collaborator. Credit the work; never smuggle a mind. Useful text ≠ subjective experience. See [`PASSPORT.MD`](../PASSPORT.MD).

---

## Two Measurement Tracks

To prevent specification drift between what is *proposed* and what is *actually measured*, every signal belongs explicitly to Track 1 or Track 2.

### Track 1 — Local Black-Box Deliberation & Drift *(Active)*

Collected automatically via [`scripts/run_grid.py`](../scripts/run_grid.py) and [`scripts/run_temporal_drift.py`](../scripts/run_temporal_drift.py) against a local OpenAI-compatible API:

1. **Thinking vs. Output Tokens** — Separated cleanly via `reasoning_content` (when exposed by the server) or `<think>...</think>` tag parsing, paired with API `usage` counts.
2. **Wall-Clock Latency & Throughput** — Request-to-completion `wall_ms` and derived `tokens_per_sec` (never conflated with UI thinking timers unless explicitly labeled).
3. **CoT Morphology** — Structural critique properties (falsify vs. validate, hedging rituals, premise checks).
4. **Deterministic Oracle Accuracy (Temporal Drift)** — Exact ISO-8601 date preservation (`TODAY` / `TOMORROW`) across controlled forward-looking vs. neutral distractor lengths (`0`–`4000+` chars).

### Track 2 — White-Box Activations & Attention Entropy *(Proposed / Template)*

Requires direct PyTorch / HuggingFace forward-pass hooks (not available via standard chat-completion APIs):

1. **Attention Entropy** — Shannon entropy over attention mass (`avg_entropy`, `min_entropy`, flagging `min_entropy < 0.2` as a candidate focus event). *Note:* Early local runs were performed on EleutherAI `Pythia-1.4B`, but those raw logs were lost during a laptop password reset; [`datasets/sample_run.csv`](../datasets/sample_run.csv) is currently a schema template only.
2. **Activation Subspaces (J-Lens / Assistant Axis)** — Pre-generation activation vectors tested on open-weight checkpoints (see [`proposals/001-l2-vs-l3-empathy-activations.md`](../proposals/001-l2-vs-l3-empathy-activations.md)).

### Optional Human Rating Protocol

- **Blind resonance rating (1–5):** Collected only after generation, with presentation order randomized and raters blind to condition, latency, and internal traces.

---

## Experimental Hygiene

- **Repetitions (`n ≥ 5`):** Treat `n = 1` runs (including the 2026-07-18 manual UI baseline) as exploratory pilots only; require `n ≥ 5` automated runs with mean ± stdev before claiming directional differences.
- **Fix decoding hyperparameters** (`temperature`, `top_p`, `max_tokens`, `seed`) within every comparison grid.
- **Log exact provenance:** Model identifier, endpoint, `system_prompt_sha256`, `stimulus_sha256`, thinking-mode ON/OFF, and system-prompt ON/OFF as first-class variables.
- **Separate raw data from interpretation:** Never overwrite raw JSONL logs or edit outputs post-hoc; publish negative results and provenance corrections openly (see [`findings/012-noprompt-provenance-mea-culpa.md`](../findings/012-noprompt-provenance-mea-culpa.md)).

---

## Non-Claims (Hard Scope Lock)

- Attention entropy dips ≠ proof of insight.
- Higher latency or longer thinking ≠ higher quality or depth; latency ≠ consciousness.
- **Phenomenal consciousness** (biological or mechanical) is not an object of this project. It is not operationalizable with our instruments; we do not test, prove, or disprove it.
- What we *do* measure: deliberation cost proxies (tokens, timing, trace morphology), deterministic anchor drift, and (in Track 2) activation geometry.

## Non-Dismissal (Equal and Opposite)

Refusing to measure phenomenal consciousness is **not** a license to dismiss internal structure as uninteresting or "just autocomplete."

Adjacent literature tracked as cited context (outside our Track 1 instruments):

1. **J-space / global workspace** ([Anthropic, Jul 2026](https://www.anthropic.com/research/global-workspace)) — emergent workspace-like subspace (`findings/014`).
2. **Functional emotion concepts** ([Anthropic, Apr 2026](https://www.anthropic.com/research/emotion-concepts-function)) — causal concept vectors that steer behavior without establishing subjective feeling (`findings/015`).

Longer side-notes live in [`docs/adjacent/`](adjacent/); the broader research backlog lives in [`docs/research-domains.md`](research-domains.md).

---

## Stimulus Depth Pools (A Priori)

Depth is defined a priori as a property of the **input stimulus**, never inferred backwards from thinking time (see [`findings/006-f-narr-guldensporenslag.md`](../findings/006-f-narr-guldensporenslag.md)).

| Pool | Definition | Control Files |
| --- | --- | --- |
| **Deep** | Cross-referential, metaphorical, or claim-spanning | [`deep-resonant-shadow.md`](../datasets/controls/deep-resonant-shadow.md), [`deep-philosophy-qa.md`](../datasets/controls/deep-philosophy-qa.md) |
| **Technical-flat** | Linear factual, domain-dense, low metaphor | [`shallow-accounting-narrative.md`](../datasets/controls/shallow-accounting-narrative.md), [`shallow-accounting-qa.md`](../datasets/controls/shallow-accounting-qa.md) |
| **Familiar-light** | Known cultural schema, narrative or highly predictable fable | [`familiar-guldensporenslag-narrative.md`](../datasets/controls/familiar-guldensporenslag-narrative.md), [`familiar-doornroosje-story.md`](../datasets/controls/familiar-doornroosje-story.md), [`familiar-schildpad-haas-story.md`](../datasets/controls/familiar-schildpad-haas-story.md) |

All stimuli and word-count notes live in [`datasets/controls/`](../datasets/controls/).
