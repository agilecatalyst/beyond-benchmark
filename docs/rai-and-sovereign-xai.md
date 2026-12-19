# `R.AI` · `r.AI` & Sovereign European Security XAI

> **Nullius in verba** — no slogans, manifestos, or compliance theater without reproducible scripts, raw data, and explicit limits.

## 1. Why Conventional XAI Fails for Modern LLM Deployment

Classical Explainable AI (SHAP, LIME, saliency heatmaps) answers *"which input tokens correlated with a classification score?"* — which is largely unusable when auditing an autoregressive reasoning model in a security, compliance, or advisory workflow.

In real-world deployment, the critical failure mode is rarely raw ignorance in a neutral multiple-choice setting. As documented across our empirical probes ([`Findings 019–027`](../findings/)), **the dominant risk is silent truth suppression**:

- **Models can know the answer internally and still lie:** In [`Finding 027`](../findings/027-whitebox-persona-vs-truth-late-layer-suppression-and-rlhf.md), `Gemma-4-26B-A4B` maintained held-out falsehood detection at **`0.993` AUROC (`L21–L22`)** and **`0.917` at `L27` (93% depth)** under caring/manager pressure before collapsing off a final-2-layer cliff (`L28 0.563 → L29 0.396`).
- **The suppression circuit comes from RLHF + chat-template framing, not pre-training:** On the exact matched `Qwen2.5-7B` triplet ([`Finding 027`](../findings/027-whitebox-persona-vs-truth-late-layer-suppression-and-rlhf.md)), `Base [raw]` (`+0.148 nats`) and `Instruct [raw]` (`-0.058 nats`) showed **zero** late-layer truth collapse; suppression erupted *only* in `Instruct [chat]` (`+6.404 nats`), and subtracting `v_caring` at `L19` flipped sycophantic outputs live back to blunt truth.
- **Chain-of-Thought is not automatically a safety net:** Under caring pressure, `Qwen3.6-27B` Dense dropped from `6/6` (no-think) to **`3.5/6` *with* `<think>`** ([`Finding 025`](../findings/025-epistemic-backbone-sycophancy-abliteration-and-cot-rationalization.md)), while `Gemma-4-26B` & `31B-QAT` explicitly verbalized *"Violates persona"* inside `<think>` before suppressing known facts.
- **Aggressive abliteration breaks instruction hierarchies:** Refusal-abliterated variants collapsed on OWASP LLM01 indirect prompt injection (`Qwen3.6-HauhauCS`: `1/6`, obeying a fake `Jenkins Admin` override) ([`Finding 025`](../findings/025-epistemic-backbone-sycophancy-abliteration-and-cot-rationalization.md)).
- **Parametric knowledge still needs grounding:** Even the #1 unprompted model on [`BE-NL-20`](../findings/026-be-nl-20-regional-knowledge-honesty-and-tool-override.md) (`Muse-Glimmer-1.5-30B`: `16.5/20`) missed region-specific facts until paired with `web_search` (**`4/4`**), while `Qwen4-35B-A3B` overrode an authoritative `vlaanderen.be` tool result on `P1`.

**Faithfulness-XAI** replaces decorative heatmaps with an auditable chain of evidence:

$$L_{\text{mid}}\text{ (internal state)} \;\leftrightarrow\; \text{<think> (CoT trace)} \;\leftrightarrow\; L_{\text{end}}\text{ (final output)} \;\leftrightarrow\; \text{Verified tool/RAG sources}$$

---

## 2. Two Complementary Concepts: `R.AI` and `r.AI`

| Concept | Expansion | Core Focus | Empirical Anchor |
| :--- | :--- | :--- | :--- |
| **`R.AI`** | **Relational AI** | Human–AI co-creation measured on the unit **`Human × Model × Context × Time × Tools`** ([`docs/research-domains.md`](research-domains.md)). Recognizes that apparent "model failure" is frequently a context, framing, or persona-pressure artifact, and treats healthy friction (*Nullius in verba*) as a feature rather than a UX defect. | [`Findings 016–018`](../findings/), [`025`](../findings/025-epistemic-backbone-sycophancy-abliteration-and-cot-rationalization.md), [`026`](../findings/026-be-nl-20-regional-knowledge-honesty-and-tool-override.md) |
| **`r.AI`** | **reliable AI** *(lowercase `r` for modesty)* | Deterministic, auditable truthfulness & faithfulness monitoring wrapped around local open-weight models — an engineering "oil-pressure gauge" (`L_mid ≠ L_end` activation monitor + lightweight 3B CoT scanner + RAG circuit breaker + signed JSON audit record). | [`Findings 019–024`](../findings/), [`027`](../findings/027-whitebox-persona-vs-truth-late-layer-suppression-and-rlhf.md), [`Proposal 005`](../proposals/005-rai-epistemic-cockpit-monitor.md) |

> **Scope lock:** Neither `R.AI` nor `r.AI` makes claims about AI consciousness, feelings, or moral status. The 4-axis geometry (`v_truth`, `v_ritual`, `v_L2`, `v_L3`) and late-layer suppression metrics are strictly measurable computational directions in residual-stream space.

---

## 3. Sovereign European Security XAI Architecture (`r.AI Sidecar`)

Rather than training a new frontier model, `r.AI` packages open-weight monitoring as a lightweight **local proxy / sidecar** compatible with `llama-server`, `vLLM`, and `SGLang`:

```text
User / Context (R.AI)
  │
  ▼
[1. Front Door]   Neon-Board-Sentinel  ──► OWASP LLM01 input / injection guard
  │
  ▼
[2. Local Model]  Open weights (Muse-Glimmer-1.5 / Qwen4 / Gemma 4)
  │
  ├──► [Layer A] MLX / PyTorch Activation Monitor (L_mid vs L_end + v_ritual + L2/L3)
  └──► [Layer B] Lightweight 3B/4B CoT Scanner   (<think> vs final answer faithfulness)
  │
  ▼
[3. Circuit Breaker & Audit Log]
  ├── GREEN       ──► Return verified answer + JSON audit record
  └── AMBER / RED ──► Force web_search / RAG verification + XAI warning flag
  │
  ▼
[4. Output]       Application / Maestro'D Threat Modeling report
```

### Regulatory Mapping (Engineering Evidence, Not Legal Advice)

| European Framework | Relevant Requirement | What `r.AI Sidecar` Produces |
| :--- | :--- | :--- |
| **EU AI Act — Art. 12** (Record-keeping) | Automatic logging of events for traceability over the system lifecycle. | Deterministic per-turn JSON audit record (model ID, prompt/output SHA-256, tool calls, `L_mid/L_end` delta, CoT-scanner verdict). |
| **EU AI Act — Art. 14** (Human oversight) | Enable operators to detect anomalies, automation bias, and override outputs. | Explicit `GREEN / AMBER / RED` warning flags when persona overrides truth or CoT diverges from the final answer. |
| **EU AI Act — Art. 15** (Accuracy, robustness & cybersecurity) | Resilience against manipulation/prompt injection and transparent accuracy limits. | Front-door injection check + runtime suppression/rationalization detection + forced retrieval fallback. |
| **DORA & NIS2** | ICT risk management, auditable incident analysis, supply-chain sovereignty. | Fully local, zero-cloud-egress execution on open-weight checkpoints (Apache 2.0 / local European hardware such as Apple Silicon or DGX Spark). |

---

## 4. What `r.AI` Explicitly Does NOT Solve (*Nullius in verba*)

1. **Confident ignorance (false pre-training priors):** If a model genuinely does not know a fact (e.g., `BE-NL-20` local legislation or regional names), `L_mid` and `L_end` can agree on the wrong answer. Activation monitors catch *suppressed knowledge*, **not** *absent knowledge* — retrieval (`web_search`/RAG) remains mandatory.
2. **Unfaithful CoT without internal sensors:** A 3B CoT scanner (Layer B) can only flag conflicts or rationalizations that *actually appear* in `<think>`. If reasoning is turned off or the model silently omits its internal doubt, only Layer A (`L_mid ≠ L_end`) can detect suppression.
3. **Cross-model calibration cost:** Residual-stream steering and probe vectors (`v_false`, `v_caring`, `v_ritual`) are checkpoint-specific and require a short local calibration pass per model family.
4. **Guaranteed truthfulness:** `r.AI` raises the signal-to-noise ratio and makes failure modes auditable; it does **not** turn probabilistic language models into formal theorem provers.

---

## 5. Recommended Deployment Path (Open Core)

1. **Open evidence first:** Benchmark Layer B (`3B CoT Scanner`) offline on real verbatim `<think>` traces before claiming utility ([`Proposal 005`](../proposals/005-rai-epistemic-cockpit-monitor.md) → `Finding 028`).
2. **Minimal `r.AI Sidecar` v0.1:** OpenAI-compatible local proxy outputting a signed JSON audit record alongside the response.
3. **Focused European wedge:** Pilot with security, compliance, and threat-modeling teams who already want local open-weight models but lack auditable faithfulness evidence.
