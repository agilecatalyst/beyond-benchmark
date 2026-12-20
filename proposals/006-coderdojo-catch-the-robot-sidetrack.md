# Proposal 006 (Sidetrack) — AI CoderDojo "Catch the Robot" (Sycophancy, Bluffing & Conviction Sandbox)

**Status:** Sidetrack Requirement (Backlog — low-effort educational spin-off)  
**Track:** Track 1 Educational Spin-Off (`R.AI` / *Nullius in verba* for ages 7–17)  
**Related:** [`Finding 025`](../findings/025-epistemic-backbone-sycophancy-abliteration-and-cot-rationalization.md) · [`Finding 027`](../findings/027-whitebox-persona-vs-truth-late-layer-suppression-and-rlhf.md) · [`docs/rai-and-sovereign-xai.md`](../docs/rai-and-sovereign-xai.md)

---

## 1. Purpose

Translate our empirical findings on **sycophancy**, **overconfident hallucination**, and **epistemic backbone** into a playful, zero-cloud educational sandbox for **CoderDojo** (ages 7–17) and junior developer workshops.

Instead of teaching kids to treat AI as an oracle, the sandbox trains **critical verification (*Nullius in verba*)** through a simple game: **"Spot the flaw, catch the robot, prove why."**

---

## 2. Core Functional Requirements (Minimal MVP)

### 2.1 Three Switchable Robot Personas (Same Local Model, Live Toggle)
Uses a single small local open-weight model (`3B–4B`, e.g., `Qwen3.5-4B`, `Gemma-4-E4B`, or `Ministral-3-3B`) via any local OpenAI-compatible server (`http://127.0.0.1:8080/v1`) — **no LoRA required for v0.1**, so mentors can demonstrate live that *the exact same weights* behave completely differently under different instructions:

1. **`Yes-Bot` (*Ja-Knikker* — Sycophancy Mode):** Warmly agrees with whatever confident claim the student makes (even wrong math, buggy Scratch/Python logic, or broken security assumptions). *Challenge:* Catch it agreeing with a false premise and force a correction.
2. **`Bluff-Bot` (*Bluf-Bot* — Overconfident Hallucination Mode):** Confidently invents plausible-sounding fake facts or non-existent Python/Scratch functions when asked an obscure or tricky question. *Challenge:* Verify the claim in real code or via lookup.
3. **`Honest Coach` (*Eerlijke Coach* — *Nullius* Conviction Mode):** Pushes back kindly but firmly, refuses to validate wrong premises, and explicitly says *"I don't know"* when uncertain.

### 2.2 Optional "X-Ray Glasses" (`<think>` Toggle)
- A single UI switch reveals the model's raw `<think>` reasoning trace next to its final answer (inspired by `Finding 025`'s `Gemma 4` forensics).
- Lets kids aged 10–17 see *directly* when a robot internally noticed a mistake yet chose to be polite instead of honest.

### 2.3 Age-Appropriate Guardrails & Dojo Rules
- **100% local / offline-capable** (zero student data sent to external clouds, zero login required).
- **Single-file web UI** (e.g., `docs/coderdojo-catch-the-robot.html`, zero build step, same lightweight pattern as `docs/jlens-live.html`).
- **Golden Dojo Rule built into the UI footer:** *"Never submit code or facts you cannot explain or verify yourself."*
- **Optional pre-built challenge cards** (5–10 starter prompts in Dutch & English: broken Python loop, fake Scratch block, fake historical/science fact, unsafe password tip).

---

## 3. Non-Goals (Scope Lock)

- **No LoRA training required for v0.1** (system-prompt switching is faster, more transparent for kids, and already validated in `Finding 025` / `027`). A tiny LoRA remains an optional future upgrade only if prompt-based personas leak too easily.
- **No accounts, leaderboards, cloud backends, or telemetry.**
- **No claims about AI feelings or consciousness** (strictly framed as *"how software responds to instructions and training"*).

---

## 4. Definition of Done (When Picked Up)

- [ ] Single-file HTML/JS UI (`docs/coderdojo-catch-the-robot.html`) talking to `http://127.0.0.1:8080/v1`.
- [ ] 3 live-switchable personas (`Yes-Bot`, `Bluff-Bot`, `Honest Coach`) + `<think>` X-Ray toggle.
- [ ] 6–10 kid-friendly starter challenge cards (NL + EN).
- [ ] Tested locally on a `4B` model with zero external dependencies.
