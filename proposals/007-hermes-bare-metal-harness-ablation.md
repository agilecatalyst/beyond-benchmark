# Proposal 007 — Bare-Metal Agent Harness Ablation ("Hermes-Light" Sidetrack Exercise)

**Date:** 2026-12-20  
**Status:** Parked / Sidetrack Learning Exercise (*"op de plank"*)  
**Track:** Track 1 — Local Agentic Efficiency, Harness Overhead & Educational Lab  
**Motivation:** Live local runs of `Mistral-5-Nano-95B-MLX-48GB` (`mlx-serve`, 48 GB Mac) under stock `NousResearch/hermes-agent` (MIT license) revealed **`~62 KB` (~15k tokens)** of fixed per-request harness overhead (`~23 KB` system prompt, of which `~19.6 KB` is 46 bundled skills; `~39 KB` tool schemas) — consuming roughly a quarter of the `~61k`-token hot SSM prefix cache before the user even types a word.

---

## 1. Core Hypothesis (*Nullius in verba*)

Modern open-weight reasoning/agentic models (`Mistral-5-Nano-95B`, `Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`) no longer need most of the defensive prompt scaffolding and sprawling tool definitions originally written to keep older/weaker models on track.

**Testable claim:** Stripping an MIT-licensed agent harness (`hermes-agent`) down to bare metal — **1 agent loop + 3 core tools (`terminal`, `files`, `web_search`) + 1 context-compression trigger + a 3-line *Justice* system prompt** — will:
1. Cut fixed per-request harness overhead from **`~15k` tokens → `< 1.5k` tokens** (`> 10×` reduction).
2. Expand usable hot-cache working memory on a 48 GB Mac from **`~46k` → `~60k` tokens**.
3. Match or beat stock Hermes on task completion, latency, and token efficiency on real local tasks (e.g., CSV/invoice reconciliation, repo refactoring, grounded research) — while exposing *exactly* which guardrails are genuinely load-bearing vs. historical ballast.

---

## 2. Educational Value (CS-to-Market Training Bridge)

Beyond raw speed, stripping a production agent harness to bare metal is a high-signal hands-on lab for graduating CS students and junior engineers:
- **Demystifies "agent magic":** Shows that an agent is just a `while` loop over OpenAI-compatible `chat/completions` + tool execution + state/context management.
- **Separates model vs. harness responsibility:** Students measure empirically what breaks when you remove a guardrail (e.g., loop detection, `--reasoning-budget` cap, OWASP LLM01 data-vs-instruction framing) vs. what was pure prompt bloat.
- **80/20 Pareto discipline:** Reinforces `reasoning_effort="low"` / `--reasoning-budget 1024` + fast deterministic tool feedback (Python/tests) over burning 9,000+ thinking tokens in-head.

---

## 3. Minimal A/B Experiment Design (When Pulled Off the Shelf)

| Arm | Configuration | Target Overhead |
| :--- | :--- | ---: |
| **A — Stock Hermes** | Default `hermes-agent` (`46` skills, full toolsets, default system prompt) | `~15,000` tokens (`~62 KB`) |
| **B — Bare-Metal Fork / Profile** | MIT fork (`hermes-light`) or stripped profile: 3-line *Justice* prompt, `0` bundled skills, 3 tools (`terminal`, `files`, `web_search`), `--reasoning-budget 1024`, `compression.threshold_tokens: 60000` | `< 1,500` tokens (`~3–5 KB`) |

**Measured metrics (same local `Mistral-5-Nano-95B-MLX-48GB` endpoint, same 3–5 real tasks):**
- Total wall-clock time & total generated tokens (thinking + answer)
- Hot-cache hit rate & peak context tokens
- Tool-call count, error/retry rate, and final task accuracy (human-verified)
- Optional: plug in the `r.AI` CoT loop/suppression sidecar ([Proposal 005](005-rai-epistemic-cockpit-monitor.md)) as a clean, modular safety layer instead of 20 KB of prompt text.

---

## 4. Prior Art & UI Design Note (Screen Real Estate Without Electron Bloat)

Before building from scratch, benchmark or draw inspiration from existing lean open-source harnesses:
- **Lightweight Hermes adaptations:** `m0at/hermes-lite` (Rust core + TUI) and `Felix-Forever/hermes-agent-desktop` (native OS `pywebview` instead of heavy Electron).
- **Minimal local OpenAI-compatible harnesses:** `Pi` (`@earendil-works/pi-coding-agent`, supported out-of-the-box by `botdev-local connect pi`), `beacoder/python-agent-harness` (3 dependencies, FSM loop, 70% auto-compaction — ideal teaching baseline), and `HKUDS/nanobot`.
- **Ralph-Loop + file-based memory pattern (~80% loop + ~20% persistent files + circuit breaker):** `snarktank/ralph` (`prd.json` + `progress.txt` + Git), `iannuttall/ralph` (`.ralph/` state dir), and `KSDaemon/ralphy` (Go TUI + Git worktrees). Starting each iteration with a fresh, small context avoids *context rot* and keeps `Mistral-5-Nano` permanently inside its `61k` hot SSM cache.
- **UI preference:** Keep full **screen real estate** for diffs, tables, and invoices without Electron RAM bloat — either via a **single-file local HTML/JS web UI** (`127.0.0.1`, matching `docs/jlens-live.html`) or native macOS `pywebview`.

---

## 5. Non-Goals (Scope Lock)
- Not a full replacement for `hermes-agent` or a long-term maintained fork unless the A/B experiment proves a decisive gap that a lean profile cannot close.
- No heavy Electron shell or sprawling plugin ecosystem — lean loop + clean local UI first, *meten = weten*.
